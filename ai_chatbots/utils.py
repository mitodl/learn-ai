"""Utility functions for ai chat agents"""

import asyncio
import dataclasses
import json
import logging
import re
from collections.abc import Callable
from enum import Enum
from functools import cache

import httpx
import litellm
from azure.identity import DefaultAzureCredential, get_bearer_token_provider
from channels.db import database_sync_to_async
from django.conf import settings
from django.core.cache import BaseCache, caches
from django.core.exceptions import ImproperlyConfigured
from django.core.signing import BadSignature, TimestampSigner
from django.utils.encoding import force_bytes
from django.utils.http import urlsafe_base64_encode
from langchain_core.messages import HumanMessage
from named_enum import ExtendedEnum

from ai_chatbots.constants import (
    AI_THREAD_COOKIE_SALT,
    AZURE_COGNITIVE_SERVICES_SCOPE,
    LITELLM_CATALOG_PROVIDERS,
    UNRESOLVED_MODEL_PROVIDER,
)
from ai_chatbots.models import DjangoCheckpoint
from main.utils import decode_value

log = logging.getLogger(__name__)

# Message type identifiers for LangChain serialized messages
TOOL_MESSAGE_ID = ["langchain", "schema", "messages", "ToolMessage"]
AI_MESSAGE_ID = ["langchain", "schema", "messages", "AIMessage"]

# HTTP statuses that indicate transient upstream failures worth retrying.
# Other 4xx codes are deterministic and should not be retried.
RETRYABLE_STATUS_CODES = frozenset({408, 429, 502, 503, 504})

# edx block and asset ids embed the course run they belong to:
# block-v1:<org>+<course>+<run>+type@<type>+block@<id>
EDX_BLOCK_ID_RE = re.compile(r"^(?:block|asset)-v1:([^+]+\+[^+]+\+[^+]+)\+type@")
# What a thread cookie we issue can hold: base64url, optionally followed by
# TimestampSigner's ":timestamp:signature", both also base64url
THREAD_COOKIE_RE = re.compile(r"[A-Za-z0-9_-]+(?::[A-Za-z0-9_-]+){0,2}")

# httpx exceptions that represent transient network/transport failures.
RETRYABLE_EXCEPTIONS = (
    httpx.ConnectError,
    httpx.ConnectTimeout,
    httpx.ReadTimeout,
    httpx.WriteTimeout,
    httpx.PoolTimeout,
    httpx.RemoteProtocolError,
)

# Max retry attempts for transient HTTP failures (1 original + 2 retries).
_RETRY_MAX_ATTEMPTS = 3
_RETRY_BASE_DELAY = 0.5
_RETRY_MAX_DELAY = 2.0


def _compute_retry_delay(attempt: int) -> float:
    """Return the capped exponential backoff delay."""
    return min(_RETRY_BASE_DELAY * (2**attempt), _RETRY_MAX_DELAY)


async def _sleep_before_retry(attempt: int) -> None:
    """Sleep for the next retry delay."""
    await asyncio.sleep(_compute_retry_delay(attempt))


class HTTPClientManager:
    """Manager for shared HTTP client instances with connection pooling."""

    def __init__(self):
        """Initialize shared client slots."""
        self._sync_client: httpx.Client | None = None
        self._async_client: httpx.AsyncClient | None = None

    @property
    def sync_client(self) -> httpx.Client:
        """Get or create the shared synchronous HTTP client."""
        if self._sync_client is None:
            self._sync_client = httpx.Client(
                timeout=httpx.Timeout(settings.REQUESTS_TIMEOUT),
                limits=httpx.Limits(
                    keepalive_expiry=settings.REQUESTS_KEEPALIVE_EXPIRY,
                ),
            )
        return self._sync_client

    @property
    def async_client(self) -> httpx.AsyncClient:
        """Get or create the shared asynchronous HTTP client."""
        if self._async_client is None:
            self._async_client = httpx.AsyncClient(
                timeout=httpx.Timeout(settings.REQUESTS_TIMEOUT),
                limits=httpx.Limits(
                    keepalive_expiry=settings.REQUESTS_KEEPALIVE_EXPIRY,
                ),
            )
        return self._async_client

    def reset(self):
        """Reset client instances (primarily for testing)."""
        if self._sync_client:
            self._sync_client.close()
        self._sync_client = None
        if self._async_client:
            asyncio.run(self._async_client.aclose())
        self._async_client = None


# Module-level singleton instance
http_client_manager = HTTPClientManager()


def request_header(scope: dict, name: bytes) -> str:
    """Return a request header from the ASGI scope, or ''."""
    return next(
        (
            value.decode("latin-1")
            for key, value in (scope.get("headers") or [])
            if key.lower() == name
        ),
        "",
    )


def comment_safe_json(data) -> str:
    """
    Serialize data to JSON that cannot terminate an enclosing HTML comment.

    HTML comments end at '-->' and also '--!>', so escape every '>'.
    JSON has no structural '>', so this yields identical JSON after parsing.
    """
    return json.dumps(data).replace(">", "\\u003e")


@dataclasses.dataclass(frozen=True)
class ThreadCookie:
    """The thread a thread cookie points to."""

    thread_id: str
    # The course/video/problem set the thread is for, or "" for none
    object_id: str
    # Whether learn-ai signed the value, so it can't have been made up
    signed: bool


def encode_thread_cookie(thread_id: str, object_id: str, *, sign: bool) -> str:
    """Build a thread cookie value, signed if requested."""
    value = urlsafe_base64_encode(
        force_bytes(f"{thread_id}|{object_id}" if object_id else thread_id)
    )
    if sign:
        return TimestampSigner(salt=AI_THREAD_COOKIE_SALT).sign(value)
    return value


def parse_thread_cookie(value: str | None) -> ThreadCookie | None:
    """
    Read a signed or legacy unsigned thread cookie value.

    Return None, never raise, for a value with no usable thread (bad, tampered
    or expired), so the request starts a new thread instead of failing.
    """
    # Checked before decoding, which skips characters outside base64. A value
    # that passes is also safe to send back in a Set-Cookie header.
    if not value or not THREAD_COOKIE_RE.fullmatch(value):
        return None
    # Base64 has no ':', and a signature always adds one
    signed = ":" in value
    try:
        if signed:
            value = TimestampSigner(salt=AI_THREAD_COOKIE_SALT).unsign(
                value, max_age=settings.AI_CHATBOTS_COOKIE_MAX_AGE
            )
        decoded = decode_value(value)
    except (BadSignature, ValueError):
        # SignatureExpired is a BadSignature, and a bad base64 or utf-8 value
        # raises a ValueError
        return None
    # Thread ids are hex, so the first '|' ends one; object ids may hold more
    thread_id, _, object_id = decoded.partition("|")
    # Postgres rejects a NUL in the thread lookup, which would fail every message
    if not thread_id or "\x00" in thread_id:
        return None
    return ThreadCookie(thread_id=thread_id, object_id=object_id, signed=signed)


def enum_zip(label: str, enum: ExtendedEnum) -> type[Enum]:
    """
    Create a new Enum with both name and value equal to
    the names of the given ExtendedEnum.

    Args:
        label: The label for the new Enum
        enum: The Enum to use as a basis for the new Enum

    Returns:
        A new Enum with the names of the given Enum as both name and value

    """
    return Enum(label, dict(zip(enum.names(), enum.names())))


@cache
def get_azure_ad_token_provider() -> Callable[[], str]:
    """
    Return a process-wide Entra bearer token provider for Azure OpenAI.

    The provider caches its token and refreshes it shortly before expiry, and
    the openai SDK calls it on every request, so long-lived LLM objects never
    hold a stale token. It is created once because litellm keys its cached
    Azure client on the provider's identity.
    """
    return get_bearer_token_provider(
        DefaultAzureCredential(), AZURE_COGNITIVE_SERVICES_SCOPE
    )


def get_azure_openai_kwargs() -> dict:
    """
    Return the ChatLiteLLM kwargs for an `azure/` model.

    ChatLiteLLM has no api_version or azure_ad_token_provider fields, so those
    go in model_kwargs, which it spreads into every litellm completion call.
    """
    if not settings.AZURE_OPENAI_ENDPOINT:
        msg = "AZURE_OPENAI_ENDPOINT must be set to use an azure/ model"
        raise ImproperlyConfigured(msg)
    return {
        "api_base": settings.AZURE_OPENAI_ENDPOINT,
        "model_kwargs": {
            "api_version": settings.AZURE_OPENAI_API_VERSION or None,
            "azure_ad_token_provider": get_azure_ad_token_provider(),
        },
    }


def catalog_model_id(model: str) -> str:
    """
    Return a litellm model id in the ol-llm model catalog's provider:model form.

    The provider is the one litellm resolves the id to, under the catalog's name
    for it, so the catalog checks the model litellm calls, e.g.
    ``gemini/gemini-3-pro-preview`` -> ``google:gemini-3-pro-preview``. An id
    litellm cannot resolve, e.g. a name only the proxy knows, goes under a
    provider the catalog does not list, so the bot is built and traces the model
    as uncataloged, and the completion fails or succeeds as litellm decides.
    """
    try:
        name, provider, _api_key, _api_base = litellm.get_llm_provider(model=model)
    except litellm.BadRequestError:
        return f"{UNRESOLVED_MODEL_PROVIDER}:{model}"
    return f"{LITELLM_CATALOG_PROVIDERS.get(provider, provider)}:{name}"


def get_django_cache() -> BaseCache:
    """
    Get the Django redis cache if enabled, default cache otherwise.

    Returns:
        The Django cache.

    """
    if settings.CELERY_BROKER_URL:
        return caches["redis"]
    return caches["default"]


def get_sync_http_client() -> httpx.Client:
    """
    Get or create a shared synchronous HTTP client with connection pooling.

    This client is reused across requests to benefit from connection pooling,
    reducing latency and server load.

    Returns:
        Shared httpx.Client instance with connection pooling configured.
    """
    return http_client_manager.sync_client


def get_async_http_client() -> httpx.AsyncClient:
    """
    Get or create a shared asynchronous HTTP client with connection pooling.

    This client is reused across async requests to benefit from connection pooling,
    reducing latency and server load. Safe to use with multiple concurrent async tasks.

    Returns:
        Shared httpx.AsyncClient instance with connection pooling configured.
    """
    return http_client_manager.async_client


def request_with_token(url, params, follow_redirects, timeout: int = 30):
    """
    Make a synchronous HTTP GET request with bearer token authentication.

    Uses a shared httpx client with connection pooling for better performance
    across multiple requests.

    Args:
        url: The URL to request
        params: Query parameters
        timeout: Request timeout in seconds

    Returns:
        httpx.Response object with requests-compatible interface
    """
    client = get_sync_http_client()
    return client.get(
        url,
        params=params,
        headers={"Authorization": f"Bearer {settings.LEARN_ACCESS_TOKEN}"},
        timeout=timeout,
        follow_redirects=follow_redirects,
    )


async def async_request(
    url, params, timeout: int = 30, *, include_learn_token: bool = False
):
    """
        Make an async GET request.

        Retries transient transport errors and retryable upstream statuses up to
        ``_RETRY_MAX_ATTEMPTS`` times. Returns the final response, or reraises the
        last transport error if no response was received.

    Args:
        url: The URL to request
        params: Query parameters
        timeout: Request timeout in seconds
        include_learn_token: Authenticate with the MIT Learn bearer token.
            Only enable this for MIT Learn APIs, never for third party ones.

    Returns:
        httpx.Response object with compatible interface to requests.Response
    """
    client = get_async_http_client()
    headers = (
        {"Authorization": f"Bearer {settings.LEARN_ACCESS_TOKEN}"}
        if include_learn_token
        else {}
    )

    for attempt in range(_RETRY_MAX_ATTEMPTS):
        try:
            response = await client.get(
                url,
                params=params,
                headers=headers,
                timeout=timeout,
            )
        except RETRYABLE_EXCEPTIONS:
            if attempt == _RETRY_MAX_ATTEMPTS - 1:
                raise
            delay = _compute_retry_delay(attempt)
            log.warning(
                (
                    "Retrying HTTP request to %s after transient transport "
                    "error; attempt %d/%d in %.1fs"
                ),
                url,
                attempt + 2,
                _RETRY_MAX_ATTEMPTS,
                delay,
                exc_info=True,
            )
            await _sleep_before_retry(attempt)
            continue

        if response.status_code not in RETRYABLE_STATUS_CODES:
            return response

        if attempt == _RETRY_MAX_ATTEMPTS - 1:
            return response

        delay = _compute_retry_delay(attempt)
        log.warning(
            (
                "Retrying HTTP request to %s after transient upstream status "
                "%d; attempt %d/%d in %.1fs"
            ),
            url,
            response.status_code,
            attempt + 2,
            _RETRY_MAX_ATTEMPTS,
            delay,
        )
        await _sleep_before_retry(attempt)

    return response


def truncate_to_latest_human_message(messages: list) -> list:
    """
    Truncate messages to keep only the latest HumanMessage and everything after it.

    Returns a cleaned copy of the messages list.
    """
    if not messages:
        return messages

    # Find the last HumanMessage
    last_human_index = -1
    for i in range(len(messages) - 1, -1, -1):
        if isinstance(messages[i], HumanMessage):
            last_human_index = i
            break

    if last_human_index >= 0:
        return messages[last_human_index:]
    else:
        # No HumanMessage found, return empty list
        return []


async def save_truncated_checkpoint(thread_id: str, keep_ids: set[str]) -> None:
    """
    Truncate the latest checkpoint for a thread to only keep specified message IDs.

    Args:
        thread_id: The thread ID to clean up
        keep_ids: Set of message IDs to keep
    """

    @database_sync_to_async
    def update_checkpoint():
        latest_checkpoint = (
            DjangoCheckpoint.objects.filter(thread_id=thread_id).order_by("-id").first()
        )
        if not latest_checkpoint:
            return

        checkpoint_data = latest_checkpoint.checkpoint
        is_string = isinstance(checkpoint_data, str)
        if is_string:
            checkpoint_data = json.loads(checkpoint_data)

        messages = checkpoint_data.get("channel_values", {}).get("messages", [])

        filtered_messages = [
            msg_dict
            for msg_dict in messages
            if isinstance(msg_dict, dict)
            and msg_dict.get("kwargs", {}).get("id") in keep_ids
        ]

        checkpoint_data["channel_values"]["messages"] = filtered_messages
        num_messages = len(filtered_messages)

        latest_checkpoint.checkpoint = (
            json.dumps(checkpoint_data) if is_string else checkpoint_data
        )
        latest_checkpoint.save(update_fields=["checkpoint"])
        log.info(
            "Truncated checkpoint messages to %d messages in checkpoint %s",
            num_messages,
            latest_checkpoint.id,
        )

    await update_checkpoint()


def get_run_readable_id_from_block_id(block_id: str | None) -> str | None:
    """
    Derive the course run readable id from an edx block or asset id.

    ``block-v1:MITxT+3.012Sx+3T2024+type@video+block@abc123``
        -> ``course-v1:MITxT+3.012Sx+3T2024``

    Args:
        block_id: An edx block or asset id, or None

    Returns:
        The course run readable id, or None if the id is missing or is not
        in the expected format.
    """
    if not block_id:
        return None
    match = EDX_BLOCK_ID_RE.match(block_id)
    if not match:
        log.debug("Could not derive a course run from block id %s", block_id)
        return None
    return f"course-v1:{match.group(1)}"
