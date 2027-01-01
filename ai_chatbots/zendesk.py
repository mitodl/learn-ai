"""Zendesk ticket creation for the support intake bot.

Kept out of tools.py on purpose: nothing here is a LangGraph tool. SupportBot
files deterministically from get_completion rather than waiting for the model to
emit a tool call, so this returns a dict rather than tools.py's JSON string.
"""

import asyncio
import logging
import math
import re
from collections.abc import Awaitable, Callable
from datetime import datetime
from http import HTTPStatus
from uuid import uuid4
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx
from django.conf import settings
from django.core.exceptions import ValidationError
from django.core.validators import validate_email

from ai_chatbots import learner_api
from ai_chatbots.constants import (
    ZENDESK_DEVICE_DESKTOP_TAG,
    ZENDESK_DEVICE_MOBILE_TAG,
    ZENDESK_DEVICE_TABLET_TAG,
    ZENDESK_OAUTH_TOKEN_PATH,
    ZENDESK_ROUTING_REFUSED_TAG,
    ZENDESK_SUPPORT_INTAKE_TAG,
    ZENDESK_TICKET_PATH,
    ZENDESK_TICKET_UPDATE_PATH,
    ZENDESK_UNVERIFIED_REQUESTER_NOTE,
    ZENDESK_UNVERIFIED_REQUESTER_TAG,
)
from ai_chatbots.ticket_context import learner_context
from ai_chatbots.ticket_routing import Routing, route_ticket
from ai_chatbots.utils import get_async_http_client, get_django_cache

log = logging.getLogger(__name__)

ZENDESK_TOKEN_CACHE_KEY = "zendesk_oauth_access_token"  # noqa: S105
# client_credentials needs the scopes it will exercise: write the ticket, and
# write the requester user Zendesk creates from the ticket's requester email.
ZENDESK_OAUTH_SCOPE = "tickets:write users:write"
# Re-mint this many seconds before the token's stated expiry, so an in-flight
# request never files with a token that lapses mid-call.
ZENDESK_TOKEN_EXPIRY_MARGIN = 60
# Asked for on the mint request, and used as the TTL when the response leaves
# expires_in out - Zendesk documents that field as not mandatory. Zendesk takes
# 300 to 172800 seconds here and rejects anything outside it.
ZENDESK_TOKEN_LIFETIME = 1800
# Failures that need a connection already up and the request already going out,
# so Zendesk may have taken the ticket before the call broke. A connect or pool
# failure is not here: nothing was ever sent, so nothing can have been filed.
SENT_BUT_UNANSWERED = (
    httpx.WriteTimeout,
    httpx.WriteError,
    httpx.ReadTimeout,
    httpx.ReadError,
    httpx.RemoteProtocolError,
)
# Mint a token, POST the ticket, re-mint after a 401, POST again.
WORST_PATH_REQUESTS = 4
# A scalar httpx timeout is not a budget for the request: it is given to each of
# connect, write, read and pool separately, so one request can spend four of them.
HTTPX_TIMEOUT_PHASES = 4
# Clear of the longest real user agents - an in-app webview runs past 250 - so
# this only bounds a caller that decides to send something else.
MAX_USER_AGENT_LENGTH = 512
# RFC 5646 tags rarely pass 35 characters; anything longer or else is dropped
LANGUAGE_TAG = re.compile(r"[A-Za-z0-9-]{1,35}")
# First match wins. Some browsers also send another's token (Meta Quest sends
# SamsungBrowser/), so the narrower row comes first. "; wv)" marks an Android
# app's built-in browser (WebView).
BROWSER_PATTERNS = (
    ("Android in-app browser, Chrome", re.compile(r"; wv\).*?\bChrome/(\d+)")),
    ("Edge", re.compile(r"\bEdg(?:e|A|iOS)?/(\d+)")),
    ("Opera", re.compile(r"\bOP[RTX]/(\d+)")),
    ("Meta Quest Browser", re.compile(r"\bOculusBrowser/(\d+)")),
    ("Samsung Internet", re.compile(r"\bSamsungBrowser/(\d+)")),
    ("Firefox", re.compile(r"\b(?:Firefox|FxiOS)/(\d+)")),
)
# Every Chromium browser sends Chrome/ and every iOS browser sends Safari/, so
# these are named only when the header has no product token beyond the ones
# Chrome and Safari send themselves. Safari only runs on Apple hardware;
# Android's old stock browser sends the same Version/ and Safari/.
ENGINE_BROWSER_PATTERNS = (
    ("Chrome", re.compile(r"\b(?:Chrome|CriOS)/(\d+)")),
    (
        "Safari",
        re.compile(
            r"\((?:iPhone|iPad|iPod|Macintosh);.*\bVersion/(\d+)\S* "
            r"(?:Mobile/\S+ )?Safari/"
        ),
    ),
)
ENGINE_PRODUCTS = frozenset(
    {"Mozilla", "AppleWebKit", "Chrome", "CriOS", "Version", "Mobile", "Safari"}
)
UA_COMMENT = re.compile(r"\([^)]*\)")
UA_PRODUCT = re.compile(r"(?:^|\s)([^\s/]+)/")
# First token found wins; Android also says Linux. No versions: browsers freeze
# them (Windows 11 still sends NT 10.0), and the raw header is on the ticket.
# iPadOS in desktop mode sends macOS Safari's user agent.
OPERATING_SYSTEMS = (
    ("iPad", "iPadOS"),
    ("iPhone", "iOS"),
    ("Android", "Android"),
    ("CrOS", "ChromeOS"),
    ("Windows NT 10.0", "Windows 10 or 11"),
    ("Windows", "Windows"),
    ("Macintosh", "Mac or iPad"),
    ("Linux", "Linux"),
)
DEVICE_KINDS = {
    ZENDESK_DEVICE_DESKTOP_TAG: "Desktop",
    ZENDESK_DEVICE_MOBILE_TAG: "Phone",
    ZENDESK_DEVICE_TABLET_TAG: "Tablet",
}

# Why the filing failed, for a caller deciding whether a retry is worth offering.
# Zendesk turned the ticket down and will turn the same one down again.
TICKET_REJECTED = "rejected"
# The ticket never landed for a reason that may not hold next time.
TICKET_UNSENT = "unsent"
# The address would not reach the learner, so a different one is needed.
TICKET_BAD_EMAIL = "bad_email"
# What Zendesk answers when the ticket, not the caller or the URL, is the
# problem: malformed, too large, or rejected by its own validation.
REJECTION_STATUSES = frozenset(
    {
        HTTPStatus.BAD_REQUEST,
        HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
        HTTPStatus.UNPROCESSABLE_ENTITY,
    }
)


class ZendeskTokenError(Exception):
    """Minting the access token failed, so no ticket was ever posted."""


def max_filing_seconds() -> int:
    """
    Longest a file_support_ticket call can run before every request has timed
    out. Read at call time so it tracks a changed REQUESTS_TIMEOUT.
    """
    budget = settings.REQUESTS_TIMEOUT * HTTPX_TIMEOUT_PHASES * WORST_PATH_REQUESTS
    if settings.AI_TICKET_CLASSIFIER:
        # The classifier, and the re-post without routing fields after Zendesk
        # refuses them: a token mint (if the cache lost it) plus the POST.
        budget += math.ceil(settings.AI_TICKET_CLASSIFIER_TIMEOUT)
        budget += settings.REQUESTS_TIMEOUT * HTTPX_TIMEOUT_PHASES * 2
    return budget


def _outcome_is_unknown(exc: Exception) -> bool:
    """
    Say whether Zendesk may have created the ticket despite the failure.

    Callers must not report a definite failure here: a retry would duplicate
    the ticket, and telling the learner nothing was filed may be untrue.

    Only positive evidence counts, so anything unrecognised - a wrapped mint
    failure included - is read as nothing having been filed.
    """
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if status is not None:
        # Zendesk can create the ticket and still fail the response.
        return status >= HTTPStatus.INTERNAL_SERVER_ERROR
    return isinstance(exc, SENT_BUT_UNANSWERED)


def _is_rejection(exc: Exception) -> bool:
    """
    Say whether Zendesk turned the ticket down on its own merits, so sending
    the same one again gets the same answer.

    Listed rather than taken as the whole 4xx range: a 401, 403 or 404 is our
    credentials or our API URL, and a thread blocked on one would still refuse
    to file after someone had fixed it.
    """
    status = getattr(getattr(exc, "response", None), "status_code", None)
    return status in REJECTION_STATUSES


async def _get_access_token(client, *, force_refresh: bool = False) -> str:
    """
    Return a Zendesk access token, minting and caching one when needed.

    client_credentials tokens are short-lived and carry no refresh token, so the
    token is cached until just before it expires and re-minted on demand.
    """
    cache = get_django_cache()
    if not force_refresh:
        token = await cache.aget(ZENDESK_TOKEN_CACHE_KEY)
        if token:
            return token

    try:
        response = await client.post(
            f"{settings.AI_ZENDESK_API_URL.rstrip('/')}{ZENDESK_OAUTH_TOKEN_PATH}",
            json={
                "grant_type": "client_credentials",
                "client_id": settings.AI_ZENDESK_OAUTH_CLIENT_ID,
                "client_secret": settings.AI_ZENDESK_OAUTH_CLIENT_SECRET,
                "scope": ZENDESK_OAUTH_SCOPE,
                "expires_in": ZENDESK_TOKEN_LIFETIME,
            },
            timeout=settings.REQUESTS_TIMEOUT,
        )
        response.raise_for_status()
        data = response.json()
        # Zendesk does not have to send expires_in back. Falling back to the
        # lifetime we asked for keeps a filing from failing on a missing key.
        lifetime = data.get("expires_in") or ZENDESK_TOKEN_LIFETIME
        ttl = max(lifetime - ZENDESK_TOKEN_EXPIRY_MARGIN, 1)
        token = data["access_token"]
    except Exception as exc:
        # Wrapped so the 5xx or timeout from here cannot be mistaken for one
        # from the ticket POST, which may have filed in spite of it.
        raise ZendeskTokenError from exc
    await cache.aset(ZENDESK_TOKEN_CACHE_KEY, token, ttl)
    return token


async def _post_ticket(
    client, ticket_data: dict, *, idempotency_key: str = "", force_refresh: bool = False
):
    """POST the ticket with a (cached or freshly minted) access token."""
    token = await _get_access_token(client, force_refresh=force_refresh)
    headers = {"Authorization": f"Bearer {token}"}
    if idempotency_key:
        headers["Idempotency-Key"] = idempotency_key
    return await client.post(
        f"{settings.AI_ZENDESK_API_URL.rstrip('/')}{ZENDESK_TICKET_PATH}",
        json={"ticket": ticket_data},
        headers=headers,
        timeout=settings.REQUESTS_TIMEOUT,
    )


async def _put_ticket(client, ticket_id, ticket_data: dict, *, force_refresh=False):
    """PUT an update to the ticket with a (cached or freshly minted) access token."""
    token = await _get_access_token(client, force_refresh=force_refresh)
    return await client.put(
        settings.AI_ZENDESK_API_URL.rstrip("/")
        + ZENDESK_TICKET_UPDATE_PATH.format(ticket_id=ticket_id),
        json={"ticket": ticket_data},
        headers={"Authorization": f"Bearer {token}"},
        timeout=settings.REQUESTS_TIMEOUT,
    )


async def _add_learner_note(ticket_id) -> None:
    """Add what we know about the learner as an internal note."""
    details = await learner_context()
    # Explicit: a comment takes the first comment's visibility unless told
    # otherwise, and a public one would email the learner their records.
    update = {
        "comment": {
            "body": f"Learner details:\n{details}",
            "public": False,
        }
    }
    if settings.AI_ZENDESK_NOTE_AUTHOR_ID:
        update["comment"]["author_id"] = settings.AI_ZENDESK_NOTE_AUTHOR_ID
    try:
        client = get_async_http_client()
        response = await _put_ticket(client, ticket_id, update)
        if response.status_code == HTTPStatus.UNAUTHORIZED:
            response = await _put_ticket(client, ticket_id, update, force_refresh=True)
        response.raise_for_status()
    except Exception as exc:  # noqa: BLE001
        # No exc_info: frame locals hold the learner's records.
        log.warning(
            "Could not add the learner details note to Zendesk ticket %s (%s)",
            ticket_id,
            type(exc).__name__,
        )


# Strong references, or the event loop may drop a note task before it runs
_note_tasks: set[asyncio.Task] = set()


def _add_learner_note_later(ticket_id, *, email_verified: bool) -> None:
    """
    Look up the learner and note it on the ticket after the learner has their
    answer. The task copies this request's context, learner session included.
    """
    if not settings.AI_SUPPORT_LEARNER_NOTE:
        return
    if not settings.LEARNER_API_LEARN_COOKIE_NAME:
        log.warning(
            "AI_SUPPORT_LEARNER_NOTE is on but LEARNER_API_LEARN_COOKIE_NAME is "
            "empty, so ticket %s gets no learner note",
            ticket_id,
        )
        return
    if not learner_api.has_learner_session():
        # Only a signed-in request verifies the email. A signed-in learner with
        # no Learn session usually means the cookie name doesn't match the cookie.
        if email_verified:
            log.warning(
                "Ticket %s gets no learner note: the learner is signed in but "
                "sent no usable %s cookie",
                ticket_id,
                settings.LEARNER_API_LEARN_COOKIE_NAME,
            )
        return
    task = asyncio.create_task(_add_learner_note(ticket_id))
    _note_tasks.add(task)
    task.add_done_callback(_note_tasks.discard)


def _without_routing_fields(ticket_data: dict) -> dict:
    """Drop the group and Ticket Type option routing set; keep priority and Type."""
    unrouted = {key: value for key, value in ticket_data.items() if key != "group_id"}
    fields = [
        field
        for field in ticket_data.get("custom_fields", [])
        if field["id"] != settings.AI_ZENDESK_TYPE_FIELD_ID
    ]
    unrouted.pop("custom_fields", None)
    if fields:
        unrouted["custom_fields"] = fields
    return unrouted


async def _unrouted_if_refused(client, response, ticket_data: dict, thread_id: str):
    """
    File the ticket again without its routing fields if Zendesk refused it.

    Zendesk refuses the whole ticket for a group id it doesn't know (a typo in
    the admin), and may for a Ticket Type option it doesn't have, so it is
    filed without them rather than not at all. Priority and Type stay: they come
    from fixed lists Zendesk always accepts. A new key: the refused request
    created nothing to de-duplicate.
    """
    if response.status_code != HTTPStatus.UNPROCESSABLE_ENTITY:
        return response
    unrouted = _without_routing_fields(ticket_data)
    if unrouted == ticket_data:
        # Routing set nothing Zendesk could refuse, so a re-post fails the same way.
        return response
    try:
        # Field names only: the values can hold the learner's email.
        refused = sorted(response.json().get("details", {}))
    except (ValueError, AttributeError, TypeError):
        refused = []
    # The details may name a field routing didn't set; the re-post tells which.
    log.warning(
        "Zendesk refused the ticket (422, fields %s); filing it again without "
        "the routing group and Ticket Type option",
        refused,
    )
    unrouted["tags"] = [*ticket_data["tags"], ZENDESK_ROUTING_REFUSED_TAG]
    return await _post_ticket(
        client,
        unrouted,
        idempotency_key=f"{thread_id}:unrouted" if thread_id else "",
    )


def _custom_fields(
    page_url: str, name: str, username: str, routing: Routing
) -> list[dict]:
    """
    Pair each value with the field id configured for this Zendesk instance.

    Field ids are minted per instance, so an environment pointed at a different
    Zendesk has different ones and a fresh one has none at all. An unconfigured
    id is skipped rather than guessed, because Zendesk drops an id it does not
    recognise without complaint and files the ticket anyway - a guessed id
    would lose the value silently instead of failing.
    """
    return [
        {"id": field_id, "value": value}
        for field_id, value in (
            (settings.AI_ZENDESK_URL_FIELD_ID, page_url),
            (settings.AI_ZENDESK_NAME_FIELD_ID, name),
            (settings.AI_ZENDESK_USERNAME_FIELD_ID, username),
            (settings.AI_ZENDESK_TYPE_FIELD_ID, routing.type_value),
        )
        if field_id and value
    ]


def _brand_and_form() -> dict:
    """Return the configured brand and form ids, leaving off any set to 0."""
    return {
        key: value
        for key, value in (
            ("brand_id", settings.AI_ZENDESK_BRAND_ID),
            ("ticket_form_id", settings.AI_ZENDESK_TICKET_FORM_ID),
        )
        if value
    }


def _clean_user_agent(user_agent: str) -> str:
    """
    Fold the header onto one bounded line, so it stays a single User agent:
    entry instead of adding lines to the body.
    """
    collapsed = " ".join((user_agent or "").split())
    return collapsed[:MAX_USER_AGENT_LENGTH]


def _only_engine_products(user_agent: str) -> bool:
    """Say whether every product token is one Chrome or Safari sends itself."""
    products = UA_PRODUCT.findall(UA_COMMENT.sub(" ", user_agent))
    return bool(products) and set(products) <= ENGINE_PRODUCTS


def _browser_summary(user_agent: str) -> str:
    """
    Name the browser for an agent, e.g. "Chrome 131", or return "" when it is
    not one we recognise. Takes the cleaned, bounded header.
    """
    patterns = BROWSER_PATTERNS
    if _only_engine_products(user_agent):
        patterns += ENGINE_BROWSER_PATTERNS
    for name, pattern in patterns:
        match = pattern.search(user_agent)
        if match:
            return f"{name} {match.group(1)}"
    return ""


def _device_summary(user_agent: str) -> str:
    """
    Describe the device for an agent, e.g. "Phone, iOS", or return "".

    Takes the raw header, for the same reason _device_tag does.
    """
    user_agent = user_agent or ""
    kind = DEVICE_KINDS.get(_device_tag(user_agent), "")
    os_name = next(
        (name for token, name in OPERATING_SYSTEMS if token in user_agent), ""
    )
    return ", ".join(part for part in (kind, os_name) if part)


def _language(accept_language: str) -> str:
    """
    Return the browser's first language from the Accept-Language header, e.g.
    "en-US", or "" when it isn't a plain language tag.
    """
    first = re.split(r"[,;]", accept_language or "", maxsplit=1)[0].strip()
    return first if LANGUAGE_TAG.fullmatch(first) else ""


def _time_zone(name: str) -> str:
    """
    Return e.g. "Asia/Karachi (UTC+05:00)", with the offset in force now, or ""
    for a missing or unknown zone.
    """
    if not name:
        return ""
    try:
        zone = ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError, OSError):
        return ""
    return f"{name} (UTC{datetime.now(zone).strftime('%:z')})"


def _ticket_body(
    description: str,
    page_url: str,
    user_agent: str,
    accept_language: str = "",
    time_zone: str = "",
) -> str:
    """Build the body: the learner's own words, then the context we have."""
    cleaned = _clean_user_agent(user_agent)
    details = [
        f"{label}: {value}"
        for label, value in (
            ("Page", page_url),
            ("Browser", _browser_summary(cleaned)),
            ("Device", _device_summary(user_agent)),
            ("Browser language", _language(accept_language)),
            ("Time zone", _time_zone(time_zone)),
            ("User agent", cleaned),
        )
        if value
    ]
    return f"{description}\n\n" + "\n".join(details) if details else description


def _device_tag(user_agent: str) -> str:
    """
    Classify the device, or return "" when the user agent does not say.

    Takes the raw header, not the shortened one that goes in the body:
    "Mobile" sits at the end, so a truncated Android phone would lose it and
    come out as a tablet.

    Order matters, because the tokens overlap: an Android tablet is an Android
    that does not say Mobile.

    Neither "Macintosh" nor "X11" counts as desktop, because each is also what
    a tablet sends in its default desktop mode - iPadOS 13+ Safari sends macOS
    Safari's user agent, and Chrome on a large Android tablet sends the Linux
    desktop one. That costs real Macs and Linux desktops their tag, which is
    the cheaper mistake: a wrong device is worse than none.
    """
    user_agent = user_agent or ""
    if "iPad" in user_agent:
        return ZENDESK_DEVICE_TABLET_TAG
    if "Android" in user_agent:
        return (
            ZENDESK_DEVICE_MOBILE_TAG
            if "Mobile" in user_agent
            else ZENDESK_DEVICE_TABLET_TAG
        )
    if any(token in user_agent for token in ("Mobi", "iPhone", "iPod")):
        return ZENDESK_DEVICE_MOBILE_TAG
    if any(token in user_agent for token in ("Windows", "CrOS")):
        return ZENDESK_DEVICE_DESKTOP_TAG
    return ""


async def file_support_ticket(  # noqa: PLR0913
    *,
    make_subject: Callable[[], Awaitable[str]],
    description: str,
    email: str,
    page_url: str = "",
    name: str = "",
    username: str = "",
    user_agent: str = "",
    accept_language: str = "",
    time_zone: str = "",
    email_verified: bool = False,
    thread_id: str = "",
) -> dict:
    """
    Create a Zendesk ticket.

    make_subject supplies the subject alongside routing, only for a ticket that
    is posted. It must not raise.

    Returns {"reference": ...} on success. On failure, {"error": ...,
    "uncertain": ..., "reason": ...}, where uncertain means Zendesk may have
    created the ticket regardless, so the caller must neither retry nor claim
    it failed, and reason says whether retrying could ever work.
    """
    # Validated ahead of the stub return: a stub that accepts what Zendesk
    # rejects hides the bad address until the first deployed environment.
    try:
        validate_email((email or "").strip())
    except ValidationError:
        return {
            "error": (
                "That does not look like a valid email address. Ask the "
                "learner for one before filing."
            ),
            "uncertain": False,
            "reason": TICKET_BAD_EMAIL,
        }

    if settings.AI_ZENDESK_STUB_MODE:
        # Loud on purpose: the learner is told their request was filed, and
        # nothing was. A quiet stub left on in production looks like success.
        log.warning(
            "AI_ZENDESK_STUB_MODE is on - no Zendesk ticket was created, "
            "but the learner was told one was."
        )
        return {"reference": f"STUB-{uuid4().hex[:8].upper()}", "stub": True}

    body = _ticket_body(description, page_url, user_agent, accept_language, time_zone)
    tags = [ZENDESK_SUPPORT_INTAKE_TAG]
    if not email_verified:
        tags.append(ZENDESK_UNVERIFIED_REQUESTER_TAG)
        body = f"{body}\n\n{ZENDESK_UNVERIFIED_REQUESTER_NOTE}"
    device_tag = _device_tag(user_agent)
    if device_tag:
        tags.append(device_tag)

    routing, subject = await asyncio.gather(
        route_ticket(
            description,
            name=name,
            username=username,
            thread_id=thread_id,
            time_zone=time_zone,
        ),
        make_subject(),
    )
    tags.extend(routing.tags)
    custom_fields = _custom_fields(page_url, name, username, routing)

    try:
        client = get_async_http_client()
        ticket_data = {
            # The body is private for unverified requesters, but the subject goes
            # to everyone, so make_subject keeps their own words out of it.
            "subject": subject,
            "comment": {"body": body, "public": email_verified},
            "requester": {"email": email.strip(), "name": name or email.strip()},
            "tags": tags,
        }
        if custom_fields:
            ticket_data["custom_fields"] = custom_fields
        ticket_data.update(routing.ticket_fields())
        ticket_data.update(_brand_and_form())
        if thread_id:
            # Zendesk de-duplicates on the header; external_id is what lets a
            # human find the pair on an instance that does not honour it.
            ticket_data["external_id"] = thread_id
        response = await _post_ticket(client, ticket_data, idempotency_key=thread_id)
        if response.status_code == HTTPStatus.UNAUTHORIZED:
            # The cached token can be revoked before its TTL; re-mint once.
            response = await _post_ticket(
                client, ticket_data, idempotency_key=thread_id, force_refresh=True
            )
        response = await _unrouted_if_refused(client, response, ticket_data, thread_id)
        response.raise_for_status()
    except Exception as exc:  # noqa: BLE001
        uncertain = _outcome_is_unknown(exc)
        # No exc_info: the traceback's frame locals hold the learner's email and
        # their problem description, and Sentry ships frame locals by default.
        log.error(  # noqa: TRY400
            "Failed to create Zendesk support ticket (%s, status %s). May have "
            "been filed anyway: %s. Search Zendesk for external_id %s.",
            type(exc).__name__,
            getattr(getattr(exc, "response", None), "status_code", "n/a"),
            uncertain,
            thread_id or "n/a",
        )
        return {
            "error": "Could not file the support request. Please try again later.",
            "uncertain": uncertain,
            "reason": TICKET_REJECTED if _is_rejection(exc) else TICKET_UNSENT,
        }

    try:
        reference = response.json()["ticket"]["id"]
    except (ValueError, KeyError, TypeError):
        # raise_for_status already passed, so the ticket exists and only its id
        # is lost. Reported as uncertain because a retry would file a second one.
        # No exc_info, for the same reason as above: frame locals hold the
        # learner's address and their problem description.
        log.error(  # noqa: TRY400
            "Zendesk accepted the ticket (status %s) but the response carried no "
            "ticket id. Search Zendesk for external_id %s.",
            response.status_code,
            thread_id or "n/a",
        )
        return {
            "error": "Could not file the support request. Please try again later.",
            "uncertain": True,
            "reason": TICKET_UNSENT,
        }
    _add_learner_note_later(reference, email_verified=email_verified)
    return {"reference": reference, "stub": False}
