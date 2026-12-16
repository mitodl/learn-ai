"""main utilities"""

import datetime
import hashlib
import hmac
import logging
from enum import Flag, auto
from functools import wraps
from itertools import islice

from django.conf import settings
from django.utils.encoding import force_str
from django.utils.http import urlsafe_base64_decode
from django.views.decorators.cache import cache_page

log = logging.getLogger(__name__)

# This is the Django ImageField max path size
IMAGE_PATH_MAX_LENGTH = 100

# Prefix for hashed anonymous user identifiers sent to external systems.
# No colon: some callers embed the ident in Channels group names.
ANONYMOUS_IDENT_PREFIX = "anon-"


def anonymize_ident(ident: str) -> str:
    """
    Derive a stable identifier for an anonymous user, safe to send to
    external systems (LangSmith, Opik, PostHog, the LLM proxy).

    Anonymous users are otherwise identified by their Django session key,
    which is also the session cookie value - emitting it as-is would let
    anyone with access to those traces replay the cookie and take over the
    session. Keying the hash with SECRET_KEY makes it infeasible to recover
    the session key from the hash.
    """
    digest = hmac.new(
        settings.SECRET_KEY.encode(), ident.encode(), hashlib.sha256
    ).hexdigest()
    return f"{ANONYMOUS_IDENT_PREFIX}{digest}"


def cache_page_for_anonymous_users(*cache_args, **cache_kwargs):
    def inner_decorator(func):
        @wraps(func)
        def inner_function(request, *args, **kwargs):
            if not request.user.is_authenticated:
                return cache_page(*cache_args, **cache_kwargs)(func)(
                    request, *args, **kwargs
                )
            return func(request, *args, **kwargs)

        return inner_function

    return inner_decorator


def cache_page_for_all_users(*cache_args, **cache_kwargs):
    def inner_decorator(func):
        @wraps(func)
        def inner_function(request, *args, **kwargs):
            return cache_page(*cache_args, **cache_kwargs)(func)(
                request, *args, **kwargs
            )

        return inner_function

    return inner_decorator


class FeatureFlag(Flag):
    """
    FeatureFlag enum

    Members should have values of increasing powers of 2 (1, 2, 4, 8, ...)

    """

    EXAMPLE_FEATURE = auto()


def is_near_now(time):
    """
    Returns true if time is within five seconds or so of now
    Args:
        time (datetime.datetime):
            The time to test
    Returns:
        bool:
            True if near now, false otherwise
    """  # noqa: D401
    now = datetime.datetime.now(tz=datetime.UTC)
    five_seconds = datetime.timedelta(0, 5)
    return now - five_seconds < time < now + five_seconds


def now_in_utc():
    """
    Get the current time in UTC
    Returns:
        datetime.datetime: A datetime object for the current time
    """
    return datetime.datetime.now(tz=datetime.UTC)


def chunks(iterable, *, chunk_size=20):
    """
    Yields chunks of an iterable as sub lists each of max size chunk_size.

    Args:
        iterable (iterable): iterable of elements to chunk
        chunk_size (int): Max size of each sublist

    Yields:
        list: List containing a slice of list_to_chunk
    """  # noqa: D401
    chunk_size = max(1, chunk_size)
    iterable = iter(iterable)
    chunk = list(islice(iterable, chunk_size))

    while len(chunk) > 0:
        yield chunk
        chunk = list(islice(iterable, chunk_size))


def decode_value(encoded_value: str) -> str:
    """Decode a base64-encoded value with proper padding."""
    PAD_AMT = 4
    if not encoded_value:
        return ""
    padding = PAD_AMT - (len(encoded_value) % PAD_AMT)
    if padding != PAD_AMT:
        encoded_value += "=" * padding
    return force_str(urlsafe_base64_decode(encoded_value))


def format_seconds(seconds):
    """Format seconds into the most appropriate time unit"""
    td = datetime.timedelta(seconds=seconds)

    days = td.days
    hours, remainder = divmod(td.seconds, 3600)
    minutes, seconds = divmod(remainder, 60)

    if days > 0:
        return f"{days}d{f' {hours}h' if hours else ''}"
    elif hours > 0:
        return f"{hours}h{f' {minutes}m' if minutes else ''}"
    elif minutes > 0:
        return f"{minutes}m{f' {seconds}s' if seconds else ''}"
    else:
        return f"{seconds}s"
