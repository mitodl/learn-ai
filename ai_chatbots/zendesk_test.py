"""Tests for Zendesk support ticket creation."""

import asyncio
import logging
import re

import pytest
from freezegun import freeze_time
from httpx import (
    ConnectError,
    ConnectTimeout,
    HTTPStatusError,
    PoolTimeout,
    ReadError,
    ReadTimeout,
    RemoteProtocolError,
    RequestError,
    WriteError,
    WriteTimeout,
)

from ai_chatbots import learner_api, zendesk
from ai_chatbots.constants import (
    ZENDESK_DEVICE_DESKTOP_TAG,
    ZENDESK_DEVICE_MOBILE_TAG,
    ZENDESK_DEVICE_TABLET_TAG,
    ZENDESK_OAUTH_TOKEN_PATH,
    ZENDESK_ROUTING_REFUSED_TAG,
    ZENDESK_SUPPORT_INTAKE_TAG,
    ZENDESK_UNVERIFIED_REQUESTER_NOTE,
    ZENDESK_UNVERIFIED_REQUESTER_TAG,
)
from ai_chatbots.ticket_routing import Routing
from ai_chatbots.utils import get_django_cache
from ai_chatbots.zendesk import (
    HTTPX_TIMEOUT_PHASES,
    MAX_USER_AGENT_LENGTH,
    TICKET_BAD_EMAIL,
    TICKET_REJECTED,
    TICKET_UNSENT,
    ZENDESK_TOKEN_CACHE_KEY,
    ZENDESK_TOKEN_LIFETIME,
    _browser_summary,
    _device_summary,
    _language,
    _time_zone,
    file_support_ticket,
    max_filing_seconds,
)

pytestmark = pytest.mark.django_db

# Stand-ins for the per-instance field ids an environment configures.
URL_FIELD_ID = 51720932683537
NAME_FIELD_ID = 51721582949009
USERNAME_FIELD_ID = 51741744445201
BRAND_ID = 29258700000001
TICKET_FORM_ID = 29258766832411

# Real user agent strings, because the classifier is only as good as the shapes
# browsers actually send. The two desktop-mode constants are the point of the
# untagged cases: UA_IPADOS_DESKTOP_MODE is identical to UA_MAC_SAFARI, and
# UA_ANDROID_TABLET_DESKTOP_MODE is a Linux desktop string with no Android in it.
UA_WINDOWS_CHROME = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
UA_LINUX_FIREFOX = (
    "Mozilla/5.0 (X11; Linux x86_64; rv:133.0) Gecko/20100101 Firefox/133.0"
)
UA_CHROMEOS = (
    "Mozilla/5.0 (X11; CrOS x86_64 14541.0.0) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
UA_MAC_SAFARI = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 "
    "(KHTML, like Gecko) Version/18.1 Safari/605.1.15"
)
UA_IPADOS_DESKTOP_MODE = UA_MAC_SAFARI
UA_IPHONE_SAFARI = (
    "Mozilla/5.0 (iPhone; CPU iPhone OS 18_1 like Mac OS X) AppleWebKit/605.1.15 "
    "(KHTML, like Gecko) Version/18.1 Mobile/15E148 Safari/604.1"
)
# Chrome 110+ on Android sends "Android 10; K" whatever the real version and
# model are.
UA_ANDROID_PHONE_CHROME = (
    "Mozilla/5.0 (Linux; Android 10; K) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Mobile Safari/537.36"
)
UA_IPAD_SAFARI = (
    "Mozilla/5.0 (iPad; CPU OS 18_1 like Mac OS X) AppleWebKit/605.1.15 "
    "(KHTML, like Gecko) Version/18.1 Mobile/15E148 Safari/604.1"
)
UA_ANDROID_TABLET_CHROME = (
    "Mozilla/5.0 (Linux; Android 10; K) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
# An Android app's built-in browser, marked by "; wv)".
UA_ANDROID_WEBVIEW = (
    "Mozilla/5.0 (Linux; Android 14; SM-S921B Build/UP1A.231005.007; wv) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Version/4.0 Chrome/131.0.6778.81 "
    "Mobile Safari/537.36"
)
# Safari on iOS 26 reports an iOS 18 version.
UA_IPHONE_SAFARI_26 = (
    "Mozilla/5.0 (iPhone; CPU iPhone OS 18_6 like Mac OS X) AppleWebKit/605.1.15 "
    "(KHTML, like Gecko) Version/26.0 Mobile/15E148 Safari/604.1"
)
UA_IPHONE_OPERA = (
    "Mozilla/5.0 (iPhone; CPU iPhone OS 18_1 like Mac OS X) AppleWebKit/605.1.15 "
    "(KHTML, like Gecko) Version/18.0 Mobile/15E148 Safari/604.1 OPT/5.0.0"
)
UA_ANDROID_TABLET_FIREFOX = (
    "Mozilla/5.0 (Android 10; Tablet; rv:152.0) Gecko/152.0 Firefox/152.0"
)
# What Chrome sends on a tablet large enough to default to desktop mode.
UA_ANDROID_TABLET_DESKTOP_MODE = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
# Chromium-based browsers that carry a Chrome/ token besides their own.
UA_WINDOWS_EDGE = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36 Edg/131.0.0.0"
)
UA_WINDOWS_OPERA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36 OPR/116.0.0.0"
)
UA_ANDROID_SAMSUNG = (
    "Mozilla/5.0 (Linux; Android 14; SM-S921B) AppleWebKit/537.36 "
    "(KHTML, like Gecko) SamsungBrowser/27.0 Chrome/125.0.0.0 Mobile Safari/537.36"
)
# iOS browsers all run on WebKit and also send Version/ and Safari/.
UA_IPHONE_CHROME = (
    "Mozilla/5.0 (iPhone; CPU iPhone OS 18_1 like Mac OS X) AppleWebKit/605.1.15 "
    "(KHTML, like Gecko) CriOS/131.0.6778.73 Mobile/15E148 Safari/604.1"
)
UA_IPHONE_FIREFOX = (
    "Mozilla/5.0 (iPhone; CPU iPhone OS 18_1 like Mac OS X) AppleWebKit/605.1.15 "
    "(KHTML, like Gecko) FxiOS/133.0 Mobile/15E148 Safari/605.1.15"
)
# Browsers with no row of their own, which must not come out as Chrome or Safari.
UA_WINDOWS_VIVALDI = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36 Vivaldi/7.0.3495.18"
)
UA_IPHONE_DUCKDUCKGO = (
    "Mozilla/5.0 (iPhone; CPU iPhone OS 18_1 like Mac OS X) AppleWebKit/605.1.15 "
    "(KHTML, like Gecko) Version/18.1 Mobile/15E148 DuckDuckGo/7 Safari/605.1.15"
)
UA_ANDROID_STOCK_BROWSER = (
    "Mozilla/5.0 (Linux; U; Android 4.4.2; en-us; SM-G900F Build/KOT49H) "
    "AppleWebKit/534.30 (KHTML, like Gecko) Version/4.0 Mobile Safari/534.30"
)
UA_META_QUEST = (
    "Mozilla/5.0 (X11; Linux x86_64; Quest 3) AppleWebKit/537.36 "
    "(KHTML, like Gecko) OculusBrowser/35.3.0.0 SamsungBrowser/4.0 "
    "Chrome/128.0.0.0 VR Safari/537.36"
)

# A token already in the cache, so most tests file without hitting the mint
# endpoint - the common case once an environment has warmed up.
CACHED_TOKEN = "cached-zd-token"  # noqa: S105
# What the mint endpoint hands back when the cache is cold.
MINTED_TOKEN = "minted-zd-token"  # noqa: S105


@pytest.fixture
def token_cache(settings):
    """
    Point the default cache at locmem so the token actually persists.

    The test default cache is a no-op DummyCache, which would make the
    mint-and-cache behaviour untestable.
    """
    settings.CELERY_BROKER_URL = ""
    settings.CACHES = {
        **settings.CACHES,
        "default": {
            "BACKEND": "django.core.cache.backends.locmem.LocMemCache",
            "LOCATION": "zendesk-token-test",
        },
    }
    cache = get_django_cache()
    cache.clear()
    return cache


@pytest.fixture
def zendesk_ticket_settings(settings, token_cache):
    """Stub mode off, OAuth client configured, a token already cached."""
    settings.AI_ZENDESK_STUB_MODE = False
    settings.AI_ZENDESK_API_URL = "https://mitlearn.zendesk.com"
    settings.AI_ZENDESK_OAUTH_CLIENT_ID = "mit_odl_support"
    settings.AI_ZENDESK_OAUTH_CLIENT_SECRET = "zdsecret"  # noqa: S105
    settings.AI_ZENDESK_URL_FIELD_ID = URL_FIELD_ID
    settings.AI_ZENDESK_NAME_FIELD_ID = NAME_FIELD_ID
    settings.AI_ZENDESK_USERNAME_FIELD_ID = USERNAME_FIELD_ID
    settings.AI_ZENDESK_BRAND_ID = BRAND_ID
    settings.AI_ZENDESK_TICKET_FORM_ID = TICKET_FORM_ID
    token_cache.set(ZENDESK_TOKEN_CACHE_KEY, CACHED_TOKEN, 300)
    return settings


def _response(mocker, json_body, status_code=200):
    """Build a stand-in httpx response for the async client mock."""
    response = mocker.Mock()
    response.json.return_value = json_body
    response.status_code = status_code
    response.raise_for_status = mocker.Mock()
    return response


def _failing_response(mocker, status_code):
    """Build a response that raises from raise_for_status, as httpx's does."""
    response = _response(mocker, {}, status_code=status_code)
    response.raise_for_status.side_effect = HTTPStatusError(
        f"server said {status_code}", request=mocker.Mock(), response=response
    )
    return response


# Zendesk documents expires_in as not mandatory, so a mint response without it
# is a shape the real API is allowed to return.
NO_EXPIRES_IN = object()


def _mock_zendesk_client(mocker, *, ticket_responses, expires_in=1799):
    """
    Patch the async client so mint POSTs and ticket POSTs get separate replies.

    ``ticket_responses`` is consumed in order, so a test can hand back a 401
    first and a success second to exercise the re-mint path.
    """
    mint_body = {
        "access_token": MINTED_TOKEN,
        "token_type": "bearer",
        "scope": "tickets:write users:write",
    }
    if expires_in is not NO_EXPIRES_IN:
        mint_body["expires_in"] = expires_in
    mint_response = _response(mocker, mint_body)
    ticket_iter = iter(ticket_responses)

    async def post(url, *_args, **_kwargs):
        if url.endswith(ZENDESK_OAUTH_TOKEN_PATH):
            return mint_response
        return next(ticket_iter)

    client = mocker.Mock()
    client.post = mocker.AsyncMock(side_effect=post)
    mocker.patch("ai_chatbots.zendesk.get_async_http_client", return_value=client)
    return client


async def _video_will_not_play():
    return "Video will not play"


def _ticket_args(**overrides):
    args = {
        "make_subject": _video_will_not_play,
        "description": "The week 3 video just spins.",
        "email": "learner@example.com",
        "page_url": "https://learn.mit.edu/week-3",
    }
    args.update(overrides)
    return args


async def test_file_support_ticket_stub_reference_is_visibly_fake(settings, mocker):
    """Stub mode must not look like a real ticket number, and must not call out."""
    settings.AI_ZENDESK_STUB_MODE = True
    client = mocker.patch("ai_chatbots.zendesk.get_async_http_client")

    result = await file_support_ticket(**_ticket_args())

    assert re.fullmatch(r"STUB-[0-9A-F]{8}", result["reference"]), result["reference"]
    assert result["stub"] is True
    client.assert_not_called()


async def test_file_support_ticket_stub_warns(settings, caplog):
    """
    Nothing downstream reads the "stub" flag, so a stub left on in production is
    invisible: the learner is told a ticket exists and no one is looking at one.
    """
    settings.AI_ZENDESK_STUB_MODE = True

    with caplog.at_level(logging.WARNING, logger="ai_chatbots.zendesk"):
        await file_support_ticket(**_ticket_args())

    assert "AI_ZENDESK_STUB_MODE" in caplog.text


async def test_file_support_ticket_stub_references_differ(settings):
    """A constant reference reads as a real ticket id the second time you see it."""
    settings.AI_ZENDESK_STUB_MODE = True

    first = await file_support_ticket(**_ticket_args())
    second = await file_support_ticket(**_ticket_args())

    assert first["reference"] != second["reference"]


async def test_file_support_ticket_stub_still_rejects_a_bad_email(settings):
    """
    Stub mode is the local path, so an address it accepts and the real path
    rejects is a bug that only shows up once deployed.
    """
    settings.AI_ZENDESK_STUB_MODE = True

    result = await file_support_ticket(**_ticket_args(email="not-an-address"))

    assert "error" in result
    assert "reference" not in result


async def test_file_support_ticket_posts_to_zendesk(
    zendesk_ticket_settings, mock_httpx_async_client
):
    """A real ticket returns the Zendesk id, tags itself, and carries the page URL."""
    mock_patch = mock_httpx_async_client(
        {"ticket": {"id": 4821}},
        patch_path="ai_chatbots.zendesk.get_async_http_client",
    )

    result = await file_support_ticket(**_ticket_args(), email_verified=True)

    assert result == {"reference": 4821, "stub": False}

    client = mock_patch.return_value
    client.post.assert_called_once()
    args, kwargs = client.post.call_args
    assert args[0] == "https://mitlearn.zendesk.com/api/v2/tickets.json"
    ticket = kwargs["json"]["ticket"]
    assert ticket["subject"] == "Video will not play"
    assert ticket["requester"]["email"] == "learner@example.com"
    assert "tim_support_intake" in ticket["tags"]
    assert "https://learn.mit.edu/week-3" in ticket["comment"]["body"]
    # OAuth bearer, not basic auth: Zendesk removes API tokens on 2027-04-30.
    assert kwargs["headers"]["Authorization"] == f"Bearer {CACHED_TOKEN}"
    assert "auth" not in kwargs


@pytest.mark.parametrize("bad_email", ["", "   ", "not-an-email", "nobody@"])
async def test_file_support_ticket_refuses_bad_email(
    zendesk_ticket_settings, mock_httpx_async_client, bad_email
):
    """Filing a ticket nobody can reply to is worse than not filing one."""
    mock_patch = mock_httpx_async_client(
        {"ticket": {"id": 1}},
        patch_path="ai_chatbots.zendesk.get_async_http_client",
    )

    result = await file_support_ticket(**_ticket_args(email=bad_email))

    assert "error" in result
    assert "reference" not in result
    assert result["reason"] == TICKET_BAD_EMAIL
    mock_patch.return_value.post.assert_not_called()


async def test_file_support_ticket_returns_error_on_zendesk_failure(
    zendesk_ticket_settings, mock_httpx_async_client
):
    """A Zendesk outage must not produce an invented reference number."""
    mock_patch = mock_httpx_async_client(
        {},
        patch_path="ai_chatbots.zendesk.get_async_http_client",
    )
    mock_patch.return_value.post.side_effect = RequestError("zendesk is down")

    result = await file_support_ticket(**_ticket_args())

    assert "error" in result
    assert "reference" not in result


@pytest.mark.parametrize(
    "json_body",
    [
        # A proxy or WAF answering 200 with its own HTML, so .json() raises.
        ValueError("not json"),
        # Shapes the key walk cannot survive.
        {},
        {"ticket": {}},
        {"ticket": None},
        [],
    ],
)
async def test_file_support_ticket_is_unsure_when_the_id_is_unreadable(
    zendesk_ticket_settings, mocker, json_body
):
    """
    raise_for_status has already passed, so the ticket exists. Reporting that as
    a plain failure invites the retry that files the second one.
    """
    response = _response(mocker, None)
    if isinstance(json_body, Exception):
        response.json.side_effect = json_body
    else:
        response.json.return_value = json_body
    _mock_zendesk_client(mocker, ticket_responses=[response])

    result = await file_support_ticket(**_ticket_args(thread_id="thread-abc"))

    assert "reference" not in result
    assert result["uncertain"] is True
    assert result["reason"] == TICKET_UNSENT


async def test_file_support_ticket_unreadable_id_log_points_at_the_thread(
    zendesk_ticket_settings, mocker, caplog
):
    """The external_id is the only way a human finds the ticket we lost."""
    response = _response(mocker, {})
    _mock_zendesk_client(mocker, ticket_responses=[response])

    with caplog.at_level(logging.ERROR, logger="ai_chatbots.zendesk"):
        await file_support_ticket(**_ticket_args(thread_id="thread-abc"))

    assert "thread-abc" in caplog.text
    assert "learner@example.com" not in caplog.text


async def test_file_support_ticket_failure_log_carries_no_learner_pii(
    zendesk_ticket_settings, mock_httpx_async_client, caplog
):
    """
    Sentry ships frame locals by default, so log.exception here would attach the
    learner's address and their problem description to the event.
    """
    mock_patch = mock_httpx_async_client(
        {},
        patch_path="ai_chatbots.zendesk.get_async_http_client",
    )
    mock_patch.return_value.post.side_effect = RequestError("zendesk is down")

    with caplog.at_level(logging.ERROR, logger="ai_chatbots.zendesk"):
        await file_support_ticket(**_ticket_args())

    assert "RequestError" in caplog.text
    assert "learner@example.com" not in caplog.text
    assert not any(record.exc_info for record in caplog.records)


@pytest.mark.parametrize("page_url", ["", None])
async def test_file_support_ticket_without_page_url(
    zendesk_ticket_settings, mock_httpx_async_client, page_url
):
    """A surface that sends no page URL must still be able to file."""
    mock_patch = mock_httpx_async_client(
        {"ticket": {"id": 77}},
        patch_path="ai_chatbots.zendesk.get_async_http_client",
    )

    result = await file_support_ticket(
        **_ticket_args(page_url=page_url, email_verified=True)
    )

    assert result == {"reference": 77, "stub": False}
    _, kwargs = mock_patch.return_value.post.call_args
    assert kwargs["json"]["ticket"]["comment"]["body"] == "The week 3 video just spins."


async def test_file_support_ticket_fills_the_zendesk_custom_fields(
    zendesk_ticket_settings, mock_httpx_async_client
):
    """
    Support filters and views read the url and name ticket fields, which Zendesk
    only populates from the custom_fields array - top level keys are dropped.
    """
    mock_patch = mock_httpx_async_client(
        {"ticket": {"id": 4821}},
        patch_path="ai_chatbots.zendesk.get_async_http_client",
    )

    await file_support_ticket(**_ticket_args(name="Ada Lovelace"))

    _, kwargs = mock_patch.return_value.post.call_args
    ticket = kwargs["json"]["ticket"]
    assert ticket["custom_fields"] == [
        {"id": URL_FIELD_ID, "value": "https://learn.mit.edu/week-3"},
        {"id": NAME_FIELD_ID, "value": "Ada Lovelace"},
    ]
    assert ticket["requester"] == {
        "email": "learner@example.com",
        "name": "Ada Lovelace",
    }


async def test_file_support_ticket_fills_the_zendesk_username_custom_field(
    zendesk_ticket_settings, mock_httpx_async_client
):
    """
    The username is the account handle, kept as its own custom field so it
    survives even when the requester name above is a display name instead.
    """
    mock_patch = mock_httpx_async_client(
        {"ticket": {"id": 4821}},
        patch_path="ai_chatbots.zendesk.get_async_http_client",
    )

    await file_support_ticket(**_ticket_args(name="Ada Lovelace", username="ada"))

    _, kwargs = mock_patch.return_value.post.call_args
    ticket = kwargs["json"]["ticket"]
    assert ticket["custom_fields"] == [
        {"id": URL_FIELD_ID, "value": "https://learn.mit.edu/week-3"},
        {"id": NAME_FIELD_ID, "value": "Ada Lovelace"},
        {"id": USERNAME_FIELD_ID, "value": "ada"},
    ]


async def test_file_support_ticket_names_the_requester_by_email_when_unknown(
    zendesk_ticket_settings, mock_httpx_async_client
):
    """An anonymous learner gives us no name, so the address is all support gets."""
    mock_patch = mock_httpx_async_client(
        {"ticket": {"id": 4821}},
        patch_path="ai_chatbots.zendesk.get_async_http_client",
    )

    await file_support_ticket(**_ticket_args())

    _, kwargs = mock_patch.return_value.post.call_args
    ticket = kwargs["json"]["ticket"]
    assert ticket["requester"]["name"] == "learner@example.com"
    assert ticket["custom_fields"] == [
        {"id": URL_FIELD_ID, "value": "https://learn.mit.edu/week-3"}
    ]


async def test_file_support_ticket_omits_empty_custom_fields(
    zendesk_ticket_settings, mock_httpx_async_client
):
    """Zendesk rejects a custom field sent with an empty value."""
    mock_patch = mock_httpx_async_client(
        {"ticket": {"id": 4821}},
        patch_path="ai_chatbots.zendesk.get_async_http_client",
    )

    await file_support_ticket(**_ticket_args(page_url="", name=""))

    _, kwargs = mock_patch.return_value.post.call_args
    assert "custom_fields" not in kwargs["json"]["ticket"]


async def test_file_support_ticket_sets_the_brand_and_form(
    zendesk_ticket_settings, mock_httpx_async_client
):
    """
    Without a brand the ticket takes the account default, not the brand CS
    routes and answers intake tickets on.
    """
    mock_patch = mock_httpx_async_client(
        {"ticket": {"id": 4821}},
        patch_path="ai_chatbots.zendesk.get_async_http_client",
    )

    await file_support_ticket(**_ticket_args())

    _, kwargs = mock_patch.return_value.post.call_args
    assert kwargs["json"]["ticket"]["brand_id"] == BRAND_ID
    assert kwargs["json"]["ticket"]["ticket_form_id"] == TICKET_FORM_ID


async def test_file_support_ticket_omits_an_unconfigured_brand_and_form(
    zendesk_ticket_settings, mock_httpx_async_client
):
    zendesk_ticket_settings.AI_ZENDESK_BRAND_ID = 0
    zendesk_ticket_settings.AI_ZENDESK_TICKET_FORM_ID = 0
    mock_patch = mock_httpx_async_client(
        {"ticket": {"id": 4821}},
        patch_path="ai_chatbots.zendesk.get_async_http_client",
    )

    await file_support_ticket(**_ticket_args())

    _, kwargs = mock_patch.return_value.post.call_args
    assert "brand_id" not in kwargs["json"]["ticket"]
    assert "ticket_form_id" not in kwargs["json"]["ticket"]


async def test_file_support_ticket_omits_unconfigured_custom_fields(
    zendesk_ticket_settings, mock_httpx_async_client
):
    """
    Field ids are minted per Zendesk instance. An environment pointed at one
    that has no such field must still file, and must leave the id off rather
    than guess it: Zendesk drops an unrecognised id silently, so a guess loses
    the value with no error to notice.
    """
    zendesk_ticket_settings.AI_ZENDESK_URL_FIELD_ID = 0
    zendesk_ticket_settings.AI_ZENDESK_NAME_FIELD_ID = 0
    zendesk_ticket_settings.AI_ZENDESK_USERNAME_FIELD_ID = 0
    mock_patch = mock_httpx_async_client(
        {"ticket": {"id": 4821}},
        patch_path="ai_chatbots.zendesk.get_async_http_client",
    )

    result = await file_support_ticket(
        **_ticket_args(name="Ada Lovelace", username="ada")
    )

    assert result == {"reference": 4821, "stub": False}
    _, kwargs = mock_patch.return_value.post.call_args
    assert "custom_fields" not in kwargs["json"]["ticket"]


@pytest.mark.parametrize("email_verified", [True, False])
async def test_file_support_ticket_says_in_the_body_who_vouched_for_the_requester(
    zendesk_ticket_settings, mock_httpx_async_client, email_verified
):
    """
    The name, username and email fields read identically whether a session
    vouched for them or the learner typed them into a public chat box. An
    agent about to act on the ticket reads the body, not the tag list.
    """
    mock_patch = mock_httpx_async_client(
        {"ticket": {"id": 4821}},
        patch_path="ai_chatbots.zendesk.get_async_http_client",
    )

    await file_support_ticket(
        **_ticket_args(
            name="Ada Lovelace", username="ada", email_verified=email_verified
        )
    )

    _, kwargs = mock_patch.return_value.post.call_args
    body = kwargs["json"]["ticket"]["comment"]["body"]
    assert (ZENDESK_UNVERIFIED_REQUESTER_NOTE in body) is not email_verified
    assert "The week 3 video just spins." in body


async def test_file_support_ticket_keys_the_ticket_to_the_thread(
    zendesk_ticket_settings, mock_httpx_async_client
):
    """
    Nothing local can tell a lost response from a refused one, so a retry after
    a timeout would file twice. Zendesk has to be the one to say it already has
    this ticket, and external_id is what lets a human find the pair if it does
    not.
    """
    mock_patch = mock_httpx_async_client(
        {"ticket": {"id": 4821}},
        patch_path="ai_chatbots.zendesk.get_async_http_client",
    )

    await file_support_ticket(**_ticket_args(thread_id="thread-abc"))

    _, kwargs = mock_patch.return_value.post.call_args
    assert kwargs["headers"]["Idempotency-Key"] == "thread-abc"
    assert kwargs["json"]["ticket"]["external_id"] == "thread-abc"


async def test_file_support_ticket_without_a_thread_id(
    zendesk_ticket_settings, mock_httpx_async_client
):
    """An empty key is not a key, and Zendesk rejects a ticket over a bad one."""
    mock_patch = mock_httpx_async_client(
        {"ticket": {"id": 4821}},
        patch_path="ai_chatbots.zendesk.get_async_http_client",
    )

    await file_support_ticket(**_ticket_args())

    _, kwargs = mock_patch.return_value.post.call_args
    assert "Idempotency-Key" not in kwargs["headers"]
    assert "external_id" not in kwargs["json"]["ticket"]


async def test_file_support_ticket_reuses_the_key_on_the_401_retry(
    zendesk_ticket_settings, mocker
):
    """
    The re-mint posts the same ticket a second time. A fresh key there would be
    a second ticket on the one occasion we know the first POST was not applied.
    """
    client = _mock_zendesk_client(
        mocker,
        ticket_responses=[
            _response(mocker, {}, status_code=401),
            _response(mocker, {"ticket": {"id": 4821}}),
        ],
    )

    await file_support_ticket(**_ticket_args(thread_id="thread-abc"))

    keys = [
        call.kwargs["headers"]["Idempotency-Key"]
        for call in client.post.call_args_list
        if call.args[0].endswith("/api/v2/tickets.json")
    ]
    assert keys == ["thread-abc", "thread-abc"]


@pytest.mark.parametrize(
    ("status_code", "uncertain"),
    [(500, True), (502, True), (503, True), (400, False), (422, False)],
)
async def test_file_support_ticket_says_whether_zendesk_may_have_filed_it(
    zendesk_ticket_settings, mocker, status_code, uncertain
):
    """
    Zendesk can create the ticket and still fail the response, so a 5xx leaves
    the outcome unknown. A rejection created nothing and is a plain failure.
    """
    _mock_zendesk_client(
        mocker, ticket_responses=[_failing_response(mocker, status_code)]
    )

    result = await file_support_ticket(**_ticket_args())

    assert "reference" not in result
    assert result["uncertain"] is uncertain


@pytest.mark.parametrize(
    ("status_code", "reason"),
    [
        (400, TICKET_REJECTED),
        (413, TICKET_REJECTED),
        (422, TICKET_REJECTED),
        # Our credentials and our API URL. Blocking the thread on one of these
        # would keep refusing to file after someone had fixed it.
        (401, TICKET_UNSENT),
        (403, TICKET_UNSENT),
        (404, TICKET_UNSENT),
        # About when we asked, not what we asked for.
        (429, TICKET_UNSENT),
        (500, TICKET_UNSENT),
        (503, TICKET_UNSENT),
    ],
)
async def test_file_support_ticket_says_whether_sending_it_again_could_work(
    zendesk_ticket_settings, mocker, status_code, reason
):
    """
    A caller offering a retry needs to know the difference between a ticket
    Zendesk will never take and one it could not take just now.
    """
    _mock_zendesk_client(
        mocker,
        ticket_responses=[
            _failing_response(mocker, status_code),
            _failing_response(mocker, status_code),
        ],
    )

    result = await file_support_ticket(**_ticket_args())

    assert result["reason"] == reason


@pytest.mark.parametrize(
    ("error", "uncertain"),
    [
        (ReadTimeout("zendesk took too long"), True),
        # The request was written and the reply never came back whole. A
        # timeout is not the only way that happens.
        (ReadError("connection reset reading the reply"), True),
        (RemoteProtocolError("zendesk hung up mid-response"), True),
        # The connection was up and the body was going out, so Zendesk may
        # have had all of it before the write broke.
        (WriteTimeout("could not push the ticket out"), True),
        (WriteError("connection reset writing the ticket"), True),
        (ConnectTimeout("never reached zendesk"), False),
        (PoolTimeout("no connection free"), False),
        (ConnectError("dns failure"), False),
        (RequestError("zendesk is down"), False),
    ],
)
async def test_file_support_ticket_says_a_lost_reply_is_not_a_refusal(
    zendesk_ticket_settings, mock_httpx_async_client, error, uncertain
):
    """
    A failure that needed the connection up and the request going out leaves a
    ticket that may exist. A connect or pool failure never put it on the wire.
    """
    mock_patch = mock_httpx_async_client(
        {},
        patch_path="ai_chatbots.zendesk.get_async_http_client",
    )
    mock_patch.return_value.post.side_effect = error

    result = await file_support_ticket(**_ticket_args())

    assert result["uncertain"] is uncertain


async def test_file_support_ticket_is_sure_it_failed_when_the_mint_times_out(
    zendesk_ticket_settings, token_cache, mocker
):
    """
    A timeout minting the token happens before any ticket is posted, so there
    is nothing on Zendesk's side to be unsure about.
    """
    token_cache.delete(ZENDESK_TOKEN_CACHE_KEY)
    client = mocker.Mock()
    client.post = mocker.AsyncMock(side_effect=ReadTimeout("mint took too long"))
    mocker.patch("ai_chatbots.zendesk.get_async_http_client", return_value=client)

    result = await file_support_ticket(**_ticket_args())

    assert result["uncertain"] is False


@pytest.mark.parametrize(
    ("email_verified", "expect_tag"), [(True, False), (False, True)]
)
async def test_file_support_ticket_tags_an_unverified_requester(
    zendesk_ticket_settings, mock_httpx_async_client, email_verified, expect_tag
):
    """
    A surface learn-ai holds no session for just asserts who the learner is, and
    so does anyone typing an address into the chat. Support sees a name on the
    ticket either way, so the ticket has to say which one it is.
    """
    mock_patch = mock_httpx_async_client(
        {"ticket": {"id": 4821}},
        patch_path="ai_chatbots.zendesk.get_async_http_client",
    )

    await file_support_ticket(**_ticket_args(), email_verified=email_verified)

    _, kwargs = mock_patch.return_value.post.call_args
    tags = kwargs["json"]["ticket"]["tags"]
    assert (ZENDESK_UNVERIFIED_REQUESTER_TAG in tags) is expect_tag
    assert ZENDESK_SUPPORT_INTAKE_TAG in tags


LEARNER_DETAILS = "Username: jane-learner\nCourses: none"


@pytest.fixture
def learner_note(mocker, zendesk_ticket_settings, mock_httpx_async_client):
    """Set up a signed-in learner with details to note, and a client that takes a PUT."""
    zendesk_ticket_settings.AI_SUPPORT_LEARNER_NOTE = True
    zendesk_ticket_settings.LEARNER_API_LEARN_COOKIE_NAME = "learn_session"
    mocker.patch.object(zendesk.learner_api, "has_learner_session", return_value=True)
    details = mocker.patch.object(
        zendesk, "learner_context", mocker.AsyncMock(return_value=LEARNER_DETAILS)
    )
    client = mock_httpx_async_client(
        {"ticket": {"id": 4821}},
        patch_path="ai_chatbots.zendesk.get_async_http_client",
    ).return_value
    client.put = mocker.AsyncMock(return_value=_response(mocker, {}))
    return mocker.Mock(details=details, client=client)


async def _notes_done():
    await asyncio.gather(*zendesk._note_tasks)  # noqa: SLF001


async def test_file_support_ticket_adds_learner_details_as_an_internal_note(
    learner_note,
):
    """The learner's records go in a private comment, never the emailed body."""
    result = await file_support_ticket(**_ticket_args(email_verified=True))
    await _notes_done()

    assert result["reference"] == 4821
    args, kwargs = learner_note.client.put.call_args
    assert args[0] == "https://mitlearn.zendesk.com/api/v2/tickets/4821.json"
    assert kwargs["json"] == {
        "ticket": {
            "comment": {
                "body": f"Learner details:\n{LEARNER_DETAILS}",
                "public": False,
            }
        }
    }
    assert kwargs["headers"] == {"Authorization": f"Bearer {CACHED_TOKEN}"}
    _, post_kwargs = learner_note.client.post.call_args
    assert "jane-learner" not in str(post_kwargs["json"])


async def test_learner_note_is_written_by_the_configured_author(settings, learner_note):
    """AI_ZENDESK_NOTE_AUTHOR_ID names the note's author; the note stays private."""
    settings.AI_ZENDESK_NOTE_AUTHOR_ID = 29388873338523

    await file_support_ticket(**_ticket_args())
    await _notes_done()

    _, kwargs = learner_note.client.put.call_args
    assert kwargs["json"]["ticket"]["comment"] == {
        "body": f"Learner details:\n{LEARNER_DETAILS}",
        "public": False,
        "author_id": 29388873338523,
    }


async def test_file_support_ticket_does_not_wait_for_the_learner_note(
    learner_note,
):
    """The learner hears back once the ticket exists, before the lookups finish."""
    lookups_done = asyncio.Event()

    async def slow_details():
        await lookups_done.wait()
        return LEARNER_DETAILS

    learner_note.details.side_effect = slow_details

    # Fails instead of hanging if filing ever waits on the note
    async with asyncio.timeout(1):
        result = await file_support_ticket(**_ticket_args())

    assert result["reference"] == 4821
    learner_note.client.put.assert_not_called()
    lookups_done.set()
    await _notes_done()
    learner_note.client.put.assert_awaited_once()


@pytest.mark.parametrize(("enabled", "signed_in"), [(True, False), (False, True)])
async def test_file_support_ticket_adds_no_note_without_a_session_or_the_setting(
    settings, learner_note, enabled, signed_in
):
    """No session or AI_SUPPORT_LEARNER_NOTE off skips the lookups and the note."""
    settings.AI_SUPPORT_LEARNER_NOTE = enabled
    zendesk.learner_api.has_learner_session.return_value = signed_in

    await file_support_ticket(**_ticket_args())
    await _notes_done()

    learner_note.details.assert_not_called()
    learner_note.client.put.assert_not_called()


async def test_file_support_ticket_warns_when_the_learn_cookie_name_is_empty(
    settings, learner_note, caplog
):
    """With no cookie name no ticket can get a note, so each filing says why."""
    settings.LEARNER_API_LEARN_COOKIE_NAME = ""

    with caplog.at_level(logging.WARNING, logger="ai_chatbots.zendesk"):
        await file_support_ticket(**_ticket_args())
    await _notes_done()

    assert "LEARNER_API_LEARN_COOKIE_NAME is empty, so ticket 4821" in caplog.text
    learner_note.details.assert_not_called()
    learner_note.client.put.assert_not_called()


@pytest.mark.parametrize("email_verified", [True, False])
async def test_file_support_ticket_warns_when_a_signed_in_learner_has_no_session(
    learner_note, caplog, email_verified
):
    """Signed in with no Learn session points at a wrong cookie name; anonymous doesn't."""
    zendesk.learner_api.has_learner_session.return_value = False

    with caplog.at_level(logging.WARNING, logger="ai_chatbots.zendesk"):
        await file_support_ticket(**_ticket_args(email_verified=email_verified))
    await _notes_done()

    warning = (
        "Ticket 4821 gets no learner note: the learner is signed in but sent no "
        "usable learn_session cookie"
    )
    assert (warning in caplog.text) is email_verified
    learner_note.details.assert_not_called()


async def test_learner_note_keeps_the_session_after_the_request_ends(
    mocker, settings, zendesk_ticket_settings, mock_httpx_async_client
):
    """The note task runs after the request resets its session, with its own copy."""
    settings.AI_SUPPORT_LEARNER_NOTE = True
    settings.LEARNER_API_LEARN_COOKIE_NAME = "learn_session"
    seen = []

    async def details():
        seen.append(learner_api.has_learner_session())
        return LEARNER_DETAILS

    mocker.patch.object(zendesk, "learner_context", details)
    client = mock_httpx_async_client(
        {"ticket": {"id": 4821}},
        patch_path="ai_chatbots.zendesk.get_async_http_client",
    ).return_value
    client.put = mocker.AsyncMock(return_value=_response(mocker, {}))
    scope = {
        "user": mocker.Mock(is_authenticated=True),
        "cookies": {"learn_session": "learn-1"},
    }

    with learner_api.forwarded_learner_session(scope):
        await file_support_ticket(**_ticket_args())
    assert not learner_api.has_learner_session()
    await _notes_done()

    assert seen == [True]
    client.put.assert_awaited_once()


async def test_file_support_ticket_adds_no_note_when_filing_fails(mocker, learner_note):
    """No ticket, nothing to note on."""
    learner_note.client.post.return_value = _response(mocker, {}, status_code=500)
    learner_note.client.post.return_value.raise_for_status.side_effect = (
        HTTPStatusError(
            "boom",
            request=mocker.Mock(),
            response=learner_note.client.post.return_value,
        )
    )

    await file_support_ticket(**_ticket_args())
    await _notes_done()

    learner_note.details.assert_not_called()


async def test_learner_note_retries_once_with_a_fresh_token(mocker, learner_note):
    """A revoked cached token is re-minted, as for the ticket POST."""
    learner_note.client.put.side_effect = [
        _response(mocker, {}, status_code=401),
        _response(mocker, {}),
    ]
    minted = mocker.patch.object(
        zendesk, "_get_access_token", mocker.AsyncMock(return_value="token")
    )

    await file_support_ticket(**_ticket_args())
    await _notes_done()

    assert learner_note.client.put.await_count == 2
    assert minted.call_args_list[-1].kwargs == {"force_refresh": True}


async def test_learner_note_failure_is_logged_without_details(
    mocker, caplog, learner_note
):
    """A failed note leaves the ticket as filed, and logs no learner records."""
    learner_note.client.put.side_effect = ConnectError("down")

    with caplog.at_level(logging.WARNING):
        result = await file_support_ticket(**_ticket_args())
        await _notes_done()

    assert result["reference"] == 4821
    assert "4821" in caplog.text
    assert "jane-learner" not in caplog.text


async def test_file_support_ticket_puts_the_browser_in_the_body(
    zendesk_ticket_settings, mock_httpx_async_client
):
    """An agent needs the browser without emailing the learner to ask for it."""
    mock_patch = mock_httpx_async_client(
        {"ticket": {"id": 4821}},
        patch_path="ai_chatbots.zendesk.get_async_http_client",
    )

    await file_support_ticket(
        **_ticket_args(email_verified=True), user_agent=UA_WINDOWS_CHROME
    )

    _, kwargs = mock_patch.return_value.post.call_args
    body = kwargs["json"]["ticket"]["comment"]["body"]
    assert body == (
        "The week 3 video just spins."
        "\n\nPage: https://learn.mit.edu/week-3"
        "\nBrowser: Chrome 131"
        "\nDevice: Desktop, Windows 10 or 11"
        f"\nUser agent: {UA_WINDOWS_CHROME}"
    )


async def test_file_support_ticket_puts_the_language_in_the_body(
    zendesk_ticket_settings, mock_httpx_async_client
):
    """The browser's language sits with the other browser details."""
    mock_patch = mock_httpx_async_client(
        {"ticket": {"id": 4821}},
        patch_path="ai_chatbots.zendesk.get_async_http_client",
    )

    await file_support_ticket(
        **_ticket_args(email_verified=True),
        user_agent=UA_WINDOWS_CHROME,
        accept_language="fr-CA,fr;q=0.9,en;q=0.8",
    )

    _, kwargs = mock_patch.return_value.post.call_args
    body = kwargs["json"]["ticket"]["comment"]["body"]
    assert "\nDevice: Desktop, Windows 10 or 11\nBrowser language: fr-CA\n" in body


@pytest.mark.parametrize(
    ("accept_language", "expected"),
    [
        ("en-US,en;q=0.9", "en-US"),
        ("fr", "fr"),
        ("de;q=0.8", "de"),
        ("", ""),
        (None, ""),
        (" , ", ""),
        ("*", ""),
        ("x" * 35, "x" * 35),
        ("x" * 36, ""),
        ("en-US\nPage: https://evil.example", ""),
    ],
)
def test_language(accept_language, expected):
    """The first language tag only; an over-long tag or anything else is dropped."""
    assert _language(accept_language) == expected


@pytest.mark.parametrize(
    ("name", "now", "expected"),
    [
        ("Asia/Karachi", "2026-07-01T12:00:00Z", "Asia/Karachi (UTC+05:00)"),
        ("Asia/Karachi", "2026-12-21T12:00:00Z", "Asia/Karachi (UTC+05:00)"),
        ("Asia/Kolkata", "2026-07-01T12:00:00Z", "Asia/Kolkata (UTC+05:30)"),
        ("UTC", "2026-12-21T12:00:00Z", "UTC (UTC+00:00)"),
        ("America/New_York", "2026-07-01T12:00:00Z", "America/New_York (UTC-04:00)"),
        ("America/New_York", "2026-12-21T12:00:00Z", "America/New_York (UTC-05:00)"),
        ("", "2026-12-21T12:00:00Z", ""),
        # Unknown names are dropped, so a caller that skips the serializer
        # still files.
        ("Not/AZone", "2026-12-21T12:00:00Z", ""),
        ("../../etc/hosts", "2026-12-21T12:00:00Z", ""),
        # Too long for a file name: OSError on Linux.
        ("x" * 5000, "2026-12-21T12:00:00Z", ""),
    ],
)
def test_time_zone(name, now, expected):
    """The offset is the one in force when the ticket is filed."""
    with freeze_time(now):
        assert _time_zone(name) == expected


@pytest.mark.freeze_time("2026-12-21T12:00:00Z")
async def test_file_support_ticket_puts_the_time_zone_in_the_body(
    zendesk_ticket_settings, mock_httpx_async_client
):
    """The time zone the bot was given reaches the ticket."""
    mock_patch = mock_httpx_async_client(
        {"ticket": {"id": 4821}},
        patch_path="ai_chatbots.zendesk.get_async_http_client",
    )

    await file_support_ticket(
        **_ticket_args(email_verified=True),
        user_agent=UA_WINDOWS_CHROME,
        accept_language="en-US",
        time_zone="Asia/Kolkata",
    )

    _, kwargs = mock_patch.return_value.post.call_args
    body = kwargs["json"]["ticket"]["comment"]["body"]
    assert (
        "\nBrowser language: en-US\nTime zone: Asia/Kolkata (UTC+05:30)\nUser agent: "
        in body
    )


@pytest.mark.parametrize("user_agent", ["", None])
async def test_file_support_ticket_without_a_user_agent(
    zendesk_ticket_settings, mock_httpx_async_client, user_agent
):
    """No header means no line and no tag, rather than a blank or a guess."""
    mock_patch = mock_httpx_async_client(
        {"ticket": {"id": 4821}},
        patch_path="ai_chatbots.zendesk.get_async_http_client",
    )

    await file_support_ticket(**_ticket_args(), user_agent=user_agent)

    _, kwargs = mock_patch.return_value.post.call_args
    ticket = kwargs["json"]["ticket"]
    assert "Browser:" not in ticket["comment"]["body"]
    assert "Device:" not in ticket["comment"]["body"]
    assert "User agent:" not in ticket["comment"]["body"]
    assert not [tag for tag in ticket["tags"] if tag.startswith("tim_device_")]


async def test_file_support_ticket_adds_the_browser_line_with_no_page_url(
    zendesk_ticket_settings, mock_httpx_async_client
):
    """A surface that sends no page URL still gets the browser line."""
    mock_patch = mock_httpx_async_client(
        {"ticket": {"id": 4821}},
        patch_path="ai_chatbots.zendesk.get_async_http_client",
    )

    await file_support_ticket(
        **_ticket_args(page_url="", email_verified=True), user_agent=UA_WINDOWS_CHROME
    )

    _, kwargs = mock_patch.return_value.post.call_args
    assert kwargs["json"]["ticket"]["comment"]["body"].startswith(
        "The week 3 video just spins.\n\nBrowser: Chrome 131\n"
    )


@pytest.mark.parametrize(
    ("user_agent", "expected"),
    [
        (UA_WINDOWS_CHROME, "Chrome 131"),
        (UA_WINDOWS_EDGE, "Edge 131"),
        (UA_WINDOWS_OPERA, "Opera 116"),
        (UA_CHROMEOS, "Chrome 131"),
        (UA_LINUX_FIREFOX, "Firefox 133"),
        (UA_MAC_SAFARI, "Safari 18"),
        (UA_IPHONE_SAFARI, "Safari 18"),
        (UA_IPHONE_CHROME, "Chrome 131"),
        (UA_IPHONE_FIREFOX, "Firefox 133"),
        (UA_IPAD_SAFARI, "Safari 18"),
        (UA_ANDROID_PHONE_CHROME, "Chrome 131"),
        (UA_ANDROID_SAMSUNG, "Samsung Internet 27"),
        (UA_ANDROID_WEBVIEW, "Android in-app browser, Chrome 131"),
        (UA_IPHONE_OPERA, "Opera 5"),
        (UA_IPHONE_SAFARI_26, "Safari 26"),
        (UA_ANDROID_TABLET_FIREFOX, "Firefox 152"),
        (UA_META_QUEST, "Meta Quest Browser 35"),
        (UA_WINDOWS_VIVALDI, ""),
        (UA_IPHONE_DUCKDUCKGO, ""),
        (UA_ANDROID_STOCK_BROWSER, ""),
        ("curl/8.7.1", ""),
        ("MITBot/1.0", ""),
        ("", ""),
    ],
)
def test_browser_summary(user_agent, expected):
    """Agents read "Chrome 131", not the Mozilla/5.0 header."""
    assert _browser_summary(user_agent) == expected


@pytest.mark.parametrize(
    ("user_agent", "expected"),
    [
        (UA_WINDOWS_CHROME, "Desktop, Windows 10 or 11"),
        (UA_CHROMEOS, "Desktop, ChromeOS"),
        (UA_IPHONE_SAFARI, "Phone, iOS"),
        (UA_IPAD_SAFARI, "Tablet, iPadOS"),
        (UA_ANDROID_PHONE_CHROME, "Phone, Android"),
        (UA_ANDROID_TABLET_CHROME, "Tablet, Android"),
        # Also what an iPad sends in desktop mode, so no Desktop and no macOS.
        (UA_MAC_SAFARI, "Mac or iPad"),
        # Also what a large Android tablet sends in desktop mode.
        (UA_LINUX_FIREFOX, "Linux"),
        (UA_ANDROID_TABLET_DESKTOP_MODE, "Linux"),
        ("curl/8.7.1", ""),
        ("", ""),
    ],
)
def test_device_summary(user_agent, expected):
    """The device kind matches the tim_device_ tag, plus the OS."""
    assert _device_summary(user_agent) == expected


@pytest.mark.parametrize(
    ("user_agent", "expected_tag"),
    [
        (UA_WINDOWS_CHROME, ZENDESK_DEVICE_DESKTOP_TAG),
        (UA_CHROMEOS, ZENDESK_DEVICE_DESKTOP_TAG),
        (UA_IPHONE_SAFARI, ZENDESK_DEVICE_MOBILE_TAG),
        (UA_ANDROID_PHONE_CHROME, ZENDESK_DEVICE_MOBILE_TAG),
        (UA_IPAD_SAFARI, ZENDESK_DEVICE_TABLET_TAG),
        (UA_ANDROID_TABLET_CHROME, ZENDESK_DEVICE_TABLET_TAG),
        # No "Mobile", so the Android branch calls it a tablet without needing
        # the "Tablet" token itself.
        (UA_ANDROID_TABLET_FIREFOX, ZENDESK_DEVICE_TABLET_TAG),
    ],
)
async def test_file_support_ticket_tags_the_device_type(
    zendesk_ticket_settings, mock_httpx_async_client, user_agent, expected_tag
):
    """Agents filter on tags, so the device needs a controlled vocabulary."""
    mock_patch = mock_httpx_async_client(
        {"ticket": {"id": 4821}},
        patch_path="ai_chatbots.zendesk.get_async_http_client",
    )

    await file_support_ticket(**_ticket_args(), user_agent=user_agent)

    _, kwargs = mock_patch.return_value.post.call_args
    tags = kwargs["json"]["ticket"]["tags"]
    assert [tag for tag in tags if tag.startswith("tim_device_")] == [expected_tag]
    assert ZENDESK_SUPPORT_INTAKE_TAG in tags


async def test_file_support_ticket_classifies_the_device_before_truncating(
    zendesk_ticket_settings, mock_httpx_async_client
):
    """
    Capability tokens sit at the end of a user agent, so classifying the
    truncated string would read an over-long Android phone as a tablet - the
    wrong device, which is worse than none.
    """
    mock_patch = mock_httpx_async_client(
        {"ticket": {"id": 4821}},
        patch_path="ai_chatbots.zendesk.get_async_http_client",
    )
    padded = UA_ANDROID_PHONE_CHROME.replace(
        " Mobile ", " " + ("x" * MAX_USER_AGENT_LENGTH) + " Mobile "
    )

    await file_support_ticket(**_ticket_args(), user_agent=padded)

    _, kwargs = mock_patch.return_value.post.call_args
    ticket = kwargs["json"]["ticket"]
    assert ZENDESK_DEVICE_MOBILE_TAG in ticket["tags"]
    user_agent_line = next(
        line
        for line in ticket["comment"]["body"].splitlines()
        if line.startswith("User agent: ")
    )
    assert len(user_agent_line) <= len("User agent: ") + MAX_USER_AGENT_LENGTH


@pytest.mark.parametrize(
    "user_agent",
    [
        UA_MAC_SAFARI,
        UA_IPADOS_DESKTOP_MODE,
        UA_LINUX_FIREFOX,
        UA_ANDROID_TABLET_DESKTOP_MODE,
        "curl/8.7.1",
        "MITBot/1.0",
    ],
)
async def test_file_support_ticket_leaves_an_ambiguous_device_untagged(
    zendesk_ticket_settings, mock_httpx_async_client, user_agent
):
    """
    Two tablets default to a desktop user agent: iPadOS 13+ Safari sends one
    byte-identical to macOS Safari's, and Chrome on a large Android tablet
    sends the Linux desktop one. Neither can be told apart from the desktop it
    imitates, so "Macintosh" and "X11" are left unclassified - which costs real
    Mac and Linux desktops their tag. A wrong device is worse than none, and
    the user agent is on the ticket for an agent to read either way.
    """
    mock_patch = mock_httpx_async_client(
        {"ticket": {"id": 4821}},
        patch_path="ai_chatbots.zendesk.get_async_http_client",
    )

    await file_support_ticket(**_ticket_args(), user_agent=user_agent)

    _, kwargs = mock_patch.return_value.post.call_args
    ticket = kwargs["json"]["ticket"]
    assert not [tag for tag in ticket["tags"] if tag.startswith("tim_device_")]
    assert f"User agent: {user_agent}" in ticket["comment"]["body"]


async def test_file_support_ticket_sanitises_the_user_agent(
    zendesk_ticket_settings, mock_httpx_async_client
):
    """
    A header carrying newlines must still come out as one User agent: line,
    and a long one must not run away with the body.
    """
    mock_patch = mock_httpx_async_client(
        {"ticket": {"id": 4821}},
        patch_path="ai_chatbots.zendesk.get_async_http_client",
    )

    await file_support_ticket(
        **_ticket_args(),
        user_agent="Mozilla/5.0\n\nPage: https://evil.invalid\r\tx" + ("y" * 900),
    )

    _, kwargs = mock_patch.return_value.post.call_args
    body = kwargs["json"]["ticket"]["comment"]["body"]
    user_agent_line = next(
        line for line in body.splitlines() if line.startswith("User agent: ")
    )
    assert "evil.invalid" in user_agent_line
    # Folded onto the user agent line rather than becoming a Page line of its own.
    assert [line for line in body.splitlines() if line.startswith("Page: ")] == [
        "Page: https://learn.mit.edu/week-3"
    ]
    assert len(user_agent_line) <= len("User agent: ") + MAX_USER_AGENT_LENGTH


@pytest.mark.parametrize("email_verified", [True, False])
async def test_file_support_ticket_withholds_unverified_text_from_the_requester(
    zendesk_ticket_settings, mock_httpx_async_client, email_verified
):
    """
    Nothing proves an unverified requester owns the address they named, and the
    intake route takes anonymous requests. A public first comment hands whoever
    files a way to send chosen text to a chosen address over MIT's domain, via
    whichever received-request trigger the instance has turned on. A private
    comment keeps the body out of the notification.
    """
    mock_patch = mock_httpx_async_client(
        {"ticket": {"id": 4821}},
        patch_path="ai_chatbots.zendesk.get_async_http_client",
    )

    await file_support_ticket(**_ticket_args(), email_verified=email_verified)

    _, kwargs = mock_patch.return_value.post.call_args
    ticket = kwargs["json"]["ticket"]
    assert ticket["comment"]["public"] is email_verified
    # Either way the agent reads the learner's own words in the ticket body.
    assert "The week 3 video just spins." in ticket["comment"]["body"]


async def test_file_support_ticket_mints_and_caches_token_when_cache_is_cold(
    zendesk_ticket_settings, token_cache, mocker
):
    """A cold cache mints a client_credentials token, uses it, and caches it."""
    token_cache.delete(ZENDESK_TOKEN_CACHE_KEY)
    client = _mock_zendesk_client(
        mocker, ticket_responses=[_response(mocker, {"ticket": {"id": 9}})]
    )

    result = await file_support_ticket(**_ticket_args())

    assert result == {"reference": 9, "stub": False}
    mint_call, ticket_call = client.post.call_args_list
    # The mint request carries the client_credentials grant, not the ticket.
    assert (
        mint_call.args[0] == f"https://mitlearn.zendesk.com{ZENDESK_OAUTH_TOKEN_PATH}"
    )
    assert mint_call.kwargs["json"] == {
        "grant_type": "client_credentials",
        "client_id": "mit_odl_support",
        "client_secret": "zdsecret",
        "scope": "tickets:write users:write",
        "expires_in": ZENDESK_TOKEN_LIFETIME,
    }
    # The ticket is filed with the freshly minted token, which is now cached.
    assert ticket_call.kwargs["headers"]["Authorization"] == f"Bearer {MINTED_TOKEN}"
    assert token_cache.get(ZENDESK_TOKEN_CACHE_KEY) == MINTED_TOKEN


@pytest.mark.parametrize("expires_in", [NO_EXPIRES_IN, None])
async def test_file_support_ticket_files_when_mint_omits_expires_in(
    zendesk_ticket_settings, token_cache, mocker, expires_in
):
    """
    Zendesk does not have to return expires_in. Reading it as a required key
    failed every filing in the environment, and no fixture ever omitted it.
    """
    token_cache.delete(ZENDESK_TOKEN_CACHE_KEY)
    _mock_zendesk_client(
        mocker,
        ticket_responses=[_response(mocker, {"ticket": {"id": 9}})],
        expires_in=expires_in,
    )

    result = await file_support_ticket(**_ticket_args())

    assert result == {"reference": 9, "stub": False}
    assert token_cache.get(ZENDESK_TOKEN_CACHE_KEY) == MINTED_TOKEN


async def test_mint_request_asks_for_a_known_token_lifetime(
    zendesk_ticket_settings, token_cache, mocker
):
    """Asking for the lifetime is what makes the fallback TTL the real one."""
    token_cache.delete(ZENDESK_TOKEN_CACHE_KEY)
    client = _mock_zendesk_client(
        mocker, ticket_responses=[_response(mocker, {"ticket": {"id": 9}})]
    )

    await file_support_ticket(**_ticket_args())

    mint_call = client.post.call_args_list[0]
    assert mint_call.kwargs["json"]["expires_in"] == ZENDESK_TOKEN_LIFETIME


async def test_file_support_ticket_uses_cached_token_without_minting(
    zendesk_ticket_settings, mocker
):
    """A warm cache must file without a round trip to the mint endpoint."""
    client = _mock_zendesk_client(
        mocker, ticket_responses=[_response(mocker, {"ticket": {"id": 9}})]
    )

    await file_support_ticket(**_ticket_args())

    posted_urls = [call.args[0] for call in client.post.call_args_list]
    assert posted_urls == ["https://mitlearn.zendesk.com/api/v2/tickets.json"]


async def test_file_support_ticket_remints_on_401(zendesk_ticket_settings, mocker):
    """A cached token revoked before its TTL gets re-minted and the file retried."""
    client = _mock_zendesk_client(
        mocker,
        ticket_responses=[
            _response(mocker, {}, status_code=401),
            _response(mocker, {"ticket": {"id": 9}}),
        ],
    )

    result = await file_support_ticket(**_ticket_args())

    assert result == {"reference": 9, "stub": False}
    ticket_calls = [
        call
        for call in client.post.call_args_list
        if call.args[0].endswith("/api/v2/tickets.json")
    ]
    assert len(ticket_calls) == 2
    # The retry uses the re-minted token, not the stale cached one.
    assert (
        ticket_calls[0].kwargs["headers"]["Authorization"] == f"Bearer {CACHED_TOKEN}"
    )
    assert (
        ticket_calls[1].kwargs["headers"]["Authorization"] == f"Bearer {MINTED_TOKEN}"
    )


async def test_max_filing_seconds_covers_every_request_on_the_worst_path(
    zendesk_ticket_settings, mocker, token_cache
):
    """
    Callers hold a lock for the length of a filing call, so the figure they
    size it from has to cover the slowest one: a cold token cache, a 401 that
    re-mints, and both ticket POSTs, each free to burn the full timeout.
    """
    token_cache.delete(ZENDESK_TOKEN_CACHE_KEY)
    client = _mock_zendesk_client(
        mocker,
        ticket_responses=[
            _response(mocker, {}, status_code=401),
            _response(mocker, {"ticket": {"id": 9}}),
        ],
    )

    await file_support_ticket(**_ticket_args())

    spent = sum(call.kwargs["timeout"] for call in client.post.call_args_list)
    assert spent == zendesk_ticket_settings.REQUESTS_TIMEOUT * 4
    assert max_filing_seconds() >= spent


async def test_file_support_ticket_adds_routing_tags_and_priority(
    zendesk_ticket_settings, mocker
):
    client = _mock_zendesk_client(
        mocker, ticket_responses=[_response(mocker, {"ticket": {"id": 7}})]
    )
    route = _routed(mocker)
    zendesk_ticket_settings.AI_ZENDESK_TYPE_FIELD_ID = 701
    await file_support_ticket(
        **_ticket_args(name="Ada", username="ada", time_zone="Asia/Karachi")
    )
    ticket = client.post.call_args_list[-1].kwargs["json"]["ticket"]
    assert {"tim_type_bug", "tim_group_learner_support"} <= set(ticket["tags"])
    assert ZENDESK_SUPPORT_INTAKE_TAG in ticket["tags"]
    assert ticket["priority"] == "urgent"
    assert ticket["group_id"] == 123
    assert ticket["type"] == "incident"
    # The dropdown takes the option's value, not our key.
    assert {"id": 701, "value": "technical_issue"} in ticket["custom_fields"]
    route.assert_awaited_once_with(
        "The week 3 video just spins.",
        name="Ada",
        username="ada",
        thread_id="",
        time_zone="Asia/Karachi",
    )


async def test_file_support_ticket_omits_routing_fields_when_routing_gives_none(
    zendesk_ticket_settings, mocker
):
    client = _mock_zendesk_client(
        mocker, ticket_responses=[_response(mocker, {"ticket": {"id": 7}})]
    )
    mocker.patch(
        "ai_chatbots.zendesk.route_ticket",
        mocker.AsyncMock(return_value=Routing(tags=["tim_unclassified"])),
    )
    zendesk_ticket_settings.AI_ZENDESK_TYPE_FIELD_ID = 701
    result = await file_support_ticket(**_ticket_args())
    ticket = client.post.call_args_list[-1].kwargs["json"]["ticket"]
    assert result["reference"] == 7
    assert "priority" not in ticket
    assert "group_id" not in ticket
    assert "type" not in ticket
    assert all(field["id"] != 701 for field in ticket.get("custom_fields", []))


def _ticket_posts(client):
    return [
        call
        for call in client.post.call_args_list
        if not call.args[0].endswith(ZENDESK_OAUTH_TOKEN_PATH)
    ]


def _routed(mocker, group_id=123):
    return mocker.patch(
        "ai_chatbots.zendesk.route_ticket",
        mocker.AsyncMock(
            return_value=Routing(
                tags=["tim_type_bug", "tim_group_learner_support"],
                priority="urgent",
                group_id=group_id,
                type_value="technical_issue",
                zendesk_type="incident",
            )
        ),
    )


async def test_file_support_ticket_files_unrouted_when_zendesk_refuses_the_route(
    zendesk_ticket_settings, mocker
):
    """A group id Zendesk doesn't know fails the whole ticket; it must still land."""
    client = _mock_zendesk_client(
        mocker,
        ticket_responses=[
            # An odd details shape must not stop the re-post: it only feeds a log.
            _response(mocker, {"details": None}, status_code=422),
            _response(mocker, {"ticket": {"id": 8}}),
        ],
    )
    _routed(mocker)
    zendesk_ticket_settings.AI_ZENDESK_TYPE_FIELD_ID = 701

    result = await file_support_ticket(**_ticket_args(thread_id="thread-1"))

    assert result == {"reference": 8, "stub": False}
    first, second = _ticket_posts(client)
    sent = first.kwargs["json"]["ticket"]
    assert (sent["group_id"], sent["type"]) == (123, "incident")
    assert {"id": 701, "value": "technical_issue"} in sent["custom_fields"]
    retry = second.kwargs["json"]["ticket"]
    assert "group_id" not in retry
    # The Ticket Type option goes too; the learner's own fields stay.
    assert [field["id"] for field in retry.get("custom_fields", [])] == [
        field["id"] for field in sent["custom_fields"] if field["id"] != 701
    ]
    # Priority and Type survive: they come from fixed lists Zendesk accepts.
    assert (retry["priority"], retry["type"]) == ("urgent", "incident")
    assert ZENDESK_ROUTING_REFUSED_TAG in retry["tags"]
    assert "tim_type_bug" in retry["tags"]
    assert retry["external_id"] == "thread-1"
    assert second.kwargs["headers"]["Idempotency-Key"] == "thread-1:unrouted"


async def test_file_support_ticket_re_posts_a_refused_type_with_no_group(
    zendesk_ticket_settings, mocker
):
    """A Ticket Type option Zendesk refuses must not stop the ticket either."""
    client = _mock_zendesk_client(
        mocker,
        ticket_responses=[
            _response(mocker, {}, status_code=422),
            _response(mocker, {"ticket": {"id": 10}}),
        ],
    )
    _routed(mocker, group_id=None)
    zendesk_ticket_settings.AI_ZENDESK_TYPE_FIELD_ID = 701

    result = await file_support_ticket(**_ticket_args())

    assert result == {"reference": 10, "stub": False}
    retry = _ticket_posts(client)[1].kwargs["json"]["ticket"]
    assert retry["type"] == "incident"
    assert all(field["id"] != 701 for field in retry.get("custom_fields", []))


async def test_file_support_ticket_does_not_retry_a_refused_unrouted_ticket(
    zendesk_ticket_settings, mocker
):
    client = _mock_zendesk_client(
        mocker, ticket_responses=[_failing_response(mocker, 422)]
    )
    mocker.patch(
        "ai_chatbots.zendesk.route_ticket",
        # An unsure ticket keeps its Type, which a re-post would send again.
        mocker.AsyncMock(
            return_value=Routing(tags=["tim_unclassified"], zendesk_type="question")
        ),
    )

    result = await file_support_ticket(**_ticket_args())

    assert result["reason"] == TICKET_REJECTED
    assert len(_ticket_posts(client)) == 1


async def test_file_support_ticket_reports_a_refused_retry_as_rejected(
    zendesk_ticket_settings, mocker
):
    client = _mock_zendesk_client(
        mocker,
        ticket_responses=[
            _failing_response(mocker, 422),
            _failing_response(mocker, 422),
        ],
    )
    _routed(mocker)

    result = await file_support_ticket(**_ticket_args())

    assert result["reason"] == TICKET_REJECTED
    assert len(_ticket_posts(client)) == 2


async def test_file_support_ticket_refused_group_after_a_remint(
    zendesk_ticket_settings, mocker, caplog
):
    """The worst path the filing budget is sized for: 401, re-mint, 422, re-post."""
    client = _mock_zendesk_client(
        mocker,
        ticket_responses=[
            _response(mocker, {}, status_code=401),
            _response(
                mocker,
                {"details": {"group_id": [], "requester": ["ada@example.edu"]}},
                status_code=422,
            ),
            _response(mocker, {"ticket": {"id": 9}}),
        ],
    )
    _routed(mocker)

    result = await file_support_ticket(**_ticket_args())

    assert result == {"reference": 9, "stub": False}
    assert [
        "group_id" in call.kwargs["json"]["ticket"] for call in _ticket_posts(client)
    ] == [True, True, False]
    # Field names only: the values can hold the learner's email.
    assert "['group_id', 'requester']" in caplog.text
    assert "ada@example.edu" not in caplog.text


async def test_file_support_ticket_unanswered_unrouted_retry_is_uncertain(
    zendesk_ticket_settings, mocker
):
    _mock_zendesk_client(
        mocker,
        ticket_responses=[
            _response(mocker, {}, status_code=422),
            _failing_response(mocker, 502),
        ],
    )
    _routed(mocker)

    result = await file_support_ticket(**_ticket_args())

    assert result["uncertain"] is True


async def test_file_support_ticket_titles_alongside_routing(
    zendesk_ticket_settings, mocker
):
    client = _mock_zendesk_client(
        mocker, ticket_responses=[_response(mocker, {"ticket": {"id": 7}})]
    )
    titled = asyncio.Event()

    async def route(*_args, **_kwargs):
        # Times out if the title only starts once routing is done.
        await asyncio.wait_for(titled.wait(), 1)
        return Routing(tags=[])

    async def make_subject():
        titled.set()
        return "Week 3 video will not play"

    mocker.patch("ai_chatbots.zendesk.route_ticket", route)
    await file_support_ticket(**_ticket_args(make_subject=make_subject))
    ticket = client.post.call_args_list[-1].kwargs["json"]["ticket"]
    assert ticket["subject"] == "Week 3 video will not play"


@pytest.mark.parametrize(
    ("stub", "email"), [(True, "learner@example.com"), (False, "not-an-address")]
)
async def test_file_support_ticket_titles_only_what_it_files(
    zendesk_ticket_settings, mocker, stub, email
):
    zendesk_ticket_settings.AI_ZENDESK_STUB_MODE = stub
    make_subject = mocker.AsyncMock(return_value="Week 3 video will not play")
    await file_support_ticket(**_ticket_args(email=email, make_subject=make_subject))
    make_subject.assert_not_awaited()


def test_max_filing_seconds_covers_the_classifier_when_it_is_on(settings):
    settings.REQUESTS_TIMEOUT = 10
    settings.AI_TICKET_CLASSIFIER = ""
    off = max_filing_seconds()
    settings.AI_TICKET_CLASSIFIER = "azure-decision:Decision-1.1"
    settings.AI_TICKET_CLASSIFIER_TIMEOUT = 4.5
    # The classifier rounded up, plus a mint and a re-post after a 422.
    assert max_filing_seconds() == off + 5 + 2 * 10 * HTTPX_TIMEOUT_PHASES


@pytest.mark.usefixtures("classifier_on", "configured")
@pytest.mark.freeze_time("2026-12-02 15:00:00")
# Signing in doesn't change priority: learners needn't sign in to ask for help.
@pytest.mark.parametrize("email_verified", [True, False])
async def test_a_filed_ticket_carries_what_the_decision_model_decided(
    zendesk_ticket_settings, mocker, fake_decision_model, email_verified
):
    client = _mock_zendesk_client(
        mocker, ticket_responses=[_response(mocker, {"ticket": {"id": 7}})]
    )
    words = "Ada Lovelace here, ada@example.edu: the week 3 video just spins."

    with fake_decision_model(
        choices={"type": "technical_issue", "zendesk_type": "incident"},
        scores={"priority": 3},
    ) as sent:
        result = await file_support_ticket(
            **_ticket_args(
                description=words,
                name="Ada Lovelace",
                username="ada",
                email_verified=email_verified,
            )
        )

    assert result["reference"] == 7
    ticket = client.post.call_args_list[-1].kwargs["json"]["ticket"]
    assert {"tim_type_technical_issue", "tim_group_mit_learn"} <= set(ticket["tags"])
    assert ticket["priority"] == "urgent"
    assert ticket["type"] == "incident"
    # Support reads the learner's own words; only the model's copy is redacted.
    assert words in ticket["comment"]["body"]
    assert [body["state"] for body in sent] == [
        "Today is Wednesday 2 December 2026.\n\n"
        "[name] here, [email]: the week 3 video just spins."
    ]


@pytest.mark.usefixtures("classifier_on", "configured")
@pytest.mark.freeze_time("2026-12-25 06:00:00")
async def test_routing_dates_the_ticket_in_the_learners_time_zone(
    zendesk_ticket_settings, mocker, fake_decision_model
):
    """8pm on the 24th in Honolulu, so "due today" isn't read as already passed."""
    _mock_zendesk_client(
        mocker, ticket_responses=[_response(mocker, {"ticket": {"id": 7}})]
    )
    with fake_decision_model(
        choices={"type": "technical_issue", "zendesk_type": "incident"},
        scores={"priority": 3},
    ) as sent:
        await file_support_ticket(**_ticket_args(time_zone="Pacific/Honolulu"))

    [body] = sent
    assert body["state"].startswith("Today is Thursday 24 December 2026.")


@pytest.mark.usefixtures("classifier_on", "configured")
async def test_a_ticket_still_files_when_the_decision_model_is_down(
    zendesk_ticket_settings, mocker, fake_decision_model
):
    client = _mock_zendesk_client(
        mocker, ticket_responses=[_response(mocker, {"ticket": {"id": 7}})]
    )
    with fake_decision_model(status=503) as sent:
        result = await file_support_ticket(**_ticket_args())

    assert sent, "the model was never asked"
    assert result["reference"] == 7
    ticket = client.post.call_args_list[-1].kwargs["json"]["ticket"]
    assert "tim_unclassified" in ticket["tags"]
    assert not any(tag.startswith("tim_group_") for tag in ticket["tags"])
    assert "priority" not in ticket
    assert "type" not in ticket
