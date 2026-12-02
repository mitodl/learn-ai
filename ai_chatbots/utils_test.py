"""Tests for ai_chatbots utils"""

import asyncio
import json
from uuid import uuid4

import httpx
import pytest
from channels.db import database_sync_to_async
from django.conf import settings
from django.core.signing import TimestampSigner
from django.utils.encoding import force_bytes
from django.utils.http import urlsafe_base64_encode
from freezegun import freeze_time
from langchain_core.messages import AIMessage
from named_enum import ExtendedEnum

from ai_chatbots import utils
from ai_chatbots.constants import AI_THREAD_COOKIE_SALT
from ai_chatbots.factories import (
    CheckpointFactory,
    HumanMessageFactory,
    SystemMessageFactory,
)


@pytest.mark.parametrize("sign", [True, False])
@pytest.mark.parametrize(
    "object_id", ["", "1000", "course-v1:MITx+6.00x+1T2026 - Set | A: one"]
)
def test_thread_cookie_round_trip(sign, object_id):
    """A cookie value reads back as the thread and object it was built for."""
    thread_id = uuid4().hex

    value = utils.encode_thread_cookie(thread_id, object_id, sign=sign)

    assert utils.parse_thread_cookie(value) == utils.ThreadCookie(
        thread_id=thread_id, object_id=object_id, signed=sign
    )


def test_unsigned_thread_cookie_is_the_legacy_format():
    """An unsigned value is plain base64, so cookies issued before still read."""
    thread_id = uuid4().hex

    value = utils.encode_thread_cookie(thread_id, "1000", sign=False)

    assert value == urlsafe_base64_encode(force_bytes(f"{thread_id}|1000"))


def test_parse_thread_cookie_never_unsigns_a_legacy_value(mocker):
    """A value with no signature takes the base64 path only."""
    unsign = mocker.spy(TimestampSigner, "unsign")

    utils.parse_thread_cookie(utils.encode_thread_cookie("abc", "", sign=False))

    unsign.assert_not_called()


@pytest.mark.parametrize(
    "value",
    [
        None,
        "",
        "!!not-base64!!",
        # Not utf-8
        urlsafe_base64_encode(b"\xff\xfe"),
        # No thread id
        urlsafe_base64_encode(b"|1000"),
        # A NUL, which Postgres rejects in a lookup
        urlsafe_base64_encode(b"abc\x00def|1000"),
        # Base64 decoding skips these, so the value would read as "abc"
        "YWJj\r\n",
        "YWJj;Path=/",
        '"YWJj"',
        # Looks signed, isn't
        "abc:def",
        "abc:def:ghi",
        # Signed values hold a timestamp, so give them fixed ids: every xdist
        # worker has to collect the same test names
        pytest.param(
            TimestampSigner(salt="other").sign(urlsafe_base64_encode(b"abc")),
            id="signed-with-another-salt",
        ),
        pytest.param(
            TimestampSigner(salt=AI_THREAD_COOKIE_SALT).sign(
                urlsafe_base64_encode(b"\xff\xfe")
            ),
            id="signed-not-utf-8",
        ),
    ],
)
def test_parse_thread_cookie_unusable_values(value):
    """A value that holds no usable thread gives None, never an exception."""
    assert utils.parse_thread_cookie(value) is None


def test_parse_thread_cookie_tampered():
    """Changing the thread inside a signed value breaks the signature."""
    value = utils.encode_thread_cookie(uuid4().hex, "", sign=True)
    _, signature = value.split(":", 1)
    forged = f"{urlsafe_base64_encode(force_bytes(uuid4().hex))}:{signature}"

    assert utils.parse_thread_cookie(forged) is None


def test_parse_thread_cookie_expires_with_the_cookie(settings):
    """A signed value is good for as long as the cookie's max age, and no longer."""
    settings.AI_CHATBOTS_COOKIE_MAX_AGE = 60
    with freeze_time("2026-12-01 12:00:00"):
        value = utils.encode_thread_cookie("abc", "", sign=True)
    with freeze_time("2026-12-01 12:01:00"):
        assert utils.parse_thread_cookie(value) is not None
    with freeze_time("2026-12-01 12:01:01"):
        assert utils.parse_thread_cookie(value) is None


def test_enum_zip():
    """Test the enum_zip function."""

    class TestEnum(ExtendedEnum):
        """enum test class"""

        foo = "bar"
        fizz = "buzz"
        hello = "world"

    new_enum = utils.enum_zip("New_Enum", TestEnum)
    for item in new_enum:
        assert item.value == item.name


def test_request_with_token(mocker, settings):
    """Test synchronous request_with_token function."""
    settings.LEARN_ACCESS_TOKEN = "test_token_123"  # noqa: S105

    mock_response = mocker.Mock()
    mock_response.status_code = 200
    mock_response.json.return_value = {"result": "success"}

    mock_client = mocker.Mock()
    mock_client.get = mocker.Mock(return_value=mock_response)

    mocker.patch("ai_chatbots.utils.get_sync_http_client", return_value=mock_client)

    response = utils.request_with_token(
        "https://api.example.com/test",
        {"param1": "value1"},
        follow_redirects=False,
        timeout=15,
    )

    mock_client.get.assert_called_once_with(
        "https://api.example.com/test",
        params={"param1": "value1"},
        headers={"Authorization": "Bearer test_token_123"},
        follow_redirects=False,
        timeout=15,
    )
    assert response.status_code == 200
    assert response.json() == {"result": "success"}


async def test_async_request_with_learn_token(mocker, settings):
    """async_request should send the Learn token when asked to."""
    settings.LEARN_ACCESS_TOKEN = "test_token_456"  # noqa: S105

    mock_response = mocker.Mock()
    mock_response.status_code = 200
    mock_response.json.return_value = {"result": "async_success"}
    mock_response.raise_for_status = mocker.Mock()

    mock_client = mocker.Mock()
    mock_client.get = mocker.AsyncMock(return_value=mock_response)

    mocker.patch("ai_chatbots.utils.get_async_http_client", return_value=mock_client)

    response = await utils.async_request(
        "https://api.example.com/async",
        {"param2": "value2"},
        timeout=20,
        include_learn_token=True,
    )

    mock_client.get.assert_called_once_with(
        "https://api.example.com/async",
        params={"param2": "value2"},
        headers={"Authorization": "Bearer test_token_456"},
        timeout=20,
    )
    assert response.status_code == 200
    assert response.json() == {"result": "async_success"}


async def test_async_request_omits_learn_token_by_default(
    mock_async_get_client, httpx_response, settings
):
    """async_request should not leak the Learn token to third party APIs."""
    settings.LEARN_ACCESS_TOKEN = "test_token_789"  # noqa: S105

    mock_client = mock_async_get_client(return_value=httpx_response(200))

    await utils.async_request("https://third.party.example.com/api", {"q": "x"})

    mock_client.get.assert_called_once_with(
        "https://third.party.example.com/api",
        params={"q": "x"},
        headers={},
        timeout=30,
    )


@pytest.mark.usefixtures("_no_retry_sleep")
@pytest.mark.parametrize(
    ("statuses", "expected_status", "expected_calls"),
    [
        ([502, 502, 200], 200, 3),
        ([502, 502, 502], 502, 3),
        ([404], 404, 1),
    ],
    ids=[
        "retries-on-502-until-success",
        "returns-final-502-after-exhaustion",
        "does-not-retry-on-404",
    ],
)
async def test_async_request_status_handling(
    mock_async_get_client,
    httpx_response,
    statuses,
    expected_status,
    expected_calls,
):
    """Handle retryable and non-retryable HTTP statuses correctly."""
    mock_client = mock_async_get_client(
        side_effect=[httpx_response(status) for status in statuses]
    )

    response = await utils.async_request("https://api.example.com/test", {"q": "x"})

    assert response.status_code == expected_status
    assert mock_client.get.call_count == expected_calls


@pytest.mark.usefixtures("_no_retry_sleep")
async def test_async_request_retries_on_connect_error(
    mock_async_get_client, httpx_response
):
    """Retry transient transport errors."""
    mock_client = mock_async_get_client(
        side_effect=[
            httpx.ConnectError("boom"),
            httpx_response(200),
        ]
    )

    response = await utils.async_request("https://api.example.com/test", {"q": "x"})

    assert response.status_code == 200
    assert mock_client.get.call_count == 2


def test_get_sync_http_client_singleton():
    """Test that get_sync_http_client returns the same instance."""
    client1 = utils.get_sync_http_client()
    client2 = utils.get_sync_http_client()

    assert client1 is client2
    assert hasattr(client1, "get")


def test_get_async_http_client_singleton():
    """Test that get_async_http_client returns the same instance."""
    client1 = utils.get_async_http_client()
    client2 = utils.get_async_http_client()

    assert client1 is client2
    assert hasattr(client1, "get")


def test_sync_client_connection_pooling_config():
    """Test that sync client has proper connection pooling configuration."""
    client = utils.get_sync_http_client()

    assert client.timeout.connect == settings.REQUESTS_TIMEOUT

    # Verify client is a properly configured httpx Client instance
    assert isinstance(client, httpx.Client)
    assert not client.is_closed


def test_async_client_connection_pooling_config():
    """Test that async client has proper connection pooling configuration."""
    client = utils.get_async_http_client()

    assert client.timeout.connect == settings.REQUESTS_TIMEOUT

    # Verify client is a properly configured httpx AsyncClient instance
    assert isinstance(client, httpx.AsyncClient)
    assert not client.is_closed


async def test_concurrent_async_requests_pooling(mocker):
    """Test connection pooling with synchronous httpx client."""
    # Track which client instance is used for each call
    client_instances = []

    async def mock_request(request_id):
        # Get the client and track its instance ID
        client = utils.get_async_http_client()
        client.post = mocker.AsyncMock(
            return_value={"request_id": request_id, "client_id": id(client)}
        )
        client_instances.append(id(client))

        # Verify the client is accessible concurrently and not closed
        assert client is not None
        assert not client.is_closed
        return await client.post("/test", json={"request_id": request_id})

    # Simulate 10 concurrent users making requests
    results = await asyncio.gather(*[mock_request(i) for i in range(10)])

    # Verify all requests used the same client instance
    client_ids = {r["client_id"] for r in results}
    assert len(client_ids) == 1
    assert len(results) == 10


async def test_concurrent_sync_requests_pooling(mocker):
    """Test connection pooling with synchronous httpx client."""

    # Verify client supports concurrent usage
    async def mock_request(request_id):
        client = utils.get_sync_http_client()
        # Verify the client is accessible concurrently and not closed
        assert client is not None
        assert not client.is_closed
        client.post = mocker.Mock(
            return_value={"request_id": request_id, "client_id": id(client)}
        )
        return client.post("/test", json={"request_id": request_id})

    # Run 50 concurrent "requests"
    results = await asyncio.gather(*[mock_request(i) for i in range(10)])

    # Verify all requests used the same client instance
    client_ids = {r["client_id"] for r in results}
    assert len(client_ids) == 1
    assert len(results) == 10


@pytest.mark.asyncio
@pytest.mark.django_db(transaction=True)
async def test_save_truncated_checkpoint():
    """Should truncate messages and save to DB."""
    checkpoint_data = {
        "channel_values": {
            "messages": [
                {"kwargs": {"id": "remove_me"}},
                {"kwargs": {"id": "keep_me"}},
                {"kwargs": {"id": "remove_me 2"}},
            ]
        }
    }
    checkpoint = await database_sync_to_async(CheckpointFactory)(
        checkpoint=json.dumps(checkpoint_data)
    )

    await utils.save_truncated_checkpoint(checkpoint.thread_id, {"keep_me"})

    await database_sync_to_async(checkpoint.refresh_from_db)()
    saved = json.loads(checkpoint.checkpoint)
    assert len(saved["channel_values"]["messages"]) == 1
    assert saved["channel_values"]["messages"][0]["kwargs"]["id"] == "keep_me"


@pytest.mark.asyncio
@pytest.mark.django_db(transaction=True)
async def test_save_truncated_checkpoint_no_checkpoint():
    """Should not error when no checkpoint exists."""
    await utils.save_truncated_checkpoint("nonexistent_thread", {"any"})


@pytest.mark.asyncio
@pytest.mark.django_db
async def test_truncate_to_latest_human_message(mock_checkpointer):
    """Should keep only messages from last HumanMessage onward."""
    messages = [
        SystemMessageFactory.create(),
        HumanMessageFactory.create(content="first"),
        AIMessage(content="response1"),
        HumanMessageFactory.create(content="second"),
        AIMessage(content="response2"),
    ]
    result = utils.truncate_to_latest_human_message(messages)
    assert len(result) == 2
    assert result[0].content == "second"
    assert result[1].content == "response2"


@pytest.mark.asyncio
@pytest.mark.django_db
async def test_truncate_to_latest_human_message_missing(mock_checkpointer):
    """Should return empty list when no HumanMessage found."""
    messages = [SystemMessageFactory.create(), AIMessage(content="response")]
    result = utils.truncate_to_latest_human_message(messages)
    assert result == []


@pytest.mark.asyncio
@pytest.mark.django_db
async def test_truncate_to_latest_human_message_empty(mock_checkpointer):
    """Should return empty list for empty input."""
    assert utils.truncate_to_latest_human_message([]) == []


@pytest.mark.asyncio
@pytest.mark.django_db
async def test_truncate_checkpoint_messages_filters_messages(mock_checkpointer):
    """Should filter checkpoint messages to only keep specified IDs."""
    thread_id = mock_checkpointer.session.thread_id
    keep_msg = HumanMessageFactory.create(content="keep")
    checkpoint_data = {
        "channel_values": {
            "messages": [
                {"kwargs": {"id": "remove_id"}},
                {"kwargs": {"id": keep_msg.id}},
            ]
        }
    }
    checkpoint = await database_sync_to_async(CheckpointFactory)(
        thread_id=thread_id,
        checkpoint=json.dumps(checkpoint_data),
    )

    await utils.save_truncated_checkpoint(thread_id, {keep_msg.id})

    await database_sync_to_async(checkpoint.refresh_from_db)()
    saved_data = json.loads(checkpoint.checkpoint)
    assert len(saved_data["channel_values"]["messages"]) == 1
    assert saved_data["channel_values"]["messages"][0]["kwargs"]["id"] == keep_msg.id


@pytest.mark.parametrize(
    ("block_id", "expected"),
    [
        # real ids sampled from the MIT Learn contentfiles API
        (
            "block-v1:MITxT+2.980x+2T2026+type@video+block@w9-tab1-video1",
            "course-v1:MITxT+2.980x+2T2026",
        ),
        (
            "asset-v1:xPRO+SysEngx4+R28+type@asset+block@subs_zH7uBLzOwM8.srt.sjson",
            "course-v1:xPRO+SysEngx4+R28",
        ),
        (
            "block-v1:MITxT+3.012Sx+3T2024+type@problem+block@abc123",
            "course-v1:MITxT+3.012Sx+3T2024",
        ),
        # ids that carry no derivable run
        ("course-v1:MITxT+3.012Sx+3T2024", None),
        ("block-v1:MITxT+3.012Sx+type@problem+block@abc123", None),
        ("not-a-block-id", None),
        ("", None),
        (None, None),
    ],
)
def test_get_run_readable_id_from_block_id(block_id, expected):
    """The course run should be derived from edx block and asset ids."""
    assert utils.get_run_readable_id_from_block_id(block_id) == expected


def test_get_azure_ad_token_provider(mocker):
    """The Entra credential and token provider are created once per process."""
    mock_credential = mocker.patch("ai_chatbots.utils.DefaultAzureCredential")
    mock_get_provider = mocker.patch("ai_chatbots.utils.get_bearer_token_provider")
    utils.get_azure_ad_token_provider.cache_clear()
    try:
        first = utils.get_azure_ad_token_provider()
        second = utils.get_azure_ad_token_provider()
    finally:
        utils.get_azure_ad_token_provider.cache_clear()

    assert first is second is mock_get_provider.return_value
    mock_credential.assert_called_once_with()
    mock_get_provider.assert_called_once_with(
        mock_credential.return_value, "https://cognitiveservices.azure.com/.default"
    )
