"""Tests for ai_chatbots consumers"""

import json
import re
from unittest.mock import AsyncMock
from uuid import uuid4

import litellm
import pytest
from asgiref.sync import sync_to_async
from channels.layers import InMemoryChannelLayer
from django.conf import settings
from django.contrib.auth.models import AnonymousUser
from django.http.cookie import parse_cookie
from django.utils.encoding import force_bytes
from django.utils.http import urlsafe_base64_encode
from freezegun import freeze_time
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from openai import AsyncOpenAI
from rest_framework.exceptions import ValidationError

from ai_chatbots import consumers, prompts
from ai_chatbots.chatbots import SearchSummaryBot, SyllabusBot, VideoGPTBot
from ai_chatbots.conftest import MockAsyncIterator
from ai_chatbots.constants import (
    ACCOUNT_TOOLS_FEATURE_FLAG,
    AI_SESSION_COOKIE_KEY,
    AI_THREAD_COOKIE_KEY,
    AI_THREADS_ANONYMOUS_COOKIE_KEY,
    SUPPORT_ANSWERS_FEATURE_FLAG,
)
from ai_chatbots.factories import (
    LLMModelFactory,
    SystemMessageFactory,
    UserChatSessionFactory,
)
from ai_chatbots.learner_api import forwarded_learner_session, has_learner_session
from ai_chatbots.models import UserChatSession
from ai_chatbots.utils import ThreadCookie, encode_thread_cookie, parse_thread_cookie
from main.exceptions import AsyncThrottled
from main.factories import UserFactory

pytestmark = pytest.mark.django_db

# The consumers only accept a session key in the form they issue
SESSION_KEY = "5f1c0de7a9b24c6e8d3f1a2b4c6d8e0f"


@pytest.fixture
def recommendation_consumer(async_user, django_session):
    """Return a recommendation consumer."""
    consumer = consumers.RecommendationBotHttpConsumer()
    consumer.scope = {
        "user": async_user,
        "cookies": {AI_SESSION_COOKIE_KEY: SESSION_KEY},
        "session": django_session,
    }
    consumer.channel_name = "test_channel"
    return consumer


@pytest.fixture
def syllabus_consumer(async_user, django_session):
    """Return a syllabus consumer."""
    consumer = consumers.SyllabusBotHttpConsumer()
    consumer.scope = {
        "user": async_user,
        "cookies": {AI_SESSION_COOKIE_KEY: SESSION_KEY},
        "session": django_session,
    }
    consumer.channel_name = "test_syllabus_channel"
    return consumer


@pytest.fixture
def canvas_syllabus_consumer(async_user, django_session):
    """Return a syllabus canvas consumer."""
    consumer = consumers.CanvasSyllabusBotHttpConsumer()
    consumer.scope = {
        "user": async_user,
        "cookies": {AI_SESSION_COOKIE_KEY: SESSION_KEY},
        "session": django_session,
    }
    consumer.channel_name = "test_syllabus_canvas_channel"
    return consumer


@pytest.fixture
def tutor_consumer(async_user, django_session):
    """Return a tutor consumer."""
    consumer = consumers.TutorBotHttpConsumer()
    consumer.scope = {
        "user": async_user,
        "cookies": {AI_SESSION_COOKIE_KEY: SESSION_KEY},
        "session": django_session,
    }
    consumer.channel_name = "test_tutor_channel"
    return consumer


@pytest.fixture
def canvas_tutor_consumer(async_user, django_session):
    """Return a canvas tutor consumer."""
    consumer = consumers.CanvasTutorBotHttpConsumer()
    consumer.scope = {
        "user": async_user,
        "cookies": {AI_SESSION_COOKIE_KEY: SESSION_KEY},
        "session": django_session,
    }
    consumer.channel_name = "test_tutor_channel"
    return consumer


@pytest.fixture
def video_gpt_consumer(async_user, django_session):
    """Return a video gpt consumer."""
    consumer = consumers.VideoGPTBotHttpConsumer()
    consumer.scope = {
        "user": async_user,
        "cookies": {AI_SESSION_COOKIE_KEY: SESSION_KEY},
        "session": django_session,
    }
    consumer.channel_name = "test_video_gpt_channel"
    return consumer


@pytest.fixture
def support_consumer(async_user, django_session):
    """Return a support consumer."""
    consumer = consumers.SupportBotHttpConsumer()
    consumer.scope = {
        "user": async_user,
        "cookies": {AI_SESSION_COOKIE_KEY: SESSION_KEY},
        "session": django_session,
    }
    consumer.channel_name = "test_support_channel"
    return consumer


@pytest.fixture
def test_session_key():
    """Return a unique test session key."""
    from uuid import uuid4

    return uuid4().hex


@pytest.fixture(autouse=True)
def mock_chatbot_completion(mocker):
    """Mock chatbot completion for testing."""
    response = ["test", "response"]
    return mocker.patch(
        "ai_chatbots.chatbots.SyllabusBot.get_completion",
        return_value=MockAsyncIterator(response),
    )


@pytest.fixture
def anonymous_consumer_setup(mocker):
    """Create a consumer setup for anonymous user testing."""

    from django.contrib.auth.models import AnonymousUser

    def create_consumer(session_key, cookies=None):
        consumer = consumers.SyllabusBotHttpConsumer()
        mock_session = mocker.Mock()
        mock_session.session_key = session_key
        mock_session.save = mocker.Mock()

        consumer.scope = {
            "user": AnonymousUser(),
            "cookies": cookies or {AI_SESSION_COOKIE_KEY: session_key},
            "session": mock_session,
        }
        consumer.channel_name = "test_channel"
        return consumer

    return create_consumer


@pytest.mark.parametrize(
    ("message", "temperature", "instructions", "model"),
    [
        ("hello", 0.7, "Answer this question as best you can", "gpt-3.5-turbo"),
        ("hello", 0.7, "", "gpt-3.5-turbo"),
        ("hello", 0.6, None, "gpt-4-turbo"),
        ("hello", 0.4, None, "gpt-4o"),
        ("hello", 0.4, None, ""),
        ("hello", None, None, None),
    ],
)
async def test_recommend_agent_handle(  # noqa: PLR0913
    settings,
    mocker,
    mock_http_consumer_send,
    recommendation_consumer,
    message,
    temperature,
    instructions,
    model,
):
    """Test the receive function of the recommendation agent."""
    response = SystemMessageFactory.create()
    user = recommendation_consumer.scope["user"]
    user.is_superuser = True
    mock_completion = mocker.patch(
        "ai_chatbots.chatbots.ResourceRecommendationBot.get_completion",
        return_value=MockAsyncIterator(list(response.content.split(" "))),
    )
    data = {
        "message": message,
    }
    if temperature:
        data["temperature"] = temperature
    if instructions is not None:
        data["instructions"] = instructions
    if model is not None:
        data["model"] = model
    await recommendation_consumer.handle(json.dumps(data))
    assert (
        recommendation_consumer.bot.user_id
        == recommendation_consumer.scope["user"].global_id
    )
    mock_http_consumer_send.send_headers.assert_called_once()
    assert recommendation_consumer.bot.temperature == (
        temperature if temperature else settings.AI_DEFAULT_TEMPERATURE
    )
    assert recommendation_consumer.bot.model == (
        model if model else settings.AI_DEFAULT_RECOMMENDATION_MODEL
    )
    assert recommendation_consumer.bot.instructions == (
        instructions if instructions else prompts.PROMPT_RECOMMENDATION
    )
    mock_completion.assert_called_once_with(message, extra_state={})
    assert (
        mock_http_consumer_send.send_body.call_count
        == len(response.content.split(" ")) + 2
    )
    mock_http_consumer_send.send_body.assert_any_call(
        body=response.content.split(" ")[0].encode("utf-8"),
        more_body=True,
    )
    assert mock_http_consumer_send.send_headers.call_count == 1


async def test_recommend_agent_handle_enabled_model_for_non_staff(
    mocker, mock_http_consumer_send, recommendation_consumer
):
    """A non-staff user may choose an enabled model.

    The serializer checks it against LLMModel from inside the async handle.
    """
    model = await sync_to_async(LLMModelFactory.create)(enabled=True)
    mocker.patch(
        "ai_chatbots.chatbots.ResourceRecommendationBot.get_completion",
        return_value=MockAsyncIterator(["hi"]),
    )

    await recommendation_consumer.handle(
        json.dumps({"message": "hello", "model": model.litellm_id})
    )

    assert recommendation_consumer.bot.model == model.litellm_id


@pytest.mark.parametrize("clear_history", [True, False])
@pytest.mark.parametrize(
    ("is_anon", "cookie_name"),
    [(False, AI_THREAD_COOKIE_KEY), (True, AI_THREADS_ANONYMOUS_COOKIE_KEY)],
)
async def test_clear_history(  # noqa: PLR0913
    mocker,
    mock_http_consumer_send,
    recommendation_consumer,
    async_user,
    clear_history,
    cookie_name,
    is_anon,
):
    """Test the clear history function of the recommendation agent."""
    mocker.patch(
        "ai_chatbots.chatbots.ResourceRecommendationBot.get_completion",
    )
    bot_cookie = f"{recommendation_consumer.ROOM_NAME}_{cookie_name}"
    unique_thread_id = uuid4().hex

    session = await sync_to_async(UserChatSessionFactory.create)(
        thread_id=unique_thread_id,
        user=(None if is_anon else async_user),
        agent=recommendation_consumer.ROOM_NAME,
        dj_session_key=SESSION_KEY,
    )
    thread_id_bytes = urlsafe_base64_encode(force_bytes(session.thread_id))
    recommendation_consumer.scope["cookies"] = {
        bot_cookie: thread_id_bytes,
        AI_SESSION_COOKIE_KEY: SESSION_KEY,
    }
    recommendation_consumer.scope["user"] = AnonymousUser() if is_anon else async_user
    await recommendation_consumer.handle(
        json.dumps({"clear_history": clear_history, "message": "hello"})
    )
    args = mock_http_consumer_send.send_headers.call_args_list
    headers = args[0][-1]["headers"]

    # Find the specific cookie by name rather than relying on position
    target_cookie = None
    for header_name, header_value in headers:
        if header_name == b"Set-Cookie":
            cookie_str = header_value.decode()
            if cookie_str.startswith(f"{bot_cookie}="):
                target_cookie = cookie_str
                break

    assert target_cookie is not None, f"Cookie {bot_cookie} not found in headers"

    if cookie_name == AI_THREAD_COOKIE_KEY and not is_anon:
        # old thread id should not be present at all
        assert (thread_id_bytes in target_cookie) != clear_history
    elif is_anon and cookie_name == AI_THREADS_ANONYMOUS_COOKIE_KEY:
        # old thread id should be present in the anon cookie
        assert (thread_id_bytes in target_cookie) != clear_history
    else:
        # anon thread_ids should have been cleared from cookie
        assert target_cookie == f"{bot_cookie}=;Path=/;"


@pytest.mark.parametrize("is_anon", [True, False])
async def test_search_summary_agent_handle(
    mocker,
    mock_http_consumer_send,
    async_user,
    django_session,
    is_anon,
):
    """
    The search summary consumer should use the search summary bot and keep
    its own thread cookies, chat sessions, and throttle scope.
    """
    consumer = consumers.SearchSummaryBotHttpConsumer()
    consumer.scope = {
        "user": AnonymousUser() if is_anon else async_user,
        "cookies": {AI_SESSION_COOKIE_KEY: SESSION_KEY},
        "session": django_session,
    }
    consumer.channel_name = "test_channel"
    mock_completion = mocker.patch(
        "ai_chatbots.chatbots.SearchSummaryBot.get_completion",
        return_value=MockAsyncIterator(["summary"]),
    )

    assert consumer.ROOM_NAME == "SearchSummaryBot"
    assert consumer.ROOM_NAME != consumers.RecommendationBotHttpConsumer.ROOM_NAME
    assert consumer.throttle_scope == "search_summary_bot"

    await consumer.handle(json.dumps({"message": "hello", "clear_history": True}))

    assert isinstance(consumer.bot, SearchSummaryBot)
    assert consumer.bot.instructions == prompts.PROMPT_RECOMMENDATION
    mock_completion.assert_called_once_with("hello", extra_state={})
    headers = mock_http_consumer_send.send_headers.call_args_list[0][-1]["headers"]
    cookie_names = [
        value.decode().split("=")[0] for name, value in headers if name == b"Set-Cookie"
    ]
    assert f"SearchSummaryBot_{AI_THREAD_COOKIE_KEY}" in cookie_names
    assert f"SearchSummaryBot_{AI_THREADS_ANONYMOUS_COOKIE_KEY}" in cookie_names
    assert not any(
        name.startswith(consumers.RecommendationBotHttpConsumer.ROOM_NAME)
        for name in cookie_names
    )
    assert await UserChatSession.objects.filter(
        thread_id=consumer.thread_id, agent="SearchSummaryBot"
    ).aexists()


async def test_http_request_complete_body(mocker):
    """Test the http request function with a complete message body"""
    mock_handle = mocker.patch(
        "ai_chatbots.consumers.RecommendationBotHttpConsumer.handle"
    )
    consumer = consumers.RecommendationBotHttpConsumer()
    consumer.scope = {}
    msg = {"body": b"test message without chunks"}
    with pytest.raises(consumers.StopConsumer):
        await consumer.http_request(msg)
    mock_handle.assert_called_once_with(b"test message without chunks")


async def test_http_request_chunked_body(mocker):
    """Test the http request function with a chunked message body"""
    mock_handle = mocker.patch(
        "ai_chatbots.consumers.RecommendationBotHttpConsumer.handle"
    )
    consumer = consumers.RecommendationBotHttpConsumer()
    consumer.scope = {}

    # Test chunked message body with multiple chunks
    first_chunk = {"body": b"test", "more_body": True}
    second_chunk = {"body": b" message", "more_body": True}
    third_chunk = {"body": b" with chunks", "more_body": False}

    await consumer.http_request(first_chunk)
    await consumer.http_request(second_chunk)

    with pytest.raises(consumers.StopConsumer):
        await consumer.http_request(third_chunk)

    # Verify handle was called with the complete body from all chunks
    mock_handle.assert_called_once_with(b"test message with chunks")


async def test_http_request_error(mocker):
    """Test that exceptions in the http_request function are logged."""
    mock_log = mocker.patch("ai_chatbots.consumers.log.exception")
    mock_handle = mocker.patch(
        "ai_chatbots.consumers.RecommendationBotHttpConsumer.handle",
        side_effect=Exception("Test exception"),
    )
    consumer = consumers.RecommendationBotHttpConsumer()
    consumer.scope = {}
    with pytest.raises(consumers.StopConsumer):
        await consumer.http_request({"body": b"test"})
    mock_handle.assert_called_once()
    mock_log.assert_called_once_with("Error in handling consumer http_request")


@pytest.mark.parametrize("signed_in", [True, False])
async def test_http_request_scopes_learner_session(mocker, settings, signed_in):
    """The learner's session is available while handling the request, then gone."""
    seen = []

    async def handle(_consumer, _message):
        seen.append(has_learner_session())

    mocker.patch.object(consumers.SyllabusBotHttpConsumer, "handle", handle)
    settings.LEARNER_API_LEARN_COOKIE_NAME = "learn-session"
    consumer = consumers.SyllabusBotHttpConsumer()
    consumer.scope = {
        "user": mocker.Mock(is_authenticated=True) if signed_in else AnonymousUser(),
        "cookies": {settings.LEARNER_API_LEARN_COOKIE_NAME: "session-value"},
    }
    with pytest.raises(consumers.StopConsumer):
        await consumer.http_request({"body": b"test"})

    assert seen == [signed_in]
    assert has_learner_session() is False


@pytest.mark.parametrize("has_layer", [True, False])
async def test_disconnect(mocker, recommendation_consumer, has_layer):
    """Test the disconnect function of the recommendation agent."""
    recommendation_consumer.user_id = "Anonymous"
    mock_layer = mocker.Mock(group_discard=AsyncMock())
    if has_layer:
        recommendation_consumer.channel_layer = mock_layer
        recommendation_consumer.room_group_name = "test_name"
    await recommendation_consumer.disconnect()
    assert mock_layer.group_discard.call_count == (1 if has_layer else 0)


async def test_syllabus_create_chatbot(
    mock_http_consumer_send, syllabus_consumer, async_user
):
    """SyllabusBotHttpConsumer create_chatbot function should return syllabus bot."""
    async_user.is_staff = True
    serializer = consumers.SyllabusChatRequestSerializer(
        data={
            "message": "hello",
            "course_id": "MITx+6.00.1x",
            "collection_name": "vector512",
            "temperature": 0.7,
            "model": "gpt-3.5-turbo",
        },
        context={"user": async_user},
    )
    serializer.is_valid(raise_exception=True)
    await syllabus_consumer.prepare_response(serializer)
    chatbot = await sync_to_async(syllabus_consumer.create_chatbot)(
        serializer, InMemorySaver()
    )
    assert isinstance(chatbot, SyllabusBot)
    assert chatbot.user_id == async_user.global_id
    assert chatbot.temperature == 0.7
    assert chatbot.model == "gpt-3.5-turbo"


async def test_syllabus_create_chatbot_with_related_courses(
    mocker, mock_http_consumer_send, syllabus_consumer, async_user
):
    """
    For a program, the related courses should be its courses as looked up in
    Learn, not whatever the request sent.
    """
    program_courses = ["course-v1:MITx+14.73x", "course-v1:MITx+14.310x"]
    lookup = mocker.patch(
        "ai_chatbots.consumers.get_program_courses", return_value=program_courses
    )
    serializer = consumers.SyllabusChatRequestSerializer(
        data={
            "message": "hello",
            "course_id": "program-v1:MITx+DEDP",
            "platform": "mitxonline",
            "related_courses": ["course-v1:UAI+12"],
        }
    )
    serializer.is_valid(raise_exception=True)
    await syllabus_consumer.prepare_response(serializer)
    chatbot = await sync_to_async(syllabus_consumer.create_chatbot)(
        serializer, InMemorySaver()
    )
    lookup.assert_called_once_with("program-v1:MITx+DEDP", "mitxonline")
    assert isinstance(chatbot, SyllabusBot)
    assert chatbot.enable_related_courses is True
    assert "search_related_course_content_files" in [
        tool.name for tool in chatbot.create_tools()
    ]
    extra_state = syllabus_consumer.process_extra_state(serializer.validated_data)
    assert extra_state["related_courses"] == [program_courses]


async def test_syllabus_create_chatbot_without_related_courses(
    mock_http_consumer_send, syllabus_consumer, async_user
):
    """
    A resource that is not a program has no related courses, even if the
    request sends some.
    """
    serializer = consumers.SyllabusChatRequestSerializer(
        data={
            "message": "hello",
            "course_id": "MITx+6.00.1x",
            "related_courses": ["course-v1:UAI+12"],
        }
    )
    serializer.is_valid(raise_exception=True)
    await syllabus_consumer.prepare_response(serializer)
    chatbot = await sync_to_async(syllabus_consumer.create_chatbot)(
        serializer, InMemorySaver()
    )
    assert isinstance(chatbot, SyllabusBot)
    assert chatbot.enable_related_courses is False
    assert "search_related_course_content_files" not in [
        tool.name for tool in chatbot.create_tools()
    ]
    extra_state = syllabus_consumer.process_extra_state(serializer.validated_data)
    assert "related_courses" not in extra_state


@pytest.mark.parametrize(
    ("signed_in", "flag_on", "expected"),
    [(True, True, True), (True, False, False), (False, True, False)],
)
async def test_syllabus_create_chatbot_account_tools(  # noqa: PLR0913
    mocker,
    settings,
    mock_http_consumer_send,
    syllabus_consumer,
    async_user,
    signed_in,
    flag_on,
    expected,
):
    """Account tools are attached only for a learner session with the flag on."""
    flag = mocker.patch(
        "ai_chatbots.consumers.feature_is_enabled", return_value=flag_on
    )
    serializer = consumers.SyllabusChatRequestSerializer(
        data={"message": "hello", "course_id": "MITx+6.00.1x"}
    )
    serializer.is_valid(raise_exception=True)
    await syllabus_consumer.prepare_response(serializer)
    settings.LEARNER_API_LEARN_COOKIE_NAME = "learn-session"
    scope = {
        "user": async_user if signed_in else AnonymousUser(),
        "cookies": {settings.LEARNER_API_LEARN_COOKIE_NAME: "session-value"},
    }
    with forwarded_learner_session(scope):
        chatbot = await sync_to_async(syllabus_consumer.create_chatbot)(
            serializer, InMemorySaver()
        )

    tool_names = [tool.name for tool in chatbot.create_tools()]
    assert ("get_enrollments" in tool_names) is expected
    assert ("get_course_progress" in chatbot.instructions) is expected
    # Anonymous requests don't make a PostHog call
    assert flag.called is signed_in


async def test_canvas_syllabus_create_chatbot_no_account_tools(
    mocker,
    settings,
    mock_http_consumer_send,
    canvas_syllabus_consumer,
    async_user,
):
    """The Canvas syllabus bot never gets account tools, even with a session."""
    mocker.patch("ai_chatbots.consumers.feature_is_enabled", return_value=True)
    serializer = consumers.SyllabusChatRequestSerializer(
        data={"message": "hello", "course_id": "MITx+6.00.1x"}
    )
    serializer.is_valid(raise_exception=True)
    await canvas_syllabus_consumer.prepare_response(serializer)
    settings.LEARNER_API_LEARN_COOKIE_NAME = "learn-session"
    scope = {
        "user": async_user,
        "cookies": {settings.LEARNER_API_LEARN_COOKIE_NAME: "session-value"},
    }
    with forwarded_learner_session(scope):
        chatbot = await sync_to_async(canvas_syllabus_consumer.create_chatbot)(
            serializer, InMemorySaver()
        )

    assert chatbot.enable_account_tools is False
    assert "get_enrollments" not in [tool.name for tool in chatbot.create_tools()]


@pytest.mark.parametrize(
    "request_params",
    [
        {"message": "hello", "course_id": "MITx+6.00.1x"},
        {
            "message": "bonjour",
            "course_id": "MITx+9.00.2x",
            "collection_name": "vector512",
        },
    ],
)
def test_syllabus_process_extra_state(syllabus_consumer, request_params):
    """Test that the process_extra_state function returns the expected values."""

    assert syllabus_consumer.process_extra_state(request_params) == {
        "course_id": [request_params.get("course_id")],
        "collection_name": [request_params.get("collection_name", None)],
        "exclude_canvas": ["True"],
    }


def test_syllabus_process_extra_state_with_related_courses(syllabus_consumer):
    """Test that process_extra_state maps related_courses to related_courses in state."""
    related = ["course-v1:UAI+12", "course-v1:UAI+13"]
    result = syllabus_consumer.process_extra_state(
        {
            "message": "hello",
            "course_id": "MITx+6.00.1x",
            "related_courses": related,
        }
    )
    # One entry per turn, like the other state fields, so turns don't
    # concatenate their course ids
    assert result["related_courses"] == [related]


@pytest.mark.parametrize("platform", ["xpro", None])
def test_syllabus_process_extra_state_platform(syllabus_consumer, platform):
    """
    A platform sent with the request should reach the tools, so that a readable
    id shared by two platforms is not searched under the wrong one.
    """
    result = syllabus_consumer.process_extra_state(
        {
            "message": "hello",
            "course_id": "course-v1:PRO+AIGE",
            "platform": platform,
        }
    )
    assert result.get("platform") == ([platform] if platform else None)


def test_canvas_syllabus_process_extra_state(canvas_syllabus_consumer):
    """Test that the canvas syllabus process_extra_state function returns False for exclude_canvas."""
    assert canvas_syllabus_consumer.process_extra_state(
        {"message": "hello", "course_id": "MITx+6.00.1x"}
    ) == {
        "course_id": ["MITx+6.00.1x"],
        "collection_name": [None],
        "exclude_canvas": ["False"],
    }


async def test_canvas_syllabus_create_chatbot(mocker, canvas_syllabus_consumer):
    """The canvas bot should get the same resource identifiers as the web one"""
    mock_facts = mocker.patch(
        "ai_chatbots.chatbots.get_resource_facts", return_value=""
    )
    serializer = consumers.SyllabusChatRequestSerializer(
        data={
            "message": "test",
            "course_id": "MITx+6.00.1x",
            "platform": "mitxonline",
        }
    )
    serializer.is_valid(raise_exception=True)
    await canvas_syllabus_consumer.prepare_response(serializer)
    bot = await sync_to_async(canvas_syllabus_consumer.create_chatbot)(
        serializer, InMemorySaver()
    )
    assert bot.__class__ == consumers.CanvasSyllabusBot
    mock_facts.assert_called_once_with("MITx+6.00.1x", "mitxonline")


@pytest.mark.parametrize(
    ("user_cookie", "anon_cookie", "is_anon"),
    [
        ("1234", "", False),  # User is authenticated
        ("1234", "", True),  # User recently logged out
        ("", "4567", False),  # User just authenticated
        ("", "4567", True),  # User is anonymous
        ("", "", True),  # Anonymous user 1st message
        ("", "", False),  # Authenticated user 1st message
    ],
)
async def test_assign_thread_cookie(  # noqa: PLR0913
    settings, syllabus_consumer, async_user, user_cookie, anon_cookie, is_anon
):
    """Test the cookie handling for the consumer."""
    settings.AI_CHATBOTS_COOKIE_CROSS_SITE = True
    cookie_attrs = (
        f"Max-Age={settings.AI_CHATBOTS_COOKIE_MAX_AGE};SameSite=None;Secure;"
    )

    anon_cookie_name = (
        f"{syllabus_consumer.ROOM_NAME}_{AI_THREADS_ANONYMOUS_COOKIE_KEY}"
    )
    user_cookie_name = f"{syllabus_consumer.ROOM_NAME}_{AI_THREAD_COOKIE_KEY}"

    encoded_user_cookie = urlsafe_base64_encode(force_bytes(user_cookie))
    encoded_anon_cookie = urlsafe_base64_encode(force_bytes(anon_cookie))

    syllabus_consumer.scope["cookies"] = {
        user_cookie_name: encoded_user_cookie,
        anon_cookie_name: encoded_anon_cookie,
        AI_SESSION_COOKIE_KEY: SESSION_KEY,
    }

    user = AnonymousUser() if is_anon else async_user
    syllabus_consumer.scope["user"] = user

    # Clear out any old saved sessions
    await UserChatSession.objects.all().adelete()

    # Any thread ids in cookie should already have been saved in the database, so add them here
    if user_cookie:
        # Should already be associated with user
        await UserChatSession.objects.acreate(
            thread_id=user_cookie,
            user=(None if is_anon else user),
            agent=SyllabusBot.__name__,
            dj_session_key=SESSION_KEY,
        )
    elif anon_cookie:
        for thread in anon_cookie.split(","):
            # Should not yet be associated with user
            await UserChatSession.objects.acreate(
                thread_id=thread,
                user=None,
                agent=SyllabusBot.__name__,
                dj_session_key=SESSION_KEY,
            )

    thread_id, cookies = await syllabus_consumer.assign_thread_cookies(user)

    encoded_thread_id = urlsafe_base64_encode(force_bytes(thread_id))
    if anon_cookie:  # User is or just was anonymous
        assert thread_id == anon_cookie
        if not is_anon:  # User just authenticated, associate older sessions with user
            # Clear out anon cookie thread ids and set current thread id to auth user cookie
            assert str(cookies[1]) == f"{anon_cookie_name}=;Path=/;{cookie_attrs}"
            assert (
                str(cookies[0])
                == f"{user_cookie_name}={encoded_thread_id};Path=/;{cookie_attrs}"
            )
            for thread in anon_cookie.split(","):
                # All anon thread ids should now be associated with user
                assert await UserChatSession.objects.filter(
                    thread_id=thread, user=user, agent=SyllabusBot.__name__
                ).aexists()
        else:  # User is still anonymous
            for thread in anon_cookie.split(","):
                session = await UserChatSession.objects.aget(
                    thread_id=thread, agent=SyllabusBot.__name__
                )
                assert session.user is None
        # Current thread id should be in the correct cookie depending on user auth status
        assert encoded_thread_id in str(cookies[(1 if is_anon else 0)])
    else:  # User is either not anonymous or has no anon cookies
        assert (thread_id == user_cookie) is (user_cookie != "")
        if (
            is_anon
        ):  # User must have logged out, so current thread id should be in anon cookie
            assert (
                str(cookies[1])
                == f"{anon_cookie_name}={cookies[1].value};Path=/;{cookie_attrs}"
            )
            assert parse_thread_cookie(cookies[1].value) == ThreadCookie(
                thread_id=thread_id, object_id="", signed=True
            )
            # The user cookie is kept, to resume when the user logs back in
            assert (
                str(cookies[0])
                == f"{user_cookie_name}={encoded_user_cookie};Path=/;{cookie_attrs}"
            )


async def test_assign_thread_cookie_changed_account(syllabus_consumer, async_user):
    """Test the cookie handling if a user logs in under a different account."""
    old_thread_id = uuid4().hex
    user_cookie_name = f"{syllabus_consumer.ROOM_NAME}_{AI_THREAD_COOKIE_KEY}"

    encoded_user_cookie = urlsafe_base64_encode(force_bytes(old_thread_id))

    syllabus_consumer.scope["cookies"] = {
        user_cookie_name: encoded_user_cookie,
        AI_SESSION_COOKIE_KEY: SESSION_KEY,
    }

    syllabus_consumer.scope["user"] = async_user

    # Clear out any old saved sessions
    await UserChatSession.objects.all().adelete()

    # Associate old thread id with a different user
    await UserChatSession.objects.acreate(
        thread_id=old_thread_id,
        user=await sync_to_async(UserFactory.create)(),
        agent=SyllabusBot.__name__,
        dj_session_key="different_session_key",
    )

    thread_id, cookies = await syllabus_consumer.assign_thread_cookies(async_user)
    encoded_thread_id = urlsafe_base64_encode(force_bytes(thread_id))

    # Should have gotten assigned a new thread id
    assert thread_id != old_thread_id
    assert cookies[0].value == encoded_thread_id


async def test_assign_thread_cookie_ignores_a_signed_in_users_thread(
    syllabus_consumer, async_user
):
    """
    A request with no login must not pick up a thread that belongs to someone.

    With no anon cookie the authenticated cookie is read instead, and the
    ownership check only ran for signed-in requests. Cross-site cookies make
    that reachable: the browser sends the thread cookie without the gateway's
    login cookie, so the request arrives anonymous on the owner's thread.
    """
    owned_thread_id = uuid4().hex
    user_cookie_name = f"{syllabus_consumer.ROOM_NAME}_{AI_THREAD_COOKIE_KEY}"
    syllabus_consumer.scope["cookies"] = {
        user_cookie_name: urlsafe_base64_encode(force_bytes(owned_thread_id)),
        AI_SESSION_COOKIE_KEY: SESSION_KEY,
    }
    syllabus_consumer.scope["user"] = AnonymousUser()

    await UserChatSession.objects.all().adelete()
    await UserChatSession.objects.acreate(
        thread_id=owned_thread_id,
        user=async_user,
        agent=SyllabusBot.__name__,
        dj_session_key="the_owners_session_key",
    )

    thread_id, cookies = await syllabus_consumer.assign_thread_cookies(AnonymousUser())

    assert thread_id != owned_thread_id
    assert parse_thread_cookie(cookies[1].value).thread_id == thread_id
    # Kept for when the user logs back in
    assert cookies[0].value == urlsafe_base64_encode(force_bytes(owned_thread_id))


async def test_assign_thread_cookie_ignores_another_sessions_anon_thread(
    syllabus_consumer,
):
    """
    An anonymous thread belongs to the session that started it, and the anon
    cookie was never checked against that session.
    """
    other_thread_id = uuid4().hex
    anon_cookie_name = (
        f"{syllabus_consumer.ROOM_NAME}_{AI_THREADS_ANONYMOUS_COOKIE_KEY}"
    )
    syllabus_consumer.scope["cookies"] = {
        anon_cookie_name: urlsafe_base64_encode(force_bytes(other_thread_id)),
        AI_SESSION_COOKIE_KEY: SESSION_KEY,
    }
    syllabus_consumer.scope["user"] = AnonymousUser()

    await UserChatSession.objects.all().adelete()
    await UserChatSession.objects.acreate(
        thread_id=other_thread_id,
        user=None,
        agent=SyllabusBot.__name__,
        dj_session_key="someone_elses_session_key",
    )

    thread_id, _ = await syllabus_consumer.assign_thread_cookies(AnonymousUser())

    assert thread_id != other_thread_id


async def test_assign_thread_cookie_logged_back_in(syllabus_consumer, async_user):
    """Logging back in resumes the user's thread, and keeps the anonymous one."""
    user_thread_id, anon_thread_id = uuid4().hex, uuid4().hex
    user_cookie_name = f"{syllabus_consumer.ROOM_NAME}_{AI_THREAD_COOKIE_KEY}"
    anon_cookie_name = (
        f"{syllabus_consumer.ROOM_NAME}_{AI_THREADS_ANONYMOUS_COOKIE_KEY}"
    )
    syllabus_consumer.scope["cookies"] = {
        user_cookie_name: urlsafe_base64_encode(force_bytes(user_thread_id)),
        anon_cookie_name: urlsafe_base64_encode(force_bytes(anon_thread_id)),
        AI_SESSION_COOKIE_KEY: SESSION_KEY,
    }
    syllabus_consumer.scope["user"] = async_user
    for thread, owner in ((user_thread_id, async_user), (anon_thread_id, None)):
        await UserChatSession.objects.acreate(
            thread_id=thread,
            user=owner,
            agent=SyllabusBot.__name__,
            dj_session_key=SESSION_KEY,
        )

    thread_id, cookies = await syllabus_consumer.assign_thread_cookies(async_user)

    assert thread_id == user_thread_id
    assert cookies[1].value == ""
    anon_session = await UserChatSession.objects.aget(thread_id=anon_thread_id)
    assert anon_session.user_id == async_user.id


@pytest.mark.parametrize("cookie_user", ["other_user", "other_object"])
async def test_assign_thread_cookie_falls_back_to_anon(
    syllabus_consumer, async_user, cookie_user
):
    """An unusable user cookie falls back to the anonymous thread."""
    user_thread_id, anon_thread_id = uuid4().hex, uuid4().hex
    user_cookie_name = f"{syllabus_consumer.ROOM_NAME}_{AI_THREAD_COOKIE_KEY}"
    anon_cookie_name = (
        f"{syllabus_consumer.ROOM_NAME}_{AI_THREADS_ANONYMOUS_COOKIE_KEY}"
    )
    user_cookie = (
        f"{user_thread_id}|other_course"
        if cookie_user == "other_object"
        else user_thread_id
    )
    syllabus_consumer.scope["cookies"] = {
        user_cookie_name: urlsafe_base64_encode(force_bytes(user_cookie)),
        anon_cookie_name: urlsafe_base64_encode(
            force_bytes(f"{anon_thread_id}|this_course")
        ),
        AI_SESSION_COOKIE_KEY: SESSION_KEY,
    }
    syllabus_consumer.scope["user"] = async_user
    await UserChatSession.objects.acreate(
        thread_id=user_thread_id,
        user=(
            await sync_to_async(UserFactory.create)()
            if cookie_user == "other_user"
            else async_user
        ),
        agent=SyllabusBot.__name__,
    )
    await UserChatSession.objects.acreate(
        thread_id=anon_thread_id,
        agent=SyllabusBot.__name__,
        dj_session_key=SESSION_KEY,
    )

    thread_id, _ = await syllabus_consumer.assign_thread_cookies(
        async_user, object_id="this_course"
    )

    assert thread_id == anon_thread_id


@pytest.mark.parametrize("sign", [False, True])
@pytest.mark.parametrize("same_session", [True, False])
async def test_assign_thread_cookie_anon_thread_needs_its_session(
    syllabus_consumer, same_session, sign
):
    """
    An anonymous thread in the cookie is only resumed by the session that
    started it, signed or not, and the response sets a signed cookie.
    """
    anon_thread_id = uuid4().hex
    anon_cookie_name = (
        f"{syllabus_consumer.ROOM_NAME}_{AI_THREADS_ANONYMOUS_COOKIE_KEY}"
    )
    syllabus_consumer.scope["cookies"] = {
        anon_cookie_name: encode_thread_cookie(
            anon_thread_id, "this_course", sign=sign
        ),
        AI_SESSION_COOKIE_KEY: (SESSION_KEY if same_session else uuid4().hex),
    }
    syllabus_consumer.scope["user"] = AnonymousUser()
    await UserChatSession.objects.acreate(
        thread_id=anon_thread_id,
        agent=SyllabusBot.__name__,
        dj_session_key=SESSION_KEY,
    )

    thread_id, cookies = await syllabus_consumer.assign_thread_cookies(
        AnonymousUser(), object_id="this_course"
    )

    assert (thread_id == anon_thread_id) is same_session
    assert parse_thread_cookie(cookies[1].value) == ThreadCookie(
        thread_id=thread_id, object_id="this_course", signed=True
    )
    # Lasts as long as the thread cookie, so the thread survives a browser restart
    assert cookies[2].max_age == settings.AI_CHATBOTS_COOKIE_MAX_AGE


async def test_assign_thread_cookie_object_id_with_a_separator(syllabus_consumer):
    """An object id holding '|', like a Canvas problem set title, still continues."""
    anon_thread_id = uuid4().hex
    object_id = "course-v1:MITx+6.00x+1T2026 - Part A | Part B"
    anon_cookie_name = (
        f"{syllabus_consumer.ROOM_NAME}_{AI_THREADS_ANONYMOUS_COOKIE_KEY}"
    )
    syllabus_consumer.scope["user"] = AnonymousUser()
    syllabus_consumer.scope["cookies"] = {
        anon_cookie_name: encode_thread_cookie(anon_thread_id, object_id, sign=False),
        AI_SESSION_COOKIE_KEY: SESSION_KEY,
    }
    await UserChatSession.objects.acreate(
        thread_id=anon_thread_id,
        agent=SyllabusBot.__name__,
        dj_session_key=SESSION_KEY,
    )

    thread_id, _ = await syllabus_consumer.assign_thread_cookies(
        AnonymousUser(), object_id=object_id
    )

    assert thread_id == anon_thread_id


@pytest.mark.parametrize(
    "cookie_value",
    [
        "!!not-base64!!",
        "abc:def",
        urlsafe_base64_encode(b"\xff\xfe"),
        # Postgres can't store or look up a NUL
        urlsafe_base64_encode(b"abc\x00def"),
    ],
)
async def test_unreadable_thread_cookie_starts_a_new_thread(
    mock_http_consumer_send, syllabus_consumer, cookie_value
):
    """A cookie we can't read starts a new thread instead of failing every message."""
    anon_cookie_name = (
        f"{syllabus_consumer.ROOM_NAME}_{AI_THREADS_ANONYMOUS_COOKIE_KEY}"
    )
    syllabus_consumer.scope["user"] = AnonymousUser()
    syllabus_consumer.scope["cookies"] = {
        anon_cookie_name: cookie_value,
        AI_SESSION_COOKIE_KEY: SESSION_KEY,
    }

    await syllabus_consumer.handle('{"message": "hello", "course_id": "MITx+6.00.1x"}')

    send_headers = mock_http_consumer_send.send_headers
    assert send_headers.call_args.kwargs["status"] == 200
    new_value = set_cookie_values(send_headers)[anon_cookie_name]
    assert parse_thread_cookie(new_value).thread_id == syllabus_consumer.thread_id


def set_cookie_values(send_headers) -> dict[str, str]:
    """Return the cookie names and values a mocked send_headers call set."""
    values = {}
    for name, value in send_headers.call_args.kwargs["headers"]:
        if name == b"Set-Cookie":
            cookie_name, _, rest = value.decode().partition("=")
            values[cookie_name] = rest.split(";", 1)[0]
    return values


def canvas_request(consumer_class, thread_id, session, *, sign=True, object_id=""):
    """Build a Canvas xblock request: anonymous, with only the thread cookie."""
    consumer = consumer_class()
    consumer.scope = {
        "user": AnonymousUser(),
        "session": session,
        "cookies": {
            f"{consumer.ROOM_NAME}_{AI_THREADS_ANONYMOUS_COOKIE_KEY}": (
                encode_thread_cookie(thread_id, object_id, sign=sign)
            )
        },
    }
    return consumer


CANVAS_CONSUMERS = [
    consumers.CanvasSyllabusBotHttpConsumer,
    consumers.CanvasTutorBotHttpConsumer,
]


@pytest.mark.parametrize("consumer_class", CANVAS_CONSUMERS)
@pytest.mark.parametrize(
    "stored_key",
    [
        None,
        "5f1c0de7a9b24c6e8d3f1a2b4c6d8e0f",
        # Rows saved while every Canvas request shared one key
        "canvas-tutor",
    ],
)
async def test_canvas_consumer_continues_with_its_signed_cookie(
    consumer_class, stored_key, django_session
):
    """
    The xblock sends back only the thread cookie, so a signed one is what shows
    the thread is the caller's, whatever session key the thread was saved with.
    """
    thread_id = uuid4().hex
    consumer = canvas_request(consumer_class, thread_id, django_session)
    if stored_key is not None:
        await UserChatSession.objects.acreate(
            thread_id=thread_id, agent=consumer.ROOM_NAME, dj_session_key=stored_key
        )

    assigned, cookies = await consumer.assign_thread_cookies(AnonymousUser())

    assert assigned == thread_id
    # New rows get a random key of their own, never a shared one
    assert re.fullmatch(r"[0-9a-f]{32}", consumer.session_key)
    anon_cookie = next(
        c for c in cookies if c.name.endswith(AI_THREADS_ANONYMOUS_COOKIE_KEY)
    )
    assert parse_thread_cookie(anon_cookie.value) == ThreadCookie(
        thread_id=thread_id, object_id="", signed=True
    )


@pytest.mark.parametrize("consumer_class", CANVAS_CONSUMERS)
@pytest.mark.parametrize(
    "case",
    ["unsigned", "signed_in_user", "other_agent", "body_only"],
)
async def test_canvas_consumer_refuses_threads_it_cannot_prove(
    consumer_class, case, async_user, django_session
):
    """
    Knowing a thread id isn't enough to continue it on Canvas: it takes the
    cookie learn-ai signed for that thread, for an anonymous thread of this bot.
    """
    thread_id = uuid4().hex
    consumer = canvas_request(
        consumer_class, thread_id, django_session, sign=case != "unsigned"
    )
    body_thread_id = None
    if case == "body_only":
        consumer.scope["cookies"] = {}
        body_thread_id = thread_id
    await UserChatSession.objects.acreate(
        thread_id=thread_id,
        user=async_user if case == "signed_in_user" else None,
        agent="SupportBot" if case == "other_agent" else consumer.ROOM_NAME,
        dj_session_key=uuid4().hex,
    )

    assigned, _ = await consumer.assign_thread_cookies(
        AnonymousUser(), thread_id=body_thread_id
    )

    assert assigned != thread_id


async def test_canvas_tutor_keeps_problem_sets_apart(django_session):
    """
    The xblock sends the same cookie for every problem set in a block, so a
    thread only continues for the problem set it was started for.
    """
    thread_id = uuid4().hex
    consumer = canvas_request(
        consumers.CanvasTutorBotHttpConsumer,
        thread_id,
        django_session,
        object_id="run - Set 1",
    )
    await UserChatSession.objects.acreate(
        thread_id=thread_id, agent=consumer.ROOM_NAME, dj_session_key=uuid4().hex
    )

    same, _ = await consumer.assign_thread_cookies(
        AnonymousUser(), object_id="run - Set 1"
    )
    other, _ = await consumer.assign_thread_cookies(
        AnonymousUser(), object_id="run - Set 2"
    )

    assert same == thread_id
    assert other != thread_id


async def test_canvas_consumer_keeps_a_valid_session_cookie(django_session):
    """The session cookie a Canvas response sets is the caller's own key."""
    consumer = canvas_request(
        consumers.CanvasSyllabusBotHttpConsumer, uuid4().hex, django_session
    )
    consumer.scope["cookies"][AI_SESSION_COOKIE_KEY] = SESSION_KEY

    _, cookies = await consumer.assign_thread_cookies(AnonymousUser())

    session_cookie = next(c for c in cookies if c.name == AI_SESSION_COOKIE_KEY)
    assert session_cookie.value == SESSION_KEY


@pytest.mark.parametrize("sign", [False, True])
@pytest.mark.parametrize(
    "consumer_class",
    [
        consumers.DemoCanvasSyllabusBotHttpConsumer,
        consumers.DemoCanvasTutorBotHttpConsumer,
    ],
)
async def test_demo_canvas_consumer_needs_the_session_key(
    consumer_class, sign, django_session
):
    """The browser calls the demo consumers, so they keep the session-key rule."""
    thread_id = uuid4().hex
    consumer = canvas_request(consumer_class, thread_id, django_session, sign=sign)
    await UserChatSession.objects.acreate(
        thread_id=thread_id, agent=consumer.ROOM_NAME, dj_session_key=uuid4().hex
    )

    assigned, _ = await consumer.assign_thread_cookies(AnonymousUser())

    assert assigned != thread_id


@pytest.mark.parametrize(
    "cookie_key",
    [None, "", "e30-1v2x3y", "5F1C0DE7A9B24C6E8D3F1A2B4C6D8E0F", "canvas-syllabus"],
)
async def test_session_key_is_random_unless_well_formed(syllabus_consumer, cookie_key):
    """A missing or malformed key is replaced, and each replacement is new."""
    syllabus_consumer.scope["user"] = AnonymousUser()
    syllabus_consumer.scope["cookies"] = (
        {} if cookie_key is None else {AI_SESSION_COOKIE_KEY: cookie_key}
    )

    await syllabus_consumer.assign_thread_cookies(AnonymousUser())
    first = syllabus_consumer.session_key
    await syllabus_consumer.assign_thread_cookies(AnonymousUser())

    assert first != cookie_key
    assert len(first) == 32
    assert syllabus_consumer.session_key != first


async def test_old_format_session_key_is_replaced_at_login(
    syllabus_consumer, async_user
):
    """Session keys in an older format are not reused at sign-in."""
    old_key = "e30-1v2x3y"
    anon_thread_id = uuid4().hex
    anon_cookie_name = (
        f"{syllabus_consumer.ROOM_NAME}_{AI_THREADS_ANONYMOUS_COOKIE_KEY}"
    )
    syllabus_consumer.scope["cookies"] = {
        anon_cookie_name: urlsafe_base64_encode(force_bytes(anon_thread_id)),
        AI_SESSION_COOKIE_KEY: old_key,
    }
    syllabus_consumer.scope["user"] = async_user
    await UserChatSession.objects.acreate(
        thread_id=anon_thread_id, agent=SyllabusBot.__name__, dj_session_key=old_key
    )

    thread_id, _ = await syllabus_consumer.assign_thread_cookies(async_user)

    assert thread_id != anon_thread_id
    session = await UserChatSession.objects.aget(thread_id=anon_thread_id)
    assert session.user_id is None


@pytest.mark.parametrize(
    ("is_anon", "is_authorized", "same_key"),
    [
        (True, False, True),
        (True, False, False),
        (False, True, True),
        (False, True, False),
        (False, False, False),
    ],
)
async def test_assign_thread_cookie_passed_thread(
    syllabus_consumer, async_user, is_anon, is_authorized, same_key
):
    """
    The thread_id in the request should override any cookies for an authorized user.
    """
    original_thread_id = uuid4().hex
    encoded_original_id = urlsafe_base64_encode(force_bytes(original_thread_id))
    requested_thread_id = uuid4().hex
    encoded_requested_id = urlsafe_base64_encode(force_bytes(requested_thread_id))
    session_key = uuid4().hex

    user_cookie_name = f"{syllabus_consumer.ROOM_NAME}_{AI_THREAD_COOKIE_KEY}"
    syllabus_consumer.scope["cookies"] = {
        user_cookie_name: encoded_original_id,
        AI_SESSION_COOKIE_KEY: session_key if same_key else uuid4().hex,
    }

    user = AnonymousUser() if is_anon else async_user
    await sync_to_async(UserChatSessionFactory.create)(
        thread_id=requested_thread_id,
        user=(async_user if is_authorized else None),
        dj_session_key=session_key,
    )
    assigned_thread_id, cookies = await syllabus_consumer.assign_thread_cookies(
        thread_id=requested_thread_id, user=user
    )
    if is_anon and same_key:
        assert await UserChatSession.objects.filter(
            user=None, thread_id=requested_thread_id, dj_session_key=session_key
        ).aexists()
    assert assigned_thread_id == (
        requested_thread_id
        if is_authorized or (is_anon and same_key)
        else original_thread_id
    )
    assert (encoded_requested_id == cookies[0].value) is (is_authorized and not is_anon)
    anon_cookie = parse_thread_cookie(cookies[1].value)
    assert (
        anon_cookie is not None and anon_cookie.thread_id == requested_thread_id
    ) is (is_anon and same_key)


async def test_passed_thread_id_cannot_smuggle_another_thread(syllabus_consumer):
    """
    A thread id sent in the request can't hold the cookie's separator. The
    part before it is read back from the cookie as the thread id, so this would
    sign a cookie for someone else's thread.
    """
    victim_thread_id = uuid4().hex
    await UserChatSession.objects.acreate(
        thread_id=victim_thread_id,
        agent=SyllabusBot.__name__,
        dj_session_key=uuid4().hex,
    )
    syllabus_consumer.scope["user"] = AnonymousUser()

    assigned, cookies = await syllabus_consumer.assign_thread_cookies(
        AnonymousUser(), thread_id=f"{victim_thread_id}|x"
    )

    assert "|" not in assigned
    assert parse_thread_cookie(cookies[1].value).thread_id != victim_thread_id


async def test_consumer_handle(mocker, mock_http_consumer_send, syllabus_consumer):
    """Test the handle function of the consumer."""
    response = SystemMessageFactory.create().content.split(" ")
    mock_completion = mocker.patch(
        "ai_chatbots.chatbots.SyllabusBot.get_completion",
        return_value=MockAsyncIterator(list(response)),
    )
    payload = {
        "message": "what are the prerequisites",
        "course_id": "MITx+6.00.1x",
        "collection_name": "vector512",
    }
    await syllabus_consumer.handle(json.dumps(payload))
    mock_completion.assert_called_once_with(
        payload["message"],
        extra_state={
            "course_id": [payload["course_id"]],
            "collection_name": [payload["collection_name"]],
            "exclude_canvas": ["True"],
        },
    )
    assert await UserChatSession.objects.filter(
        thread_id=syllabus_consumer.thread_id,
        user=syllabus_consumer.scope["user"],
        title=payload["message"],
        agent=SyllabusBot.__name__,
    ).aexists()


async def test_consumer_handle_closes_the_completion_when_a_send_fails(
    mocker, mock_http_consumer_send, syllabus_consumer
):
    """A failed send closes the completion in the consumer's task, ending its trace."""
    closed = []

    async def completion(*_args, **_kwargs):
        try:
            yield "first"
            yield "second"
        finally:
            closed.append(True)

    mocker.patch(
        "ai_chatbots.chatbots.SyllabusBot.get_completion", side_effect=completion
    )

    def send_chunk(chunk, *_args, **_kwargs):
        if chunk == "first":
            raise ConnectionResetError

    mocker.patch.object(syllabus_consumer, "send_chunk", side_effect=send_chunk)
    payload = {
        "message": "what are the prerequisites",
        "course_id": "MITx+6.00.1x",
        "collection_name": "vector512",
    }
    await syllabus_consumer.handle(json.dumps(payload))
    assert closed == [True]


async def test_consumer_handle_traces_course_id(
    mocker, mock_http_consumer_send, syllabus_consumer
):
    """The root LangSmith trace should be tagged with the course being asked about."""
    response = SystemMessageFactory.create().content.split(" ")
    mocker.patch(
        "ai_chatbots.chatbots.SyllabusBot.get_completion",
        return_value=MockAsyncIterator(list(response)),
    )
    mock_trace = mocker.patch("ai_chatbots.consumers.trace")
    payload = {
        "message": "what are the prerequisites",
        "course_id": "MITx+6.00.1x",
        "collection_name": "vector512",
    }

    await syllabus_consumer.handle(json.dumps(payload))

    metadata = mock_trace.call_args.kwargs["metadata"]
    assert metadata["course_id"] == payload["course_id"]
    assert metadata["collection_name"] == payload["collection_name"]
    # exclude_canvas is state, not a resource identifier, so it stays out
    assert "exclude_canvas" not in metadata


@pytest.mark.parametrize(
    ("error_class", "expected_status", "headers_sent"),
    [
        (ValidationError, 400, True),
        (json.JSONDecodeError, 400, False),
        (Exception, 500, True),
        (ValueError, 500, False),
    ],
)
async def test_handle_errors(
    mocker, syllabus_consumer, error_class, expected_status, headers_sent
):
    """Test that the handle function sends the correct error response."""
    mock_send = mocker.patch(
        "ai_chatbots.consumers.AsyncHttpConsumer.send", new_callable=AsyncMock
    )

    # Raise an error in the right place depending on headers_sent
    error_message = "Major malfunction"
    error = (
        error_class(error_message, doc="doc", pos=0)
        if error_class == json.JSONDecodeError
        else error_class(error_message)
    )
    if headers_sent:
        mocker.patch(
            "ai_chatbots.consumers.SyllabusBot.get_completion",
            side_effect=error,
        )
    else:
        mocker.patch(
            "ai_chatbots.consumers.SyllabusBotHttpConsumer.create_chatbot",
            side_effect=error,
        )

    expected_msg = json.dumps({"error": {"message": str(error)}})

    await syllabus_consumer.handle('{"message": "hello", "course_id": "MITx+6.00.1x"}')
    # If error occurs after headers are sent, the status will be 200, that ship has sailed
    if headers_sent:
        mock_send.assert_any_call(
            {
                "type": "http.response.body",
                "body": f"<!-- {expected_msg} -->".encode(),
                "more_body": True,
            }
        )
    else:
        # Find the http.response.start call and verify status + base headers
        start_call = next(
            call
            for call in mock_send.call_args_list
            if call.args and call.args[0].get("type") == "http.response.start"
        )
        start_msg = start_call.args[0]
        assert start_msg["status"] == expected_status
        assert (b"Cache-Control", b"no-cache") in start_msg["headers"]
        assert (b"Content-Type", b"application/json") in start_msg["headers"]
        assert (b"Connection", b"close") in start_msg["headers"]
        # Only the CSRF cookie, never a thread or session cookie
        assert [
            value
            for name, value in start_msg["headers"]
            if name == b"Set-Cookie"
            and not value.startswith(f"{settings.CSRF_COOKIE_NAME}=".encode())
        ] == []
        mock_send.assert_any_call(
            {
                "type": "http.response.body",
                "body": expected_msg.encode(),
                "more_body": True,
            }
        )


@pytest.mark.parametrize(
    ("wait_time", "formatted_time"),
    [
        (35, "35s"),
        (68, "1m 8s"),
        (3600, "1h"),
        (86400, "1d"),
        (90061, "1d 1h"),
        (360000, "4d 4h"),
    ],
)
async def test_rate_limit_message(mocker, wait_time, formatted_time, django_session):
    """Test that a user gets a rate limit message if they are rate limited."""
    mocker.patch(
        "ai_chatbots.consumers.SyllabusBotHttpConsumer.check_throttles",
        side_effect=AsyncThrottled(wait_time),
    )
    mocker.patch("ai_chatbots.consumers.AsyncHttpConsumer.send", new_callable=AsyncMock)
    mock_send_chunk = mocker.patch(
        "ai_chatbots.consumers.SyllabusBotHttpConsumer.send_chunk"
    )
    consumer = consumers.SyllabusBotHttpConsumer()
    consumer.scope = {
        "user": AnonymousUser(),
        "session": django_session,
        "cookies": {AI_SESSION_COOKIE_KEY: SESSION_KEY},
    }
    await consumer.handle('{"message": "hello", "course_id": "MITx+6.00.1x"}')
    mock_send_chunk.assert_any_call(
        f"You have reached the maximum number of chat requests.\
                \nPlease try again in {formatted_time}."
    )


# Django unquotes the octal escapes to CR/LF, and base64 decoding skips them,
# so without the format check this reads as the thread "abc"
CRLF_COOKIE = '"YWJj\\015\\012"'


@pytest.mark.parametrize("throttled", [True, False])
async def test_response_sends_back_only_cookies_we_could_issue(
    mock_http_consumer_send, mocker, django_session, throttled
):
    """
    A throttled response sets the request's own thread and session cookies, so
    the xblock keeps its thread. No response echoes a cookie that unquotes to
    control characters into Set-Cookie.
    """
    if throttled:
        mocker.patch(
            "ai_chatbots.consumers.SyllabusBotHttpConsumer.check_throttles",
            side_effect=AsyncThrottled(30),
        )
    consumer = consumers.SyllabusBotHttpConsumer()
    consumer.channel_name = "test_channel"
    anon_cookie_name = f"{consumer.ROOM_NAME}_{AI_THREADS_ANONYMOUS_COOKIE_KEY}"
    auth_cookie_name = f"{consumer.ROOM_NAME}_{AI_THREAD_COOKIE_KEY}"
    anon_value = encode_thread_cookie(uuid4().hex, "MITx+6.00.1x", sign=False)
    consumer.scope = {
        "user": AnonymousUser(),
        "session": django_session,
        "cookies": parse_cookie(
            f"{anon_cookie_name}={anon_value}; {auth_cookie_name}={CRLF_COOKIE}; "
            f"{AI_SESSION_COOKIE_KEY}={SESSION_KEY}"
        ),
    }
    assert "\r\n" in consumer.scope["cookies"][auth_cookie_name]

    await consumer.handle('{"message": "hello", "course_id": "MITx+6.00.1x"}')

    headers = mock_http_consumer_send.send_headers.call_args.kwargs["headers"]
    assert not any(b"\r" in value or b"\n" in value for _, value in headers)
    values = set_cookie_values(mock_http_consumer_send.send_headers)
    assert values[AI_SESSION_COOKIE_KEY] == SESSION_KEY
    if throttled:
        assert values[anon_cookie_name] == anon_value
        assert auth_cookie_name not in values
    else:
        assert values[auth_cookie_name] == ""


async def test_throttled_response_re_signs_a_signed_cookie(
    mock_http_consumer_send, mocker, django_session
):
    """
    A throttled response renews the cookie's lifetime, so it renews the
    signature too. Otherwise the browser keeps a cookie whose signature has
    already expired.
    """
    mocker.patch(
        "ai_chatbots.consumers.SyllabusBotHttpConsumer.check_throttles",
        side_effect=AsyncThrottled(30),
    )
    consumer = consumers.SyllabusBotHttpConsumer()
    consumer.channel_name = "test_channel"
    anon_cookie_name = f"{consumer.ROOM_NAME}_{AI_THREADS_ANONYMOUS_COOKIE_KEY}"
    thread_id = uuid4().hex
    with freeze_time("2026-12-01 12:00:00"):
        signed_value = encode_thread_cookie(thread_id, "MITx+6.00.1x", sign=True)
    consumer.scope = {
        "user": AnonymousUser(),
        "session": django_session,
        "cookies": {anon_cookie_name: signed_value},
    }

    with freeze_time("2026-12-07 12:00:00"):
        await consumer.handle('{"message": "hello", "course_id": "MITx+6.00.1x"}')

    resent = set_cookie_values(mock_http_consumer_send.send_headers)[anon_cookie_name]
    assert resent != signed_value
    # 7 days after the first signature, but only 1 after the new one
    with freeze_time("2026-12-08 12:00:01"):
        assert parse_thread_cookie(signed_value) is None
        assert parse_thread_cookie(resent) == ThreadCookie(
            thread_id=thread_id, object_id="MITx+6.00.1x", signed=True
        )


async def test_edx_tutor_handle_traces_edx_module_id(
    mocker, mock_http_consumer_send, tutor_consumer
):
    """The edx tutor traces its module id, the identifier its request carries."""
    response = SystemMessageFactory.create()
    tutor_consumer.scope["user"].is_superuser = True
    mocker.patch(
        "ai_chatbots.chatbots.get_problem_from_edx_block",
        new_callable=AsyncMock,
        return_value=("problem_xml", "problem_set_xml"),
    )
    mocker.patch(
        "ai_chatbots.chatbots.TutorBot.get_completion",
        return_value=MockAsyncIterator(list(response.content.split(" "))),
    )
    mock_trace = mocker.patch("ai_chatbots.consumers.trace")
    data = {
        "message": "What should i try next?",
        "edx_module_id": ("block-v1:MITxT+3.012Sx+3T2024+type@problem+block@abc123"),
        "block_siblings": ["block1", "block2"],
    }

    await tutor_consumer.handle(json.dumps(data))

    metadata = mock_trace.call_args.kwargs["metadata"]
    assert metadata["edx_module_id"] == data["edx_module_id"]
    # the edx request carries no course run field, so it is derived from the
    # module id, which embeds it
    assert metadata["run_readable_id"] == "course-v1:MITxT+3.012Sx+3T2024"
    # the edx request carries no problem set, so it is not traced as None
    assert "problem_set_title" not in metadata


async def test_tutor_agent_handle(
    mocker,
    mock_http_consumer_send,
    tutor_consumer,
):
    """Test the receive function of the recommendation agent."""
    response = SystemMessageFactory.create()
    user = tutor_consumer.scope["user"]
    user.is_superuser = True
    mocker.patch(
        "ai_chatbots.chatbots.get_problem_from_edx_block",
        new_callable=AsyncMock,
        return_value=("problem_xml", "problem_set_xml"),
    )
    mock_completion = mocker.patch(
        "ai_chatbots.chatbots.TutorBot.get_completion",
        return_value=MockAsyncIterator(list(response.content.split(" "))),
    )
    message = "What should i try next?"
    data = {
        "message": message,
        "edx_module_id": "block1",
        "block_siblings": ["block1", "block2"],
    }

    await tutor_consumer.handle(json.dumps(data))

    mock_http_consumer_send.send_headers.assert_called_once()

    mock_completion.assert_called_once_with(message, extra_state=None)
    assert (
        mock_http_consumer_send.send_body.call_count
        == len(response.content.split(" ")) + 2
    )
    mock_http_consumer_send.send_body.assert_any_call(
        body=response.content.split(" ")[0].encode("utf-8"),
        more_body=True,
    )
    assert mock_http_consumer_send.send_headers.call_count == 1


async def test_canvas_tutor_handle_traces_run_and_problem_set(
    mocker, mock_http_consumer_send, canvas_tutor_consumer
):
    """The root trace should carry the tutor's course run and problem set."""
    response = SystemMessageFactory.create()
    canvas_tutor_consumer.scope["user"].is_superuser = True
    mocker.patch(
        "ai_chatbots.chatbots.get_canvas_problem_set",
        new_callable=AsyncMock,
        return_value="problem_set",
    )
    mocker.patch(
        "ai_chatbots.chatbots.TutorBot.get_completion",
        return_value=MockAsyncIterator(list(response.content.split(" "))),
    )
    mock_trace = mocker.patch("ai_chatbots.consumers.trace")
    data = {
        "message": "What should i try next?",
        "run_readable_id": "run1",
        "problem_set_title": "Problem Set 1",
    }

    await canvas_tutor_consumer.handle(json.dumps(data))

    metadata = mock_trace.call_args.kwargs["metadata"]
    assert metadata["run_readable_id"] == data["run_readable_id"]
    assert metadata["problem_set_title"] == data["problem_set_title"]


async def canvas_test_tutor_agent_handle(
    mocker,
    mock_http_consumer_send,
    canvas_tutor_consumer,
):
    """Test the receive function of the recommendation agent."""
    response = SystemMessageFactory.create()
    user = canvas_tutor_consumer.scope["user"]
    user.is_superuser = True
    mocker.patch(
        "ai_chatbots.chatbots.get_canvas_problem_set",
        new_callable=AsyncMock,
        return_value="problem_set",
    )
    mock_completion = mocker.patch(
        "ai_chatbots.chatbots.TutorBot.get_completion",
        return_value=MockAsyncIterator(list(response.content.split(" "))),
    )
    message = "What should i try next?"
    data = {
        "message": message,
        "run_readable_id": "run1",
        "problem_set_title": "Problem Set 1",
    }

    await canvas_tutor_consumer.handle(json.dumps(data))

    mock_http_consumer_send.send_headers.assert_called_once()

    mock_completion.assert_called_once_with(message, extra_state=None)
    assert (
        mock_http_consumer_send.send_body.call_count
        == len(response.content.split(" ")) + 2
    )
    mock_http_consumer_send.send_body.assert_any_call(
        body=response.content.split(" ")[0].encode("utf-8"),
        more_body=True,
    )
    assert mock_http_consumer_send.send_headers.call_count == 1

    user_chat = await UserChatSession.objects.aget(
        thread_id=canvas_tutor_consumer.thread_id,
        user=canvas_tutor_consumer.scope["user"],
        title=data["message"],
        agent="TutorBot",
    )

    assert user_chat is not None

    assert user_chat.object_id == "run1 - Problem Set 1"


async def test_video_gpt_create_chatbot(
    mock_http_consumer_send, video_gpt_consumer, async_user
):
    """VideoGPTBotHttpConsumer create_chatbot function should return VideoGPTBot."""
    async_user.is_staff = True
    serializer = consumers.VideoGPTRequestSerializer(
        data={
            "message": "What is this video about?",
            "transcript_asset_id": "asset-v1:xPRO+LASERxE3+R15+type@asset+block@469c03c4-581a-4687-a9ca-7a1c4047832d-en",
            "temperature": 0.7,
            "model": "gpt-3.5-turbo",
        },
        context={"user": async_user},
    )
    serializer.is_valid(raise_exception=True)
    await video_gpt_consumer.prepare_response(serializer)
    chatbot = await sync_to_async(video_gpt_consumer.create_chatbot)(
        serializer, InMemorySaver()
    )
    assert isinstance(chatbot, VideoGPTBot)
    assert chatbot.user_id == async_user.global_id
    assert chatbot.temperature == 0.7
    assert chatbot.model == "gpt-3.5-turbo"


async def test_video_gpt_handle_traces_asset_and_run(
    mocker, mock_http_consumer_send, video_gpt_consumer
):
    """The video gpt trace should carry the asset id and its course run."""
    response = SystemMessageFactory.create().content.split(" ")
    mocker.patch(
        "ai_chatbots.chatbots.VideoGPTBot.get_completion",
        return_value=MockAsyncIterator(list(response)),
    )
    mock_trace = mocker.patch("ai_chatbots.consumers.trace")
    payload = {
        "message": "what is this video about?",
        "transcript_asset_id": (
            "asset-v1:xPRO+LASERxE3+R15+type@asset+block@469c03c4-en"
        ),
    }

    await video_gpt_consumer.handle(json.dumps(payload))

    metadata = mock_trace.call_args.kwargs["metadata"]
    assert metadata["transcript_asset_id"] == payload["transcript_asset_id"]
    # the course run is derived from the asset id, which embeds it
    assert metadata["run_readable_id"] == "course-v1:xPRO+LASERxE3+R15"


async def test_video_agent_consumer_handle(
    mocker, mock_http_consumer_send, video_gpt_consumer
):
    """Test the handle function of the video gpt consumer."""
    response = SystemMessageFactory.create().content.split(" ")
    mock_completion = mocker.patch(
        "ai_chatbots.chatbots.VideoGPTBot.get_completion",
        return_value=MockAsyncIterator(list(response)),
    )
    payload = {
        "message": "what is this video about?",
        "transcript_asset_id": "asset-v1:xPRO+LASERxE3+R15+type@asset+block@469c03c4-581a-4687-a9ca-7a1c4047832d-en",
    }
    await video_gpt_consumer.handle(json.dumps(payload))
    mock_completion.assert_called_once_with(
        payload["message"],
        extra_state={
            "transcript_asset_id": [payload["transcript_asset_id"]],
        },
    )
    assert await UserChatSession.objects.filter(
        thread_id=video_gpt_consumer.thread_id,
        user=video_gpt_consumer.scope["user"],
        title=payload["message"],
        agent=VideoGPTBot.__name__,
    ).aexists()


async def test_anonymous_user_session_cookie_assignment(
    mocker, mock_http_consumer_send, test_session_key
):
    """Test that anonymous users get assigned a non-blank session cookie and UserChatSession is created."""
    from django.contrib.auth.models import AnonymousUser

    from ai_chatbots.constants import AI_SESSION_COOKIE_KEY

    # Create a consumer with an anonymous user and no session cookie
    consumer = consumers.SyllabusBotHttpConsumer()
    mock_session = mocker.Mock()
    mock_session.session_key = test_session_key
    mock_session.save = mocker.Mock()

    consumer.scope = {
        "user": AnonymousUser(),
        "cookies": {},  # No session cookie initially
        "session": mock_session,
    }
    consumer.channel_name = "test_channel"

    # Clear any existing sessions
    await UserChatSession.objects.all().adelete()

    payload = {
        "message": "test message",
        "course_id": "MITx+6.00.1x",
    }

    await consumer.handle(json.dumps(payload))

    # Verify the session cookie was assigned
    headers = mock_http_consumer_send.send_headers.call_args[1]["headers"]
    session_cookie = None
    for header in headers:
        if header[0] == b"Set-Cookie" and AI_SESSION_COOKIE_KEY.encode() in header[1]:
            session_cookie = header[1].decode()
            break

    assert session_cookie is not None
    assert f"{AI_SESSION_COOKIE_KEY}=" in session_cookie
    # Extract the cookie value (everything after the = and before any ;)
    cookie_value = session_cookie.split(f"{AI_SESSION_COOKIE_KEY}=")[1].split(";")[0]
    assert cookie_value != ""
    assert cookie_value is not None

    # Verify UserChatSession was created with correct dj_session_key
    session = await UserChatSession.objects.aget(
        thread_id=consumer.thread_id,
        user=None,  # Should be None for anonymous user
        agent="SyllabusBot",
    )
    assert session.dj_session_key == cookie_value
    assert session.dj_session_key != ""


async def test_session_cookie_lasts_as_long_as_the_thread_cookies(syllabus_consumer):
    """
    An anonymous thread only resumes while its session key still matches, so a
    session-scoped cookie here would cut continuity to one browser session while
    the thread cookie it is checked against lives for a week.
    """
    _, cookies = await syllabus_consumer.assign_thread_cookies(AnonymousUser())

    session_cookie = next(c for c in cookies if c.name == AI_SESSION_COOKIE_KEY)
    assert session_cookie.max_age == settings.AI_CHATBOTS_COOKIE_MAX_AGE


async def test_anonymous_user_login_session_association(  # noqa: PLR0913
    mocker,
    mock_http_consumer_send,
    async_user,
    anonymous_consumer_setup,
    test_session_key,
    client,
):
    """
    Test that when an anonymous user logs in, their sessions are associated
    with their user account via Consumer.handle flow.
    """
    from ai_chatbots.constants import (
        AI_SESSION_COOKIE_KEY,
        AI_THREADS_ANONYMOUS_COOKIE_KEY,
    )

    # Clear any existing sessions
    await UserChatSession.objects.all().adelete()

    # Create multiple anonymous sessions with the same session key
    session_data = []

    for i in range(3):
        anon_consumer = anonymous_consumer_setup(test_session_key)
        payload = {
            "message": f"Anonymous question {i + 1}",
            "course_id": "MITx+6.00.1x",
        }
        await anon_consumer.handle(json.dumps(payload))
        session_data.append(
            {"thread_id": anon_consumer.thread_id, "message": payload["message"]}
        )

    # Create 1 anonymous session with a different session key
    different_session_key = uuid4().hex
    different_anon_consumer = anonymous_consumer_setup(different_session_key)
    different_payload = {
        "message": "Different session anonymous question",
        "course_id": "MITx+6.00.1x",
    }
    await different_anon_consumer.handle(json.dumps(different_payload))
    different_thread_id = different_anon_consumer.thread_id

    all_anon_sessions = await sync_to_async(list)(
        UserChatSession.objects.filter(user=None)
    )
    assert len(all_anon_sessions) == 4

    test_session_anon_sessions = await sync_to_async(list)(
        UserChatSession.objects.filter(dj_session_key=test_session_key, user=None)
    )
    assert len(test_session_anon_sessions) == 3

    different_session_anon_sessions = await sync_to_async(list)(
        UserChatSession.objects.filter(dj_session_key=different_session_key, user=None)
    )
    assert len(different_session_anon_sessions) == 1

    # Log in user with anon cookie containing some thread IDs
    logged_in_consumer = consumers.SyllabusBotHttpConsumer()
    mock_session = mocker.Mock()
    mock_session.session_key = "new_session_after_login"
    mock_session.save = mocker.Mock()

    # Set up anon cookie to trigger the association logic
    anon_cookie_name = (
        f"{logged_in_consumer.ROOM_NAME}_{AI_THREADS_ANONYMOUS_COOKIE_KEY}"
    )
    anon_cookie_value = f"{session_data[0]['thread_id']},{session_data[1]['thread_id']}"
    encoded_anon_cookie = urlsafe_base64_encode(force_bytes(anon_cookie_value))

    await sync_to_async(client.force_login)(async_user)
    logged_in_consumer.scope = {
        "user": async_user,  # Now logged in
        "cookies": {
            AI_SESSION_COOKIE_KEY: test_session_key,
            anon_cookie_name: encoded_anon_cookie,
        },
        "session": mock_session,
    }
    logged_in_consumer.channel_name = "test_channel"

    await logged_in_consumer.handle(
        json.dumps(
            {
                "message": "First message after login",
                "course_id": "MITx+6.00.1x",
            }
        )
    )

    # All anonymous sessions with the same session key associated with the user
    associated_sessions = await sync_to_async(list)(
        UserChatSession.objects.filter(dj_session_key=test_session_key, user=async_user)
    )
    assert len(associated_sessions) == 3
    original_thread_ids = [s["thread_id"] for s in session_data]
    associated_thread_ids = [session.thread_id for session in associated_sessions]
    for thread_id in original_thread_ids:
        assert thread_id in associated_thread_ids

    # No anonymous sessions remain with this session key
    remaining_anon_sessions = await sync_to_async(list)(
        UserChatSession.objects.filter(dj_session_key=test_session_key, user=None)
    )
    assert len(remaining_anon_sessions) == 0

    # Sessions with different session keys are not associated
    different_session_sessions = await sync_to_async(list)(
        UserChatSession.objects.filter(dj_session_key=different_session_key)
    )
    assert len(different_session_sessions) == 1
    assert different_session_sessions[0].user is None  # Should still be anonymous
    assert different_session_sessions[0].thread_id == different_thread_id


@pytest.mark.parametrize(
    ("dj_session_key", "should_be_updated"),
    [
        ("", False),  # empty string session key should be excluded
        (SESSION_KEY, True),  # valid session key should be updated
    ],
)
async def test_assign_thread_cookies_session_key_filtering(
    syllabus_consumer, async_user, dj_session_key, should_be_updated
):
    """
    Test that anon user login associations exclude sessions with empty dj_session_key.

    """
    test_session_key = SESSION_KEY
    anon_thread_id = uuid4().hex
    anon_cookie_name = (
        f"{syllabus_consumer.ROOM_NAME}_{AI_THREADS_ANONYMOUS_COOKIE_KEY}"
    )
    encoded_anon_cookie = urlsafe_base64_encode(force_bytes(anon_thread_id))

    syllabus_consumer.scope["cookies"] = {
        anon_cookie_name: encoded_anon_cookie,
        AI_SESSION_COOKIE_KEY: test_session_key,
    }
    syllabus_consumer.scope["user"] = async_user
    syllabus_consumer.session_key = test_session_key

    await UserChatSession.objects.all().adelete()
    await UserChatSession.objects.acreate(
        thread_id=anon_thread_id,
        user=None,
        agent=SyllabusBot.__name__,
        dj_session_key=dj_session_key,
    )

    await syllabus_consumer.assign_thread_cookies(async_user)

    if should_be_updated:
        assert await UserChatSession.objects.filter(
            thread_id=anon_thread_id, user=async_user
        ).aexists()
    else:
        assert await UserChatSession.objects.filter(
            thread_id=anon_thread_id, user=None
        ).aexists()


async def test_disconnect_keeps_litellm_clients_open(recommendation_consumer):
    """Disconnect must not close litellm's cached clients, later requests reuse them"""
    client = AsyncOpenAI(api_key="test")
    cache_key = f"test_disconnect_{uuid4()}"
    litellm.in_memory_llm_clients_cache.set_cache(cache_key, client)
    try:
        await recommendation_consumer.disconnect()
        assert not client.is_closed()
    finally:
        litellm.in_memory_llm_clients_cache.delete_cache(cache_key)
        await client.close()


@pytest.fixture
def real_channel_layer(mocker):
    """Use a channel layer that validates group names, unlike the conftest mock."""
    layer = InMemoryChannelLayer()
    mocker.patch("ai_chatbots.consumers.get_channel_layer", return_value=layer)
    return layer


async def test_anonymous_consumer_hides_session_key_from_external_ids(
    mock_http_consumer_send, anonymous_consumer_setup, test_session_key
):
    """External ids are hashed while the raw key stays as the correlation key."""
    consumer = anonymous_consumer_setup(test_session_key)

    await consumer.assign_thread_cookies(consumer.scope["user"])

    assert consumer.user_id.startswith("anon-")
    assert test_session_key not in consumer.user_id
    assert consumer.session_key == test_session_key


async def test_anonymous_consumer_room_group_name_is_channels_safe(
    mocker,
    mock_http_consumer_send,
    anonymous_consumer_setup,
    test_session_key,
    real_channel_layer,
):
    """Anonymous requests must join a group name the channel layer accepts."""
    consumer = anonymous_consumer_setup(test_session_key)
    serializer = mocker.Mock(validated_data={})

    await consumer.prepare_response(serializer)

    assert consumer.user_id not in consumer.room_group_name
    assert consumer.channel_name in real_channel_layer.groups[consumer.room_group_name]


@pytest.mark.parametrize("by_address", [True, False])
async def test_throttle_log_names_the_bucket_not_the_session_key(  # noqa: PLR0913
    mocker, caplog, anonymous_consumer_setup, test_session_key, settings, by_address
):
    """
    The log names the throttled address and the chain it came from, or a hashed
    session for Canvas.
    """
    settings.REST_FRAMEWORK = {**settings.REST_FRAMEWORK, "NUM_PROXIES": 1}
    mocker.patch(
        "ai_chatbots.consumers.SyllabusBotHttpConsumer.check_throttles",
        side_effect=AsyncThrottled(30),
    )
    mocker.patch("ai_chatbots.consumers.AsyncHttpConsumer.send", new_callable=AsyncMock)
    mocker.patch("ai_chatbots.consumers.SyllabusBotHttpConsumer.send_chunk")
    consumer = anonymous_consumer_setup(test_session_key)
    consumer.throttle_anonymous_by_address = by_address
    consumer.scope["client"] = ("10.0.0.2", 54321)
    consumer.scope["headers"] = [(b"x-forwarded-for", b"203.0.113.5")]

    with caplog.at_level("INFO", logger="ai_chatbots.consumers"):
        await consumer.handle('{"message": "hello", "course_id": "MITx+6.00.1x"}')

    assert "throttled on" in caplog.text
    assert test_session_key not in caplog.text
    expected = "203.0.113.5" if by_address else consumer.get_trace_ident()
    assert f"User {expected} throttled" in caplog.text
    chain = "(X-Forwarded-For '203.0.113.5', peer 10.0.0.2)"
    assert (chain in caplog.text) is by_address


@pytest.mark.parametrize("signed_in", [True, False])
async def test_throttle_is_counted(
    mocker, anonymous_consumer_setup, test_session_key, async_user, signed_in
):
    """A throttled request adds one to the counter, by bot and sign-in state."""
    mocker.patch(
        "ai_chatbots.consumers.SyllabusBotHttpConsumer.check_throttles",
        side_effect=AsyncThrottled(30),
    )
    mocker.patch("ai_chatbots.consumers.AsyncHttpConsumer.send", new_callable=AsyncMock)
    mocker.patch("ai_chatbots.consumers.SyllabusBotHttpConsumer.send_chunk")
    counter = mocker.patch("ai_chatbots.consumers.throttled_requests")
    consumer = anonymous_consumer_setup(test_session_key)
    if signed_in:
        consumer.scope["user"] = async_user

    await consumer.handle('{"message": "hello", "course_id": "MITx+6.00.1x"}')

    counter.add.assert_called_once_with(
        1, {"throttle_scope": "syllabus_bot", "signed_in": signed_in}
    )


def test_support_process_extra_state_trusts_only_the_session_email(
    support_consumer, async_user
):
    """
    A signed-in learner's email comes from the authenticated session, so a
    request body cannot name somebody else as the ticket requester.
    """
    extra_state = support_consumer.process_extra_state(
        {
            "page_url": "https://learn.mit.edu/courses/18.01/week-3",
            "user_email": "attacker@example.com",
        }
    )

    assert extra_state == {
        "page_url": ["https://learn.mit.edu/courses/18.01/week-3"],
        "user_email": [async_user.email],
        "verified_email": [async_user.email],
        "user_name": [async_user.name],
        "user_username": [async_user.username],
        "confirm": [False],
        "cancel": [False],
        "escalate": [False],
        "send_label": [""],
        "cancel_label": [""],
    }


def test_support_process_extra_state_names_a_user_without_a_name(
    support_consumer, async_user
):
    """SSO accounts can reach us with no name set, so support gets the username."""
    async_user.name = ""

    extra_state = support_consumer.process_extra_state({"page_url": ""})

    assert extra_state["user_name"] == [async_user.username]


def test_support_process_extra_state_carries_the_username_separately(
    support_consumer, async_user
):
    """
    user_username always carries the account username, even when user_name is
    showing the learner's display name instead - Zendesk gets both as distinct
    fields rather than losing the username whenever a name is set.
    """
    extra_state = support_consumer.process_extra_state({"page_url": ""})

    assert extra_state["user_name"] == [async_user.name]
    assert extra_state["user_username"] == [async_user.username]


@pytest.mark.parametrize(
    ("body", "expected"),
    [({}, False), ({"confirm": False}, False), ({"confirm": True}, True)],
)
def test_support_process_extra_state_carries_the_confirm_flag(
    support_consumer, body, expected
):
    """
    A widget with a Send button says so with confirm rather than a word the bot
    has to recognise. Absent, it must read as "not confirmed" - a default that
    files would send every request the learner never approved.
    """
    extra_state = support_consumer.process_extra_state({"page_url": "", **body})

    assert extra_state["confirm"] == [expected]


@pytest.mark.parametrize(
    ("body", "expected"),
    [({}, False), ({"cancel": False}, False), ({"cancel": True}, True)],
)
def test_support_process_extra_state_carries_the_cancel_flag(
    support_consumer, body, expected
):
    """Absent must read as "not cancelled", or every review would be dropped."""
    extra_state = support_consumer.process_extra_state({"page_url": "", **body})

    assert extra_state["cancel"] == [expected]


@pytest.mark.parametrize("field", ["send_label", "cancel_label"])
def test_support_process_extra_state_carries_the_button_labels(support_consumer, field):
    """
    The widget sends the labels on its Send and Cancel buttons so the bot's
    replies name what the learner sees. Checked later, so passed through as sent.
    """
    extra_state = support_consumer.process_extra_state(
        {"page_url": "", field: "Submit it"}
    )

    assert extra_state[field] == ["Submit it"]


def test_support_process_extra_state_falls_back_to_the_body_email(support_consumer):
    """
    Nothing gives learn-ai an APISIX session for a learner arriving from the edX
    MFE, so the host that does know who they are has to say. An anonymous caller
    can already type any address into the chat, so taking one here names no
    requester they could not already have named.
    """
    support_consumer.scope["user"] = AnonymousUser()

    extra_state = support_consumer.process_extra_state(
        {
            "page_url": "",
            "user_email": "learner@example.com",
            "user_name": "Ada Lovelace",
            "user_username": "ada",
        }
    )

    assert extra_state == {
        "page_url": [""],
        "user_email": ["learner@example.com"],
        "verified_email": [""],
        "user_name": ["Ada Lovelace"],
        "user_username": ["ada"],
        "confirm": [False],
        "cancel": [False],
        "escalate": [False],
        "send_label": [""],
        "cancel_label": [""],
    }


def test_support_process_extra_state_prefers_session_over_body_name(
    support_consumer, async_user
):
    """
    A signed-in learner's name and handle come from the session, so a request
    body cannot relabel the requester the same way it cannot for the email.
    """
    extra_state = support_consumer.process_extra_state(
        {
            "page_url": "",
            "user_name": "Someone Else",
            "user_username": "someone_else",
        }
    )

    assert extra_state["user_name"] == [async_user.name]
    assert extra_state["user_username"] == [async_user.username]


def test_support_process_extra_state_anonymous_learner(support_consumer):
    """An anonymous learner with no email anywhere means TIM has to ask for one."""
    support_consumer.scope["user"] = AnonymousUser()

    extra_state = support_consumer.process_extra_state({"page_url": ""})

    assert extra_state == {
        "page_url": [""],
        "user_email": [""],
        "verified_email": [""],
        "user_name": [""],
        "user_username": [""],
        "confirm": [False],
        "cancel": [False],
        "escalate": [False],
        "send_label": [""],
        "cancel_label": [""],
    }


@pytest.mark.parametrize(
    ("headers", "expected"),
    [
        ([(b"user-agent", b"Mozilla/5.0 (Macintosh)")], "Mozilla/5.0 (Macintosh)"),
        ([(b"accept", b"*/*")], ""),
        ([], ""),
    ],
)
async def test_support_create_chatbot_carries_the_user_agent(
    mock_http_consumer_send, support_consumer, headers, expected
):
    """
    The browser comes off the request header, never the chat payload, so the
    body cannot name a device. The header is still caller-supplied, so this is
    about where the value comes from, not about trusting it. It is a
    constructor argument rather than graph state because the turn that files
    the ticket is itself a live request.
    """
    support_consumer.scope["headers"] = headers
    serializer = consumers.SupportChatRequestSerializer(data={"message": "help"})
    serializer.is_valid(raise_exception=True)
    await support_consumer.prepare_response(serializer)

    chatbot = await sync_to_async(support_consumer.create_chatbot)(
        serializer, InMemorySaver()
    )

    assert chatbot.user_agent == expected


@pytest.mark.parametrize(
    ("headers", "expected"),
    [([(b"accept-language", b"fr-CA,fr;q=0.9")], "fr-CA,fr;q=0.9"), ([], "")],
)
async def test_support_create_chatbot_carries_the_accept_language(
    mock_http_consumer_send, support_consumer, headers, expected
):
    """The browser's language comes off the request header, like the user agent."""
    support_consumer.scope["headers"] = headers
    serializer = consumers.SupportChatRequestSerializer(data={"message": "help"})
    serializer.is_valid(raise_exception=True)
    await support_consumer.prepare_response(serializer)

    chatbot = await sync_to_async(support_consumer.create_chatbot)(
        serializer, InMemorySaver()
    )

    assert chatbot.accept_language == expected


@pytest.mark.parametrize(
    ("body", "expected"), [({"time_zone": "Asia/Karachi"}, "Asia/Karachi"), ({}, "")]
)
async def test_support_create_chatbot_carries_the_time_zone(
    mock_http_consumer_send, support_consumer, body, expected
):
    """The widget's time zone reaches the bot, and stays out of graph state."""
    serializer = consumers.SupportChatRequestSerializer(
        data={"message": "help", **body}
    )
    serializer.is_valid(raise_exception=True)
    await support_consumer.prepare_response(serializer)

    chatbot = await sync_to_async(support_consumer.create_chatbot)(
        serializer, InMemorySaver()
    )

    assert chatbot.time_zone == expected
    assert "time_zone" not in support_consumer.process_extra_state(
        {**serializer.validated_data, **body}
    )


@pytest.mark.parametrize(
    ("session", "flag_on", "expected"),
    [(True, True, True), (True, False, False), (False, True, False)],
)
async def test_support_create_chatbot_gates_answering(  # noqa: PLR0913
    mocker, mock_http_consumer_send, support_consumer, session, flag_on, expected
):
    """Without a learner session (e.g. the edX MFE) every tool would fail."""
    mocker.patch("ai_chatbots.consumers.has_learner_session", return_value=session)
    flag = mocker.patch(
        "ai_chatbots.consumers.feature_is_enabled", return_value=flag_on
    )
    support_consumer.scope["headers"] = []
    serializer = consumers.SupportChatRequestSerializer(data={"message": "help"})
    serializer.is_valid(raise_exception=True)
    await support_consumer.prepare_response(serializer)

    chatbot = await sync_to_async(support_consumer.create_chatbot)(
        serializer, InMemorySaver()
    )

    assert chatbot.enable_account_tools is expected
    assert (chatbot._answering_agent is not None) is expected  # noqa: SLF001
    # No session short-circuits before the flag is read.
    assert flag.called is session
    if session:
        assert flag.call_args[0][0] == SUPPORT_ANSWERS_FEATURE_FLAG


@pytest.mark.parametrize("flag_on", [True, False])
async def test_the_two_bots_gates_are_independent(
    mocker, mock_http_consumer_send, support_consumer, flag_on
):
    """An incident on AskTIM's flag must not take Contact Us down with it."""
    mocker.patch("ai_chatbots.consumers.has_learner_session", return_value=True)
    flag = mocker.patch(
        "ai_chatbots.consumers.feature_is_enabled", return_value=flag_on
    )
    support_consumer.scope["headers"] = []
    serializer = consumers.SupportChatRequestSerializer(data={"message": "help"})
    serializer.is_valid(raise_exception=True)
    await support_consumer.prepare_response(serializer)

    await sync_to_async(support_consumer.create_chatbot)(serializer, InMemorySaver())

    assert flag.call_args[0][0] == SUPPORT_ANSWERS_FEATURE_FLAG
    assert flag.call_args[0][0] != ACCOUNT_TOOLS_FEATURE_FLAG


@pytest.mark.parametrize(
    ("body", "expected"),
    [({}, False), ({"escalate": False}, False), ({"escalate": True}, True)],
)
def test_support_process_extra_state_carries_the_escalate_flag(
    support_consumer, body, expected
):
    """The press has to reach get_completion, which pops it off extra_state."""
    extra_state = support_consumer.process_extra_state({"page_url": "", **body})

    assert extra_state["escalate"] == [expected]


async def _handle_with_origin(mocker, consumer, origin, settings, allowed):
    """Run handle() with an Origin header and return the captured send mock."""
    headers = [] if origin is None else [(b"origin", origin.encode())]
    return await _handle_with_headers(mocker, consumer, headers, settings, allowed)


async def _handle_with_headers(mocker, consumer, headers, settings, allowed):
    """Run handle() with the given request headers and return the send mock."""
    settings.CORS_ALLOW_ORIGINS = allowed
    consumer.scope["headers"] = headers
    mocker.patch(
        "ai_chatbots.consumers.SyllabusBot.get_completion",
        return_value=MockAsyncIterator(["hello"]),
    )
    mock_send = mocker.patch(
        "ai_chatbots.consumers.AsyncHttpConsumer.send", new_callable=AsyncMock
    )
    await consumer.handle('{"message": "hello", "course_id": "MITx+6.00.1x"}')
    return mock_send


def _response_status(mock_send):
    start = next(
        call
        for call in mock_send.call_args_list
        if call.args and call.args[0].get("type") == "http.response.start"
    )
    return start.args[0]["status"]


@pytest.mark.parametrize(
    "origin", ["https://evil.example.com", "http://learn.mit.edu", "null"]
)
async def test_handle_rejects_disallowed_origin(
    mocker, syllabus_consumer, settings, origin
):
    """
    The chatbot routes sit ahead of django_asgi_app in main/asgi.py, so
    CsrfViewMiddleware never runs for them, and the thread cookie is
    SameSite=None. CORS stops an attacker reading the reply, not sending the
    request: a text/plain POST is a simple request and skips the preflight
    entirely.
    """
    mock_send = await _handle_with_origin(
        mocker, syllabus_consumer, origin, settings, ["https://learn.mit.edu"]
    )

    assert _response_status(mock_send) == 403


async def test_handle_allows_listed_origin(mocker, syllabus_consumer, settings):
    """The surfaces that are supposed to embed the widget must keep working."""
    mock_send = await _handle_with_origin(
        mocker,
        syllabus_consumer,
        "https://learn.mit.edu",
        settings,
        ["https://learn.mit.edu"],
    )

    assert _response_status(mock_send) == 200


async def test_handle_allows_request_without_origin(
    mocker, syllabus_consumer, settings
):
    """
    Server-to-server callers send no Origin, and neither did same-origin POSTs
    in older browsers. Absence is not evidence of a cross-site request.
    """
    mock_send = await _handle_with_origin(
        mocker, syllabus_consumer, None, settings, ["https://learn.mit.edu"]
    )

    assert _response_status(mock_send) == 200


async def test_handle_allows_any_origin_when_cors_is_wildcarded(
    mocker, syllabus_consumer, settings
):
    """A deployment that opened CORS to everything has already made this call."""
    mock_send = await _handle_with_origin(
        mocker, syllabus_consumer, "https://evil.example.com", settings, ["*"]
    )

    assert _response_status(mock_send) == 200


async def test_handle_allows_any_origin_when_cors_is_unset(
    mocker, syllabus_consumer, settings
):
    """
    This check gates every bot, not just support intake. An environment that
    never had to set CORS_ALLOW_ORIGINS would otherwise start 403ing the
    chatbots that work there today, so an empty list means "not configured",
    not "allow nothing".
    """
    mock_send = await _handle_with_origin(
        mocker, syllabus_consumer, "https://learn.mit.edu", settings, []
    )

    assert _response_status(mock_send) == 200


@pytest.mark.parametrize("allowed", [[], ["*"]])
async def test_handle_rejects_everything_when_cross_site_cookies_lack_an_allow_list(
    mocker, syllabus_consumer, settings, allowed
):
    """
    Treating an unconfigured allow-list as "allow everything" is only safe while
    the thread cookie stays same-site. Once it is SameSite=None any page can
    send it along, and the allow-list is the only thing left deciding who may.
    Refusing to run in that combination makes it a deployment error rather than
    a silent hole.
    """
    settings.AI_CHATBOTS_COOKIE_CROSS_SITE = True
    mock_send = await _handle_with_origin(
        mocker, syllabus_consumer, "https://evil.example.com", settings, allowed
    )

    assert _response_status(mock_send) == 403


async def test_handle_allows_a_same_origin_request_missing_from_the_allow_list(
    mocker, syllabus_consumer, settings
):
    """
    CORS_ALLOW_ORIGINS lists the other sites allowed to embed a bot, so nobody
    adding one would think to put learn-ai's own origin in it. Browsers send
    Origin on a same-origin POST too, which is how frontend-demo's relative
    fetches started arriving with one. CsrfViewMiddleware never 403s these
    because it accepts same-origin before it consults any list.
    """
    mock_send = await _handle_with_headers(
        mocker,
        syllabus_consumer,
        [(b"host", b"ai.open.odl.local"), (b"origin", b"http://ai.open.odl.local")],
        settings,
        ["https://learn.mit.edu"],
    )

    assert _response_status(mock_send) == 200


async def test_handle_allows_a_same_origin_request_behind_a_tls_terminating_proxy(
    mocker, syllabus_consumer, settings
):
    """
    APISIX terminates TLS, so the browser's https origin reaches an ASGI scope
    whose scheme is http. Comparing against that raw scheme would 403 every
    deployed environment while passing locally.
    """
    mock_send = await _handle_with_headers(
        mocker,
        syllabus_consumer,
        [
            (b"host", b"api.learn.mit.edu"),
            (b"x-forwarded-proto", b"https"),
            (b"origin", b"https://api.learn.mit.edu"),
        ],
        settings,
        ["https://learn.mit.edu"],
    )

    assert _response_status(mock_send) == 200


async def test_handle_does_not_treat_a_forged_host_as_same_origin(
    mocker, syllabus_consumer, settings
):
    """
    The Host header is the caller's to set, so matching Origin against it
    unchecked would let anyone nominate their own site as ours. ALLOWED_HOSTS
    is the list that already says which hosts this site answers to.
    """
    settings.ALLOWED_HOSTS = ["ai.open.odl.local"]
    mock_send = await _handle_with_headers(
        mocker,
        syllabus_consumer,
        [(b"host", b"evil.example.com"), (b"origin", b"http://evil.example.com")],
        settings,
        ["https://learn.mit.edu"],
    )

    assert _response_status(mock_send) == 403


async def test_handle_rejects_an_origin_matching_the_host_on_the_wrong_scheme(
    mocker, syllabus_consumer, settings
):
    """
    Same host over https is still a different origin, and a plain-http request
    is not evidence the browser was on the https one.
    """
    mock_send = await _handle_with_headers(
        mocker,
        syllabus_consumer,
        [(b"host", b"ai.open.odl.local"), (b"origin", b"https://ai.open.odl.local")],
        settings,
        ["https://learn.mit.edu"],
    )

    assert _response_status(mock_send) == 403


async def test_handle_rejects_null_origin_even_with_no_allow_list(
    mocker, syllabus_consumer, settings
):
    """
    A sandboxed iframe and a data: URL both send Origin: null. Nothing that is
    supposed to embed these bots does, and "null" can never be matched against
    an allow-list, so it is refused regardless of configuration.
    """
    mock_send = await _handle_with_origin(
        mocker, syllabus_consumer, "null", settings, []
    )

    assert _response_status(mock_send) == 403


@pytest.mark.parametrize(
    ("search_filters", "expected"),
    [
        (None, {}),
        ({}, {"search_filters": [{}]}),
        ({"topic": ["Biology"]}, {"search_filters": [{"topic": ["Biology"]}]}),
    ],
)
def test_recommendation_process_extra_state(
    recommendation_consumer, search_filters, expected
):
    """Pinned search filters are added to the state whenever sent, {} included."""
    # search_url is no longer supported and must never reach the state
    data = {"search_url": "https://attacker.example/x"}
    if search_filters is not None:
        data["search_filters"] = search_filters
    assert recommendation_consumer.process_extra_state(data) == expected


def _lms_proxied_consumer(consumer_class, django_session):
    """Build a consumer for an anonymous request the LMS forwards."""
    consumer = consumer_class()
    consumer.scope = {
        "user": AnonymousUser(),
        "session": django_session,
        "client": ("10.0.0.2", 54321),
        "headers": [(b"x-forwarded-for", b"203.0.113.5")],
    }
    return consumer


@pytest.mark.parametrize(
    "consumer_class",
    [consumers.CanvasSyllabusBotHttpConsumer, consumers.CanvasTutorBotHttpConsumer],
)
def test_canvas_consumers_are_not_throttled_by_address(consumer_class, django_session):
    """
    The LMS calls the Canvas routes server-side for every learner, so the
    address it sends from is one shared bucket, not a per-learner key.
    """
    consumer = _lms_proxied_consumer(consumer_class, django_session)

    assert consumer.get_throttle_ident() == consumer.get_ident()


@pytest.mark.parametrize(
    "consumer_class",
    [
        consumers.DemoCanvasSyllabusBotHttpConsumer,
        consumers.DemoCanvasTutorBotHttpConsumer,
    ],
)
def test_demo_canvas_consumers_are_throttled_by_address(consumer_class, django_session):
    """The demo routes are called from the browser, without a canvas_token."""
    consumer = _lms_proxied_consumer(consumer_class, django_session)

    assert consumer.get_throttle_ident() == "203.0.113.5"


@pytest.fixture
def learner_notes(mocker):
    """Stand in for the learner's notes that open_learner_notes returns."""
    notes = mocker.Mock(context="# Learner context\nWorking nurse")
    notes.remember = AsyncMock()
    return mocker.patch("ai_chatbots.consumers.open_learner_notes", return_value=notes)


async def test_handle_reads_and_writes_learner_memory(
    mocker, mock_http_consumer_send, recommendation_consumer, learner_notes
):
    """The notes go ahead of the bot's prompt, and the turn is remembered after
    the last chunk has been sent.
    """
    order = []
    mock_http_consumer_send.send_body.side_effect = lambda **kwargs: order.append(
        ("send", kwargs["more_body"])
    )
    notes = learner_notes.return_value
    notes.remember.side_effect = lambda *args: order.append(("remember", args))
    answered_reply(mocker, ["Two ", "courses"])
    await recommendation_consumer.handle(json.dumps({"message": "I am a nurse"}))

    learner_notes.assert_awaited_once_with(
        recommendation_consumer.scope,
        bot="recommendation",
        user_id=recommendation_consumer.user_id,
        thread_id=recommendation_consumer.thread_id,
    )
    bot = recommendation_consumer.bot
    assert bot.system_prompt.startswith("# Learner context\nWorking nurse\n\n")
    assert bot.system_prompt.endswith(bot.instructions)
    assert order[-2:] == [
        ("send", False),
        ("remember", ("I am a nurse", "Two courses", [])),
    ]


def answered_reply(mocker, chunks):
    """Stream a whole reply, as get_completion does when the model answers."""

    async def get_completion(self, *_args, **_kwargs):
        for chunk in chunks:
            yield chunk
        self.answered = True

    mocker.patch(
        "ai_chatbots.chatbots.ResourceRecommendationBot.get_completion",
        get_completion,
    )


async def test_handle_remembers_nothing_after_an_error_reply(
    mocker, mock_http_consumer_send, recommendation_consumer, learner_notes
):
    """A turn the bot answered with an error comment isn't remembered."""
    mocker.patch(
        "ai_chatbots.chatbots.ResourceRecommendationBot.get_completion",
        return_value=MockAsyncIterator(
            ['<!-- {"error":{"message":"An error occurred, please try again"}} -->']
        ),
    )
    await recommendation_consumer.handle(json.dumps({"message": "I am a nurse"}))
    learner_notes.return_value.remember.assert_not_awaited()


async def test_handle_remembers_nothing_after_a_failure(
    mocker, mock_http_consumer_send, recommendation_consumer, learner_notes
):
    """A turn that didn't produce a reply isn't remembered."""
    mocker.patch(
        "ai_chatbots.chatbots.ResourceRecommendationBot.get_completion",
        side_effect=RuntimeError("boom"),
    )
    await recommendation_consumer.handle(json.dumps({"message": "hello"}))
    learner_notes.return_value.remember.assert_not_awaited()


@pytest.mark.parametrize(
    "consumer_class",
    [
        consumers.SearchSummaryBotHttpConsumer,
        consumers.CanvasSyllabusBotHttpConsumer,
        consumers.CanvasTutorBotHttpConsumer,
        consumers.SupportBotHttpConsumer,
    ],
)
def test_consumers_without_learner_memory(consumer_class):
    """Bots that aren't a learner's own chat behind the login don't read memory."""
    assert consumer_class.memory_bot is None


@pytest.mark.parametrize(
    ("consumer_class", "bot"),
    [
        (consumers.RecommendationBotHttpConsumer, "recommendation"),
        (consumers.SyllabusBotHttpConsumer, "syllabus"),
        (consumers.TutorBotHttpConsumer, "tutor"),
        (consumers.VideoGPTBotHttpConsumer, "video-gpt"),
    ],
)
def test_consumers_with_learner_memory(consumer_class, bot):
    """Each learner chat reads memory under its bot's use case name."""
    assert consumer_class.memory_bot == bot


async def test_earlier_messages(mocker, settings, recommendation_consumer):
    """History for memory is the learner's earlier messages, not this turn's."""
    settings.AI_MEMORY_HISTORY_MESSAGES = 2
    state = mocker.Mock(
        values={
            "messages": [
                HumanMessage("one"),
                AIMessage("reply"),
                HumanMessage("two"),
                HumanMessage("three"),
                AIMessage("reply"),
                HumanMessage("this turn"),
            ]
        }
    )
    recommendation_consumer.bot = mocker.Mock(thread_id="t1")
    recommendation_consumer.bot.agent.aget_state = AsyncMock(return_value=state)
    assert await recommendation_consumer.earlier_messages() == ["two", "three"]
    recommendation_consumer.bot.agent.aget_state.assert_awaited_once_with(
        {"configurable": {"thread_id": "t1"}}
    )
