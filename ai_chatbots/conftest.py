"""Shared pytest fixtures for ai_chatbots tests."""

import json
import os
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import httpx
import pytest
from aiohttp import web
from asgiref.sync import sync_to_async

from ai_chatbots import utils
from ai_chatbots.checkpointers import AsyncDjangoSaver
from ai_chatbots.constants import TICKET_ROUTING_FEATURE_FLAG
from ai_chatbots.factories import (
    HumanMessageFactory,
    SyllabusAgentStateFactory,
    SystemMessageFactory,
    ToolMessageFactory,
    VideoGPTAgentStateFactory,
)
from ai_chatbots.models import (
    SupportGroup,
    SupportTicketType,
    SupportWidgetText,
)
from main.factories import UserFactory


@pytest.fixture(autouse=True)
def _reset_http_clients():
    """Reset HTTP client singletons before and after each test."""
    utils.http_client_manager.reset()
    utils.http_client_manager.reset()


@pytest.fixture(autouse=True)
def _no_resource_facts_lookup(mocker):
    """Stub the resource facts lookup that building a SyllabusBot makes."""
    mocker.patch("ai_chatbots.chatbots.get_resource_facts", return_value="")


@pytest.fixture(autouse=True)
def _no_program_courses_lookup(mocker):
    """Stub the program courses lookup that the syllabus consumers make."""
    mocker.patch("ai_chatbots.consumers.get_program_courses", return_value=[])


@pytest.fixture
def mock_stdout(mocker):
    """Create mock stdout for testing."""
    return mocker.Mock()


@pytest.fixture(autouse=True)
def mock_settings(settings):
    """Langsmith API should be blank for most tests"""
    os.environ["LANGSMITH_API_KEY"] = ""
    os.environ["LANGSMITH_TRACING"] = "false"
    settings.LANGSMITH_API_KEY = ""
    return settings


@pytest.fixture
async def async_user():
    """Return a user for the agent."""
    return await sync_to_async(UserFactory.create)()


@pytest.fixture
def sync_user():
    """Return a user for the agent."""
    return UserFactory.create()


@pytest.fixture
def django_session():
    """Create a mock Django session for testing."""
    session = Mock()
    session.session_key = f"test_session_{uuid4().hex}"
    session.save = Mock()
    return session


@pytest.fixture(autouse=True)
def mock_check_throttles(mocker):
    """Mock check_throttles to avoid needing ConsumerThrottleLimit DB entries."""
    return mocker.patch(
        "ai_chatbots.consumers.BaseBotHttpConsumer.check_throttles",
        return_value=None,
    )


@pytest.fixture(autouse=True)
def ai_settings(settings, mocker):
    """Assign default AI settings"""
    utils.sync_http_client = None
    utils.async_http_client = None

    settings.AI_PROXY = None
    settings.AI_PROXY_URL = None
    settings.AI_PROXY_AUTH_TOKEN = "test_token"  # noqa: S105
    settings.LEARN_ACCESS_TOKEN = "test_token"  # noqa: S105
    settings.OPENAI_API_KEY = "test_key"
    os.environ["OPENAI_API_KEY"] = settings.OPENAI_API_KEY
    mocker.patch("channels_redis.core.RedisChannelLayer", return_value=AsyncMock())
    return settings


@pytest.fixture
def chat_history():
    """Return a 2-round trip chat history for testing."""
    return [
        HumanMessageFactory.create(),
        SystemMessageFactory.create(),
        HumanMessageFactory.create(),
        SystemMessageFactory.create(),
    ]


@pytest.fixture
async def mock_checkpointer(mocker) -> AsyncDjangoSaver:  # noqa: ARG001
    """Mock the checkpointer"""
    return await AsyncDjangoSaver.create_with_session(
        uuid4(), "test message", "test_bot"
    )


@asynccontextmanager
async def chat_completions_server(
    handler: Callable[[web.Request], Awaitable[web.StreamResponse]],
) -> AsyncIterator[str]:
    """
    Serve an OpenAI-compatible /v1/chat/completions on a free local port.

    Yields the API base URL; the handler answers each request.
    """
    app = web.Application()
    app.router.add_post("/v1/chat/completions", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # noqa: SLF001
    try:
        yield f"http://127.0.0.1:{port}/v1"
    finally:
        await runner.cleanup()


def stored_opik_trace(trace_id: str) -> dict:
    """Return the checkpoint metadata for a learn-ai trace in Opik."""
    return {
        "destination": "opik",
        "trace_id": trace_id,
        "project": "learn-ai",
        "content": True,
    }


class MockAsyncIterator:
    """An async iterator for testing purposes."""

    def __init__(self, seq):
        """Store the sequence iterator."""
        self.iter = iter(seq)

    def __aiter__(self):
        """Return the iterator itself."""
        return self

    async def __anext__(self):
        """Return the next item or stop iteration."""
        try:
            return next(self.iter)
        except StopIteration:
            raise StopAsyncIteration from StopIteration

    async def aclose(self):
        """Close like an async generator, so callers can use contextlib.aclosing."""
        self.iter = iter(())


@pytest.fixture
def search_results():
    """Return search results for testing."""
    with Path.open("./test_json/search_results.json") as f:
        yield json.loads(f.read())


@pytest.fixture
def content_chunk_results():
    """Return content file vector chunks for testing."""
    with Path.open("./test_json/content_file_chunks.json") as f:
        yield json.loads(f.read())


@pytest.fixture
def zendesk_article_results():
    """Return Zendesk help center article search results for testing."""
    with Path.open("./test_json/zendesk_articles.json") as f:
        yield json.loads(f.read())


@pytest.fixture
def video_transcript_content_chunk_results():
    """Return content file vector chunks for testing video GPT."""
    with Path.open("./test_json/video_transcript_chunks.json") as f:
        yield json.loads(f.read())


@pytest.fixture
def syllabus_agent_state():
    """Return a syllabus agent state for testing."""
    return SyllabusAgentStateFactory(
        messages=[
            HumanMessageFactory.create(content="prerequisites"),
            ToolMessageFactory.create(tool_call="search_contentfiles"),
            HumanMessageFactory.create(content="main topics"),
            ToolMessageFactory.create(tool_call="search_contentfiles"),
        ],
        course_id=["MITx+10.00.2x", "MITx+6.00.1x"],
        collection_name=[None, "vector512"],
        exclude_canvas=["True", "True"],
    )


@pytest.fixture
def video_gpt_agent_state():
    """Return a video gpt agent state for testing."""
    return VideoGPTAgentStateFactory(
        messages=[
            HumanMessageFactory.create(content="What is this video about?"),
            ToolMessageFactory.create(tool_call="get_video_transcript_chunk"),
            HumanMessageFactory.create(content="What topic does the video discuss?"),
            ToolMessageFactory.create(tool_call="get_video_transcript_chunk"),
        ],
        transcript_asset_id=[
            "asset-v1:xPRO+LASERxE3+R15+type@asset+block@469c03c4-581a-4687-a9ca-7a1c4047832d-en"
        ],
    )


@pytest.fixture
def mock_httpx_client(mocker):
    """Mock httpx.Client for synchronous HTTP requests using shared client."""

    def _mock_client(json_return_value, status_code=200, patch_path=None):
        """
        Create a mock httpx.Client for testing.

        Args:
            json_return_value: The value to return from response.json()
            status_code: HTTP status code to return (default: 200)
            patch_path: Optional path to patch
        """
        mock_response = mocker.Mock()
        mock_response.json.return_value = json_return_value
        mock_response.status_code = status_code
        mock_response.raise_for_status = mocker.Mock()

        mock_client = mocker.Mock()
        mock_client.get = mocker.Mock(return_value=mock_response)
        mock_client.post = mocker.Mock(return_value=mock_response)
        mock_client.close = mocker.Mock()

        if patch_path:
            return mocker.patch(patch_path, return_value=mock_client)
        return mock_client

    return _mock_client


@pytest.fixture
def mock_httpx_async_client(mocker):
    """Mock httpx.AsyncClient for asynchronous HTTP requests using shared client."""

    def _mock_async_client(json_return_value, status_code=200, patch_path=None):
        """
        Create a mock httpx.AsyncClient for testing.

        Args:
            json_return_value: The value to return from response.json()
            status_code: HTTP status code to return (default: 200)
            patch_path: Optional path to patch
        """
        mock_response = mocker.Mock()
        mock_response.json.return_value = json_return_value
        mock_response.status_code = status_code
        mock_response.raise_for_status = mocker.Mock()

        mock_client = mocker.Mock()
        mock_client.get = mocker.AsyncMock(return_value=mock_response)
        mock_client.post = mocker.AsyncMock(return_value=mock_response)
        mock_client.aclose = mocker.AsyncMock()

        if patch_path:
            return mocker.patch(patch_path, return_value=mock_client)
        return mock_client

    return _mock_async_client


@pytest.fixture
def _no_retry_sleep(mocker):
    """Skip retry sleeps in tests."""
    mocker.patch.object(utils, "_sleep_before_retry", mocker.AsyncMock())


@pytest.fixture
def httpx_response():
    """Build a real httpx.Response for tests."""

    def _httpx_response(
        status_code: int,
        url: str = "https://api.example.com/test",
        json_body: dict | None = None,
    ):
        kwargs = {
            "status_code": status_code,
            "request": httpx.Request("GET", url),
        }
        if json_body is not None:
            kwargs["json"] = json_body
        return httpx.Response(**kwargs)

    return _httpx_response


@pytest.fixture
def mock_async_get_client(mocker):
    """Mock an async client with a configurable GET response."""

    def _mock_async_get_client(
        *,
        side_effect=None,
        return_value=None,
        patch_path: str = "ai_chatbots.utils.get_async_http_client",
    ):
        mock_client = mocker.Mock()
        if side_effect is not None:
            mock_client.get = mocker.AsyncMock(side_effect=side_effect)
        else:
            mock_client.get = mocker.AsyncMock(return_value=return_value)
        mock_client.post = mocker.AsyncMock()
        mock_client.aclose = mocker.AsyncMock()
        mocker.patch(patch_path, return_value=mock_client)
        return mock_client

    return _mock_async_get_client


@pytest.fixture
def support_widget_text():
    """
    Return the row the migration creates. Transactional tests elsewhere flush the
    table, so tests can't rely on the migration's row.
    """
    return SupportWidgetText.objects.get_or_create(pk=1)[0]


@pytest.fixture
def fake_decision_model():
    """
    Return a context manager in which every ol-llm model call is answered by a
    real PydanticAI decision model whose server is faked: each of ``choices`` is
    picked at 0.9, each of ``yes`` answered with that probability of yes, each
    of ``scores`` scored at that level (each only when a request asks it), and
    any other ``status`` fails the request. It yields the list the request
    bodies are collected in. Entered in the test, since the override is a
    context variable.
    """
    # Imported here so that, without the pydantic-ai extra, only the tests
    # using this fixture fail.
    import httpx2
    from ol_llm.testing import override_models
    from pydantic_ai.models.system_one import SystemOneModel
    from pydantic_ai.providers.system_one import SystemOneProvider

    @contextmanager
    def _fake_decision_model(*, choices=None, yes=None, scores=None, status=200):
        sent = []

        def answer(request):
            body = json.loads(request.content)
            sent.append(body)
            if status != 200:  # noqa: PLR2004
                return httpx2.Response(status)
            asked = body["questions"]
            answers = {
                name: {"type": "noul", "noul": p}
                for name, p in (yes or {}).items()
                if name in asked
            }
            for name, pick in (choices or {}).items():
                if name not in asked:
                    continue
                options = list(body["questions"][name]["criteria"])
                rest = 0.1 / (len(options) - 1)
                answers[name] = {
                    "type": "choice",
                    "choice": pick,
                    "confidence": 0.85,
                    "probabilities": {o: 0.9 if o == pick else rest for o in options},
                }
            for name, level in (scores or {}).items():
                if name not in asked:
                    continue
                levels = range(len(asked[name]["criteria"]))
                answers[name] = {
                    "type": "score",
                    "score": level,
                    "confidence": 0.85,
                    "probabilities": {str(n): float(n == level) for n in levels},
                }
            return httpx2.Response(
                200,
                json={
                    "model": "decision-1.1",
                    "answers": answers,
                    "usage": {"input_tokens": 40, "output_tokens": 0},
                },
            )

        model = SystemOneModel(
            "Decision-1.1",
            provider=SystemOneProvider(
                base_url="https://decision.test",
                http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(answer)),
            ),
        )
        with override_models(model):
            yield sent

    return _fake_decision_model


@pytest.fixture
def routing_rows():
    """Two groups and one type, in the web group."""
    triage = SupportGroup.objects.create(key="general_triage", label="General triage")
    web = SupportGroup.objects.create(key="web", label="Web", zendesk_group_id=123)
    bug = SupportTicketType.objects.create(
        key="bug", label="Bug", meaning="Broken", group=web
    )
    return SimpleNamespace(bug=bug, triage=triage, web=web)


def _routing_config():
    """Named after the Zendesk Ticket Type options and groups."""
    mit_learn = SupportGroup(key="mit_learn", label="MIT Learn", zendesk_group_id=123)
    return {
        "technical_issue": SupportTicketType(
            key="technical_issue",
            meaning="Something on the site or in a course does not work",
            ticket_type_value="technical_issue",
            group=mit_learn,
        ),
        "refund": SupportTicketType(
            key="refund",
            meaning="Asks for money back, or about a payment or a charge",
            ticket_type_value="refund",
            group=mit_learn,
        ),
        "learner_feedback": SupportTicketType(
            key="learner_feedback",
            meaning="Gives an opinion without asking for help",
        ),
    }


@pytest.fixture
def classifier_on(settings):
    settings.AI_TICKET_CLASSIFIER = "azure-decision:Decision-1.1"
    settings.AI_TICKET_CLASSIFIER_MIN_CONFIDENCE = 0.8
    settings.FEATURES = {**settings.FEATURES, TICKET_ROUTING_FEATURE_FLAG: True}


@pytest.fixture
def configured(mocker):
    """Stand in for the admin's rows, for tests that aren't about reading them."""
    config = _routing_config()
    mocker.patch("ai_chatbots.ticket_routing.load_ticket_types", return_value=config)
    return config
