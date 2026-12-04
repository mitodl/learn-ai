"""Tests for ai_chatbots/api.py"""

import json
from uuid import uuid4

import pytest
from asgiref.sync import sync_to_async
from django.core.cache import caches
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    ToolMessage,
)

from ai_chatbots import factories, learn_api
from ai_chatbots.api import (
    MessageTruncationNode,
    _should_create_checkpoint,
    create_tutor_checkpoints,
    create_tutorbot_output_and_checkpoints,
    get_program_courses,
    get_resource_facts,
)
from ai_chatbots.chatbots import SystemMessage
from ai_chatbots.conftest import stored_opik_trace
from ai_chatbots.constants import TRACE_METADATA_KEY
from ai_chatbots.models import DjangoCheckpoint, TutorBotOutput, UserChatSession


@pytest.fixture
def truncation_node():
    """Create a truncation node with max_human_messages=5."""
    return MessageTruncationNode(max_human_messages=5)


@pytest.fixture
def sample_messages():
    """Create a list of messages for testing."""
    return [
        SystemMessage(content="You are a helpful assistant", id=str(uuid4())),
        HumanMessage(content="Question 1", id=str(uuid4())),
        AIMessage(content="Answer 1", id=str(uuid4())),
        HumanMessage(content="Question 2", id=str(uuid4())),
        AIMessage(content="Answer 2", id=str(uuid4())),
        HumanMessage(content="Question 3", id=str(uuid4())),
        AIMessage(content="Answer 3", id=str(uuid4())),
        HumanMessage(content="Question 4", id=str(uuid4())),
        AIMessage(content="Answer 4", id=str(uuid4())),
        HumanMessage(content="Question 5", id=str(uuid4())),
        AIMessage(content="Answer 5", id=str(uuid4())),
        HumanMessage(content="Question 6", id=str(uuid4())),
        AIMessage(content="Answer 6", id=str(uuid4())),
        HumanMessage(content="Question 7", id=str(uuid4())),
        AIMessage(content="Answer 7", id=str(uuid4())),
    ]


@pytest.mark.django_db
def test_create_tutor_checkpoints_no_session():
    """Test create_tutor_checkpoints when UserChatSession doesn't exist."""

    # Use a thread_id that definitely doesn't exist
    thread_id = "99999999-9999-9999-9999-999999999999"

    # Ensure no session exists for this thread_id
    assert not UserChatSession.objects.filter(thread_id=thread_id).exists()

    chat_json = '{"chat_history": [{"type": "HumanMessage", "content": "Hello"}]}'

    result = create_tutor_checkpoints(thread_id, chat_json)

    assert result == []


@pytest.mark.django_db
def test_create_tutor_checkpoints_empty_messages():
    """Test create_tutor_checkpoints with empty message history."""

    thread_id = str(uuid4())
    factories.UserChatSessionFactory.create(thread_id=thread_id)

    chat_json = '{"chat_history": []}'

    result = create_tutor_checkpoints(thread_id, chat_json)

    assert result == []


@pytest.mark.django_db
def test_create_tutor_checkpoints_with_tool_messages():
    """Test create_tutor_checkpoints filters out ToolMessage types."""
    thread_id = str(uuid4())
    factories.UserChatSessionFactory.create(thread_id=thread_id)

    chat_json = """
    {
        "chat_history": [
            {"type": "ToolMessage", "content": "Tool result", "id": "msg0"},
            {"type": "HumanMessage", "content": "Testing 123", "id": "msg1"}
        ]
    }
    """

    result = create_tutor_checkpoints(thread_id, chat_json)

    assert len(result) == 1
    checkpoint_meta = json.dumps(result[0].metadata)
    assert "Tool result" not in checkpoint_meta
    assert "Testing 123" in checkpoint_meta


@pytest.mark.django_db
def test_create_tutor_checkpoints_with_valid_messages():
    """Test create_tutor_checkpoints creates checkpoints for valid messages."""
    thread_id = str(uuid4())
    factories.UserChatSessionFactory.create(thread_id=thread_id)

    chat_json = {
        "chat_history": [
            {"type": "HumanMessage", "content": "Hello", "id": "msg1"},
            {"type": "AIMessage", "content": "Hi there", "id": "msg2"},
        ]
    }

    result = create_tutor_checkpoints(thread_id, chat_json)

    assert len(result) == 2
    assert all(isinstance(checkpoint, DjangoCheckpoint) for checkpoint in result)

    # Check that checkpoints were actually created in DB
    saved_checkpoints = DjangoCheckpoint.objects.filter(thread_id=thread_id)
    assert saved_checkpoints.count() == 2


@pytest.mark.django_db
def test_create_tutor_checkpoints_new_messages_only():
    """Test create_tutor_checkpoints only creates checkpoints for new messages."""
    thread_id = str(uuid4())
    factories.UserChatSessionFactory.create(thread_id=thread_id, user=None)

    # Previous chat with one message
    previous_chat = json.dumps(
        {"chat_history": [{"type": "HumanMessage", "content": "Hello", "id": "msg1"}]}
    )

    # New chat with the same message plus a new one
    new_chat = {
        "chat_history": [
            {"type": "HumanMessage", "content": "Hello", "id": "msg1"},  # Existing
            {"type": "AIMessage", "content": "Hi there", "id": "msg2"},  # New
        ]
    }

    result = create_tutor_checkpoints(
        thread_id, new_chat, previous_chat_json=previous_chat
    )

    # Should only create checkpoint for the new message
    assert len(result) == 1


@pytest.mark.django_db
async def test_create_tutorbot_output_and_checkpoints():
    """Test create_tutorbot_output_and_checkpoints creates both objects."""
    thread_id = str(uuid4())
    await sync_to_async(factories.UserChatSessionFactory.create)(thread_id=thread_id)

    chat_json = {
        "chat_history": [
            {"type": "HumanMessage", "content": "Hello", "id": "msg1"},
            {"type": "AIMessage", "content": "Hi there", "id": "msg2"},
        ]
    }
    edx_module_id = "test-module"

    output, checkpoints = await create_tutorbot_output_and_checkpoints(
        thread_id, chat_json, edx_module_id
    )

    # Check TutorBotOutput was created
    assert isinstance(output, TutorBotOutput)
    assert output.thread_id == thread_id
    assert output.edx_module_id == edx_module_id

    # Check checkpoints were created
    assert len(checkpoints) == 2
    assert all(isinstance(cp, DjangoCheckpoint) for cp in checkpoints)

    # Verify they're saved in DB
    assert (
        await sync_to_async(TutorBotOutput.objects.filter(thread_id=thread_id).count)()
        == 1
    )
    assert (
        await sync_to_async(
            DjangoCheckpoint.objects.filter(thread_id=thread_id).count
        )()
        == 2
    )


@pytest.mark.django_db
async def test_create_tutorbot_output_and_checkpoints_with_previous():
    """Test create_tutorbot_output_and_checkpoints compares with previous output."""
    thread_id = str(uuid4())
    await sync_to_async(factories.UserChatSessionFactory.create)(
        thread_id=thread_id, user=None
    )

    # Create a previous output
    previous_chat = json.dumps(
        {"chat_history": [{"type": "HumanMessage", "content": "Hello", "id": "msg1"}]}
    )
    await sync_to_async(TutorBotOutput.objects.create)(
        thread_id=thread_id, chat_json=previous_chat, edx_module_id="test"
    )

    # New chat with additional message
    new_chat = {
        "chat_history": [
            {"type": "HumanMessage", "content": "Hello", "id": "msg1"},  # Existing
            {"type": "AIMessage", "content": "Hi", "id": "msg2"},  # New
        ]
    }

    output, checkpoints = await create_tutorbot_output_and_checkpoints(
        thread_id, new_chat, "test-module"
    )

    # Should create new output and only checkpoint for new message
    assert len(checkpoints) == 1
    assert (
        await sync_to_async(TutorBotOutput.objects.filter(thread_id=thread_id).count)()
        == 2
    )
    assert (
        await sync_to_async(TutorBotOutput.objects.filter(id=output.id).exists)()
        is True
    )


@pytest.mark.django_db
@pytest.mark.parametrize(
    "trace",
    [None, stored_opik_trace("t-1")],
)
async def test_tutor_checkpoints_name_the_turns_trace(trace):
    """Each checkpoint of a tutor turn names the turn's trace when it has one."""
    thread_id = str(uuid4())
    await sync_to_async(factories.UserChatSessionFactory.create)(thread_id=thread_id)
    chat_json = {
        "chat_history": [
            {"type": "HumanMessage", "content": "Hello", "id": "msg1"},
            {"type": "AIMessage", "content": "Hi there", "id": "msg2"},
        ]
    }

    _, checkpoints = await create_tutorbot_output_and_checkpoints(
        thread_id, chat_json, "test-module", trace=trace
    )

    assert len(checkpoints) == 2
    assert [cp.metadata.get(TRACE_METADATA_KEY) for cp in checkpoints] == [
        trace,
        trace,
    ]


def test_should_create_checkpoint():
    """Test the _should_create_checkpoint function filters correctly."""
    # Should create checkpoint for HumanMessage
    human_msg = {"type": "HumanMessage", "content": "Hello"}
    assert _should_create_checkpoint(human_msg) is True

    # Should create checkpoint for AIMessage without tool_calls
    ai_msg = {"type": "AIMessage", "content": "Hi there"}
    assert _should_create_checkpoint(ai_msg) is True

    # Should create checkpoint for AIMessage with empty tool_calls
    ai_msg_empty_tools = {"type": "AIMessage", "content": "Hi", "tool_calls": []}
    assert _should_create_checkpoint(ai_msg_empty_tools) is True

    # Should create checkpoint for AIMessage with null tool_calls
    ai_msg_null_tools = {"type": "AIMessage", "content": "Hi", "tool_calls": None}
    assert _should_create_checkpoint(ai_msg_null_tools) is True

    # Should NOT create checkpoint for ToolMessage
    tool_msg = {"type": "ToolMessage", "content": "Tool result"}
    assert _should_create_checkpoint(tool_msg) is False

    # Should NOT create checkpoint for AIMessage with tool_calls
    ai_msg_with_tools = {
        "type": "AIMessage",
        "content": "Let me help you",
        "tool_calls": [{"name": "search", "args": {"query": "test"}}],
    }
    assert _should_create_checkpoint(ai_msg_with_tools) is False


@pytest.mark.django_db
def test_create_tutor_checkpoints_filters_ai_messages_with_tool_calls():
    """Test that create_tutor_checkpoints filters out AI messages with tool_calls."""
    thread_id = str(uuid4())
    factories.UserChatSessionFactory.create(thread_id=thread_id)

    chat_json = {
        "chat_history": [
            {"type": "HumanMessage", "content": "Hello", "id": "msg1"},
            {
                "type": "AIMessage",
                "content": "Let me search",
                "id": "msg2",
                "tool_calls": [{"name": "search"}],
            },
            {"type": "ToolMessage", "content": "Search results", "id": "msg3"},
            {"type": "AIMessage", "content": "Here are the results", "id": "msg4"},
        ]
    }

    result = create_tutor_checkpoints(thread_id, chat_json)

    # Should only create checkpoints for HumanMessage and final AIMessage (without tool_calls)
    assert len(result) == 2

    # Verify in database
    saved_checkpoints = DjangoCheckpoint.objects.filter(thread_id=thread_id)
    assert saved_checkpoints.count() == 2


@pytest.mark.django_db
def test_create_tutor_checkpoints_includes_metadata():
    """Test that create_tutor_checkpoints includes chat metadata in checkpoint writes."""
    thread_id = str(uuid4())
    factories.UserChatSessionFactory.create(thread_id=thread_id)

    # Include metadata in chat_json
    chat_json = {
        "chat_history": [
            {"type": "HumanMessage", "content": "Hello", "id": "msg1"},
            {"type": "AIMessage", "content": "Hi there", "id": "msg2"},
        ],
        "metadata": {
            "user_id": "test_user_123",
            "course_id": "course_456",
            "custom_field": "custom_value",
        },
    }

    result = create_tutor_checkpoints(thread_id, chat_json)

    assert len(result) == 2

    # Check that metadata is included in checkpoint writes
    for idx, checkpoint in enumerate(result):
        metadata = checkpoint.metadata
        writes = metadata.get("writes", {})

        # The writes should include the tutor metadata
        key = next(iter(writes.keys()))
        assert key == ("__start__" if idx == 0 else "agent")
        start_writes = writes.get(key)
        assert start_writes["user_id"] == "test_user_123"
        assert start_writes["course_id"] == "course_456"
        assert start_writes["custom_field"] == "custom_value"

        # Messages should still be present
        assert len(start_writes["messages"]) == 1
        assert (
            start_writes["messages"][0]
            == checkpoint.checkpoint["channel_values"]["messages"][idx]
        )


def test_create_langchain_message_id_handling():
    """Test that _create_langchain_message preserves existing IDs or generates new ones."""
    from ai_chatbots.api import _create_langchain_message

    message = {"type": "HumanMessage", "content": "Test message", "id": str(uuid4())}

    result = _create_langchain_message(message)

    assert result["kwargs"]["id"] == message["id"]
    assert result["kwargs"]["type"] == "human"
    assert result["kwargs"]["content"] == "Test message"


@pytest.mark.django_db
@pytest.mark.parametrize("has_previous_checkpoint", [True, False])
def test_create_tutor_checkpoints_step_calculation(has_previous_checkpoint):
    """Test that step calculation works correctly with or without previous checkpoints."""
    thread_id = str(uuid4())

    factories.UserChatSessionFactory.create(thread_id=thread_id)

    if has_previous_checkpoint:
        initial_chat_data = {
            "chat_history": [
                {
                    "type": "HumanMessage",
                    "content": "Initial message",
                    "id": str(uuid4()),
                },
                {"type": "AIMessage", "content": "Response", "id": str(uuid4())},
            ],
            "user_id": "test_user",
            "course_id": "test_course",
        }

        previous_checkpoints = create_tutor_checkpoints(thread_id, initial_chat_data)
        assert len(previous_checkpoints) == 2
        assert previous_checkpoints[0].metadata["step"] == 0
    else:
        initial_chat_data = None

    chat_data = {
        "chat_history": [
            {"type": "HumanMessage", "content": "New message", "id": str(uuid4())},
            {"type": "AIMessage", "content": "Response", "id": str(uuid4())},
        ],
        "user_id": "test_user",
        "course_id": "test_course",
    }

    result = create_tutor_checkpoints(
        thread_id, chat_data, previous_chat_json=initial_chat_data
    )

    assert len(result) == 2
    assert result[0].metadata["step"] == (2 if has_previous_checkpoint else 0)
    assert result[1].metadata["step"] == (3 if has_previous_checkpoint else 1)


def test_truncation_with_few_messages(truncation_node, sample_messages):
    """Test that truncation doesn't affect conversations with few human messages."""
    messages = sample_messages[:5]  # System + 2 human + 2 AI

    result = truncation_node.invoke({"messages": messages})

    assert len(result["llm_input_messages"]) == 5
    assert result["llm_input_messages"] == messages


def test_truncation_with_many_human_messages(truncation_node, sample_messages):
    """Test that truncation keeps only last N human messages and their responses."""
    messages = sample_messages  # All 15 messages

    result = truncation_node.invoke({"messages": messages})

    # Should have system message + last 5 human messages + their responses (10 messages)
    assert len(result["llm_input_messages"]) == 11  # system + 5 human + 5 AI
    assert isinstance(result["llm_input_messages"][0], SystemMessage)

    # Should have kept questions 3-7
    assert result["llm_input_messages"][1].content == "Question 3"
    assert result["llm_input_messages"][2].content == "Answer 3"
    assert result["llm_input_messages"][-2].content == "Question 7"
    assert result["llm_input_messages"][-1].content == "Answer 7"


def test_truncation_with_tool_calls():
    """Test that truncation includes tool calls when human message triggered them."""
    truncation_node = MessageTruncationNode(max_human_messages=2)

    tool_call_id = str(uuid4())
    messages = [
        SystemMessage(content="You are a helpful assistant", id=str(uuid4())),
        HumanMessage(content="Question 1", id=str(uuid4())),
        AIMessage(content="Answer 1", id=str(uuid4())),
        HumanMessage(content="Question 2 needs search", id=str(uuid4())),
        AIMessage(
            content="Let me search",
            id=str(uuid4()),
            tool_calls=[{"id": tool_call_id, "name": "search", "args": {}}],
        ),
        ToolMessage(
            content="Search results", id=str(uuid4()), tool_call_id=tool_call_id
        ),
        AIMessage(content="Based on search: Answer 2", id=str(uuid4())),
        HumanMessage(content="Question 3", id=str(uuid4())),
        AIMessage(content="Answer 3", id=str(uuid4())),
    ]

    result = truncation_node.invoke({"messages": messages})

    # Should have system + last 2 human messages + all their responses including tools
    assert len(result["llm_input_messages"]) >= 7  # system + Q2 + 3 AI msgs + Q3 + A3
    assert isinstance(result["llm_input_messages"][0], SystemMessage)
    assert result["llm_input_messages"][1].content == "Question 2 needs search"
    assert result["llm_input_messages"][-2].content == "Question 3"
    assert result["llm_input_messages"][-1].content == "Answer 3"


def test_truncation_without_system_message(truncation_node, sample_messages):
    """Test truncation works when there's no system message."""
    messages = sample_messages[1:13]  # Skip system message, use Q1-Q6 + A1-A6

    result = truncation_node.invoke({"messages": messages})

    # Should have last 5 human messages + responses (10 messages total)
    assert len(result["llm_input_messages"]) == 10
    assert result["llm_input_messages"][0].content == "Question 2"
    assert result["llm_input_messages"][-1].content == "Answer 6"


def test_truncation_with_empty_messages(truncation_node):
    """Test truncation handles empty message list."""
    result = truncation_node.invoke({"messages": []})
    assert result["llm_input_messages"] == []


def test_truncation_with_exact_limit(truncation_node, sample_messages):
    """Test truncation when we have exactly max_human_messages."""
    messages = sample_messages[:11]  # System + Q1-Q5 + A1-A5

    result = truncation_node.invoke({"messages": messages})

    # Should keep all messages (no truncation needed)
    assert len(result["llm_input_messages"]) == 11
    assert result["llm_input_messages"] == messages


def test_truncation_with_only_ai_messages():
    """Test truncation when there are no human messages."""
    truncation_node = MessageTruncationNode(max_human_messages=5)

    messages = [
        SystemMessage(content="You are a helpful assistant", id=str(uuid4())),
        AIMessage(content="Welcome!", id=str(uuid4())),
        AIMessage(content="How can I help?", id=str(uuid4())),
    ]

    result = truncation_node.invoke({"messages": messages})

    # Should keep all messages since there are no human messages to count
    assert len(result["llm_input_messages"]) == 3
    assert result["llm_input_messages"] == messages


def test_truncation_with_multiple_ai_responses():
    """Test truncation when AI sends multiple messages per human question."""
    truncation_node = MessageTruncationNode(max_human_messages=2)

    messages = [
        SystemMessage(content="System", id=str(uuid4())),
        HumanMessage(content="Question 1", id=str(uuid4())),
        AIMessage(content="Let me think...", id=str(uuid4())),
        AIMessage(content="Here's part 1", id=str(uuid4())),
        AIMessage(content="And part 2", id=str(uuid4())),
        HumanMessage(content="Question 2", id=str(uuid4())),
        AIMessage(content="Answer 2", id=str(uuid4())),
    ]

    result = truncation_node.invoke({"messages": messages})

    # Should include Question 1 and all its AI responses, plus Question 2
    # System + Q1 + 3 AI + Q2 + A2 = 7 messages
    assert len(result["llm_input_messages"]) == 7
    assert result["llm_input_messages"][0].content == "System"
    assert result["llm_input_messages"][1].content == "Question 1"
    assert result["llm_input_messages"][-2].content == "Question 2"
    assert result["llm_input_messages"][-1].content == "Answer 2"


def test_find_nth_human_message_from_end(sample_messages):
    """Test the helper method for finding human message indices."""
    node = MessageTruncationNode(max_human_messages=3)
    messages = [
        AIMessage(content="Hello", id=str(uuid4())),
        *sample_messages[1:7],
    ]  # Question 1-3, Answer 1-3

    # Should find the 3rd-from-last human message (Question 1 at index 0)
    index = node.find_nth_human_message_from_end(messages, 3)
    assert index == 1
    assert messages[index].content == "Question 1"


def test_find_nth_human_message_not_enough(sample_messages):
    """Test helper when there aren't enough human messages."""
    node = MessageTruncationNode(max_human_messages=10)
    messages = sample_messages[1:5]  # Question 1, Answer 1, Question 2, Answer 2

    # Should return 0 when there aren't enough human messages
    index = node.find_nth_human_message_from_end(messages, 10)
    assert index == 0


AIGE_XPRO = {
    "title": "A New Imperative for AI Governance and Ethics",
    "platform": {"code": "xpro", "name": "MIT xPRO"},
    "free": False,
    "certification": True,
    "certification_type": {"code": "professional", "name": "Professional Certificate"},
    "prices": ["250.00"],
    "delivery": [{"code": "online", "name": "Online"}],
    "format": [{"code": "asynchronous", "name": "Asynchronous"}],
    "pace": [{"code": "self_paced", "name": "Self-paced"}],
    "duration": "90 minutes",
    "next_start_date": "2026-12-01T18:00:00Z",
    "best_run_id": 53288,
    "runs": [
        {
            "id": 53288,
            "run_id": "course-v1:xPRO+AIGE+R2",
            "instructors": [{"full_name": "Jeffrey Saviano"}],
        }
    ],
    "url": "https://xpro.mit.edu/courses/course-v1:PRO+AIGE/",
}

AIGE_MITXONLINE = {
    **AIGE_XPRO,
    "platform": {"code": "mitxonline", "name": "MITx Online"},
    "prices": ["249.00"],
    "best_run_id": 52665,
    "runs": [{"id": 52665, "run_id": "course-v1:PRO+AIGE+R1", "instructors": []}],
}


@pytest.fixture
def mock_resource_response(mocker):
    """Mock the Learn client used for resource facts lookups"""
    # the redis cache is a dummy in tests, so point the lookup at locmem
    cache = caches["default"]
    cache.clear()
    mocker.patch("ai_chatbots.api.get_django_cache", return_value=cache)

    def _mock(results, status_error=None):
        return mocker.patch(
            "ai_chatbots.learn_api.learning_resources",
            side_effect=status_error,
            return_value=results,
        )

    return _mock


@pytest.mark.django_db
def test_get_resource_facts(mock_resource_response):
    """Facts for a single resource should cover price, format and instructors"""
    lookup = mock_resource_response([AIGE_XPRO])
    facts = get_resource_facts("course-v1:PRO+AIGE")
    assert "authoritative" in facts
    for line in (
        "- Title: A New Imperative for AI Governance and Ethics",
        "- Platform: MIT xPRO",
        "- Free: no",
        "- Price: $250.00",
        "- Certificate: Professional Certificate",
        "- Format: Online, Asynchronous, Self-paced",
        "- Duration: 90 minutes",
        "- Next start date: 2026-12-01",
        "- Instructors: Jeffrey Saviano",
        "- Url: https://xpro.mit.edu/courses/course-v1:PRO+AIGE/",
    ):
        assert line in facts
    lookup.assert_called_once_with("course-v1:PRO+AIGE", None)


@pytest.mark.django_db
def test_get_resource_facts_duplicate_readable_id(mock_resource_response):
    """
    A readable id shared by two platforms should return the facts of both,
    rather than silently picking one of the two prices.
    """
    mock_resource_response([AIGE_MITXONLINE, AIGE_XPRO])
    facts = get_resource_facts("course-v1:PRO+AIGE")
    assert "more than one platform" in facts
    assert "- Price: $249.00" in facts
    assert "- Price: $250.00" in facts


@pytest.mark.django_db
def test_get_resource_facts_platform_filter(mock_resource_response):
    """A requested platform should narrow the lookup"""
    lookup = mock_resource_response([AIGE_XPRO])
    get_resource_facts("course-v1:PRO+AIGE", "xpro")
    lookup.assert_called_once_with("course-v1:PRO+AIGE", "xpro")


@pytest.mark.django_db
def test_get_resource_facts_free_course(mock_resource_response):
    """A free course should say so, and omit the fields it has no values for"""
    mock_resource_response(
        [
            {
                "title": "Introduction to Probability",
                "platform": {"code": "mitxonline", "name": "MITx Online"},
                "free": True,
                "certification": False,
                "prices": ["0.00", "300.00"],
                "runs": [],
            }
        ]
    )
    facts = get_resource_facts("MITx+6.431x")
    assert "- Free: yes" in facts
    assert "- Price: $0.00, $300.00" in facts
    assert "- Certificate: none" in facts
    assert "Duration" not in facts
    assert "Instructors" not in facts


@pytest.mark.django_db
@pytest.mark.parametrize("results", [[], [{"platform": {"name": "MIT xPRO"}}]])
def test_get_resource_facts_unknown_resource(mock_resource_response, results):
    """An unknown resource, or one with no title, should produce no facts"""
    mock_resource_response(results)
    assert get_resource_facts("course-v1:NoSuch+Course") == ""


@pytest.mark.django_db
def test_get_resource_facts_error(mock_resource_response):
    """A failed lookup should produce no facts rather than raising"""
    mock_resource_response(
        [AIGE_XPRO],
        status_error=learn_api.LearnError("API is down", "https://mit.edu", {}),
    )
    assert get_resource_facts("course-v1:PRO+AIGE") == ""


@pytest.mark.django_db
def test_get_resource_facts_blank_readable_id(mock_resource_response):
    """A resource with no readable id should not be looked up at all"""
    lookup = mock_resource_response([AIGE_XPRO])
    assert get_resource_facts(None) == ""
    lookup.assert_not_called()


@pytest.mark.django_db
def test_get_resource_facts_cached(mock_resource_response):
    """The lookup should only happen once per resource"""
    lookup = mock_resource_response([AIGE_XPRO])
    first = get_resource_facts("course-v1:PRO+AIGE")
    second = get_resource_facts("course-v1:PRO+AIGE")
    assert first == second
    assert lookup.call_count == 1


@pytest.mark.django_db
async def test_get_resource_facts_from_async_context(
    mocker, mock_async_get_client, httpx_response
):
    """Bots are built under sync_to_async; repeated lookups from there should work."""
    cache = caches["default"]
    cache.clear()
    mocker.patch("ai_chatbots.api.get_django_cache", return_value=cache)
    client = mock_async_get_client(
        return_value=httpx_response(200, json_body={"results": [AIGE_XPRO]})
    )

    for readable_id in ("course-v1:PRO+AIGE", "course-v1:PRO+AIGE2"):
        facts = await sync_to_async(get_resource_facts)(readable_id)
        assert "- Title: A New Imperative for AI Governance and Ethics" in facts
    assert client.get.call_count == 2


DEDP_PROGRAM = {
    "id": 101,
    "readable_id": "program-v1:MITx+DEDP",
    "resource_type": "program",
    "platform": {"code": "mitxonline", "name": "MITx Online"},
}

DEDP_ITEMS = [
    {
        "relation_type": "PROGRAM_COURSES",
        "resource": {"readable_id": "course-v1:MITx+14.73x"},
    },
    {
        "relation_type": "PROGRAM_PROGRAMS",
        "resource": {"readable_id": "program-v1:MITx+DEDP_elective"},
    },
    {
        "relation_type": "PROGRAM_COURSES",
        "resource": {"readable_id": "course-v1:MITx+14.310x"},
    },
]


@pytest.fixture
def mock_program_lookup(mocker):
    """Mock the Learn client calls that a program courses lookup makes"""
    # the redis cache is a dummy in tests, so point the lookup at locmem
    cache = caches["default"]
    cache.clear()
    mocker.patch("ai_chatbots.api.get_django_cache", return_value=cache)

    def _mock(resources, items=None, status_error=None):
        return (
            mocker.patch(
                "ai_chatbots.learn_api.learning_resources",
                side_effect=status_error,
                return_value=resources,
            ),
            mocker.patch(
                "ai_chatbots.learn_api.learning_resource_items",
                return_value=items or [],
            ),
        )

    return _mock


@pytest.mark.django_db
@pytest.mark.parametrize("platform", ["mitxonline", None])
def test_get_program_courses(mock_program_lookup, platform):
    """A program's related courses are its course items, in program order"""
    lookup, items_lookup = mock_program_lookup([DEDP_PROGRAM], DEDP_ITEMS)
    assert get_program_courses("program-v1:MITx+DEDP", platform) == [
        "course-v1:MITx+14.73x",
        "course-v1:MITx+14.310x",
    ]
    lookup.assert_called_once_with("program-v1:MITx+DEDP", platform)
    items_lookup.assert_called_once_with(101)


@pytest.mark.django_db
def test_get_program_courses_two_platforms(mock_program_lookup):
    """A program on two platforms should list each course once"""
    _, items_lookup = mock_program_lookup(
        [DEDP_PROGRAM, {**DEDP_PROGRAM, "id": 202}], DEDP_ITEMS
    )
    assert get_program_courses("program-v1:MITx+DEDP") == [
        "course-v1:MITx+14.73x",
        "course-v1:MITx+14.310x",
    ]
    assert [call.args for call in items_lookup.call_args_list] == [(101,), (202,)]


@pytest.mark.django_db
@pytest.mark.parametrize("resources", [[], [{**AIGE_XPRO, "id": 7}]])
def test_get_program_courses_not_a_program(mock_program_lookup, resources):
    """A course, or an unknown resource, has no related courses"""
    resources = [{**r, "resource_type": "course"} for r in resources]
    _, items_lookup = mock_program_lookup(resources, DEDP_ITEMS)
    assert get_program_courses("course-v1:PRO+AIGE") == []
    items_lookup.assert_not_called()


@pytest.mark.django_db
def test_get_program_courses_error(mock_program_lookup):
    """A failed lookup should produce no related courses rather than raising"""
    lookup, _ = mock_program_lookup(
        [DEDP_PROGRAM],
        DEDP_ITEMS,
        status_error=learn_api.LearnError("API is down", "https://mit.edu", {}),
    )
    assert get_program_courses("program-v1:MITx+DEDP") == []
    # The failure is cached too, so a down API is not retried every message
    assert get_program_courses("program-v1:MITx+DEDP") == []
    assert lookup.call_count == 1


@pytest.mark.django_db
def test_get_program_courses_blank_readable_id(mock_program_lookup):
    """A resource with no readable id should not be looked up at all"""
    lookup, _ = mock_program_lookup([DEDP_PROGRAM], DEDP_ITEMS)
    assert get_program_courses(None) == []
    lookup.assert_not_called()


@pytest.mark.django_db
def test_get_program_courses_cached(mock_program_lookup):
    """The lookup should only happen once per resource and platform"""
    lookup, items_lookup = mock_program_lookup([DEDP_PROGRAM], DEDP_ITEMS)
    first = get_program_courses("program-v1:MITx+DEDP", "mitxonline")
    second = get_program_courses("program-v1:MITx+DEDP", "mitxonline")
    assert first == second
    assert lookup.call_count == 1
    assert items_lookup.call_count == 1
