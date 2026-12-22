"""Tests for serializers"""

import re
import tomllib
from pathlib import Path

import pytest
from django.conf import settings
from django.contrib.auth.models import AnonymousUser

from ai_chatbots.factories import (
    ChatResponseRatingFactory,
    CheckpointFactory,
    LLMModelFactory,
)
from ai_chatbots.models import ChatResponseRating
from ai_chatbots.serializers import (
    ChatMessageSerializer,
    ChatRatingSerializer,
    ChatRequestSerializer,
    RecommendationChatRequestSerializer,
    SupportChatRequestSerializer,
    _known_time_zones,
)
from main.factories import UserFactory

pytestmark = pytest.mark.django_db


@pytest.mark.parametrize(
    ("field", "value"),
    [("instructions", "Do something"), ("model", "openai/not-in-llm-models")],
)
@pytest.mark.parametrize(
    ("is_staff", "is_super"),
    [
        (True, True),
        (True, False),
        (False, True),
        (False, False),
    ],
)
def test_staff_only_fields(field, value, is_staff, is_super):
    """Only staff and superusers may set instructions or a model outside LLMModel"""
    user = UserFactory.create(is_staff=is_staff, is_superuser=is_super)
    serializer = ChatRequestSerializer(
        data={"message": "Hello, world!", field: value},
        context={"user": user},
    )
    assert serializer.is_valid() == (is_staff or is_super)


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("anonymous", [True, False])
def test_model_from_llm_models(enabled, anonymous):
    """Anyone may choose an enabled LLMModel, and only an enabled one."""
    model = LLMModelFactory.create(enabled=enabled)
    serializer = ChatRequestSerializer(
        data={"message": "Hello, world!", "model": model.litellm_id},
        context={"user": AnonymousUser() if anonymous else UserFactory.create()},
    )
    assert serializer.is_valid() == enabled


def test_model_max_length():
    """A model id longer than LLMModel.litellm_id is refused, even for staff."""
    user = UserFactory.create(is_staff=True)
    serializer = ChatRequestSerializer(
        data={"message": "Hello, world!", "model": "x" * 513},
        context={"user": user},
    )
    assert not serializer.is_valid()
    assert "model" in serializer.errors


def test_message_truncation():
    """Test that the message field truncates correctly."""
    user = UserFactory.create(is_staff=True)

    settings.AI_MAX_MESSAGE_LENGTH = 6000

    long_message = "x" * (
        settings.AI_MAX_MESSAGE_LENGTH + 1000
    )  # Exceeds the max length
    serializer = ChatRequestSerializer(
        data={"message": long_message, "instructions": "Do something"},
        context={"user": user},
    )
    assert serializer.is_valid()
    assert len(serializer.validated_data["message"]) == settings.AI_MAX_MESSAGE_LENGTH


def test_valid_rating_serialization():
    """Test serializing valid rating data"""
    checkpoint = CheckpointFactory(is_agent=True)
    data = {"rating": "like"}

    serializer = ChatRatingSerializer(data=data, context={"checkpoint": checkpoint})

    assert serializer.is_valid()
    rating = serializer.save()

    assert rating.rating == "like"
    assert rating.checkpoint == checkpoint


def test_a_saved_rating_is_sent_to_the_trace(
    mocker, django_capture_on_commit_callbacks
):
    """Once the rating is committed, a task records it on the reply's trace."""
    record = mocker.patch("ai_chatbots.serializers.record_rating_feedback")
    checkpoint = CheckpointFactory(is_agent=True)
    serializer = ChatRatingSerializer(
        data={"rating": "dislike"}, context={"checkpoint": checkpoint}
    )
    assert serializer.is_valid()

    with django_capture_on_commit_callbacks(execute=False) as callbacks:
        serializer.save()
    record.delay.assert_not_called()
    for callback in callbacks:
        callback()

    record.delay.assert_called_once_with(checkpoint.pk)


@pytest.mark.django_db(transaction=True)
def test_a_rating_is_saved_when_the_task_cannot_be_queued(mocker):
    """A broker outage loses the feedback score, not the learner's rating.

    Outside a transaction, as the rating view runs, on_commit calls it at once.
    """
    record = mocker.patch("ai_chatbots.serializers.record_rating_feedback")
    record.delay.side_effect = ConnectionError("broker down")
    checkpoint = CheckpointFactory(is_agent=True)
    serializer = ChatRatingSerializer(
        data={"rating": "like"}, context={"checkpoint": checkpoint}
    )
    assert serializer.is_valid()

    serializer.save()

    record.delay.assert_called_once_with(checkpoint.pk)
    assert ChatResponseRating.objects.get(checkpoint=checkpoint).rating == "like"


def test_invalid_rating_validation():
    """Test validation of invalid rating values"""
    checkpoint = CheckpointFactory(is_agent=True)
    data = {"rating": "invalid"}

    serializer = ChatRatingSerializer(data=data, context={"checkpoint": checkpoint})

    assert not serializer.is_valid()
    assert "rating" in serializer.errors


def test_update_existing_rating():
    """Test updating an existing rating"""
    checkpoint = CheckpointFactory(is_agent=True)

    # Create initial rating
    ChatResponseRatingFactory(checkpoint=checkpoint, rating="like")

    # Update to dislike, with a reason for the rating
    data = {"rating": "dislike", "rating_reason": "Wildly inaccurate"}
    serializer = ChatRatingSerializer(data=data, context={"checkpoint": checkpoint})

    assert serializer.is_valid()
    updated_rating = serializer.save()
    updated_rating.refresh_from_db()

    assert updated_rating.rating == data["rating"]
    assert updated_rating.rating_reason == data["rating_reason"]
    assert updated_rating.checkpoint == checkpoint

    # Should only be one rating for this checkpoint
    assert ChatResponseRating.objects.filter(checkpoint=checkpoint).count() == 1


def test_empty_rating_validation():
    """Test validation when rating is empty"""
    checkpoint = CheckpointFactory(is_agent=True)
    data = {"rating": ""}

    serializer = ChatRatingSerializer(data=data, context={"checkpoint": checkpoint})

    assert serializer.is_valid()
    assert serializer.validated_data["rating"] == ""


def test_agent_message_with_rating():
    """Test agent message serialization includes rating"""
    checkpoint = CheckpointFactory(is_agent=True)
    ChatResponseRatingFactory(
        checkpoint=checkpoint, rating="like", rating_reason="Easy to understand"
    )

    serializer = ChatMessageSerializer(checkpoint)
    data = serializer.to_representation(checkpoint)

    assert data["role"] == "agent"
    assert data["rating"]["rating"] == "like"
    assert data["rating"]["rating_reason"] == "Easy to understand"


def test_agent_message_without_rating():
    """Test agent message without rating returns None"""
    checkpoint = CheckpointFactory(is_agent=True)

    serializer = ChatMessageSerializer(checkpoint)
    data = serializer.to_representation(checkpoint)

    assert data["role"] == "agent"
    assert data["rating"] is None


def test_human_message_no_rating_field():
    """Test human message doesn't include rating field"""
    checkpoint = CheckpointFactory(is_human=True)

    serializer = ChatMessageSerializer(checkpoint)
    data = serializer.to_representation(checkpoint)

    assert data["role"] == "human"
    assert "rating" not in data


def test_support_serializer_keeps_page_url():
    """The page the learner was on is passed through to the bot state."""
    serializer = SupportChatRequestSerializer(
        data={
            "message": "my video will not play",
            "page_url": "https://learn.mit.edu/courses/18.01/week-3",
        }
    )

    assert serializer.is_valid(), serializer.errors
    assert (
        serializer.validated_data["page_url"]
        == "https://learn.mit.edu/courses/18.01/week-3"
    )


@pytest.mark.parametrize(
    "page_url",
    [
        "javascript:alert(1)",
        "not a url at all",
        f"https://learn.mit.edu/{'x' * 2048}",
    ],
)
def test_support_serializer_rejects_bad_page_url(page_url):
    """page_url reaches a Zendesk ticket, so only real http(s) urls get through."""
    serializer = SupportChatRequestSerializer(
        data={"message": "help", "page_url": page_url}
    )

    assert not serializer.is_valid()
    assert "page_url" in serializer.errors


def test_support_serializer_keeps_user_email():
    """Hosts learn-ai has no session for supply the learner's address themselves."""
    serializer = SupportChatRequestSerializer(
        data={"message": "my video will not play", "user_email": "learner@mit.edu"}
    )

    assert serializer.is_valid(), serializer.errors
    assert serializer.validated_data["user_email"] == "learner@mit.edu"


def test_support_serializer_keeps_user_name_and_username():
    """A host with no learn-ai session supplies the learner's name and handle."""
    serializer = SupportChatRequestSerializer(
        data={
            "message": "my video will not play",
            "user_name": "Ada Lovelace",
            "user_username": "ada",
        }
    )

    assert serializer.is_valid(), serializer.errors
    assert serializer.validated_data["user_name"] == "Ada Lovelace"
    assert serializer.validated_data["user_username"] == "ada"


@pytest.mark.parametrize(
    ("body", "expected"),
    [({}, False), ({"escalate": False}, False), ({"escalate": True}, True)],
)
def test_support_serializer_takes_an_escalate_press(body, expected):
    """
    Asking for a person is a button, not a phrase the bot has to recognise -
    the same reason confirm exists. Absent it must read as "not pressed":
    defaulting the other way hands every learner off and answers nobody.
    """
    serializer = SupportChatRequestSerializer(data={"message": "help", **body})

    assert serializer.is_valid(), serializer.errors
    assert serializer.validated_data["escalate"] is expected


@pytest.mark.parametrize(
    ("body", "expected"),
    [({}, False), ({"cancel": False}, False), ({"cancel": True}, True)],
)
def test_support_serializer_takes_a_cancel_press(body, expected):
    """Cancel is a button too, so a renamed label still cancels."""
    serializer = SupportChatRequestSerializer(data={"message": "help", **body})

    assert serializer.is_valid(), serializer.errors
    assert serializer.validated_data["cancel"] is expected


def test_support_serializer_rejects_a_malformed_user_email():
    """The address becomes the Zendesk requester, so junk must not reach the tool."""
    serializer = SupportChatRequestSerializer(
        data={"message": "help", "user_email": "not an address"}
    )

    assert not serializer.is_valid()
    assert "user_email" in serializer.errors


def test_support_serializer_rejects_a_user_email_too_long_to_store():
    """
    UserChatSession.support_ticket_email is varchar(254). A longer address that
    validated here would file the ticket and then blow up on save, leaving no
    reference recorded and every retry filing again.
    """
    serializer = SupportChatRequestSerializer(
        data={"message": "help", "user_email": f"{'a' * 300}@example.com"}
    )

    assert not serializer.is_valid()
    assert "user_email" in serializer.errors


def test_recommendation_serializer_search_filters():
    """Supported search filters are passed through to the bot state."""
    filters = {"topic": ["Biology", "Genetics"], "free": ["true"]}
    serializer = RecommendationChatRequestSerializer(
        data={"message": "japan", "search_filters": filters}
    )

    assert serializer.is_valid(), serializer.errors
    assert serializer.validated_data["search_filters"] == filters


@pytest.mark.parametrize(
    "search_filters",
    [
        {"q": ["biology"]},
        {"limit": ["100"]},
        {"topic": "Biology"},
        {"topic": []},
        {"topic": [""]},
        {"topic": ["a" * 257]},
        {"topic": [str(i) for i in range(51)]},
    ],
)
def test_recommendation_serializer_invalid_search_filters(search_filters):
    """Unsupported or malformed search filters are rejected."""
    serializer = RecommendationChatRequestSerializer(
        data={"message": "japan", "search_filters": search_filters}
    )

    assert not serializer.is_valid()
    assert "search_filters" in serializer.errors


def test_recommendation_serializer_drops_search_url():
    """search_url is no longer accepted, so it never reaches the bot state."""
    serializer = RecommendationChatRequestSerializer(
        data={"message": "physics", "search_url": "https://attacker.example/x"}
    )

    assert serializer.is_valid(), serializer.errors
    assert "search_url" not in serializer.validated_data


def test_support_serializer_takes_button_labels():
    """A label too long or odd to use falls back later; it never fails the turn."""
    serializer = SupportChatRequestSerializer(
        data={"message": "help", "send_label": "x" * 500, "cancel_label": "**No**"}
    )

    assert serializer.is_valid(), serializer.errors
    assert serializer.validated_data["send_label"] == "x" * 500
    assert serializer.validated_data["cancel_label"] == "**No**"


def test_support_serializer_defaults_button_labels_to_blank():
    """A widget from before the labels were sent leaves them blank."""
    serializer = SupportChatRequestSerializer(data={"message": "help"})

    assert serializer.is_valid(), serializer.errors
    assert serializer.validated_data["send_label"] == ""
    assert serializer.validated_data["cancel_label"] == ""


@pytest.mark.parametrize("value", [None, 5, {"x": 1}, ["Submit"]])
def test_support_serializer_takes_any_button_label_value(value):
    """A label the bot can't use falls back to the default; it never fails the turn."""
    serializer = SupportChatRequestSerializer(
        data={"message": "help", "send_label": value, "cancel_label": value}
    )

    assert serializer.is_valid(), serializer.errors


def test_support_serializer_keeps_a_known_time_zone():
    """The widget's time zone goes on the ticket."""
    serializer = SupportChatRequestSerializer(
        data={"message": "hi", "time_zone": "Asia/Karachi"}
    )

    assert serializer.is_valid(), serializer.errors
    assert serializer.validated_data["time_zone"] == "Asia/Karachi"


@pytest.mark.parametrize(
    "value",
    ["", None, 5, {}, [], "Not/AZone", "../../etc/passwd", "Etc/Unknown", "x" * 10_000],
)
def test_support_serializer_blanks_an_unknown_time_zone(value):
    """A time zone the ticket can't use is dropped; it never fails the turn."""
    serializer = SupportChatRequestSerializer(
        data={"message": "hi", "time_zone": value}
    )

    assert serializer.is_valid(), serializer.errors
    assert serializer.validated_data["time_zone"] == ""


def test_support_serializer_time_zone_defaults_blank():
    """A widget from before the time zone was sent leaves it blank."""
    serializer = SupportChatRequestSerializer(data={"message": "hi"})

    assert serializer.is_valid(), serializer.errors
    assert serializer.validated_data["time_zone"] == ""


def test_known_time_zones_has_the_tz_database():
    """An image with no tz database would blank every zone without an error."""
    assert "Asia/Karachi" in _known_time_zones()
    # Chrome reports India by this legacy name.
    assert "Asia/Calcutta" in _known_time_zones()


def test_tzdata_is_a_runtime_dependency():
    """
    The production image's system tz database has no legacy names such as
    Asia/Calcutta, and dev installs tzdata anyway, so only this catches its loss.
    """
    pyproject = tomllib.loads((Path(settings.BASE_DIR) / "pyproject.toml").read_text())
    assert any(
        re.match(r"tzdata\b", dep) for dep in pyproject["project"]["dependencies"]
    )
