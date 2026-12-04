"""Test for ai_chatbots tasks"""

from datetime import timedelta
from types import SimpleNamespace
from uuid import uuid4

import ol_llm
import pytest
from freezegun import freeze_time

from ai_chatbots.chatbots import ResourceRecommendationBot, SearchSummaryBot
from ai_chatbots.constants import TRACE_METADATA_KEY
from ai_chatbots.factories import (
    ChatResponseRatingFactory,
    CheckpointFactory,
    TutorBotOutputFactory,
    UserChatSessionFactory,
)
from ai_chatbots.models import DjangoCheckpoint, TutorBotOutput, UserChatSession
from ai_chatbots.tasks import delete_stale_sessions, record_rating_feedback
from main import settings
from main.utils import now_in_utc


@pytest.mark.django_db
def test_delete_stale_sessions():
    """Test delete_stale_sessions"""
    with freeze_time(
        lambda: (
            now_in_utc() - timedelta(days=settings.AI_CHATBOTS_SESSION_EXPIRY_DAYS + 1)
        )
    ):
        expired_chats = UserChatSessionFactory.create_batch(
            4, user=None, dj_session_key=uuid4().hex
        )
        expired_tutor_outputs = [
            TutorBotOutputFactory(session=chat) for chat in expired_chats[:2]
        ]
        expired_checkpoints = [
            CheckpointFactory(session=chat) for chat in expired_chats
        ]
    recent_chats = UserChatSessionFactory.create_batch(
        3, created_on=now_in_utc() - timedelta(days=1)
    )
    valid_tutor_outputs = [TutorBotOutputFactory(session=chat) for chat in recent_chats]
    valid_checkpoints = [CheckpointFactory(session=chat) for chat in recent_chats]
    delete_stale_sessions.apply()

    assert (
        UserChatSession.objects.filter(
            id__in=[chat.id for chat in expired_chats]
        ).count()
        == 0
    )
    assert (
        TutorBotOutput.objects.filter(
            id__in=[output.id for output in expired_tutor_outputs]
        ).count()
        == 0
    )
    assert (
        DjangoCheckpoint.objects.filter(
            id__in=[cp.id for cp in expired_checkpoints]
        ).count()
        == 0
    )
    assert (
        UserChatSession.objects.filter(
            id__in=[chat.id for chat in recent_chats]
        ).count()
        == 3
    )
    for output in valid_tutor_outputs:
        assert TutorBotOutput.objects.filter(id=output.id).exists()
    for cp in valid_checkpoints:
        assert DjangoCheckpoint.objects.filter(id=cp.id).exists()


@pytest.mark.django_db
@pytest.mark.parametrize("is_anon", [True, False])
def test_delete_stale_sessions_search_summary(is_anon):
    """
    Search summary sessions without a follow-up message should be deleted once
    they are older than AI_SEARCH_SUMMARY_EXPIRY_DAYS; other sessions are kept.
    """

    def create_session(agent, inputs, days_old):
        with freeze_time(now_in_utc() - timedelta(days=days_old)):
            session = UserChatSessionFactory.create(
                agent=agent,
                **({"user": None, "dj_session_key": uuid4().hex} if is_anon else {}),
            )
        CheckpointFactory.create_batch(
            inputs, session=session, metadata={"source": "input"}
        )
        CheckpointFactory.create_batch(3, session=session, metadata={"source": "loop"})
        return session

    expired_days = settings.AI_SEARCH_SUMMARY_EXPIRY_DAYS + 1
    unused = create_session(SearchSummaryBot.__name__, 1, expired_days)
    followed_up = create_session(SearchSummaryBot.__name__, 2, expired_days)
    recent = create_session(SearchSummaryBot.__name__, 1, 1)
    other_agent = create_session(ResourceRecommendationBot.__name__, 1, expired_days)

    delete_stale_sessions.apply()

    assert not UserChatSession.objects.filter(id=unused.id).exists()
    assert not DjangoCheckpoint.objects.filter(session_id=unused.id).exists()
    for session in (followed_up, recent, other_agent):
        assert UserChatSession.objects.filter(id=session.id).exists()
        assert DjangoCheckpoint.objects.filter(session=session).count() > 0


STORED_TRACE = {
    "destination": "opik",
    "trace_id": "0193f0a1-trace",
    "project": "learn-ai",
    "content": True,
}


@pytest.fixture
def feedback(mocker):
    """Capture what ol-llm is asked to record and flush."""
    return SimpleNamespace(
        log=mocker.patch.object(ol_llm.tracing, "log_feedback", autospec=True),
        flush=mocker.patch.object(ol_llm.tracing, "flush", autospec=True),
    )


def rated_reply(rating: str, reason: str = "", trace: dict | None = STORED_TRACE):
    """Return the rating of an agent reply whose checkpoint names a trace."""
    checkpoint = CheckpointFactory(is_agent=True)
    if trace:
        # The trait's metadata dict is shared between instances: copy, not mutate.
        checkpoint.metadata = {**checkpoint.metadata, TRACE_METADATA_KEY: trace}
        checkpoint.save()
    return ChatResponseRatingFactory(
        checkpoint=checkpoint, rating=rating, rating_reason=reason
    )


@pytest.mark.django_db
@pytest.mark.parametrize(("rating", "value"), [("like", 1.0), ("dislike", 0.0)])
def test_a_rating_is_recorded_on_the_replys_trace(feedback, rating, value):
    """The rating and its reason become a feedback score on the reply's trace."""
    rated = rated_reply(rating, reason="Wildly inaccurate")

    record_rating_feedback(rated.checkpoint.pk)

    feedback.log.assert_called_once_with(
        ol_llm.TraceRef(**STORED_TRACE),
        "learner_rating",
        value,
        reason="Wildly inaccurate",
    )
    feedback.flush.assert_called_once_with()


@pytest.mark.django_db
def test_a_rating_without_a_reason_records_none(feedback):
    """An empty reason is no reason."""
    rated = rated_reply("like")

    record_rating_feedback(rated.checkpoint.pk)

    assert feedback.log.call_args.kwargs == {"reason": None}


@pytest.mark.django_db
@pytest.mark.parametrize(
    ("rating", "trace"),
    [
        # A reply from before learn-ai kept traces, or made while tracing was off
        ("like", None),
        # A cleared rating
        ("", STORED_TRACE),
    ],
)
def test_a_rating_with_nothing_to_record(feedback, rating, trace):
    """Nothing is sent for a reply with no trace or a rating with no value."""
    rated = rated_reply(rating, trace=trace)

    record_rating_feedback(rated.checkpoint.pk)

    feedback.log.assert_not_called()
    feedback.flush.assert_not_called()


@pytest.mark.django_db
def test_a_rating_of_a_deleted_session_records_nothing(feedback):
    """delete_stale_sessions may remove the session before the task runs."""
    rated = rated_reply("like")
    checkpoint_pk = rated.checkpoint.pk
    rated.checkpoint.delete()

    record_rating_feedback(checkpoint_pk)

    feedback.log.assert_not_called()
    feedback.flush.assert_not_called()
