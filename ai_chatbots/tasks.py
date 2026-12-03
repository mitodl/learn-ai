"""Tasks for AI chatbots"""

from datetime import timedelta

import ol_llm
from django.conf import settings
from django.db.models import Count

from ai_chatbots.chatbots import SearchSummaryBot
from ai_chatbots.constants import (
    RATING_FEEDBACK_NAME,
    RATING_FEEDBACK_VALUES,
    TRACE_METADATA_KEY,
)
from ai_chatbots.models import ChatResponseRating, DjangoCheckpoint, UserChatSession
from main.celery import app
from main.utils import now_in_utc


@app.task
def delete_stale_sessions():
    """
    Delete any old anonymous chat sessions, and search summary sessions
    that never got a follow-up message.
    """
    cutoff_dt = now_in_utc() - timedelta(days=settings.AI_CHATBOTS_SESSION_EXPIRY_DAYS)
    UserChatSession.objects.filter(created_on__lt=cutoff_dt, user=None).delete()

    summary_cutoff_dt = now_in_utc() - timedelta(
        days=settings.AI_SEARCH_SUMMARY_EXPIRY_DAYS
    )
    # Each user message starts a new graph run, which saves an "input" checkpoint
    followed_up_sessions = (
        DjangoCheckpoint.objects.filter(
            metadata__source="input", session__agent=SearchSummaryBot.__name__
        )
        .values("session_id")
        .annotate(inputs=Count("id"))
        .filter(inputs__gt=1)
        .values("session_id")
    )
    UserChatSession.objects.filter(
        agent=SearchSummaryBot.__name__, created_on__lt=summary_cutoff_dt
    ).exclude(id__in=followed_up_sessions).delete()


@app.task
def record_rating_feedback(checkpoint_pk: int):
    """
    Record a learner's rating of a reply as a feedback score on the reply's trace.

    Checkpoints written before learn-ai kept the trace, or while tracing was off,
    have none, and their ratings stay in learn-ai only. A cleared rating records
    nothing.

    :param checkpoint_pk: the primary key of the rated DjangoCheckpoint
    """
    # None when delete_stale_sessions removed the session before this ran.
    rating = (
        ChatResponseRating.objects.select_related("checkpoint")
        .filter(checkpoint_id=checkpoint_pk)
        .first()
    )
    if rating is None:
        return
    stored = rating.checkpoint.metadata.get(TRACE_METADATA_KEY)
    if not stored or rating.rating not in RATING_FEEDBACK_VALUES:
        return
    ol_llm.tracing.log_feedback(
        ol_llm.TraceRef(**stored),
        RATING_FEEDBACK_NAME,
        RATING_FEEDBACK_VALUES[rating.rating],
        reason=rating.rating_reason or None,
    )
    # The Opik SDK sends scores from a background thread, which a worker
    # process may not run long enough for.
    ol_llm.tracing.flush()
