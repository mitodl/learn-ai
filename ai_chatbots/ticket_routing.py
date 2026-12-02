"""
Classify a support ticket and decide who owns it and how urgent it is.

Only classification is a model call. Ownership and priority are plain rules, so
they can be tested and edited without a model. Nothing here may stop a ticket
from being filed: any failure comes back as the "unclassified" tag.
"""

import asyncio
import logging
import re
from typing import Annotated, Literal, Union

import ol_llm
from django.conf import settings
from django.utils import timezone
from pydantic import BaseModel, Field

from ai_chatbots.constants import APP_NAME

log = logging.getLogger(__name__)

UNCLASSIFIED_TAG = "tim_unclassified"
# Shorter fragments of a name ("Al", "Li") would redact ordinary words.
MIN_NAME_PART_LENGTH = 3
# Bounds one attempt; AI_TICKET_CLASSIFIER_TIMEOUT bounds the call, retries included.
POLICY_TIMEOUT_SECONDS = 3

# Draft taxonomy, read off the support-flow diagram, pending CS. Each meaning is
# sent to the model as what that option means.
TICKET_TYPES = {
    "bug": (
        "Something on the site or in a course does not work, such as a page, "
        "a video, signing in or a submission"
    ),
    "refund": "Asks for money back, or about a payment or a charge",
    "deferral": "Asks to move to a later run of a course",
    "certificate": "About a certificate: missing, wrong, or how to get one",
    "content": (
        "About what a course teaches: a mistake in the material, or a question "
        "for the course team"
    ),
    "accessibility": (
        "Cannot use something because of a disability, or asks for captions, "
        "transcripts or an accommodation"
    ),
    "idea": "Suggests a new feature or an improvement",
    "feedback": "Gives an opinion about the site or a course without asking for help",
    "b2b": (
        "About an organization: a company or school enrolling a group, or a bulk "
        "purchase"
    ),
    "other": "None of these",
}
# Pending CS: first matching rule wins, anything else goes to general triage.
OWNERSHIP_RULES = (
    (("bug", "refund", "deferral", "certificate"), "learner_support"),
    (("content",), "course_team"),
    (("accessibility",), "accessibility"),
    (("idea", "feedback"), "product"),
    (("b2b",), "sales_b2b_ops"),
)
GENERAL_TRIAGE = "general_triage"
LOW_PRIORITY_TYPES = frozenset({"idea", "feedback"})

# A union of one-option Literals, so each option goes out with its meaning.
TicketType = Union[
    tuple(
        Annotated[Literal[name], Field(description=meaning)]
        for name, meaning in TICKET_TYPES.items()
    )
]


class TicketClassification(BaseModel):
    """A learner's support request, with names, emails and long numbers removed."""

    type: TicketType = Field(description="What is the request about?")
    blocked: bool = Field(
        description=(
            "Is the learner unable to go on with their course or task at all "
            "until this is fixed?"
        )
    )
    due_within_48h: bool = Field(
        description=(
            "Does the learner mention a deadline or an exam that is today, "
            "tonight, tomorrow or within two days?"
        )
    )


_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
# Not from inside a number, and never an ISO date: a due date is what the model
# needs to see.
_PHONE = re.compile(r"(?<!\d)(?!\d{4}-\d{2}-\d{2}(?!\d))\+?\d[\d\s().-]{7,}\d")
_LONG_NUMBER = re.compile(r"\b\d{6,}\b")


def redact(text: str, *, name: str = "", username: str = "") -> str:
    """Strip what identifies the learner before text leaves for a model."""
    for pattern, label in ((_EMAIL, "[email]"), (_PHONE, "[phone]")):
        text = pattern.sub(label, text)
    text = _LONG_NUMBER.sub("[number]", text)
    known = [username, name, *name.split()]
    for value in sorted(
        {v for v in known if len(v) >= MIN_NAME_PART_LENGTH}, key=len, reverse=True
    ):
        # Whole words only, so "Bill" leaves "billed" and "ada" leaves "Canada".
        text = re.sub(
            rf"(?<!\w){re.escape(value)}(?!\w)", "[name]", text, flags=re.IGNORECASE
        )
    return text


def owner_for(classification: TicketClassification) -> str:
    """First matching rule wins."""
    for types, team in OWNERSHIP_RULES:
        if classification.type in types:
            return team
    return GENERAL_TRIAGE


def priority_for(classification: TicketClassification) -> str:
    """Impact and deadline only, never tone."""
    if classification.blocked or classification.due_within_48h:
        return "urgent"
    if classification.type in LOW_PRIORITY_TYPES:
        return "low"
    return "normal"


async def route_ticket(
    description: str, *, name: str = "", username: str = ""
) -> tuple[list[str], str | None]:
    """
    Return (tags, zendesk priority) for a ticket, or ([], None) when routing is off.

    Never raises: a slow, failing or unsure classifier yields only the
    unclassified tag, and the ticket is filed regardless.
    """
    if not settings.AI_TICKET_CLASSIFIER:
        return [], None
    threshold = settings.AI_TICKET_CLASSIFIER_MIN_CONFIDENCE
    today = timezone.now().date()
    try:
        use_case = ol_llm.UseCase(
            app=APP_NAME,
            name="support-ticket-routing",
            profile="request",
            model=settings.AI_TICKET_CLASSIFIER,
            timeout_seconds=POLICY_TIMEOUT_SECONDS,
            max_retries=1,
            max_backoff_seconds=0.5,
            policy_reason="the ticket files unclassified when this call fails",
        )
        async with asyncio.timeout(settings.AI_TICKET_CLASSIFIER_TIMEOUT):
            result = await ol_llm.complete(
                use_case,
                # The date lets "due on the 3rd" be judged against today. UTC,
                # so it can be a day off for the learner; fine for 48 hours.
                f"Today is {today:%A} {today.day} {today:%B %Y}.\n\n"
                f"{redact(description, name=name, username=username)}",
                output_type=TicketClassification,
                # A yes below this reads as no, so a guess never makes a ticket
                # urgent. Its own setting: it is a probability of yes, not a
                # top pick out of ten like the type's cutoff.
                model_settings={
                    "decision_boolean_threshold": (
                        settings.AI_TICKET_CLASSIFIER_YES_THRESHOLD
                    )
                },
            )
        classification = result.output
        # A chat model sends no probabilities, so it lands in the except too.
        probability = result.provider_details["probabilities"]["type"][
            classification.type
        ]
        unsure = probability < threshold
    except Exception as exc:  # noqa: BLE001
        # No exc_info: frame locals hold the learner's description.
        log.warning("Ticket classification failed (%s)", type(exc).__name__)
        return [UNCLASSIFIED_TAG], None
    if unsure:
        # Tells an unsure pick from a failure when tuning the cutoff.
        log.info(
            "Ticket classification unsure (%s at %.2f)",
            classification.type,
            probability,
        )
        return [UNCLASSIFIED_TAG], None
    return (
        [
            f"tim_type_{classification.type}",
            f"tim_team_{owner_for(classification)}",
        ],
        priority_for(classification),
    )
