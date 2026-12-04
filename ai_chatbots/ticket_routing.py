"""
Classify a support ticket and decide who owns it and how urgent it is.

Only classification is a model call. The types and the team that owns each are
edited in the admin, and start empty: until CS has entered them, routing is
off. The priority logic stays here, so tone can never set it. Nothing here may
stop a ticket from being filed: any failure comes back as the "unclassified"
tag.
"""

import asyncio
import calendar
import datetime
import logging
import re
from typing import Annotated, Literal, NamedTuple, Union

import ol_llm
from channels.db import database_sync_to_async
from django.conf import settings
from django.utils import timezone
from pydantic import BaseModel, Field, create_model

from ai_chatbots.constants import APP_NAME, EMAIL_IN_MESSAGE
from ai_chatbots.models import SupportTicketType

log = logging.getLogger(__name__)

UNCLASSIFIED_TAG = "tim_unclassified"
# Shorter fragments of a name ("Al", "Li") would redact ordinary words.
MIN_NAME_PART_LENGTH = 3
# Names that are also calendar words ("May", "June", "Jan") stay, or "due May 5"
# would lose the date the model is asked about.
CALENDAR_WORDS = frozenset(
    word.lower()
    for word in (
        *calendar.month_name,
        *calendar.month_abbr,
        *calendar.day_name,
        *calendar.day_abbr,
    )
    if word
)
# Fewer digits is a date (04.12.2026 has 8) or a short local number.
MIN_PHONE_DIGITS = 10
# A date's year outside these is more likely part of a phone number.
MIN_YEAR = 1900
MAX_YEAR = 2100


class Routing(NamedTuple):
    """What routing adds to a ticket. Off or unclassified is tags only."""

    tags: list[str]
    priority: str | None = None
    group_id: int | None = None
    # The type's option in the Zendesk Ticket Type dropdown.
    type_value: str | None = None
    # Zendesk's built-in Type field.
    zendesk_type: str | None = None

    def ticket_fields(self) -> dict:
        return {
            key: value
            for key, value in (
                ("priority", self.priority),
                ("group_id", self.group_id),
                ("type", self.zendesk_type),
            )
            if value
        }


TYPE_QUESTION = "What is the request about?"
BLOCKED_QUESTION = (
    "Is the learner unable to go on with their course or task at all until this "
    "is fixed?"
)
DUE_QUESTION = (
    "Does the learner mention a deadline or an exam that is today, tonight, "
    "tomorrow or within two days?"
)
STATE_DOC = (
    "A learner's support request, with names, emails, phone numbers and long "
    "numbers removed."
)


def _pick_one(options: dict[str, str]):
    """Build a union of one-option Literals, so each goes out with its meaning."""
    return Union[
        tuple(
            Annotated[Literal[key], Field(description=meaning)]
            for key, meaning in options.items()
        )
    ]


def _classification_model(types: dict[str, str]) -> type[BaseModel]:
    return create_model(
        "TicketClassification",
        __doc__=STATE_DOC,
        type=(_pick_one(types), Field(description=TYPE_QUESTION)),
        blocked=(bool, Field(description=BLOCKED_QUESTION)),
        due_within_48h=(bool, Field(description=DUE_QUESTION)),
    )


def load_ticket_types() -> dict[str, SupportTicketType] | None:
    """Return the active types by key, or None (routing off) with fewer than two."""
    types = {
        row.key: row
        for row in SupportTicketType.objects.filter(active=True).select_related("team")
    }
    if len(types) > 1:
        return types
    # Expected until CS fills in the admin: it starts empty.
    log.warning(
        "Ticket routing needs at least 2 active types in the admin; not routing"
    )
    return None


_PHONE = re.compile(r"(?<!\d)\+?\d[\d\s().-]{7,}\d")
# A date the phone pattern also matches, with or without a time after it.
_DATE = re.compile(r"\d{1,4}[./-]\d{1,2}[./-]\d{1,4}(?!\d)")
# More digit groups straight after a date-like start make it a phone number
# (06.12.34.56.78), unless they are a second date, as in a range.
_RUNS_ON = re.compile(r"[./-]\d")
_LONG_NUMBER = re.compile(r"\b\d{6,}\b")


def _is_calendar_date(text: str) -> bool:
    """Say whether the parts make a real date as y-m-d, d-m-y or m-d-y."""
    first, middle, last = re.split(r"[./-]", text)
    for year, month, day in (
        (first, middle, last),
        (last, middle, first),
        (last, first, middle),
    ):
        if len(year) not in (2, 4):
            continue
        full_year = int(year) + (2000 if len(year) == 2 else 0)  # noqa: PLR2004
        if not MIN_YEAR <= full_year <= MAX_YEAR:
            continue
        try:
            datetime.date(full_year, int(month), int(day))
        except ValueError:
            continue
        return True
    return False


def _date_at(text: str, pos: int = 0) -> re.Match | None:
    """Return a real date at pos, so a phone like 0120-12-3456 isn't one."""
    found = _DATE.match(text, pos)
    return found if found and _is_calendar_date(found[0]) else None


def _phone(match: re.Match) -> str:
    text = match[0]
    date = _date_at(text)
    rest = text[date.end() :] if date else ""
    if date and (not _RUNS_ON.match(rest) or _date_at(rest, 1)):
        # Keep the date, but a phone number can run on straight after it.
        return date[0] + _PHONE.sub(_phone, rest)
    if sum(c.isdigit() for c in text) < MIN_PHONE_DIGITS:
        return text
    return "[phone]"


def redact(text: str, *, name: str = "", username: str = "") -> str:
    """Strip what identifies the learner before text leaves for a model."""
    text = EMAIL_IN_MESSAGE.sub("[email]", text)
    text = _PHONE.sub(_phone, text)
    text = _LONG_NUMBER.sub("[number]", text)
    known = {
        value
        for value in (username, name, *name.split())
        if len(value) >= MIN_NAME_PART_LENGTH and value.lower() not in CALENDAR_WORDS
    }
    for value in sorted(known, key=len, reverse=True):
        # Whole words only, so "Bill" leaves "billed" and "ada" leaves "Canada".
        text = re.sub(
            rf"(?<!\w){re.escape(value)}(?!\w)", "[name]", text, flags=re.IGNORECASE
        )
    return text


def priority_for(*, low: bool, blocked: bool, due_within_48h: bool) -> str:
    """Impact and deadline only, never tone."""
    if blocked or due_within_48h:
        return "urgent"
    return "low" if low else "normal"


def _probability(result, question: str, pick: str):
    # A chat model sends no probabilities, so this raises for one.
    return result.provider_details["probabilities"][question][pick]


def _runner_up(result, pick: str) -> tuple[str, float]:
    """Return the second most likely type: near the pick, two meanings overlap."""
    others = {
        key: value
        for key, value in result.provider_details["probabilities"]["type"].items()
        if key != pick
    }
    if not others:
        return "-", 0.0
    key = max(others, key=others.get)
    return key, others[key]


async def route_ticket(
    description: str, *, name: str = "", username: str = "", thread_id: str = ""
) -> Routing:
    """
    Return what routing adds to a ticket: nothing when routing is off.

    Never raises: a slow, failing or unsure classifier yields only the
    unclassified tag (plus urgency, when the learner is blocked or due), and the
    ticket is filed regardless. Logs one line per ticket, with no learner text;
    thread_id is the ticket's external_id, and names the model call's trace
    (Opik).
    """
    if not settings.AI_TICKET_CLASSIFIER:
        return Routing(tags=[])
    thread = thread_id or "-"
    try:
        today = timezone.now().date()
        # The date lets "due on the 3rd" be judged against today. UTC, so it can
        # be a day off for the learner; fine for 48 hours.
        state = (
            f"Today is {today:%A} {today.day} {today:%B %Y}.\n\n"
            f"{redact(description, name=name, username=username)}"
        )
        # One budget for reading the admin's types and asking the model.
        async with asyncio.timeout(settings.AI_TICKET_CLASSIFIER_TIMEOUT):
            # Off the shared thread: a stuck read there would also hold up the
            # cache lookups filing does after this times out.
            types = await database_sync_to_async(
                load_ticket_types, thread_sensitive=False
            )()
            if types is None:
                return Routing(tags=[])
            result = await ol_llm.complete(
                ol_llm.UseCase(
                    app=APP_NAME,
                    name="support-ticket-routing",
                    profile="request",
                    model=settings.AI_TICKET_CLASSIFIER,
                    timeout_seconds=settings.AI_TICKET_CLASSIFIER_TIMEOUT,
                    max_retries=0,
                    policy_reason="the ticket files unclassified when this call fails",
                ),
                state,
                output_type=_classification_model(
                    {key: row.meaning for key, row in types.items()}
                ),
                # A yes below this reads as no, so a guess never makes a ticket
                # urgent. Its own setting: it is a probability of yes, not a
                # top pick among the types like the type's cutoff.
                model_settings={
                    "decision_boolean_threshold": (
                        settings.AI_TICKET_CLASSIFIER_YES_THRESHOLD
                    )
                },
                attribution=ol_llm.Attribution(thread_id=thread_id or None),
            )
        classification = result.output
        probability = _probability(result, "type", classification.type)
        runner_up, runner_up_p = _runner_up(result, classification.type)
        unsure = probability < settings.AI_TICKET_CLASSIFIER_MIN_CONFIDENCE
        picked = (
            f"type={classification.type} p={probability:.2f} "
            f"runner_up={runner_up} p={runner_up_p:.2f} "
            f"blocked={'yes' if classification.blocked else 'no'} "
            f"due={'yes' if classification.due_within_48h else 'no'}"
        )
    except Exception as exc:  # noqa: BLE001
        # No exc_info: frame locals hold the learner's description.
        log.warning(
            "Ticket classification failed thread=%s (%s)", thread, type(exc).__name__
        )
        return Routing(tags=[UNCLASSIFIED_TAG])
    urgent = classification.blocked or classification.due_within_48h
    if unsure:
        # Tells an unsure pick from a failure when tuning the cutoff.
        log.info("Ticket unrouted (unsure) thread=%s %s", thread, picked)
        # Blocked and due are asked on their own, so an unsure type keeps them.
        return Routing(tags=[UNCLASSIFIED_TAG], priority="urgent" if urgent else None)
    row = types[classification.type]
    team = row.team
    routing = Routing(
        tags=[f"tim_type_{row.key}", *([f"tim_team_{team.key}"] if team else [])],
        priority=priority_for(
            low=row.low_priority,
            blocked=classification.blocked,
            due_within_48h=classification.due_within_48h,
        ),
        group_id=(team.zendesk_group_id or None) if team else None,
        type_value=row.ticket_type_value or None,
        zendesk_type=row.zendesk_type or None,
    )
    log.info(
        "Ticket routed thread=%s %s team=%s priority=%s",
        thread,
        picked,
        team.key if team else "-",
        routing.priority,
    )
    return routing
