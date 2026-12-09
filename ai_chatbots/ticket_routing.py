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
from concurrent.futures import ThreadPoolExecutor
from typing import Annotated, Literal, NamedTuple, Union

import ol_llm
from channels.db import database_sync_to_async
from django.conf import settings
from django.utils import timezone
from pydantic import BaseModel, Field, create_model

from ai_chatbots.constants import (
    APP_NAME,
    EMAIL_IN_MESSAGE,
    TICKET_ROUTING_FEATURE_FLAG,
)
from ai_chatbots.models import SupportTicketType
from main.features import is_enabled

log = logging.getLogger(__name__)

UNCLASSIFIED_TAG = "tim_unclassified"
# Its own threads: a timeout stops waiting but not a stuck read, and on the
# shared default pool stuck reads would starve Zendesk's DNS lookups.
_READS = ThreadPoolExecutor(max_workers=2, thread_name_prefix="ticket-routing")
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
ZENDESK_TYPE_QUESTION = "What does the learner need from the support team?"
# Zendesk's built-in Type. No "problem": in Zendesk that is an issue agents open to
# link many learners' incidents to, which one learner's request can't be.
ZENDESK_TYPES = {
    "question": (
        "Information or how something works, with nothing broken and nothing for "
        "staff to change"
    ),
    "incident": (
        "Something is broken or not working for them, such as a page, video, "
        "sign-in, payment or certificate"
    ),
    "task": (
        "Staff to do something for them, such as a refund, an enrollment or "
        "deadline change, or correcting a record"
    ),
}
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
        zendesk_type=(
            _pick_one(ZENDESK_TYPES),
            Field(description=ZENDESK_TYPE_QUESTION),
        ),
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
    # Expected until CS fills in the admin, and logged on every ticket, so INFO.
    log.info("Ticket routing needs at least 2 active types in the admin; not routing")
    return None


_PHONE = re.compile(r"(?<!\d)\+?\d[\d\s().\-/\u2013]{7,}\d")
# Dates and times the phone pattern would otherwise swallow, as in
# "23:59 2026-12-05". One separator throughout a date.
_DATE = re.compile(r"(?<!\d)\d{1,4}([./ -])\d{1,2}\1\d{1,4}(?!\d)")
_TIME = re.compile(r"(?<!\d)(?:[01]?\d|2[0-3]):[0-5]\d(?!\d)")
_LONG_NUMBER = re.compile(r"(?<!\d)\d{6,}(?!\d)")


def _is_calendar_date(date: re.Match) -> bool:
    """Say whether the parts make a real date as y-m-d, d-m-y or m-d-y."""
    first, middle, last = date[0].split(date[1])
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


def _kept_spans(text: str) -> list[tuple[int, int]]:
    """Return where the times and real dates are, which phone redaction skips."""
    times = [found.span() for found in _TIME.finditer(text)]
    dates = [found for found in _DATE.finditer(text) if _is_calendar_date(found)]
    covered = {
        i for start, end in times + [d.span() for d in dates] for i in range(start, end)
    }

    def runs_on(sep: str, sep_at: int, digit_at: int) -> bool:
        # A date that carries on with its own separator into more digits is part
        # of a phone number (06.12.34.56.78), unless those are a time or a date.
        return (
            0 <= digit_at < len(text)
            and text[sep_at] == sep
            and text[digit_at].isdigit()
            and digit_at not in covered
        )

    kept = times + [
        date.span()
        for date in dates
        if not runs_on(date[1], date.end(), date.end() + 1)
        and not (
            date.start() > 1 and runs_on(date[1], date.start() - 1, date.start() - 2)
        )
    ]
    return sorted(kept)


def _phone(match: re.Match) -> str:
    if sum(c.isdigit() for c in match[0]) < MIN_PHONE_DIGITS:
        return match[0]
    return "[phone]"


def _redact_phones(text: str) -> str:
    parts, pos = [], 0
    for start, end in _kept_spans(text):
        if start < pos:
            continue
        parts += [_PHONE.sub(_phone, text[pos:start]), text[start:end]]
        pos = end
    parts.append(_PHONE.sub(_phone, text[pos:]))
    return "".join(parts)


def redact(text: str, *, name: str = "", username: str = "") -> str:
    """
    Strip what identifies the learner before text leaves for a model.

    Best effort: patterns miss some ways of writing a phone number or a name.
    """
    text = EMAIL_IN_MESSAGE.sub("[email]", text)
    text = _redact_phones(text)
    text = _LONG_NUMBER.sub("[number]", text)
    known = {
        value
        # Word parts too, so "Lovelace, Ada" and "Mary-Jane" are caught.
        for value in (username, name, *re.findall(r"\w+", name))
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


def _types_if_enabled() -> dict[str, SupportTicketType] | None:
    """Return the admin's types, or None while the flag is off."""
    # The flag can call PostHog, so it shares the read's thread and time budget.
    if not is_enabled(TICKET_ROUTING_FEATURE_FLAG, default=False):
        return None
    return load_ticket_types()


async def route_ticket(
    description: str,
    *,
    name: str = "",
    username: str = "",
    thread_id: str = "",
    verified: bool = True,
) -> Routing:
    """
    Return what routing adds to a ticket: nothing when routing is off.

    Never raises: a slow, failing or unsure classifier yields only the
    unclassified tag (plus urgency, when the learner is blocked or due, and the
    Zendesk Type, when the model is sure of it), and the
    ticket is filed regardless. Logs one line per ticket, with no learner text;
    thread_id is the ticket's external_id, and names the model call's trace
    (Opik). An unverified requester's ticket is never urgent: anyone can claim
    a deadline without signing in.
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
            types = await database_sync_to_async(
                _types_if_enabled, thread_sensitive=False, executor=_READS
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
        zendesk_p = _probability(result, "zendesk_type", classification.zendesk_type)
        # Its own question, so an unsure type can still set it, and the other way.
        zendesk_type = (
            classification.zendesk_type
            if zendesk_p >= settings.AI_TICKET_CLASSIFIER_MIN_CONFIDENCE
            else None
        )
        picked = (
            f"type={classification.type} p={probability:.2f} "
            f"runner_up={runner_up} p={runner_up_p:.2f} "
            f"zendesk_type={classification.zendesk_type} p={zendesk_p:.2f} "
            f"blocked={'yes' if classification.blocked else 'no'} "
            f"due={'yes' if classification.due_within_48h else 'no'}"
        )
    except Exception as exc:  # noqa: BLE001
        # No exc_info: frame locals hold the learner's description.
        log.warning(
            "Ticket classification failed thread=%s (%s)", thread, type(exc).__name__
        )
        return Routing(tags=[UNCLASSIFIED_TAG])
    blocked = classification.blocked and verified
    due = classification.due_within_48h and verified
    urgent = blocked or due
    if unsure:
        # Tells an unsure pick from a failure when tuning the cutoff.
        log.info("Ticket unrouted (unsure) thread=%s %s", thread, picked)
        # Blocked and due are asked on their own, so an unsure type keeps them.
        return Routing(
            tags=[UNCLASSIFIED_TAG],
            priority="urgent" if urgent else None,
            zendesk_type=zendesk_type,
        )
    row = types[classification.type]
    team = row.team
    routing = Routing(
        tags=[f"tim_type_{row.key}", *([f"tim_team_{team.key}"] if team else [])],
        priority=priority_for(
            low=row.low_priority,
            blocked=blocked,
            due_within_48h=due,
        ),
        group_id=(team.zendesk_group_id or None) if team else None,
        type_value=row.ticket_type_value or None,
        # An admin-set Type overrides the model's.
        zendesk_type=row.zendesk_type or zendesk_type,
    )
    log.info(
        "Ticket routed thread=%s %s team=%s priority=%s",
        thread,
        picked,
        team.key if team else "-",
        routing.priority,
    )
    return routing
