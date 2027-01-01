"""
Classify a support ticket and decide its Zendesk group and priority.

One model call classifies the ticket and scores its priority. The types and the
group each goes to are edited in the admin, and start empty: until CS has
entered them, routing is off. The model is told to judge priority by the impact
on the learner and the cost of waiting, not tone. Nothing here may stop a ticket
from being filed: any failure comes back as the "unclassified" tag.
"""

import asyncio
import calendar
import datetime
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Annotated, Literal, NamedTuple, Union
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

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
LOW_CONFIDENCE_TAG = "tim_low_confidence"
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
    """
    What routing adds to a ticket. Off or failed is tags only; unsure adds
    priority and the Zendesk Type.
    """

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
PRIORITY_QUESTION = (
    "How should this ticket be prioritized, given its impact on the learner and "
    "the cost of waiting? Tone, frustration or the word 'urgent' don't count on "
    "their own."
)
# Zendesk's priorities, lowest first. Asked as levels to score along, which beat
# a pick-one in the eval runs; each level says what the situation looks like,
# since "significant" or "limited" alone didn't tell the model enough.
PRIORITIES = {
    "low": "Only needs an answer or is feedback: nothing to fix or change.",
    "normal": (
        "Needs support, but the learner can carry on or wait: a problem with a "
        "workaround, help finding or using something in a course, or a request such "
        "as a name change, extension or refund."
    ),
    "high": (
        "The learner has lost something they earned or paid for, or a problem blocks "
        "part of their progress. For example a double charge, a missing grade or "
        "certificate."
    ),
    "urgent": (
        "Needs action right away to avoid serious harm: the learner is fully stuck, "
        "or about to miss a deadline, exam or start date. A deadline that already "
        "passed isn't urgent on its own."
    ),
}
# At or above this probability a ticket is urgent, even when its less urgent
# levels pull the score down to high.
URGENT_PROBABILITY = 0.6
ZENDESK_TYPE_QUESTION = "What does the learner need from the support team?"
# Zendesk's built-in Type. The model's top pick is used as is.
ZENDESK_TYPES = {
    "question": (
        "An answer: whether something is allowed or possible, or how or when "
        "something works, even if staff might act on it later, such as 'Can I get "
        "a refund?' or 'How do I delete my account?'"
    ),
    "incident": (
        "Something is broken or not working for them, such as a page, video, "
        "sign-in, payment or certificate"
    ),
    "problem": (
        "Something broken for many learners at once, not only them, such as the "
        "whole site, sign-in or a course being down"
    ),
    "task": (
        "Staff to do something they ask for outright, such as 'Please refund my "
        "order', 'Defer me to the next run' or 'Fix the name on my certificate'"
    ),
}
STATE_DOC = (
    "A learner's support request, with names, emails, phone numbers and long "
    "numbers removed."
)


def _pick_one(options: dict):
    """
    Build a union of one-option Literals, so each goes out with its meaning.
    Whole numbers from 0 go out as levels to score along instead.
    """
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
        priority=(
            _pick_one(dict(enumerate(PRIORITIES.values()))),
            Field(description=PRIORITY_QUESTION),
        ),
    )


def load_ticket_types() -> dict[str, SupportTicketType] | None:
    """Return the active types by key, or None (routing off) with fewer than two."""
    types = {
        row.key: row
        for row in SupportTicketType.objects.filter(active=True).select_related("group")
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


def _today(time_zone: str) -> datetime.date:
    """Return today in the learner's time zone, or in UTC without a known one."""
    try:
        zone = ZoneInfo(time_zone)
    except (ZoneInfoNotFoundError, ValueError, OSError):
        zone = datetime.UTC
    return timezone.now().astimezone(zone).date()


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
    time_zone: str = "",
) -> Routing:
    """
    Return what routing adds to a ticket: nothing when routing is off.

    Never raises: a slow or failing classifier yields only the unclassified tag,
    and an unsure one the tag plus priority and the Zendesk Type. A routed pick
    below AI_TICKET_CLASSIFIER_LOW_CONFIDENCE also gets the low-confidence tag.
    The ticket is filed regardless. Logs one line per ticket, with no learner
    text; thread_id is the ticket's external_id, and names the model call's trace
    (Opik). Signed in or not, priority is the same: learners don't have to sign in
    to ask for help.
    """
    if not settings.AI_TICKET_CLASSIFIER:
        return Routing(tags=[])
    thread = thread_id or "-"
    try:
        # The learner's own date, so "due today" late in their evening isn't
        # read as already passed.
        today = _today(time_zone)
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
                attribution=ol_llm.Attribution(thread_id=thread_id or None),
            )
        classification = result.output
        probability = _probability(result, "type", classification.type)
        runner_up, runner_up_p = _runner_up(result, classification.type)
        unsure = probability < settings.AI_TICKET_CLASSIFIER_MIN_CONFIDENCE
        zendesk_type = classification.zendesk_type
        zendesk_p = _probability(result, "zendesk_type", zendesk_type)
        levels = list(PRIORITIES)
        priority = levels[classification.priority]
        urgent_p = _probability(result, "priority", str(levels.index("urgent")))
        if urgent_p >= URGENT_PROBABILITY:
            priority = "urgent"
        # Otherwise the level is this score rounded. Near a half, the model was
        # split between levels, not always neighbouring ones.
        score = result.provider_details["scores"]["priority"]
        picked = (
            f"type={classification.type} p={probability:.2f} "
            f"runner_up={runner_up} p={runner_up_p:.2f} "
            f"zendesk_type={zendesk_type} p={zendesk_p:.2f} "
            f"priority={priority} score={score:.2f}"
        )
    except Exception as exc:  # noqa: BLE001
        # No exc_info: frame locals hold the learner's description.
        log.warning(
            "Ticket classification failed thread=%s (%s)", thread, type(exc).__name__
        )
        return Routing(tags=[UNCLASSIFIED_TAG])
    if unsure:
        # Tells an unsure pick from a failure when tuning the cutoff.
        log.info("Ticket unrouted (unsure) thread=%s %s", thread, picked)
        return Routing(
            tags=[UNCLASSIFIED_TAG], priority=priority, zendesk_type=zendesk_type
        )
    row = types[classification.type]
    group = row.group
    routing = Routing(
        tags=[
            f"tim_type_{row.key}",
            *([f"tim_group_{group.key}"] if group else []),
            *(
                [LOW_CONFIDENCE_TAG]
                if probability < settings.AI_TICKET_CLASSIFIER_LOW_CONFIDENCE
                else []
            ),
        ],
        priority=priority,
        group_id=(group.zendesk_group_id or None) if group else None,
        type_value=row.ticket_type_value or None,
        zendesk_type=zendesk_type,
    )
    log.info(
        "Ticket routed thread=%s %s group=%s",
        thread,
        picked,
        group.key if group else "-",
    )
    return routing
