"""
Classify a support ticket and decide its Zendesk group and how urgent it is.

Only classification is a model call. The types and the group each goes to are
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
from typing import Annotated, Any, Literal, NamedTuple, Union

import ol_llm
from channels.db import database_sync_to_async
from django.conf import settings
from django.utils import timezone
from pydantic import BaseModel, Field, create_model

from ai_chatbots.constants import (
    APP_NAME,
    EMAIL_IN_MESSAGE,
    SUPPORT_TICKET_DETAILS_FEATURE_FLAG,
    TICKET_ROUTING_FEATURE_FLAG,
)
from ai_chatbots.models import SupportTicketType
from ai_chatbots.ticket_details import (
    DETAILS,
    DetailsReading,
    detail_given,
    details_for,
    given_probability,
    page_course,
)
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
    """
    What routing adds to a ticket. Off or failed is tags only; unsure adds
    urgency and the Zendesk Type.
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
BLOCKED_QUESTION = (
    "Is the learner unable to go on with their course or task at all until this "
    "is fixed?"
)
DUE_QUESTION = (
    "Does the learner mention a deadline or an exam that is today, tonight, "
    "tomorrow or within two days?"
)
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


def _pick_one(options: dict[str, str]):
    """Build a union of one-option Literals, so each goes out with its meaning."""
    return Union[
        tuple(
            Annotated[Literal[key], Field(description=meaning)]
            for key, meaning in options.items()
        )
    ]


def _classification_model(
    types: dict[str, str], details: tuple[str, ...] = ()
) -> type[BaseModel]:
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
        **{
            key: (
                _pick_one(DETAILS[key].options),
                Field(description=DETAILS[key].question),
            )
            for key in details
        },
    )


def _details_missing(
    result,
    required: tuple[str, ...],
    *,
    page_url: str,
    confirmed_course: str,
    course_declined: bool,
) -> list[str]:
    """
    Return the required details the ticket lacks. Unknown counts as missing.
    A course page counts as the course unless the learner said it isn't.
    """
    page = "" if course_declined else page_course(page_url)
    return [
        key
        for key in required
        if not (key == "course" and (confirmed_course or page))
        and not detail_given(result, key)
    ]


def _details_log(result, details: tuple[str, ...], missing: list[str] | None) -> str:
    if missing is None:
        return ""
    state = f"missing:{','.join(missing)}" if missing else "complete"
    probabilities = []
    for key in details:
        probability = given_probability(result, key)
        probabilities.append(
            f"{key}_p={'-' if probability is None else f'{probability:.2f}'}"
        )
    return " ".join([f" details={state}", *probabilities])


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


def _types_if_enabled(*flags: str) -> dict[str, SupportTicketType] | None:
    """Return the admin's types, or None while routing or any of flags is off."""
    # The flag can call PostHog, so it shares the read's thread and time budget.
    for flag in (TICKET_ROUTING_FEATURE_FLAG, *flags):
        if not is_enabled(flag, default=False):
            return None
    return load_ticket_types()


class _Classified(NamedTuple):
    types: dict[str, SupportTicketType]
    # Each type's required details, and the union the call asked about.
    needs: dict[str, tuple[str, ...]]
    details: tuple[str, ...]
    result: Any


async def _classify(  # noqa: PLR0913
    description: str,
    *,
    name: str,
    username: str,
    thread_id: str,
    use_case: str,
    policy_reason: str,
    flags: tuple[str, ...] = (),
    only_with_details: bool = False,
) -> _Classified | None:
    """
    Ask the decision model about a redacted description. None when routing is
    off, or when only_with_details and no type needs any. Raises on failure.
    """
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
        )(*flags)
        if types is None:
            return None
        needs = {key: details_for(row) for key, row in types.items()}
        # The type isn't known before the call, so it asks every detail any
        # active type needs.
        details = tuple(
            key for key in DETAILS if any(key in keys for keys in needs.values())
        )
        if only_with_details and not details:
            return None
        result = await ol_llm.complete(
            ol_llm.UseCase(
                app=APP_NAME,
                name=use_case,
                profile="request",
                model=settings.AI_TICKET_CLASSIFIER,
                timeout_seconds=settings.AI_TICKET_CLASSIFIER_TIMEOUT,
                max_retries=0,
                policy_reason=policy_reason,
            ),
            state,
            output_type=_classification_model(
                {key: row.meaning for key, row in types.items()}, details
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
    return _Classified(types, needs, details, result)


async def read_details(
    description: str,
    *,
    name: str = "",
    username: str = "",
    thread_id: str = "",
) -> DetailsReading | None:
    """
    Read which of its type's details the request lacks, so the bot can ask.

    None means ask nothing: the flag or routing is off, the call failed or
    timed out, the type is unsure, or the type needs no details. Never raises.
    Logs one line, with no learner text.
    """
    if not settings.AI_TICKET_CLASSIFIER:
        return None
    thread = thread_id or "-"
    try:
        classified = await _classify(
            description,
            name=name,
            username=username,
            thread_id=thread_id,
            use_case="support-ticket-details",
            policy_reason="the bot asks nothing when this call fails",
            flags=(SUPPORT_TICKET_DETAILS_FEATURE_FLAG,),
            only_with_details=True,
        )
        if classified is None:
            return None
        result = classified.result
        type_key = result.output.type
        probability = _probability(result, "type", type_key)
    except Exception as exc:  # noqa: BLE001
        # No exc_info: frame locals hold the learner's description.
        log.warning(
            "Ticket details read failed thread=%s (%s)", thread, type(exc).__name__
        )
        return None
    required = classified.needs.get(type_key, ())
    if probability < settings.AI_TICKET_CLASSIFIER_MIN_CONFIDENCE or not required:
        log.info(
            "Ticket details read thread=%s type=%s p=%.2f missing=-",
            thread,
            type_key,
            probability,
        )
        return None
    missing = tuple(key for key in required if not detail_given(result, key))
    log.info(
        "Ticket details read thread=%s type=%s p=%.2f missing=%s",
        thread,
        type_key,
        probability,
        ",".join(missing) or "-",
    )
    return DetailsReading(type_key, missing, _course_reading(result))


def _course_reading(result) -> str | None:
    try:
        options = result.provider_details["probabilities"]["course"]
        pick = max(options, key=options.get)
        sure = options[pick] >= settings.AI_TICKET_CLASSIFIER_MIN_CONFIDENCE
    except (AttributeError, KeyError, TypeError, ValueError):
        return None
    return pick if sure else None


async def route_ticket(  # noqa: PLR0913
    description: str,
    *,
    name: str = "",
    username: str = "",
    thread_id: str = "",
    page_url: str = "",
    confirmed_course: str = "",
    course_declined: bool = False,
) -> Routing:
    """
    Return what routing adds to a ticket: nothing when routing is off.

    Never raises: a slow or failing classifier yields only the unclassified tag,
    and an unsure one the tag plus urgency (when the learner is blocked or due)
    and the Zendesk Type. The ticket is filed regardless. Logs one line per ticket,
    with no learner text; thread_id is the ticket's external_id, and names the
    model call's trace (Opik). Signed in or not, urgency is the same: learners
    don't have to sign in to ask for help.

    A type with required details only gets its group once the ticket has them
    all; otherwise it is tagged with what's missing and left to Zendesk.
    """
    if not settings.AI_TICKET_CLASSIFIER:
        return Routing(tags=[])
    thread = thread_id or "-"
    try:
        classified = await _classify(
            description,
            name=name,
            username=username,
            thread_id=thread_id,
            use_case="support-ticket-routing",
            policy_reason="the ticket files unclassified when this call fails",
        )
        if classified is None:
            return Routing(tags=[])
        types, needs, details, result = classified
        classification = result.output
        probability = _probability(result, "type", classification.type)
        runner_up, runner_up_p = _runner_up(result, classification.type)
        unsure = probability < settings.AI_TICKET_CLASSIFIER_MIN_CONFIDENCE
        zendesk_type = classification.zendesk_type
        zendesk_p = _probability(result, "zendesk_type", zendesk_type)
        picked = (
            f"type={classification.type} p={probability:.2f} "
            f"runner_up={runner_up} p={runner_up_p:.2f} "
            f"zendesk_type={zendesk_type} p={zendesk_p:.2f} "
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
        return Routing(
            tags=[UNCLASSIFIED_TAG],
            priority="urgent" if urgent else None,
            zendesk_type=zendesk_type,
        )
    row = types[classification.type]
    required = needs[row.key]
    missing = (
        _details_missing(
            result,
            required,
            page_url=page_url,
            confirmed_course=confirmed_course,
            course_declined=course_declined,
        )
        if required
        else None
    )
    details_tags = (
        []
        if missing is None
        else [f"tim_details_missing_{key}" for key in missing]
        or ["tim_details_complete"]
    )
    # An incomplete ticket goes to no group, and carries no group tag a
    # Zendesk trigger could route on.
    group = None if missing else row.group
    routing = Routing(
        tags=[
            f"tim_type_{row.key}",
            *([f"tim_group_{group.key}"] if group else []),
            *details_tags,
        ],
        # Impact and deadline only, never tone.
        priority="urgent" if urgent else "normal",
        group_id=(group.zendesk_group_id or None) if group else None,
        type_value=row.ticket_type_value or None,
        zendesk_type=zendesk_type,
    )
    log.info(
        "Ticket routed thread=%s %s group=%s priority=%s%s",
        thread,
        picked,
        group.key if group else "-",
        routing.priority,
        _details_log(result, details, missing),
    )
    return routing
