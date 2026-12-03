"""
Classify a support ticket and decide who owns it and how urgent it is.

Only classification is a model call. The types, subtypes, teams and ownership
rules are edited in the admin, and start empty: until CS has entered them,
routing is off. The priority logic stays here, so tone can never set it.
Nothing here may stop a ticket from being filed: any failure comes back as the
"unclassified" tag.
"""

import asyncio
import logging
import re
from typing import Annotated, Literal, NamedTuple, Union

import ol_llm
from channels.db import database_sync_to_async
from django.conf import settings
from django.utils import timezone
from pydantic import BaseModel, Field, create_model

from ai_chatbots.constants import (
    APP_NAME,
    TICKET_ROUTING_CACHE_KEY,
    TICKET_ROUTING_MAX_OPTIONS,
)
from ai_chatbots.models import (
    SupportRoutingRule,
    SupportTeam,
    SupportTicketSubtype,
    SupportTicketType,
)
from ai_chatbots.utils import get_django_cache

log = logging.getLogger(__name__)

UNCLASSIFIED_TAG = "tim_unclassified"
# Shorter fragments of a name ("Al", "Li") would redact ordinary words.
MIN_NAME_PART_LENGTH = 3
# Bounds one attempt; AI_TICKET_CLASSIFIER_TIMEOUT bounds the call, retries included.
POLICY_TIMEOUT_SECONDS = 3
# Saves clear it; this only bounds how stale a cache that missed a clear can get.
CONFIG_CACHE_SECONDS = 300
PRIORITIES = ("low", "normal", "high", "urgent")


class Rule(NamedTuple):
    type: str | None
    subtype: str | None
    team: str
    min_priority: str = ""


class RoutingConfig(NamedTuple):
    types: dict[str, str]
    subtypes: dict[str, dict[str, str]]
    rules: tuple[Rule, ...]
    groups: dict[str, int]
    # Each type's option in the Zendesk Ticket Type dropdown; a type left out
    # leaves the field unset.
    type_values: dict[str, str]
    low_priority: frozenset[str] = frozenset()
    # Each type's Zendesk built-in Type (question, incident...); left out = unset.
    zendesk_types: dict[str, str] = {}


class Routing(NamedTuple):
    """What routing adds to a ticket. Off or unclassified is tags only."""

    tags: list[str]
    priority: str | None = None
    group_id: int | None = None
    type: str | None = None
    type_value: str | None = None
    subtype: str | None = None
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
SUBTYPE_QUESTION = "Which of these best describes the request?"
BLOCKED_QUESTION = (
    "Is the learner unable to go on with their course or task at all until this "
    "is fixed?"
)
DUE_QUESTION = (
    "Does the learner mention a deadline or an exam that is today, tonight, "
    "tomorrow or within two days?"
)
STATE_DOC = "A learner's support request, with names, emails and long numbers removed."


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


def _subtype_model(subtypes: dict[str, str]) -> type[BaseModel]:
    return create_model(
        "TicketSubtype",
        __doc__=STATE_DOC,
        subtype=(_pick_one(subtypes), Field(description=SUBTYPE_QUESTION)),
    )


def _config_from_rows() -> RoutingConfig:
    active_types = list(SupportTicketType.objects.filter(active=True))
    types = {row.key: row.meaning for row in active_types}
    type_values = {
        row.key: row.zendesk_value for row in active_types if row.zendesk_value
    }
    subtypes: dict[str, dict[str, str]] = {}
    for row in SupportTicketSubtype.objects.filter(
        active=True, type__active=True
    ).select_related("type"):
        subtypes.setdefault(row.type.key, {})[row.key] = row.meaning
    # A pick-one needs two options, so a lone subtype is never asked.
    subtypes = {key: options for key, options in subtypes.items() if len(options) > 1}
    rules = tuple(
        Rule(
            rule.type.key if rule.type else None,
            rule.subtype.key if rule.subtype else None,
            rule.team.key,
            rule.min_priority,
        )
        for rule in SupportRoutingRule.objects.select_related("type", "subtype", "team")
        if (rule.type is None or rule.type.active)
        and (rule.subtype is None or rule.subtype.active)
    )
    groups = {team.key: team.zendesk_group_id for team in SupportTeam.objects.all()}
    low_priority = frozenset(row.key for row in active_types if row.low_priority)
    zendesk_types = {
        row.key: row.zendesk_ticket_type
        for row in active_types
        if row.zendesk_ticket_type
    }
    return RoutingConfig(
        types, subtypes, rules, groups, type_values, low_priority, zendesk_types
    )


def _usable(config: RoutingConfig) -> bool:
    return 1 < len(config.types) <= TICKET_ROUTING_MAX_OPTIONS and all(
        len(options) <= TICKET_ROUTING_MAX_OPTIONS
        for options in config.subtypes.values()
    )


def load_routing_config() -> RoutingConfig | None:
    """Return the admin's configuration, or None (routing off) if it is unusable."""
    try:
        cache = get_django_cache()
        config = cache.get(TICKET_ROUTING_CACHE_KEY)
        if config is None:
            config = _config_from_rows()
            cache.set(TICKET_ROUTING_CACHE_KEY, config, CONFIG_CACHE_SECONDS)
    except Exception as exc:  # noqa: BLE001
        log.warning("Ticket routing config unreadable (%s)", type(exc).__name__)
        return None
    if _usable(config):
        return config
    # Expected until CS fills in the admin: it starts empty.
    log.warning("Ticket routing needs 2 to 10 active types in the admin; not routing")
    return None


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


def team_for(config: RoutingConfig, kind: str, subtype: str | None) -> Rule | None:
    """First matching rule wins; with none, no team and Zendesk keeps the ticket."""
    for rule in config.rules:
        if rule.type in (None, kind) and rule.subtype in (None, subtype):
            return rule
    return None


def priority_for(
    *, low: bool, blocked: bool, due_within_48h: bool, min_priority: str = ""
) -> str:
    """Impact and deadline only, never tone. A rule's minimum can only raise it."""
    if blocked or due_within_48h:
        priority = "urgent"
    elif low:
        priority = "low"
    else:
        priority = "normal"
    if min_priority in PRIORITIES:
        return max(priority, min_priority, key=PRIORITIES.index)
    return priority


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


async def _ask_subtype(  # noqa: PLR0913
    use_case, state, subtypes: dict[str, str], deadline: float, attribution, thread
):
    """Return the picked type's subtype, or None if the model is unsure or fails."""
    try:
        async with asyncio.timeout_at(deadline):
            result = await ol_llm.complete(
                use_case,
                state,
                output_type=_subtype_model(subtypes),
                attribution=attribution,
            )
        pick = result.output.subtype
        probability = _probability(result, "subtype", pick)
        if probability >= settings.AI_TICKET_CLASSIFIER_MIN_CONFIDENCE:
            return pick
        log.info(
            "Ticket subtype unsure thread=%s (%s at %.2f)", thread, pick, probability
        )
    except Exception as exc:  # noqa: BLE001
        # No exc_info: frame locals hold the learner's description.
        log.warning("Ticket subtype failed thread=%s (%s)", thread, type(exc).__name__)
    return None


async def route_ticket(
    description: str, *, name: str = "", username: str = "", thread_id: str = ""
) -> Routing:
    """
    Return what routing adds to a ticket: nothing when routing is off.

    Never raises: a slow, failing or unsure classifier yields only the
    unclassified tag, and the ticket is filed regardless. Logs one line per
    ticket, with no learner text; thread_id is the ticket's external_id, and
    names the model calls' trace (Opik).
    """
    if not settings.AI_TICKET_CLASSIFIER:
        return Routing(tags=[])
    thread = thread_id or "-"
    attribution = ol_llm.Attribution(thread_id=thread_id or None)
    threshold = settings.AI_TICKET_CLASSIFIER_MIN_CONFIDENCE
    today = timezone.now().date()
    # The date lets "due on the 3rd" be judged against today. UTC, so it can be a
    # day off for the learner; fine for 48 hours.
    state = (
        f"Today is {today:%A} {today.day} {today:%B %Y}.\n\n"
        f"{redact(description, name=name, username=username)}"
    )
    # One budget for both questions, so a subtype never pushes filing past it.
    deadline = asyncio.get_running_loop().time() + settings.AI_TICKET_CLASSIFIER_TIMEOUT
    try:
        async with asyncio.timeout_at(deadline):
            config = await database_sync_to_async(load_routing_config)()
        if config is None:
            return Routing(tags=[])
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
        async with asyncio.timeout_at(deadline):
            result = await ol_llm.complete(
                use_case,
                state,
                output_type=_classification_model(config.types),
                # A yes below this reads as no, so a guess never makes a ticket
                # urgent. Its own setting: it is a probability of yes, not a
                # top pick out of ten like the type's cutoff.
                model_settings={
                    "decision_boolean_threshold": (
                        settings.AI_TICKET_CLASSIFIER_YES_THRESHOLD
                    )
                },
                attribution=attribution,
            )
        classification = result.output
        probability = _probability(result, "type", classification.type)
        runner_up, runner_up_p = _runner_up(result, classification.type)
        unsure = probability < threshold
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
    if unsure:
        # Tells an unsure pick from a failure when tuning the cutoff.
        log.info("Ticket unrouted (unsure) thread=%s %s", thread, picked)
        return Routing(tags=[UNCLASSIFIED_TAG])
    # A second, small question rather than one flat list of every subtype, which
    # would outgrow the model's option and token limits.
    subtypes = config.subtypes.get(classification.type)
    subtype = (
        await _ask_subtype(use_case, state, subtypes, deadline, attribution, thread)
        if subtypes
        else None
    )
    rule = team_for(config, classification.type, subtype)
    routing = Routing(
        tags=[
            f"tim_type_{classification.type}",
            *([f"tim_subtype_{subtype}"] if subtype else []),
            *([f"tim_team_{rule.team}"] if rule else []),
        ],
        priority=priority_for(
            low=classification.type in config.low_priority,
            blocked=classification.blocked,
            due_within_48h=classification.due_within_48h,
            min_priority=rule.min_priority if rule else "",
        ),
        group_id=(config.groups.get(rule.team) or None) if rule else None,
        type=classification.type,
        type_value=config.type_values.get(classification.type),
        subtype=subtype,
        zendesk_type=config.zendesk_types.get(classification.type),
    )
    log.info(
        "Ticket routed thread=%s %s subtype=%s team=%s priority=%s",
        thread,
        picked,
        subtype or "-",
        rule.team if rule else "-",
        routing.priority,
    )
    return routing
