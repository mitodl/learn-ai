"""Tests for ticket classification, ownership and priority."""

import asyncio
import logging
import time
from types import SimpleNamespace

import ol_llm
import pytest
from channels.db import database_sync_to_async
from django.core.cache import caches

from ai_chatbots.models import (
    SupportRoutingRule,
    SupportTicketSubtype,
    SupportTicketType,
)
from ai_chatbots.ticket_routing import (
    UNCLASSIFIED_TAG,
    Routing,
    RoutingConfig,
    Rule,
    load_routing_config,
    priority_for,
    redact,
    route_ticket,
    team_for,
)

pytestmark = pytest.mark.django_db

DECISION_MODEL = "azure-decision:Decision-1.1"
# Named the Zendesk way: types after Ticket Type options, teams after groups.
CONFIG = RoutingConfig(
    types={
        "technical_issue": "Something on the site or in a course does not work",
        "refund": "Asks for money back, or about a payment or a charge",
        "learner_feedback": "Gives an opinion without asking for help",
    },
    subtypes={},
    rules=(
        Rule("technical_issue", None, "mit_learn"),
        Rule("refund", None, "mit_learn", "high"),
    ),
    groups={"mit_learn": 123},
    type_values={"technical_issue": "technical_issue", "refund": "refund"},
    low_priority=frozenset({"learner_feedback"}),
    zendesk_types={"technical_issue": "incident"},
)


def _ticket(kind="technical_issue", *, blocked=False, due=False):
    return SimpleNamespace(type=kind, blocked=blocked, due_within_48h=due)


def test_redact_removes_the_learners_identifiers():
    text = (
        "I'm Ada Lovelace (ada_l), mail ada@example.edu or call +1 (617) 555-0142. "
        "Order 48291037 never arrived."
    )
    out = redact(text, name="Ada Lovelace", username="ada_l")
    for leaked in ("Ada", "ada_l", "ada@example.edu", "555-0142", "48291037"):
        assert leaked not in out
    assert "never arrived" in out


def test_redact_keeps_course_ids_and_short_numbers():
    text = "Week 3 of 18.01x is missing, I scored 87 out of 100."
    assert redact(text) == text


@pytest.mark.parametrize(
    ("text", "name", "username"),
    [
        ("I was billed twice", "Bill Hayes", ""),
        ("I moved to Canada last year", "", "ada"),
    ],
)
def test_redact_only_removes_whole_names(text, name, username):
    assert redact(text, name=name, username=username) == text


def test_redact_keeps_dates():
    text = "My exam closes on 2026-12-03 at noon."
    assert redact(text) == text


def test_the_first_matching_rule_owns_the_ticket():
    assert team_for(CONFIG, "refund", None) == Rule("refund", None, "mit_learn", "high")


def test_no_matching_rule_means_no_team():
    assert team_for(CONFIG, "learner_feedback", None) is None


@pytest.mark.parametrize(
    ("low", "blocked", "due", "min_priority", "expected"),
    [
        (False, True, False, "", "urgent"),
        (False, False, True, "", "urgent"),
        (False, False, False, "", "normal"),
        (True, False, False, "", "low"),
        (True, True, False, "", "urgent"),
        (True, False, False, "high", "high"),
        (False, True, False, "normal", "urgent"),
    ],
)
def test_priority_follows_impact_and_deadline(
    low, blocked, due, min_priority, expected
):
    assert (
        priority_for(
            low=low, blocked=blocked, due_within_48h=due, min_priority=min_priority
        )
        == expected
    )


@pytest.fixture
def classifier_on(settings):
    settings.AI_TICKET_CLASSIFIER = DECISION_MODEL
    settings.AI_TICKET_CLASSIFIER_MIN_CONFIDENCE = 0.8
    settings.AI_TICKET_CLASSIFIER_YES_THRESHOLD = 0.6


@pytest.fixture
def configured(mocker):
    """Stand in for the admin's rows, for tests that aren't about reading them."""
    mocker.patch("ai_chatbots.ticket_routing.load_routing_config", return_value=CONFIG)


def _classifies_as(mocker, classification, *, probability=0.95, error=None):
    """
    Answer every classification with one result. A None probability is a
    response that carries no probabilities, as a chat model's does.
    """
    result = SimpleNamespace(
        output=classification,
        provider_details=None
        if probability is None
        else {"probabilities": {"type": {classification.type: probability}}},
    )
    return mocker.patch.object(
        ol_llm,
        "complete",
        mocker.AsyncMock(side_effect=error)
        if error
        else mocker.AsyncMock(return_value=result),
    )


async def test_route_ticket_does_nothing_when_off(settings, mocker):
    settings.AI_TICKET_CLASSIFIER = ""
    complete = _classifies_as(mocker, _ticket())
    assert await route_ticket("My video won't play") == Routing(tags=[])
    complete.assert_not_awaited()


@pytest.mark.usefixtures("classifier_on", "configured")
async def test_route_ticket_tags_and_prioritises(mocker):
    _classifies_as(mocker, _ticket("technical_issue", blocked=True))
    routed = await route_ticket("My video won't play")
    assert routed == Routing(
        tags=["tim_type_technical_issue", "tim_team_mit_learn"],
        priority="urgent",
        group_id=123,
        type="technical_issue",
        type_value="technical_issue",
        zendesk_type="incident",
    )


@pytest.mark.usefixtures("classifier_on", "configured")
async def test_a_type_no_rule_names_has_no_team_and_its_own_priority(mocker):
    _classifies_as(mocker, _ticket("learner_feedback"))
    routed = await route_ticket("The new dashboard is lovely")
    assert routed == Routing(
        tags=["tim_type_learner_feedback"], priority="low", type="learner_feedback"
    )


@pytest.mark.usefixtures("classifier_on")
async def test_route_ticket_is_off_until_the_admin_has_types(mocker):
    complete = _classifies_as(mocker, _ticket())
    # The migration seeds nothing: CS fills in the admin.
    assert await route_ticket("My video won't play") == Routing(tags=[])
    complete.assert_not_awaited()


@pytest.mark.usefixtures("classifier_on", "configured")
async def test_route_ticket_sends_the_model_only_the_redacted_description(mocker):
    complete = _classifies_as(mocker, _ticket())
    await route_ticket("Hi, I'm Ada, ada@example.edu. Video broken.", name="Ada")
    sent = complete.call_args.args[1]
    assert sent.endswith("\n\nHi, I'm [name], [email]. Video broken.")
    assert "Ada" not in sent
    asked = complete.call_args.kwargs["output_type"].model_fields
    assert set(asked) == {"type", "blocked", "due_within_48h"}


@pytest.mark.usefixtures("classifier_on", "configured")
@pytest.mark.freeze_time("2026-12-02 15:00:00")
async def test_route_ticket_tells_the_model_todays_date(mocker):
    complete = _classifies_as(mocker, _ticket())
    await route_ticket("My exam closes on 2026-12-03.")
    sent = complete.call_args.args[1]
    assert sent.startswith("Today is Wednesday 2 December 2026.")
    assert "2026-12-03" in sent


@pytest.mark.usefixtures("classifier_on", "configured")
@pytest.mark.parametrize(
    ("probability", "error"),
    [
        (0.5, None),
        (None, None),
        ("high", None),
        (0.95, RuntimeError("model down")),
    ],
    ids=["unsure", "no_probabilities", "not_a_number", "failed"],
)
async def test_route_ticket_files_unclassified_when_it_cannot_tell(
    mocker, probability, error
):
    _classifies_as(
        mocker,
        _ticket("technical_issue", blocked=True),
        probability=probability,
        error=error,
    )
    assert await route_ticket("x") == Routing(tags=[UNCLASSIFIED_TAG])


@pytest.mark.usefixtures("classifier_on", "configured")
async def test_an_unsure_pick_is_logged_without_the_description(mocker, caplog):
    _classifies_as(mocker, _ticket("refund"), probability=0.55)
    with caplog.at_level(logging.INFO, logger="ai_chatbots.ticket_routing"):
        await route_ticket("Refund my order for Ada please", name="Ada")
    assert "refund" in caplog.text
    assert "0.55" in caplog.text
    assert "Ada" not in caplog.text
    assert "order" not in caplog.text


@pytest.mark.usefixtures("classifier_on", "configured")
async def test_a_routed_ticket_logs_one_line_without_the_description(mocker, caplog):
    complete = mocker.patch.object(
        ol_llm,
        "complete",
        mocker.AsyncMock(
            return_value=SimpleNamespace(
                output=_ticket("refund", due=True),
                provider_details={
                    "probabilities": {
                        "type": {"refund": 0.86, "technical_issue": 0.1, "x": 0.04}
                    }
                },
            )
        ),
    )
    with caplog.at_level(logging.INFO, logger="ai_chatbots.ticket_routing"):
        await route_ticket("Refund my order for Ada", name="Ada", thread_id="t-1")

    assert (
        "Ticket routed thread=t-1 type=refund p=0.86 runner_up=technical_issue "
        "p=0.10 blocked=no due=yes subtype=- team=mit_learn priority=urgent"
    ) in caplog.text
    assert "Ada" not in caplog.text
    assert "order" not in caplog.text
    # The model call's trace carries the thread, so the ticket leads to it.
    assert complete.call_args.kwargs["attribution"].thread_id == "t-1"


@pytest.mark.usefixtures("classifier_on", "configured")
async def test_route_ticket_files_unclassified_when_the_model_is_not_set_up():
    # No decision endpoint is configured in tests, so ol-llm refuses to build it.
    assert await route_ticket("x") == Routing(tags=[UNCLASSIFIED_TAG])


@pytest.mark.usefixtures("classifier_on", "configured")
async def test_route_ticket_gives_up_on_a_slow_model(mocker, settings):
    settings.AI_TICKET_CLASSIFIER_TIMEOUT = 0.01

    async def slow(*_args, **_kwargs):
        await asyncio.sleep(1)

    mocker.patch.object(ol_llm, "complete", slow)
    assert await route_ticket("x") == Routing(tags=[UNCLASSIFIED_TAG])


@pytest.mark.usefixtures("classifier_on")
async def test_a_slow_config_read_counts_against_the_timeout(mocker, settings):
    settings.AI_TICKET_CLASSIFIER_TIMEOUT = 0.05
    mocker.patch(
        "ai_chatbots.ticket_routing.load_routing_config",
        side_effect=lambda: time.sleep(0.5),
    )
    complete = _classifies_as(mocker, _ticket())
    started = time.monotonic()

    assert await route_ticket("x") == Routing(tags=[UNCLASSIFIED_TAG])
    assert time.monotonic() - started < 0.4
    complete.assert_not_awaited()


@pytest.mark.usefixtures("classifier_on", "configured")
@pytest.mark.parametrize(
    ("min_confidence", "yes_threshold", "priority"),
    [(0.8, 0.6, "urgent"), (0.5, 0.8, "normal")],
    ids=["yes_clears_its_own_cutoff", "type_cutoff_does_not_lower_it"],
)
async def test_a_ticket_runs_through_a_real_decision_model(
    fake_decision_model, settings, min_confidence, yes_threshold, priority
):
    """
    PydanticAI turns TicketClassification into the questions: the type goes out
    as a pick-one with each option's meaning, and the two facts as yes/no
    questions held to their own cutoff, not the type's.
    """
    settings.AI_TICKET_CLASSIFIER_MIN_CONFIDENCE = min_confidence
    settings.AI_TICKET_CLASSIFIER_YES_THRESHOLD = yes_threshold
    with fake_decision_model(
        choices={"type": "technical_issue"},
        yes={"blocked": 0.7, "due_within_48h": 0.1},
    ) as sent:
        routed = await route_ticket("My exam page won't load, Ada.", name="Ada")

    assert routed == Routing(
        tags=["tim_type_technical_issue", "tim_team_mit_learn"],
        priority=priority,
        group_id=123,
        type="technical_issue",
        type_value="technical_issue",
        zendesk_type="incident",
    )
    [body] = sent
    assert body["state"].endswith("\n\nMy exam page won't load, [name].")
    assert set(body["questions"]) == {"type", "blocked", "due_within_48h"}
    criteria = body["questions"]["type"]["criteria"]
    assert set(criteria) == set(CONFIG.types)
    # Every option carries what it means, not only its label.
    assert all(criteria.values())


def _admin_config(routing_rows):
    """Bug (video or audio) and other; video bugs go to web at high."""
    routing_rows.bug.zendesk_value = "technical_issue"
    routing_rows.bug.save()
    SupportTicketType.objects.create(
        key="other", label="Other", meaning="Anything else", order=1
    )
    SupportTicketSubtype.objects.create(
        type=routing_rows.bug, key="audio", label="Audio", meaning="No sound", order=1
    )
    SupportRoutingRule.objects.create(
        order=1,
        type=routing_rows.bug,
        subtype=routing_rows.video,
        team=routing_rows.web,
        min_priority="high",
    )


# Committed, so the thread database_sync_to_async uses can see the rows.
@pytest.mark.django_db(transaction=True)
@pytest.mark.usefixtures("classifier_on")
async def test_route_ticket_asks_from_the_admin_types_and_follows_its_rules(
    fake_decision_model, routing_rows
):
    await database_sync_to_async(_admin_config)(routing_rows)
    with fake_decision_model(
        choices={"type": "bug", "subtype": "video"},
        yes={"blocked": 0.1, "due_within_48h": 0.1},
    ) as sent:
        routed = await route_ticket("The week 3 video just spins.")

    assert routed == Routing(
        tags=["tim_type_bug", "tim_subtype_video", "tim_team_web"],
        priority="high",
        group_id=123,
        type="bug",
        type_value="technical_issue",
        subtype="video",
    )
    type_question, subtype_question = sent
    assert type_question["questions"]["type"]["criteria"] == {
        "bug": "Broken",
        "other": "Anything else",
    }
    # Only the picked type's subtypes, as a question of their own.
    assert set(subtype_question["questions"]) == {"subtype"}
    assert subtype_question["questions"]["subtype"]["criteria"] == {
        "video": "A video won't play",
        "audio": "No sound",
    }
    assert subtype_question["state"] == type_question["state"]


# Committed, so the thread database_sync_to_async uses can see the rows.
@pytest.mark.django_db(transaction=True)
@pytest.mark.usefixtures("classifier_on")
async def test_a_type_without_subtypes_is_asked_once(fake_decision_model, routing_rows):
    await database_sync_to_async(_admin_config)(routing_rows)
    with fake_decision_model(
        choices={"type": "other"}, yes={"blocked": 0.1, "due_within_48h": 0.1}
    ) as sent:
        routed = await route_ticket("Hello")

    assert len(sent) == 1
    assert routed == Routing(
        tags=["tim_type_other", "tim_team_general_triage"],
        priority="normal",
        type="other",
    )


def _answers(mocker, *results):
    """Answer each ol-llm call in turn: a (output, probabilities) pair or an error."""
    side_effect = [
        result
        if isinstance(result, Exception)
        else SimpleNamespace(
            output=result[0], provider_details={"probabilities": result[1]}
        )
        for result in results
    ]
    return mocker.patch.object(
        ol_llm, "complete", mocker.AsyncMock(side_effect=side_effect)
    )


# Committed, so the thread database_sync_to_async uses can see the rows.
@pytest.mark.django_db(transaction=True)
@pytest.mark.usefixtures("classifier_on")
@pytest.mark.parametrize(
    "subtype_answer",
    [
        (SimpleNamespace(subtype="video"), {"subtype": {"video": 0.5}}),
        RuntimeError("model down"),
    ],
    ids=["unsure", "failed"],
)
async def test_a_subtype_it_cannot_tell_keeps_the_type(
    mocker, routing_rows, subtype_answer
):
    await database_sync_to_async(_admin_config)(routing_rows)
    _answers(mocker, (_ticket("bug"), {"type": {"bug": 0.95}}), subtype_answer)

    routed = await route_ticket("The week 3 video just spins.")

    # The video rule needs the subtype, so the catch-all owns it.
    assert routed == Routing(
        tags=["tim_type_bug", "tim_team_general_triage"],
        priority="normal",
        type="bug",
        type_value="technical_issue",
    )


def test_load_routing_config_skips_inactive_options(routing_rows):
    SupportTicketType.objects.create(key="other", label="Other", meaning="m")
    SupportTicketType.objects.create(key="old", label="Old", meaning="m", active=False)
    for key in ("audio", "sound"):
        SupportTicketSubtype.objects.create(
            type=routing_rows.bug, key=key, label=key, meaning="m"
        )
    routing_rows.video.active = False
    routing_rows.video.save()

    config = load_routing_config()

    assert set(config.types) == {"bug", "other"}
    assert config.subtypes == {"bug": {"audio": "m", "sound": "m"}}
    assert config.groups == {"general_triage": 0, "web": 123}


@pytest.mark.parametrize("extra_types", [0, 10], ids=["one_type", "too_many_types"])
def test_an_unusable_config_turns_routing_off(routing_rows, extra_types):
    SupportTicketType.objects.bulk_create(
        SupportTicketType(key=f"t{n}", label="T", meaning="m")
        for n in range(extra_types)
    )
    assert load_routing_config() is None


def test_routing_starts_empty():
    assert not SupportTicketType.objects.exists()
    assert load_routing_config() is None


def test_low_priority_and_zendesk_type_come_from_the_admin(routing_rows):
    SupportTicketType.objects.create(
        key="learner_feedback",
        label="Learner Feedback",
        meaning="m",
        low_priority=True,
        zendesk_ticket_type="question",
    )
    config = load_routing_config()
    assert config.low_priority == {"learner_feedback"}
    # bug leaves Zendesk's Type unset.
    assert config.zendesk_types == {"learner_feedback": "question"}


def test_a_lone_subtype_is_not_asked(routing_rows):
    SupportTicketType.objects.create(key="other", label="Other", meaning="m")
    # The model can only choose between two or more options.
    assert load_routing_config().subtypes == {}


def test_load_routing_config_is_cached_until_a_row_is_saved(
    routing_rows, mocker, django_assert_num_queries, django_capture_on_commit_callbacks
):
    # The suite's redis cache is a dummy, so use a real one to see the caching.
    cache = caches["default"]
    cache.clear()
    for module in ("ticket_routing", "utils"):
        mocker.patch(f"ai_chatbots.{module}.get_django_cache", return_value=cache)
    SupportTicketType.objects.create(key="other", label="Other", meaning="m")
    load_routing_config()
    with django_assert_num_queries(0):
        assert set(load_routing_config().types) == {"bug", "other"}

    # The admin's save is in a transaction; a ticket read before it commits
    # would cache the old rows again.
    with django_capture_on_commit_callbacks(execute=False) as callbacks:
        SupportTicketType.objects.create(key="refund", label="Refund", meaning="m")
        assert set(load_routing_config().types) == {"bug", "other"}
    for callback in callbacks:
        callback()

    assert set(load_routing_config().types) == {"bug", "other", "refund"}


def test_a_config_that_cannot_be_read_turns_routing_off(mocker, caplog):
    mocker.patch(
        "ai_chatbots.ticket_routing._config_from_rows",
        side_effect=RuntimeError("db down"),
    )
    assert load_routing_config() is None
    assert "RuntimeError" in caplog.text


def test_an_unusable_config_is_logged(routing_rows, caplog):
    assert load_routing_config() is None
    assert "not routing" in caplog.text
