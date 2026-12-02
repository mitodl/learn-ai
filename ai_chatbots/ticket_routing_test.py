"""Tests for ticket classification, ownership and priority."""

import asyncio
import logging
from types import SimpleNamespace

import ol_llm
import pytest

from ai_chatbots.ticket_routing import (
    OWNERSHIP_RULES,
    UNCLASSIFIED_TAG,
    TicketClassification,
    owner_for,
    priority_for,
    redact,
    route_ticket,
)

DECISION_MODEL = "azure-decision:Decision-1.1"
TICKET_TYPES = {
    "bug",
    "refund",
    "deferral",
    "certificate",
    "content",
    "accessibility",
    "idea",
    "feedback",
    "b2b",
    "other",
}


def _ticket(kind="bug", *, blocked=False, due=False):
    return TicketClassification(type=kind, blocked=blocked, due_within_48h=due)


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


@pytest.mark.parametrize(
    ("kind", "team"),
    [
        ("bug", "learner_support"),
        ("refund", "learner_support"),
        ("deferral", "learner_support"),
        ("certificate", "learner_support"),
        ("content", "course_team"),
        ("accessibility", "accessibility"),
        ("idea", "product"),
        ("feedback", "product"),
        ("b2b", "sales_b2b_ops"),
        ("other", "general_triage"),
    ],
)
def test_owner_for_uses_the_first_matching_rule(kind, team):
    assert owner_for(_ticket(kind)) == team


def test_every_ownership_rule_names_a_type_the_model_can_pick():
    named = {kind for kinds, _ in OWNERSHIP_RULES for kind in kinds}
    assert named <= TICKET_TYPES


@pytest.mark.parametrize(
    ("classification", "expected"),
    [
        (_ticket("bug", blocked=True), "urgent"),
        (_ticket("refund", due=True), "urgent"),
        (_ticket("refund"), "normal"),
        (_ticket("bug"), "normal"),
        (_ticket("idea"), "low"),
        (_ticket("feedback"), "low"),
        (_ticket("idea", blocked=True), "urgent"),
    ],
)
def test_priority_follows_impact_and_deadline(classification, expected):
    assert priority_for(classification) == expected


@pytest.fixture
def classifier_on(settings):
    settings.AI_TICKET_CLASSIFIER = DECISION_MODEL
    settings.AI_TICKET_CLASSIFIER_MIN_CONFIDENCE = 0.8
    settings.AI_TICKET_CLASSIFIER_YES_THRESHOLD = 0.6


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
    assert await route_ticket("My video won't play") == ([], None)
    complete.assert_not_awaited()


@pytest.mark.usefixtures("classifier_on")
async def test_route_ticket_tags_and_prioritises(mocker):
    _classifies_as(mocker, _ticket("bug", blocked=True))
    tags, priority = await route_ticket("My video won't play")
    assert tags == ["tim_type_bug", "tim_team_learner_support"]
    assert priority == "urgent"


@pytest.mark.usefixtures("classifier_on")
async def test_route_ticket_sends_the_model_only_the_redacted_description(mocker):
    complete = _classifies_as(mocker, _ticket())
    await route_ticket("Hi, I'm Ada, ada@example.edu. Video broken.", name="Ada")
    sent = complete.call_args.args[1]
    assert sent.endswith("\n\nHi, I'm [name], [email]. Video broken.")
    assert "Ada" not in sent
    assert complete.call_args.kwargs["output_type"] is TicketClassification


@pytest.mark.usefixtures("classifier_on")
@pytest.mark.freeze_time("2026-12-02 15:00:00")
async def test_route_ticket_tells_the_model_todays_date(mocker):
    complete = _classifies_as(mocker, _ticket())
    await route_ticket("My exam closes on 2026-12-03.")
    sent = complete.call_args.args[1]
    assert sent.startswith("Today is Wednesday 2 December 2026.")
    assert "2026-12-03" in sent


@pytest.mark.usefixtures("classifier_on")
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
        mocker, _ticket("bug", blocked=True), probability=probability, error=error
    )
    assert await route_ticket("x") == ([UNCLASSIFIED_TAG], None)


@pytest.mark.usefixtures("classifier_on")
async def test_an_unsure_pick_is_logged_without_the_description(mocker, caplog):
    _classifies_as(mocker, _ticket("refund"), probability=0.55)
    with caplog.at_level(logging.INFO, logger="ai_chatbots.ticket_routing"):
        await route_ticket("Refund my order for Ada please", name="Ada")
    assert "refund" in caplog.text
    assert "0.55" in caplog.text
    assert "Ada" not in caplog.text
    assert "order" not in caplog.text


@pytest.mark.usefixtures("classifier_on")
async def test_route_ticket_files_unclassified_when_the_model_is_not_set_up():
    # No decision endpoint is configured in tests, so ol-llm refuses to build it.
    assert await route_ticket("x") == ([UNCLASSIFIED_TAG], None)


@pytest.mark.usefixtures("classifier_on")
async def test_route_ticket_gives_up_on_a_slow_model(mocker, settings):
    settings.AI_TICKET_CLASSIFIER_TIMEOUT = 0.01

    async def slow(*_args, **_kwargs):
        await asyncio.sleep(1)

    mocker.patch.object(ol_llm, "complete", slow)
    assert await route_ticket("x") == ([UNCLASSIFIED_TAG], None)


@pytest.mark.usefixtures("classifier_on")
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
        choices={"type": "certificate"},
        yes={"blocked": 0.7, "due_within_48h": 0.1},
    ) as sent:
        routed = await route_ticket(
            "My certificate has the wrong name, Ada.", name="Ada"
        )

    assert routed == (
        ["tim_type_certificate", "tim_team_learner_support"],
        priority,
    )
    [body] = sent
    assert body["state"].endswith("\n\nMy certificate has the wrong name, [name].")
    assert set(body["questions"]) == {"type", "blocked", "due_within_48h"}
    criteria = body["questions"]["type"]["criteria"]
    assert set(criteria) == TICKET_TYPES
    # Every option carries what it means, not only its label.
    assert all(criteria.values())
