"""Tests for ticket classification, ownership and priority."""

import asyncio
import logging
import threading
import time
from types import SimpleNamespace

import ol_llm
import pytest
from channels.db import database_sync_to_async

from ai_chatbots.models import SupportTicketType
from ai_chatbots.ticket_routing import (
    PRIORITIES,
    UNCLASSIFIED_TAG,
    ZENDESK_TYPES,
    Routing,
    load_ticket_types,
    redact,
    route_ticket,
)

pytestmark = pytest.mark.django_db


LOW, NORMAL, HIGH, URGENT = range(4)


def _ticket(kind="technical_issue", *, zendesk="incident", priority=NORMAL):
    return SimpleNamespace(type=kind, zendesk_type=zendesk, priority=priority)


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


@pytest.mark.parametrize(
    "date",
    [
        "2026-12-03",
        "2026-12-03 10:00",
        "03-12-2026",
        "03.12.2026",
        "03.12.2026 10:00",
        "12/03/2026",
        "3 12 2026",
    ],
)
def test_redact_keeps_dates(date):
    """The deadline question needs the date, whichever way the learner writes it."""
    text = f"My exam closes on {date} at noon."
    assert redact(text) == text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "Exam on 04.12.2026 617 555 0142, please call.",
            "Exam on 04.12.2026 [phone], please call.",
        ),
        (
            "Runs 03.12.2026-05.12.2026, call 617 555 0142",
            "Runs 03.12.2026-05.12.2026, call [phone]",
        ),
    ],
)
def test_redact_removes_a_phone_number_next_to_a_date(text, expected):
    assert redact(text) == expected


@pytest.mark.parametrize(
    "phone",
    [
        "06.12.34.56.78",
        "06-12-34-56-78",
        "0475.12.34.56",
        "44-20-7946-0958",
        "0120-12-3456",
    ],
)
def test_redact_removes_a_phone_number_that_starts_like_a_date(phone):
    assert redact(f"Call me on {phone} please") == "Call me on [phone] please"


@pytest.mark.parametrize(
    "text",
    [
        "exam closes 23:59 2026-12-05",
        "due at 9:00 05.12.2026",
        "on 04 12 2026 10:00 it closes",
        "from 10:00 to 12:30 on 2026-12-05",
    ],
)
def test_redact_keeps_a_date_next_to_a_time(text):
    assert redact(text) == text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("call 617/555-1234 today", "call [phone] today"),
        ("call 617\u2013555\u20131234 today", "call [phone] today"),
        ("tel:617-555-1234", "tel:[phone]"),
        ("617-555-1234: call me", "[phone]: call me"),
        ("Phone 1:617-555-1234", "Phone 1:[phone]"),
        (
            "closes 23:59 2026-12-05, call 617-555-1234",
            "closes 23:59 2026-12-05, call [phone]",
        ),
    ],
)
def test_redact_removes_phone_numbers_written_other_ways(text, expected):
    assert redact(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("passport X12345678", "passport X[number]"),
        ("id 912345678", "id [number]"),
    ],
)
def test_redact_removes_a_long_number_after_a_letter(text, expected):
    assert redact(text) == expected


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("Lovelace, Ada", "Ada Lovelace here"),
        ("Mary-Jane Watson", "Mary Jane here, MJ to friends"),
    ],
)
def test_redact_removes_each_part_of_a_punctuated_name(name, text):
    out = redact(text, name=name)
    for part in ("Ada", "Lovelace", "Mary", "Jane"):
        assert part not in out


@pytest.mark.parametrize("email", ["jane.o'neil@mit.edu", "pat&sam.lee@mit.edu"])
def test_redact_removes_the_whole_email(email):
    assert redact(f"Write to {email} today") == "Write to [email] today"


def test_redact_keeps_a_name_that_is_also_a_month():
    out = redact("May Chen here, my exam is due May 5.", name="May Chen")
    assert out == "[name] here, my exam is due May 5."


def _classifies_as(mocker, classification, *, probability=0.95, error=None):
    """
    Answer every classification with one result. A None probability is a
    response that carries no probabilities, as a chat model's does.
    """
    result = SimpleNamespace(
        output=classification,
        provider_details=None
        if probability is None
        else {
            "probabilities": {
                "type": {classification.type: probability},
                "zendesk_type": {classification.zendesk_type: probability},
                "priority": {str(URGENT): float(classification.priority == URGENT)},
            },
            "scores": {"priority": float(classification.priority)},
        },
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
async def test_route_ticket_does_nothing_when_the_flag_is_off(settings, mocker):
    settings.FEATURES = {}
    complete = _classifies_as(mocker, _ticket())
    assert await route_ticket("My video won't play") == Routing(tags=[])
    complete.assert_not_awaited()


@pytest.mark.usefixtures("classifier_on", "configured")
async def test_route_ticket_tags_and_prioritises(mocker, settings):
    settings.AI_TICKET_CLASSIFIER_TIMEOUT = 2.5
    complete = _classifies_as(mocker, _ticket("technical_issue", priority=URGENT))
    routed = await route_ticket("My video won't play")
    assert routed == Routing(
        tags=["tim_type_technical_issue", "tim_group_mit_learn"],
        priority="urgent",
        group_id=123,
        type_value="technical_issue",
        zendesk_type="incident",
    )
    # One attempt gets the whole budget: a retry inside it would get almost none.
    use_case = complete.call_args.args[0]
    assert use_case.timeout_seconds == 2.5
    assert use_case.max_retries == 0


@pytest.mark.usefixtures("classifier_on")
async def test_route_ticket_is_off_until_the_admin_has_types(mocker):
    complete = _classifies_as(mocker, _ticket())
    # The migration seeds nothing: CS fills in the admin.
    assert await route_ticket("My video won't play") == Routing(tags=[])
    complete.assert_not_awaited()


@pytest.mark.usefixtures("classifier_on", "configured")
@pytest.mark.freeze_time("2026-12-02 15:00:00")
async def test_route_ticket_tells_the_model_todays_date(mocker):
    complete = _classifies_as(mocker, _ticket())
    await route_ticket("My exam closes on 2026-12-03.")
    sent = complete.call_args.args[1]
    assert sent.startswith("Today is Wednesday 2 December 2026.")
    assert "2026-12-03" in sent


@pytest.mark.usefixtures("classifier_on", "configured")
@pytest.mark.freeze_time("2026-12-25 06:00:00")
@pytest.mark.parametrize(
    ("time_zone", "today"),
    [
        ("Pacific/Honolulu", "Thursday 24 December 2026"),
        ("", "Friday 25 December 2026"),
        ("Not/A_Zone", "Friday 25 December 2026"),
        ("../../etc/passwd", "Friday 25 December 2026"),
    ],
)
async def test_route_ticket_dates_today_in_the_learners_time_zone(
    mocker, time_zone, today
):
    """UTC, the server's zone, when the learner's is missing or unknown."""
    complete = _classifies_as(mocker, _ticket())
    await route_ticket("My assignment is due December 24.", time_zone=time_zone)
    assert complete.call_args.args[1].startswith(f"Today is {today}.")


@pytest.mark.usefixtures("classifier_on", "configured")
@pytest.mark.parametrize(
    ("probability", "error"),
    [
        (None, None),
        ("high", None),
        (0.95, RuntimeError("model down")),
    ],
    ids=["no_probabilities", "not_a_number", "failed"],
)
async def test_route_ticket_files_unclassified_when_it_cannot_tell(
    mocker, probability, error
):
    _classifies_as(
        mocker,
        _ticket("technical_issue", priority=URGENT),
        probability=probability,
        error=error,
    )
    assert await route_ticket("x") == Routing(tags=[UNCLASSIFIED_TAG])


@pytest.mark.usefixtures("classifier_on", "configured")
async def test_a_low_probability_pick_routes_by_default(mocker):
    _classifies_as(mocker, _ticket("refund"), probability=0.2)
    routed = await route_ticket("x")
    assert routed.group_id is not None
    assert UNCLASSIFIED_TAG not in routed.tags


@pytest.mark.usefixtures("classifier_on", "configured")
@pytest.mark.parametrize(
    ("probability", "flagged"), [(0.2, True), (0.79, True), (0.8, False)]
)
async def test_a_low_probability_pick_is_tagged(mocker, settings, probability, flagged):
    settings.AI_TICKET_CLASSIFIER_LOW_CONFIDENCE = 0.8
    _classifies_as(mocker, _ticket("refund"), probability=probability)
    routed = await route_ticket("x")
    assert routed.group_id is not None
    assert ("tim_low_confidence" in routed.tags) is flagged


@pytest.mark.usefixtures("classifier_on", "configured")
@pytest.mark.parametrize(
    ("level", "priority"),
    [(LOW, "low"), (NORMAL, "normal"), (HIGH, "high"), (URGENT, "urgent")],
)
async def test_the_priority_level_sets_zendesks_priority(mocker, level, priority):
    _classifies_as(mocker, _ticket("refund", priority=level))
    routed = await route_ticket("x")
    assert routed.priority == priority


@pytest.mark.usefixtures("classifier_on", "configured")
@pytest.mark.parametrize(
    ("split", "priority"),
    [({NORMAL: 0.4, URGENT: 0.6}, "urgent"), ({NORMAL: 0.41, URGENT: 0.59}, "high")],
)
async def test_a_likely_urgent_ticket_is_urgent_whatever_its_score(
    fake_decision_model, split, priority
):
    """Both splits score about 2.2, which rounds to high."""
    with fake_decision_model(
        choices={"type": "technical_issue", "zendesk_type": "incident"},
        scores={"priority": split},
    ):
        routed = await route_ticket("x")
    assert routed.priority == priority


@pytest.mark.usefixtures("classifier_on", "configured")
@pytest.mark.parametrize(
    ("level", "priority"),
    [(LOW, "low"), (NORMAL, "normal"), (HIGH, "high"), (URGENT, "urgent")],
)
async def test_an_unsure_type_keeps_the_priority(mocker, settings, level, priority):
    """
    Priority and the Zendesk Type are asked on their own, so an unsure type
    doesn't drop them.
    """
    settings.AI_TICKET_CLASSIFIER_MIN_CONFIDENCE = 0.8
    _classifies_as(mocker, _ticket("refund", priority=level), probability=0.5)
    routed = await route_ticket("x")
    assert routed == Routing(
        tags=[UNCLASSIFIED_TAG], priority=priority, zendesk_type="incident"
    )


@pytest.mark.usefixtures("classifier_on", "configured")
async def test_an_unsure_pick_is_logged_without_the_description(
    mocker, settings, caplog
):
    settings.AI_TICKET_CLASSIFIER_MIN_CONFIDENCE = 0.8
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
                output=_ticket("refund", zendesk="task", priority=URGENT),
                provider_details={
                    "probabilities": {
                        "type": {"refund": 0.86, "technical_issue": 0.1, "x": 0.04},
                        "zendesk_type": {"task": 0.9, "question": 0.1},
                        "priority": {"1": 0.19, "3": 0.81},
                    },
                    "scores": {"priority": 2.62},
                },
            )
        ),
    )
    with caplog.at_level(logging.INFO, logger="ai_chatbots.ticket_routing"):
        await route_ticket("Refund my order for Ada", name="Ada", thread_id="t-1")

    assert (
        "Ticket routed thread=t-1 type=refund p=0.86 runner_up=technical_issue "
        "p=0.10 zendesk_type=task p=0.90 priority=urgent score=2.62 group=mit_learn"
    ) in caplog.text
    assert "Ada" not in caplog.text
    assert "order" not in caplog.text
    # The model call's trace carries the thread, so the ticket leads to it.
    assert complete.call_args.kwargs["attribution"].thread_id == "t-1"


@pytest.mark.usefixtures("classifier_on", "configured")
async def test_route_ticket_files_unclassified_when_the_model_is_not_set_up(caplog):
    # No decision endpoint is configured in tests, so ol-llm refuses to build it.
    assert await route_ticket("x") == Routing(tags=[UNCLASSIFIED_TAG])
    assert "ValueError" in caplog.text


@pytest.mark.usefixtures("classifier_on", "configured")
async def test_route_ticket_gives_up_on_a_slow_model(mocker, settings, caplog):
    settings.AI_TICKET_CLASSIFIER_TIMEOUT = 0.01

    async def slow(*_args, **_kwargs):
        await asyncio.sleep(1)

    mocker.patch.object(ol_llm, "complete", slow)
    assert await route_ticket("x") == Routing(tags=[UNCLASSIFIED_TAG])
    # The filing lock's TTL counts on this being the timeout, not another error.
    assert "TimeoutError" in caplog.text


@pytest.mark.usefixtures("classifier_on")
async def test_the_admin_read_runs_on_its_own_threads(mocker):
    """A stuck read must not take a thread Zendesk's DNS lookups need."""
    threads = []
    mocker.patch(
        "ai_chatbots.ticket_routing.load_ticket_types",
        side_effect=lambda: threads.append(threading.current_thread().name),
    )
    await route_ticket("x")
    assert threads[0].startswith("ticket-routing")


@pytest.mark.usefixtures("classifier_on")
async def test_a_slow_config_read_counts_against_the_timeout(mocker, settings):
    settings.AI_TICKET_CLASSIFIER_TIMEOUT = 0.05
    mocker.patch(
        "ai_chatbots.ticket_routing.load_ticket_types",
        side_effect=lambda: time.sleep(0.5),
    )
    complete = _classifies_as(mocker, _ticket())
    started = time.monotonic()

    assert await route_ticket("x") == Routing(tags=[UNCLASSIFIED_TAG])
    assert time.monotonic() - started < 0.4
    complete.assert_not_awaited()


@pytest.mark.usefixtures("classifier_on")
async def test_a_config_that_cannot_be_read_files_unclassified(mocker, caplog):
    mocker.patch(
        "ai_chatbots.ticket_routing.load_ticket_types",
        side_effect=RuntimeError("db down"),
    )
    assert await route_ticket("x") == Routing(tags=[UNCLASSIFIED_TAG])
    assert "RuntimeError" in caplog.text


@pytest.mark.usefixtures("classifier_on")
async def test_a_ticket_runs_through_a_real_decision_model(
    fake_decision_model, configured, caplog
):
    """
    PydanticAI turns TicketClassification into the questions: the type goes out
    as a pick-one with each option's meaning, and priority as a rubric scored
    along Zendesk's four priorities, lowest first.
    """
    with (
        fake_decision_model(
            choices={"type": "technical_issue", "zendesk_type": "incident"},
            scores={"priority": HIGH},
        ) as sent,
        caplog.at_level(logging.INFO, logger="ai_chatbots.ticket_routing"),
    ):
        routed = await route_ticket("My exam page won't load, Ada.", name="Ada")

    assert routed == Routing(
        tags=["tim_type_technical_issue", "tim_group_mit_learn"],
        priority="high",
        group_id=123,
        type_value="technical_issue",
        zendesk_type="incident",
    )
    assert "priority=high score=2.00" in caplog.text
    [body] = sent
    assert body["state"].endswith("\n\nMy exam page won't load, [name].")
    assert set(body["questions"]) == {"type", "zendesk_type", "priority"}
    criteria = body["questions"]["type"]["criteria"]
    assert set(criteria) == set(configured)
    # Every option carries what it means, not only its label.
    assert all(criteria.values())
    assert body["questions"]["zendesk_type"]["criteria"] == ZENDESK_TYPES
    priority = body["questions"]["priority"]
    assert priority["type"] == "score"
    assert list(PRIORITIES) == ["low", "normal", "high", "urgent"]
    assert priority["criteria"] == list(PRIORITIES.values())
    assert "tone" in priority["instructions"]["question"].lower()


def _admin_types(routing_rows):
    """Bug (web group, in the dropdown) and other (no group)."""
    routing_rows.bug.ticket_type_value = "technical_issue"
    routing_rows.bug.save()
    SupportTicketType.objects.create(
        key="other",
        label="Other",
        meaning="Anything else",
        order=1,
    )


# Committed, so the thread database_sync_to_async uses can see the rows.
@pytest.mark.django_db(transaction=True)
@pytest.mark.usefixtures("classifier_on")
@pytest.mark.parametrize(
    ("pick", "expected"),
    [
        (
            "bug",
            Routing(
                tags=["tim_type_bug", "tim_group_web"],
                priority="normal",
                group_id=123,
                type_value="technical_issue",
                zendesk_type="incident",
            ),
        ),
        (
            "other",
            Routing(
                tags=["tim_type_other"], priority="normal", zendesk_type="incident"
            ),
        ),
    ],
)
async def test_route_ticket_asks_from_the_admin_types(
    fake_decision_model, routing_rows, pick, expected
):
    await database_sync_to_async(_admin_types)(routing_rows)
    with fake_decision_model(
        choices={"type": pick, "zendesk_type": "incident"},
        scores={"priority": NORMAL},
    ) as sent:
        routed = await route_ticket("The week 3 video just spins.")

    assert routed == expected
    [question] = sent
    assert question["questions"]["type"]["criteria"] == {
        "bug": "Broken",
        "other": "Anything else",
    }


def test_load_ticket_types_skips_inactive_types(routing_rows):
    SupportTicketType.objects.create(key="other", label="Other", meaning="m")
    SupportTicketType.objects.create(key="old", label="Old", meaning="m", active=False)

    config = load_ticket_types()

    assert set(config) == {"bug", "other"}
    assert config["bug"].group == routing_rows.web


def test_one_type_turns_routing_off(routing_rows, caplog):
    assert load_ticket_types() is None
    assert "not routing" in caplog.text


def test_any_number_of_types_routes(routing_rows):
    for n in range(14):
        SupportTicketType.objects.create(key=f"t{n}", label="T", meaning="m")
    assert len(load_ticket_types()) == 15
