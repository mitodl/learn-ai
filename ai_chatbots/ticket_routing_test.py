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
    UNCLASSIFIED_TAG,
    ZENDESK_TYPES,
    Routing,
    load_ticket_types,
    priority_for,
    redact,
    route_ticket,
)

pytestmark = pytest.mark.django_db


def _ticket(kind="technical_issue", *, zendesk="incident", blocked=False, due=False):
    return SimpleNamespace(
        type=kind, zendesk_type=zendesk, blocked=blocked, due_within_48h=due
    )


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


@pytest.mark.parametrize(
    ("low", "blocked", "due", "expected"),
    [
        (False, True, False, "urgent"),
        (False, False, True, "urgent"),
        (False, False, False, "normal"),
        (True, False, False, "low"),
        (True, True, False, "urgent"),
    ],
)
def test_priority_follows_impact_and_deadline(low, blocked, due, expected):
    assert priority_for(low=low, blocked=blocked, due_within_48h=due) == expected


def _classifies_as(
    mocker, classification, *, probability=0.95, zendesk_probability=None, error=None
):
    """
    Answer every classification with one result. A None probability is a
    response that carries no probabilities, as a chat model's does. The Zendesk
    type's probability defaults to the type's.
    """
    if zendesk_probability is None:
        zendesk_probability = probability
    result = SimpleNamespace(
        output=classification,
        provider_details=None
        if probability is None
        else {
            "probabilities": {
                "type": {classification.type: probability},
                "zendesk_type": {classification.zendesk_type: zendesk_probability},
            }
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
    complete = _classifies_as(
        mocker, _ticket("technical_issue", zendesk="question", blocked=True)
    )
    routed = await route_ticket("My video won't play")
    assert routed == Routing(
        tags=["tim_type_technical_issue", "tim_team_mit_learn"],
        priority="urgent",
        group_id=123,
        type_value="technical_issue",
        zendesk_type="incident",
    )
    # One attempt gets the whole budget: a retry inside it would get almost none.
    use_case = complete.call_args.args[0]
    assert use_case.timeout_seconds == 2.5
    assert use_case.max_retries == 0


@pytest.mark.usefixtures("classifier_on", "configured")
async def test_a_type_with_no_team_has_no_group_and_its_own_priority(mocker):
    _classifies_as(mocker, _ticket("learner_feedback", zendesk="question"))
    routed = await route_ticket("The new dashboard is lovely")
    # The admin leaves its Zendesk type blank, so the model's pick is used.
    assert routed == Routing(
        tags=["tim_type_learner_feedback"], priority="low", zendesk_type="question"
    )


@pytest.mark.usefixtures("classifier_on", "configured")
async def test_an_unsure_zendesk_type_is_left_unset(mocker):
    _classifies_as(mocker, _ticket("refund", zendesk="task"), zendesk_probability=0.5)
    routed = await route_ticket("Please refund my order")
    assert routed.tags == ["tim_type_refund", "tim_team_mit_learn"]
    assert routed.zendesk_type is None


@pytest.mark.usefixtures("classifier_on", "configured")
async def test_an_unsure_type_keeps_a_sure_zendesk_type(mocker):
    _classifies_as(mocker, _ticket("refund"), probability=0.5, zendesk_probability=0.95)
    routed = await route_ticket("x")
    assert routed == Routing(tags=[UNCLASSIFIED_TAG], zendesk_type="incident")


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
    assert set(asked) == {"type", "zendesk_type", "blocked", "due_within_48h"}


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
        _ticket("technical_issue", blocked=True),
        probability=probability,
        error=error,
    )
    assert await route_ticket("x") == Routing(tags=[UNCLASSIFIED_TAG])


@pytest.mark.usefixtures("classifier_on", "configured")
@pytest.mark.parametrize(
    ("blocked", "due", "priority"),
    [(True, False, "urgent"), (False, True, "urgent"), (False, False, None)],
)
async def test_an_unsure_type_keeps_the_urgency(mocker, blocked, due, priority):
    """Blocked and due are asked on their own, so an unsure type doesn't drop them."""
    _classifies_as(mocker, _ticket("refund", blocked=blocked, due=due), probability=0.5)
    routed = await route_ticket("x")
    assert routed == Routing(tags=[UNCLASSIFIED_TAG], priority=priority)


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
                output=_ticket("refund", zendesk="task", due=True),
                provider_details={
                    "probabilities": {
                        "type": {"refund": 0.86, "technical_issue": 0.1, "x": 0.04},
                        "zendesk_type": {"task": 0.9, "question": 0.1},
                    }
                },
            )
        ),
    )
    with caplog.at_level(logging.INFO, logger="ai_chatbots.ticket_routing"):
        await route_ticket("Refund my order for Ada", name="Ada", thread_id="t-1")

    assert (
        "Ticket routed thread=t-1 type=refund p=0.86 runner_up=technical_issue "
        "p=0.10 zendesk_type=task p=0.90 blocked=no due=yes team=mit_learn "
        "priority=urgent"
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


@pytest.mark.usefixtures("classifier_on", "configured")
@pytest.mark.parametrize(
    ("kind", "priority"), [("technical_issue", "normal"), ("learner_feedback", "low")]
)
async def test_an_unverified_requester_is_never_urgent(mocker, kind, priority):
    _classifies_as(mocker, _ticket(kind, blocked=True, due=True))
    routing = await route_ticket("x", verified=False)
    assert routing.priority == priority


@pytest.mark.usefixtures("classifier_on", "configured")
async def test_an_unverified_unsure_ticket_is_not_urgent(mocker):
    _classifies_as(mocker, _ticket(blocked=True), probability=0.5)
    assert await route_ticket("x", verified=False) == Routing(tags=[UNCLASSIFIED_TAG])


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
@pytest.mark.parametrize(
    ("min_confidence", "yes_threshold", "priority"),
    [(0.8, 0.6, "urgent"), (0.5, 0.8, "normal")],
    ids=["yes_clears_its_own_cutoff", "type_cutoff_does_not_lower_it"],
)
async def test_a_ticket_runs_through_a_real_decision_model(  # noqa: PLR0913
    fake_decision_model, configured, settings, min_confidence, yes_threshold, priority
):
    """
    PydanticAI turns TicketClassification into the questions: the type goes out
    as a pick-one with each option's meaning, and the two facts as yes/no
    questions held to their own cutoff, not the type's.
    """
    settings.AI_TICKET_CLASSIFIER_MIN_CONFIDENCE = min_confidence
    settings.AI_TICKET_CLASSIFIER_YES_THRESHOLD = yes_threshold
    with fake_decision_model(
        choices={"type": "technical_issue", "zendesk_type": "incident"},
        yes={"blocked": 0.7, "due_within_48h": 0.1},
    ) as sent:
        routed = await route_ticket("My exam page won't load, Ada.", name="Ada")

    assert routed == Routing(
        tags=["tim_type_technical_issue", "tim_team_mit_learn"],
        priority=priority,
        group_id=123,
        type_value="technical_issue",
        zendesk_type="incident",
    )
    [body] = sent
    assert body["state"].endswith("\n\nMy exam page won't load, [name].")
    assert set(body["questions"]) == {
        "type",
        "zendesk_type",
        "blocked",
        "due_within_48h",
    }
    criteria = body["questions"]["type"]["criteria"]
    assert set(criteria) == set(configured)
    # Every option carries what it means, not only its label.
    assert all(criteria.values())
    assert body["questions"]["zendesk_type"]["criteria"] == ZENDESK_TYPES


def _admin_types(routing_rows):
    """Bug (owned by web, in the dropdown) and other (no team, low, a question)."""
    routing_rows.bug.ticket_type_value = "technical_issue"
    routing_rows.bug.save()
    SupportTicketType.objects.create(
        key="other",
        label="Other",
        meaning="Anything else",
        low_priority=True,
        zendesk_type="question",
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
                tags=["tim_type_bug", "tim_team_web"],
                priority="normal",
                group_id=123,
                type_value="technical_issue",
                # Bug leaves it blank in the admin, so the model's pick is used.
                zendesk_type="incident",
            ),
        ),
        (
            "other",
            # Other's admin-set question overrides the model's incident.
            Routing(tags=["tim_type_other"], priority="low", zendesk_type="question"),
        ),
    ],
)
async def test_route_ticket_asks_from_the_admin_types(
    fake_decision_model, routing_rows, pick, expected
):
    await database_sync_to_async(_admin_types)(routing_rows)
    with fake_decision_model(
        choices={"type": pick, "zendesk_type": "incident"},
        yes={"blocked": 0.1, "due_within_48h": 0.1},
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
    assert config["bug"].team == routing_rows.web


def test_one_type_turns_routing_off(routing_rows, caplog):
    assert load_ticket_types() is None
    assert "not routing" in caplog.text


def test_any_number_of_types_routes(routing_rows):
    for n in range(14):
        SupportTicketType.objects.create(key=f"t{n}", label="T", meaning="m")
    assert len(load_ticket_types()) == 15


def test_routing_starts_empty():
    assert not SupportTicketType.objects.exists()
    assert load_ticket_types() is None
