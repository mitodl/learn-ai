"""Tests for the learner context put on support tickets"""

import asyncio

import pytest

from ai_chatbots import learner_api, ticket_context, tools
from ai_chatbots.ticket_context import learner_context

ACME = {
    "id": 1,
    "name": "Acme Corp",
    "contracts": [
        {
            "id": 7,
            "name": "Acme 2026 cohort",
            "contract_start": "2026-01-01T00:00:00Z",
            "contract_end": "2026-12-31T23:59:59Z",
        }
    ],
}
BETA = {"id": 2, "name": "Beta Inc", "contracts": []}


def current_user(**overrides):
    """Build a signed-in MITx Online current_user answer."""
    return {
        "id": 12345,
        "is_authenticated": True,
        "created_on": "2024-03-01T14:22:05.123456Z",
        "b2b_organizations": [ACME, BETA],
        **overrides,
    }


def summary(title, run_id, start, end, status, **overrides):
    """Build an enrollment summary, as tools._summaries() returns it."""
    return {
        "course_title": title,
        "course_id": run_id.rsplit("+", 1)[0],
        "run_id": run_id,
        "start_date": start,
        "end_date": end,
        "status": status,
        "enrollment_mode": "audit",
        "grade": None,
        "certificate_earned": False,
        **overrides,
    }


PYTHON = summary(
    "Intro to Python",
    "course-v1:MITxT+6.00.1x+3T2026",
    "2026-09-01T00:00:00Z",
    "2026-12-15T00:00:00Z",
    "in progress",
    enrollment_mode="verified",
)
CALCULUS = summary(
    "Calculus 1A",
    "course-v1:MITxT+18.01.1x+1T2025",
    "2025-01-10T00:00:00Z",
    "2025-04-30T00:00:00Z",
    "ended",
    certificate_earned=True,
)


@pytest.fixture
def records(mocker):
    """Patch the learner's records; set .user / .summaries to change them."""
    mocker.patch.object(learner_api, "has_learner_session", return_value=True)
    user = mocker.patch.object(
        learner_api, "get_current_user", return_value=current_user()
    )
    summaries = mocker.patch.object(
        tools, "_summaries", return_value=[CALCULUS, PYTHON]
    )
    return mocker.Mock(user=user, summaries=summaries)


async def test_learner_context_lists_account_organizations_and_courses(records):
    """The field shows the account, organizations and courses, in order."""
    assert await learner_context() == (
        "MITx Online user id: 12345\n"
        "MITx Online account created: 2024-03-01\n"
        "Organizations:\n"
        "- Acme Corp: Acme 2026 cohort (2026-01-01 to 2026-12-31)\n"
        "- Beta Inc: no active contract\n"
        "Current courses (active enrollments):\n"
        "- Intro to Python (course-v1:MITxT+6.00.1x+3T2026) "
        "2026-09-01 to 2026-12-15, in progress, verified\n"
        "Past courses (active enrollments):\n"
        "- Calculus 1A (course-v1:MITxT+18.01.1x+1T2025) "
        "2025-01-10 to 2025-04-30, ended, audit, certificate earned"
    )


async def test_learner_context_without_a_session_makes_no_calls(records):
    """No learner session, nothing to add and nothing called."""
    learner_api.has_learner_session.return_value = False

    assert await learner_context() == ""
    records.user.assert_not_called()
    records.summaries.assert_not_called()


@pytest.mark.parametrize(
    "answer",
    [
        {"is_authenticated": False, "id": None, "b2b_organizations": []},
        current_user(id=None),
        current_user(is_authenticated="true"),
    ],
)
async def test_learner_context_treats_an_anonymous_answer_as_unchecked(records, answer):
    """A dead session gets 200 with an anonymous user, which isn't "no organizations"."""
    records.user.return_value = answer

    text = await learner_context()

    assert "Organizations" not in text
    assert "user id" not in text
    assert text.endswith("Couldn't check: account")


async def test_learner_context_reports_a_part_it_could_not_read(records):
    """A failed call leaves out that part and says so; the rest still shows."""
    records.user.side_effect = learner_api.LearnerAPIError("get_current_user", 500)

    text = await learner_context()

    assert text.startswith("Current courses (active enrollments):")
    assert text.endswith("Couldn't check: account")


async def test_learner_context_reports_both_parts_failing(records):
    """Both calls failing gives one line naming both."""
    records.user.side_effect = learner_api.LearnerAPIError("get_current_user")
    records.summaries.side_effect = learner_api.LearnerAPIError("get_enrollments")

    assert await learner_context() == "Couldn't check: account, courses"


async def test_learner_context_keeps_what_loaded_when_one_call_times_out(
    mocker, records
):
    """A slow call times out on its own, without cancelling the other."""
    mocker.patch.object(ticket_context, "LEARNER_CONTEXT_TIMEOUT_SECONDS", 0.01)

    async def slow():
        await asyncio.sleep(1)

    records.summaries.side_effect = slow

    text = await learner_context()

    assert text.startswith("MITx Online user id: 12345")
    assert text.endswith("Couldn't check: courses")


@pytest.mark.parametrize(
    ("organizations", "expected"),
    [
        ([], "Organizations: none"),
        ([BETA], "Organizations:\n- Beta Inc: no active contract"),
        (
            [
                {
                    "name": "Acme Corp",
                    "contracts": [
                        {"name": "Cohort A", "contract_start": None},
                        {
                            "name": "Cohort B",
                            "contract_start": "2026-02-01T00:00:00Z",
                            "contract_end": "2026-06-30T00:00:00Z",
                        },
                    ],
                }
            ],
            "Organizations:\n- Acme Corp: Cohort A; Cohort B (2026-02-01 to 2026-06-30)",
        ),
    ],
)
async def test_learner_context_prints_organizations(records, organizations, expected):
    """An org whose contract ended comes back with no contracts; dates only when both are set."""
    records.user.return_value = current_user(b2b_organizations=organizations)

    assert expected in await learner_context()


async def test_learner_context_says_when_there_are_no_courses(records):
    """No active enrollments is shown, so it isn't mistaken for a failed check."""
    records.summaries.return_value = []

    assert (await learner_context()).endswith("Courses: none")


async def test_learner_context_lists_every_run_of_a_retaken_course(records):
    """A retaken course shows each run, the newer first."""
    first = summary(
        "Calculus 1A",
        "course-v1:MITxT+18.01.1x+1T2024",
        "2024-01-10T00:00:00Z",
        "2024-04-30T00:00:00Z",
        "ended",
    )
    records.summaries.return_value = [first, CALCULUS]

    text = await learner_context()

    assert text.index("+1T2025") < text.index("+1T2024")


async def test_learner_context_caps_newest_first(records):
    """Long lists keep the newest runs, then say how many were left out."""
    records.summaries.return_value = [
        summary(
            f"Course {month}",
            f"course-v1:MITxT+C{month}+2026",
            f"2026-{month:02}-01T00:00:00Z",
            None,
            "in progress",
        )
        for month in range(1, 13)
    ] + [
        summary(
            f"Old {year}",
            f"course-v1:MITxT+O+{year}",
            f"{year}-01-01T00:00:00Z",
            None,
            "upcoming",
        )
        for year in (2027, 2028, 2029)
    ]

    lines = (await learner_context()).split("\n")
    start = lines.index("Current courses (active enrollments):") + 1

    assert lines[start].startswith("- Old 2029")
    assert lines[start + 9].startswith("- Course 6 ")
    assert lines[start + 10] == "… and 5 more"


async def test_learner_context_never_prints_grades(records):
    """Grades stay off the ticket: status words only."""
    records.summaries.return_value = [
        {**PYTHON, "grade": {"percent": 0.87, "letter": "B", "passed": True}}
    ]

    text = await learner_context()

    assert "87" not in text
    assert "0.87" not in text
    assert ", B" not in text
    assert "grade" not in text.lower()


@pytest.mark.parametrize(
    "answer",
    [
        current_user(b2b_organizations=["not a dict"]),
        current_user(b2b_organizations=[{"name": None, "contracts": [{"name": None}]}]),
        current_user(created_on=12),
        ["not", "a", "dict"],
    ],
)
async def test_learner_context_swallows_unexpected_errors(records, answer):
    """A malformed account answer is reported as unchecked; the courses still show."""
    records.user.return_value = answer

    text = await learner_context()

    assert "Current courses (active enrollments):" in text
    assert text.endswith("Couldn't check: account")


async def test_learner_context_reports_malformed_courses_as_unchecked(records):
    """A malformed enrollment summary is reported as unchecked; the account still shows."""
    records.summaries.return_value = [{"status": "ended"}]

    text = await learner_context()

    assert text.startswith("MITx Online user id: 12345")
    assert text.endswith("Couldn't check: courses")


@pytest.mark.parametrize(
    ("start", "end", "expected"),
    [
        ("2026-09-01T00:00:00Z", None, "from 2026-09-01, in progress"),
        (None, "2026-12-15T00:00:00Z", "until 2026-12-15, in progress"),
        (None, None, "(course-v1:MITxT+6.00.1x+3T2026) in progress"),
    ],
)
async def test_learner_context_keeps_a_date_when_the_other_is_missing(
    records, start, end, expected
):
    """A self-paced run with no end date still shows when it started."""
    records.summaries.return_value = [{**PYTHON, "start_date": start, "end_date": end}]

    assert expected in await learner_context()
