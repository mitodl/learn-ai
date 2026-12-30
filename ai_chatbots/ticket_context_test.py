"""Tests for the learner context put on support tickets"""

import re

import pytest

from ai_chatbots import learner_api, tools
from ai_chatbots.ticket_context import (
    OLDER_COURSE_REFUNDS,
    ONLY_ACTIVE,
    ONLY_ACTIVE_PROGRAMS,
    learner_context,
)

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
LETTER_URL = "https://learn.mit.edu/program_letter/abc/view"


def current_user(**overrides):
    """Build a signed-in MITx Online current_user answer."""
    return {
        "id": 12345,
        "global_id": "11111111-2222-3333-4444-555555555555",
        "name": "Jane Learner",
        "email": "jane@example.com",
        "username": "jane-learner",
        "is_authenticated": True,
        "created_on": "2024-03-01T14:22:05.123456Z",
        "legal_address": {"country": "US", "city": "Boston"},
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
        "self_paced": False,
        "enrollment_mode": "audit",
        "upgrade_deadline": None,
        "is_upgradable": None,
        "grade": None,
        "certificate_earned": False,
        "certificate_url": None,
        "course_url": None,
        "b2b_contract_id": None,
        "b2b_organization_id": None,
        # An older MITx Online sends none of these
        "active": None,
        "change_status": None,
        "enrolled_on": None,
        "certificate_issue_date": None,
        **overrides,
    }


def v3_enrollment(title, run_id, start, end, run_fields=None, **fields):
    """Build an enrollment shaped like MITx Online's v3 one."""
    return {
        "enrollment_mode": "audit",
        "b2b_contract_id": None,
        "b2b_organization_id": None,
        "certificate": None,
        "grades": [],
        "run": {
            "courseware_id": run_id,
            "start_date": start,
            "end_date": end,
            "is_self_paced": False,
            "is_upgradable": None,
            "upgrade_deadline": None,
            "course": {"readable_id": run_id.rsplit("+", 1)[0], "title": title},
            **(run_fields or {}),
        },
        **fields,
    }


def program(**overrides):
    """Build a program enrollment shaped like MITx Online's v3 one."""
    return {
        "program": {"title": "Universal AI", "readable_id": "program-v1:UAI", "id": 3},
        "certificate": None,
        "enrollment_mode": "upgrade",
        **overrides,
    }


def program_certificate(**overrides):
    """Build a program certificate shaped like MIT Learn's; program() has the same id."""
    return {
        "program_title": "Universal AI MicroMasters",
        "mitxonline_program_id": 3,
        "program_letter_share_url": LETTER_URL,
        "user_email": "private@example.com",
        "user_full_name": "Private Name",
        "user_gender": "private-gender",
        "user_street_address": "1 Private Street",
        **overrides,
    }


PYTHON = summary(
    "Intro to Python",
    "course-v1:MITxT+6.00.1x+3T2026",
    "2026-09-01T00:00:00Z",
    "2026-12-15T00:00:00Z",
    "in progress",
    enrollment_mode="verified",
    b2b_contract_id=7,
    b2b_organization_id=1,
)
CALCULUS = summary(
    "Calculus 1A",
    "course-v1:MITxT+18.01.1x+1T2025",
    "2025-01-10T00:00:00Z",
    "2025-04-30T00:00:00Z",
    "ended",
    self_paced=True,
    upgrade_deadline="2025-03-01T00:00:00Z",
    is_upgradable=False,
    certificate_earned=True,
    certificate_url="https://mitxonline.mit.edu/certificate/abc/",
)


@pytest.fixture
def records(mocker):
    """
    Patch the learner's records; set .user / .summaries / .programs / .certificates
    to change them.
    """
    user = mocker.patch.object(
        learner_api, "get_current_user", return_value=current_user()
    )
    summaries = mocker.patch.object(
        tools, "_summaries", return_value=[CALCULUS, PYTHON]
    )
    programs = mocker.patch.object(
        learner_api, "get_program_enrollments", return_value=[program()]
    )
    certificates = mocker.patch.object(
        learner_api, "get_program_certificates", return_value=[]
    )
    return mocker.Mock(
        user=user, summaries=summaries, programs=programs, certificates=certificates
    )


async def test_learner_context_lists_account_organizations_and_courses(records):
    """The note shows the account, organizations, programs and courses, a blank line apart."""
    assert await learner_context() == (
        "Name: Jane Learner\n"
        "Email: jane@example.com\n"
        "edX username: jane-learner\n"
        "Keycloak id: 11111111-2222-3333-4444-555555555555\n"
        "Account created: 2024-03-01 14:22:05 UTC\n"
        "Country: US\n"
        "\n"
        "Organizations:\n"
        "- Acme Corp: Acme 2026 cohort (2026-01-01 to 2026-12-31)\n"
        "- Beta Inc: no active contract\n"
        "\n"
        "Programs:\n"
        "- Universal AI (program-v1:UAI) upgraded\n"
        "\n"
        "Current and upcoming courses:\n"
        "- Intro to Python (course-v1:MITxT+6.00.1x+3T2026) "
        "2026-09-01 to 2026-12-15, in progress, verified, "
        "via contract Acme 2026 cohort\n"
        "\n"
        "Past courses:\n"
        "- Calculus 1A (course-v1:MITxT+18.01.1x+1T2025) "
        "2025-01-10 to 2025-04-30, ended, self-paced, audit\n"
        "  Certificate: https://mitxonline.mit.edu/certificate/abc/\n"
        "\n"
        "Only active enrollments are shown; a refunded one can still appear as audit."
    )


@pytest.mark.parametrize(
    ("field", "label"),
    [
        ("name", "Name"),
        ("email", "Email"),
        ("username", "edX username"),
        ("global_id", "Keycloak id"),
    ],
)
async def test_learner_context_leaves_out_a_missing_field(records, field, label):
    """An empty field drops its line; the rest of the account still shows."""
    records.user.return_value = current_user(**{field: ""})

    text = await learner_context()

    assert f"{label}:" not in text
    assert "Account created: " in text


@pytest.mark.parametrize("address", [None, {}, {"country": ""}, {"country": None}])
async def test_learner_context_leaves_out_a_missing_country(records, address):
    """An account with no address or country drops the line, not the account."""
    records.user.return_value = current_user(legal_address=address)

    text = await learner_context()

    assert "Country" not in text
    assert "Account created: " in text


async def test_learner_context_shows_only_the_country_of_the_address(records):
    """The rest of the learner's address stays off the ticket."""
    assert "Boston" not in await learner_context()


async def test_learner_context_skips_an_empty_account_section(records):
    """An account with none of the listed fields starts with its organizations."""
    records.user.return_value = current_user(
        name="",
        email="",
        username="",
        global_id="",
        created_on=None,
        legal_address=None,
    )

    assert (await learner_context()).startswith("Organizations:")


@pytest.mark.parametrize(
    ("user", "summaries", "start", "unchecked"),
    [
        *(
            (user, [PYTHON], "Programs:", "account")
            for user in (
                # First three: a dead session gets 200 with an anonymous user
                {"is_authenticated": False, "id": None, "b2b_organizations": []},
                current_user(id=None),
                current_user(is_authenticated="true"),
                learner_api.LearnerAPIError("get_current_user", 500),
                current_user(b2b_organizations=["not a dict"]),
                current_user(
                    b2b_organizations=[{"name": None, "contracts": [{"name": None}]}]
                ),
                current_user(created_on=12),
                ["not", "a", "dict"],
            )
        ),
        (current_user(), [{"status": "ended"}], "Name: Jane Learner", "courses"),
        (
            learner_api.LearnerAPIError("get_current_user"),
            learner_api.LearnerAPIError("get_enrollments"),
            "Programs:",
            "account, courses",
        ),
    ],
)
async def test_learner_context_reports_a_part_it_could_not_read(
    records, user, summaries, start, unchecked
):
    """A failed, anonymous or malformed part is named as unchecked; the rest shows."""
    # A list side_effect raises an exception item and returns anything else
    records.user.side_effect = [user]
    records.summaries.side_effect = [summaries]

    text = await learner_context()

    assert text.startswith(start)
    assert text.endswith(f"Couldn't check: {unchecked}")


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

    assert (await learner_context()).endswith(
        "Courses: none\n\n"
        "Only active enrollments are shown; a refunded one can still appear as audit."
    )


async def test_learner_context_lists_every_run_of_a_retaken_course(records):
    """A retaken course shows each run, the older first."""
    first = summary(
        "Calculus 1A",
        "course-v1:MITxT+18.01.1x+1T2024",
        "2024-01-10T00:00:00Z",
        "2024-04-30T00:00:00Z",
        "ended",
    )
    records.summaries.return_value = [CALCULUS, first]

    text = await learner_context()

    assert text.index("+1T2024") < text.index("+1T2025")


async def test_learner_context_lists_every_run_by_course_id(records):
    """Every run shows, sorted by course id whatever its status or start."""
    # 12 runs: more than the old cap of 10
    letters = "CADBHEJGLFKI"
    records.summaries.return_value = [
        summary(
            f"Course {letter}",
            f"course-v1:MITxT+{letter}+2026",
            f"2026-{12 - index:02}-01T00:00:00Z",
            None,
            ("in progress", "upcoming")[index % 2],
        )
        for index, letter in enumerate(letters)
    ]

    current = (await learner_context()).split("\n\n")[3].split("\n")

    assert [line.split(" (")[0] for line in current[1:]] == [
        f"- Course {letter}" for letter in sorted(letters)
    ]


@pytest.mark.parametrize("run", [PYTHON, CALCULUS])
async def test_learner_context_never_prints_grades(records, run):
    """No percent or letter, whether or not the run has ended."""
    records.summaries.return_value = [
        {**run, "grade": {"percent": 0.87, "letter": "B", "passed": True}}
    ]

    text = await learner_context()

    assert "87" not in text
    assert ", B" not in text
    # "upgrade" is fine; the word "grade" isn't
    assert not re.search(r"\bgrade\b", text, re.IGNORECASE)


@pytest.mark.parametrize(
    ("run", "grade", "expected"),
    [
        (CALCULUS, {"passed": True}, "ended, passed, self-paced, audit\n"),
        (CALCULUS, {"passed": False}, "ended, not passed, self-paced, audit\n"),
        (CALCULUS, {"passed": None}, "ended, self-paced, audit\n"),
        (CALCULUS, None, "ended, self-paced, audit\n"),
        # Halfway through a course isn't "not passed"
        (PYTHON, {"passed": False}, "in progress, verified, via"),
        (PYTHON, {"passed": True}, "in progress, passed, verified, via"),
        # A run with no end date never ends, so its pass can't wait for that
        ({**PYTHON, "end_date": None}, {"passed": True}, "in progress, passed, "),
    ],
)
async def test_learner_context_says_whether_a_run_was_passed(
    records, run, grade, expected
):
    """A recorded pass always shows; "not passed" waits for the run to end."""
    records.summaries.return_value = [{**run, "grade": grade}]

    assert expected in await learner_context()


@pytest.mark.parametrize(
    ("run", "linked"),
    [
        (PYTHON, True),
        ({**PYTHON, "status": "upcoming"}, True),
        ({**PYTHON, "active": True}, True),
        # Refunded but still in audit: they can still open the course
        ({**PYTHON, "active": True, "change_status": "refunded"}, True),
        ({**PYTHON, "active": False}, False),
        (CALCULUS, False),
    ],
)
async def test_learner_context_links_only_current_courses(records, run, linked):
    """Past and inactive runs get no link, to keep the note short."""
    url = f"https://courses.learn.mit.edu/learn/course/{run['run_id']}/home"
    records.summaries.return_value = [{**run, "course_url": url}]

    assert (f"\n  Course: {url}\n" in await learner_context()) is linked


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


@pytest.mark.parametrize(
    ("programs", "expected"),
    [
        ([], "Programs: none"),
        (
            [
                program(
                    program={"title": "Data", "readable_id": "program-v1:D", "id": 4},
                    enrollment_mode="audit",
                    certificate={"uuid": "x", "link": "/certificate/program/x/"},
                )
            ],
            "Programs:\n"
            "- Data (program-v1:D) audit\n"
            "  Certificate: https://mitxonline.mit.edu/certificate/program/x/",
        ),
    ],
)
async def test_learner_context_lists_programs(records, settings, programs, expected):
    """A program shows its mode; an earned certificate links."""
    settings.LEARNER_API_MITXONLINE_BASE_URL = "https://mitxonline.mit.edu/"
    records.programs.return_value = programs

    assert f"\n\n{expected}\n\n" in await learner_context()


@pytest.mark.parametrize(
    "programs",
    [
        learner_api.LearnerAPIError("get_program_enrollments", 500),
        [{"program": None}],
        # A 200 that isn't a list isn't "no programs"
        None,
        {},
        [{"program": None, "certificate": None, "enrollment_mode": "upgrade"}],
    ],
)
async def test_learner_context_reports_programs_it_could_not_read(records, programs):
    """A failed or malformed program call is named as unchecked; courses still show."""
    records.programs.side_effect = [programs]

    text = await learner_context()

    assert "Programs" not in text.split("Couldn't check")[0]
    assert "Current and upcoming courses:" in text
    assert text.endswith("Couldn't check: programs")


async def test_learner_context_links_a_program_letter_under_its_program(records):
    """A letter for a listed program goes under it, after the certificate."""
    records.certificates.return_value = [program_certificate()]

    text = await learner_context()

    assert (
        "\n\nPrograms:\n"
        "- Universal AI (program-v1:UAI) upgraded\n"
        f"  Program letter: {LETTER_URL}\n\n"
    ) in text
    assert "Program letters:" not in text


@pytest.mark.parametrize(
    ("programs", "program_id"),
    [
        ([program()], 99),
        ([program()], None),
        ([], 3),
        # Two missing ids aren't a match
        ([program(program={"title": "UAI", "readable_id": "program-v1:UAI"})], None),
        # With no programs to match, the letter still shows
        ([learner_api.LearnerAPIError("get_program_enrollments", 500)], 3),
        ([{"program": None}], 3),
    ],
)
async def test_learner_context_lists_a_letter_without_a_program(
    records, programs, program_id
):
    """A letter with no listed program gets its own section, so it isn't lost."""
    if isinstance(programs[0] if programs else None, Exception):
        records.programs.side_effect = programs
    else:
        records.programs.return_value = programs
    records.certificates.return_value = [
        program_certificate(mitxonline_program_id=program_id)
    ]

    text = await learner_context()

    assert (
        f"\n\nProgram letters:\n- Universal AI MicroMasters: {LETTER_URL}\n\n" in text
    )
    assert text.count(LETTER_URL) == 1


async def test_learner_context_shows_every_letter_once(records):
    """Tracks of one program each have a letter; an unmatched one is still listed."""
    records.certificates.return_value = [
        program_certificate(program_letter_share_url="https://learn.test/a/view"),
        program_certificate(
            program_letter_share_url="https://learn.test/b/view",
            mitxonline_program_id=None,
        ),
        program_certificate(program_letter_share_url="https://learn.test/c/view"),
    ]

    assert (
        "- Universal AI (program-v1:UAI) upgraded\n"
        "  Program letter: https://learn.test/a/view\n"
        "  Program letter: https://learn.test/c/view\n"
        "\n"
        "Program letters:\n"
        "- Universal AI MicroMasters: https://learn.test/b/view\n\n"
    ) in await learner_context()


async def test_learner_context_names_a_letter_without_a_title(records):
    """MIT Learn stores a missing title as an empty string."""
    records.certificates.return_value = [
        program_certificate(program_title="", mitxonline_program_id=None)
    ]

    assert f"- Unnamed program: {LETTER_URL}\n" in await learner_context()


async def test_learner_context_skips_a_certificate_without_a_letter(records):
    """Programs that never ran on MicroMasters have a certificate but no letter."""
    records.certificates.return_value = [
        program_certificate(program_letter_share_url=None)
    ]

    text = await learner_context()

    assert "letter" not in text
    assert "Couldn't check" not in text


@pytest.mark.parametrize("program_id", [3, 99])
async def test_learner_context_keeps_certificate_personal_data_out(records, program_id):
    """The certificate also carries the learner's address, gender and more."""
    records.certificates.return_value = [
        program_certificate(mitxonline_program_id=program_id)
    ]

    text = await learner_context()

    assert LETTER_URL in text
    assert "private" not in text.lower()


@pytest.mark.parametrize(
    "certificates",
    [
        learner_api.LearnerAPIError("get_program_certificates", 500),
        # A 200 that isn't a list isn't "no letters"
        None,
        {},
        ["not a dict"],
        [{"program_letter_share_url": LETTER_URL}],
        [program_certificate(program_letter_share_url=5)],
    ],
)
async def test_learner_context_reports_letters_it_could_not_read(records, certificates):
    """A failed or malformed letter call is named as unchecked; programs still show."""
    records.certificates.side_effect = [certificates]

    text = await learner_context()

    assert "- Universal AI (program-v1:UAI) upgraded\n" in text
    assert "Current and upcoming courses:" in text
    assert text.endswith("Couldn't check: program letters")


@pytest.mark.parametrize(
    ("contract_id", "user", "expected"),
    [
        (7, current_user(), "verified, via contract Acme 2026 cohort\n"),
        (8, current_user(), "verified, via Acme Corp contract 8\n"),
        # A contract with no name falls back to its organization
        (
            7,
            current_user(b2b_organizations=[{**ACME, "contracts": [{"id": 7}]}]),
            "verified, via Acme Corp contract 7\n",
        ),
        # and doesn't hide the other contracts' names
        (
            7,
            current_user(b2b_organizations=[{**BETA, "contracts": [{"id": 9}]}, ACME]),
            "verified, via contract Acme 2026 cohort\n",
        ),
        # An org with no contract list keeps the other orgs' contract names
        (
            7,
            current_user(b2b_organizations=[{**BETA, "contracts": None}, ACME]),
            "verified, via contract Acme 2026 cohort\n",
        ),
        (8, learner_api.LearnerAPIError("get_current_user"), "via B2B contract 8\n"),
        (None, current_user(), "in progress, verified\n"),
    ],
)
async def test_learner_context_names_the_contract_a_course_came_through(
    records, contract_id, user, expected
):
    """An ended contract still names its organization; with no account, its id."""
    records.user.side_effect = [user]
    records.summaries.return_value = [{**PYTHON, "b2b_contract_id": contract_id}]

    assert expected in await learner_context()


@pytest.mark.parametrize(
    ("mode", "upgradable", "deadline", "expected"),
    [
        (
            "audit",
            True,
            "2999-01-15T04:59:00Z",
            "audit, can upgrade until 2999-01-15 04:59:00 UTC",
        ),
        ("audit", True, None, "audit, can upgrade\n"),
        (
            "audit",
            False,
            "2020-11-01T00:00:00Z",
            "audit, upgrade closed 2020-11-01 00:00:00 UTC",
        ),
        ("audit", False, "2999-01-15T00:00:00Z", "audit, can't upgrade\n"),
        ("audit", False, None, "audit, can't upgrade\n"),
        ("audit", None, None, "in progress, audit\n"),
        ("verified", True, None, "in progress, verified\n"),
    ],
)
async def test_learner_context_says_whether_an_audit_learner_can_upgrade(
    records, mode, upgradable, deadline, expected
):
    """Only audit runs get an upgrade note; a missing is_upgradable gets none."""
    records.summaries.return_value = [
        {
            **PYTHON,
            "enrollment_mode": mode,
            "is_upgradable": upgradable,
            "upgrade_deadline": deadline,
            "b2b_contract_id": None,
        }
    ]

    assert expected in await learner_context()


async def test_learner_context_reads_the_course_details_from_mitxonline(mocker):
    """
    Self-paced, the upgrade window and the contract come from the v3 enrollment.
    An older MITx Online sends no active, so the old caveat stays.
    """
    mocker.patch.object(learner_api, "get_current_user", return_value=current_user())
    mocker.patch.object(learner_api, "get_program_enrollments", return_value=[])
    mocker.patch.object(learner_api, "get_program_certificates", return_value=[])
    mocker.patch.object(
        learner_api,
        "get_enrollments",
        return_value=[
            v3_enrollment(
                "Py",
                "course-v1:MITxT+6.00.1x+3T2026",
                "2026-09-01T00:00:00Z",
                "2999-12-15T00:00:00Z",
                {
                    "is_self_paced": True,
                    "is_upgradable": True,
                    "upgrade_deadline": "2999-01-15T00:00:00Z",
                },
                b2b_contract_id=7,
                b2b_organization_id=1,
            )
        ],
    )

    assert (await learner_context()).endswith(
        "in progress, self-paced, audit, can upgrade until 2999-01-15 00:00:00 UTC, "
        f"via contract Acme 2026 cohort\n\n{ONLY_ACTIVE}"
    )


async def test_learner_context_shows_enrollment_history_from_mitxonline(
    mocker, settings
):
    """Inactive runs get their own block; lines add first-enrolled and issue dates."""
    settings.LEARNER_API_MITXONLINE_BASE_URL = "https://mitxonline.mit.edu/"
    mocker.patch.object(learner_api, "get_current_user", return_value=current_user())
    mocker.patch.object(learner_api, "get_program_enrollments", return_value=[])
    mocker.patch.object(learner_api, "get_program_certificates", return_value=[])
    enrollments = mocker.patch.object(
        learner_api,
        "get_enrollments",
        return_value=[
            v3_enrollment(
                "Calculus 1A",
                "course-v1:MITxT+18.01.1x+1T2025",
                "2025-01-10T00:00:00Z",
                "2025-04-30T00:00:00Z",
                grades=[{"grade": 0.9, "passed": True, "grade_percent": 90}],
                active=True,
                change_status=None,
                enrolled_on="2024-12-01T09:30:00Z",
                certificate={
                    "uuid": "abc",
                    "link": "/certificate/abc/",
                    "issue_date": "2025-05-02T12:00:00Z",
                },
            ),
            # Its run is still upgradable, but the enrollment no longer counts
            v3_enrollment(
                "Linear Algebra",
                "course-v1:MITxT+18.06x+1T2026",
                "2026-02-01T00:00:00Z",
                "2999-05-30T00:00:00Z",
                {"is_upgradable": True, "upgrade_deadline": "2999-01-15T00:00:00Z"},
                active=False,
                change_status="unenrolled",
                enrolled_on="2026-01-15T00:00:00Z",
            ),
            v3_enrollment(
                "Py",
                "course-v1:MITxT+6.00.1x+3T2026",
                "2026-09-01T00:00:00Z",
                "2999-12-15T00:00:00Z",
                {"courseware_url": "https://courses.example.com/py/home"},
                enrollment_mode="verified",
                active=True,
                change_status=None,
                enrolled_on="2026-08-20T10:00:00Z",
            ),
        ],
    )

    assert (await learner_context()).endswith(
        "Programs: none\n"
        "\n"
        "Current and upcoming courses:\n"
        "- Py (course-v1:MITxT+6.00.1x+3T2026) 2026-09-01 to 2999-12-15, "
        "in progress, verified, first enrolled 2026-08-20\n"
        "  Course: https://courses.example.com/py/home\n"
        "\n"
        "Past courses:\n"
        "- Calculus 1A (course-v1:MITxT+18.01.1x+1T2025) 2025-01-10 to 2025-04-30, "
        "ended, passed, audit, first enrolled 2024-12-01, "
        "certificate issued 2025-05-02\n"
        "  Certificate: https://mitxonline.mit.edu/certificate/abc/\n"
        "\n"
        "Unenrolled, refunded or moved:\n"
        "- Linear Algebra (course-v1:MITxT+18.06x+1T2026) 2026-02-01 to 2999-05-30, "
        "in progress, audit, unenrolled, first enrolled 2026-01-15\n"
        "\n"
        "Only active program enrollments are shown. A refunded program, or an "
        "older course refund, can still appear as plain audit."
    )
    enrollments.assert_called_once_with(include_inactive=True)


@pytest.mark.parametrize(
    ("active", "change_status", "heading", "details"),
    [
        # They can buy the upgrade again
        (
            True,
            "refunded",
            "Current and upcoming courses:",
            "refunded, now audit, can upgrade until 2999-01-15 04:59:00 UTC",
        ),
        # The upgrade goes with the run they moved to
        (True, "deferred", "Current and upcoming courses:", "deferred, now audit"),
        (False, "unenrolled", "Unenrolled, refunded or moved:", "audit, unenrolled"),
        (False, None, "Unenrolled, refunded or moved:", "audit"),
    ],
)
async def test_learner_context_describes_a_changed_enrollment(
    records, active, change_status, heading, details
):
    """A refund or deferral can leave a run active in audit; inactive runs never upgrade."""
    records.summaries.return_value = [
        {
            **PYTHON,
            "active": active,
            "change_status": change_status,
            "enrollment_mode": "audit",
            "is_upgradable": True,
            "upgrade_deadline": "2999-01-15T04:59:00Z",
            "b2b_contract_id": None,
        }
    ]

    assert (
        f"\n\n{heading}\n"
        "- Intro to Python (course-v1:MITxT+6.00.1x+3T2026) 2026-09-01 to 2026-12-15, "
        f"in progress, {details}\n\n"
    ) in await learner_context()


@pytest.mark.parametrize(
    ("programs", "summaries", "caveat"),
    [
        ([program()], learner_api.LearnerAPIError("get_enrollments"), ONLY_ACTIVE),
        (learner_api.LearnerAPIError("get_program_enrollments"), [PYTHON], ONLY_ACTIVE),
        (
            learner_api.LearnerAPIError("get_program_enrollments"),
            learner_api.LearnerAPIError("get_enrollments"),
            None,
        ),
        # Rows with active mean inactive course enrollments were listed too
        ([program()], [{**PYTHON, "active": True}], ONLY_ACTIVE_PROGRAMS),
        (
            learner_api.LearnerAPIError("get_program_enrollments"),
            [{**PYTHON, "active": True}],
            OLDER_COURSE_REFUNDS,
        ),
    ],
)
async def test_learner_context_says_what_the_lists_leave_out(
    records, programs, summaries, caveat
):
    """Active-only lists, and refunds MITx Online doesn't mark, get a caveat."""
    records.programs.side_effect = [programs]
    records.summaries.side_effect = [summaries]

    sections = (await learner_context()).split("\n\n")

    caveats = (ONLY_ACTIVE, ONLY_ACTIVE_PROGRAMS, OLDER_COURSE_REFUNDS)
    assert [s for s in sections if s in caveats] == ([caveat] if caveat else [])


@pytest.mark.parametrize(
    ("mode", "label"),
    [
        ("upgrade", "upgraded"),
        ("verified", "verified (old mode, not upgraded)"),
        ("audit", "audit"),
    ],
)
async def test_learner_context_names_the_program_mode(records, mode, label):
    """An "upgrade" program was bought or granted; an old "verified" one wasn't."""
    records.programs.return_value = [program(enrollment_mode=mode)]

    assert f"- Universal AI (program-v1:UAI) {label}\n" in await learner_context()


async def test_learner_context_leaves_the_upgrade_off_ended_runs(records):
    """The dashboard stops offering an upgrade once a run ends, so the note does too."""
    records.summaries.return_value = [
        {**CALCULUS, "is_upgradable": True, "upgrade_deadline": None}
    ]

    assert "ended, self-paced, audit\n" in await learner_context()


@pytest.mark.parametrize(
    ("issued", "expected"),
    [
        (None, "audit, certificate earned\n"),
        ("2025-05-02T23:00:00Z", "audit, certificate issued 2025-05-02\n"),
    ],
)
async def test_learner_context_says_certificate_earned_only_without_a_link(
    records, issued, expected
):
    """The link line already says it; the issue date says it too, when known."""
    records.summaries.return_value = [
        {**CALCULUS, "certificate_url": None, "certificate_issue_date": issued}
    ]

    assert expected in await learner_context()
