"""
What MITx Online knows about the learner, and their MIT Learn program letters,
as plain text for support agents.

The text is for the Zendesk ticket only. Like the records it comes from, it
never goes in LangGraph state, config, model input, logs or traces (see
learner_api).
"""

import asyncio
import logging
from datetime import UTC, datetime

from ai_chatbots import learner_api, tools

log = logging.getLogger(__name__)

# An older MITx Online lists active course enrollments only, with no active field
ONLY_ACTIVE = (
    "Only active enrollments are shown; a refunded one can still appear as audit."
)
# MITx Online's v3 program enrollments list returns active ones only, with no
# change_status. Course refunds into audit are marked since mitxonline#4026
ONLY_ACTIVE_PROGRAMS = (
    "Only active program enrollments are shown. A refunded program, or an older "
    "course refund, can still appear as plain audit."
)
OLDER_COURSE_REFUNDS = "An older course refund can still appear as plain audit."
# MITx Online's program modes: "upgrade" is upgraded (bought, through a B2B
# contract, or by the old auto-upgrade); "verified" is an old value it no
# longer treats as upgraded
PROGRAM_MODES = {"upgrade": "upgraded", "verified": "verified (old mode, not upgraded)"}


def _date(value) -> str:
    parsed = tools._parse_date(value)  # noqa: SLF001
    return parsed.astimezone(UTC).date().isoformat() if parsed else ""


def _timestamp(value) -> str:
    parsed = tools._parse_date(value)  # noqa: SLF001
    return parsed.astimezone(UTC).strftime("%Y-%m-%d %H:%M:%S UTC") if parsed else ""


def _date_range(start, end) -> str:
    start, end = _date(start), _date(end)
    if start and end:
        return f"{start} to {end}"
    if start:
        return f"from {start}"
    return f"until {end}" if end else ""


def _account(user) -> list[str] | None:
    # A dead session gets 200 with an anonymous user, not an error
    if not (
        isinstance(user, dict)
        and user.get("is_authenticated") is True
        and user.get("id") is not None
    ):
        return None
    # Names the signed-in account, which may differ from the ticket's requester
    lines = [
        f"{label}: {user[field]}"
        for label, field in (
            ("Name", "name"),
            ("Email", "email"),
            # MITx Online fills username from edx_username, not the Learn username
            ("edX username", "username"),
        )
        if user.get(field)
    ]
    # MITx Online's global_id is the learner's Keycloak user id (sub)
    if global_id := user.get("global_id"):
        lines.append(f"Keycloak id: {global_id}")
    if created := _timestamp(user.get("created_on")):
        lines.append(f"Account created: {created}")
    # The country MITx Online checks for country-blocked courses
    if country := (user.get("legal_address") or {}).get("country"):
        lines.append(f"Country: {country}")
    organizations = user.get("b2b_organizations") or []
    org_lines = ["Organizations:" if organizations else "Organizations: none"]
    for organization in organizations:
        contracts = []
        for contract in organization.get("contracts") or []:
            dates = _date_range(
                contract.get("contract_start"), contract.get("contract_end")
            )
            contracts.append(
                f"{contract['name']} ({dates})" if dates else contract["name"]
            )
        org_lines.append(
            f"- {organization['name']}: {'; '.join(contracts) or 'no active contract'}"
        )
    return ["\n".join(lines), "\n".join(org_lines)]


def _b2b(user) -> tuple[dict, dict]:
    """Map the account's active contracts' and organizations' names by id."""
    contracts, organizations = {}, {}
    # A nameless entry is skipped, so it doesn't hide the others' names
    for organization in user.get("b2b_organizations") or []:
        if organization.get("name"):
            organizations[organization.get("id")] = organization["name"]
        for contract in organization.get("contracts") or []:
            if contract.get("name"):
                contracts[contract.get("id")] = contract["name"]
    return contracts, organizations


def _letters(certificates: list[dict]) -> list[dict]:
    """Keep each program letter's link, title and program; drop personal data."""
    if not isinstance(certificates, list):
        raise TypeError(type(certificates).__name__)
    letters = [
        {
            "url": certificate["program_letter_share_url"],
            # MIT Learn stores a missing title as an empty string
            "title": certificate["program_title"] or "Unnamed program",
            "program_id": certificate["mitxonline_program_id"],
        }
        for certificate in certificates
        # Only MicroMasters programs have letters
        if certificate["program_letter_share_url"]
    ]
    if not all(isinstance(letter["url"], str) for letter in letters):
        msg = "program letter link is not text"
        raise TypeError(msg)
    return letters


def _programs(enrollments: list[dict], letters: list[dict]) -> list[str]:
    # A 200 that isn't a list would otherwise read as "no programs"
    if not isinstance(enrollments, list):
        raise TypeError(type(enrollments).__name__)
    if not enrollments:
        return ["Programs: none"]
    lines = ["Programs:"]
    # No contract: v3 doesn't say which one a program enrollment came through
    for enrollment in enrollments:
        summary = tools._program_enrollment_summary(enrollment)  # noqa: SLF001
        # The summary fills gaps with None; a gap here means the record is bad
        if not (summary["program_title"] and summary["program_id"]):
            msg = "incomplete program enrollment"
            raise ValueError(msg)
        mode = enrollment["enrollment_mode"]
        details = [
            PROGRAM_MODES.get(mode, mode),
            # The link line below says it, when there is one
            "certificate earned"
            if summary["certificate_earned"] and not summary["certificate_url"]
            else "",
        ]
        lines.append(
            f"- {summary['program_title']} ({summary['program_id']}) "
            + ", ".join(detail for detail in details if detail)
        )
        if summary["certificate_url"]:
            lines.append(f"  Certificate: {summary['certificate_url']}")
        program_id = enrollment["program"].get("id")
        lines.extend(
            f"  Program letter: {letter['url']}"
            for letter in letters
            if program_id is not None and letter["program_id"] == program_id
        )
    return ["\n".join(lines)]


def _other_letters(letters: list[dict], programs: list[str] | None) -> list[str]:
    """List the letters that no program line shows, so none is lost."""
    shown = "\n".join(programs or [])
    lines = [
        f"- {letter['title']}: {letter['url']}"
        for letter in letters
        if letter["url"] not in shown
    ]
    return ["\n".join(["Program letters:", *lines])] if lines else []


def _upgrade(summary: dict) -> str:
    # The run fields describe the run, so they can still offer an upgrade to an
    # inactive enrollment, or to one deferred to another run
    if (
        summary["active"] is False
        or summary["change_status"] == "deferred"
        or summary["enrollment_mode"] != "audit"
        # The dashboard stops offering an upgrade once a run ends
        or summary["status"] == "ended"
        or summary["is_upgradable"] is None
    ):
        return ""
    # The time too: a deadline at midnight UTC closes as that date starts
    deadline = _timestamp(summary["upgrade_deadline"])
    if summary["is_upgradable"]:
        return f"can upgrade until {deadline}" if deadline else "can upgrade"
    # is_upgradable already checks the deadline; a passed one says why it's false
    closes = tools._parse_date(summary["upgrade_deadline"])  # noqa: SLF001
    if closes and closes < datetime.now(tz=UTC):
        return f"upgrade closed {deadline}"
    # Otherwise the run isn't live, or has no upgrade product or verified mode
    return "can't upgrade"


def _via(summary: dict, contracts: dict, organizations: dict) -> str:
    contract_id = summary["b2b_contract_id"]
    if contract_id is None:
        return ""
    if contract_id in contracts:
        return f"via contract {contracts[contract_id]}"
    # The account lists only active contracts the learner is in, so a missing
    # one may have ended or dropped them; the note doesn't guess which
    if organization := organizations.get(summary["b2b_organization_id"]):
        return f"via {organization} contract {contract_id}"
    return f"via B2B contract {contract_id}"


def _in_order(summaries: list[dict]) -> list[dict]:
    """By course id, then each course's runs oldest first."""
    oldest = datetime.min.replace(tzinfo=UTC)
    return sorted(
        summaries,
        key=lambda summary: (
            summary["course_id"] or summary["run_id"],
            tools._parse_date(summary["start_date"]) or oldest,  # noqa: SLF001
        ),
    )


def _mode(summary: dict) -> str:
    mode, change = summary["enrollment_mode"], summary["change_status"]
    # A refund or a deferral can leave the enrollment active, in audit
    if change and summary["active"] is not False:
        return f"{change}, now {mode}"
    return ", ".join(filter(None, (mode, change)))


def _result(summary: dict) -> str:
    passed = (summary["grade"] or {}).get("passed")
    if passed:
        return "passed"
    # Before the run ends, a failing grade could just mean not finished
    return "not passed" if passed is False and summary["status"] == "ended" else ""


def _certificate(summary: dict) -> str:
    if issued := _date(summary["certificate_issue_date"]):
        return f"certificate issued {issued}"
    # The link line below says it, when there is one
    if summary["certificate_earned"] and not summary["certificate_url"]:
        return "certificate earned"
    return ""


def _course_block(heading: str, summaries: list[dict], b2b: tuple) -> str:
    lines = [heading]
    for summary in _in_order(summaries):
        enrolled = _date(summary["enrolled_on"])
        details = [
            _date_range(summary["start_date"], summary["end_date"]),
            summary["status"],
            _result(summary),
            "self-paced" if summary["self_paced"] else "",
            _mode(summary),
            _upgrade(summary),
            # Re-enrolling keeps the first date, so it isn't the latest one
            f"first enrolled {enrolled}" if enrolled else "",
            _certificate(summary),
            _via(summary, *b2b),
        ]
        lines.append(
            f"- {summary['course_title']} ({summary['run_id']}) "
            + ", ".join(detail for detail in details if detail)
        )
        # Current courses only, to keep the note short; the run id is on every line
        is_current = summary["status"] != "ended" and summary["active"] is not False
        if is_current and summary["course_url"]:
            lines.append(f"  Course: {summary['course_url']}")
        if summary["certificate_url"]:
            lines.append(f"  Certificate: {summary['certificate_url']}")
    return "\n".join(lines)


def _courses(summaries: list[dict], b2b: tuple) -> list[str]:
    if not summaries:
        return ["Courses: none"]
    inactive = [s for s in summaries if s["active"] is False]
    active = [s for s in summaries if s["active"] is not False]
    current = [s for s in active if s["status"] in ("in progress", "upcoming")]
    past = [s for s in active if s["status"] == "ended"]
    return [
        _course_block(heading, runs, b2b)
        for heading, runs in (
            ("Current and upcoming courses:", current),
            ("Past courses:", past),
            ("Unenrolled, refunded or moved:", inactive),
        )
        if runs
    ]


def _part(build, result, *args):
    """Build one part from a call's result, or None if it failed or is malformed."""
    if isinstance(result, BaseException):
        # learner_api already logs its own failures
        if not isinstance(result, learner_api.LearnerAPIError):
            log.warning("Learner context call failed: %s", type(result).__name__)
        return None
    try:
        return build(result, *args)
    except Exception as error:  # noqa: BLE001
        log.warning("Learner context %s: %s", build.__name__, type(error).__name__)
        return None


async def learner_context() -> str:
    """
    Describe the signed-in learner's MITx Online account, organizations,
    active program enrollments and course enrollments (inactive ones too), and
    their MIT Learn program letters, for a support agent. No grades, only
    passed or not passed.

    Call it with the learner's session (see _add_learner_note_later). Never
    raises: a part that can't be read becomes a "Couldn't check" line.
    """
    # Nobody waits on this, so no deadline beyond each request's own timeout
    user, summaries, programs, certificates = await asyncio.gather(
        learner_api.get_current_user(),
        tools._summaries(include_inactive=True),  # noqa: SLF001
        learner_api.get_program_enrollments(),
        learner_api.get_program_certificates(),
        return_exceptions=True,
    )
    # A failed or malformed user is reported by the account part
    b2b = _part(_b2b, user) or ({}, {})
    letters = _part(_letters, certificates)
    program_part = _part(_programs, programs, letters or [])
    parts = {
        "account": _part(_account, user),
        "programs": program_part,
        "program letters": None
        if letters is None
        else _other_letters(letters, program_part),
        "courses": _part(_courses, summaries, b2b),
    }
    sections = [section for part in parts.values() for section in part or [] if section]
    # Rows with active mean the inactive ones were listed too. An empty list
    # can't say, and from an older MITx Online it may still hide inactive ones
    if parts["courses"] is not None and any(s["active"] is not None for s in summaries):
        sections.append(
            OLDER_COURSE_REFUNDS if parts["programs"] is None else ONLY_ACTIVE_PROGRAMS
        )
    elif parts["programs"] is not None or parts["courses"] is not None:
        sections.append(ONLY_ACTIVE)
    unchecked = [name for name, part in parts.items() if part is None]
    if unchecked:
        sections.append(f"Couldn't check: {', '.join(unchecked)}")
    # A blank line between sections, so the note is easier to scan
    return "\n\n".join(sections)
