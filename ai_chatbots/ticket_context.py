"""
What MITx Online knows about the learner, as plain text for support agents.

The text is for the Zendesk ticket only. Like the records it comes from, it
never goes in LangGraph state, config, model input, logs or traces (see
learner_api).
"""

import asyncio
import logging
from datetime import UTC, datetime

from ai_chatbots import learner_api, tools

log = logging.getLogger(__name__)

# MITx Online's v3 enrollments endpoint returns active enrollments only
ONLY_ACTIVE = "Only active enrollments; unenrolled and refunded ones aren't shown."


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
    """Map the account's active contracts, and its organizations' names, by id."""
    contracts, organizations = {}, {}
    for organization in user["b2b_organizations"]:
        organizations[organization["id"]] = organization["name"]
        for contract in organization["contracts"]:
            contracts[contract["id"]] = contract
    return contracts, organizations


def _programs(enrollments: list[dict], contracts: dict) -> list[str]:
    if not enrollments:
        return ["Programs: none"]
    lines = ["Programs:"]
    for enrollment in enrollments:
        program, certificate = enrollment["program"], enrollment["certificate"]
        # v3 doesn't say which contract a program came through, only which
        # active contracts include it
        contract = next(
            (
                contract["name"]
                for contract in contracts.values()
                if program["id"] in (contract.get("programs") or [])
            ),
            "",
        )
        details = [
            enrollment["enrollment_mode"],
            "certificate earned" if certificate else "",
            f"in contract {contract}" if contract else "",
        ]
        lines.append(
            f"- {program['title']} ({program['readable_id']}) "
            + ", ".join(detail for detail in details if detail)
        )
        if url := tools._certificate_url(certificate):  # noqa: SLF001
            lines.append(f"  Certificate: {url}")
    return ["\n".join(lines)]


def _upgrade(summary: dict) -> str:
    # Older MITx Online payloads have no is_upgradable
    if summary["enrollment_mode"] != "audit" or summary["is_upgradable"] is None:
        return ""
    # The time too: a deadline at midnight UTC closes as that date starts
    deadline = _timestamp(summary["upgrade_deadline"])
    if summary["is_upgradable"]:
        return f"can upgrade until {deadline}" if deadline else "can upgrade"
    closes = tools._parse_date(summary["upgrade_deadline"])  # noqa: SLF001
    if closes and closes < datetime.now(tz=UTC):
        return f"upgrade closed {deadline}"
    # The run isn't live, or has no upgrade product or verified mode
    # (the payload doesn't say which)
    return "can't upgrade"


def _via(summary: dict, contracts: dict, organizations: dict) -> str:
    contract_id = summary["b2b_contract_id"]
    if contract_id is None:
        return ""
    if contract_id in contracts:
        return f"via contract {contracts[contract_id]['name']}"
    # The account lists active contracts only
    if organization := organizations.get(summary["b2b_organization_id"]):
        return f"via {organization}, contract no longer active"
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


def _course_block(heading: str, summaries: list[dict], b2b: tuple) -> str:
    lines = [heading]
    for summary in _in_order(summaries):
        details = [
            _date_range(summary["start_date"], summary["end_date"]),
            summary["status"],
            "self-paced" if summary["self_paced"] else "",
            summary["enrollment_mode"],
            _upgrade(summary),
            "certificate earned" if summary["certificate_earned"] else "",
            _via(summary, *b2b),
        ]
        lines.append(
            f"- {summary['course_title']} ({summary['run_id']}) "
            + ", ".join(detail for detail in details if detail)
        )
        if summary["certificate_url"]:
            lines.append(f"  Certificate: {summary['certificate_url']}")
    return "\n".join(lines)


def _courses(summaries: list[dict], b2b: tuple) -> list[str]:
    if not summaries:
        return ["Courses: none", ONLY_ACTIVE]
    current = [s for s in summaries if s["status"] in ("in progress", "upcoming")]
    past = [s for s in summaries if s["status"] == "ended"]
    blocks = [
        _course_block(heading, runs, b2b)
        for heading, runs in (
            ("Current and upcoming courses:", current),
            ("Past courses:", past),
        )
        if runs
    ]
    return [*blocks, ONLY_ACTIVE]


def _part(build, result, *args) -> list[str] | None:
    """Build one part's sections, or None if its call failed or is malformed."""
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
    Describe the signed-in learner's MITx Online account, organizations and
    active program and course enrollments for a support agent. No grades.

    Call it with the learner's session (see _add_learner_note_later). Never
    raises: a part that can't be read becomes a "Couldn't check" line.
    """
    # Nobody waits on this, so no deadline beyond each request's own timeout
    user, summaries, programs = await asyncio.gather(
        learner_api.get_current_user(),
        tools._summaries(),  # noqa: SLF001
        learner_api.get_program_enrollments(),
        return_exceptions=True,
    )
    try:
        b2b = _b2b(user)
    except Exception:  # noqa: BLE001
        # The account part already reports a failed or malformed user
        b2b = ({}, {})
    parts = {
        "account": _part(_account, user),
        "programs": _part(_programs, programs, b2b[0]),
        "courses": _part(_courses, summaries, b2b),
    }
    sections = [section for part in parts.values() for section in part or [] if section]
    unchecked = [name for name, part in parts.items() if part is None]
    if unchecked:
        sections.append(f"Couldn't check: {', '.join(unchecked)}")
    # A blank line between sections, so the note is easier to scan
    return "\n\n".join(sections)
