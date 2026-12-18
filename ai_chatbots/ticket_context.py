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
            ("Username", "username"),
        )
        if user.get(field)
    ]
    lines.append(f"MITx Online user id: {user['id']}")
    # MITx Online's global_id is the learner's Keycloak user id (sub)
    if global_id := user.get("global_id"):
        lines.append(f"Keycloak id: {global_id}")
    if created := _date(user.get("created_on")):
        lines.append(f"MITx Online account created: {created}")
    organizations = user.get("b2b_organizations") or []
    if not organizations:
        return [*lines, "Organizations: none"]
    lines.append("Organizations:")
    for organization in organizations:
        contracts = []
        for contract in organization.get("contracts") or []:
            dates = _date_range(
                contract.get("contract_start"), contract.get("contract_end")
            )
            contracts.append(
                f"{contract['name']} ({dates})" if dates else contract["name"]
            )
        lines.append(
            f"- {organization['name']}: {'; '.join(contracts) or 'no active contract'}"
        )
    return lines


def _in_order(summaries: list[dict]) -> list[dict]:
    """In-progress runs first, then upcoming; newest start first within each."""
    oldest = datetime.min.replace(tzinfo=UTC)
    newest_first = sorted(
        summaries,
        key=lambda summary: tools._parse_date(summary["start_date"]) or oldest,  # noqa: SLF001
        reverse=True,
    )
    return sorted(newest_first, key=lambda summary: summary["status"] != "in progress")


def _course_lines(heading: str, summaries: list[dict]) -> list[str]:
    if not summaries:
        return []
    lines = [heading]
    for summary in _in_order(summaries):
        details = [
            _date_range(summary["start_date"], summary["end_date"]),
            summary["status"],
            summary["enrollment_mode"],
            "certificate earned" if summary["certificate_earned"] else "",
        ]
        lines.append(
            f"- {summary['course_title']} ({summary['run_id']}) "
            + ", ".join(detail for detail in details if detail)
        )
    return lines


def _courses(summaries: list[dict]) -> list[str]:
    if not summaries:
        return ["Courses: none", ONLY_ACTIVE]
    current = [s for s in summaries if s["status"] in ("in progress", "upcoming")]
    past = [s for s in summaries if s["status"] == "ended"]
    return [
        *_course_lines("Current and upcoming courses:", current),
        *_course_lines("Past courses:", past),
        ONLY_ACTIVE,
    ]


def _failed(result) -> bool:
    if not isinstance(result, BaseException):
        return False
    # learner_api already logs its own failures
    if not isinstance(result, learner_api.LearnerAPIError):
        log.warning("Learner context call failed: %s", type(result).__name__)
    return True


def _part(build, result) -> list[str] | None:
    """Build one part's lines, or None if its call failed or its answer is malformed."""
    if _failed(result):
        return None
    try:
        return build(result)
    except Exception as error:  # noqa: BLE001
        log.warning("Learner context %s: %s", build.__name__, type(error).__name__)
        return None


async def learner_context() -> str:
    """
    Describe the signed-in learner's MITx Online account, organizations and
    active enrollments for a support agent. No grades.

    Returns "" without a learner session. Never raises: a part that can't be
    read becomes a "Couldn't check" line.
    """
    if not learner_api.has_learner_session():
        return ""
    try:
        # Nobody waits on this, so no deadline beyond each request's own timeout
        user, summaries = await asyncio.gather(
            learner_api.get_current_user(),
            tools._summaries(),  # noqa: SLF001
            return_exceptions=True,
        )
        parts = {
            "account": _part(_account, user),
            "courses": _part(_courses, summaries),
        }
        lines = [line for part in parts.values() for line in part or []]
        unchecked = [name for name, part in parts.items() if part is None]
        if unchecked:
            lines.append(f"Couldn't check: {', '.join(unchecked)}")
        return "\n".join(lines)
    except Exception as error:  # noqa: BLE001
        log.warning("Learner context failed: %s", type(error).__name__)
        return "Couldn't check: account, courses"
