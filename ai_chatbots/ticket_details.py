"""
The details a support ticket type needs before engineering can act on it.

Each detail is a pick-one question the decision model answers about the
learner's own words. The wording learners read lives here too, so a test pins
every word. Which details a type needs is set per type in the admin.
"""

import logging
import re
from dataclasses import dataclass
from typing import NamedTuple
from urllib.parse import urlsplit

from django.conf import settings

from ai_chatbots.learner_api import COURSE_KEY_RE

log = logging.getLogger(__name__)

NOT_APPLICABLE = "Isn't about something broken or not working"
# The transcript finds the question by this opening, so it must not change
# while threads asked with it are open.
SUPPORT_DETAILS_OPENING = "To help our team look into this:"


@dataclass(frozen=True)
class Detail:
    question: str
    options: dict[str, str]
    # Options that mean the learner already gave this detail.
    given: frozenset[str]
    ask: str
    confirm: str = ""


DETAILS: dict[str, Detail] = {
    "course": Detail(
        question="Does the learner say which course or program this is about?",
        options={
            # The examples matter: without them Decision-1.1 read "In 6.86x
            # the video…" as not naming the course.
            "names_it": (
                "Names the course or program: a title, a course number such as "
                "6.86x, 18.01 or 6.00.1x, or a nickname staff could find"
            ),
            "about_a_course_unnamed": (
                "Is about one course or program but gives no title or course number"
            ),
            "not_course_specific": (
                "Is about their account, sign-in or the whole site, not one course "
                "or program"
            ),
            "not_applicable": NOT_APPLICABLE,
        },
        given=frozenset({"names_it", "not_course_specific"}),
        ask="Which course is this about?",
        confirm="Is this about **{course}**?",
    ),
    "symptom": Detail(
        question="Does the learner say what they see when it goes wrong?",
        options={
            "quotes_error_text": "Quotes or copies an error message or code they see",
            "describes_what_appears": (
                "Says exactly what appears on screen, such as a blank page, a "
                "spinner or a greyed-out button"
            ),
            "only_says_it_fails": (
                "Only says something doesn't work, without saying what they see"
            ),
            "not_applicable": NOT_APPLICABLE,
        },
        # A precise description of the screen counts as having the error.
        given=frozenset({"quotes_error_text", "describes_what_appears"}),
        ask=(
            "If there's an error message, paste it here. It can help our team "
            "diagnose it better."
        ),
    ),
}


def details_for(row) -> tuple[str, ...]:
    """Return the details a ticket type needs, in its admin order."""
    keys = row.required_details or []
    # Possible after a release drops a key, or from a script: .update() skips
    # clean(). One bad row must not stop routing for every type.
    if not isinstance(keys, list):
        log.warning("Unknown ticket detail key=%s type=%s", keys, row.key)
        return ()
    known = []
    for key in keys:
        if isinstance(key, str) and key in DETAILS:
            known.append(key)
        else:
            log.warning("Unknown ticket detail key=%s type=%s", key, row.key)
    return tuple(known)


def given_probability(result, key: str) -> float | None:
    """
    Return how likely the learner's text gives this detail, or None when the
    model sent no probabilities for it.

    Sums the given options: 0.45 "quotes it" plus 0.40 "describes it" is a sure
    "given" even though neither option alone passes the cutoff.
    """
    # Read after routing's guard on the model call, so a malformed response
    # must not raise here: that would stop the ticket from being filed.
    try:
        probabilities = result.provider_details["probabilities"][key]
        return float(sum(probabilities.get(option, 0) for option in DETAILS[key].given))
    except (AttributeError, KeyError, TypeError, ValueError):
        return None


def detail_given(result, key: str) -> bool | None:
    """Say whether the learner's text gives this detail, or None when unknown."""
    probability = given_probability(result, key)
    if probability is None:
        return None
    return probability >= settings.AI_TICKET_CLASSIFIER_MIN_CONFIDENCE


def page_course(page_url: str) -> str | None:
    """
    Return the course run key on an Open edX courseware page, or None.
    page_url is browser-supplied, so only the configured host counts.
    """
    openedx = settings.LEARNER_API_OPENEDX_BASE_URL
    if not page_url or not openedx:
        return None
    base, page = urlsplit(openedx), urlsplit(page_url)
    # Scheme+host, not prefix: a prefix would match
    # courses.learn.mit.edu.evil.test.
    if (page.scheme, page.netloc.lower()) != (base.scheme, base.netloc.lower()):
        return None
    found = COURSE_KEY_RE.search(page_url)
    return found.group(0) if found else None


def course_number(course_key: str) -> str:
    """Return the course number learners know: course-v1:MITxT+6.86x+1T2026 -> 6.86x."""
    return course_key.split("+")[1]


class DetailsReading(NamedTuple):
    """What the learner's text lacks for its type, before the review."""

    type_key: str
    missing: tuple[str, ...]
    # The course option the model is sure of, or None.
    course_reading: str | None


def details_question(
    reading: DetailsReading,
    page_course_key: str | None,
    course_name: str = "",
    course_url: str = "",
) -> str | None:
    """
    Return the one question that asks for what's missing, or None.

    The course is confirmed from the page when there is one, asked for when the
    learner said it's about a course without naming it, and otherwise left
    alone: an unsure reading with no page isn't worth a question.
    """
    parts = []
    for key in reading.missing:
        detail = DETAILS[key]
        if key != "course":
            parts.append(detail.ask)
        elif page_course_key and reading.course_reading in (
            "about_a_course_unnamed",
            None,
        ):
            number = course_number(page_course_key)
            course = f"{course_name} ({number})" if course_name else number
            parts.append(
                detail.confirm.format(
                    course=f"[{course}]({course_url})" if course_url else course
                )
            )
        elif reading.course_reading == "about_a_course_unnamed":
            parts.append(detail.ask)
    if not parts:
        return None
    return " ".join([SUPPORT_DETAILS_OPENING, *parts])


_CONFIRMED = re.compile(r"\*\*(.+?)\*\*")


def confirmed_course_in(question: str) -> str:
    """Return the course number a question asked the learner to confirm, or ""."""
    found = _CONFIRMED.search(question)
    return found.group(1) if found else ""


def course_home_url(page_url: str) -> str:
    """Return the course home for a courseware page, or "" off one."""
    if not page_course(page_url):
        return ""
    # Path only: a key in ?next= is a redirect, and cutting there breaks the link.
    page = urlsplit(page_url)
    found = COURSE_KEY_RE.search(page.path)
    if not found:
        return ""
    return f"{page.scheme}://{page.netloc}{page.path[: found.end()]}/home"


_COURSE_LINK = re.compile(r"\[(.+)\]\((\S+)\)")


def course_link_parts(course: str) -> tuple[str, str]:
    """Split a confirmed course into its text and link: "[6.86x](url)" -> both."""
    found = _COURSE_LINK.fullmatch(course)
    return (found.group(1), found.group(2)) if found else (course, "")
