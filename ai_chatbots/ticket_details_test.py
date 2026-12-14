"""Tests for ticket_details"""

from types import SimpleNamespace

import pytest

from ai_chatbots.ticket_details import (
    DETAILS,
    SUPPORT_DETAILS_OPENING,
    DetailsReading,
    confirmed_course_in,
    course_home_url,
    course_link_parts,
    course_number,
    detail_given,
    details_for,
    details_question,
    page_course,
)


def _result(probabilities):
    return SimpleNamespace(provider_details={"probabilities": probabilities})


def test_detail_given_sums_the_given_options(settings):
    settings.AI_TICKET_CLASSIFIER_MIN_CONFIDENCE = 0.8
    result = _result(
        {
            "symptom": {
                "quotes_error_text": 0.45,
                "describes_what_appears": 0.40,
                "only_says_it_fails": 0.15,
            }
        }
    )

    assert detail_given(result, "symptom") is True


def test_detail_given_is_false_below_the_cutoff(settings):
    settings.AI_TICKET_CLASSIFIER_MIN_CONFIDENCE = 0.8
    result = _result(
        {
            "symptom": {
                "quotes_error_text": 0.30,
                "describes_what_appears": 0.30,
                "only_says_it_fails": 0.40,
            }
        }
    )

    assert detail_given(result, "symptom") is False


@pytest.mark.parametrize(
    "result",
    [
        SimpleNamespace(provider_details=None),
        SimpleNamespace(provider_details={}),
        _result({"course": {"names_it": 0.9}}),
    ],
)
def test_detail_given_is_none_without_probabilities(result):
    assert detail_given(result, "symptom") is None


@pytest.mark.parametrize(
    "probabilities",
    [
        {"symptom": None},
        {"symptom": ["quotes_error_text"]},
        {"symptom": {"quotes_error_text": None}},
        {"symptom": {"quotes_error_text": "high"}},
    ],
)
def test_detail_given_is_none_for_a_malformed_response(probabilities):
    assert detail_given(_result(probabilities), "symptom") is None


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("course,symptom", ()),
        ([{"key": "course"}, "symptom"], ("symptom",)),
        ([["course"]], ()),
    ],
)
def test_details_for_skips_values_that_are_not_detail_keys(value, expected, caplog):
    row = SimpleNamespace(key="bug", required_details=value)

    assert details_for(row) == expected
    assert "Unknown ticket detail" in caplog.text


def test_every_detail_gives_only_its_own_options():
    for detail in DETAILS.values():
        assert detail.given
        assert detail.given <= detail.options.keys()


LOOKALIKE_HOST_PAGE = (
    "https://courses.learn.test.evil.example"
    "/learn/course/course-v1:MITx+18.01x+2T2025/home"
)


@pytest.mark.parametrize(
    ("base_url", "page_url", "expected"),
    [
        (
            "https://courses.learn.test/",
            "https://courses.learn.test/learn/course/course-v1:MITx+18.01x+2T2025/home",
            "course-v1:MITx+18.01x+2T2025",
        ),
        (
            "https://courses.learn.test/",
            "https://evil.example/course-v1:MITx+18.01x+2T2025",
            None,
        ),
        ("https://courses.learn.test/", LOOKALIKE_HOST_PAGE, None),
        ("https://courses.learn.test", LOOKALIKE_HOST_PAGE, None),
        ("https://courses.learn.test/", "https://learn.mit.edu/dashboard", None),
        ("https://courses.learn.test/", "", None),
        ("", "https://courses.learn.test/course-v1:MITx+18.01x+2T2025", None),
    ],
)
def test_page_course_reads_the_courseware_key_on_the_openedx_host_only(
    settings, base_url, page_url, expected
):
    settings.LEARNER_API_OPENEDX_BASE_URL = base_url

    assert page_course(page_url) == expected


@pytest.mark.parametrize(
    ("course_key", "expected"),
    [
        ("course-v1:MITxT+6.86x+1T2026", "6.86x"),
        ("course-v1:MITx+18.01x+2T2025", "18.01x"),
    ],
)
def test_course_number_from_a_run_key(course_key, expected):
    assert course_number(course_key) == expected


PAGE_COURSE = "course-v1:MITxT+6.86x+1T2026"
CONFIRM = "Is this about **6.86x**?"
COURSE_ASK = "Which course is this about?"
ERROR_ASK = "If there's an error message, paste it here. It can help our team diagnose it better."


def _reading(missing, course_reading):
    return DetailsReading("technical_issue", missing, course_reading)


@pytest.mark.parametrize(
    ("reading", "page", "expected"),
    [
        # Courseware page, "the video won't load".
        (
            _reading(("course", "symptom"), "about_a_course_unnamed"),
            PAGE_COURSE,
            f"{SUPPORT_DETAILS_OPENING} {CONFIRM} {ERROR_ASK}",
        ),
        # Dashboard, "my course won't open".
        (
            _reading(("course", "symptom"), "about_a_course_unnamed"),
            None,
            f"{SUPPORT_DETAILS_OPENING} {COURSE_ASK} {ERROR_ASK}",
        ),
        # Sign-in: no course needed, only the error.
        (
            _reading(("symptom",), "not_course_specific"),
            None,
            f"{SUPPORT_DETAILS_OPENING} {ERROR_ASK}",
        ),
        # Names the course and quotes the error.
        (_reading((), "names_it"), PAGE_COURSE, None),
        # Unsure of the course and no page to confirm: don't guess.
        (
            _reading(("course", "symptom"), None),
            None,
            f"{SUPPORT_DETAILS_OPENING} {ERROR_ASK}",
        ),
        # Unsure of the course on a course page: cheap to confirm.
        (
            _reading(("course",), None),
            PAGE_COURSE,
            f"{SUPPORT_DETAILS_OPENING} {CONFIRM}",
        ),
        # Unsure, no page, nothing else missing: nothing to ask.
        (_reading(("course",), None), None, None),
    ],
)
def test_details_question(reading, page, expected):
    assert details_question(reading, page) == expected


def test_confirmed_course_in_reads_the_number_back():
    question = details_question(
        _reading(("course", "symptom"), "about_a_course_unnamed"), PAGE_COURSE
    )

    assert confirmed_course_in(question) == "6.86x"
    assert confirmed_course_in(f"{SUPPORT_DETAILS_OPENING} {ERROR_ASK}") == ""


def test_the_confirm_names_the_course_when_its_name_is_known():
    question = details_question(
        _reading(("course",), "about_a_course_unnamed"),
        PAGE_COURSE,
        "Machine Learning with Python",
    )

    assert question == (
        f"{SUPPORT_DETAILS_OPENING} "
        "Is this about **Machine Learning with Python (6.86x)**?"
    )
    assert confirmed_course_in(question) == "Machine Learning with Python (6.86x)"


COURSE_HOME = (
    "https://courses.learn.test/learn/course/course-v1:MITxT+6.86x+1T2026/home"
)


@pytest.mark.parametrize(
    ("page_url", "expected"),
    [
        (COURSE_HOME, COURSE_HOME),
        (
            "https://courses.learn.test/learn/course/course-v1:MITxT+6.86x+1T2026"
            "/block-v1:MITxT+6.86x+1T2026+type@sequential+block@abc?x=1",
            COURSE_HOME,
        ),
        (
            "https://courses.learn.test/login?next=/learn/course/"
            "course-v1:MITxT+6.86x+1T2026/home",
            "",
        ),
        ("https://evil.example/learn/course/course-v1:MITxT+6.86x+1T2026/home", ""),
        ("https://learn.mit.edu/dashboard", ""),
    ],
)
def test_course_home_url_from_the_page(settings, page_url, expected):
    settings.LEARNER_API_OPENEDX_BASE_URL = "https://courses.learn.test/"

    assert course_home_url(page_url) == expected


def test_the_confirm_links_the_course():
    question = details_question(
        _reading(("course",), "about_a_course_unnamed"),
        PAGE_COURSE,
        "Machine Learning with Python",
        COURSE_HOME,
    )

    assert question == (
        f"{SUPPORT_DETAILS_OPENING} Is this about "
        f"**[Machine Learning with Python (6.86x)]({COURSE_HOME})**?"
    )
    assert course_link_parts(confirmed_course_in(question)) == (
        "Machine Learning with Python (6.86x)",
        COURSE_HOME,
    )
    assert course_link_parts("6.86x") == ("6.86x", "")
