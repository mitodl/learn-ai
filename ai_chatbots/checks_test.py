"""Tests for the ai_chatbots system checks"""

import pytest

from ai_chatbots.chatbots import CanvasSyllabusBot, SupportBot, SyllabusBot
from ai_chatbots.checks import (
    check_decision_model,
    check_default_models,
    check_learner_note,
)

RETIRED_MODEL = "gemini/gemini-3-pro-preview"


def test_default_models_pass():
    """The configured defaults are all ones the catalog accepts."""
    assert check_default_models(None) == []


def test_retired_default_model_is_an_error(settings):
    """Every bot that falls back to a retired default is reported."""
    settings.AI_DEFAULT_SYLLABUS_MODEL = RETIRED_MODEL

    errors = check_default_models(None)

    assert {(error.id, error.obj) for error in errors} == {
        ("ai_chatbots.E001", SyllabusBot),
        ("ai_chatbots.E001", CanvasSyllabusBot),
    }
    assert all("retired" in error.msg for error in errors)


def test_retired_support_default_is_an_error(settings):
    """
    SupportBot scripts most of its replies, so SETS_UP_THE_MODEL_EAGERLY is
    False and a retired default costs a learner the answer and drops them into
    intake rather than failing the request. That silence is why the deploy check
    has to cover this bot: with intake still working, nothing else reports it.
    The check reads CALLS_THE_MODEL off the class, where the per-request value
    is not visible, so this bot has to opt in unconditionally.
    """
    settings.AI_DEFAULT_SUPPORT_MODEL = RETIRED_MODEL

    errors = check_default_models(None)

    # Membership, not the whole set: any other bot whose default is blank or
    # retired in this environment is reported too, and that is not this test's
    # business.
    assert ("ai_chatbots.E001", SupportBot) in {
        (error.id, error.obj) for error in errors
    }


DECISION_MODEL_SETTINGS = ["AI_SUPPORT_DECISION_MODEL", "AI_TICKET_CLASSIFIER"]


@pytest.fixture(params=DECISION_MODEL_SETTINGS)
def decision_setting(request, settings):
    """Each decision model setting, checked with the other one unset."""
    for name in DECISION_MODEL_SETTINGS:
        setattr(settings, name, "")
    settings.OL_LLM_AZURE_DECISION_ENDPOINT = "https://decision.example.com/"
    return request.param


@pytest.mark.parametrize("model", [None, "", "azure-decision:Decision-1.1"])
def test_decision_model_passes(settings, decision_setting, model):
    """No decision model, or one the catalog lists as a decision model."""
    setattr(settings, decision_setting, model)

    assert check_decision_model(None) == []


@pytest.mark.parametrize(
    "model",
    [
        "Decision-1.1",
        "google:gemini-3-pro-preview",
        "openai:gpt-4o",
    ],
)
def test_unbuildable_decision_model_is_an_error(settings, decision_setting, model):
    """A malformed, retired, or chat model id would fail every reading."""
    setattr(settings, decision_setting, model)

    [error] = check_decision_model(None)
    assert error.id == "ai_chatbots.E002"
    assert error.msg.startswith(f"{decision_setting}=")


def test_uncataloged_decision_model_is_a_warning(settings, decision_setting):
    """The catalog is not an allowlist, but an unlisted id is most likely a typo."""
    setattr(settings, decision_setting, "azure-decision:Decison-1.1")

    assert [error.id for error in check_decision_model(None)] == ["ai_chatbots.W001"]


def test_azure_decision_model_without_an_endpoint_is_an_error(
    settings, decision_setting
):
    """ol-llm would refuse it on every call, and the ticket or reply falls back."""
    setattr(settings, decision_setting, "azure-decision:Decision-1.1")
    settings.OL_LLM_AZURE_DECISION_ENDPOINT = ""

    assert [error.id for error in check_decision_model(None)] == ["ai_chatbots.E003"]


@pytest.mark.parametrize(
    ("enabled", "cookie_name", "expected"),
    [
        (True, "", ["ai_chatbots.W002"]),
        (True, "learn_session", []),
        (False, "", []),
    ],
)
def test_learner_note_needs_the_learn_cookie_name(
    settings, enabled, cookie_name, expected
):
    """The note can't see a Learn session without the cookie name."""
    settings.AI_SUPPORT_LEARNER_NOTE = enabled
    settings.LEARNER_API_LEARN_COOKIE_NAME = cookie_name

    assert [error.id for error in check_learner_note(None)] == expected
