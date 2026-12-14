"""System checks for the ai_chatbots app"""

from collections.abc import Iterator

import ol_llm
from django.conf import settings
from django.core.checks import Error, Warning, register  # noqa: A004
from ol_llm.catalog import load_catalog

from ai_chatbots.chatbots import BaseChatbot


def _chatbot_classes(cls: type[BaseChatbot]) -> Iterator[type[BaseChatbot]]:
    for subclass in cls.__subclasses__():
        yield subclass
        yield from _chatbot_classes(subclass)


@register()
def check_default_models(app_configs, **kwargs):  # noqa: ARG001
    """
    Refuse a default model that ol-llm's catalog has retired.

    Every bot runs check_chat_model before it calls the model, so a retired
    default fails every answer. migrate runs system checks, so this fails the
    deploy instead.
    """
    errors = []
    for bot in _chatbot_classes(BaseChatbot):
        if not (bot.CALLS_THE_MODEL and hasattr(bot, "USE_CASE_NAME")):
            continue
        model = getattr(settings, bot.DEFAULT_MODEL_SETTING)
        try:
            ol_llm.check_chat_model(bot.chat_use_case(model))
        except ValueError as error:
            errors.append(
                Error(
                    f"{bot.DEFAULT_MODEL_SETTING}={model!r}: {error}",
                    obj=bot,
                    id="ai_chatbots.E001",
                )
            )
    return errors


@register()
def check_anonymous_id_keyring(app_configs, **kwargs):  # noqa: ARG001
    """
    Refuse to start without the platform keyring anonymous users' ids hash under.

    Without it every anonymous chat request fails with a 500 while signed-in
    users are fine, which reads as a partial outage. migrate runs system checks,
    so this fails the deploy instead.
    """
    if settings.OL_LLM_ANONYMOUS_ID_KEYRING:
        return []
    return [
        Error(
            "OL_LLM_ANONYMOUS_ID_KEYRING is unset, so anonymous users can't chat",
            id="ai_chatbots.E004",
        )
    ]


@register()
def check_decision_model(app_configs, **kwargs):  # noqa: ARG001
    """
    Refuse a decision model setting that ol-llm won't build.

    Both fail quietly at run time (reply reading falls back to the phrase lists,
    a ticket files unclassified), so a bad id only shows up as a log warning on
    every reply or ticket.
    """
    errors = []
    for name in ("AI_SUPPORT_DECISION_MODEL", "AI_TICKET_CLASSIFIER"):
        model = getattr(settings, name)
        if not model:
            continue
        if (
            model.startswith("azure-decision:")
            and not settings.OL_LLM_AZURE_DECISION_ENDPOINT
        ):
            # The catalog accepts the id; ol-llm only refuses it on the first call.
            errors.append(
                Error(
                    f"{name}={model!r} needs OL_LLM_AZURE_DECISION_ENDPOINT",
                    id="ai_chatbots.E003",
                )
            )
            continue
        try:
            entry = load_catalog().buildable(model, kind="decision")
        except ValueError as error:
            errors.append(Error(f"{name}={model!r}: {error}", id="ai_chatbots.E002"))
            continue
        if entry is None:
            errors.append(
                Warning(
                    f"{name}={model!r} is not in ol-llm's model catalog",
                    id="ai_chatbots.W001",
                )
            )
    return errors
