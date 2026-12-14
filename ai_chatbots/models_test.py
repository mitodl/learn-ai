"""Tests for ai_chatbots models"""

import pytest
from django.core.exceptions import ValidationError

from ai_chatbots.constants import TICKET_ROUTING_MAX_MEANING_LENGTH
from ai_chatbots.models import (
    LLMModel,
    SupportTicketType,
    SupportWidgetText,
    is_plain_label,
    request_label,
    same_label,
)
from ai_chatbots.ticket_details import details_for


def test_support_widget_text_strips_whitespace():
    """A field of only spaces saves as blank, so the widget keeps its default."""
    row = SupportWidgetText(launcher_label="  Need help?  ", badge="   ")
    row.full_clean()
    assert row.launcher_label == "Need help?"
    assert row.badge == ""


@pytest.mark.parametrize(
    "greeting",
    [
        "Hi ![](https://example.com/pixel.png)",
        "Hi ![logo][1]\n\n[1]: https://example.com/logo.png",
    ],
)
def test_support_widget_text_rejects_greeting_images(greeting):
    """The greeting renders on learner pages, so it can't load remote images."""
    with pytest.raises(ValidationError) as excinfo:
        SupportWidgetText(greeting=greeting).full_clean()
    assert "greeting" in excinfo.value.message_dict


def test_support_widget_text_allows_greeting_links():
    """Links are fine; only images are refused."""
    SupportWidgetText(greeting="See [the help center](https://mit.edu).").full_clean()


@pytest.mark.parametrize(
    ("send_label", "cancel_label"),
    [
        ("Stop", "stop"),
        ("Stop  now", "stop now"),
        ("Cancel", ""),
        ("", "send request"),
    ],
)
def test_support_widget_text_rejects_same_send_and_cancel(send_label, cancel_label):
    """
    Send and Cancel show side by side and are keyed by their text, so they can't
    match, counting a blank one as its default.
    """
    with pytest.raises(ValidationError) as excinfo:
        SupportWidgetText(send_label=send_label, cancel_label=cancel_label).full_clean()
    assert "send_label" in excinfo.value.message_dict


@pytest.mark.parametrize("field", ["send_label", "cancel_label", "escalate_label"])
def test_support_widget_text_rejects_send_as_a_chip_label(field):
    """The composer's submit button is already named "Send"."""
    with pytest.raises(ValidationError) as excinfo:
        SupportWidgetText(**{field: " send "}).full_clean()
    assert field in excinfo.value.message_dict


@pytest.mark.parametrize(
    "label",
    [
        "![](https://example.com/p.png)",
        "[Help](https://example.com)",
        "# Cancel",
        "1. Yes",
        "- Yes",
        "---",
        "**Stop**",
        "Talk_to_us",
        "x^2^",
        "`stop`",
        "> quote",
        "https://example.com",
        "See WWW.example.com",
    ],
)
@pytest.mark.parametrize("field", ["send_label", "cancel_label", "escalate_label"])
def test_support_widget_text_rejects_markdown_in_chip_labels(field, label):
    """A pressed chip's label shows in the learner's own message, which renders Markdown."""
    with pytest.raises(ValidationError) as excinfo:
        SupportWidgetText(**{field: label}).full_clean()
    assert field in excinfo.value.message_dict


@pytest.mark.parametrize(
    "label",
    ["Never mind", "Don\u2019t send it", "Yes, send it!", "Talk to a person (24/7)"],
)
def test_support_widget_text_allows_plain_chip_labels(label):
    """Ordinary wording with simple punctuation is fine."""
    SupportWidgetText(cancel_label=label).full_clean()


def test_support_widget_text_strips_a_pasted_byte_order_mark():
    """
    The widget trims U+FEFF like whitespace, so the admin has to as well or it
    would save a label the widget then treats differently.
    """
    with pytest.raises(ValidationError) as excinfo:
        SupportWidgetText(send_label="﻿Send").full_clean()
    assert "send_label" in excinfo.value.message_dict


@pytest.mark.django_db
def test_support_widget_text_save_validates(support_widget_text):
    """A save outside the admin gets the same cleanup and checks."""
    support_widget_text.launcher_label = "  Need help?  "
    support_widget_text.save()
    support_widget_text.refresh_from_db()
    assert support_widget_text.launcher_label == "Need help?"

    support_widget_text.cancel_label = "Send request"
    with pytest.raises(ValidationError):
        support_widget_text.save()


@pytest.mark.parametrize("label", ["Submit it", "Not now", "OK!", "Yes/No"])
def test_is_plain_label_accepts(label):
    """Ordinary wording passes."""
    assert is_plain_label(label)


@pytest.mark.parametrize(
    "label", ["", "**Go**", "1. Go", "https://e.co", "WWW.e.co", "see http://x"]
)
def test_is_plain_label_refuses(label):
    """Markdown and anything the bot's reply would turn into a link is refused."""
    assert not is_plain_label(label)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("  Submit it\ufeff", "Submit it"),
        ("", None),
        (None, None),
        (5, None),
        ("x" * 41, None),
        ("[x](https://e.co)", None),
    ],
)
def test_request_label(value, expected):
    """A label sent by the widget is trimmed, or None when it can't be used."""
    assert request_label(value) == expected


def test_same_label_ignores_case_and_spacing():
    """Screen readers name "Not  now" and "not now" the same."""
    assert same_label("Not  NOW ", "not now")
    assert not same_label("Not now", "Not yet")


def test_support_widget_text_trims_before_checking_length():
    """A shell save of a padded 40-character label is trimmed, not refused."""
    text = SupportWidgetText(send_label="  " + "x" * 40 + "\ufeff")
    text.full_clean()
    assert text.send_label == "x" * 40


@pytest.mark.django_db
def test_a_meaning_is_capped():
    row = SupportTicketType(
        key="bug2", label="Bug", meaning="x" * (TICKET_ROUTING_MAX_MEANING_LENGTH + 1)
    )
    with pytest.raises(ValidationError, match="meaning"):
        row.full_clean()


@pytest.mark.parametrize("key", ["Bug", "bad key", "bug-2", "", "bug\n"])
def test_a_key_must_work_as_a_zendesk_tag(key):
    with pytest.raises(ValidationError, match="key"):
        SupportTicketType(key=key, label="Bug", meaning="m").clean_fields()


@pytest.mark.django_db
def test_a_routing_row_is_checked_on_every_save():
    with pytest.raises(ValidationError, match="key"):
        SupportTicketType.objects.create(key="Bug Fix", label="Bug", meaning="m")


@pytest.mark.django_db
def test_required_details_defaults_to_empty():
    row = SupportTicketType.objects.create(key="bug", label="Bug", meaning="m")

    assert row.required_details == []
    assert details_for(row) == ()


@pytest.mark.parametrize(
    "value",
    [
        ["course", "gone"],
        "course",
        ["course", 1],
        ["course", ["symptom"]],
        {"course": True},
    ],
)
def test_required_details_rejects_an_unknown_key(value):
    row = SupportTicketType(key="bug", label="Bug", meaning="m", required_details=value)

    with pytest.raises(ValidationError, match="required_details"):
        row.clean()


def test_a_cleared_required_details_box_means_none():
    """The admin sends an emptied JSON box as None."""
    row = SupportTicketType(key="bug", label="Bug", meaning="m", required_details=None)

    row.clean()

    assert row.required_details == []


def test_required_details_rejects_duplicates():
    row = SupportTicketType(
        key="bug", label="Bug", meaning="m", required_details=["course", "course"]
    )

    with pytest.raises(ValidationError, match="required_details"):
        row.clean()


@pytest.mark.django_db
def test_unknown_detail_key_is_skipped_and_logged(caplog):
    """.update() skips clean(), so a key the code dropped can still be stored."""
    row = SupportTicketType.objects.create(
        key="bug", label="Bug", meaning="m", required_details=["course"]
    )
    SupportTicketType.objects.filter(pk=row.pk).update(
        required_details=["course", "gone"]
    )
    row.refresh_from_db()

    assert details_for(row) == ("course",)
    assert [r.getMessage() for r in caplog.records] == [
        "Unknown ticket detail key=gone type=bug"
    ]


@pytest.mark.django_db
def test_0018_names_azure_models_by_litellm_id():
    """Azure rows with the openai name get their litellm_id; others are left alone"""
    from importlib import import_module

    from django.apps import apps

    migration = import_module("ai_chatbots.migrations.0018_azure_model_names")
    rows = {
        "azure/gpt-6-luna": "gpt-6-luna",
        "azure/gpt-5.4": "Azure GPT 5.4",
        "openai/gpt-6-luna": "gpt-6-luna",
    }
    # Migrations already add some of these rows
    for litellm_id, name in rows.items():
        LLMModel.objects.update_or_create(
            litellm_id=litellm_id,
            defaults={"name": name, "provider": litellm_id.split("/")[0]},
        )

    migration.name_azure_models_by_litellm_id(apps, None)

    names = dict(
        LLMModel.objects.filter(litellm_id__in=rows).values_list("litellm_id", "name")
    )
    assert names == {
        "azure/gpt-6-luna": "azure/gpt-6-luna",
        "azure/gpt-5.4": "Azure GPT 5.4",
        "openai/gpt-6-luna": "gpt-6-luna",
    }
