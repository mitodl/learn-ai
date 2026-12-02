"""Tests for ai_chatbots models"""

import pytest
from django.core.exceptions import ValidationError

from ai_chatbots.constants import (
    TICKET_ROUTING_MAX_MEANING_LENGTH,
    TICKET_ROUTING_MAX_OPTIONS,
)
from ai_chatbots.models import (
    SupportRoutingRule,
    SupportTicketSubtype,
    SupportTicketType,
    SupportWidgetText,
    is_plain_label,
    request_label,
    same_label,
)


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
def test_active_types_are_capped(routing_rows):
    SupportTicketType.objects.bulk_create(
        SupportTicketType(key=f"t{n}", label="T", meaning="m")
        for n in range(TICKET_ROUTING_MAX_OPTIONS - 1)
    )
    extra = SupportTicketType(key="extra", label="Extra", meaning="m")
    with pytest.raises(ValidationError, match="active"):
        extra.full_clean()
    extra.active = False
    extra.full_clean()


@pytest.mark.django_db
def test_active_subtypes_are_capped_per_type(routing_rows):
    SupportTicketSubtype.objects.bulk_create(
        SupportTicketSubtype(type=routing_rows.bug, key=f"s{n}", label="S", meaning="m")
        for n in range(TICKET_ROUTING_MAX_OPTIONS - 1)
    )
    extra = SupportTicketSubtype(
        type=routing_rows.bug, key="extra", label="Extra", meaning="m"
    )
    with pytest.raises(ValidationError, match="active"):
        extra.full_clean()


@pytest.mark.django_db
def test_a_meaning_is_capped():
    row = SupportTicketType(
        key="bug2", label="Bug", meaning="x" * (TICKET_ROUTING_MAX_MEANING_LENGTH + 1)
    )
    with pytest.raises(ValidationError, match="meaning"):
        row.full_clean()


@pytest.mark.parametrize("key", ["Bug", "bad key", "bug-2", ""])
def test_a_key_must_work_as_a_zendesk_tag(key):
    with pytest.raises(ValidationError, match="key"):
        SupportTicketType(key=key, label="Bug", meaning="m").clean_fields()


@pytest.mark.django_db
def test_a_type_a_rule_names_cannot_be_deactivated(routing_rows):
    SupportRoutingRule.objects.create(
        order=1, type=routing_rows.bug, team=routing_rows.web
    )
    routing_rows.bug.active = False
    with pytest.raises(ValidationError, match="rule"):
        routing_rows.bug.full_clean()


@pytest.mark.django_db
def test_a_subtype_a_rule_names_cannot_be_deactivated(routing_rows):
    SupportTicketSubtype.objects.create(
        type=routing_rows.bug, key="audio", label="Audio", meaning="m"
    )
    SupportRoutingRule.objects.create(
        order=1,
        type=routing_rows.bug,
        subtype=routing_rows.video,
        team=routing_rows.web,
    )
    routing_rows.video.active = False
    with pytest.raises(ValidationError, match="rule"):
        routing_rows.video.full_clean()


@pytest.mark.django_db
def test_a_rule_must_name_active_options(routing_rows):
    routing_rows.bug.active = False
    routing_rows.bug.save()
    rule = SupportRoutingRule(order=1, type=routing_rows.bug, team=routing_rows.web)
    with pytest.raises(ValidationError, match="active"):
        rule.full_clean()


@pytest.mark.django_db
def test_a_rules_subtype_must_belong_to_its_type(routing_rows):
    other = SupportTicketType.objects.create(key="refund", label="Refund", meaning="m")
    rule = SupportRoutingRule(
        order=1, type=other, subtype=routing_rows.video, team=routing_rows.web
    )
    with pytest.raises(ValidationError, match="subtype"):
        rule.full_clean()
    rule.type = None
    with pytest.raises(ValidationError, match="subtype"):
        rule.full_clean()


@pytest.mark.django_db
def test_the_last_catch_all_rule_must_stay_one(routing_rows):
    routing_rows.catch_all.type = routing_rows.bug
    with pytest.raises(ValidationError, match="catch-all"):
        routing_rows.catch_all.full_clean()
    SupportRoutingRule.objects.create(order=200, team=routing_rows.triage)
    routing_rows.catch_all.full_clean()


def test_a_rule_can_only_raise_priority():
    assert {value for value, _ in SupportRoutingRule.MIN_PRIORITY_CHOICES} == {
        "",
        "normal",
        "high",
        "urgent",
    }


@pytest.mark.django_db
def test_a_rule_can_only_name_a_subtype_the_model_is_asked(routing_rows):
    """A lone subtype is never asked, so a rule on it could never match."""
    rule = SupportRoutingRule(
        order=1,
        type=routing_rows.bug,
        subtype=routing_rows.video,
        team=routing_rows.web,
    )
    with pytest.raises(ValidationError, match="two active subtypes"):
        rule.full_clean()
    SupportTicketSubtype.objects.create(
        type=routing_rows.bug, key="audio", label="Audio", meaning="m"
    )
    rule.full_clean()


@pytest.mark.django_db
def test_a_sibling_of_a_ruled_subtype_cannot_leave_it_alone(routing_rows):
    audio = SupportTicketSubtype.objects.create(
        type=routing_rows.bug, key="audio", label="Audio", meaning="m"
    )
    SupportRoutingRule.objects.create(
        order=1,
        type=routing_rows.bug,
        subtype=routing_rows.video,
        team=routing_rows.web,
    )
    audio.active = False
    with pytest.raises(ValidationError, match="two active subtypes"):
        audio.full_clean()


@pytest.mark.django_db
@pytest.mark.parametrize("catch_all_order", [1, 5])
def test_the_catch_all_rule_comes_last(routing_rows, catch_all_order):
    SupportRoutingRule.objects.create(
        order=5, type=routing_rows.bug, team=routing_rows.web
    )
    routing_rows.catch_all.order = catch_all_order
    with pytest.raises(ValidationError, match="last"):
        routing_rows.catch_all.full_clean()
    late = SupportRoutingRule(order=200, type=routing_rows.bug, team=routing_rows.web)
    with pytest.raises(ValidationError, match="last"):
        late.full_clean()


@pytest.mark.django_db
def test_a_routing_row_is_checked_on_every_save():
    with pytest.raises(ValidationError, match="key"):
        SupportTicketType.objects.create(key="Bug Fix", label="Bug", meaning="m")
