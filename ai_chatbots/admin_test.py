"""Tests for ai_chatbots admin"""

import pytest
from django.contrib.admin.sites import AdminSite
from django.test import RequestFactory

from ai_chatbots.admin import (
    SupportRoutingRuleAdmin,
    SupportTeamAdmin,
    SupportTicketSubtypeAdmin,
    SupportTicketTypeAdmin,
    SupportWidgetTextAdmin,
)
from ai_chatbots.models import (
    SupportRoutingRule,
    SupportTeam,
    SupportTicketSubtype,
    SupportTicketType,
    SupportWidgetText,
)
from main.factories import UserFactory

pytestmark = pytest.mark.django_db


@pytest.fixture
def text_admin_request():
    """Return the widget text admin and a superuser request for it."""
    request = RequestFactory().get("/admin/")
    request.user = UserFactory.create(is_staff=True, is_superuser=True)
    return SupportWidgetTextAdmin(SupportWidgetText, AdminSite()), request


@pytest.mark.usefixtures("support_widget_text")
def test_support_widget_text_admin_no_second_row(text_admin_request):
    """The widget reads one row, so a second can't be added."""
    text_admin, request = text_admin_request
    assert not text_admin.has_add_permission(request)


def test_support_widget_text_admin_add_when_row_missing(text_admin_request):
    """If the row is ever removed from a shell, the admin can put it back."""
    text_admin, request = text_admin_request
    SupportWidgetText.objects.all().delete()
    assert text_admin.has_add_permission(request)


def test_support_widget_text_admin_no_delete(text_admin_request, support_widget_text):
    """Clearing a field is how a string goes back to its default."""
    text_admin, request = text_admin_request
    assert not text_admin.has_delete_permission(request, support_widget_text)


@pytest.fixture
def superuser_request():
    request = RequestFactory().get("/admin/")
    request.user = UserFactory.create(is_staff=True, is_superuser=True)
    return request


@pytest.mark.parametrize(
    ("admin_class", "model", "row"),
    [
        (SupportTicketTypeAdmin, SupportTicketType, "bug"),
        (SupportTicketSubtypeAdmin, SupportTicketSubtype, "video"),
        (SupportTeamAdmin, SupportTeam, "web"),
    ],
)
def test_routing_options_are_deactivated_not_deleted(
    superuser_request, routing_rows, admin_class, model, row
):
    """Their keys are in tags on filed tickets, and rules point at them."""
    model_admin = admin_class(model, AdminSite())
    obj = getattr(routing_rows, row)
    assert not model_admin.has_delete_permission(superuser_request, obj)
    assert "key" in model_admin.get_readonly_fields(superuser_request, obj)
    assert "key" not in model_admin.get_readonly_fields(superuser_request)


def test_the_last_catch_all_rule_cannot_be_deleted(superuser_request, routing_rows):
    rule_admin = SupportRoutingRuleAdmin(SupportRoutingRule, AdminSite())
    assert not rule_admin.has_delete_permission(
        superuser_request, routing_rows.catch_all
    )
    narrow = SupportRoutingRule.objects.create(
        order=1, type=routing_rows.bug, team=routing_rows.web
    )
    assert rule_admin.has_delete_permission(superuser_request, narrow)
    # Bulk delete can't tell which rule is the catch-all.
    assert "delete_selected" not in rule_admin.get_actions(superuser_request)
