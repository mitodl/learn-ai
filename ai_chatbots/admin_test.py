"""Tests for ai_chatbots admin"""

import pytest
from django.contrib.admin.sites import AdminSite
from django.test import RequestFactory

from ai_chatbots.admin import (
    LLMModelAdmin,
    SupportGroupAdmin,
    SupportTicketTypeAdmin,
    SupportWidgetTextAdmin,
)
from ai_chatbots.models import (
    LLMModel,
    SupportGroup,
    SupportTicketType,
    SupportWidgetText,
)
from main.factories import UserFactory

pytestmark = pytest.mark.django_db


@pytest.fixture
def superuser_request():
    request = RequestFactory().get("/admin/")
    request.user = UserFactory.create(is_staff=True, is_superuser=True)
    return request


@pytest.fixture
def text_admin_request(superuser_request):
    """Return the widget text admin and a superuser request for it."""
    return SupportWidgetTextAdmin(SupportWidgetText, AdminSite()), superuser_request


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


@pytest.mark.parametrize(
    ("admin_class", "model", "row"),
    [
        (SupportTicketTypeAdmin, SupportTicketType, "bug"),
        (SupportGroupAdmin, SupportGroup, "web"),
    ],
)
def test_routing_options_are_never_deleted(
    superuser_request, routing_rows, admin_class, model, row
):
    """Their keys are in tags on filed tickets."""
    model_admin = admin_class(model, AdminSite())
    obj = getattr(routing_rows, row)
    assert not model_admin.has_delete_permission(superuser_request, obj)
    assert "key" in model_admin.get_readonly_fields(superuser_request, obj)
    assert "key" not in model_admin.get_readonly_fields(superuser_request)


def test_llm_model_admin_saves_empty_temperature_and_reasoning_effort(
    superuser_request,
):
    """Leaving temperature and reasoning effort empty saves no override"""
    request = superuser_request
    model = LLMModel.objects.create(
        litellm_id="openai/x-test",
        provider="openai",
        name="x-test",
        temperature=0.5,
        reasoning_effort="low",
    )
    form_class = LLMModelAdmin(LLMModel, AdminSite()).get_form(request, model)
    form = form_class(
        instance=model,
        data={
            "litellm_id": model.litellm_id,
            "provider": model.provider,
            "name": model.name,
            "enabled": "on",
            "temperature": "",
            "reasoning_effort": "",
        },
    )

    assert form.is_valid(), form.errors
    form.save()
    model.refresh_from_db()
    assert model.temperature is None
    assert model.reasoning_effort == ""
