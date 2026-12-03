"""Django Admin configuration for some AI models."""

from django.contrib import admin

from ai_chatbots.models import (
    LLMModel,
    SupportRoutingRule,
    SupportTeam,
    SupportTicketSubtype,
    SupportTicketType,
    SupportWidgetText,
    UserChatSession,
)


@admin.register(UserChatSession)
class UserChatSessionAdmin(admin.ModelAdmin):
    """User admin configuration."""

    list_display = ("thread_id", "user", "created_on", "updated_on", "title", "agent")
    list_filter = ("agent", "user")
    search_fields = ("title", "thread_id")
    ordering = ("-updated_on",)
    readonly_fields = ("agent", "thread_id", "created_on", "updated_on", "user")


@admin.register(LLMModel)
class LLMModelAdmin(admin.ModelAdmin):
    """LLM Model admin configuration."""

    list_display = (
        "provider",
        "name",
        "litellm_id",
        "enabled",
    )
    list_filter = (
        "provider",
        "enabled",
    )
    search_fields = ("name", "litellm_id")
    ordering = ("provider", "name", "litellm_id")


@admin.register(SupportWidgetText)
class SupportWidgetTextAdmin(admin.ModelAdmin):
    """The Contact us widget's text. One row; a blank field keeps the default."""

    readonly_fields = ("updated_on",)

    def has_add_permission(self, request):
        return (
            super().has_add_permission(request)
            and not SupportWidgetText.objects.exists()
        )

    def has_delete_permission(self, request, obj=None):  # noqa: ARG002
        return False


class RoutingOptionAdmin(admin.ModelAdmin):
    """
    Keys end up in tags on filed tickets and rules point at them, so a key never
    changes once saved, and an option is deactivated rather than deleted.
    """

    def get_readonly_fields(self, request, obj=None):
        fields = tuple(super().get_readonly_fields(request, obj))
        return (*fields, "key") if obj else fields

    def has_delete_permission(self, request, obj=None):  # noqa: ARG002
        return False


@admin.register(SupportTicketType)
class SupportTicketTypeAdmin(RoutingOptionAdmin):
    list_display = (
        "label",
        "key",
        "zendesk_value",
        "zendesk_ticket_type",
        "low_priority",
        "active",
        "order",
    )
    list_filter = ("active",)


@admin.register(SupportTicketSubtype)
class SupportTicketSubtypeAdmin(RoutingOptionAdmin):
    list_display = ("label", "key", "type", "active", "order")
    list_filter = ("active", "type")

    def get_readonly_fields(self, request, obj=None):
        fields = super().get_readonly_fields(request, obj)
        return (*fields, "type") if obj else fields


@admin.register(SupportTeam)
class SupportTeamAdmin(RoutingOptionAdmin):
    list_display = ("label", "key", "zendesk_group_id")


@admin.register(SupportRoutingRule)
class SupportRoutingRuleAdmin(admin.ModelAdmin):
    """Tried in order; the first match picks the team."""

    list_display = ("order", "type", "subtype", "team", "min_priority")
    ordering = ("order", "id")

    def get_actions(self, request):
        # Bulk delete could remove the last catch-all.
        actions = super().get_actions(request)
        actions.pop("delete_selected", None)
        return actions

    def has_delete_permission(self, request, obj=None):
        if (
            obj
            and obj.is_catch_all
            and not SupportRoutingRule.objects.filter(type=None, subtype=None)
            .exclude(pk=obj.pk)
            .exists()
        ):
            return False
        return super().has_delete_permission(request, obj)
