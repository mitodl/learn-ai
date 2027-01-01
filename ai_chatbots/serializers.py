"""Serializers for the ai_chatbots app"""

import functools
import zoneinfo

from django.conf import settings
from django.db import transaction
from drf_spectacular.utils import extend_schema_field
from rest_framework import serializers

from ai_chatbots.constants import RECOMMENDATION_SEARCH_FILTERS
from ai_chatbots.models import (
    ChatResponseRating,
    ChatResponseScore,
    DjangoCheckpoint,
    LLMModel,
    SupportWidgetText,
    UserChatSession,
)
from ai_chatbots.tasks import record_rating_feedback

# A set lookup, so an unknown request string never reaches ZoneInfo's file lookup.
_known_time_zones = functools.cache(zoneinfo.available_timezones)


class TruncatedCharField(serializers.CharField):
    """
    A CharField that cuts off the value of the string if it is longer than the
    max_length param.
    """

    def to_internal_value(self, value):
        value = super().to_representation(value)
        if self.max_length and value and len(value) > self.max_length:
            return value[: self.max_length]
        return value


class SystemPromptSerializer(serializers.Serializer):
    """Serializer for system prompts"""

    prompt_name = serializers.CharField()
    prompt_value = serializers.CharField()


class ChatRequestSerializer(serializers.Serializer):
    """Serializer for chatbot requests"""

    message = TruncatedCharField(
        required=True, allow_blank=False, max_length=settings.AI_MAX_MESSAGE_LENGTH
    )
    # Matches LLMModel.litellm_id.
    model = serializers.CharField(required=False, allow_blank=True, max_length=512)
    temperature = serializers.FloatField(
        min_value=0.0,
        max_value=1.0,
        required=False,
    )
    instructions = serializers.CharField(required=False, allow_blank=True)
    clear_history = serializers.BooleanField(
        default=False,
    )
    thread_id = serializers.CharField(required=False, allow_blank=True)

    def validate_instructions(self, value):
        """Ensure that the user has permission"""
        user = self.context.get("user")
        if value and (not user or (not user.is_staff and not user.is_superuser)):
            err_msg = "You do not have permission to adjust the instructions."
            raise serializers.ValidationError(err_msg)
        return value

    def validate_model(self, value):
        """
        Limit non-staff callers to the enabled models.

        ol-llm caches its catalog check per model id for the life of the
        worker, so an open field would let any caller grow that cache.
        """
        user = self.context.get("user")
        if not value or (user and (user.is_staff or user.is_superuser)):
            return value
        if not LLMModel.objects.filter(litellm_id=value, enabled=True).exists():
            err_msg = "Choose one of the available models."
            raise serializers.ValidationError(err_msg)
        return value


class RecommendationChatRequestSerializer(ChatRequestSerializer):
    """
    Serializer for requests sent to the syllabus chatbot.
    """

    search_filters = serializers.DictField(
        child=serializers.ListField(
            child=serializers.CharField(allow_blank=False, max_length=256),
            allow_empty=False,
            max_length=50,
        ),
        required=False,
        help_text=(
            "MIT Learn search filters to always apply, e.g. {'topic': ['Biology']}. "
            "They stay in effect for later messages in the thread until replaced; "
            "send {} to clear them. Filter values are not validated, and the "
            "search API ignores values it does not recognize."
        ),
    )

    def validate_search_filters(self, value):
        """Only allow filters the MIT Learn search API supports"""
        invalid = sorted(set(value) - set(RECOMMENDATION_SEARCH_FILTERS))
        if invalid:
            err_msg = f"Invalid search filters: {', '.join(invalid)}"
            raise serializers.ValidationError(err_msg)
        return value


class SyllabusChatRequestSerializer(ChatRequestSerializer):
    """
    Serializer for requests sent to the syllabus chatbot.
    """

    course_id = serializers.CharField(required=True, allow_blank=False)
    platform = serializers.CharField(required=False, allow_blank=True, allow_null=True)
    collection_name = serializers.CharField(
        required=False, allow_blank=True, allow_null=True
    )


class VideoGPTRequestSerializer(ChatRequestSerializer):
    """
    Serializer for requests sent to the video GPT chatbot.
    """

    transcript_asset_id = serializers.CharField(required=True, allow_blank=False)


class SupportChatRequestSerializer(ChatRequestSerializer):
    """
    Serializer for requests sent to the support chatbot.
    """

    page_url = serializers.URLField(required=False, allow_blank=True, max_length=2048)
    # Only used when learn-ai has no session of its own for the learner; the
    # consumer prefers the authenticated session over this.
    # max_length matches UserChatSession.support_ticket_email's column, so an
    # address that validates here can always be recorded against the session.
    user_email = serializers.EmailField(
        required=False, allow_blank=True, max_length=254
    )
    # Display name and account handle for hosts with no learn-ai session; the
    # consumer prefers the authenticated session over these, same as user_email.
    user_name = TruncatedCharField(required=False, allow_blank=True, max_length=255)
    user_username = TruncatedCharField(required=False, allow_blank=True, max_length=255)
    # Set by a widget that offers a Send button, so the learner's approval does
    # not depend on the bot recognising the word they typed.
    confirm = serializers.BooleanField(required=False, default=False)
    # The Cancel button, so cancelling doesn't depend on the button's label.
    cancel = serializers.BooleanField(required=False, default=False)
    # The widget's "contact the support team" button, so asking for a person
    # doesn't depend on wording.
    escalate = serializers.BooleanField(required=False, default=False)
    # The labels on the widget's Send and Cancel buttons, so the bot's replies
    # name what the learner sees. Any JSON value: one the bot can't use falls
    # back to the default instead of failing the turn.
    send_label = serializers.JSONField(required=False, allow_null=True, default="")
    cancel_label = serializers.JSONField(required=False, allow_null=True, default="")
    # The browser's IANA zone, for the ticket. Any JSON value: one the ticket
    # can't use is blanked instead of failing the turn.
    time_zone = serializers.JSONField(required=False, allow_null=True, default="")

    def validate_time_zone(self, value) -> str:
        """Keep a known IANA zone name, else blank."""
        return value if isinstance(value, str) and value in _known_time_zones() else ""


class UserChatSessionSerializer(serializers.ModelSerializer):
    """Serializer for user chat sessions"""

    class Meta:
        model = UserChatSession
        fields = (
            "thread_id",
            "title",
            "user",
            "created_on",
            "updated_on",
        )
        read_only_fields = ("created_on", "updated_on", "thread_id", "user")


class ChatRatingSerializer(serializers.ModelSerializer):
    """Serializer for creating and updating chat response ratings"""

    def validate_rating(self, value: str) -> str:
        """Ensure rating is valid"""
        if value and value not in ChatResponseScore.values():
            msg = f"Rating must be one of: {', '.join(ChatResponseScore.values())}"
            raise serializers.ValidationError(msg)
        # Verify this is an agent message (not human)
        checkpoint = self.context["checkpoint"]
        # writes is stored as None, not left out, when a checkpoint has no message.
        if not (checkpoint.metadata.get("writes") or {}).get("agent"):
            msg = "Can only rate agent responses"
            raise serializers.ValidationError(msg)
        return value

    def create(self, validated_data: dict) -> ChatResponseRating:
        """Create or update rating for a checkpoint"""
        checkpoint = self.context["checkpoint"]

        # Try to get existing rating (using checkpoint as primary key)
        rating, _ = ChatResponseRating.objects.update_or_create(
            checkpoint=checkpoint,
            defaults={
                "rating": validated_data["rating"],
                "rating_reason": validated_data.get("rating_reason", ""),
            },
        )
        # The rating is saved by now, so a broker that can't take the task is
        # logged rather than turned into an error for the learner.
        transaction.on_commit(
            lambda: record_rating_feedback.delay(checkpoint.pk), robust=True
        )
        return rating

    class Meta:
        model = ChatResponseRating
        fields = ["rating", "rating_reason"]


class ChatMessageSerializer(serializers.ModelSerializer):
    """
    Serializer for chat messages.  This serializer is used to return just the message,
    content and role, and is intended to backfill chat history in a frontend UI.
    """

    role = serializers.SerializerMethodField()
    step = serializers.SerializerMethodField()
    content = serializers.SerializerMethodField()
    rating = ChatRatingSerializer(read_only=True)

    @extend_schema_field(
        serializers.CharField(help_text="Message role. Valid options: 'agent', 'human'")
    )
    def get_role(self, instance):
        """Get the role (agent or human) of the message"""
        writes = instance.metadata.get("writes") or {}
        return "agent" if writes.get("agent") else "human"

    @extend_schema_field(
        serializers.IntegerField(help_text="Order of the message in the conversation")
    )
    def get_step(self, instance):
        """Get the step number from metadata"""
        return instance.metadata.get("step")

    @extend_schema_field(serializers.CharField(help_text="Message content"))
    def get_content(self, instance):
        """Get the content of the message from metadata"""
        role = self.get_role(instance)
        writes = instance.metadata.get("writes") or {}
        return (
            writes.get("agent", {})
            .get("messages", [{}])[0]
            .get("kwargs", {})
            .get("content")
            if role == "agent"
            else writes.get("__start__", {})
            .get("messages", [{}])[0]
            .get("kwargs", {})
            .get("content")
        )

    def to_representation(self, instance) -> dict:
        """Remove rating field for human messages"""
        data = super().to_representation(instance)
        if data["role"] == "human":
            data.pop("rating", None)  # Remove rating field for human messages
        return data

    class Meta:
        model = DjangoCheckpoint
        fields = [
            "id",
            "checkpoint_id",
            "role",
            "step",
            "thread_id",
            "content",
            "rating",
        ]


class TutorChatRequestSerializer(ChatRequestSerializer):
    """
    Serializer for requests sent to the tutor chatbot.
    """

    edx_module_id = serializers.CharField(required=True, allow_blank=False)
    block_siblings = serializers.ListField(
        child=serializers.CharField(), required=True, allow_empty=False
    )


class CanvasTutorChatRequestSerializer(ChatRequestSerializer):
    """
    Serializer for requests sent to the tutor chatbot.
    """

    problem_set_title = serializers.CharField(required=True, allow_blank=False)
    run_readable_id = serializers.CharField(required=True, allow_blank=False)
    object_id = serializers.SerializerMethodField()

    def get_object_id(self, obj):
        return f"{obj.get('run_readable_id', '')} - {obj.get('problem_set_title', '')}"

    def validate(self, attrs):
        attrs = super().validate(attrs)
        attrs["object_id"] = (
            f"{attrs.get('run_readable_id', '')} - {attrs.get('problem_set_title', '')}"
        )
        return attrs


class SupportWidgetTextSerializer(serializers.ModelSerializer):
    """Only the filled-in strings, so the widget keeps its default for the rest."""

    class Meta:
        model = SupportWidgetText
        fields = [
            "launcher_label",
            "escalate_label",
            "send_label",
            "cancel_label",
            "placeholder",
            "badge",
            "greeting",
            "hide_escalate_button",
        ]

    def to_representation(self, instance):
        return {
            key: value
            for key, value in super().to_representation(instance).items()
            if value
        }


class LLMModelSerializer(serializers.ModelSerializer):
    class Meta:
        model = LLMModel
        fields = ["provider", "name", "litellm_id"]
