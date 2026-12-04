"""ai_chabots models"""

import re

from django.core.exceptions import ValidationError
from django.core.validators import RegexValidator
from django.db import models

from ai_chatbots.constants import (
    TICKET_ROUTING_MAX_MEANING_LENGTH,
    TICKET_ROUTING_MAX_OPTIONS,
    ChatResponseScore,
)
from main import settings
from main.models import TimestampedModel


class UserChatSession(TimestampedModel):
    """Associate LangGraph threads with users"""

    thread_id = models.TextField(unique=True)
    user = models.ForeignKey(
        settings.AUTH_USER_MODEL, on_delete=models.CASCADE, null=True
    )
    dj_session_key = models.CharField(max_length=512, blank=True, db_index=True)
    title = models.CharField(max_length=255, blank=True)
    agent = models.CharField(max_length=128, blank=True, db_index=True)
    object_id = models.CharField(max_length=256, blank=True, db_index=True)
    # Set once a ticket is filed for this thread, so a learner who keeps typing
    # cannot open a second one.
    support_ticket_reference = models.CharField(max_length=64, blank=True, default="")
    support_ticket_email = models.EmailField(blank=True, default="")

    def __str__(self):
        user_id = self.user.global_id if self.user else self.dj_session_key
        return f"{user_id}-{self.thread_id}"


class DjangoCheckpointWrite(models.Model):
    """
    Temporary checkpoint data.
    """

    session = models.ForeignKey(UserChatSession, on_delete=models.CASCADE, null=True)
    thread_id = models.TextField()
    checkpoint_ns = models.TextField()
    checkpoint_id = models.TextField()
    task_id = models.TextField()
    idx = models.IntegerField()
    channel = models.TextField()
    type = models.TextField(blank=True, null=True)  # noqa: DJ001
    blob = models.BinaryField()
    task_path = models.TextField()

    class Meta:
        unique_together = (
            ("thread_id", "checkpoint_ns", "checkpoint_id", "task_id", "idx"),
        )

    def __str__(self):
        return f"{self.thread_id}-{self.checkpoint_id}-{self.idx}"


class DjangoCheckpoint(models.Model):
    """
    Checkpoint created by the DjangoSaver checkpointer class.
    """

    created_on = models.DateTimeField(
        auto_now_add=True, db_index=True, null=True
    )  # UTC
    session = models.ForeignKey(UserChatSession, on_delete=models.CASCADE, null=True)
    thread_id = models.TextField()
    checkpoint_ns = models.TextField()
    checkpoint_id = models.TextField()
    parent_checkpoint_id = models.TextField(blank=True, null=True)  # noqa: DJ001
    type = models.TextField(blank=True, null=True)  # noqa: DJ001
    checkpoint = models.JSONField()
    metadata = models.JSONField()

    class Meta:
        unique_together = (("thread_id", "checkpoint_ns", "checkpoint_id"),)
        indexes = [
            # Composite index for queries that use all three fields
            models.Index(
                fields=["thread_id", "checkpoint_ns", "checkpoint_id"],
                name="checkpoint_lookup_idx",
            ),
            # Individual index for thread_id queries
            models.Index(fields=["thread_id"], name="thread_lookup_idx"),
        ]

    def __str__(self):
        return f"{self.thread_id}-{self.checkpoint_id}-{self.type}"


class TutorBotOutput(models.Model):
    """
    Store  chat history and internal state for the tutor chatbot
    """

    created_on = models.DateTimeField(
        auto_now_add=True, db_index=True, null=True
    )  # UTC
    session = models.ForeignKey(UserChatSession, on_delete=models.CASCADE, null=True)
    thread_id = models.TextField()
    chat_json = models.JSONField()
    edx_module_id = models.CharField(max_length=255, blank=True)

    def __str__(self):
        return f"{self.thread_id}"


class LLMModel(models.Model):
    litellm_id = models.CharField(max_length=512, primary_key=True)
    provider = models.CharField(max_length=255)
    name = models.CharField(max_length=255)
    enabled = models.BooleanField(default=True)
    temperature = models.FloatField(default=None, null=True)
    reasoning_effort = models.CharField(max_length=16, blank=True)

    def __str__(self):
        return f"{self.provider} - {self.name}"


class ChatResponseRating(models.Model):
    """Store user ratings for AI chatbot responses"""

    RATING_CHOICES = [
        (ChatResponseScore.like.value, ChatResponseScore.like.value.capitalize()),
        (ChatResponseScore.dislike.value, ChatResponseScore.dislike.value.capitalize()),
        (ChatResponseScore.no_rating.value, "No Rating"),
    ]

    checkpoint = models.OneToOneField(
        DjangoCheckpoint,
        on_delete=models.CASCADE,
        related_name="rating",
        primary_key=True,
    )
    rating = models.CharField(
        max_length=10, choices=RATING_CHOICES, db_index=True, blank=True
    )
    rating_reason = models.TextField(blank=True)
    created_on = models.DateTimeField(auto_now_add=True)
    updated_on = models.DateTimeField(auto_now=True)

    class Meta:
        indexes = [
            models.Index(fields=["rating"], name="rating_value_idx"),
        ]

    def __str__(self):
        return f"{self.checkpoint.checkpoint_id}-{self.rating}"


# The widget's own defaults, in smoot-design ContactUsLauncher.
SUPPORT_WIDGET_SEND_DEFAULT = "Send request"
SUPPORT_WIDGET_CANCEL_DEFAULT = "Cancel"
MARKDOWN_IMAGE = re.compile(r"!\[")
# A pressed chip's label becomes the learner's own message, which renders as
# Markdown, so chip labels are held to letters, numbers and plain punctuation.
PLAIN_LABEL = re.compile(r"[^\W_](?:[^\W_]|[ .,!?'\u2019\"()\-:;&/])*")
NUMBERED_LIST_START = re.compile(r"\d+[.)]")
# The widget trims U+FEFF like whitespace; Python's strip() doesn't.
EDGE_SPACE = re.compile(r"^[\s\ufeff]+|[\s\ufeff]+$")
# The bot's replies render as Markdown, which turns these into links.
AUTOLINK = re.compile(r"://|www\.", re.IGNORECASE)
REQUEST_LABEL_MAX_LENGTH = 40


def is_plain_label(label: str) -> bool:
    """Whether a chip label is plain text, safe to show as a message or in a reply."""
    return bool(
        PLAIN_LABEL.fullmatch(label)
        and not NUMBERED_LIST_START.match(label)
        and not AUTOLINK.search(label)
    )


def request_label(value: object) -> str | None:
    """Return a label the widget sent, trimmed, or None if it can't be used."""
    if not isinstance(value, str):
        return None
    label = EDGE_SPACE.sub("", value)
    if len(label) > REQUEST_LABEL_MAX_LENGTH or not is_plain_label(label):
        return None
    return label


def same_label(a: str, b: str) -> bool:
    """
    Screen readers collapse runs of spaces, so "Send  request" and "Send request"
    name the same button. The widget compares the same way.
    """
    return " ".join(a.split()).casefold() == " ".join(b.split()).casefold()


class SupportWidgetText(TimestampedModel):
    """
    The Contact us widget's text, edited by product in the admin. One row. A blank
    field leaves the widget's built-in default in place.
    """

    launcher_label = models.CharField(
        max_length=40, blank=True, help_text='Blank shows "Contact us".'
    )
    escalate_label = models.CharField(
        max_length=60, blank=True, help_text='Blank shows "Contact the support team".'
    )
    send_label = models.CharField(
        max_length=40,
        blank=True,
        help_text=(
            f'Blank shows "{SUPPORT_WIDGET_SEND_DEFAULT}". The bot\'s replies use '
            "this name too."
        ),
    )
    cancel_label = models.CharField(
        max_length=40,
        blank=True,
        help_text=(
            f'Blank shows "{SUPPORT_WIDGET_CANCEL_DEFAULT}". The bot\'s replies use '
            "this name too."
        ),
    )
    placeholder = models.CharField(
        max_length=80, blank=True, help_text='Blank shows "Describe what you need".'
    )
    badge = models.CharField(
        max_length=30, blank=True, help_text='Blank shows "AI ASSISTANT".'
    )
    greeting = models.TextField(
        max_length=1000,
        blank=True,
        help_text="Markdown, no images. Blank shows the built-in greeting.",
    )

    class Meta:
        verbose_name_plural = "support widget text"

    def __str__(self):
        return "Support widget text"

    def clean_fields(self, exclude=None):
        # Trimmed first, so a padded label isn't refused for its length.
        for field in self._meta.get_fields():
            if isinstance(field, models.CharField | models.TextField):
                setattr(self, field.name, EDGE_SPACE.sub("", getattr(self, field.name)))
        super().clean_fields(exclude=exclude)

    def clean(self):
        errors = {}
        for field in ("send_label", "cancel_label", "escalate_label"):
            label = getattr(self, field)
            if same_label(label, "send"):
                errors[field] = (
                    '"Send" is already the name of the button that sends a message.'
                )
            elif label and not is_plain_label(label):
                errors[field] = (
                    "Use letters, numbers, spaces and . , ! ? ' \" ( ) - : ; & /, "
                    "starting with a letter or number, and no web addresses."
                )
        if MARKDOWN_IMAGE.search(self.greeting):
            errors["greeting"] = "Images can't be used in the greeting."
        send = self.send_label or SUPPORT_WIDGET_SEND_DEFAULT
        cancel = self.cancel_label or SUPPORT_WIDGET_CANCEL_DEFAULT
        if same_label(send, cancel):
            errors["send_label"] = (
                f'The Send and Cancel buttons can\'t both say "{send}".'
            )
        if errors:
            raise ValidationError(errors)

    def save(self, *args, **kwargs):
        # Writes outside the admin (shell, scripts) skip full_clean() otherwise.
        self.full_clean()
        super().save(*args, **kwargs)


ROUTING_KEY = RegexValidator(
    # \Z, not $: $ also matches before a trailing newline.
    r"^[a-z0-9_]+\Z",
    "Lowercase letters, digits and underscores only: the key becomes a Zendesk tag.",
)
MEANING_HELP = (
    "Sent to the model as what this option means. Editing it changes how tickets "
    "are classified, so treat it like a prompt change."
)


class RoutingConfigRow(TimestampedModel):
    """A row of the ticket routing configuration."""

    class Meta:
        abstract = True

    def save(self, *args, **kwargs):
        # The guards hold for shell writes too, not only the admin.
        self.full_clean()
        super().save(*args, **kwargs)


class SupportTeam(RoutingConfigRow):
    """Who owns a ticket, and the Zendesk group it is put in."""

    key = models.CharField(
        max_length=40,
        unique=True,
        validators=[ROUTING_KEY],
        help_text=(
            # No angle brackets: admin renders help_text as HTML.
            "Used in the ticket's tag, such as tim_team_mit_learn. Name it after "
            "its Zendesk group."
        ),
    )
    label = models.CharField(max_length=80)
    zendesk_group_id = models.PositiveBigIntegerField(
        default=0,
        help_text=(
            "Group ids differ per Zendesk instance. 0 leaves the group to Zendesk's "
            "own triggers."
        ),
    )

    class Meta:
        ordering = ("key",)

    def __str__(self):
        return self.label


class SupportTicketType(RoutingConfigRow):
    """What a support request is about. The model picks one of the active types."""

    key = models.CharField(
        max_length=40,
        unique=True,
        validators=[ROUTING_KEY],
        help_text=(
            "Used in the ticket's tag, such as tim_type_technical_issue. Use the "
            "Ticket Type option's value where there is one."
        ),
    )
    label = models.CharField(max_length=80)
    meaning = models.CharField(
        max_length=TICKET_ROUTING_MAX_MEANING_LENGTH, help_text=MEANING_HELP
    )
    zendesk_value = models.CharField(
        max_length=80,
        blank=True,
        help_text=(
            "Its option value in the Zendesk Ticket Type dropdown, such as "
            "technical_issue. Blank leaves the field unset."
        ),
    )
    ZENDESK_TICKET_TYPE_CHOICES = [
        ("", "Leave unset"),
        ("question", "Question"),
        ("incident", "Incident"),
        ("problem", "Problem"),
        ("task", "Task"),
    ]
    zendesk_ticket_type = models.CharField(
        max_length=10,
        choices=ZENDESK_TICKET_TYPE_CHOICES,
        blank=True,
        help_text="Zendesk's built-in Type field for these tickets.",
    )
    low_priority = models.BooleanField(
        default=False,
        help_text=(
            "Filed as low priority unless the learner is blocked or has a deadline "
            "within 48 hours. For requests that need no fix, such as suggestions."
        ),
    )
    team = models.ForeignKey(
        SupportTeam,
        on_delete=models.PROTECT,
        null=True,
        blank=True,
        help_text="Who owns these tickets. Blank leaves the group to Zendesk.",
    )
    active = models.BooleanField(default=True)
    order = models.PositiveIntegerField(default=0)

    class Meta:
        ordering = ("order", "key")

    def __str__(self):
        return self.label

    def clean(self):
        if (
            self.active
            and SupportTicketType.objects.filter(active=True)
            .exclude(pk=self.pk)
            .count()
            >= TICKET_ROUTING_MAX_OPTIONS
        ):
            raise ValidationError(
                {
                    "active": (
                        f"At most {TICKET_ROUTING_MAX_OPTIONS} types can be active, "
                        "the most the model can choose between."
                    )
                }
            )
