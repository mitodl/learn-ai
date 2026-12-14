"""Constants for the AI Chat application."""

import dataclasses
import datetime
import re

from django.conf import settings
from named_enum import ExtendedEnum

HYBRID_SEARCH_FEATURE_FLAG = "bot_hybrid_search_enabled"
# Gives signed-in learners tools that read their own enrollments and records
ACCOUNT_TOOLS_FEATURE_FLAG = "bot_account_tools_enabled"
# Separate from ACCOUNT_TOOLS_FEATURE_FLAG: this gates the support bot trying
# to answer at all, so a later tool set inherits it, and so support answering
# can be turned off without taking AskTIM's account tools with it.
SUPPORT_ANSWERS_FEATURE_FLAG = "support_bot_answers_enabled"
# One switch for every ticket, not per learner: anonymous learners have no
# stable id. Lets routing stop without a redeploy.
TICKET_ROUTING_FEATURE_FLAG = "support_ticket_routing_enabled"
# Asks the learner for a ticket type's missing details before the review.
SUPPORT_TICKET_DETAILS_FEATURE_FLAG = "support_ticket_details_enabled"
# MIT Learn search filters a client can pin for a recommendation thread,
# e.g. a channel page's topic. The search tool always applies them.
RECOMMENDATION_SEARCH_FILTERS = (
    "certification",
    "certification_type",
    "course_feature",
    "delivery",
    "department",
    "free",
    "level",
    "ocw_topic",
    "offered_by",
    "platform",
    "professional",
    "resource_category",
    "resource_type",
    "resource_type_group",
    "topic",
)
GROUP_STAFF_AI_SYTEM_PROMPT_EDITORS = "ai_system_prompt_editors"
AI_ANONYMOUS_USER = "anonymous"
AI_THREAD_COOKIE_KEY = "ai_thread_auth"
AI_THREADS_ANONYMOUS_COOKIE_KEY = "ai_threads_anon"
AI_SESSION_COOKIE_KEY = "ai_odl_unique_id"
# Salt for signing thread cookies, so the signature is valid for nothing else
AI_THREAD_COOKIE_SALT = "ai_chatbots.thread"
AZURE_MODEL_PREFIX = "azure/"
# The application, as ol-llm and Opik name it.
APP_NAME = "learn-ai"
# litellm's names for providers that ol-llm and its model catalog name otherwise.
LITELLM_CATALOG_PROVIDERS = {
    "gemini": "google",
    "vertex_ai": "google-cloud",
    "together_ai": "together",
}
# The provider ol-llm sees for a model id litellm resolves to no provider, e.g. a
# name only the proxy knows. The catalog lists nothing under it.
UNRESOLVED_MODEL_PROVIDER = "unresolved"
AZURE_COGNITIVE_SERVICES_SCOPE = "https://cognitiveservices.azure.com/.default"


class LearningResourceType(ExtendedEnum):
    """Enum for LearningResource resource_type values"""

    course = "Course"
    program = "Program"
    learning_path = "Learning Path"
    podcast = "Podcast"
    podcast_episode = "Podcast Episode"
    video = "Video"
    video_playlist = "Video Playlist"
    document = "Document"


class OfferedBy(ExtendedEnum):
    """
    Enum for our Offered By labels. They are our MIT "brands" for LearningResources
    (Courses, Bootcamps, Programs) and are independent of what platform.
    User generated lists UserLists (like a learning path) don't have offered by "brand".
    Values are user-facing.
    These should be kept in sync with the LearningResourceOfferor model objects
    """

    mitx = "MITx"
    ocw = "MIT OpenCourseWare"
    bootcamps = "Bootcamps"
    xpro = "MIT xPRO"
    mitpe = "MIT Professional Education"
    see = "MIT Sloan Executive Education"


# Zendesk help center article search endpoint, appended to the help center base url
ZENDESK_ARTICLE_SEARCH_PATH = "/api/v2/help_center/articles/search.json"

# Zendesk ticket creation endpoint, appended to the API base url
ZENDESK_TICKET_PATH = "/api/v2/tickets.json"

# Zendesk OAuth token endpoint, appended to the API base url. Used to mint a
# client_credentials access token for ticket creation.
ZENDESK_OAUTH_TOKEN_PATH = "/oauth/tokens"  # noqa: S105

# Tag applied to every ticket filed by the support intake widget, so these can be
# told apart from tickets raised through the help center or by email.
ZENDESK_SUPPORT_INTAKE_TAG = "tim_support_intake"

# Added when the requester address was asserted by the caller rather than taken
# from an authenticated session, so support does not read it as confirmed.
ZENDESK_UNVERIFIED_REQUESTER_TAG = "tim_unverified_requester"

# The bot asked the learner for missing details before the review.
TICKET_DETAILS_ASKED_TAG = "tim_details_asked"

# Zendesk refused the routed ticket (422), so it was filed without its group,
# Type and Ticket Type option.
ZENDESK_ROUTING_REFUSED_TAG = "tim_routing_refused"

# The same warning in the body. The name and username fields look no different
# when a learner typed them than when a session vouched for them, and an agent
# about to act on the ticket reads the body rather than the tag list.
ZENDESK_UNVERIFIED_REQUESTER_NOTE = (
    "Note: nothing on this request confirmed the requester. Treat the email "
    "address, and any name or username shown on this ticket, as unconfirmed."
)

# What the requester was on, derived from the User-Agent. A controlled
# vocabulary, because tags are what agents filter views on; the verbatim user
# agent goes in the ticket body for anything finer. Nothing is tagged when the
# header is missing or ambiguous - a wrong device is worse than no device.
ZENDESK_DEVICE_MOBILE_TAG = "tim_device_mobile"
ZENDESK_DEVICE_TABLET_TAG = "tim_device_tablet"
ZENDESK_DEVICE_DESKTOP_TAG = "tim_device_desktop"

# Stands in for the learner's own words on an unverified ticket: a
# received-request trigger puts the subject straight into an email to an address
# nobody has proved belongs to whoever typed it.
ZENDESK_UNVERIFIED_SUBJECT = "Support request from MIT Open Learning"

# An email address anywhere in a message, apostrophes in the name included.
EMAIL_IN_MESSAGE = re.compile(r"[^@\s,;<>()\[\]]+@[^@\s,;<>()\[\]]+\.[A-Za-z]{2,}")

# The longest meaning a ticket type sends the model. Provisional: the decision
# model's per-question token limit is unknown.
TICKET_ROUTING_MAX_MEANING_LENGTH = 200

# Zendesk help center category ids, as listed by the public category endpoint:
#   curl -sL https://support.learn.mit.edu/api/v2/help_center/categories.json
#     41249004008859  About MIT Learn
#     41410514373019  Universal Learning
#     41750628505627  MITx
#     41249375945243  MIT xPRO
#     41249707771035  MIT OpenCourseWare (OCW)

# Mapping from platform to zendesk category id
ZENDESK_PLATFORM_CATEGORY_IDS = {
    # MIT OpenCourseWare (OCW)
    "ocw": "41249707771035",
    # MITx, which covers the MITx courses now hosted on MIT Learn / MITx Online
    "mitxonline": "41750628505627",
    "edx": "41750628505627",
    # MIT xPRO, including its Emeritus, Global Alumni and WHU partner courses,
    # which each have their own section under the xPRO category
    "xpro": "41249375945243",
    "emeritus": "41249375945243",
    "globalalumni": "41249375945243",
    "whu": "41249375945243",
}

# Universal AI (UAI) courses and programs are hosted on MITx Online, so their
# platform code is "mitxonline", but their support articles live in the
# "Universal Learning" category instead of the MITx one.  Only the readable id
# distinguishes them, and it comes in two shapes: program-v1:UAI+B2C* for the
# programs and course-v1:UAI_SOURCE+UAI.* for the courses.
ZENDESK_UNIVERSAL_LEARNING_CATEGORY_ID = "41410514373019"
UAI_READABLE_ID_REGEX = re.compile(r"^(?:course|program)-v1:UAI(?:_\w+)?\+")


class ChatResponseScore(ExtendedEnum):
    """Enum for chat response ratings"""

    like = "like"
    dislike = "dislike"
    no_rating = ""


# The checkpoint metadata key holding the ol-llm trace of the turn that wrote the
# checkpoint, as dataclasses.asdict(ol_llm.tracing.TraceRef), so a rating of the
# reply can be recorded on that trace.
TRACE_METADATA_KEY = "ol_llm_trace"
# The Opik feedback score a learner's rating is recorded as, and its value per
# rating. A cleared rating has none: ol-llm has no way to remove a recorded score.
RATING_FEEDBACK_NAME = "learner_rating"
RATING_FEEDBACK_VALUES = {
    ChatResponseScore.like.value: 1.0,
    ChatResponseScore.dislike.value: 0.0,
}


@dataclasses.dataclass
class ChatbotCookie:
    name: str
    value: str
    path: str = "/"
    max_age: datetime.datetime | None = None

    def __str__(self) -> str:
        """
        Represent the cookie as a string
        """
        expire_str = f"Max-Age={self.max_age}" if self.max_age is not None else ""
        cross_site = (
            "SameSite=None;Secure;" if settings.AI_CHATBOTS_COOKIE_CROSS_SITE else ""
        )
        return f"{self.name}={self.value};Path={self.path};{expire_str};{cross_site}"


WRITES_MAPPING = {"human": "__start__", "ai": "agent", "tool": "tools"}
