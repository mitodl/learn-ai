"""
Django settings for main.


For more information on this file, see
https://docs.djangoproject.com/en/1.10/topics/settings/

For the full list of settings and their values, see
https://docs.djangoproject.com/en/1.10/ref/settings/

"""

# pylint:disable=wildcard-import,unused-wildcard-import)
import datetime
import logging
import os
import platform
from urllib.parse import urljoin

import dj_database_url
from celery.schedules import crontab
from django.core.exceptions import ImproperlyConfigured
from mitol.common.envs import import_settings_modules

from main.envs import (
    get_bool,
    get_float,
    get_int,
    get_list_of_str,
    get_string,
)
from main.sentry import init_sentry
from openapi.settings_spectacular import open_spectacular_settings

VERSION = "2026.12.17.1"

log = logging.getLogger()

REDIS_URL = get_string("REDIS_URL", get_string("REDISCLOUD_URL", None))
CELERY_BROKER_URL = get_string("CELERY_BROKER_URL", REDIS_URL)
ENVIRONMENT = get_string("MITOL_ENVIRONMENT", "dev")
DEFAULT_AUTO_FIELD = "django.db.models.AutoField"

# Opik calls sentry_sdk.init() with Comet's own DSN as soon as it's imported
# (opik/__init__.py, gated on this env var), which replaces the client our
# init_sentry() below installs and silently swallows every request-time error
# for the rest of the process. Must be set before the first `import opik`
# anywhere in the process, so it's set here, ahead of every other import that
# could reach opik transitively.
os.environ.setdefault("OPIK_SENTRY_ENABLE", "false")
# opik >= 2.2 also reports SDK usage events to stats.comet.com unless this is
# false (each event once per process, e.g. the first OpikTracer we build). It
# is read on the first tracked event, so setting it here is early enough.
os.environ.setdefault("OPIK_ANALYTICS_ENABLE", "false")

# initialize Sentry before doing anything else so we capture any config errors
SENTRY_DSN = get_string("SENTRY_DSN", "")
SENTRY_LOG_LEVEL = get_string("SENTRY_LOG_LEVEL", "ERROR")
SENTRY_TRACES_SAMPLE_RATE = get_float("SENTRY_TRACES_SAMPLE_RATE", 0)
SENTRY_PROFILES_SAMPLE_RATE = get_float("SENTRY_PROFILES_SAMPLE_RATE", 0)
init_sentry(
    dsn=SENTRY_DSN,
    environment=ENVIRONMENT,
    version=VERSION,
    log_level=SENTRY_LOG_LEVEL,
    traces_sample_rate=SENTRY_TRACES_SAMPLE_RATE,
    profiles_sample_rate=SENTRY_PROFILES_SAMPLE_RATE,
)

BASE_DIR = os.path.dirname(  # noqa: PTH120
    os.path.dirname(os.path.abspath(__file__))  # noqa: PTH100, PTH120
)

# Quick-start development settings - unsuitable for production
# See https://docs.djangoproject.com/en/1.8/howto/deployment/checklist/

# SECURITY WARNING: keep the secret key used in production secret!
SECRET_KEY = get_string("SECRET_KEY", "terribly_unsafe_default_secret_key")

# SECURITY WARNING: don't run with debug turned on in production!
DEBUG = get_bool("DEBUG", False)  # noqa: FBT003

ALLOWED_HOSTS = ["*"]

SECURE_SSL_REDIRECT = get_bool("MITOL_SECURE_SSL_REDIRECT", True)  # noqa: FBT003
# Trust the X-Forwarded-Proto header set by the TLS-terminating proxy so Django
# recognizes requests as already secure. Without this, SECURE_SSL_REDIRECT's True
# default sends every proxied request into an infinite redirect loop.
SECURE_PROXY_SSL_HEADER = ("HTTP_X_FORWARDED_PROTO", "https")
SECURE_REDIRECT_EXEMPT = [
    "^health/startup/$",
    "^health/liveness/$",
    "^health/readiness/$",
    "^health/full/$",
]

SITE_ID = 1
APP_BASE_URL = get_string("MITOL_APP_BASE_URL", None)
if not APP_BASE_URL:
    msg = "MITOL_APP_BASE_URL is not set"
    raise ImproperlyConfigured(msg)
MITOL_TITLE = get_string("MITOL_TITLE", "MIT Learn")


# Application definition

INSTALLED_APPS = (
    "django.contrib.admin",
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "django.contrib.messages",
    "django.contrib.staticfiles",
    "django.contrib.humanize",
    "django.contrib.sites",
    "django_filters",
    "django_scim",
    "rest_framework",
    "drf_spectacular",
    "oauth2_provider",
    "server_status",
    "anymail",
    "hijack",
    "hijack.contrib.admin",
    "guardian",
    "channels",
    "mitol.observability.apps.ObservabilityConfig",
    # Put our apps after this point
    "main",
    "openapi",
    "users",
    # After users: both ship a promote_user command, and the first app listed wins.
    "mitol.apigateway.apps.ApigatewayApp",
    "ai_chatbots",
    "health_check",
    "health_check.cache",
)

HEALTH_CHECK = {
    "SUBSETS": {
        # The 'startup' subset includes checks that must pass before the application can
        # start.
        "startup": [
            "health_check.backends.MigrationsHealthCheck",  # Migrations applied.
            "health_check.cache.CacheBackend",  # Cache operational.
            "health_check.backends.DatabaseBackend",  # Database alive.
        ],
        # The 'liveness' subset includes checks to determine if the application is
        # running.
        "liveness": [
            "health_check.backends.DatabaseBackend",  # Minimal check.
        ],
        # The 'readiness' subset includes checks to determine if the application is
        # ready to serve requests.
        "readiness": [
            "health_check.cache.CacheBackend",  # Cache ready.
            "health_check.backends.DatabaseBackend",  # Database ready.
        ],
        # The 'full' subset includes all available health checks for a comprehensive
        # status report.
        "full": [
            "health_check.backends.MigrationsHealthCheck",  # Migrations applied.
            "health_check.cache.CacheBackend",  # Cache operational.
            "health_check.backends.DatabaseBackend",  # Database alive.
        ],
    }
}

if not get_bool("RUN_DATA_MIGRATIONS", default=False):
    MIGRATION_MODULES = {"data_fixtures": None}

# Use the custom user model.
AUTH_USER_MODEL = "users.User"

# OAuth2TokenMiddleware must be before SCIMAuthCheckMiddleware
# in order to insert request.user into the request.
MIDDLEWARE = (
    "django.middleware.security.SecurityMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    "mitol.apigateway.middleware.ApisixUserMiddleware",
    "django.contrib.messages.middleware.MessageMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
    "hijack.middleware.HijackUserMiddleware",
)

# CORS--- Used when initializing starlette.middleware.cors
CORS_ALLOW_ORIGINS = get_list_of_str("CORS_ALLOW_ORIGINS", [])
CORS_ALLOW_METHODS = get_list_of_str(
    "CORS_ALLOW_METHODS",
    [
        "POST",
        "OPTIONS",
    ],
)
CORS_ALLOW_CREDENTIALS = get_bool("CORS_ALLOW_CREDENTIALS", True)  # noqa: FBT003
CORS_ALLOW_HEADERS = (
    # defaults
    "accept",
    "authorization",
    "content-type",
    "user-agent",
    "x-csrftoken",
    "x-requested-with",
    # sentry tracing
    "baggage",
    "sentry-trace",
)
CORS_ALLOWED_ORIGINS = get_list_of_str("CORS_ALLOWED_ORIGINS", [])
CORS_ALLOWED_ORIGIN_REGEXES = get_list_of_str("CORS_ALLOWED_ORIGIN_REGEXES", [])

SECURE_CROSS_ORIGIN_OPENER_POLICY = get_string(
    "SECURE_CROSS_ORIGIN_OPENER_POLICY",
    "same-origin",
)

CSRF_COOKIE_SECURE = get_bool("CSRF_COOKIE_SECURE", True)  # noqa: FBT003
CSRF_COOKIE_DOMAIN = get_string("CSRF_COOKIE_DOMAIN", None)
CSRF_COOKIE_NAME = get_string("CSRF_COOKIE_NAME", "csrftoken")

CSRF_HEADER_NAME = get_string("CSRF_HEADER_NAME", "HTTP_X_CSRFTOKEN")

CSRF_TRUSTED_ORIGINS = get_list_of_str("CSRF_TRUSTED_ORIGINS", [])

SESSION_COOKIE_DOMAIN = get_string("SESSION_COOKIE_DOMAIN", None)
SESSION_COOKIE_NAME = get_string("SESSION_COOKIE_NAME", "sessionid")


SESSION_ENGINE = "django.contrib.sessions.backends.signed_cookies"

ROOT_URLCONF = "main.urls"

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [
            BASE_DIR + "/templates/",
        ],
        "APP_DIRS": True,
        "OPTIONS": {
            "context_processors": [
                "django.template.context_processors.debug",
                "django.template.context_processors.request",
                "django.contrib.auth.context_processors.auth",
                "django.contrib.messages.context_processors.messages",
            ]
        },
    }
]

ASGI_APPLICATION = "main.asgi.application"

# Database
# https://docs.djangoproject.com/en/1.8/ref/settings/#databases
# Uses DATABASE_URL to configure with sqlite default:
# For URL structure:
# https://github.com/kennethreitz/dj-database-url
DEFAULT_DATABASE_CONFIG = dj_database_url.parse(
    get_string(
        "DATABASE_URL",
        "sqlite:///{}".format(os.path.join(BASE_DIR, "db.sqlite3")),  # noqa: PTH118
    )
)
DEFAULT_DATABASE_CONFIG["CONN_MAX_AGE"] = get_int("MITOL_DB_CONN_MAX_AGE", 0)

if get_bool("MITOL_DB_DISABLE_SSL", False):  # noqa: FBT003
    DEFAULT_DATABASE_CONFIG["OPTIONS"] = {}
else:
    DEFAULT_DATABASE_CONFIG["OPTIONS"] = {"sslmode": "require"}

DATABASES = {"default": DEFAULT_DATABASE_CONFIG}

EXTERNAL_MODELS = ["programcertificate"]

# Internationalization
# https://docs.djangoproject.com/en/1.8/topics/i18n/

LANGUAGE_CODE = "en-us"

TIME_ZONE = "UTC"

USE_I18N = True

USE_TZ = True

# Social Auth configurations - [START]
# No ModelBackend. The APISIX middleware logs a session out when the gateway's
# userinfo header disappears only if the session was stored under a
# RemoteUserBackend, so a ModelBackend session would outlive a gateway logout.
# Leaving ModelBackend out makes Django drop the sessions the old middleware
# stored under it; the header re-establishes them through ApisixRemoteUserBackend.
AUTHENTICATION_BACKENDS = (
    "mitol.apigateway.backends.ApisixRemoteUserBackend",
    "guardian.backends.ObjectPermissionBackend",
)


# https://docs.djangoproject.com/en/1.8/howto/static-files/
STATIC_URL = "/static/"
CLOUDFRONT_DIST = get_string("CLOUDFRONT_DIST", None)
if CLOUDFRONT_DIST:
    STATIC_URL = urljoin(f"https://{CLOUDFRONT_DIST}.cloudfront.net", STATIC_URL)

STATIC_ROOT = "staticfiles"
STATICFILES_DIRS = [os.path.join(BASE_DIR, "static")]  # noqa: PTH118

# Important to define this so DEBUG works properly
INTERNAL_IPS = (get_string("HOST_IP", "127.0.0.1"),)

NOTIFICATION_ATTEMPT_RATE_LIMIT = "600/m"

NOTIFICATION_ATTEMPT_CHUNK_SIZE = 100

# Configure e-mail settings
EMAIL_BACKEND = get_string(
    "MITOL_EMAIL_BACKEND", "django.core.mail.backends.smtp.EmailBackend"
)
EMAIL_HOST = get_string("MITOL_EMAIL_HOST", "localhost")
EMAIL_PORT = get_int("MITOL_EMAIL_PORT", 25)
EMAIL_HOST_USER = get_string("MITOL_EMAIL_USER", "")
EMAIL_HOST_PASSWORD = get_string("MITOL_EMAIL_PASSWORD", "")
EMAIL_USE_TLS = get_bool("MITOL_EMAIL_TLS", False)  # noqa: FBT003
EMAIL_SUPPORT = get_string("MITOL_SUPPORT_EMAIL", "")
DEFAULT_FROM_EMAIL = get_string("MITOL_FROM_EMAIL", "webmaster@localhost")

MAILGUN_SENDER_DOMAIN = get_string("MAILGUN_SENDER_DOMAIN", None)
if not MAILGUN_SENDER_DOMAIN:
    msg = "MAILGUN_SENDER_DOMAIN not set"
    raise ImproperlyConfigured(msg)
MAILGUN_KEY = get_string("MAILGUN_KEY", None)
if not MAILGUN_KEY:
    msg = "MAILGUN_KEY not set"
    raise ImproperlyConfigured(msg)
MAILGUN_RECIPIENT_OVERRIDE = get_string("MAILGUN_RECIPIENT_OVERRIDE", None)
MAILGUN_FROM_EMAIL = get_string("MAILGUN_FROM_EMAIL", "no-reply@example.com")
MAILGUN_BCC_TO_EMAIL = get_string("MAILGUN_BCC_TO_EMAIL", None)

ANYMAIL = {
    "MAILGUN_API_KEY": MAILGUN_KEY,
    "MAILGUN_SENDER_DOMAIN": MAILGUN_SENDER_DOMAIN,
}

NOTIFICATION_EMAIL_BACKEND = get_string(
    "MITOL_NOTIFICATION_EMAIL_BACKEND", "anymail.backends.test.EmailBackend"
)
# e-mail configurable admins
ADMIN_EMAIL = get_string("MITOL_ADMIN_EMAIL", "")
ADMINS = (("Admins", ADMIN_EMAIL),) if ADMIN_EMAIL != "" else ()

# embed.ly configuration
EMBEDLY_KEY = get_string("EMBEDLY_KEY", None)
EMBEDLY_EMBED_URL = get_string("EMBEDLY_EMBED_URL", "https://api.embed.ly/1/oembed")
EMBEDLY_EXTRACT_URL = get_string("EMBEDLY_EMBED_URL", "https://api.embed.ly/1/extract")

HOSTNAME = platform.node().split(".")[0]

# LOGGING is provided by mitol-django-observability (structlog-based, JSON in prod).
# Log levels are controlled via LOG_LEVEL (root) and DJANGO_LOG_LEVEL environment
# variables, read directly by the plugin.
from mitol.observability.settings.logging import LOGGING  # noqa: E402, F401

STATUS_TOKEN = get_string("STATUS_TOKEN", "")

GA_TRACKING_ID = get_string("GA_TRACKING_ID", "")
GA_G_TRACKING_ID = get_string("GA_G_TRACKING_ID", "")

REACT_GA_DEBUG = get_bool("REACT_GA_DEBUG", False)  # noqa: FBT003

RECAPTCHA_SITE_KEY = get_string("RECAPTCHA_SITE_KEY", "")
RECAPTCHA_SECRET_KEY = get_string("RECAPTCHA_SECRET_KEY", "")

MEDIA_ROOT = get_string("MEDIA_ROOT", "/var/media/")
MEDIA_URL = "/media/"
MITOL_USE_S3 = get_bool("MITOL_USE_S3", False)  # noqa: FBT003
AWS_ACCESS_KEY_ID = get_string("AWS_ACCESS_KEY_ID", False)  # noqa: FBT003
AWS_SECRET_ACCESS_KEY = get_string("AWS_SECRET_ACCESS_KEY", False)  # noqa: FBT003
AWS_STORAGE_BUCKET_NAME = get_string("AWS_STORAGE_BUCKET_NAME", False)  # noqa: FBT003
AWS_QUERYSTRING_AUTH = get_string("AWS_QUERYSTRING_AUTH", False)  # noqa: FBT003
# Provide nice validation of the configuration
if MITOL_USE_S3 and (
    not AWS_ACCESS_KEY_ID or not AWS_SECRET_ACCESS_KEY or not AWS_STORAGE_BUCKET_NAME
):
    msg = "You have enabled S3 support, but are missing one of AWS_ACCESS_KEY_ID, \
    AWS_SECRET_ACCESS_KEY, or AWS_STORAGE_BUCKET_NAME"
    raise ImproperlyConfigured(msg)
if MITOL_USE_S3:
    STORAGES = {
        "default": {
            "BACKEND": "storages.backends.s3boto3.S3Boto3Storage",
        },
        "staticfiles": {
            "BACKEND": "django.contrib.staticfiles.storage.StaticFilesStorage",
        },
    }


# django cache back-ends
CACHES = {
    "default": {
        "BACKEND": "django.core.cache.backends.locmem.LocMemCache",
        "LOCATION": "local-in-memory-cache",
    },
    # cache specific to widgets
    "external_assets": {
        "BACKEND": "django.core.cache.backends.db.DatabaseCache",
        "LOCATION": "external_asset_cache",
    },
    # general durable cache (redis should be considered ephemeral)
    "durable": {
        "BACKEND": "django.core.cache.backends.db.DatabaseCache",
        "LOCATION": "durable_cache",
    },
    "redis": {
        "BACKEND": "django_redis.cache.RedisCache",
        "LOCATION": CELERY_BROKER_URL,
        "OPTIONS": {
            "CLIENT_CLASS": "django_redis.client.DefaultClient",
            # redis-py waits forever by default, so a Redis that stops answering
            # would hang every chat request that reads this cache.
            "SOCKET_CONNECT_TIMEOUT": 1,
            "SOCKET_TIMEOUT": 1,
        },
    },
}

# JWT authentication settings
MITOL_JWT_SECRET = get_string(
    "MITOL_JWT_SECRET", "terribly_unsafe_default_jwt_secret_key"
)

MITOL_COOKIE_NAME = get_string("MITOL_COOKIE_NAME", None)
if not MITOL_COOKIE_NAME:
    msg = "MITOL_COOKIE_NAME is not set"
    raise ImproperlyConfigured(msg)
MITOL_COOKIE_DOMAIN = get_string("MITOL_COOKIE_DOMAIN", None)
if not MITOL_COOKIE_DOMAIN:
    msg = "MITOL_COOKIE_DOMAIN is not set"
    raise ImproperlyConfigured(msg)

MITOL_UNSUBSCRIBE_TOKEN_MAX_AGE_SECONDS = get_int(
    "MITOL_UNSUBSCRIBE_TOKEN_MAX_AGE_SECONDS",
    60 * 60 * 24 * 7,  # 7 days
)

JWT_AUTH = {
    "JWT_SECRET_KEY": MITOL_JWT_SECRET,
    "JWT_VERIFY": True,
    "JWT_VERIFY_EXPIRATION": True,
    "JWT_EXPIRATION_DELTA": datetime.timedelta(seconds=60 * 60),
    "JWT_ALLOW_REFRESH": True,
    "JWT_REFRESH_EXPIRATION_DELTA": datetime.timedelta(days=7),
    "JWT_AUTH_COOKIE": MITOL_COOKIE_NAME,
    "JWT_AUTH_HEADER_PREFIX": "Bearer",
}


# features flags
def get_all_config_keys():
    """
    Returns all the configuration keys from both
    environment and configuration files
    """  # noqa: D401
    return list(os.environ.keys())


MITOL_FEATURES_PREFIX = get_string("MITOL_FEATURES_PREFIX", "FEATURE_")
MITOL_FEATURES_DEFAULT = get_bool("MITOL_FEATURES_DEFAULT", False)  # noqa: FBT003
FEATURES = {
    key[len(MITOL_FEATURES_PREFIX) :]: get_bool(key, False)  # noqa: FBT003
    for key in get_all_config_keys()
    if key.startswith(MITOL_FEATURES_PREFIX)
}

MIDDLEWARE_FEATURE_FLAG_QS_PREFIX = get_string(
    "MIDDLEWARE_FEATURE_FLAG_QS_PREFIX", None
)
MIDDLEWARE_FEATURE_FLAG_COOKIE_NAME = get_string(
    "MIDDLEWARE_FEATURE_FLAG_COOKIE_NAME", "MITOL_FEATURE_FLAGS"
)
MIDDLEWARE_FEATURE_FLAG_COOKIE_MAX_AGE_SECONDS = get_int(
    "MIDDLEWARE_FEATURE_FLAG_COOKIE_MAX_AGE_SECONDS", 60 * 60
)
SEARCH_PAGE_CACHE_DURATION = get_int("SEARCH_PAGE_CACHE_DURATION", 60 * 60 * 24)
if MIDDLEWARE_FEATURE_FLAG_QS_PREFIX:
    MIDDLEWARE = (
        *MIDDLEWARE,
        "main.middleware.feature_flags.QueryStringFeatureFlagMiddleware",
        "main.middleware.feature_flags.CookieFeatureFlagMiddleware",
    )

# django debug toolbar only in debug mode
if DEBUG:
    INSTALLED_APPS += ("debug_toolbar",)
    # it needs to be enabled before other middlewares
    MIDDLEWARE = ("debug_toolbar.middleware.DebugToolbarMiddleware", *MIDDLEWARE)


REST_FRAMEWORK = {
    "DEFAULT_PERMISSION_CLASSES": ("rest_framework.permissions.IsAuthenticated",),
    "DEFAULT_AUTHENTICATION_CLASSES": (
        "rest_framework.authentication.SessionAuthentication",
    ),
    "EXCEPTION_HANDLER": "main.exceptions.api_exception_handler",
    "TEST_REQUEST_DEFAULT_FORMAT": "json",
    "TEST_REQUEST_RENDERER_CLASSES": [
        "rest_framework.renderers.JSONRenderer",
        "rest_framework.renderers.MultiPartRenderer",
    ],
    "DEFAULT_SCHEMA_CLASS": "drf_spectacular.openapi.AutoSchema",
    "DEFAULT_VERSIONING_CLASS": "rest_framework.versioning.NamespaceVersioning",
    "ALLOWED_VERSIONS": ["v0"],
    "ORDERING_PARAM": "sortby",
    # Proxies that append to X-Forwarded-For: APISIX when deployed, APISIX
    # and nginx locally (2). Entries left of them are client-controlled.
    "NUM_PROXIES": get_int("NUM_PROXIES", 1),
}


USE_X_FORWARDED_PORT = get_bool("USE_X_FORWARDED_PORT", False)  # noqa: FBT003
USE_X_FORWARDED_HOST = get_bool("USE_X_FORWARDED_HOST", False)  # noqa: FBT003

# Hijack
HIJACK_ALLOW_GET_REQUESTS = True
HIJACK_LOGOUT_REDIRECT_URL = "/admin/auth/user"

# Guardian
# disable the anonymous user creation
ANONYMOUS_USER_NAME = None

REQUESTS_TIMEOUT = get_int("REQUESTS_TIMEOUT", 30)
REQUESTS_KEEPALIVE_EXPIRY = get_int("REQUESTS_KEEPALIVE_EXPIRY", 180)

CELERY_BEAT_SCHEDULE = {
    "delete_stale_chat_sessions": {
        "task": "ai_chatbots.tasks.delete_stale_sessions",
        "schedule": crontab(minute=0, hour=4),
    },
}


if DEBUG:
    # allow for all IPs to be routable, including localhost, for testing
    IPWARE_PRIVATE_IP_PREFIX = ()

KEYCLOAK_BASE_URL = get_string(
    name="KEYCLOAK_BASE_URL",
    default="http://mit-keycloak-base-url.edu",
)
KEYCLOAK_REALM_NAME = get_string(
    name="KEYCLOAK_REALM_NAME",
    default="olapps",
)

POSTHOG_PROJECT_API_KEY = get_string(
    name="POSTHOG_PROJECT_API_KEY",
    default="",
)
POSTHOG_PERSONAL_API_KEY = get_string(
    name="POSTHOG_PERSONAL_API_KEY",
    default=None,
)
POSTHOG_API_HOST = get_string(
    name="POSTHOG_API_HOST",
    default="https://us.posthog.com",
)
POSTHOG_TIMEOUT_MS = get_int(
    name="POSTHOG_TIMEOUT_MS",
    default=3000,
)
POSTHOG_PROJECT_ID = get_int(
    name="POSTHOG_PROJECT_ID",
    default=None,
)

# Chatbot runs are traced to Opik through ol-llm, which reads the Opik SDK's own
# variables and OPIK_KEYCLOAK_* from the environment. OL_LLM_ENVIRONMENT goes on
# every trace. Tracing is off unless OPIK_URL_OVERRIDE names an Opik instance, since
# the SDK would otherwise send to Comet's hosted Opik.
OL_LLM_ENVIRONMENT = get_string(name="OL_LLM_ENVIRONMENT", default=ENVIRONMENT)
OPIK_URL_OVERRIDE = get_string(name="OPIK_URL_OVERRIDE", default=None)
# The Azure Foundry account that serves azure-decision: models, e.g.
# AI_SUPPORT_DECISION_MODEL. Set by ol-infrastructure; authenticates with the same
# Entra token provider as Azure OpenAI.
OL_LLM_AZURE_DECISION_ENDPOINT = get_string(
    name="OL_LLM_AZURE_DECISION_ENDPOINT", default=""
)
# The platform-wide keyring anonymous users' ids are hashed under (ol-llm's
# anonymous_user_id), so every app derives the same id from the same identifier.
# ol-infrastructure delivers it from Vault secret-global/llm_anonymous_id.
# JSON, {"current": "1", "keys": {"1": "..."}}: ol-llm's AnonymousIdKeyring.
OL_LLM_ANONYMOUS_ID_KEYRING = get_string(name="OL_LLM_ANONYMOUS_ID_KEYRING", default="")
# Learner memory (RFC 13314) is the shared memory service, reached through ol-llm,
# which reads the service URL and token-exchange client from OL_LLM_MEMORY_*. Empty
# turns memory off; the CHAT_MEMORY flag then decides per learner.
OL_LLM_MEMORY_BACKEND = get_string(name="OL_LLM_MEMORY_BACKEND", default="")

# Keycloak API settings
KEYCLOAK_ADMIN_CLIENT_ID = get_string("KEYCLOAK_ADMIN_CLIENT_ID", False)  # noqa: FBT003
KEYCLOAK_ADMIN_CLIENT_SECRET = get_string("KEYCLOAK_ADMIN_CLIENT_SECRET", False)  # noqa: FBT003
KEYCLOAK_REALM = get_string("KEYCLOAK_REALM", False)  # noqa: FBT003
KEYCLOAK_ADMIN_URL = get_string("KEYCLOAK_ADMIN_URL", False)  # noqa: FBT003
KEYCLOAK_ADMIN_SECURE = get_bool("KEYCLOAK_ADMIN_SECURE", True)  # noqa: FBT003

# Channel settings
REDIS_DOMAIN = get_string("REDIS_DOMAIN", "redis://redis:6379/0")
REDIS_SSL_CERT_REQS = get_string("REDIS_SSL_CERT_REQS", None)
REDIS_HOST_PARAMS = (
    {"ssl_cert_reqs": REDIS_SSL_CERT_REQS} if REDIS_SSL_CERT_REQS else {}
)
CHANNEL_LAYERS = {
    "default": {
        "BACKEND": "channels_redis.core.RedisChannelLayer",
        "CONFIG": {"hosts": [{"address": REDIS_DOMAIN, **REDIS_HOST_PARAMS}]},
    },
}

# AI settings
AI_CHATBOTS_SESSION_EXPIRY_DAYS = get_int(
    name="AI_CHATBOTS_SESSION_EXPIRY_DAYS", default=36500
)
AI_CHATBOTS_COOKIE_MAX_AGE = get_int(
    name="AI_CHATBOTS_COOKIE_MAX_AGE", default=24 * 60 * 60 * 7
)
# Sends the thread cookies as SameSite=None;Secure, which a widget embedded
# outside mit.edu needs. Off by default: this covers every bot, other mit.edu
# hosts are already same-site with the API, and switching it on gives up the
# browser's own cross-site protection. Turning it on requires a populated
# CORS_ALLOW_ORIGINS - BaseBotHttpConsumer.check_origin refuses the pair.
AI_CHATBOTS_COOKIE_CROSS_SITE = get_bool("AI_CHATBOTS_COOKIE_CROSS_SITE", False)  # noqa: FBT003
AI_CITED_PROMPTS = get_list_of_str("AI_CITED_PROMPTS", default=[])
AI_DEBUG = get_bool("AI_DEBUG", False)  # noqa: FBT003
AI_DEFAULT_MODEL = get_string(name="AI_DEFAULT_MODEL", default="openai/gpt-6-luna")
AI_DEFAULT_RECOMMENDATION_MODEL = get_string(
    "AI_DEFAULT_RECOMMENDATION_MODEL", AI_DEFAULT_MODEL
)
AI_DEFAULT_RECOMMENDATION_MAX_TOKENS = get_int(
    "AI_DEFAULT_RECOMMENDATION_MAX_TOKENS", 7500
)
AI_DEFAULT_SUMMARY_MODEL = get_string("AI_DEFAULT_SUMMARY_MODEL", AI_DEFAULT_MODEL)
AI_DEFAULT_SYLLABUS_MODEL = get_string("AI_DEFAULT_SYLLABUS_MODEL", AI_DEFAULT_MODEL)
# AI agents that return lengthy tool/search results need larger token limits
AI_DEFAULT_SYLLABUS_MAX_TOKENS = get_int("AI_DEFAULT_SYLLABUS_MAX_TOKENS", 16384)
AI_DEFAULT_TUTOR_MODEL = get_string("AI_DEFAULT_TUTOR_MODEL", "openai/gpt-6-sol")
AI_DEFAULT_VIDEO_GPT_MODEL = get_string("AI_DEFAULT_VIDEO_GPT_MODEL", AI_DEFAULT_MODEL)
AI_DEFAULT_VIDEO_GPT_MAX_TOKENS = get_int("AI_DEFAULT_VIDEO_GPT_MAX_TOKENS", 16384)
AI_DEFAULT_SUPPORT_MODEL = get_string("AI_DEFAULT_SUPPORT_MODEL", AI_DEFAULT_MODEL)
# Shorter than a normal request: a slow answer must not hold up the intake.
AI_SUPPORT_ANSWER_TIMEOUT = get_int("AI_SUPPORT_ANSWER_TIMEOUT", 20)
# Off, a ticket's subject is the learner's own words.
AI_SUPPORT_TICKET_TITLES = get_bool("AI_SUPPORT_TICKET_TITLES", True)  # noqa: FBT003
# On, a signed-in learner's MITx Online details go on the ticket as an internal
# note. Off until the Zendesk triggers are checked not to email private comments.
AI_SUPPORT_LEARNER_NOTE = get_bool("AI_SUPPORT_LEARNER_NOTE", False)  # noqa: FBT003
# Filing waits for this, so keep it short.
AI_SUPPORT_TICKET_TITLE_TIMEOUT = get_float("AI_SUPPORT_TICKET_TITLE_TIMEOUT", 5.0)
# The ol-llm decision model that reads support replies the phrase lists don't
# recognize, e.g. azure-decision:Decision-1.1. Unset, only the phrase
# lists read them.
AI_SUPPORT_DECISION_MODEL = get_string("AI_SUPPORT_DECISION_MODEL", None)
# The least probability the decision model must give the option the support bot
# acts on. Below it the reply is read as if no model had been asked. Tune it per
# model: each calibrates differently.
AI_SUPPORT_DECISION_MIN_CONFIDENCE = get_float(
    "AI_SUPPORT_DECISION_MIN_CONFIDENCE", 0.8
)
# The yes/no "anything worth remembering?" call that runs after each reply
AI_MEMORY_GATE_MODEL = get_string("AI_MEMORY_GATE_MODEL", "openai/gpt-4o-mini")
# gpt-4.1-mini lost scoped preferences and recorded complaints as rules (RFC 13314)
AI_MEMORY_EXTRACTION_MODEL = get_string("AI_MEMORY_EXTRACTION_MODEL", "openai/gpt-4.1")
AI_MEMORY_MAX_CHARS = get_int("AI_MEMORY_MAX_CHARS", 1500)
AI_MEMORY_HISTORY_MESSAGES = get_int("AI_MEMORY_HISTORY_MESSAGES", 8)
AI_MEMORY_MESSAGE_CHARS = get_int("AI_MEMORY_MESSAGE_CHARS", 2000)
AI_MEMORY_REPLY_CHARS = get_int("AI_MEMORY_REPLY_CHARS", 500)
# Held only around the save, which makes up to four memory calls (a read and three
# writes) of at most 10 s each (ol-llm's per-call bound), so it outlives them.
AI_MEMORY_LOCK_SECONDS = get_int("AI_MEMORY_LOCK_SECONDS", 60)
# How long a save waits for another turn's save. Past it, this turn's notes are
# dropped rather than holding the finished request (and a pool thread) open.
AI_MEMORY_LOCK_WAIT_SECONDS = get_int("AI_MEMORY_LOCK_WAIT_SECONDS", 10)
# Bound on the token exchange and read before the reply, which waits on them
AI_MEMORY_OPEN_TIMEOUT_SECONDS = get_int("AI_MEMORY_OPEN_TIMEOUT_SECONDS", 5)
# Bound on the MIT Learn profile read inside that open. Past it the turn gets the
# notes without the profile, instead of losing both to the open timeout.
AI_MEMORY_PROFILE_TIMEOUT_SECONDS = get_int("AI_MEMORY_PROFILE_TIMEOUT_SECONDS", 2)
AI_DEFAULT_TEMPERATURE = get_float(name="AI_DEFAULT_TEMPERATURE", default=0.1)
AI_MAX_MESSAGE_LENGTH = get_int(
    name="AI_MAX_MESSAGE_LENGTH", default=6000
)  # Maximum length of a message in characters
AI_MAX_TOKEN_BIND = get_int(name="AI_MAX_TOKEN_BIND", default=16384)
AI_MIT_CONTENTFILE_URL = get_string(
    name="AI_MIT_CONTENTFILE_URL",
    default="https://api.learn.mit.edu/api/v1/contentfiles/",
)
AI_MIT_LEARNING_RESOURCES_URL = get_string(
    name="AI_MIT_LEARNING_RESOURCES_URL",
    default="https://api.learn.mit.edu/api/v1/learning_resources/",
)
AI_MIT_SYLLABUS_URL = get_string(
    "AI_MIT_SYLLABUS_URL",
    "https://api.learn.mit.edu/api/v0/vector_content_files_search/",
)
AI_MIT_VIDEO_TRANSCRIPT_URL = get_string(
    "AI_MIT_VIDEO_TRANSCRIPT_URL",
    "https://api.learn.mit.edu/api/v0/vector_content_files_search/",
)
AI_PROMPT_CACHE_DURATION = get_int(
    name="AI_PROMPT_CACHE_DURATION", default=60 * 60 * 24 * 28
)  # 28 days
AI_PROMPT_CACHE_FUNCTION = get_string(
    name="AI_PROMPT_CACHE_FUNCTION", default="ai_chatbots.utils.get_django_cache"
)
AI_TUTOR_MAX_CONVERSATION_MEMORY = get_int(
    name="AI_TUTOR_MAX_CONVERSATION_MEMORY", default=6
)  # 6 back and forth messages prior to the current message
AI_HUMAN_MAX_CONVERSATION_MEMORY = get_int(
    name="AI_HUMAN_MAX_CONVERSATION_MEMORY", default=6
)  # 6 human messages prior to the current message
LEARN_ACCESS_TOKEN = get_string(
    name="LEARN_ACCESS_TOKEN",
    default="",
)
PROBLEM_SET_URL = get_string(
    name="PROBLEM_SET_URL",
    default="https://api.learn.mit.edu/api/v0/tutor/problems/",
)
# Hosts the login route may redirect to with ?next=, matched exactly (with port)
LOGIN_REDIRECT_ALLOWED_HOSTS = get_list_of_str(
    name="LOGIN_REDIRECT_ALLOWED_HOSTS",
    default=[
        "learn-ai.ol.mit.edu",
        "mitxonline.mit.edu",
        "courses.learn.mit.edu",
        "learn.mit.edu",
    ],
)
# Only turn off for local development, where the frontend is served over http
LOGIN_REDIRECT_REQUIRE_HTTPS = get_bool(
    name="LOGIN_REDIRECT_REQUIRE_HTTPS", default=True
)
# Learner records, read with the learner's own forwarded session cookies.
# See ai_chatbots/learner_api.py. Each cookie is only ever sent to its own host.
# The cookie names default to none, so no session is read until a deployment
# names its own: production's .learn.mit.edu cookie also reaches RC and CI hosts.
LEARNER_API_LEARN_BASE_URL = get_string(
    name="LEARNER_API_LEARN_BASE_URL", default="https://api.learn.mit.edu/"
)
LEARNER_API_LEARN_COOKIE_NAME = get_string(
    name="LEARNER_API_LEARN_COOKIE_NAME", default=""
)
LEARNER_API_OPENEDX_BASE_URL = get_string(
    name="LEARNER_API_OPENEDX_BASE_URL", default="https://courses.learn.mit.edu/"
)
LEARNER_API_OPENEDX_COOKIE_NAME = get_string(
    name="LEARNER_API_OPENEDX_COOKIE_NAME", default=""
)
# Where MITx Online's own pages (certificates) are, to make their links absolute
LEARNER_API_MITXONLINE_BASE_URL = get_string(
    name="LEARNER_API_MITXONLINE_BASE_URL", default="https://mitxonline.mit.edu/"
)
# Search summary threads that never got a follow-up are deleted after this many days
AI_SEARCH_SUMMARY_EXPIRY_DAYS = get_int(name="AI_SEARCH_SUMMARY_EXPIRY_DAYS", default=7)
# AI search settings
AI_MIT_SEARCH_DETAIL_URL = get_string(
    name="AI_MIT_SEARCH_DETAIL_URL",
    default="https://learn.mit.edu/?resource=",
)
AI_MIT_SEARCH_VECTOR_URL = get_string(
    name="AI_MIT_SEARCH_VECTOR_URL",
    default="https://api.learn.mit.edu/api/v0/vector_learning_resources_search/",
)
AI_MIT_SEARCH_URL = get_string(
    name="AI_MIT_SEARCH_URL",
    default=AI_MIT_SEARCH_VECTOR_URL,
)
AI_MIT_SEARCH_LIMIT = get_int(name="AI_MIT_SEARCH_LIMIT", default=10)
AI_MIT_CONTENT_SEARCH_LIMIT = get_int(name="AI_MIT_CONTENT_SEARCH_LIMIT", default=10)
AI_MIT_TRANSCRIPT_SEARCH_LIMIT = get_int(
    name="AI_MIT_TRANSCRIPT_SEARCH_LIMIT", default=5
)

# Provider keys
OPENAI_API_KEY = get_string(name="OPENAI_API_KEY", default="")
LANGSMITH_API_KEY = get_string(name="LANGSMITH_API_KEY", default=None)

# Azure OpenAI, used for `azure/` model ids when no AI proxy is configured.
# Auth is an Entra bearer token from DefaultAzureCredential (workload identity
# in-cluster, `az login` locally); the Azure accounts have key auth disabled.
AZURE_OPENAI_ENDPOINT = get_string(name="AZURE_OPENAI_ENDPOINT", default="")
AZURE_OPENAI_API_VERSION = get_string(name="AZURE_OPENAI_API_VERSION", default="")

# AI proxy settings (aka LiteLLM)
AI_PROXY_CLASS = get_string(name="AI_PROXY_CLASS", default="")
AI_PROXY_URL = get_string(name="AI_PROXY_URL", default="")
AI_PROXY_AUTH_TOKEN = get_string(name="AI_PROXY_AUTH_TOKEN", default="")
AI_MAX_PARALLEL_REQUESTS = get_int(name="AI_MAX_PARALLEL_REQUESTS", default=10)
AI_TPM_LIMIT = get_int(name="AI_TPM_LIMIT", default=5000)
AI_RPM_LIMIT = get_int(name="AI_RPM_LIMIT", default=10)
AI_BUDGET_DURATION = get_string(name="AI_BUDGET_DURATION", default="60m")
AI_MAX_BUDGET = get_float(name="AI_MAX_BUDGET", default=0.05)
AI_ANON_LIMIT_MULTIPLIER = get_float(name="AI_ANON_LIMIT_MULTIPLIER", default=10.0)

# Base url of the MIT Learn Zendesk help center, the only support portal searched
AI_ZENDESK_URL = get_string(
    name="AI_ZENDESK_URL", default="https://support.learn.mit.edu"
)
# Max number of support articles returned by the support search tool per request
AI_ZENDESK_SEARCH_LIMIT = get_int(name="AI_ZENDESK_SEARCH_LIMIT", default=5)
# Max number of characters of article text passed back to the LLM per article
AI_ZENDESK_ARTICLE_MAX_CHARS = get_int(
    name="AI_ZENDESK_ARTICLE_MAX_CHARS", default=1500
)

# Zendesk support ticket creation (hq#13712). Kept separate from AI_ZENDESK_URL:
# that one is the branded help center used for article search, while API calls
# have to go to the canonical {subdomain}.zendesk.com host.
AI_ZENDESK_API_URL = get_string(name="AI_ZENDESK_API_URL", default="")
# OAuth client_credentials, not an API token: Zendesk stops honouring API tokens
# on 2027-04-30 and new accounts can no longer create them. The backend mints a
# short-lived access token from these and caches it (hq#13712).
AI_ZENDESK_OAUTH_CLIENT_ID = get_string(name="AI_ZENDESK_OAUTH_CLIENT_ID", default="")
AI_ZENDESK_OAUTH_CLIENT_SECRET = get_string(
    name="AI_ZENDESK_OAUTH_CLIENT_SECRET", default=""
)
# Defaults off: an environment that forgets this setting should fail to file
# loudly, not tell every learner their request was filed and then drop it.
AI_ZENDESK_STUB_MODE = get_bool(name="AI_ZENDESK_STUB_MODE", default=False)
# Custom ticket field ids, from Admin Center > Objects and rules > Tickets >
# Fields. Minted per Zendesk instance, so they are configured rather than
# hardcoded. 0 means unconfigured and the value is left off the ticket. Never
# guess or copy an id between instances: Zendesk drops one it does not
# recognise silently and files the ticket anyway, so a wrong id looks fine.
AI_ZENDESK_URL_FIELD_ID = get_int(name="AI_ZENDESK_URL_FIELD_ID", default=0)
AI_ZENDESK_NAME_FIELD_ID = get_int(name="AI_ZENDESK_NAME_FIELD_ID", default=0)
AI_ZENDESK_USERNAME_FIELD_ID = get_int(name="AI_ZENDESK_USERNAME_FIELD_ID", default=0)
# Brand and ticket form the ticket is filed under. Unset, Zendesk uses the
# account default, not the brand CS routes intake on. Same per-instance rule
# as the field ids: 0 leaves it off.
AI_ZENDESK_BRAND_ID = get_int(name="AI_ZENDESK_BRAND_ID", default=0)
AI_ZENDESK_TICKET_FORM_ID = get_int(name="AI_ZENDESK_TICKET_FORM_ID", default=0)
# The Ticket Type dropdown routing sets, minted per instance like the field ids
# above.
AI_ZENDESK_TYPE_FIELD_ID = get_int(name="AI_ZENDESK_TYPE_FIELD_ID", default=0)
# The ol-llm decision model that tags and prioritises new support tickets, e.g.
# azure-decision:Decision-1.1; "" leaves routing off.
AI_TICKET_CLASSIFIER = get_string(name="AI_TICKET_CLASSIFIER", default="")
# Seconds for the whole classification: reading the admin's types and one model
# call. It is added to the filing budget, so keep it short.
AI_TICKET_CLASSIFIER_TIMEOUT = get_float(
    name="AI_TICKET_CLASSIFIER_TIMEOUT", default=4.0
)
# The least probability the model must give the ticket's type before it is used.
# Untuned: set it from a labelled eval set.
AI_TICKET_CLASSIFIER_MIN_CONFIDENCE = get_float(
    name="AI_TICKET_CLASSIFIER_MIN_CONFIDENCE", default=0.8
)
# How likely "blocked" or "due within 48 hours" must be before it counts as yes and
# makes the ticket urgent. Untuned: set it from a labelled eval set.
AI_TICKET_CLASSIFIER_YES_THRESHOLD = get_float(
    name="AI_TICKET_CLASSIFIER_YES_THRESHOLD", default=0.6
)
# How long the platform of a course is cached for, in seconds.  A course does
# not change platforms, so this only needs to expire often enough to pick up
# resources that were not yet published at the time of the first lookup.
AI_COURSE_PLATFORM_CACHE_DURATION = get_int(
    name="AI_COURSE_PLATFORM_CACHE_DURATION", default=60 * 60 * 24
)
# How long a failed platform lookup is cached for, in seconds.  Short, so that
# a struggling MIT Learn API is not retried in front of every support question
# but scoped searches resume soon after it recovers.
AI_COURSE_PLATFORM_ERROR_CACHE_DURATION = get_int(
    name="AI_COURSE_PLATFORM_ERROR_CACHE_DURATION", default=60
)
# Timeout in seconds for the platform lookup.  Tighter than REQUESTS_TIMEOUT
# because it is a cheap metadata lookup that every support search waits on.
AI_COURSE_PLATFORM_LOOKUP_TIMEOUT = get_int(
    name="AI_COURSE_PLATFORM_LOOKUP_TIMEOUT", default=5
)
# How long the facts of a resource (price, dates, format, instructors) are
# cached for, in seconds.  Shorter than the platform cache, since prices and
# start dates do change.
AI_RESOURCE_FACTS_CACHE_DURATION = get_int(
    name="AI_RESOURCE_FACTS_CACHE_DURATION", default=60 * 60 * 6
)


# APISIX gateway authentication (mitol-django-apigateway). The default
# MITOL_APIGATEWAY_USERINFO_MODEL_MAP maps sub, preferred_username, email and
# name onto global_id, username, email and name.
import_settings_modules("mitol.apigateway.settings")
# Nothing else writes learn-ai's users (no SCIM), so existing users pick up
# Keycloak changes from the userinfo header.
MITOL_APIGATEWAY_USERINFO_UPDATE = get_bool("MITOL_APIGATEWAY_USERINFO_UPDATE", True)  # noqa: FBT003

# OpenTelemetry configuration (consumed by mitol-django-observability plugin).
# OTel is activated when OPENTELEMETRY_ENDPOINT (or OTEL_EXPORTER_OTLP_ENDPOINT
# env var) is set, or when DEBUG=True. The old OPENTELEMETRY_ENABLED flag is no
# longer supported; set OPENTELEMETRY_ENDPOINT to enable tracing.
OPENTELEMETRY_SERVICE_NAME = get_string("OPENTELEMETRY_SERVICE_NAME", "learn-ai")
OPENTELEMETRY_INSECURE = get_bool("OPENTELEMETRY_INSECURE", default=True)
OPENTELEMETRY_ENDPOINT = get_string("OPENTELEMETRY_ENDPOINT", None)
OPENTELEMETRY_BATCH_SIZE = get_int("OPENTELEMETRY_BATCH_SIZE", 512)
OPENTELEMETRY_EXPORT_TIMEOUT_MS = get_int("OPENTELEMETRY_EXPORT_TIMEOUT_MS", 5000)

SPECTACULAR_SETTINGS = open_spectacular_settings


CONSUMER_THROTTLE_CLASSES = get_list_of_str(
    "CONSUMER_THROTTLE_CLASSES",
    ["main.consumer_throttles.UserScopedRateThrottle"],
)

CANVAS_TUTOR_DEMO_RUN_READABLE_IDS = get_list_of_str(
    "CANVAS_TUTOR_DEMO_RUN_READABLE_IDS",
    [],
)
CANVAS_SYLLABUS_DEMO_READABLE_IDS = get_list_of_str(
    "CANVAS_SYLLABUS_DEMO_READABLE_IDS",
    [],
)

QUERY_BATCH_SIZE = get_int("QUERY_BATCH_SIZE", 500)

MIT_LEARN_API_PROXY_BASE_URL = get_string(
    name="MIT_LEARN_API_PROXY_BASE_URL", default="https://api.learn.mit.edu/api/"
)
