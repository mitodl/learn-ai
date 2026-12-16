"""Tests for the ASGI entrypoint."""

import subprocess
import sys

import pytest
from asgiref.testing import ApplicationCommunicator
from opentelemetry.instrumentation.asgi import OpenTelemetryMiddleware

from main.asgi import _otel_span_details, application


def test_asgi_imports_cold():
    """Import main.asgi cold, as granian does; pytest-django has set Django up here.

    A module-level get_user_model() pulled in ahead of django.setup() raises
    AppRegistryNotReady only in that cold import.
    """
    result = subprocess.run(
        [sys.executable, "-c", "import main.asgi"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_application_is_otel_wrapped():
    """The outermost ASGI app must emit a SERVER span for every request.

    Channels routes nearly all traffic to consumers that never reach
    django_asgi_app, so DjangoInstrumentor alone leaves those requests untraced.
    """
    assert isinstance(application, OpenTelemetryMiddleware)


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        # Channels consumer route: static, outside the Django urlconf.
        ("/http/tutor_agent/", "GET http/tutor_agent/"),
        # Django routes collapse to their pattern, not the concrete id.
        (
            "/api/v0/chat_sessions/8f14e45f-ceea-467a-9f4c-3b1c2a1d0e77/messages/",
            "GET ^api/v0/chat_sessions/(?P<thread_id>[A-Za-z0-9_\\-]+)/messages/$",
        ),
        ("/learn-api/courses/12345/", "GET ^learn-api/(?P<path>.*)$"),
        ("/health/", "GET health/"),
        # Unmatched paths are 404s and get no series of their own.
        ("/nope/12345", "GET"),
    ],
)
def test_span_names_are_low_cardinality(path, expected):
    """Span names must never embed ids, or span metrics explode."""
    name, attributes = _otel_span_details({"method": "GET", "path": path})
    assert name == expected
    assert attributes == {}


@pytest.mark.parametrize(
    ("method", "expected"),
    [
        ("GET", "GET health/"),
        ("get", "GET health/"),
        # ASGI accepts extension methods; an attacker-chosen verb must not
        # become its own span name.
        ("FOOBARBAZ", "HTTP health/"),
        ("", "HTTP health/"),
    ],
)
def test_method_is_sanitized(method, expected):
    """Cardinality can leak in through the method as easily as the path."""
    name, _ = _otel_span_details({"method": method, "path": "/health/"})
    assert name == expected


async def _admin_redirect(headers):
    """GET /admin/ through the full ASGI app and return the Location header."""
    communicator = ApplicationCommunicator(
        application,
        {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "GET",
            "scheme": "http",
            "path": "/admin/",
            "raw_path": b"/admin/",
            "root_path": "",
            "query_string": b"",
            "headers": [(b"host", b"testserver"), *headers],
            "client": ("127.0.0.1", 1234),
            "server": ("testserver", 80),
        },
    )
    await communicator.send_input({"type": "http.request", "body": b""})
    start = await communicator.receive_output(timeout=10)
    await communicator.receive_output(timeout=10)
    await communicator.send_input({"type": "http.disconnect"})
    await communicator.wait(1)
    assert start["status"] == 302
    return {k.lower(): v for k, v in start["headers"]}[b"location"].decode()


@pytest.mark.django_db(transaction=True)
@pytest.mark.parametrize(
    ("prefix", "expected"),
    [
        (b"/ai", "/ai/admin/login/?next=/ai/admin/"),
        (b"/ai/", "/ai/admin/login/?next=/ai/admin/"),
        (b"/", "/admin/login/?next=/admin/"),
        (None, "/admin/login/?next=/admin/"),
        (b"//evil.example", "/admin/login/?next=/admin/"),
        (b"/ai/admin", "/admin/login/?next=/admin/"),
        (b"/\xff", "/admin/login/?next=/admin/"),
    ],
)
async def test_forwarded_prefix_in_admin_redirect(prefix, expected):
    """Django URLs keep the prefix APISIX strips, and ignore anything but /segment."""
    headers = [(b"x-forwarded-prefix", prefix)] if prefix else []
    assert await _admin_redirect(headers) == expected
