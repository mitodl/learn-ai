"""Tests for learn-ai's APISIX gateway authentication (mitol-django-apigateway)."""

import base64
import importlib
import json
from uuid import uuid4

import pytest
from asgiref.sync import sync_to_async
from asgiref.testing import ApplicationCommunicator
from django.apps import apps as django_apps
from django.contrib.auth import BACKEND_SESSION_KEY
from django.db import IntegrityError

from main.factories import UserFactory
from main.middleware.configs import HTTP_MIDDLEWARE
from main.middleware.util import apply_middleware
from users.models import User

APISIX_BACKEND = "mitol.apigateway.backends.ApisixRemoteUserBackend"


def encode_userinfo(userinfo: dict) -> str:
    """Encode userinfo the way APISIX's openid-connect plugin sends it."""
    return base64.b64encode(json.dumps(userinfo).encode()).decode()


@pytest.fixture
def userinfo():
    """Return a Keycloak userinfo payload for a user learn-ai hasn't seen."""
    return {
        "sub": str(uuid4()),
        "email": "learner@example.edu",
        "preferred_username": "learner",
        "name": "A Learner",
    }


@pytest.fixture
def gateway_middleware(settings):
    """Turn the APISIX middleware back on (conftest turns it off)."""
    settings.MITOL_APIGATEWAY_DISABLE_MIDDLEWARE = False


@pytest.mark.django_db
@pytest.mark.usefixtures("gateway_middleware")
def test_header_creates_and_logs_in_user(client, userinfo):
    """An unknown sub creates a user keyed on global_id and logs them in."""
    resp = client.get("/me/", HTTP_X_USERINFO=encode_userinfo(userinfo))

    assert resp.json()["global_id"] == userinfo["sub"]
    user = User.objects.get(global_id=userinfo["sub"])
    assert (user.username, user.email, user.name) == (
        userinfo["preferred_username"],
        userinfo["email"],
        userinfo["name"],
    )
    assert not user.has_usable_password()
    assert client.session[BACKEND_SESSION_KEY] == APISIX_BACKEND


@pytest.mark.django_db
@pytest.mark.usefixtures("gateway_middleware")
def test_header_updates_existing_user(client, userinfo):
    """learn-ai has no SCIM, so a changed userinfo field updates the user."""
    user = UserFactory.create(global_id=userinfo["sub"], name="Old Name")

    client.get("/me/", HTTP_X_USERINFO=encode_userinfo(userinfo))

    user.refresh_from_db()
    assert user.name == userinfo["name"]


@pytest.mark.django_db
@pytest.mark.usefixtures("gateway_middleware")
def test_missing_header_logs_out(client, userinfo):
    """The session ends with the gateway session."""
    client.get("/me/", HTTP_X_USERINFO=encode_userinfo(userinfo))

    assert client.get("/me/").json() == {"anonymous": True}


@pytest.mark.django_db
@pytest.mark.usefixtures("gateway_middleware")
def test_pre_cutover_session_is_dropped(client, userinfo):
    """
    A session stored under ModelBackend by the old middleware isn't honored, so
    it can't outlive the gateway session, and the header re-establishes it.
    """
    user = UserFactory.create(global_id=userinfo["sub"])
    client.force_login(user, backend="django.contrib.auth.backends.ModelBackend")

    assert client.get("/me/").json() == {"anonymous": True}

    resp = client.get("/me/", HTTP_X_USERINFO=encode_userinfo(userinfo))
    assert resp.json()["global_id"] == userinfo["sub"]
    assert client.session[BACKEND_SESSION_KEY] == APISIX_BACKEND


@pytest.mark.django_db
@pytest.mark.usefixtures("gateway_middleware")
def test_inactive_user_is_anonymous(client, userinfo):
    """An inactive user stays anonymous and isn't reactivated by the header."""
    user = UserFactory.create(global_id=userinfo["sub"], is_active=False)

    resp = client.get("/me/", HTTP_X_USERINFO=encode_userinfo(userinfo))

    assert resp.json() == {"anonymous": True}
    user.refresh_from_db()
    assert not user.is_active


@pytest.mark.django_db(transaction=True)
@pytest.mark.usefixtures("gateway_middleware")
async def test_asgi_request_uses_header_not_remote_user(async_client, userinfo):
    """
    Production serves Django over ASGI, where the middleware runs its async path.
    The header logs the user in, and a client-sent Remote-User header doesn't.
    """
    await sync_to_async(UserFactory.create)(
        global_id=userinfo["sub"], username=userinfo["sub"]
    )

    resp = await async_client.get("/me/", headers={"Remote-User": userinfo["sub"]})
    assert resp.json() == {"anonymous": True}

    resp = await async_client.get(
        "/me/", headers={"X-Userinfo": encode_userinfo(userinfo)}
    )
    assert resp.json()["global_id"] == userinfo["sub"]


async def channels_user(headers: list[tuple[bytes, bytes]]):
    """Run HTTP_MIDDLEWARE over a request and return the scope user it resolved."""
    seen = {}

    async def inner(scope, receive, send):
        seen["user"] = scope["user"]
        await send({"type": "http.response.start", "status": 204, "headers": []})
        await send({"type": "http.response.body", "body": b""})

    app = apply_middleware(HTTP_MIDDLEWARE, inner)
    scope = {
        "type": "http",
        "method": "GET",
        "path": "/http/user_meta/",
        "query_string": b"",
        "headers": headers,
    }
    communicator = ApplicationCommunicator(app, scope)
    await communicator.send_input({"type": "http.request", "body": b""})
    await communicator.receive_output()
    await communicator.receive_output()
    return seen["user"]


@pytest.mark.django_db(transaction=True)
async def test_channels_header_resolves_user(userinfo):
    """The Channels stack resolves the user from the header by global_id."""
    user = await channels_user([(b"x-userinfo", encode_userinfo(userinfo).encode())])

    assert user.is_authenticated
    assert user.global_id == userinfo["sub"]
    # Consumers check the scope user with isinstance and serialize it.
    assert isinstance(user, User)
    assert (
        json.loads(await sync_to_async(user.to_json)())["global_id"]
        == (userinfo["sub"])
    )


@pytest.mark.django_db(transaction=True)
@pytest.mark.parametrize(
    "headers",
    [
        [],
        [(b"x-userinfo", encode_userinfo({"email": "no-sub@example.edu"}).encode())],
        [(b"x-userinfo", b"not base64 json")],
    ],
    ids=["no-header", "no-sub", "malformed"],
)
async def test_channels_without_identity_is_anonymous(headers):
    """No header, a header with no sub, or a bad header is anonymous."""
    user = await channels_user(headers)

    assert user.is_anonymous


@pytest.mark.django_db(transaction=True)
async def test_channels_inactive_user_is_anonymous(userinfo):
    """A deactivated user isn't authenticated by their header."""
    await sync_to_async(UserFactory.create)(global_id=userinfo["sub"], is_active=False)

    user = await channels_user([(b"x-userinfo", encode_userinfo(userinfo).encode())])

    assert user.is_anonymous


@pytest.mark.django_db
def test_global_id_is_unique():
    """Two users can't share a Keycloak sub."""
    global_id = str(uuid4())
    UserFactory.create(global_id=global_id)

    with pytest.raises(IntegrityError):
        UserFactory.create(global_id=global_id)


@pytest.mark.django_db
def test_users_without_global_id_coexist():
    """Local users have NULL, not "", so the constraint allows more than one."""
    UserFactory.create(global_id=None)
    UserFactory.create(global_id=None)

    assert User.objects.filter(global_id__isnull=True).count() == 2


@pytest.mark.django_db
def test_migration_moves_blank_global_id_to_null():
    """The migration turns "" into NULL before adding the constraint."""
    migration = importlib.import_module("users.migrations.0003_unique_global_id")
    blank = UserFactory.create(global_id=None)
    User.objects.filter(pk=blank.pk).update(global_id="")
    linked = UserFactory.create()

    migration.blank_global_id_to_null(django_apps, None)

    blank.refresh_from_db()
    linked.refresh_from_db()
    assert blank.global_id is None
    assert linked.global_id
