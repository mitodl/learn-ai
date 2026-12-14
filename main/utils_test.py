"""Utils tests"""

import datetime
import json
import re
from base64 import b64encode
from dataclasses import replace
from math import ceil
from uuid import uuid4

import ol_llm
import pytest
from django.contrib.auth import get_user_model
from django.contrib.auth.models import AnonymousUser

from main.utils import (
    anonymize_ident,
    chunks,
    get_user_from_apisix_headers,
    is_near_now,
    now_in_utc,
)

User = get_user_model()


def _apisix_request(mocker, user_info, request_user):
    """Build a mock request carrying base64 APISIX user info and a request.user."""
    return mocker.Mock(
        META={"HTTP_X_USERINFO": b64encode(json.dumps(user_info).encode())},
        user=request_user,
    )


@pytest.fixture
def apisix_user_info():
    """Sample APISIX X-User-Info payload."""
    return {
        "sub": str(uuid4()),
        "email": "apisix_user@example.edu",
        "preferred_username": "apisix_user",
        "name": "APISIX User",
    }


def test_now_in_utc():
    """now_in_utc() should return the current time set to the UTC time zone"""
    now = now_in_utc()
    assert is_near_now(now)
    assert now.tzinfo == datetime.UTC


def test_is_near_now():
    """
    Test is_near_now for now
    """
    now = datetime.datetime.now(tz=datetime.UTC)
    assert is_near_now(now) is True
    later = now + datetime.timedelta(0, 6)
    assert is_near_now(later) is False
    earlier = now - datetime.timedelta(0, 6)
    assert is_near_now(earlier) is False


def test_chunks():
    """
    Test for chunks
    """
    input_list = list(range(113))
    output_list = []
    for nums in chunks(input_list):
        output_list += nums
    assert output_list == input_list

    output_list = []
    for nums in chunks(input_list, chunk_size=1):
        output_list += nums
    assert output_list == input_list

    output_list = []
    for nums in chunks(input_list, chunk_size=124):
        output_list += nums
    assert output_list == input_list


def test_chunks_iterable():
    """
    Test that chunks works on non-list iterables too
    """
    count = 113
    input_range = range(count)
    chunk_output = []
    for chunk in chunks(input_range, chunk_size=10):
        chunk_output.append(chunk)  # noqa: PERF402
    assert len(chunk_output) == ceil(113 / 10)

    range_list = []
    for chunk in chunk_output:
        range_list += chunk
    assert range_list == list(range(count))


@pytest.mark.django_db
def test_apisix_headers_create_user(mocker, apisix_user_info):
    """A first-time APISIX request creates the user from header data."""
    request = _apisix_request(mocker, apisix_user_info, AnonymousUser())

    user = get_user_from_apisix_headers(request)

    assert user is not None
    assert user.global_id == apisix_user_info["sub"]
    assert user.email == apisix_user_info["email"]
    assert user.username == apisix_user_info["preferred_username"]
    assert user.name == apisix_user_info["name"]


@pytest.mark.django_db
def test_apisix_headers_unchanged_skips_save(mocker, apisix_user_info):
    """A repeat request with unchanged identity issues no User save."""
    get_user_from_apisix_headers(
        _apisix_request(mocker, apisix_user_info, AnonymousUser())
    )

    mock_save = mocker.patch.object(User, "save")
    user = get_user_from_apisix_headers(
        _apisix_request(mocker, apisix_user_info, AnonymousUser())
    )

    assert user.global_id == apisix_user_info["sub"]
    mock_save.assert_not_called()


@pytest.mark.django_db
def test_apisix_headers_changed_field_updates_user(mocker, apisix_user_info):
    """A changed header field updates and persists the User."""
    get_user_from_apisix_headers(
        _apisix_request(mocker, apisix_user_info, AnonymousUser())
    )

    changed = {**apisix_user_info, "name": "Changed Name"}
    user = get_user_from_apisix_headers(
        _apisix_request(mocker, changed, AnonymousUser())
    )

    assert user.name == "Changed Name"
    user.refresh_from_db()
    assert user.name == "Changed Name"


@pytest.mark.django_db
def test_apisix_headers_change_bumps_updated_on(mocker, apisix_user_info):
    """A user-field change advances updated_on."""
    user = get_user_from_apisix_headers(
        _apisix_request(mocker, apisix_user_info, AnonymousUser())
    )
    User.objects.filter(pk=user.pk).update(
        updated_on=user.updated_on - datetime.timedelta(days=1)
    )
    original_updated_on = User.objects.get(pk=user.pk).updated_on

    changed = {**apisix_user_info, "name": "Changed Name"}
    get_user_from_apisix_headers(_apisix_request(mocker, changed, AnonymousUser()))

    assert User.objects.get(pk=user.pk).updated_on > original_updated_on


@pytest.mark.django_db
def test_apisix_headers_ambiguous_identity_fails_closed(mocker, apisix_user_info):
    """An ambiguous global_id match returns None rather than guessing a user."""
    from main.factories import UserFactory

    UserFactory.create(global_id=apisix_user_info["sub"])
    UserFactory.create(global_id=apisix_user_info["sub"])

    request = _apisix_request(mocker, apisix_user_info, AnonymousUser())

    assert get_user_from_apisix_headers(request) is None


def test_anonymize_ident_hides_raw_value():
    """The raw ident should not appear in the anonymized output."""
    session_key = "abc123def456"

    result = anonymize_ident(session_key)

    assert result.startswith("anon-")
    assert session_key not in result


def test_anonymize_ident_deterministic():
    """The same ident should always hash to the same value."""
    session_key = "abc123def456"

    assert anonymize_ident(session_key) == anonymize_ident(session_key)


def test_anonymize_ident_distinct_for_different_idents():
    """Different idents should hash to different values."""
    assert anonymize_ident("session_one") != anonymize_ident("session_two")


def test_anonymize_ident_names_its_key_version():
    """The id says which version of the platform key made it."""
    assert re.fullmatch(r"anon-v1-[0-9a-f]{64}", anonymize_ident("abc123def456"))


def test_anonymize_ident_needs_the_platform_keyring():
    """Without the keyring there is no key to hash under, and no SECRET_KEY fallback."""
    configured = ol_llm.get_settings()
    try:
        ol_llm.configure(replace(configured, anonymous_id_keyring=None))
        with pytest.raises(ValueError, match="OL_LLM_ANONYMOUS_ID_KEYRING"):
            anonymize_ident("abc123def456")
    finally:
        ol_llm.configure(configured)


FIRST = ol_llm.AnonymousIdKeyring(current="1", keys={"1": "first_key"})
SECOND = ol_llm.AnonymousIdKeyring(current="1", keys={"1": "second_key"})


def test_anonymize_ident_keyed_by_platform_key():
    """The hash should depend on the platform anonymous id key, not SECRET_KEY."""
    session_key = "abc123def456"
    configured = ol_llm.get_settings()
    try:
        ol_llm.configure(replace(configured, anonymous_id_keyring=FIRST))
        first = anonymize_ident(session_key)
        ol_llm.configure(replace(configured, anonymous_id_keyring=SECOND))
        second = anonymize_ident(session_key)
    finally:
        ol_llm.configure(configured)

    assert first != second
    assert first == ol_llm.anonymous_user_id(
        session_key, settings=replace(configured, anonymous_id_keyring=FIRST)
    )
