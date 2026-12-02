"""Tests for ai_chatbots permissions"""

from types import SimpleNamespace

import pytest
from django.contrib.auth.models import AnonymousUser
from django.test import RequestFactory

from ai_chatbots.constants import AI_THREADS_ANONYMOUS_COOKIE_KEY
from ai_chatbots.factories import UserChatSessionFactory
from ai_chatbots.permissions import IsThreadOwner
from ai_chatbots.utils import encode_thread_cookie

pytestmark = pytest.mark.django_db


def _anon_request(cookies):
    """Build an anonymous request with the given cookies"""
    request = RequestFactory().get("/")
    request.user = AnonymousUser()
    request.COOKIES = cookies
    return request


def _has_permission(request, thread_id):
    """Run IsThreadOwner against a view for thread_id"""
    view = SimpleNamespace(kwargs={"thread_id": thread_id})
    return IsThreadOwner().has_permission(request, view)


def test_is_thread_owner_anon_valid_cookie():
    """An anonymous user with the signed cookie for the thread is allowed"""
    session = UserChatSessionFactory.create(user=None)
    cookie = encode_thread_cookie(session.thread_id, "1000", sign=True)
    request = _anon_request(
        {f"{session.agent}_{AI_THREADS_ANONYMOUS_COOKIE_KEY}": cookie}
    )
    assert _has_permission(request, session.thread_id) is True


def test_is_thread_owner_anon_unsigned_cookie():
    """Anyone can build an unsigned cookie for a thread id, so it's refused"""
    session = UserChatSessionFactory.create(user=None)
    cookie = encode_thread_cookie(session.thread_id, "1000", sign=False)
    request = _anon_request(
        {f"{session.agent}_{AI_THREADS_ANONYMOUS_COOKIE_KEY}": cookie}
    )
    assert _has_permission(request, session.thread_id) is False


def test_is_thread_owner_anon_missing_cookie():
    """An anonymous user without a cookie is denied"""
    session = UserChatSessionFactory.create(user=None)
    assert _has_permission(_anon_request({}), session.thread_id) is False


@pytest.mark.parametrize("cookie_value", ["!!not-base64!!", "abc:def"])
def test_is_thread_owner_anon_malformed_cookie(caplog, cookie_value):
    """An anonymous user with an unreadable cookie is denied instead of erroring"""
    session = UserChatSessionFactory.create(user=None)
    request = _anon_request(
        {f"{session.agent}_{AI_THREADS_ANONYMOUS_COOKIE_KEY}": cookie_value}
    )
    assert _has_permission(request, session.thread_id) is False
    assert f"Invalid cookie value for anon user and {session.thread_id}" in caplog.text


def test_is_thread_owner_anon_cookie_for_user_thread():
    """An anonymous user is denied a signed-in user's thread, even with its id in the cookie"""
    session = UserChatSessionFactory.create()
    assert session.user is not None
    cookie = encode_thread_cookie(session.thread_id, "", sign=True)
    request = _anon_request(
        {f"{session.agent}_{AI_THREADS_ANONYMOUS_COOKIE_KEY}": cookie}
    )
    assert _has_permission(request, session.thread_id) is False
