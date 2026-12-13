"""Permission classes for ai_chatbots views"""

import logging

from rest_framework.permissions import BasePermission

from ai_chatbots.constants import AI_THREADS_ANONYMOUS_COOKIE_KEY
from ai_chatbots.models import UserChatSession
from ai_chatbots.utils import parse_thread_cookie

log = logging.getLogger(__name__)


class IsThreadOwner(BasePermission):
    """
    Permission to only allow owners of a thread to view its messages.
    Supports both authenticated users and anonymous users via the signed
    anonymous thread cookie.
    """

    def has_permission(self, request, view):
        # Allow staff users full access
        if request.user.is_superuser:
            return True

        thread_id = view.kwargs.get("thread_id")
        chat_session = UserChatSession.objects.filter(thread_id=thread_id).first()
        if not chat_session:
            return False

        # For authenticated users, check if thread belongs to user
        if request.user.is_authenticated:
            return chat_session.user == request.user

        # For anonymous users, check if thread belongs to anon user via cookie
        cookie_value = request.COOKIES.get(
            f"{chat_session.agent}_{AI_THREADS_ANONYMOUS_COOKIE_KEY}"
        )
        cookie = parse_thread_cookie(cookie_value)
        if not cookie:
            if cookie_value:
                log.warning("Invalid cookie value for anon user and %s.", thread_id)
            return False
        # Anyone can build an unsigned cookie for a thread id, so only a cookie
        # learn-ai signed proves the thread is the caller's. A thread that
        # belongs to a user is never open to anonymous requests.
        return (
            cookie.signed
            and chat_session.user_id is None
            and thread_id == cookie.thread_id
        )
