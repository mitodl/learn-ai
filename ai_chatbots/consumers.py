import json
import logging
import re
from abc import ABC, abstractmethod
from contextlib import aclosing
from http.cookies import SimpleCookie
from urllib.parse import urlsplit
from uuid import uuid4

from asgiref.sync import sync_to_async
from channels.exceptions import StopConsumer
from channels.generic.http import AsyncHttpConsumer
from channels.layers import get_channel_layer
from django.conf import settings
from django.http.request import split_domain_port, validate_host
from django.middleware.csrf import _get_new_csrf_string
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langsmith import trace
from opentelemetry import metrics
from rest_framework.exceptions import ValidationError
from rest_framework.status import HTTP_200_OK

from ai_chatbots.api import get_program_courses
from ai_chatbots.chatbots import (
    CanvasSyllabusBot,
    ResourceRecommendationBot,
    SearchSummaryBot,
    SupportBot,
    SyllabusBot,
    TutorBot,
    VideoGPTBot,
)
from ai_chatbots.checkpointers import AsyncDjangoSaver
from ai_chatbots.constants import (
    ACCOUNT_TOOLS_FEATURE_FLAG,
    AI_SESSION_COOKIE_KEY,
    AI_THREAD_COOKIE_KEY,
    AI_THREADS_ANONYMOUS_COOKIE_KEY,
    SUPPORT_ANSWERS_FEATURE_FLAG,
    ChatbotCookie,
)
from ai_chatbots.learner_api import forwarded_learner_session, has_learner_session
from ai_chatbots.memory import LearnerNotes, open_learner_notes
from ai_chatbots.models import UserChatSession
from ai_chatbots.serializers import (
    CanvasTutorChatRequestSerializer,
    ChatRequestSerializer,
    RecommendationChatRequestSerializer,
    SupportChatRequestSerializer,
    SyllabusChatRequestSerializer,
    TutorChatRequestSerializer,
    VideoGPTRequestSerializer,
)
from ai_chatbots.utils import (
    comment_safe_json,
    encode_thread_cookie,
    parse_thread_cookie,
    request_header,
)
from main.consumers import BaseThrottledAsyncConsumer
from main.exceptions import AsyncThrottled
from main.features import is_enabled as feature_is_enabled
from main.utils import format_seconds
from users.models import User

log = logging.getLogger(__name__)

# Exported to Grafana by mitol-django-observability's MeterProvider, so the
# throttle limits can be tuned from how often they're hit (mitodl/hq#13968).
throttled_requests = metrics.get_meter(__name__).create_counter(
    "learn_ai.chat.throttled",
    unit="{request}",
    description="Chat requests refused by a consumer throttle",
)


class CrossOriginRequestError(Exception):
    """A request whose origin is not in the CORS allow-list."""


def request_origin(scope: dict) -> str:
    """
    Return the origin the request came from, falling back to Referer the way
    CsrfViewMiddleware does for browsers that send one but no Origin.
    """
    origin = request_header(scope, b"origin")
    if origin:
        return origin
    parts = urlsplit(request_header(scope, b"referer"))
    return f"{parts.scheme}://{parts.netloc}" if parts.scheme and parts.netloc else ""


def _request_scheme(scope: dict) -> str:
    """
    Return the scheme the browser used, not the one that reached the worker.

    APISIX terminates TLS, so an https request arrives over plain http. Read
    from SECURE_PROXY_SSL_HEADER the way HttpRequest.scheme does, rather than
    naming X-Forwarded-Proto here, so both honour the same setting.
    """
    proxy_header = settings.SECURE_PROXY_SSL_HEADER
    if proxy_header:
        meta_name, secure_value = proxy_header
        name = meta_name.removeprefix("HTTP_").replace("_", "-").lower()
        forwarded = request_header(scope, name.encode("latin-1"))
        if forwarded:
            first, _, _ = forwarded.partition(",")
            return "https" if first.strip() == secure_value else "http"
    return scope.get("scheme") or "http"


def request_host_origin(scope: dict) -> str:
    """
    Return the scheme://host the request was sent to, or '' if the Host header
    is missing or not one this site answers to.
    """
    host = (
        request_header(scope, b"x-forwarded-host")
        if settings.USE_X_FORWARDED_HOST
        else ""
    )
    host = host or request_header(scope, b"host")
    domain, _ = split_domain_port(host)
    # ALLOWED_HOSTS is what stops a forged Host header nominating itself as the
    # origin. get_host() rejects the same way, and the caller falls back to the
    # allow-list from here, exactly as CsrfViewMiddleware does on DisallowedHost.
    if not domain or not validate_host(domain, settings.ALLOWED_HOSTS):
        return ""
    return f"{_request_scheme(scope)}://{host}"


def build_csrf_cookie_header():
    """Build a Set-Cookie header tuple for a new CSRF token."""
    csrf_cookie_name = settings.CSRF_COOKIE_NAME
    cookie = SimpleCookie()
    cookie[csrf_cookie_name] = _get_new_csrf_string()
    cookie[csrf_cookie_name]["max-age"] = settings.CSRF_COOKIE_AGE
    cookie[csrf_cookie_name]["path"] = settings.CSRF_COOKIE_PATH
    cookie[csrf_cookie_name]["samesite"] = settings.CSRF_COOKIE_SAMESITE

    if settings.CSRF_COOKIE_DOMAIN:
        cookie[csrf_cookie_name]["domain"] = settings.CSRF_COOKIE_DOMAIN
    if settings.CSRF_COOKIE_SECURE:
        cookie[csrf_cookie_name]["secure"] = True
    if settings.CSRF_COOKIE_HTTPONLY:
        cookie[csrf_cookie_name]["httponly"] = True

    return (
        b"Set-Cookie",
        cookie.output(header="", sep="").strip().encode("utf-8"),
    )


class BaseBotHttpConsumer(ABC, AsyncHttpConsumer, BaseThrottledAsyncConsumer):
    """Base HttpConsumer for chatbots"""

    # Each bot consumer should define a unique ROOM_NAME
    ROOM_NAME = None

    serializer_class = RecommendationChatRequestSerializer
    headers_sent = False
    session_key = ""
    # Opt in per consumer.
    account_tools_allowed = False
    # The bot's USE_CASE_NAME when it reads the learner's shared memory; None for
    # a bot that doesn't. Only set it behind the gateway's login, which is what
    # forwards the learner's session token.
    memory_bot: str | None = None
    learner_notes: LearnerNotes | None = None
    # (message, reply) once a reply has streamed, for the learner's notes
    memory_turn: tuple[str, str] | None = None
    # Anonymous threads belong to whoever holds the signed thread cookie,
    # instead of to the session key, for callers that never send the key back
    signed_cookie_owns_thread = False

    @abstractmethod
    def create_chatbot(self, serializer):
        """Return a bot instance"""
        raise NotImplementedError

    @property
    def learner_context(self) -> str:
        """The learner's notes for the bot's system prompt, or ""."""
        return self.learner_notes.context if self.learner_notes else ""

    def account_tools_enabled(self, flag: str) -> bool:
        """
        Say whether this request may use the learner's account tools. The tools
        read the forwarded session cookie, and each bot passes its own flag.
        """
        return bool(
            self.account_tools_allowed
            and has_learner_session()
            and feature_is_enabled(flag, default=False, opt_unique_id=self.user_id)
        )

    def check_origin(self):
        """
        Reject a cross-site POST.

        main/asgi.py routes these consumers ahead of django_asgi_app, so
        CsrfViewMiddleware never runs for them, and the thread cookie is
        SameSite=None when AI_CHATBOTS_COOKIE_CROSS_SITE is on. CORS stops an
        attacker reading the reply, not sending the request - a text/plain POST
        is a simple request and skips the preflight.

        An absent origin is allowed: server-to-server callers send none, and a
        Referrer-Policy can strip both headers. So is an empty allow-list, but
        only while the cookies stay same-site: this gates every bot, and an
        environment that never needed to set CORS_ALLOW_ORIGINS would otherwise
        start rejecting the chatbots that work there today. Turning on
        cross-site cookies removes the browser's own protection and leaves the
        allow-list as the only limit, so that combination has to fail closed
        rather than silently allow every site.
        """
        origin = request_origin(self.scope)
        allowed = settings.CORS_ALLOW_ORIGINS
        # Sandboxed iframes and data: URLs send this. Nothing that should embed
        # a bot does, and it can never match an allow-list entry.
        if origin == "null":
            raise CrossOriginRequestError(origin)
        # A page on this site posting to this site is not cross-site, whatever
        # the allow-list says. CORS_ALLOW_ORIGINS names the other sites allowed
        # to embed a bot, so nobody adding one would think to list our own, and
        # CsrfViewMiddleware does not make them: it accepts same-origin before
        # it consults any list.
        if origin and origin == request_host_origin(self.scope):
            return
        if not allowed or "*" in allowed:
            if settings.AI_CHATBOTS_COOKIE_CROSS_SITE:
                raise CrossOriginRequestError(origin or "unset allow-list")
            return
        if origin and origin not in allowed:
            raise CrossOriginRequestError(origin)

    def process_message(
        self, message_json: str, serializer_class: type[ChatRequestSerializer]
    ) -> ChatRequestSerializer:
        """
        Validate the message and return the serializer.
        """
        text_data_json = json.loads(message_json)
        serializer = serializer_class(
            data=text_data_json, context={"user": self.scope.get("user", None)}
        )
        serializer.is_valid(raise_exception=True)
        return serializer

    async def may_continue_thread(
        self, thread_id: str, user: User, *, signed: bool = False
    ) -> bool:
        """
        Say whether this request is allowed to carry on an existing thread.

        A thread belongs to the user who started it, or - with no login - to
        the session that did. Without this the thread id is a bearer token, and
        whoever sends it resumes the conversation. On the support bot that
        files the owner's ticket.

        signed: the thread id came from a cookie learn-ai signed.
        """
        # The cookie splits thread id from object id at the first "|", so an
        # id holding one would be signed and then read back as the part before
        # it: someone else's thread.
        if "|" in thread_id:
            return False
        anonymous = not user or user.is_anonymous
        if anonymous and self.signed_cookie_owns_thread and not signed:
            return False
        session = await UserChatSession.objects.filter(thread_id=thread_id).afirst()
        if not session:
            # Nothing started yet, so there is no owner to contradict.
            return True
        if not anonymous:
            return session.user_id == user.id
        if self.signed_cookie_owns_thread:
            # Every bot signs with the same key, so a signed cookie from
            # another bot must not carry that bot's thread over to this one
            return session.user_id is None and session.agent == self.ROOM_NAME
        return bool(
            session.user_id is None
            and self.session_key
            and session.dj_session_key == self.session_key
        )

    async def cookie_thread_id(
        self, user: User, cookie_keys: list[str], object_id: str
    ) -> str | None:
        """Return the first thread id in the cookies that this user may continue."""
        for key in cookie_keys:
            cookie = parse_thread_cookie(self.scope["cookies"].get(key))
            if not cookie:
                continue
            # Object-specific thread, ensure it's the same object
            if cookie.object_id and object_id and object_id != cookie.object_id:
                continue
            if await self.may_continue_thread(
                cookie.thread_id, user, signed=cookie.signed
            ):
                return cookie.thread_id
        return None

    @property
    def user_cookie_key(self) -> str:
        """Name of the signed-in user's thread cookie for this bot."""
        return f"{self.ROOM_NAME}_{AI_THREAD_COOKIE_KEY}"

    @property
    def anon_cookie_key(self) -> str:
        """Name of the anonymous thread cookie for this bot."""
        return f"{self.ROOM_NAME}_{AI_THREADS_ANONYMOUS_COOKIE_KEY}"

    def request_session_key(self) -> str:
        """Return the request's session key if it's in the format we issue."""
        key = (self.scope.get("cookies") or {}).get(AI_SESSION_COOKIE_KEY) or ""
        return key if re.fullmatch(r"[0-9a-f]{32}", key) else ""

    def request_cookies_to_resend(self) -> list[ChatbotCookie]:
        """
        Return the request's own valid thread and session cookies, for a
        response that assigns none.
        """
        request_cookies = self.scope.get("cookies") or {}
        max_age = settings.AI_CHATBOTS_COOKIE_MAX_AGE
        cookies = []
        for key in (self.user_cookie_key, self.anon_cookie_key):
            cookie = parse_thread_cookie(request_cookies.get(key))
            if not cookie:
                continue
            # The new max age outlasts the old signature, so renew it too. Only
            # a valid signature: signing an unsigned cookie here would skip the
            # ownership check that a signature stands for.
            value = (
                encode_thread_cookie(cookie.thread_id, cookie.object_id, sign=True)
                if cookie.signed
                else request_cookies[key]
            )
            cookies.append(ChatbotCookie(name=key, value=value, max_age=max_age))
        if session_key := self.request_session_key():
            cookies.append(
                ChatbotCookie(
                    name=AI_SESSION_COOKIE_KEY, value=session_key, max_age=max_age
                )
            )
        return cookies

    async def assign_thread_cookies(
        self,
        user: User,
        *,
        clear_history: bool | None = False,
        thread_id: str | None = None,
        object_id: str | None = None,
    ) -> tuple[str, list[ChatbotCookie]]:
        """
        Extract and update separate cookie values for logged in vs anonymous users.
        Each chatbot should have its own thread_id cookies.
        Each course/video/object-specific chatbot should have its own thread id.
        Assign a new thread_id if clear_history is True or no thread_id is found.
        """
        if not object_id:
            object_id = ""
        latest_cookie_key = self.user_cookie_key
        anon_cookie_key = self.anon_cookie_key

        current_thread_id = None
        self.ident = self.get_ident()
        self.user_id = self.get_trace_ident()
        # A random key in the format we issue, independent of the Django session
        cookie_session_key = self.request_session_key() or uuid4().hex
        self.session_key = cookie_session_key
        if clear_history:
            # Create a new random thread id
            current_thread_id = uuid4().hex
        elif thread_id and await self.may_continue_thread(thread_id, user):
            # An explicit thread_id in the serializer wins over the cookies
            current_thread_id = thread_id
        else:
            if not user.is_anonymous and self.scope["cookies"].get(anon_cookie_key):
                # Anon user has logged in, so associate any existing anon threads
                # with the same session key
                await (
                    UserChatSession.objects.exclude(dj_session_key="")
                    .filter(user_id=None, dj_session_key=self.session_key)
                    .aupdate(user=user)
                )
            # Signed-in users resume their own thread before any anonymous one
            cookie_keys = [anon_cookie_key, latest_cookie_key]
            if not user.is_anonymous:
                cookie_keys.reverse()
            current_thread_id = await self.cookie_thread_id(
                user, cookie_keys, object_id
            )
        current_thread_id = current_thread_id or uuid4().hex

        # Signed-in users' threads are matched on user id, so only the
        # anonymous cookie needs a signature
        user_cookie_value = encode_thread_cookie(
            current_thread_id, object_id, sign=False
        )
        anon_cookie_value = encode_thread_cookie(
            current_thread_id, object_id, sign=True
        )
        # assign the cookie values
        max_age = settings.AI_CHATBOTS_COOKIE_MAX_AGE
        # Kept while anonymous, so logging back in resumes that thread. Only a
        # value we could have issued is sent back.
        kept_user_cookie = self.scope["cookies"].get(latest_cookie_key)
        if not parse_thread_cookie(kept_user_cookie):
            kept_user_cookie = ""
        cookies = [
            ChatbotCookie(
                name=latest_cookie_key,
                value=(kept_user_cookie if user.is_anonymous else user_cookie_value),
                max_age=max_age,
            ),
            ChatbotCookie(
                name=anon_cookie_key,
                value=(anon_cookie_value if user.is_anonymous else ""),
                max_age=max_age,
            ),
            ChatbotCookie(
                name=AI_SESSION_COOKIE_KEY,
                value=cookie_session_key,
                # An anonymous thread resumes only while this key still matches,
                # so it has to outlive the browser session like the thread cookies.
                max_age=max_age,
            ),
        ]
        return current_thread_id, cookies

    async def prepare_response(
        self, serializer: ChatRequestSerializer, object_id_field: str | None = None
    ) -> tuple[str, list[ChatbotCookie]]:
        """Prepare consumer for the API response"""
        if object_id_field:
            object_id = f"{serializer.validated_data.get(object_id_field, '')}"
        else:
            object_id = ""

        current_thread_id, cookies = await self.assign_thread_cookies(
            self.scope.get("user", None),
            clear_history=serializer.validated_data.pop("clear_history", False),
            thread_id=serializer.validated_data.pop("thread_id", None),
            object_id=object_id,
        )

        self.thread_id = current_thread_id

        self.channel_layer = get_channel_layer()
        self.room_name = self.ROOM_NAME
        self.room_group_name = f"{self.ROOM_NAME}_{self.ident.replace('-', '_')}"[:90]
        await self.channel_layer.group_add(self.room_group_name, self.channel_name)
        return current_thread_id, cookies

    def process_extra_state(self, data: dict) -> dict:  # noqa: ARG002
        """Process extra state if any"""
        return None

    async def start_response(
        self,
        status: int | None = HTTP_200_OK,
        cookies: list[ChatbotCookie] | None = None,
    ):
        """Send the response headers, setting any cookies given."""
        headers = (
            [
                (b"Cache-Control", b"no-cache"),
                (
                    b"Content-Type",
                    b"text/event-stream",
                ),
                (
                    b"Transfer-Encoding",
                    b"chunked",
                ),
                (b"Connection", b"keep-alive"),
            ]
            if status == HTTP_200_OK
            else [
                (b"Cache-Control", b"no-cache"),
                (
                    b"Content-Type",
                    b"application/json",
                ),
                (b"Connection", b"close"),
            ]
        )

        if cookies:
            headers.extend(
                [
                    (
                        b"Set-Cookie",
                        str(cookie).encode(),
                    )
                    for cookie in cookies
                ]
            )

        # Set CSRF cookie if not already present in the request
        request_cookies = self.scope.get("cookies") or {}
        if settings.CSRF_COOKIE_NAME not in request_cookies:
            headers.append(build_csrf_cookie_header())

        await self.send_headers(status=status, headers=headers)
        self.headers_sent = True
        # Headers are only sent after the first body event.
        await self.send_chunk("")

    async def send_error_response(self, status: int, error: Exception):
        """
        Send the appropriate error response. Send error status code if the
        headers have not yet been sent; otherwise it is too late.
        An error response sets no thread cookies.
        """
        log.exception("Error in consumer handle")
        error_msg = {"error": {"message": str(error)}}
        if not self.headers_sent:
            await self.start_response(status=status)
            await self.send_chunk(json.dumps(error_msg))
        else:
            await self.send_chunk(f"<!-- {comment_safe_json(error_msg)} -->")

    async def create_checkpointer(
        self,
        thread_id: str,
        message: str,
        serializer: ChatRequestSerializer,  # noqa: ARG002
    ):
        """Create a checkpointer instance"""
        return await AsyncDjangoSaver.create_with_session(
            thread_id=thread_id,
            message=message,
            user=self.scope.get("user", None),
            dj_session_key=self.session_key,
            agent=self.ROOM_NAME,
        )

    async def handle(self, message: str):
        """Handle the incoming message and send the response."""
        if not message:
            return
        try:
            self.check_origin()
            await self.check_throttles()
            # Validating the model queries LLMModel.
            serializer = await sync_to_async(self.process_message)(
                message, self.serializer_class
            )
            thread_id, cookies = await self.prepare_response(serializer)
            message_text = serializer.validated_data["message"]
            checkpointer = await self.create_checkpointer(
                thread_id, message_text, serializer
            )
            if self.memory_bot:
                self.learner_notes = await open_learner_notes(
                    self.scope,
                    bot=self.memory_bot,
                    user_id=self.user_id,
                    thread_id=thread_id,
                )
            self.bot = await sync_to_async(self.create_chatbot)(
                serializer, checkpointer
            )
            extra_state = self.process_extra_state(serializer.validated_data)
            # Start to send the response, including the headers
            await self.start_response(status=200, cookies=cookies)
            # Stream an LLM
            with trace(
                name=self.bot.JOB_ID,
                tags=[self.bot.JOB_ID],
                inputs={"messages": message_text},
                metadata={
                    "thread_id": thread_id,
                    "user_id": self.user_id,
                    "model": self.bot.model,
                    **self.bot.get_trace_properties(extra_state),
                },
            ) as langsmith_trace:
                output = []
                # aclosing closes the completion in this task if sending a chunk
                # fails or is cancelled, so its ol-llm trace ends with this
                # request rather than later from the loop's generator finalizer.
                async with aclosing(
                    self.bot.get_completion(message_text, extra_state=extra_state)
                ) as completion:
                    async for chunk in completion:
                        await self.send_chunk(chunk)
                        output.append(chunk)
                langsmith_trace.end(outputs={"output": "".join(output)})
            if self.bot.answered:
                self.memory_turn = (message_text, "".join(output))
        except CrossOriginRequestError as err:
            log.warning("Rejected chat request from origin %s", err)
            await self.start_response(status=403)
            await self.send_chunk(
                json.dumps({"error": {"message": "Origin not allowed."}})
            )
        except (ValidationError, json.JSONDecodeError) as err:
            log.exception("Bad request")
            await self.send_error_response(400, err)
        except AsyncThrottled as err:
            # The throttle key, unless it's a raw session key, which stays hashed.
            ident = (
                self.get_throttle_ident()
                if self.throttle_anonymous_by_address
                else self.get_trace_ident()
            )
            log_msg = (
                f"User {ident} throttled on "
                f"{self.__class__.__name__} for {err.wait} seconds"
            )
            if self.throttle_anonymous_by_address and not isinstance(
                self.scope.get("user"), User
            ):
                # Where the address came from, so a NUM_PROXIES that no longer
                # matches the proxies in front shows up as a proxy's address.
                request = self.client_request()
                log_msg += (
                    f" (X-Forwarded-For {request.headers.get('x-forwarded-for')!r},"
                    f" peer {request.META['REMOTE_ADDR']})"
                )
            log.info(log_msg)
            throttled_requests.add(
                1,
                {
                    "throttle_scope": self.throttle_scope,
                    "signed_in": isinstance(self.scope.get("user"), User),
                },
            )
            # Cookies aren't assigned yet; the xblock stores whatever a
            # response sets, so send the request's own back.
            await self.start_response(
                status=200, cookies=self.request_cookies_to_resend()
            )
            await self.send_chunk(
                f"You have reached the maximum number of chat requests.\
                \nPlease try again in {format_seconds(err.wait)}."
            )
        except Exception as err:
            log.exception("An error occured in consumer handle")
            await self.send_error_response(500, err)
        finally:
            await self.send_chunk("", more_body=False)
            await self.remember_turn()
            await self.disconnect()

    async def remember_turn(self):
        """
        Revise the learner's notes from the turn just answered. The reply has
        already been sent, so the learner doesn't wait on this.
        """
        if not (self.learner_notes and self.learner_notes.writes and self.memory_turn):
            return
        message, reply = self.memory_turn
        try:
            history = await self.earlier_messages()
        except Exception as exc:  # noqa: BLE001 - the reply has already been sent
            log.warning("Thread history unavailable for memory: %s", type(exc).__name__)
            return
        await self.learner_notes.remember(message, reply, history)

    async def earlier_messages(self) -> list[str]:
        """Return the learner's earlier messages in this thread, oldest first."""
        if self.bot.agent is None:
            return []
        state = await self.bot.agent.aget_state(
            {"configurable": {"thread_id": self.bot.thread_id}}
        )
        texts = [
            message.content
            for message in state.values.get("messages", [])
            if isinstance(message, HumanMessage)
            and isinstance(message.content, str)
            and message.content
        ]
        # The last one is this turn's message.
        return texts[:-1][-settings.AI_MEMORY_HISTORY_MESSAGES :]

    async def disconnect(self):
        """Discard the group when the connection is closed."""
        # Clean up Django Channels group
        if hasattr(self, "channel_layer") and hasattr(self, "room_group_name"):
            await self.channel_layer.group_discard(
                self.room_group_name, self.channel_name
            )

        # Call parent disconnect
        await super().disconnect()

    async def send_chunk(self, chunk: str, *, more_body: bool = True):
        """send_chunk should call send_body with the chunk and more_body kwarg"""
        await self.send_body(body=chunk.encode("utf-8"), more_body=more_body)

    async def http_request(self, message):
        """
        Receives a request and holds the connection open
        until the client or server chooses to disconnect.
        """
        if "body" in message:
            self.body.append(message["body"])
        if not message.get("more_body"):
            try:
                with forwarded_learner_session(self.scope):
                    await self.handle(b"".join(self.body))
            except:  # noqa: E722
                log.exception("Error in handling consumer http_request")
            finally:
                await self.disconnect()
            # This ensures connection is completely closed
            raise StopConsumer


class RecommendationBotHttpConsumer(BaseBotHttpConsumer):
    """
    Async HTTP consumer for the recommendation agent.
    """

    ROOM_NAME = ResourceRecommendationBot.__name__
    throttle_scope = "recommendation_bot"
    bot_class = ResourceRecommendationBot
    memory_bot = ResourceRecommendationBot.USE_CASE_NAME

    def process_extra_state(self, data: dict) -> dict:
        """Process extra state parameters if any"""
        state = {}
        # An explicit {} replaces any filters pinned earlier in the thread
        if "search_filters" in data:
            state["search_filters"] = [data["search_filters"]]
        return state

    def create_chatbot(
        self,
        serializer: RecommendationChatRequestSerializer,
        checkpointer: BaseCheckpointSaver,
    ):
        """Return a ResourceRecommendationBot instance"""
        temperature = serializer.validated_data.pop("temperature", None)
        instructions = serializer.validated_data.pop("instructions", None)
        model = serializer.validated_data.pop("model", None)

        return self.bot_class(
            self.user_id,
            checkpointer,
            temperature=temperature,
            instructions=instructions,
            model=model,
            thread_id=self.thread_id,
            learner_context=self.learner_context,
        )


class SearchSummaryBotHttpConsumer(RecommendationBotHttpConsumer):
    """
    Async HTTP consumer for the AI summary shown on the search page.

    Has its own ROOM_NAME and throttle_scope so that summary threads/cookies
    and rate limits are kept separate from the regular AskTIM chat.
    """

    ROOM_NAME = SearchSummaryBot.__name__
    throttle_scope = "search_summary_bot"
    bot_class = SearchSummaryBot
    memory_bot = None


class SyllabusBotHttpConsumer(BaseBotHttpConsumer):
    """
    Async HTTP consumer for the syllabus bot.
    """

    serializer_class = SyllabusChatRequestSerializer
    ROOM_NAME = SyllabusBot.__name__
    throttle_scope = "syllabus_bot"
    bot_class = SyllabusBot
    account_tools_allowed = True
    memory_bot = SyllabusBot.USE_CASE_NAME

    def create_chatbot(
        self,
        serializer: SyllabusChatRequestSerializer,
        checkpointer: BaseCheckpointSaver,
    ):
        """Return a syllabus bot instance"""
        temperature = serializer.validated_data.pop("temperature", None)
        instructions = serializer.validated_data.pop("instructions", None)
        model = serializer.validated_data.pop("model", None)
        course_id = serializer.validated_data.get("course_id")
        platform = serializer.validated_data.get("platform")
        # When the resource is a program, the related courses are its courses,
        # looked up in Learn rather than taken from the client.
        # process_extra_state puts them in the agent state.
        related_courses = get_program_courses(course_id, platform)
        serializer.validated_data["related_courses"] = related_courses

        return self.bot_class(
            self.user_id,
            checkpointer,
            temperature=temperature,
            instructions=instructions,
            model=model,
            thread_id=self.thread_id,
            learner_context=self.learner_context,
            enable_related_courses=bool(related_courses),
            enable_account_tools=self.account_tools_enabled(ACCOUNT_TOOLS_FEATURE_FLAG),
            course_id=course_id,
            platform=platform,
        )

    def process_extra_state(self, data: dict) -> dict:
        """Process extra state parameters if any"""
        user = self.scope.get("user", None)
        related_courses = data.get("related_courses", [])
        params = {
            "course_id": [data.get("course_id")],
            "collection_name": [data.get("collection_name")],
            "exclude_canvas": [str(not user or user.is_anonymous or not user.is_staff)],
        }
        if related_courses:
            params["related_courses"] = [related_courses]
        if data.get("platform"):
            # A readable id can match resources on two platforms; when the
            # request says which one, the tools scope their searches to it.
            params["platform"] = [data["platform"]]
        return params

    def prepare_response(
        self,
        serializer: SyllabusChatRequestSerializer,
        object_id_field: str | None = None,
    ) -> tuple[str, list[ChatbotCookie]]:
        """Set the course id as the default object id field"""
        object_id_field = object_id_field or "course_id"
        return super().prepare_response(serializer, object_id_field=object_id_field)

    async def create_checkpointer(
        self, thread_id: str, message: str, serializer: SyllabusChatRequestSerializer
    ):
        """Create a checkpointer instance"""
        return await AsyncDjangoSaver.create_with_session(
            thread_id=thread_id,
            message=message,
            user=self.scope.get("user", None),
            dj_session_key=self.session_key,
            agent=self.ROOM_NAME,
            object_id=serializer.validated_data.get("course_id"),
        )


class CanvasSyllabusBotHttpConsumer(SyllabusBotHttpConsumer):
    """
    Async HTTP consumer for the Canvas syllabus bot.
    Inherits from SyllabusBotHttpConsumer to reuse the logic.
    """

    ROOM_NAME = "CanvasSyllabusBot"
    throttle_scope = "canvas_syllabus_bot"
    # The LMS calls this for every Canvas learner (ol_openedx_chat_xblock).
    throttle_anonymous_by_address = False
    # The xblock sends back only the thread cookie (mitodl/hq#14614)
    signed_cookie_owns_thread = True
    bot_class = CanvasSyllabusBot
    # Canvas requests don't come from a learner's MIT Learn session
    account_tools_allowed = False
    memory_bot = None

    def process_extra_state(self, data: dict) -> dict:
        """Process extra state parameters if any"""
        return {
            **super().process_extra_state(data),
            "exclude_canvas": [str(False)],
        }


class DemoCanvasSyllabusBotHttpConsumer(CanvasSyllabusBotHttpConsumer):
    """
    Async HTTP consumer for the Canvas syllabus bot. This is a demo version that
    does not require authentication but is limited to demo runs.
    """

    # Called from the browser, so the address is the learner's.
    throttle_anonymous_by_address = True
    # The browser keeps the session key, so the usual rule applies
    signed_cookie_owns_thread = False

    def create_chatbot(
        self,
        serializer: CanvasTutorChatRequestSerializer,
        checkpointer: BaseCheckpointSaver,
    ):
        """Return a TutorBot instance"""
        course_id = serializer.validated_data.get("course_id", None)

        if course_id not in settings.CANVAS_SYLLABUS_DEMO_READABLE_IDS:
            error = f"Invalid canvas readable_id: {course_id}. "
            raise ValidationError(error)

        else:
            return super().create_chatbot(serializer, checkpointer)


class TutorBotHttpConsumer(BaseBotHttpConsumer):
    """
    Async HTTP consumer for the tutor bot.
    """

    serializer_class = TutorChatRequestSerializer
    ROOM_NAME = TutorBot.__name__
    throttle_scope = "tutor_bot"
    memory_bot = TutorBot.USE_CASE_NAME

    def create_chatbot(
        self,
        serializer: TutorChatRequestSerializer,
        checkpointer: BaseCheckpointSaver,
    ):
        """Return a TutorBot instance"""
        temperature = serializer.validated_data.pop("temperature", None)
        model = serializer.validated_data.pop("model", None)
        block_siblings = serializer.validated_data.pop("block_siblings", None)
        edx_module_id = serializer.validated_data.pop("edx_module_id", None)

        return TutorBot(
            self.user_id,
            checkpointer,
            temperature=temperature,
            model=model,
            thread_id=self.thread_id,
            block_siblings=block_siblings,
            edx_module_id=edx_module_id,
            learner_context=self.learner_context,
        )

    def prepare_response(
        self,
        serializer: TutorChatRequestSerializer,
        object_id_field: str | None = None,
    ) -> tuple[str, list[ChatbotCookie]]:
        """Set the edx_module_id as the default object id field"""
        object_id_field = object_id_field or "edx_module_id"
        return super().prepare_response(serializer, object_id_field=object_id_field)

    async def create_checkpointer(
        self, thread_id: str, message: str, serializer: TutorChatRequestSerializer
    ):
        """Create a checkpointer instance"""
        return await AsyncDjangoSaver.create_with_session(
            thread_id=thread_id,
            message=message,
            user=self.scope.get("user", None),
            dj_session_key=self.session_key,
            agent=self.ROOM_NAME,
            object_id=serializer.validated_data.get("edx_module_id"),
        )


class CanvasTutorBotHttpConsumer(BaseBotHttpConsumer):
    """
    Async HTTP consumer for the canvas tutor bot.
    """

    serializer_class = CanvasTutorChatRequestSerializer
    ROOM_NAME = TutorBot.__name__
    throttle_scope = "tutor_bot"
    # The LMS calls this for every Canvas learner (ol_openedx_chat_xblock).
    throttle_anonymous_by_address = False
    # The xblock sends back only the thread cookie (mitodl/hq#14614)
    signed_cookie_owns_thread = True

    def create_chatbot(
        self,
        serializer: CanvasTutorChatRequestSerializer,
        checkpointer: BaseCheckpointSaver,
    ):
        """Return a TutorBot instance"""
        temperature = serializer.validated_data.pop("temperature", None)
        model = serializer.validated_data.pop("model", None)
        problem_set_title = serializer.validated_data.pop("problem_set_title", None)
        run_readable_id = serializer.validated_data.pop("run_readable_id", None)

        return TutorBot(
            self.user_id,
            checkpointer,
            temperature=temperature,
            model=model,
            thread_id=self.thread_id,
            problem_set_title=problem_set_title,
            run_readable_id=run_readable_id,
        )

    def prepare_response(
        self,
        serializer: TutorChatRequestSerializer,
        object_id_field: str | None = None,
    ) -> tuple[str, list[ChatbotCookie]]:
        """Set the edx_module_id as the default object id field"""
        object_id_field = "object_id"
        return super().prepare_response(serializer, object_id_field=object_id_field)

    async def create_checkpointer(
        self, thread_id: str, message: str, serializer: TutorChatRequestSerializer
    ):
        """Create a checkpointer instance"""
        return await AsyncDjangoSaver.create_with_session(
            thread_id=thread_id,
            message=message,
            user=self.scope.get("user", None),
            dj_session_key=self.session_key,
            agent=self.ROOM_NAME,
            object_id=serializer.data.get("object_id"),
        )


class DemoCanvasTutorBotHttpConsumer(CanvasTutorBotHttpConsumer):
    """
    Async HTTP consumer for the tutor bot. This is a demo version that
    does not require authentication but is limited to demo runs.
    """

    # Called from the browser, so the address is the learner's.
    throttle_anonymous_by_address = True
    # The browser keeps the session key, so the usual rule applies
    signed_cookie_owns_thread = False

    def create_chatbot(
        self,
        serializer: CanvasTutorChatRequestSerializer,
        checkpointer: BaseCheckpointSaver,
    ):
        """Return a TutorBot instance"""
        run_readable_id = serializer.validated_data.get("run_readable_id", None)

        if run_readable_id not in settings.CANVAS_TUTOR_DEMO_RUN_READABLE_IDS:
            error = f"Invalid run_readable_id: {run_readable_id}. "
            raise ValidationError(error)

        else:
            return super().create_chatbot(serializer, checkpointer)


class VideoGPTBotHttpConsumer(BaseBotHttpConsumer):
    """
    Async HTTP consumer for the video GPT bot.
    """

    serializer_class = VideoGPTRequestSerializer
    ROOM_NAME = VideoGPTBot.__name__
    throttle_scope = "video_gpt_bot"
    memory_bot = VideoGPTBot.USE_CASE_NAME

    def create_chatbot(
        self,
        serializer: VideoGPTRequestSerializer,
        checkpointer: BaseCheckpointSaver,
    ):
        """Return a VideoGPTBot instance"""
        temperature = serializer.validated_data.pop("temperature", None)
        instructions = serializer.validated_data.pop("instructions", None)
        model = serializer.validated_data.pop("model", None)

        return VideoGPTBot(
            self.user_id,
            checkpointer,
            temperature=temperature,
            instructions=instructions,
            model=model,
            thread_id=self.thread_id,
            learner_context=self.learner_context,
        )

    def process_extra_state(self, data: dict) -> dict:
        """Process extra state parameters if any"""
        return {
            "transcript_asset_id": [data.get("transcript_asset_id")],
        }

    def prepare_response(
        self,
        serializer: VideoGPTRequestSerializer,
        object_id_field: str | None = None,
    ) -> tuple[str, list[ChatbotCookie]]:
        """Set the problem code as the default object id field"""
        object_id_field = object_id_field or "transcript_asset_id"
        return super().prepare_response(serializer, object_id_field=object_id_field)

    async def create_checkpointer(
        self, thread_id: str, message: str, serializer: VideoGPTRequestSerializer
    ):
        """Create a checkpointer instance"""
        return await AsyncDjangoSaver.create_with_session(
            thread_id=thread_id,
            message=message,
            user=self.scope.get("user", None),
            dj_session_key=self.session_key,
            agent=self.ROOM_NAME,
            object_id=serializer.validated_data.get("transcript_asset_id"),
        )


class SupportBotHttpConsumer(BaseBotHttpConsumer):
    """
    Async HTTP consumer for the support intake bot.
    """

    serializer_class = SupportChatRequestSerializer
    ROOM_NAME = SupportBot.__name__
    throttle_scope = "support_bot"
    account_tools_allowed = True

    def create_chatbot(
        self,
        serializer: SupportChatRequestSerializer,
        checkpointer: BaseCheckpointSaver,
    ):
        """Return a SupportBot instance"""
        temperature = serializer.validated_data.pop("temperature", None)
        instructions = serializer.validated_data.pop("instructions", None)
        model = serializer.validated_data.pop("model", None)

        return SupportBot(
            self.user_id,
            checkpointer,
            temperature=temperature,
            instructions=instructions,
            model=model,
            thread_id=self.thread_id,
            # Gates answering too: without tools the bot only does intake.
            enable_account_tools=self.account_tools_enabled(
                SUPPORT_ANSWERS_FEATURE_FLAG
            ),
            # From the body: browsers send no time zone header.
            time_zone=serializer.validated_data.pop("time_zone", ""),
            # Read off the request header rather than the chat payload, so the
            # body has no say in it. The header is still whatever the caller
            # sent, so the device is claimed, not proven.
            user_agent=request_header(self.scope, b"user-agent"),
            accept_language=request_header(self.scope, b"accept-language"),
        )

    def process_extra_state(self, data: dict) -> dict:
        """
        Pass the page the learner was on, plus their name and email if we know them.

        The authenticated session wins, so a request body cannot name somebody
        else as the requester for a signed-in learner. Hosts learn-ai holds no
        session for, such as the edX MFE, fall back to the body. That is no
        weaker than the alternative: an anonymous caller is otherwise asked to
        type an address, and could type the same one.
        """
        user = self.scope.get("user", None)
        session_email = getattr(user, "email", "") or ""
        session_username = getattr(user, "username", "") or ""
        session_name = getattr(user, "name", "") or session_username
        return {
            "page_url": [data.get("page_url", "")],
            "user_email": [session_email or data.get("user_email", "") or ""],
            # Carried separately so the ticket can say whether anyone checked.
            "verified_email": [session_email],
            "user_name": [session_name or data.get("user_name", "") or ""],
            # Kept distinct from user_name: a display name may stand in there,
            # but Zendesk's username field should only ever be the account handle.
            "user_username": [session_username or data.get("user_username", "") or ""],
            "confirm": [bool(data.get("confirm", False))],
            "cancel": [bool(data.get("cancel", False))],
            "escalate": [bool(data.get("escalate", False))],
            "send_label": [data.get("send_label", "")],
            "cancel_label": [data.get("cancel_label", "")],
        }
