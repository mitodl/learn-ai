"""Agent service classes for the AI chatbots"""

import asyncio
import dataclasses
import json
import logging
import re
from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator
from contextlib import aclosing
from operator import add
from typing import Annotated, Any, Literal
from uuid import uuid4

import ol_llm
import posthog
from asgiref.sync import sync_to_async
from django.conf import settings
from django.utils.module_loading import import_string
from langchain_core.callbacks.base import BaseCallbackHandler
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.messages.ai import AIMessageChunk
from langchain_core.output_parsers.openai_tools import PydanticToolsParser
from langchain_core.tools.base import BaseTool
from langchain_litellm import ChatLiteLLM
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, create_react_agent, tools_condition
from langgraph.prebuilt.chat_agent_executor import AgentState, _validate_chat_history
from open_learning_ai_tutor.message_tutor import message_tutor
from open_learning_ai_tutor.prompts import get_system_prompt
from open_learning_ai_tutor.tools import tutor_tools
from open_learning_ai_tutor.utils import (
    filter_out_system_messages,
    json_to_intent_list,
    json_to_messages,
    tutor_output_to_json,
)
from openai import BadRequestError
from pydantic import BaseModel, Field

from ai_chatbots import learn_api, tools
from ai_chatbots.admin import LLMModel
from ai_chatbots.api import (
    DjangoCheckpoint,
    MessageTruncationNode,
    create_tutorbot_output_and_checkpoints,
    get_resource_facts,
    get_search_tool_metadata,
    query_tutorbot_output,
)
from ai_chatbots.constants import (
    APP_NAME,
    AZURE_MODEL_PREFIX,
    EMAIL_IN_MESSAGE,
    TRACE_METADATA_KEY,
)
from ai_chatbots.models import (
    SUPPORT_WIDGET_CANCEL_DEFAULT,
    SUPPORT_WIDGET_SEND_DEFAULT,
    UserChatSession,
    request_label,
    same_label,
)
from ai_chatbots.posthog import TokenTrackingCallbackHandler
from ai_chatbots.prompts import (
    CONTEXT_LOST_PROMPT,
    PROMPT_SEARCH_SUMMARY_QUERY,
    SYSTEM_PROMPT_MAPPING,
)
from ai_chatbots.ticket_details import (
    SUPPORT_DETAILS_OPENING,
    confirmed_course_in,
    course_home_url,
    details_question,
    page_course,
)
from ai_chatbots.ticket_routing import read_details
from ai_chatbots.utils import (
    catalog_model_id,
    comment_safe_json,
    get_async_http_client,
    get_azure_openai_kwargs,
    get_django_cache,
    get_run_readable_id_from_block_id,
    save_truncated_checkpoint,
    truncate_to_latest_human_message,
)
from ai_chatbots.zendesk import (
    TICKET_BAD_EMAIL,
    TICKET_REJECTED,
    file_support_ticket,
    max_filing_seconds,
)

log = logging.getLogger(__name__)


def stored_trace(trace: ol_llm.TraceRef | None) -> dict | None:
    """
    Return a turn's trace as checkpoint metadata keeps it under TRACE_METADATA_KEY.

    :param trace: the turn's ol-llm trace, None when the turn was not traced
    :returns: the trace's fields, or None
    :rtype: dict | None
    """
    return dataclasses.asdict(trace) if trace else None


class BaseChatbot(ABC):
    """
    Base AI chatbot class
    """

    PROMPT_TEMPLATE = "base"

    # For LiteLLM tracking purposes
    TASK_NAME = "BASE_TASK"
    JOB_ID = "BASECHAT_JOB"
    STATE_CLASS = AgentState
    # The ol-llm use case: names the bot's Opik traces and its spend.
    USE_CASE_NAME: str

    TRACE_STATE_KEYS: tuple[str, ...] = ()

    # A bot that scripts every reply spends no tokens, so it has no budget to
    # provision. Setting this False skips that call, which is a blocking
    # request that would otherwise make the proxy a dependency of a bot that
    # never reaches it. It skips the catalog check too, so retiring the
    # configured model does not take down a bot that never calls it.
    CALLS_THE_MODEL = True
    # The setting naming the model used when a request names none. The
    # ai_chatbots system check reads it to catch a retired default at deploy.
    DEFAULT_MODEL_SETTING = "AI_DEFAULT_MODEL"

    # False moves the budget and catalog check from __init__ to the model call,
    # for a bot whose scripted turns shouldn't pay for a model they never call.
    SETS_UP_THE_MODEL_EAGERLY = True

    def __init__(  # noqa: PLR0913
        self,
        user_id: str,
        checkpointer: BaseCheckpointSaver,
        *,
        name: str = "MIT Open Learning Chatbot",
        model: str | None = None,
        temperature: float | None = None,
        instructions: str | None = None,
        thread_id: str | None = None,
        learner_context: str = "",
    ):
        """
        Initialize the AI chat agent service.

        learner_context is the learner's notes from shared memory, rendered by
        ai_chatbots.memory, or "" for none. It goes in the system prompt only,
        never in graph state, so it is not saved with the checkpoint.
        """
        self.bot_name = name
        self.learner_context = learner_context
        # Set once get_completion has streamed a whole reply, which an error
        # comment (get_completion catches model failures) is not.
        self.answered = False
        self.model = model or getattr(settings, self.DEFAULT_MODEL_SETTING)
        self.temperature = temperature or settings.AI_DEFAULT_TEMPERATURE
        self.instructions = (
            instructions
            or get_system_prompt(
                self.PROMPT_TEMPLATE, SYSTEM_PROMPT_MAPPING, get_django_cache
            )
            if self.PROMPT_TEMPLATE
            else None
        )
        self.user_id = user_id
        self.thread_id = thread_id or uuid4().hex
        self.use_case = self.chat_use_case(self.model)
        if self.CALLS_THE_MODEL and self.SETS_UP_THE_MODEL_EAGERLY:
            ol_llm.check_chat_model(self.use_case)
        self.attribution = ol_llm.Attribution(
            user_id=self.user_id, thread_id=self.thread_id
        )
        self.config = {"configurable": {"thread_id": self.thread_id}}
        self.checkpointer = checkpointer
        if settings.AI_PROXY_CLASS:
            self.proxy = import_string(
                f"ai_chatbots.proxies.{settings.AI_PROXY_CLASS}"
            )()
            if self.CALLS_THE_MODEL and self.SETS_UP_THE_MODEL_EAGERLY:
                self.proxy.create_proxy_user(self.user_id)
            self.proxy_prefix = self.proxy.PROXY_MODEL_PREFIX
        else:
            self.proxy = None
            self.proxy_prefix = ""
        self.tools = self.create_tools()
        self.llm = self.get_llm()
        self.agent = None

    @classmethod
    def chat_use_case(cls, model: str) -> ol_llm.UseCase:
        """
        Return the ol-llm use case for this bot calling a litellm model id.

        :param model: the litellm model id.
        :returns: the use case, naming the model as the catalog does.
        :rtype: ol_llm.UseCase
        """
        return ol_llm.UseCase(
            app=APP_NAME,
            name=cls.USE_CASE_NAME,
            profile="request",
            model=catalog_model_id(model),
        )

    @property
    def system_prompt(self) -> str | None:
        """
        Learner context first, static instructions after.

        Appending the block instead (prompt-cache friendly) lost to the static
        prompt's "ask clarifying questions" examples: in the RFC 13314 prototype,
        gpt-4o-mini asked 6/6 times for something the notes already answered,
        0/6 with the block first.
        """
        if self.instructions and self.learner_context:
            return f"{self.learner_context}\n\n{self.instructions}"
        return self.instructions

    def create_tools(self):
        """Create any tools required by the agent"""
        return []

    def add_account_tools_prompt(self, addendum: str) -> None:
        """Append the shared account-tools rules, then this bot's addendum."""
        for prompt_name in ("account_tools_core", addendum):
            account_prompt = get_system_prompt(
                prompt_name, SYSTEM_PROMPT_MAPPING, get_django_cache
            )
            self.instructions = f"{self.instructions.rstrip()}\n\n{account_prompt}"

    def get_llm(self, **kwargs) -> BaseChatModel:
        """
        Return the LLM instance for the chatbot.
        Set it up to use a proxy, with required proxy kwargs, if applicable.
        Bind the LLM to any tools if they are present.
        The use case's ol-llm policy sets the timeout and retries.
        """
        model_spec = LLMModel.objects.filter(litellm_id=self.model).first()
        settings = ol_llm.chat_litellm_kwargs(self.use_case)
        model_kwargs = settings.pop("model_kwargs")
        # Set reasoning effort if specified for the model
        if model_spec and model_spec.reasoning_effort:
            model_kwargs["reasoning_effort"] = model_spec.reasoning_effort
        # A configured proxy handles azure/ models itself
        azure_kwargs = (
            get_azure_openai_kwargs()
            if not self.proxy and self.model.startswith(AZURE_MODEL_PREFIX)
            else {}
        )
        model_kwargs.update(azure_kwargs.pop("model_kwargs", {}))
        llm = ChatLiteLLM(
            model=f"{self.proxy_prefix}{self.model}",
            streaming=True,
            # Explicitly request token usage on the final streaming chunk.
            # (langchain_litellm already defaults this on; we set it so the
            # behavior survives a library default change.)
            stream_options={"include_usage": True},
            model_kwargs=model_kwargs,
            **settings,
            **azure_kwargs,
            **(self.proxy.get_api_kwargs() if self.proxy else {}),
            **(self.proxy.get_additional_kwargs(self) if self.proxy else {}),
            **kwargs,
        )
        # Set the temperature if appropriate
        llm.temperature = (
            self.temperature or model_spec.temperature
            if (model_spec and model_spec.temperature is not None)
            else None
        )
        llm = ol_llm.with_call_policy(llm, self.use_case)
        # Bind tools to the LLM if any
        if self.tools:
            llm = llm.bind_tools(self.tools)
        return llm

    def create_agent_graph(self) -> CompiledStateGraph:
        """
        Return a graph for the relevant LLM and tools.

        An easy way to create a graph is to use the prebuilt create_react_agent:

            from langgraph.prebuilt import create_react_agent

            return create_react_agent(
                self.llm,
                tools=self.tools,
                checkpointer=self.checkpointer,
                prompt=self.instructions,
            )

        The base implementation here accomplishes the same thing but a
        bit more explicitly, to give a better idea of what's happening
        and how it can be customized.
        """

        # Names of nodes in the graph
        agent_node = "agent"
        tools_node = "tools"

        def tool_calling_llm(state: AgentState) -> AgentState:
            """Call the LLM, injecting system prompt"""
            if len(state["messages"]) == 1:
                # New chat, so inject the system prompt
                state["messages"].insert(0, SystemMessage(self.system_prompt))
            return self.STATE_CLASS(messages=[self.llm.invoke(state["messages"])])

        agent_graph = StateGraph(MessagesState)
        # Add the agent node that first calls the LLM
        agent_graph.add_node(agent_node, tool_calling_llm)
        if self.tools:
            # Add the tools node
            agent_graph.add_node(tools_node, ToolNode(tools=self.tools))
            # Add a conditional edge that determines when to run the tools.
            # If no tool call is requested, the edge is not taken and the
            # agent node will end its response.
            agent_graph.add_conditional_edges(agent_node, tools_condition)
            # Send the tool node output back to the agent node
            agent_graph.add_edge(tools_node, agent_node)
        # Set the entry point to the agent node
        agent_graph.set_entry_point(agent_node)

        # compile and return the agent graph
        return agent_graph.compile(checkpointer=self.checkpointer)

    async def get_latest_history(self) -> dict:
        """Get the most recent state history"""
        async for state in self.agent.aget_state_history(self.config):
            if state:
                return state
        return None

    async def validate_and_clean_checkpoint(self) -> None:
        """
        Clean the current checkpoint if it has validation errors.
        """
        try:
            # Get the current state
            current_state = await self.agent.aget_state(self.config)
            if not current_state or not current_state.values:
                return

            messages = current_state.values.get("messages", [])
            if not messages:
                return

            # Validate using LangChain's built-in validation
            # This is done to make sure it's actually a problem
            # with the chat history, and not something else
            try:
                _validate_chat_history(messages)
            except ValueError:
                # if validation failed, truncate to latest HumanMessage
                cleaned_messages = truncate_to_latest_human_message(messages)
                keep_ids = {msg.id for msg in cleaned_messages}
                await save_truncated_checkpoint(self.thread_id, keep_ids)

        except Exception:
            log.exception("Error while cleaning checkpoint")

    async def _get_latest_checkpoint_id(self) -> str | None:
        """Get the most recent assistant response checkpoint"""
        checkpoint = (
            await DjangoCheckpoint.objects.prefetch_related("session", "session__user")
            .filter(
                thread_id=self.thread_id,
            )
            .order_by("-id")
            .afirst()
        )
        return checkpoint.id if checkpoint else None

    def get_trace_properties(
        self, extra_state: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """
        Return extra properties to tag traces with, pulled from the state
        keys named in TRACE_STATE_KEYS.  State values arrive as lists (they
        are reducer-appended fields), so single-item lists are unwrapped.
        """
        state = extra_state or {}
        properties = {}
        for key in self.TRACE_STATE_KEYS:
            value = state.get(key)
            if isinstance(value, list) and len(value) == 1:
                value = value[0]
            if value:
                properties[key] = value
        return properties

    async def set_callbacks(
        self, properties: dict | None = None
    ) -> list[BaseCallbackHandler]:
        """Set callbacks for the agent LLM"""
        callbacks = []
        extra_props = properties or {}
        if settings.POSTHOG_PROJECT_API_KEY and settings.POSTHOG_API_HOST:
            hog_client = posthog.Posthog(
                settings.POSTHOG_PROJECT_API_KEY, host=settings.POSTHOG_API_HOST
            )
            model_parts = self.model.rsplit("/", 1)
            callback_handler = TokenTrackingCallbackHandler(
                model_name=self.model,
                client=hog_client,
                bot=self,
                properties={
                    "$ai_trace_id": self.thread_id,
                    "$ai_span_name": self.JOB_ID,
                    "$ai_model": model_parts[-1],
                    "$ai_provider": model_parts[0],
                    "distinct_id": self.user_id,
                    "botName": self.JOB_ID,
                    "user": self.user_id,
                    **extra_props,
                },
            )
            callbacks.append(callback_handler)
        return callbacks

    async def send_chunks(self, state) -> AsyncGenerator[str, None]:
        """Yield the response in chunks"""
        async with aclosing(
            self.agent.astream(state, self.config, stream_mode="messages")
        ) as response_generator:
            async for chunk in response_generator:
                if (
                    isinstance(chunk[0], AIMessage | AIMessageChunk)
                    and chunk[1].get("langgraph_node") != "pre_model_hook"
                ):
                    yield chunk[0].content

    async def get_completion(
        self,
        message: str,
        *,
        extra_state: dict[str, Any] | None = None,
        debug: bool = settings.AI_DEBUG,
    ) -> AsyncGenerator[str, None]:
        """
        Send the user message to the agent and yield the response as
        it comes in.

        Append the response with debugging metadata and/or errors.
        """
        full_response = ""
        if not self.agent:
            error = "Create agent before running"
            raise ValueError(error)
        try:
            trace_properties = self.get_trace_properties(extra_state)

            self.config["metadata"] = {
                **self.config.get("metadata", {}),
                **trace_properties,
            }
            with ol_llm.traced_chat(
                self.use_case,
                message,
                attribution=self.attribution,
                # Opik draws the agent graph in the trace sidebar ("Show Agent
                # Graph"); xray=True expands nested subgraphs such as ToolNode's.
                # Drawn only for a trace, since it is rebuilt every turn.
                graph=self.agent.get_graph(xray=True)
                if ol_llm.tracing.enabled()
                else None,
            ) as chat:
                self.config["callbacks"] = [
                    *await self.set_callbacks(properties=trace_properties),
                    *chat.callbacks,
                ]
                # AsyncDjangoSaver keeps it with each checkpoint of this turn.
                self.config["configurable"][TRACE_METADATA_KEY] = stored_trace(
                    chat.trace
                )
                state = {
                    "messages": [HumanMessage(message)],
                    **(extra_state or {}),
                }
                # aclosing ends each stream in this task, inside the trace, when
                # the consumer closes this completion early.
                try:
                    async with aclosing(self.send_chunks(state)) as chunks:
                        async for chunk in chunks:
                            full_response += chunk
                            yield chunk
                except ValueError:
                    # Validate and clean checkpoint, then try again
                    log.exception("Validation error, cleaning checkpoint")
                    await self.validate_and_clean_checkpoint()
                    # Add a system message to notify the user about lost context
                    state["messages"].append(
                        SystemMessage(
                            content=CONTEXT_LOST_PROMPT,
                            id=str(uuid4()),
                        )
                    )
                    # Try to answer the user's last question anyway
                    async with aclosing(self.send_chunks(state)) as chunks:
                        async for chunk in chunks:
                            full_response += chunk
                            yield chunk
                chat.record(full_response)
            self.answered = True
        except BadRequestError as error:
            log.exception("Bad request error")
            # Format and yield an error message inside a hidden comment
            if hasattr(error, "response"):
                error = error.response.json()
            else:
                error = {
                    "error": {"message": "An error has occurred, please try again"}
                }
            if (
                error["error"]["message"].startswith("Budget has been exceeded")
                and not debug
            ):  # Friendlier message for end user
                error["error"]["message"] = (
                    "You have exceeded your AI usage limit. Please try again later."
                )
            yield f"<!-- {comment_safe_json(error)} -->"
        except Exception:
            yield '<!-- {"error":{"message":"An error occurred, please try again"}} -->'
            log.exception("Error running AI agent")
        metadata = await self.get_metadata(debug=debug)
        yield f"\n\n<!-- {metadata} -->\n\n"

    async def get_metadata(
        self, *, debug: bool = False, extra: dict | None = None
    ) -> str:
        """
        Return metadata JSON about the response
        """
        # After streaming completes, get the latest checkpoint ID
        metadata = {} if not debug else await self.get_tool_metadata()
        metadata["checkpoint_pk"] = await self._get_latest_checkpoint_id()
        metadata["thread_id"] = self.thread_id
        metadata.update(extra or {})
        if metadata:
            return comment_safe_json(metadata)
        return ""

    @abstractmethod
    async def get_tool_metadata(self) -> str:
        """
        Return metadata JSON about the response
        """
        raise NotImplementedError


class SummaryState(AgentState):
    """
    AgentState with context field to keep track of previous summary information
    """

    context: dict[str, Any]


class TruncatingChatbot(BaseChatbot):
    """
    Chatbot that truncates chat history to keep only recent messages.

    This prevents context window errors by limiting messages sent to the LLM,
    while preserving all messages in the database. Counts only human messages
    to determine truncation point.
    """

    STATE_CLASS = AgentState

    def create_agent_graph(self) -> CompiledStateGraph:
        """
        Generate a standard react agent graph with message truncation.

        Truncates to last N human messages (and their responses) before
        sending to LLM.
        """
        log.debug("Instructions: \n%s\n\n", self.instructions)

        return create_react_agent(
            self.llm,
            tools=self.tools,
            checkpointer=self.checkpointer,
            pre_model_hook=MessageTruncationNode(),
            state_schema=self.STATE_CLASS,
            prompt=self.system_prompt,
        )


def show_reply_without_searching(state: dict) -> dict:
    """Turn a lone reply_without_searching call into the bot's reply.

    With search tools bound, gpt-6-luna rarely asks clarifying questions in plain
    text, and on Chat Completions it often writes a plain-text reply twice.
    Replying through this tool avoids both.
    """
    last = state["messages"][-1]
    calls = getattr(last, "tool_calls", None) or []
    if len(calls) != 1 or calls[0]["name"] != tools.reply_without_searching.name:
        return {}
    message = calls[0]["args"].get("message")
    if not isinstance(message, str) or not message.strip():
        return {}
    return {"messages": [RemoveMessage(id=last.id), AIMessage(content=message)]}


class RecommendationAgentState(SummaryState):
    """
    State for the recommendation bot. Passes pinned search filters
    to the associated tool function.
    """

    search_filters: Annotated[list[dict[str, list[str]]], add]


class ResourceRecommendationBot(TruncatingChatbot):
    """
    Chatbot that searches for learning resources in the MIT Learn catalog,
    then recommends the best results to the user based on their query.
    """

    PROMPT_TEMPLATE = "recommendation"
    TASK_NAME = "RECOMMENDATION_TASK"
    JOB_ID = "RECOMMENDATION_JOB"
    USE_CASE_NAME = "recommendation"
    DEFAULT_MODEL_SETTING = "AI_DEFAULT_RECOMMENDATION_MODEL"
    STATE_CLASS = RecommendationAgentState

    def __init__(  # noqa: PLR0913
        self,
        user_id: str,
        checkpointer: BaseCheckpointSaver | None = None,
        *,
        name: str = "MIT Open Learning Chatbot",
        model: str | None = None,
        temperature: float | None = None,
        instructions: str | None = None,
        thread_id: str | None = None,
        learner_context: str = "",
    ):
        """Initialize the AI search agent service"""
        super().__init__(
            user_id,
            name=name,
            checkpointer=checkpointer,
            model=model,
            temperature=temperature,
            instructions=instructions,
            thread_id=thread_id,
            learner_context=learner_context,
        )
        self.agent = self.create_agent_graph()

    def create_tools(self) -> list[BaseTool]:
        """Create tools required by the agent"""
        return [
            tools.search_courses,
            tools.search_content_files,
            tools.reply_without_searching,
        ]

    def create_agent_graph(self) -> CompiledStateGraph:
        """Generate the truncating react agent graph, with the reply hook."""
        return create_react_agent(
            self.llm,
            tools=self.tools,
            checkpointer=self.checkpointer,
            pre_model_hook=MessageTruncationNode(),
            post_model_hook=show_reply_without_searching,
            state_schema=self.STATE_CLASS,
            prompt=self.system_prompt,
        )

    async def get_tool_metadata(self) -> str:
        """Return the metadata for the search tool"""
        thread_id = self.config["configurable"]["thread_id"]
        latest_state = await self.get_latest_history()
        return get_search_tool_metadata(thread_id, latest_state)


class SearchSummaryBot(ResourceRecommendationBot):
    """
    Recommendation bot that summarizes relevant courses for a search query
    on the MIT Learn search page.  The first message of a thread is the search
    query, which gets wrapped in the summary instructions; follow-up messages
    are handled like any other recommendation bot conversation.
    """

    TASK_NAME = "SEARCH_SUMMARY_TASK"
    JOB_ID = "SEARCH_SUMMARY_JOB"
    USE_CASE_NAME = "search-summary"

    async def get_completion(
        self,
        message: str,
        **kwargs,
    ) -> AsyncGenerator[str, None]:
        """Wrap the search query in the summary instructions for a new thread"""
        state = await self.agent.aget_state(self.config)
        if not (state and state.values.get("messages")):
            # The query comes from a URL, so flatten it, keep it short, and strip
            # anything that could close the <search_query> tag in the prompt.
            query = " ".join(message.split())[:200].replace("<", "").replace(">", "")
            message = PROMPT_SEARCH_SUMMARY_QUERY.format(query=query)
        # Closing this completion has to close the one that holds the trace too,
        # in the same task, or the loop's finalizer ends the trace elsewhere.
        async with aclosing(super().get_completion(message, **kwargs)) as completion:
            async for chunk in completion:
                yield chunk


class SyllabusAgentState(SummaryState):
    """
    State for the syllabus bot. Passes course_id and
    collection_name to the associated tool function.
    """

    course_id: Annotated[list[str], add]
    platform: Annotated[list[str] | None, add]
    collection_name: Annotated[list[str], add]
    related_courses: Annotated[list[list[str]], add]
    # str representation of a boolean value, because the
    # langgraph JsonPlusSerializer can't handle booleans
    exclude_canvas: Annotated[list[str] | None, add]


class SyllabusBot(TruncatingChatbot):
    """Service class for the AI syllabus agent"""

    PROMPT_TEMPLATE = "syllabus"
    TASK_NAME = "SYLLABUS_TASK"
    JOB_ID = "SYLLABUS_JOB"
    USE_CASE_NAME = "syllabus"
    DEFAULT_MODEL_SETTING = "AI_DEFAULT_SYLLABUS_MODEL"
    STATE_CLASS = SyllabusAgentState
    TRACE_STATE_KEYS = ("course_id", "collection_name", "related_courses", "platform")

    def __init__(  # noqa: PLR0913
        self,
        user_id: str,
        checkpointer: BaseCheckpointSaver,
        *,
        name: str = "MIT Open Learning Syllabus Chatbot",
        model: str | None = None,
        temperature: float | None = None,
        instructions: str | None = None,
        thread_id: str | None = None,
        learner_context: str = "",
        enable_related_courses: bool | None = False,
        enable_account_tools: bool = False,
        course_id: str | None = None,
        platform: str | None = None,
    ):
        self.enable_related_courses = enable_related_courses
        # Only for a signed-in learner whose request carries their session;
        # see SyllabusBotHttpConsumer.create_chatbot.
        self.enable_account_tools = enable_account_tools
        super().__init__(
            user_id,
            name=name,
            checkpointer=checkpointer,
            model=model,
            temperature=temperature,
            instructions=instructions,
            thread_id=thread_id,
            learner_context=learner_context,
        )
        # The graph captures the instructions, so the facts have to be in
        # place before create_agent_graph below.
        resource_facts = get_resource_facts(course_id, platform)
        if resource_facts and self.instructions:
            self.instructions = f"{self.instructions.rstrip()}\n\n{resource_facts}"
        if self.enable_related_courses and self.instructions:
            self.instructions += (
                "\n\nIMPORTANT: You have two content search tools. Always "
                "call BOTH search_content_files AND "
                "search_related_course_content_files for questions about the "
                "course material. search_content_files searches the current "
                "course, while search_related_course_content_files searches "
                "other courses in the same program. Combine results from both "
                "tools to provide the most comprehensive answer. Neither of "
                "them replaces search_support_articles, which is still the "
                "tool for questions about how MIT platforms work rather than "
                "about these courses."
            )
        if self.enable_account_tools and self.instructions:
            self.add_account_tools_prompt("syllabus_account_tools")
        self.agent = self.create_agent_graph()

    def create_tools(self):
        """Create tools required by the agent"""
        bot_tools = [tools.search_content_files]
        if self.enable_related_courses:
            bot_tools.append(tools.search_related_course_content_files)
        bot_tools.append(tools.search_support_articles)
        if self.enable_account_tools:
            bot_tools.extend(tools.ACCOUNT_TOOLS)
        return bot_tools

    async def get_tool_metadata(self) -> str:
        """Return the metadata for the search tool"""
        thread_id = self.config["configurable"]["thread_id"]
        latest_state = await self.get_latest_history()
        return get_search_tool_metadata(thread_id, latest_state)


class CanvasSyllabusBot(SyllabusBot):
    """Service class for the Canvas syllabus agent"""

    PROMPT_TEMPLATE = "syllabus_canvas"
    TASK_NAME = "CANVAS_SYLLABUS_TASK"
    JOB_ID = "CANVAS_SYLLABUS_JOB"
    USE_CASE_NAME = "canvas-syllabus"
    STATE_CLASS = SyllabusAgentState


class TutorBot(BaseChatbot):
    """
    Chatbot that assists with problem sets
    """

    PROMPT_TEMPLATE = None
    TASK_NAME = "TUTOR_TASK"
    JOB_ID = "TUTOR_JOB"
    USE_CASE_NAME = "tutor"
    DEFAULT_MODEL_SETTING = "AI_DEFAULT_TUTOR_MODEL"

    def __init__(  # noqa: PLR0913
        self,
        user_id: str,
        checkpointer: BaseCheckpointSaver | None = BaseCheckpointSaver,
        *,
        name: str = "MIT Open Learning Tutor Chatbot",
        model: str | None = None,
        temperature: float | None = None,
        thread_id: str | None = None,
        block_siblings: list[str] | None = None,
        edx_module_id: str | None = None,
        run_readable_id: str | None = None,
        problem_set_title: str | None = None,
        prompt_overrides: dict[str, str] | None = None,
        learner_context: str = "",
    ):
        super().__init__(
            user_id,
            name=name,
            checkpointer=checkpointer,
            temperature=temperature,
            thread_id=thread_id,
            model=model,
            learner_context=learner_context,
        )

        # Prompt text by name, in place of LangSmith's (for evaluations)
        self.prompt_overrides = prompt_overrides
        self.edx_module_id = edx_module_id
        self.block_siblings = block_siblings
        self.run_readable_id = run_readable_id or get_run_readable_id_from_block_id(
            edx_module_id
        )
        self.problem_set_title = problem_set_title

        if not self.edx_module_id:
            self.variant = "canvas"
            self.problem = ""
        else:
            self.variant = "edx"
            self.problem = None

        self.problem_set = None
        self.problem_data_loaded = False

    def get_trace_properties(
        self,
        extra_state: dict[str, Any] | None = None,  # noqa: ARG002
    ) -> dict[str, Any]:
        """
        Return the identifiers for the problem the tutor was asked about.
        They arrive as init kwargs rather than graph state, so they are read
        off the instance instead of via TRACE_STATE_KEYS.

        """
        return {
            key: value
            for key, value in (
                ("run_readable_id", self.run_readable_id),
                ("problem_set_title", self.problem_set_title),
                ("edx_module_id", self.edx_module_id),
            )
            if value
        }

    async def get_tool_metadata(self) -> str:
        """Return the metadata for the  tool"""
        await self.load_problem_data()
        return {
            "edx_module_id": self.edx_module_id,
            "block_siblings": self.block_siblings,
            "problem": self.problem,
            "problem_set": self.problem_set,
            "problem_set_title": self.problem_set_title,
            "run_readable_id": self.run_readable_id,
        }

    async def get_latest_history(self):
        return await query_tutorbot_output(self.thread_id)

    async def get_completion(
        self,
        message: str,
        *,
        extra_state: dict[str, Any] | None = None,  # noqa: ARG002
        debug: bool = settings.AI_DEBUG,
    ) -> AsyncGenerator[str, None]:
        """Call message_tutor with the user query and return the response"""

        await self.load_problem_data()

        history = await self.get_latest_history()
        message_id = str(uuid4())
        if history:
            json_history = json.loads(history.chat_json)
            chat_history = json_to_messages(  # noqa: RUF005
                json_history.get("chat_history", [])
            ) + [HumanMessage(content=message, id=message_id)]

            intent_history = json_to_intent_list(json_history["intent_history"])
            assessment_history = json_to_messages(json_history["assessment_history"])
        else:
            chat_history = [HumanMessage(content=message, id=message_id)]
            intent_history = []
            assessment_history = []
        if self.learner_context:
            # message_tutor builds its own system prompt, so the notes go in as a
            # trailing system message, which filter_out_system_messages drops
            # before the history is saved.
            chat_history.append(SystemMessage(content=self.learner_context))
        posthog_callbacks = await self.set_callbacks(
            properties=await self.get_tool_metadata()
        )

        full_response = ""
        new_history = []
        try:
            with ol_llm.traced_chat(
                self.use_case,
                message,
                attribution=self.attribution,
                metadata=self.get_trace_properties(),
            ) as chat:
                # Set on the model, not the graph: message_tutor builds and runs
                # its own graph.
                self.llm.callbacks = [*posthog_callbacks, *chat.callbacks]
                (
                    generator,
                    new_intent_history,
                    new_assessment_history,
                ) = await asyncio.to_thread(
                    message_tutor,
                    self.problem,
                    self.problem_set,
                    self.llm,
                    [HumanMessage(content=message, id=message_id)],
                    chat_history,
                    assessment_history,
                    intent_history,
                    tools=tutor_tools,
                    variant=self.variant,
                    prompt_overrides=self.prompt_overrides,
                )

                async with aclosing(generator) as stream:
                    async for chunk in stream:
                        # the generator yields message chuncks for a streaming
                        # resopnse then finally yields the full response as the
                        # last chunk
                        if (
                            chunk[0] == "messages"
                            and chunk[1]
                            and isinstance(chunk[1][0], AIMessage | AIMessageChunk)
                        ):
                            full_response += chunk[1][0].content
                            yield chunk[1][0].content

                        elif chunk[0] == "values":
                            new_history = filter_out_system_messages(
                                chunk[1]["messages"]
                            )
                chat.record(full_response)
            metadata = {
                "edx_module_id": self.edx_module_id,
                "tutor_model": self.model,
                "problem_set_title": self.problem_set_title,
                "run_readable_id": self.run_readable_id,
            }
            json_output = tutor_output_to_json(
                new_history,
                new_intent_history,
                new_assessment_history,
                metadata,
            )
            # Save both TutorBotOutput and DjangoCheckpoint objects atomically
            if self.checkpointer:
                await create_tutorbot_output_and_checkpoints(
                    self.thread_id,
                    json_output,
                    self.edx_module_id,
                    trace=stored_trace(chat.trace),
                )
            yield (f"<!-- {await self.get_metadata(debug=debug)} -->")

        except Exception:
            yield '<!-- {"error":{"message":"An error occurred, please try again"}} -->'
            log.exception("Error running AI agent")

    async def load_problem_data(self) -> None:
        """Fetch problem content if it has not already been loaded."""
        if self.problem_data_loaded:
            return

        if self.variant == "canvas":
            if not self.run_readable_id or not self.problem_set_title:
                msg = "Canvas tutor requires run_readable_id and problem_set_title"
                raise ValueError(msg)
            self.problem_set = await get_canvas_problem_set(
                self.run_readable_id,
                self.problem_set_title,
            )
        else:
            if not self.edx_module_id or not self.block_siblings:
                msg = "Edx tutor requires edx_module_id and block_siblings"
                raise ValueError(msg)
            problem, problem_set = await get_problem_from_edx_block(
                self.edx_module_id,
                self.block_siblings,
            )
            self.problem = problem
            self.problem_set = problem_set

        self.problem_data_loaded = True


async def get_problem_from_edx_block(
    edx_module_id: str, block_siblings: list[str]
) -> tuple[str, str]:
    """
    Make an call to the learn contentfiles api to get the problem xml and problem
    set xml using the block id

    Args:
        edx_module_id: The edx_module_id of the problem
        block_siblings: The edx_module_id of block siblings of the problem, including
            the problem itself

    Returns:
        problem: The problem xml
        problem_set: The problem set xml
    """

    response = {"results": await learn_api.contentfiles(block_siblings, timeout=10)}

    problem = get_matching_content(response, edx_module_id)

    problem_set = ""

    for sibling_module_id in block_siblings:
        problem_set += get_matching_content(response, sibling_module_id)
    return problem, problem_set


async def get_canvas_problem_set(
    run_readable_id: str, problem_set_title: str
) -> dict[str, list[dict[str, str]]]:
    """
    Make an call to the learn tutor probalem api to get the problem set and solution
    using run_readable_id and problem_set_title

    Args:
        run_readable_id: The readable id of the run
        problem_set_title: The title of the problem set

    Returns:
        problem_set: The problem set xml
    """

    response = await learn_api.problem_set(
        run_readable_id, problem_set_title, timeout=10
    )

    return {
        key: value
        for key, value in response.items()
        if key in ["problem_set_files", "solution_set_files"]
    }


def get_matching_content(api_results: json, edx_module_id: str):
    """
    Get the matching content from the api results

    Args:
        api_results: The api results
        edx_module_id: The edx_module_id of a specific contentfile

    Returns:
        The content of the contentfile
    """

    for result in api_results["results"]:
        if result["edx_module_id"] == edx_module_id:
            return result["content"]

    return ""


class VideoGPTAgentState(SummaryState):
    """
    State for the video GPT bot. Passes transcript_asset_id
    to the associated tool function.
    """

    transcript_asset_id: Annotated[list[str], add]


class VideoGPTBot(TruncatingChatbot):
    """Service class for the AI video chat agent"""

    PROMPT_TEMPLATE = "video_gpt"
    TASK_NAME = "VIDEO_GPT_TASK"
    JOB_ID = "VIDEO_GPT_JOB"
    USE_CASE_NAME = "video-gpt"
    DEFAULT_MODEL_SETTING = "AI_DEFAULT_VIDEO_GPT_MODEL"
    STATE_CLASS = VideoGPTAgentState
    TRACE_STATE_KEYS = ("transcript_asset_id",)

    def get_trace_properties(
        self, extra_state: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """
        Return the traced video identifiers, adding the course run that the
        transcript asset id embeds.
        """
        properties = super().get_trace_properties(extra_state)
        run_readable_id = get_run_readable_id_from_block_id(
            properties.get("transcript_asset_id")
        )
        if run_readable_id:
            properties["run_readable_id"] = run_readable_id
        return properties

    def __init__(  # noqa: PLR0913
        self,
        user_id: str,
        checkpointer: BaseCheckpointSaver,
        *,
        name: str = "MIT Open Learning VideoGPT Chatbot",
        model: str | None = None,
        temperature: float | None = None,
        instructions: str | None = None,
        thread_id: str | None = None,
        learner_context: str = "",
    ):
        super().__init__(
            user_id,
            name=name,
            checkpointer=checkpointer,
            model=model,
            temperature=temperature,
            instructions=instructions,
            thread_id=thread_id,
            learner_context=learner_context,
        )
        self.agent = self.create_agent_graph()

    def create_tools(self):
        """Create tools required for the agent"""
        return [tools.get_video_transcript_chunk]

    async def get_tool_metadata(self) -> str:
        """Return the metadata for the search tool"""
        thread_id = self.config["configurable"]["thread_id"]
        latest_state = await self.get_latest_history()
        return get_search_tool_metadata(thread_id, latest_state)


class SupportAgentState(SummaryState):
    """
    State for the support bot: the page the learner was on, who to reach them at
    and under what name, and the subset of those addresses an authenticated
    session vouched for.
    """

    page_url: Annotated[list[str], add]
    user_email: Annotated[list[str], add]
    verified_email: Annotated[list[str], add]
    user_name: Annotated[list[str], add]
    user_username: Annotated[list[str], add]
    awaiting_send: Annotated[list[bool], add]
    filing_uncertain: Annotated[list[bool], add]
    filing_blocked: Annotated[list[bool], add]
    cancelled_after: Annotated[list[int], add]
    # The learner asked for a human, so this thread stops trying to answer.
    handed_off: Annotated[list[bool], add]
    # Whether the previous turn was an answer, so a bare "thanks" closes out.
    answered: Annotated[list[bool], add]


class SupportAnsweringState(SummaryState):
    """
    State for the unpersisted answer attempt. LangGraph drops input keys the
    schema doesn't declare, and the account tools read course_id and platform
    from state. Kept off SupportAgentState so a course id can't reach a ticket.
    """

    course_id: Annotated[list[str], add]
    platform: Annotated[list[str] | None, add]


SUPPORT_TICKET_REVIEW_HEADER = "Here's what I'll send:"
# The replies below that name a button are filled with the labels the widget
# sent with the turn, so they name what the learner sees.
DEFAULT_BUTTON_LABELS = {
    "send": SUPPORT_WIDGET_SEND_DEFAULT,
    "cancel": SUPPORT_WIDGET_CANCEL_DEFAULT,
}
# Not a question: a typed "no" cancels and a "yes" files.
SUPPORT_TICKET_REVIEW_FOOTER = (
    "Add anything that's missing below. When it looks right, press {send}, "
    "or press {cancel} to drop it."
)
SUPPORT_TICKET_FILED = (
    "Your request has been submitted. Your reference number is {reference}. The "
    "support team will reply to {email}, usually within 2 business days."
)
SUPPORT_TICKET_ALREADY_FILED = (
    "That one's already been sent. Your reference number is {reference}, and if "
    "the team needs to reply, they'll write to {email}."
)
SUPPORT_TICKET_FAILED = (
    "I couldn't submit your request, so nothing has been sent and there's no "
    "ticket number yet. Press {send} to try again, or email our support "
    "team{at_support_email}."
)
SUPPORT_TICKET_REJECTED = (
    "Sorry, our support system turned this request down, and sending it again "
    "won't change that. Please email our support team{at_support_email}. "
    "I've flagged it so the team can look into it."
)


def support_email_phrase() -> str:
    """Name the support address only when one is configured."""
    if settings.EMAIL_SUPPORT:
        return f" at {settings.EMAIL_SUPPORT}"
    return " directly"


SUPPORT_TICKET_BAD_EMAIL = (
    "Our support team can't reply to that address. What's another email they can use?"
)
SUPPORT_TICKET_MAYBE_FILED = (
    "I didn't hear back from our support system, so I can't tell whether that "
    "went through. It may have, so please don't send it again. If you don't "
    "hear from our support team within 2 business days, email them{at_support_email}."
)
SUPPORT_TICKET_CANCELLED = (
    "No problem. I haven't sent anything. Is there anything else I can help with?"
)
# Not SUPPORT_TICKET_CANCELLED: there is nothing written to have put aside, and
# saying there is reads as a request going missing.
SUPPORT_NOTHING_TO_SEND = (
    "Okay, there was nothing to send. Type what's on your mind whenever you're ready."
)
# A thread that opens on "thanks" or "ok" has nothing to pass on yet.
SUPPORT_FILLER_OPENER = "Hello. What can I help you with today?"
# The description filter finds this reply by its opening, which no button
# label changes and which the wording before learn-ai#205 shares.
SUPPORT_SEND_UNCLEAR_OPENING = (
    "I'm not sure whether that was a go-ahead or something to add"
)
SUPPORT_SEND_UNCLEAR = (
    f"{SUPPORT_SEND_UNCLEAR_OPENING}. Press {{send}} to pass it on exactly as "
    "shown, or {cancel} to drop it. To add something, just tell me and I'll "
    "show you the updated version."
)
SUPPORT_TICKET_SENDING = (
    "Still sending that one. The reference number will show up here once it's through."
)
SUPPORT_ASK_EMAIL = "What email address should the team reply to?"
SUPPORT_ASK_EMAIL_AGAIN = (
    "I still need an email so the team can reply. What's a good one?"
)
SUPPORT_ASK_PROBLEM = "What's on your mind? Type it here and I'll pass it on."
SUPPORT_ANSWER_CLOSED = (
    "Glad that helped. If anything else comes up, I'm here, and so is the support team."
)

SUPPORT_FILING_LOCK_PREFIX = "support_filing:"
# Covers the session read and write either side of the Zendesk call.
SUPPORT_FILING_LOCK_MARGIN = 30


def _filing_lock_ttl() -> int:
    """
    Hold the lock for longer than the call it guards can take. A shorter TTL
    lapses while the first turn is still in flight, which is the one moment a
    second turn must not get through.
    """
    return max_filing_seconds() + SUPPORT_FILING_LOCK_MARGIN


ZENDESK_SUBJECT_MAX_LENGTH = 150
# UserChatSession.support_ticket_email is an EmailField, so anything longer
# would file the ticket and then blow up on save.
EMAIL_MAX_LENGTH = 254
REPLY_TO_MAX_OTHER_WORDS = 6
# Everything a message can be made of and still be only an address being handed
# over. A word from outside this set means the message also says something, and
# what it says is support's to read.
REPLY_TO_ONLY_WORDS = frozenset(
    {
        "a",
        "actually",
        "address",
        "an",
        "and",
        "at",
        "best",
        "can",
        "contact",
        "email",
        "here",
        "here's",
        "i",
        "is",
        "it",
        "it's",
        "its",
        "me",
        "my",
        "no",
        "ok",
        "okay",
        "please",
        "reach",
        "sorry",
        "sure",
        "thanks",
        "the",
        "to",
        "use",
        "yes",
        "you",
    }
)


def _reply_to_email(message: str) -> str:
    """
    Return the address only when the message reads as an answer to "what's your
    email?". Addresses quoted inside prose belong to the problem, and filing
    against one makes Zendesk email a stranger.
    """
    matches = EMAIL_IN_MESSAGE.findall(message or "")
    if len(matches) != 1:
        return ""
    address = matches[0].rstrip(".")
    if len(address) > EMAIL_MAX_LENGTH:
        return ""
    if len(EMAIL_IN_MESSAGE.sub(" ", message).split()) > REPLY_TO_MAX_OTHER_WORDS:
        return ""
    return address


# A whole message from this set is the learner saying "go ahead".
AFFIRMATIVE_PHRASES = frozenset(
    {
        "send",
        "send it",
        "send it please",
        "send again",
        "yes",
        "yes please",
        "y",
        "yep",
        "yeah",
        "ok",
        "okay",
        "sure",
        "go",
        "go ahead",
        "do it",
        "confirm",
        "confirmed",
        "submit",
        "file it",
        "try again",
        "retry",
        "resend",
    }
)
# The word an affirmative can open with. Derived so the two cannot drift.
AFFIRMATIVE_OPENERS = frozenset(phrase.split()[0] for phrase in AFFIRMATIVE_PHRASES)

# A plain no. Under the review, where the question is whether to send, these
# mean do not send.
DECLINE_PHRASES = frozenset({"no", "nope", "no thanks", "no thank you"})

# Said to an answer: the learner is finished and there is nothing to file.
ANSWER_CLOSING_PHRASES = frozenset(
    {
        "thanks",
        "thanks a lot",
        "thank you",
        "thank you very much",
        "that helped",
        "that helps",
        "that's helpful",
        "got it",
        "perfect",
        "great",
        "cheers",
    }
)

# Answers to "anything else to add?" that add nothing. Before the review they
# move things along; under it they are ambiguous - "that's all" may mean "go
# ahead" or "I have nothing more" - so they are asked about, not acted on.
NOTHING_MORE_PHRASES = frozenset(
    {
        "nothing",
        "nothing else",
        "no that's everything",
        "no that's all",
        "no that's it",
        "that's everything",
        "that's all",
        "that's it",
        # The match is exact, so every spelling is listed.
        "that is everything",
        "that is all",
        "that is it",
        "thats everything",
        "thats all",
        "thats it",
        "done",
    }
)

# Asking for a moment, which is not asking for the request to be thrown away.
# Cancelling discards every word the learner typed, so these are asked about
# rather than acted on - "wait, don't send it" still cancels on the "send".
PAUSE_PHRASES = frozenset({"wait", "hold on", "hang on", "one sec", "one moment"})

# None of these are the problem the learner wants help with, so none of them
# belong in what support reads.
FILLER_PHRASES = (
    AFFIRMATIVE_PHRASES | DECLINE_PHRASES | NOTHING_MORE_PHRASES | PAUSE_PHRASES
)
# Not FILLER_PHRASES: said to the offer, "send it" means pass it on, so no
# affirmatives here.
ANSWER_END_PHRASES = ANSWER_CLOSING_PHRASES | NOTHING_MORE_PHRASES
# What a close-out may be padded with ("ok thanks so much!"). Any other word
# makes the reply a follow-up. Not "nothing" or "done": "nothing helped" and
# "is it done" aren't a thanks.
ANSWER_END_WORDS = (
    frozenset(
        word
        for phrase in ANSWER_END_PHRASES | DECLINE_PHRASES
        for word in phrase.split()
    )
    - {"nothing", "done"}
) | {"ok", "okay", "so", "for", "the", "info"}


# A word here on its own calls the send off.
CANCELLATION_TRIGGERS = frozenset(
    {
        "abort",
        "cancel",
        "canceled",
        "cancelled",
        "canceling",
        "cancelling",
        "discard",
        "forget",
        "nevermind",
        "scrap",
        "stop",
    }
)
# Everything a cancellation is allowed to be made of. A message containing one
# word from outside this set is an edit, because re-showing the review costs a
# turn while a wrong cancellation throws the learner's request away.
CANCELLATION_WORDS = CANCELLATION_TRIGGERS | {
    "wait",
    "actually",
    "dont",
    "don't",
    "do",
    "i",
    "it",
    "mind",
    "my",
    "never",
    "no",
    "not",
    "please",
    "request",
    "send",
    "sending",
    "sorry",
    "that",
    "the",
    "this",
    "ticket",
    "to",
    "want",
}
NEGATIONS = frozenset({"dont", "don't", "no", "not"})
# Not "no": "no, cancel it" still cancels, "don't cancel" doesn't.
TRIGGER_NEGATIONS = NEGATIONS - {"no"}
# Past this a reply is carrying real detail, not answering the question we
# asked, so it is read as an edit rather than a yes or a no.
SHORT_REPLY_MAX_WORDS = 8

# Only inside a word, so a quoted 'cancel' still strips to cancel.
CURLY_APOSTROPHE_IN_WORD = re.compile(r"(?<=\w)[\u2018\u2019](?=\w)")


def _normalised(message: str) -> str:
    """
    Reduce a message to lower-case words, so phrases can be matched.

    Digits and non-ASCII letters are kept rather than stripped: dropping them
    leaves "yes, 18.01" as a bare "yes", which every caller here reads as
    permission to file the draft - discarding what the learner just typed.

    Phones type curly apostrophes, so those are straightened first, or "that's
    all" would match nothing.
    """
    straightened = CURLY_APOSTROPHE_IN_WORD.sub("'", message or "")
    return " ".join(re.sub(r"[^\w' ]", " ", straightened.lower()).split())


def _cancellation_vocabulary(message: str) -> set[str] | None:
    """Return the words of a message made of nothing but CANCELLATION_WORDS."""
    words = _normalised(message).replace("never mind", "nevermind").split()
    if not words or len(words) > SHORT_REPLY_MAX_WORDS:
        return None
    return set(words) if set(words) <= CANCELLATION_WORDS else None


def _is_cancellation(message: str) -> bool:
    """Report whether the learner is calling the send off."""
    words = _cancellation_vocabulary(message)
    if words is None:
        return False
    # "cancel, don't send this" negates a trigger but still means stop.
    if words & CANCELLATION_TRIGGERS and not words & TRIGGER_NEGATIONS:
        return True
    return "send" in words and bool(words & NEGATIONS)


def _calls_off_a_cancellation(message: str) -> bool:
    """
    Report whether the message is only "don't cancel", which isn't a problem to
    file. "don't cancel, my name is wrong" doesn't count.
    """
    words = _cancellation_vocabulary(message)
    return bool(words and words & CANCELLATION_TRIGGERS and words & TRIGGER_NEGATIONS)


def _first(values: list[str]) -> str:
    """Return the first non-empty value, or an empty string."""
    return next((value for value in values if value), "")


def _latest(values: list[str]) -> str:
    """Return the last non-empty value, or an empty string."""
    return _first(list(reversed(values)))


def _is_bare_reply_to(message: str) -> bool:
    """
    Report whether the message is nothing but the address and the words used to
    hand it over. "I emailed prof@mit.edu already" is read as the reply-to, but
    it also tells support something, so it is not dropped from the ticket.
    """
    if not _reply_to_email(message):
        return False
    remainder = _normalised(EMAIL_IN_MESSAGE.sub(" ", message)).split()
    return set(remainder) <= REPLY_TO_ONLY_WORDS


def _is_filler(message: str) -> bool:
    """Report whether the message is an answer to us, with nothing for support."""
    return _normalised(message) in FILLER_PHRASES


def _is_affirmative(message: str) -> bool:
    """Report whether the learner said, and said only, to go ahead."""
    return _normalised(message) in AFFIRMATIVE_PHRASES


def _is_decline(message: str) -> bool:
    """Report whether the learner said no, plainly and nothing else."""
    return _normalised(message) in DECLINE_PHRASES


def _closes_the_answer(message: str) -> bool:
    """
    Report whether the learner is finished with an answer. A plain no or a
    "nothing" counts only as the whole reply, so "no help" and "got nothing"
    are not read as a thanks.
    """
    # "is that all?" asks for more.
    if "?" in (message or ""):
        return False
    normalised = _normalised(message)
    if normalised in DECLINE_PHRASES | NOTHING_MORE_PHRASES:
        return True
    words = normalised.split()
    if len(words) > SHORT_REPLY_MAX_WORDS or not set(words) <= ANSWER_END_WORDS:
        return False
    padded = f" {normalised} "
    return any(f" {phrase} " in padded for phrase in ANSWER_END_PHRASES)


def _is_unclear_go_ahead(message: str) -> bool:
    """
    Report whether a short reply to the review is one we cannot act on.

    "yes please send it to support asap" adds nothing to the ticket while "yes,
    and the course is 18.01" does, and nothing here can tell them apart - so
    neither is guessed at. A bare "wait" is the same problem from the other
    side: it may be the start of an edit or the start of a cancellation.
    """
    normalised = _normalised(message)
    words = normalised.split()
    if not words or len(words) > SHORT_REPLY_MAX_WORDS:
        return False
    return (
        words[0] in AFFIRMATIVE_OPENERS
        or normalised in NOTHING_MORE_PHRASES
        or normalised in PAUSE_PHRASES
    )


# What a decision model is asked about a reply the phrase lists did not
# recognize: each output type's one field is a pick-one question, and each
# option's description is sent as what that option means. Every option the bot
# acts on is cheap to undo: the model never files, cancels or closes out, since
# filing cannot be taken back and a wrong cancellation or close-out throws away
# what the learner typed. Those stay with the phrase lists and the buttons.
# "finished" is still offered, so a thanks has an option of its own rather than
# leaning toward "wants_a_person".
class ReplyAfterAnAnswer(BaseModel):
    """The assistant just answered the learner's question about their own courses
    or account, and this is the learner's reply.
    """

    reply: (
        Annotated[
            Literal["finished"],
            Field(
                description=(
                    "Thanks the assistant or says they are done, and asks nothing more"
                )
            ),
        ]
        | Annotated[
            Literal["follow_up"],
            Field(
                description=(
                    "Asks something more, or says the answer was wrong or unhelpful"
                )
            ),
        ]
        | Annotated[
            Literal["wants_a_person"],
            Field(description="Asks to reach a person or the support team"),
        ]
    ) = Field(description="What does the reply do?")


class ReplyToTheReview(BaseModel):
    """The learner was shown the support request we are about to send and asked to
    confirm it, and this is their reply.
    """

    reply: (
        Annotated[
            Literal["approves"],
            Field(
                description=(
                    "Only says to go ahead, with nothing support needs to read"
                )
            ),
        ]
        | Annotated[
            Literal["adds_details"],
            Field(description="Adds or corrects details that support should read"),
        ]
        | Annotated[
            Literal["unsure"],
            Field(description="Hesitates, or does not say what they want"),
        ]
    ) = Field(description="What does the reply do?")


def _support_description(prior_messages: list, message: str, *, since: int = 0) -> str:
    """
    Join everything the learner typed about the problem. An address they gave is
    the reply-to, a bare "send" is an answer to us, and a bare "thanks" is them
    finishing, so none of those belong in what support reads. The filler and
    closing sets overlap but neither contains the other, so both are checked.

    The thread's opening message is kept whatever it looks like. Nobody has
    been asked for an address at that point, so "I cannot log in as x@y.com" is
    the problem even though it reads like the answer to that question - and
    dropping it filed an empty ticket. Past a cancellation the learner has
    already been asked and answered, so the exemption does not apply and a
    stray "ok" would otherwise lead the ticket.

    A blank message (an escalate press) keeps its position, so the exemption
    stays on position 0 and is dropped at the join.

    ``since`` is where the current request starts: a cancellation withdraws
    every word before it, so those are not this request's to file.
    """
    prior_messages = prior_messages[since:]
    typed = [
        msg.content
        for position, msg in enumerate(prior_messages)
        if isinstance(msg, HumanMessage)
        # Dropped only where we came back and asked what it meant, so the
        # chatter we could not read stays out while the same words typed
        # anywhere else are still the learner's problem.
        and not any(
            getattr(reply, "content", "").startswith(SUPPORT_SEND_UNCLEAR_OPENING)
            for reply in prior_messages[position + 1 : position + 2]
        )
    ]
    typed.append(message)
    return "\n\n".join(
        text
        for position, text in enumerate(typed)
        if text
        and (
            (position == 0 and since == 0)
            or not (
                _is_bare_reply_to(text)
                or _is_filler(text)
                or _closes_the_answer(text)
                or _is_cancellation(text)
                or _calls_off_a_cancellation(text)
            )
        )
    )


def _cancelled_after(prior_state: dict) -> int:
    """
    Where the current request starts in the thread. Latest wins: each
    cancellation moves the line forward past the one before it.
    """
    return (prior_state.get("cancelled_after") or [0])[-1]


# The name only dresses up the question, so it doesn't get to slow it down.
COURSE_NAME_TIMEOUT = 2


async def _course_name(course_key: str) -> str:
    """
    Return a course run's name from the Open edX course API, or "". Read from
    the same host the page was recognised on, so the key is that host's own.
    """
    base = settings.LEARNER_API_OPENEDX_BASE_URL.rstrip("/")
    try:
        response = await get_async_http_client().get(
            f"{base}/api/courses/v1/courses/{course_key}/",
            timeout=COURSE_NAME_TIMEOUT,
        )
        response.raise_for_status()
        # The question wraps the name in bold and a link, so it can't carry its own.
        name = str(response.json().get("name") or "")
        return name.translate(str.maketrans("", "", "*[]")).strip()
    except Exception as exc:  # noqa: BLE001
        log.info(
            "Course name lookup failed course=%s (%s)", course_key, type(exc).__name__
        )
        return ""


def _is_details_question(message: BaseMessage) -> bool:
    return isinstance(message, AIMessage) and str(message.content).startswith(
        SUPPORT_DETAILS_OPENING
    )


def _details_asked(prior_state: dict) -> bool:
    """
    Report whether this request was already asked for its details. Read from
    the thread, so a cancellation resets it with no state of its own.
    """
    messages = (prior_state.get("messages") or [])[_cancelled_after(prior_state) :]
    return any(_is_details_question(msg) for msg in messages)


def _details_question_and_reply(
    prior_state: dict, message: str = ""
) -> tuple[str, str] | None:
    """
    Return this request's details question and the learner's reply to it, or
    None before one. message is this turn's, not yet in the thread.
    """
    messages = (prior_state.get("messages") or [])[_cancelled_after(prior_state) :]
    if message:
        messages = [*messages, HumanMessage(message)]
    for position, msg in enumerate(messages):
        if _is_details_question(msg):
            reply = messages[position + 1 : position + 2]
            if reply and isinstance(reply[0], HumanMessage):
                return str(msg.content), str(reply[0].content)
            return None
    return None


def _confirmed_course(prior_state: dict, message: str = "") -> str:
    """
    Return the course this request's learner confirmed, or "". Only a bare yes
    confirms: "no, it's 18.01" is the learner's own words, which routing reads.
    """
    asked = _details_question_and_reply(prior_state, message)
    if asked and _is_affirmative(asked[1]):
        return confirmed_course_in(asked[0])
    return ""


def _course_declined(prior_state: dict) -> bool:
    """Report whether the learner said no to the course page we offered."""
    asked = _details_question_and_reply(prior_state)
    return bool(asked and confirmed_course_in(asked[0]) and _is_decline(asked[1]))


def _accumulated(prior_state: dict, extra_state: dict, key: str) -> str:
    """
    Latest non-empty value for a key, across the thread and this request.

    The widget sends the page URL and the email with the opening message, not
    with the turn that files, so both have to come back out of accumulated
    state. Latest wins, because the earliest may be the one being corrected.
    """
    return _latest((prior_state.get(key) or []) + (extra_state.get(key) or []))


def _support_email(prior_state: dict, extra_state: dict, message: str) -> str:
    """
    Decide who the support team should reply to.

    A learner who mistyped their address can only fix it by typing it again.
    One an authenticated session vouched for is not theirs to change: that
    would let the chat name a stranger as the requester.
    """
    # On the opening message an address is part of the problem ("can't log in
    # as x@y.com"), not a reply-to, so it only counts once we have asked. A
    # "thanks" opener asked nothing, so the message after it still opens. A bare
    # address after a cancel is a correction, not a problem.
    prior_messages = prior_state.get("messages") or []
    asked = prior_messages[_cancelled_after(prior_state) :]
    parsed_reply_to = (
        _reply_to_email(message)
        if asked or (prior_messages and _is_bare_reply_to(message))
        else ""
    )
    # The body address is a fallback, not the latest word: a host that resends
    # it every request would otherwise undo a correction on the turn that files.
    known = _accumulated(prior_state, {}, "user_email") or _latest(
        extra_state.get("user_email") or []
    )
    if known and not _is_bare_reply_to(message):
        # Replacing an address we already have takes a message that is nothing
        # but the new one. "The page says contact admin@example.org" describes
        # the problem, and reading it as a correction files against a stranger.
        parsed_reply_to = ""
    return (
        _accumulated(prior_state, extra_state, "verified_email")
        or parsed_reply_to
        or known
    )


def _support_review(
    description: str,
    page_url: str,
    email: str,
    *,
    labels: dict[str, str],
    confirmed_course: str = "",
) -> str:
    """Show the learner the ticket before it exists, in their own words."""
    lines = [SUPPORT_TICKET_REVIEW_HEADER, "", f"**Your message:** {description}"]
    if confirmed_course:
        lines += ["", f"**Course:** {confirmed_course}, confirmed"]
    if page_url:
        lines += ["", f"**Where you were:** {page_url}"]
    lines += ["", f"**Reply to:** {email}"]
    # A blockquote, which the widget draws as a box around the request.
    boxed = "\n".join(
        f"> {line}" if line else ">" for line in "\n".join(lines).splitlines()
    )
    return f"{boxed}\n\n{SUPPORT_TICKET_REVIEW_FOOTER.format(**labels)}"


def _quotes_the_reply_to(message: BaseMessage) -> bool:
    """
    Report whether this is the scripted review, which quotes the reply-to.
    Defensive: no path replays one today.
    """
    return isinstance(message, AIMessage) and str(message.content).startswith(
        f"> {SUPPORT_TICKET_REVIEW_HEADER}"
    )


def _read_the_records(message: ToolMessage) -> bool:
    """
    Report whether a tool reached the records. COULD_NOT_CHECK and langgraph's
    error ToolMessage don't, so a failed lookup isn't a source.
    """
    if message.status == "error":
        return False
    if not isinstance(message.content, str):
        return True
    try:
        payload = json.loads(message.content)
    except ValueError:
        return True
    return not (
        isinstance(payload, dict) and payload.get("error") == tools.COULD_NOT_CHECK
    )


def _the_answer_in(result: dict) -> str:
    """Return this turn's reply, or "" when no tool reached the records."""
    messages = result.get("messages") or []
    if not any(
        isinstance(msg, ToolMessage) and _read_the_records(msg) for msg in messages
    ):
        return ""
    # The last AIMessage, usable or not: walking further back reaches history.
    reply = next(
        (msg for msg in reversed(messages) if isinstance(msg, AIMessage)), None
    )
    # Some models return a list of content blocks.
    if reply is None or not isinstance(reply.content, str):
        return ""
    return reply.content.strip()


def _ticket_subject(description: str) -> str:
    """Build a subject from the learner's own words, no model involved."""
    subject = " ".join((description or "").split())
    if len(subject) > ZENDESK_SUBJECT_MAX_LENGTH:
        subject = f"{subject[: ZENDESK_SUBJECT_MAX_LENGTH - 1].rstrip()}…"
    return subject or "Support request"


class SupportBot(TruncatingChatbot):
    """Service class for the support intake agent"""

    # Set per instance: only a bot with tools has a prompt.
    PROMPT_TEMPLATE = None
    TASK_NAME = "SUPPORT_TASK"
    JOB_ID = "SUPPORT_JOB"
    USE_CASE_NAME = "support"
    DEFAULT_MODEL_SETTING = "AI_DEFAULT_SUPPORT_MODEL"
    STATE_CLASS = SupportAgentState
    ANSWERING_STATE_CLASS = SupportAnsweringState
    # No email or name: these become PostHog event properties.
    TRACE_STATE_KEYS = ("page_url", "course_id", "platform")
    # Answering calls a model, so the deploy check in checks.py covers this bot.
    CALLS_THE_MODEL = True
    SETS_UP_THE_MODEL_EAGERLY = False
    # Set from the labels the widget sends at the start of each turn.
    button_labels = DEFAULT_BUTTON_LABELS

    def __init__(  # noqa: PLR0913
        self,
        user_id: str,
        checkpointer: BaseCheckpointSaver,
        *,
        name: str = "MIT Open Learning Support Chatbot",
        model: str | None = None,
        temperature: float | None = None,
        instructions: str | None = None,
        thread_id: str | None = None,
        user_agent: str = "",
        enable_account_tools: bool = False,
    ):
        # Before super().__init__(), which reads PROMPT_TEMPLATE and builds the
        # tools from enable_account_tools.
        self.enable_account_tools = enable_account_tools
        self.PROMPT_TEMPLATE = "support" if enable_account_tools else None
        super().__init__(
            user_id,
            name=name,
            checkpointer=checkpointer,
            model=model,
            temperature=temperature,
            instructions=instructions,
            thread_id=thread_id,
        )
        # Not graph state: the turn that files is itself a request, so this is
        # the live header rather than something accumulated over the thread.
        self.user_agent = user_agent
        if self.enable_account_tools and self.instructions:
            self.add_account_tools_prompt("support_account_tools")
        self.agent = self.create_agent_graph()
        self._build_answering_agent()

    def _build_answering_agent(self) -> None:
        """Build the graph the answer attempt runs on."""
        # No checkpointer: a failed attempt leaves nothing in the thread.
        self._answering_agent = (
            create_react_agent(
                self.llm,
                tools=self.tools,
                state_schema=self.ANSWERING_STATE_CLASS,
                prompt=self.instructions,
            )
            if self.tools
            else None
        )

    def create_tools(self):
        """
        Whatever tool sets this request enabled - and never a filing tool. The
        ticket is filed deterministically in get_completion: a second,
        model-driven filing path could only disagree with that one.
        """
        bot_tools = []
        if self.enable_account_tools:
            bot_tools.extend(tools.ACCOUNT_TOOLS)
        return bot_tools

    async def get_tool_metadata(self) -> str:
        """Return no metadata: the attempt's tool calls aren't in the thread."""
        return ""

    async def _prior_state(self) -> dict:
        """Return the graph state already accumulated on this thread."""
        state = await self.agent.aget_state(self.config)
        return (state.values if state else None) or {}

    # Enough thread for a follow-up to make sense, without resending a long
    # intake conversation to the model every turn.
    ANSWER_HISTORY_MESSAGES = 10

    # A slow or failed reading falls back to the phrase lists, so it gets one
    # attempt and far less time than a model call the learner is waiting on.
    # ol-llm bounds a decision attempt as a whole, the Entra token fetch included.
    DECISION_TIMEOUT_SECONDS = 3

    @classmethod
    def decision_use_case(cls) -> ol_llm.UseCase | None:
        """
        Return the use case that reads replies, or None when no model is set.

        :returns: the use case.
        :rtype: ol_llm.UseCase | None
        """
        if not settings.AI_SUPPORT_DECISION_MODEL:
            return None
        return ol_llm.UseCase(
            app=APP_NAME,
            name="support-reply-reading",
            profile="request",
            model=settings.AI_SUPPORT_DECISION_MODEL,
            timeout_seconds=cls.DECISION_TIMEOUT_SECONDS,
            max_retries=0,
            policy_reason="the phrase lists read the reply when this call fails",
        )

    async def _read_the_reply(
        self, question: type[ReplyAfterAnAnswer | ReplyToTheReview], message: str
    ) -> str | None:
        """
        Ask the decision model which of the question's options the reply is.

        Only the reply is sent: the question carries the context, so no answer,
        request or record of the learner's leaves the thread. A thread without
        answering (an anonymous learner, or the support-answers flag off) makes
        no model call on any other turn, so it makes none here either.

        :param question: the output type whose ``reply`` field is the question.
        :param message: the learner's reply.
        :returns: the option, or None when no model is set, the thread has no
            answering, the call fails, or the model gives the option less
            probability than AI_SUPPORT_DECISION_MIN_CONFIDENCE.
        :rtype: str | None
        """
        if (
            self._answering_agent is None
            or (use_case := self.decision_use_case()) is None
            or not message.strip()
        ):
            return None
        try:
            result = await ol_llm.complete(
                use_case,
                message,
                output_type=question,
                attribution=self.attribution,
            )
            reply = result.output.reply
            # The option's own probability: each vendor computes `confidence`
            # its own way, and this is the same number from every one.
            probability = result.provider_details["probabilities"]["reply"][reply]
        except Exception as error:  # noqa: BLE001
            # Anything, not only LLMError: a missing endpoint, a failed Entra
            # token, or a response without probabilities, and the turn must
            # still be read. Type only, no exc_info, as for the answer attempt.
            log.warning(
                "Support reply reading failed, using the phrase lists: %s",
                type(error).__name__,
            )
            return None
        if probability < settings.AI_SUPPORT_DECISION_MIN_CONFIDENCE:
            return None
        return reply

    async def _ensure_proxy_user(self) -> None:
        """Provision this learner's model budget."""
        if not self.proxy:
            return
        # Blocking HTTP, kept off the shared sync thread.
        await sync_to_async(self.proxy.create_proxy_user, thread_sensitive=False)(
            self.user_id
        )

    @staticmethod
    def _page_course(page_url: str) -> tuple[str | None, str | None]:
        """
        Return the course run on this page and its platform, or (None, None).
        The tools only read the learner's own records.
        """
        course_id = page_course(page_url)
        return (course_id, tools.MITXONLINE_PLATFORM) if course_id else (None, None)

    async def _run_the_attempt(
        self,
        message: str,
        history: list,
        course_id: str | None,
        platform: str | None,
        extra_state: dict | None,
    ) -> str:
        """Provision, trace and run one attempt, all inside the caller's timeout."""
        await self._ensure_proxy_user()
        properties = self.get_trace_properties(
            {
                **(extra_state or {}),
                "course_id": [course_id],
                "platform": [platform],
            }
        )
        with ol_llm.traced_chat(
            self.use_case,
            message,
            attribution=self.attribution,
            metadata=properties,
            graph=self._answering_agent.get_graph(xray=True)
            if ol_llm.tracing.enabled()
            else None,
        ) as chat:
            callbacks = [*await self.set_callbacks(properties), *chat.callbacks]
            result = await self._answering_agent.ainvoke(
                {
                    "messages": [*history, HumanMessage(message)],
                    "course_id": [course_id],
                    "platform": [platform],
                },
                config={"callbacks": callbacks},
            )
            answer = _the_answer_in(result)
            if answer:
                chat.record(answer)
        # After the trace closes: if closing it raises, _try_to_answer hands the
        # turn to the intake script, whose reply must not carry this trace.
        # AsyncDjangoSaver keeps it with the checkpoint of the answer.
        if answer:
            self.config["configurable"][TRACE_METADATA_KEY] = stored_trace(chat.trace)
        return answer

    async def _try_to_answer(
        self, message: str, prior_state: dict, extra_state: dict | None = None
    ) -> str:
        """
        Try to answer from the learner's own records. Return the answer, or ""
        to hand the turn to the intake script.
        """
        history = [
            msg
            # From the cancellation on: cancelled words are withdrawn.
            for msg in (prior_state.get("messages") or [])[
                _cancelled_after(prior_state) :
            ]
            if isinstance(msg, (HumanMessage, AIMessage))
            and msg.content
            and not _quotes_the_reply_to(msg)
        ][-self.ANSWER_HISTORY_MESSAGES :]
        # This turn's page: prior_state still holds last turn's.
        course_id, platform = self._page_course(
            ((extra_state or {}).get("page_url") or [""])[-1]
        )
        try:
            return await asyncio.wait_for(
                self._run_the_attempt(
                    message, history, course_id, platform, extra_state
                ),
                timeout=settings.AI_SUPPORT_ANSWER_TIMEOUT,
            )
        except Exception as error:  # noqa: BLE001
            # Type only, no exc_info: these frames hold the learner's session
            # cookies and records, and Sentry would capture their locals.
            log.warning("Support answer attempt failed: %s", type(error).__name__)
            return ""

    async def _reply_without_the_model(  # noqa: PLR0913
        self,
        message: str,
        reply: str,
        extra_state: dict,
        *,
        awaiting_send: bool,
        filed: bool,
        user_email: str = "",
    ) -> AsyncGenerator[str, None]:
        """
        Yield a reply the model had no part in, and leave the same trace behind
        as a normal turn: the exchange written to the thread, and the metadata
        comment the caller reads the thread_id out of.

        The write comes first because yielding hands control to the consumer,
        and a learner whose connection has gone closes this generator there.
        Writing afterwards loses whatever the turn just learned - including
        that a ticket may already exist - and the retry that follows is what
        files the second one.
        """
        # as_node is required: with no checkpoint to infer from, or more than one
        # candidate, LangGraph refuses the write as ambiguous.
        await self.agent.aupdate_state(
            self.config,
            {"messages": [HumanMessage(message), AIMessage(reply)], **extra_state},
            as_node="agent",
        )
        yield reply
        metadata = await self.get_metadata(
            extra={
                "awaiting_send": awaiting_send,
                "filed": filed,
                # Omitted when empty so ordinary turns are unchanged.
                **({"user_email": user_email} if user_email else {}),
            }
        )
        yield f"\n\n<!-- {metadata} -->\n\n"

    async def _send_to_zendesk(self, *, session, ticket: dict) -> tuple[str, dict]:
        """Call Zendesk and return the reply that reports how it went."""
        result = await file_support_ticket(
            subject=_ticket_subject(ticket["description"]),
            # Zendesk de-duplicates on this, which is the only thing that can
            # tell a retry after a lost response from a second request.
            thread_id=self.thread_id,
            **ticket,
        )
        if result.get("reference") is None:
            if result.get("uncertain"):
                # A ticket may exist that we never learned the id of, so the
                # thread stops here rather than risk filing a second one.
                return SUPPORT_TICKET_MAYBE_FILED.format(
                    at_support_email=support_email_phrase()
                ), {
                    "awaiting_send": [False],
                    "filing_uncertain": [True],
                }
            if result.get("reason") == TICKET_BAD_EMAIL:
                # The request is fine, the address is not, so collection
                # resumes and the next message is read as the new reply-to.
                return SUPPORT_TICKET_BAD_EMAIL, {"awaiting_send": [False]}
            if result.get("reason") == TICKET_REJECTED:
                # Zendesk will answer the same way every time, so offering a
                # retry only walks the learner around the same loop.
                return SUPPORT_TICKET_REJECTED.format(
                    at_support_email=support_email_phrase()
                ), {
                    "awaiting_send": [False],
                    "filing_blocked": [True],
                }
            # awaiting_send stays set, so the learner's next message retries
            # rather than starting the review over.
            return SUPPORT_TICKET_FAILED.format(
                **self.button_labels, at_support_email=support_email_phrase()
            ), {}
        reply = SUPPORT_TICKET_FILED.format(
            reference=result["reference"], email=ticket["email"]
        )
        if session:
            session.support_ticket_reference = str(result["reference"])
            session.support_ticket_email = ticket["email"]
            try:
                await session.asave(
                    update_fields=["support_ticket_reference", "support_ticket_email"]
                )
            except Exception:
                # Zendesk already has the ticket, so raising here only buys a
                # retry that files a second one. The row is the usual way a
                # later turn learns not to send again, and it never got written,
                # so the flag below has to do that job instead.
                log.exception(
                    "Filed support ticket %s but could not record it on thread %s",
                    result["reference"],
                    self.thread_id,
                )
                return reply, {"awaiting_send": [False], "filing_uncertain": [True]}
        return reply, {"awaiting_send": [False]}

    async def _file_the_ticket(self, *, session, ticket: dict) -> tuple[str, dict]:
        """File one ticket per thread, however many turns ask at once."""
        cache = get_django_cache()
        lock_key = f"{SUPPORT_FILING_LOCK_PREFIX}{self.thread_id}"
        # A token rather than a flag, so a worker stalled past the TTL is less
        # likely to delete the lock a successor now holds. Read-then-delete is
        # not atomic, so this narrows that window without closing it: what
        # actually stops a second ticket is the already-filed check below and
        # Zendesk's Idempotency-Key.
        token = uuid4().hex
        if not await cache.aadd(lock_key, value=token, timeout=_filing_lock_ttl()):
            return SUPPORT_TICKET_SENDING, {}
        try:
            if session:
                # The already-filed check ran before this turn did its work, so
                # an overlapping turn may have filed since.
                await session.arefresh_from_db(
                    fields=["support_ticket_reference", "support_ticket_email"]
                )
                if session.support_ticket_reference:
                    return SUPPORT_TICKET_ALREADY_FILED.format(
                        reference=session.support_ticket_reference,
                        email=session.support_ticket_email,
                    ), {}
            return await self._send_to_zendesk(session=session, ticket=ticket)
        finally:
            if await cache.aget(lock_key) == token:
                await cache.adelete(lock_key)

    async def _collect_the_request(
        self, message: str, *, extra_state: dict, prior_state: dict
    ) -> tuple[str, dict]:
        """
        Ask for what is still missing, then show the request back.

        The intake conversation is scripted, not model-driven: it is a fixed
        form (collect the problem and a reply-to, show it back, file), so a
        model only adds a dependency and a way for every intake to fail.
        """
        prior_messages = prior_state.get("messages") or []
        # Moving cancelled_after past this exchange keeps it out of the request.
        if not prior_messages and (_is_filler(message) or _closes_the_answer(message)):
            return SUPPORT_FILLER_OPENER, {"cancelled_after": [2]}
        # The details question comes after a review could have been shown, so a
        # cancel typed in reply drops the request as one typed at the review.
        if (
            prior_messages
            and _is_details_question(prior_messages[-1])
            and _is_cancellation(message)
        ):
            return SUPPORT_TICKET_CANCELLED, {
                "cancelled_after": [len(prior_messages) + 2],
            }
        email = _support_email(prior_state, extra_state, message)
        if not email:
            # Only this request's turns count: a "thanks" opener asked nothing.
            asked = prior_messages[_cancelled_after(prior_state) :]
            return (SUPPORT_ASK_EMAIL_AGAIN if asked else SUPPORT_ASK_EMAIL), {}
        description = _support_description(
            prior_messages, message, since=_cancelled_after(prior_state)
        )
        # Nothing to review yet. A cancel or close-out ends it; anything else asks.
        # The opening message is reviewed straight away: filing still waits on a
        # Send press, which can only come on a later turn.
        if not description:
            if prior_messages and (
                _is_cancellation(message)
                or _closes_the_answer(message)
                or _calls_off_a_cancellation(message)
            ):
                return SUPPORT_NOTHING_TO_SEND, {
                    "cancelled_after": [len(prior_messages) + 2],
                }
            return SUPPORT_ASK_PROBLEM, {"user_email": [email]}
        question = await self._maybe_ask_for_details(
            description,
            prior_state=prior_state,
            extra_state=extra_state,
            email=email,
        )
        return question or (
            _support_review(
                description,
                _accumulated(prior_state, extra_state, "page_url"),
                email,
                labels=self.button_labels,
                confirmed_course=_confirmed_course(prior_state, message),
            ),
            # An address parsed out of this turn reaches state no other way,
            # and the turn that files has to still know it.
            {"user_email": [email], "awaiting_send": [True]},
        )

    async def _maybe_ask_for_details(
        self,
        description: str,
        *,
        prior_state: dict,
        extra_state: dict,
        email: str,
    ) -> tuple[str, dict] | None:
        """
        Ask once for what this request's type is missing, in place of the
        review. None shows the review: already asked, or nothing worth asking.
        """
        if _details_asked(prior_state):
            return None
        reading = await read_details(
            description,
            name=_accumulated(prior_state, extra_state, "user_name"),
            username=_accumulated(prior_state, extra_state, "user_username"),
            thread_id=self.thread_id,
        )
        if reading is None:
            return None
        page_url = _accumulated(prior_state, extra_state, "page_url")
        page = page_course(page_url)
        name = await _course_name(page) if page and "course" in reading.missing else ""
        question = details_question(reading, page, name, course_home_url(page_url))
        if question is None:
            return None
        log.info(
            "Ticket details asked thread=%s missing=%s",
            self.thread_id,
            ",".join(reading.missing),
        )
        # Not awaiting_send: a "yes" to the question must show the review, not
        # file it.
        return question, {"user_email": [email], "awaiting_send": [False]}

    async def _send_edit_or_cancel(
        self, message: str, *, extra_state: dict, prior_state: dict, session, button
    ) -> tuple[str, dict]:
        """Act on what the learner said about the request they were shown."""
        prior_messages = prior_state.get("messages") or []
        # The question on screen here is whether to send, so a plain "no"
        # answers it. Cancelling costs a turn to undo; filing cannot be undone.
        # A typed label counts like a press, but a press's own words ("Send
        # request") must not match the other button's label.
        if (
            button == "cancel"
            or _is_cancellation(message)
            or _is_decline(message)
            or (button is None and same_label(message, self.button_labels["cancel"]))
        ):
            return SUPPORT_TICKET_CANCELLED, {
                "awaiting_send": [False],
                # This turn's own exchange is written alongside this update, so
                # the next request starts past both of those too.
                "cancelled_after": [len(prior_messages) + 2],
            }

        email = _support_email(prior_state, extra_state, message)
        page_url = _accumulated(prior_state, extra_state, "page_url")
        since = _cancelled_after(prior_state)

        # confirm is the widget's Send button; the phrases are for learners who
        # type instead. Anything else is an edit to the request, so it is shown
        # back rather than sent - the learner has not read this version yet.
        if not (
            button == "send"
            or _is_affirmative(message)
            or (button is None and same_label(message, self.button_labels["send"]))
        ):
            # A go-ahead that carries details is an edit: showing it back costs
            # a turn, where asking again leaves the details out of the review.
            if (
                _is_unclear_go_ahead(message)
                and await self._read_the_reply(ReplyToTheReview, message)
                != "adds_details"
            ):
                return SUPPORT_SEND_UNCLEAR.format(**self.button_labels), {
                    "awaiting_send": [True]
                }
            description = _support_description(prior_messages, message, since=since)
            question = await self._maybe_ask_for_details(
                description,
                prior_state=prior_state,
                extra_state=extra_state,
                email=email,
            )
            if question:
                return question
            return _support_review(
                description,
                page_url,
                email,
                labels=self.button_labels,
                confirmed_course=_confirmed_course(prior_state),
            ), {"user_email": [email], "awaiting_send": [True]}

        reply, filing_updates = await self._file_the_ticket(
            session=session,
            ticket={
                # What files is what the learner reviewed. This turn only
                # approved it, so it stays out of the ticket whether they typed
                # "send" or pressed a button that carried some words along.
                "description": _support_description(prior_messages, "", since=since),
                "page_url": page_url,
                "email": email,
                "name": _accumulated(prior_state, extra_state, "user_name"),
                "username": _accumulated(prior_state, extra_state, "user_username"),
                "user_agent": self.user_agent,
                # Only this request's session can vouch for the address. Reading
                # the thread's accumulated verifications would let any later turn
                # inherit a sign-in it never presented.
                "email_verified": bool(email)
                and email in (extra_state.get("verified_email") or []),
                # As shown in the review, not the page sent with this turn.
                "confirmed_course": _confirmed_course(prior_state),
                "details_asked": _details_asked(prior_state),
                "course_declined": _course_declined(prior_state),
            },
        )
        # A retry after a Zendesk failure reads the address back out of state,
        # so a correction made on this turn has to land there.
        return reply, {"user_email": [email], **filing_updates}

    async def _answer_or_collect(
        self, message: str, *, extra_state: dict, prior_state: dict, escalated: bool
    ) -> tuple[str, dict]:
        """
        Try to answer the learner's question; take their request in when we
        can't, or when they have asked for a person.
        """
        handed_off = escalated or (prior_state.get("handed_off") or [False])[-1]
        answered_before = (prior_state.get("answered") or [False])[-1]
        # Close-outs and cancels move cancelled_after past the thread, which
        # reopens answering.
        intake_started = not answered_before and len(
            prior_state.get("messages") or []
        ) > _cancelled_after(prior_state)
        # A "yes" or "send" after an answer asks to pass it on.
        took_up_the_offer = answered_before and _is_affirmative(message)
        reads_the_reply = answered_before and not handed_off and not took_up_the_offer
        # Not gated on _answering_agent, so a flag turned off mid-thread still
        # closes out.
        if reads_the_reply and _closes_the_answer(message):
            return SUPPORT_ANSWER_CLOSED, {
                "answered": [False],
                "cancelled_after": [len(prior_state.get("messages") or []) + 2],
            }
        # Only the phrase lists close out: closing moves cancelled_after past the
        # question, so a misread "nothing helped, I'm done" would leave it out of
        # a request filed next. A "finished" reading gets another answer attempt.
        reading = (
            await self._read_the_reply(ReplyAfterAnAnswer, message)
            if reads_the_reply
            else None
        )
        # Asked for in words: this turn starts the intake, with the learner's
        # words in it. Unlike the escalate button it sets no handed_off, so a
        # misreading costs a Cancel, after which answering reopens.
        if (
            self._answering_agent
            and not handed_off
            and reading != "wants_a_person"
            and not intake_started
            and not took_up_the_offer
        ):
            answer = await self._try_to_answer(message, prior_state, extra_state)
            if answer:
                return answer, {"answered": [True]}

        reply, updates = await self._collect_the_request(
            message,
            extra_state=extra_state,
            prior_state=prior_state,
        )
        if answered_before:
            updates = {**updates, "answered": [False]}
        return reply, updates

    async def get_completion(
        self,
        message: str,
        *,
        extra_state: dict[str, Any] | None = None,
        **kwargs,  # noqa: ARG002
    ) -> AsyncGenerator[str, None]:
        """
        Show the learner what will be sent, then file it on the turn after.
        Both steps happen in code: a model asked to call a tool does it only
        when it feels like it, and a learner who was told their request was
        sent has no way to tell that nothing was filed.
        """
        extra_state = dict(extra_state or {})
        # Only a model's answer has a trace (_run_the_attempt sets it); a scripted
        # reply keeps none, not an earlier answer's.
        self.config["configurable"][TRACE_METADATA_KEY] = None
        # Popped, not stored: it is this turn's Send button, and a checkpointed
        # one would approve every turn after it.
        confirmed = any(extra_state.pop("confirm", None) or [])
        cancelled = any(extra_state.pop("cancel", None) or [])
        # Same reason: this turn's "contact the support team" button. What
        # sticks for the thread is handed_off, merged in below.
        escalated = any(extra_state.pop("escalate", None) or [])
        # The labels this turn's widget shows. Not the admin's: a tab loaded
        # before an edit, or a widget from before labels were sent, shows others.
        self.button_labels = {
            "send": request_label((extra_state.pop("send_label", None) or [""])[-1])
            or SUPPORT_WIDGET_SEND_DEFAULT,
            "cancel": request_label((extra_state.pop("cancel_label", None) or [""])[-1])
            or SUPPORT_WIDGET_CANCEL_DEFAULT,
        }
        if escalated:
            # The press carries the button's label, not the learner's words.
            message = ""
        session = await UserChatSession.objects.filter(
            thread_id=self.thread_id
        ).afirst()
        prior_state = await self._prior_state()
        # A host may resend the body's address on every turn. Once the thread
        # has one, storing the resent copy would undo the learner's correction
        # on any turn that doesn't store an address of its own.
        if _accumulated(prior_state, {}, "user_email"):
            extra_state.pop("user_email", None)

        if session and session.support_ticket_reference:
            reply, updates = (
                SUPPORT_TICKET_ALREADY_FILED.format(
                    reference=session.support_ticket_reference,
                    email=session.support_ticket_email,
                ),
                {},
            )
        # Zendesk may hold a ticket from a call it never answered, so nothing
        # on this thread files again - there is no way to tell from here.
        elif (prior_state.get("filing_uncertain") or [False])[-1]:
            reply = SUPPORT_TICKET_MAYBE_FILED.format(
                at_support_email=support_email_phrase()
            )
            updates = {}
        # Zendesk turned this thread's request down on its merits, so the same
        # words sent again get the same answer.
        elif (prior_state.get("filing_blocked") or [False])[-1]:
            reply = SUPPORT_TICKET_REJECTED.format(
                at_support_email=support_email_phrase()
            )
            updates = {}
        # Latest wins, not any(): a cancellation appends False, and reading the
        # whole list would let the send the learner called off come back.
        elif (prior_state.get("awaiting_send") or [False])[-1]:
            reply, updates = await self._send_edit_or_cancel(
                message,
                extra_state=extra_state,
                prior_state=prior_state,
                session=session,
                # Cancel first: filing cannot be undone.
                button="cancel" if cancelled else "send" if confirmed else None,
            )
            if confirmed or same_label(message, self.button_labels["send"]):
                # Blanked after the decision, so a cancel still wins, but before
                # it is stored: a retry would file the button's label, pressed
                # or typed.
                message = ""
        else:
            reply, updates = await self._answer_or_collect(
                message,
                extra_state=extra_state,
                prior_state=prior_state,
                escalated=escalated,
            )

        if escalated:
            # Counts whichever branch ran.
            updates = {**updates, "handed_off": [True]}

        # Tells the widget to show Send and Cancel. Last element, not _latest():
        # that skips False, so a cancelled review would still report True. Off
        # while another turn sends or once a ticket exists: a Cancel there would
        # tell the learner nothing was sent.
        awaiting_send = (
            reply != SUPPORT_TICKET_SENDING
            and not (session and session.support_ticket_reference)
            and (
                updates.get("awaiting_send")
                or prior_state.get("awaiting_send")
                or [False]
            )[-1]
        )
        # Tells the widget to start a new thread with the next message. This one
        # files nothing more once Zendesk returned a reference, may hold a ticket
        # it never confirmed, or turned the request down.
        filed = bool(session and session.support_ticket_reference) or any(
            (updates.get(key) or prior_state.get(key) or [False])[-1]
            for key in ("filing_uncertain", "filing_blocked")
        )
        async for chunk in self._reply_without_the_model(
            message,
            reply,
            {**extra_state, **updates},
            awaiting_send=awaiting_send,
            filed=filed,
            # The widget opens the next thread with this as user_email, so a
            # learner with no session isn't asked for it again. Only once a
            # ticket exists: a rejected request may have been rejected for it.
            user_email=session.support_ticket_email
            if session and session.support_ticket_reference
            else "",
        ):
            yield chunk


class MemoryAnswerMissingError(ValueError):
    """The model answered without calling the tool it was made to call."""


class LearnerMemoryBot(BaseChatbot):
    """
    One structured model call that maintains a learner's notes (ai_chatbots.memory).

    Not a chat: no graph, no checkpoint, no tools. It is a bot so the call gets
    the same model setup as every other: the use case's timeout and retries, the
    catalog check at deploy and an ol-llm trace in the learner's thread.
    """

    PROMPT_TEMPLATE = None
    TASK_NAME = "LEARNER_MEMORY_TASK"
    JOB_ID = "LEARNER_MEMORY_JOB"

    def __init__(self, user_id: str, *, thread_id: str):
        super().__init__(user_id, checkpointer=None, thread_id=thread_id)

    async def get_tool_metadata(self) -> str:
        """There are no tools."""
        return ""

    async def ask(self, output_type: type[BaseModel], instructions: str, prompt: str):
        """
        Return the model's answer to prompt as an output_type.

        The model is made to call one tool whose arguments are the answer.
        ol-llm's policy wrapper refuses with_structured_output, which would
        replace ChatLiteLLM's own, but binds tools.
        """
        llm = self.llm.bind_tools(
            [output_type], tool_choice=output_type.__name__
        ) | PydanticToolsParser(tools=[output_type], first_tool_only=True)
        with ol_llm.traced_chat(
            self.use_case, prompt, attribution=self.attribution
        ) as chat:
            answer = await llm.ainvoke(
                [SystemMessage(instructions), HumanMessage(prompt)],
                config={"callbacks": [*chat.callbacks]},
            )
            if answer is None:
                # tool_choice forces the call, but a model can still answer in text.
                msg = f"{self.USE_CASE_NAME} returned no {output_type.__name__}"
                raise MemoryAnswerMissingError(msg)
            chat.record(answer.model_dump_json())
        return answer


class MemoryGateBot(LearnerMemoryBot):
    """Whether a turn has anything worth remembering."""

    USE_CASE_NAME = "memory-gate"
    DEFAULT_MODEL_SETTING = "AI_MEMORY_GATE_MODEL"


class MemoryExtractionBot(LearnerMemoryBot):
    """The learner's notes, rewritten with what a turn added."""

    USE_CASE_NAME = "memory-extraction"
    DEFAULT_MODEL_SETTING = "AI_MEMORY_EXTRACTION_MODEL"
