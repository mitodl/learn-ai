"""AskTIM as a drop-in for open_learning_ai_tutor.message_tutor.

learn-ai's TutorBot.get_completion calls ``message_tutor(problem, problem_set,
llm, new_messages, chat_history, assessment_history, intent_history, tools=...,
variant=...)`` and expects ``(stream, new_intent_history, new_assessment_history)``
where ``stream`` is an async generator of LangGraph-style ``(mode, payload)``
pairs: ``("messages", (chunk, metadata))`` for each streamed piece of the reply,
then ``("values", {"messages": [...]})`` with the full new history.

Differences from the old engine:
- One model call per turn (tutor_10), not an assessment call plus a reply call;
  the intent/assessment histories are passed through (an empty intent list per
  turn keeps them the same length as the chat).
- No tools (the old engine offered a Python REPL).
- Uses whatever chat model learn-ai passes in, so model choice, billing and
  tracing stay learn-ai's.
- Takes this turn's class material (MIT Learn content-file search hits) as
  ``class_material``; learn-ai runs the search.

History: a tutor turn is stored with the visible answer as its content (that is
what learn-ai shows when a chat is reopened) and the hidden reasoning under
``additional_kwargs["asktim_reasoning"]``. When the prompt is rebuilt, earlier
turns are turned back into the two-field JSON tutor_10 writes, so the model
keeps answering in that format.

Assumes (learn-ai's current call shape):
- ``new_messages`` is already the last item of ``chat_history``. This engine
  reads the new turn from ``chat_history`` and ignores the ``new_messages``
  argument; if learn-ai ever stops appending the new turn before calling,
  the student's latest message is silently dropped.
- ``variant`` selects how ``problem_set`` is read. ``"edx"`` (the default,
  matching the stock signature) expects problem XML; a Canvas problem-set dict
  must be passed with ``variant="canvas"`` or its exercise/solution files are
  not found.
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator

from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, SystemMessage

from asktim_engine.answer_stream import StudentAnswerExtractor, parse_envelope
from asktim_engine.prompt import build_system_prompt

log = logging.getLogger(__name__)

REASONING_KEY = "asktim_reasoning"
FALLBACK_ANSWER = (
    "Sorry, I had trouble putting that reply together. Could you send your "
    "last message again?"
)


def _text(content) -> str:
    """Text of a message/chunk content (a string, or a list of content blocks)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            b.get("text", "") if isinstance(b, dict) else str(b) for b in content
        )
    return ""


def _as_envelope(message: BaseMessage) -> BaseMessage:
    """Earlier tutor turn -> the JSON reply tutor_10 produced, for the prompt."""
    if not isinstance(message, AIMessage):
        return message
    reasoning = (message.additional_kwargs or {}).get(REASONING_KEY)
    answer = unescape_dollars(_text(message.content))
    if reasoning is None:
        return AIMessage(content=answer)
    envelope = json.dumps(
        {"pedagogical-reasoning": reasoning, "Student-facing-answer": answer},
        ensure_ascii=False,
    )
    return AIMessage(content=envelope)


class DollarEscaper:
    """Turn "$" into "\\$" in streamed text, for Open Learning's chat UI.

    Their renderer (smoot-design AiChat Markdown, remark-math) reads any $...$
    pair as math, so "$500 ... $200" loses both dollar signs and turns the text
    between them into math. tutor_10 writes math only as \\(...\\) / \\[...\\]
    and uses $ for currency, so every unescaped $ is literal. A $ already
    preceded by a backslash is left alone; the last character of the previous
    piece is remembered so a backslash split from its $ across chunks counts.
    """

    def __init__(self) -> None:
        self._prev = ""

    def feed(self, text: str) -> str:
        out = []
        for ch in text:
            out.append("\\$" if ch == "$" and self._prev != "\\" else ch)
            self._prev = ch
        return "".join(out)


def escape_dollars(text: str) -> str:
    return DollarEscaper().feed(text)


def unescape_dollars(text: str) -> str:
    """Stored answers carry escaped dollars; the model sees what it wrote."""
    return text.replace("\\$", "$")


async def _stream_reply(
    llm, prompt: list[BaseMessage], chat_history: list[BaseMessage]
) -> AsyncIterator[tuple]:
    extractor = StudentAnswerExtractor()
    escaper = DollarEscaper()
    streamed: list[str] = []
    async for chunk in llm.astream(prompt):
        visible = extractor.feed(_text(getattr(chunk, "content", "")))
        if visible:
            streamed.append(visible)
            yield ("messages", (AIMessageChunk(content=escaper.feed(visible)), {}))

    raw = extractor.buffer
    reasoning, answer = parse_envelope(raw)
    if answer is None:
        if extractor.found_answer and streamed:
            answer = "".join(streamed)  # JSON broke after the answer streamed
        elif raw.strip() and not extractor.found_answer and "{" not in raw:
            answer = raw.strip()  # plain-text reply (e.g. the local-dev stub model)
        else:
            log.warning("AskTIM reply was not a usable envelope (chars=%d)", len(raw))
            answer = FALLBACK_ANSWER
    shown = escape_dollars(answer)
    if not streamed:
        yield ("messages", (AIMessageChunk(content=shown), {}))

    # Stored as shown, since learn-ai re-renders stored turns when a chat reopens.
    kwargs = {REASONING_KEY: reasoning} if reasoning is not None else {}
    reply = AIMessage(content=shown, additional_kwargs=kwargs)
    yield ("values", {"messages": [*chat_history, reply]})


def message_tutor(  # noqa: PLR0913
    problem: str,
    problem_set,
    client,
    new_messages: list,  # noqa: ARG001  (already the last item of chat_history)
    chat_history: list,
    assessment_history: list,
    intent_history: list,
    tools=None,  # noqa: ARG001
    variant: str = "edx",
    *,
    class_material: list[dict] | None = None,
):
    """Same call and return shape as open_learning_ai_tutor.message_tutor."""
    system = SystemMessage(
        content=build_system_prompt(problem, problem_set, variant, class_material)
    )
    prompt = [system, *(_as_envelope(m) for m in chat_history)]
    return (
        _stream_reply(client, prompt, chat_history),
        [*intent_history, []],
        list(assessment_history),
    )
