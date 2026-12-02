"""Tests for the AskTIM learn-ai engine.

Run: cd ol_integration/asktim_engine && uv run --with langchain-core --with pytest pytest -q
"""

import asyncio
import json

import pytest
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, SystemMessage

from asktim_engine import message_tutor
from asktim_engine.answer_stream import StudentAnswerExtractor, parse_envelope
from asktim_engine.engine import FALLBACK_ANSWER, REASONING_KEY
from asktim_engine.prompt import (
    SOLUTION_CONTEXT_LABEL,
    build_system_prompt,
    format_class_material,
)

CANVAS_PROBLEM_SET = {
    "problem_set_files": [
        {"file_name": "exercise_1.txt", "content": "Solve y' = 2y.", "file_extension": ".txt"}
    ],
    "solution_set_files": [
        {"file_name": "exercise_solution_1.txt", "content": "y = Ce^{2x}", "file_extension": ".txt"}
    ],
}


class FakeLLM:
    """Records the prompt and streams *reply* in pieces of *size* characters."""

    def __init__(self, reply: str, size: int = 3):
        self.reply, self.size, self.prompts = reply, size, []

    async def astream(self, prompt):
        self.prompts.append(prompt)
        for i in range(0, len(self.reply), self.size):
            yield AIMessageChunk(content=self.reply[i : i + self.size])


def run(llm, chat_history, *, variant="canvas", problem_set=CANVAS_PROBLEM_SET, **kw):
    stream, intents, assessments = message_tutor(
        "", problem_set, llm, chat_history[-1:], chat_history, ["a"], [["x"]],
        tools=[], variant=variant, **kw,
    )

    async def collect():
        return [item async for item in stream]

    return asyncio.run(collect()), intents, assessments


def streamed_text(items):
    return "".join(p[0].content for mode, p in items if mode == "messages")


def envelope(reasoning, answer):
    return json.dumps({"pedagogical-reasoning": reasoning, "Student-facing-answer": answer})


def test_json_reply_streams_only_the_answer():
    reply = envelope("SECRET plan: ask about separation", "What do you notice about \\(y'\\)?\nTry it.")
    items, intents, assessments = run(FakeLLM(reply), [HumanMessage(content="help")])

    text = streamed_text(items)
    assert text == "What do you notice about \\(y'\\)?\nTry it."
    assert "SECRET" not in text
    mode, values = items[-1]
    assert mode == "values"
    final = values["messages"][-1]
    assert isinstance(final, AIMessage)
    assert final.content == text
    assert final.additional_kwargs[REASONING_KEY] == "SECRET plan: ask about separation"
    # learn-ai filters system messages out of this list and stores the rest.
    assert not any(isinstance(m, SystemMessage) for m in values["messages"])
    assert intents == [["x"], []]
    assert assessments == ["a"]


def test_plain_text_reply_passes_through():
    items, _, _ = run(FakeLLM("Local-dev stub reply.\n\n- one\n- two"), [HumanMessage(content="hi")])
    assert streamed_text(items) == "Local-dev stub reply.\n\n- one\n- two"
    assert REASONING_KEY not in items[-1][1]["messages"][-1].additional_kwargs


def test_broken_json_falls_back_without_leaking_reasoning():
    items, _, _ = run(FakeLLM('{"pedagogical-reasoning": "SECRET'), [HumanMessage(content="hi")])
    assert streamed_text(items) == FALLBACK_ANSWER


def test_earlier_turns_are_sent_back_as_envelopes():
    history = [
        HumanMessage(content="hi"),
        AIMessage(content="What have you tried?", additional_kwargs={REASONING_KEY: "probe first"}),
        HumanMessage(content="nothing yet"),
    ]
    llm = FakeLLM(envelope("r", "ok"))
    run(llm, history)
    prompt = llm.prompts[0]
    assert isinstance(prompt[0], SystemMessage)
    sent = json.loads(prompt[2].content)
    assert sent == {"pedagogical-reasoning": "probe first", "Student-facing-answer": "What have you tried?"}
    assert prompt[3].content == "nothing yet"


def test_canvas_prompt_has_exercise_solution_and_class_material():
    hits = [{"content_title": "Lecture 3: Separable equations", "chunk_content": "Separate variables."}]
    prompt = build_system_prompt("", CANVAS_PROBLEM_SET, "canvas", hits)
    assignment = prompt.split("<Assignment>")[1].split("</Assignment>")[0]
    assert "About yourself:" in assignment
    assert "Exercise:\n[exercise_1.txt]\nSolve y' = 2y." in assignment
    assert SOLUTION_CONTEXT_LABEL + "[exercise_solution_1.txt]\ny = Ce^{2x}" in assignment
    assert "trolley" not in assignment  # tutor_10's sample assignment is replaced
    assert prompt.endswith(
        "Relevant course material:\n\n[Lecture 3: Separable equations]\nSeparate variables."
    )


def test_wrong_shaped_class_material_hit_is_skipped():
    hits = [{"text": "x"}]
    assert format_class_material(hits) == ""
    prompt = build_system_prompt("", CANVAS_PROBLEM_SET, "canvas", hits)
    assert "Relevant course material:" not in prompt


def test_edx_prompt_uses_problem_xml():
    prompt = build_system_prompt("<problem>P1</problem>", "<problem>P1</problem><problem>P2</problem>", "edx")
    assert "Exercise:\n<problem>P1</problem>" in prompt
    assert "The rest of this problem set:" in prompt


@pytest.mark.parametrize("size", [1, 2, 4, 50])
def test_currency_dollars_are_escaped_for_their_markdown(size):
    answer = "It costs $500 now and $200 later; profit is \\(R - C\\)."
    items, _, _ = run(FakeLLM(envelope("r", answer), size=size), [HumanMessage(content="hi")])
    shown = "It costs \\$500 now and \\$200 later; profit is \\(R - C\\)."
    assert streamed_text(items) == shown
    assert items[-1][1]["messages"][-1].content == shown


def test_already_escaped_dollar_split_across_chunks_is_not_doubled():
    from asktim_engine.engine import DollarEscaper

    escaper = DollarEscaper()
    assert escaper.feed("pay \\") + escaper.feed("$5 or $6") == "pay \\$5 or \\$6"


def test_history_sent_to_model_has_plain_dollars():
    history = [
        HumanMessage(content="hi"),
        AIMessage(content="That is \\$500.", additional_kwargs={REASONING_KEY: "r"}),
        HumanMessage(content="ok"),
    ]
    llm = FakeLLM(envelope("r", "ok"))
    run(llm, history)
    assert json.loads(llm.prompts[0][2].content)["Student-facing-answer"] == "That is $500."


@pytest.mark.parametrize("size", [1, 2, 5])
def test_extractor_handles_escapes_across_chunk_boundaries(size):
    raw = envelope("r", 'Line one\nSay "hi" \\(\\frac{a}{b}\\) caf\u00e9')
    ex = StudentAnswerExtractor()
    out = "".join(ex.feed(raw[i : i + size]) for i in range(0, len(raw), size))
    assert out == 'Line one\nSay "hi" \\(\\frac{a}{b}\\) café'


def test_parse_envelope_repairs_single_backslash_latex():
    raw = '{"pedagogical-reasoning": "r", "Student-facing-answer": "Use \\( x \\)"}'.replace("\\\\", "\\")
    assert parse_envelope(raw) == ("r", "Use \\( x \\)")
