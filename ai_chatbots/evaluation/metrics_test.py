"""Tests for the judge and the judged metrics."""

import pytest
from ol_llm import LLMUnavailable
from ol_llm.evaluation import LLM_ERROR_FIELD, Metric, Score, Threshold
from ol_llm.testing import override_models
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from ai_chatbots.evaluation.metrics import (
    CONTEXT_RELEVANCE,
    DEFAULT_JUDGE_MODEL,
    METRICS_BY_MODE,
    SCORE_SCALE,
    THRESHOLDS,
    AnsweredOnly,
    GEvalMetric,
    MetricMode,
    RetrievedOnly,
    build_judge,
    build_metrics,
    meets_threshold,
)

ANSWER = {
    "input": "How is this course graded?",
    "output": "Exams are 70% and problem sets 30%.",
    "context": ["Grading: exams 70%, problem sets 30%."],
    "expected_output": "Exams 70%, problem sets 30%.",
}


@pytest.fixture
def judge():
    """Return the default judge."""
    return build_judge(DEFAULT_JUDGE_MODEL)


def test_judge_is_an_eval_judge_call(judge):
    """The judge calls through ol-llm under learn-ai's eval-judge use case."""
    assert judge.use_case.app == "learn-ai"
    assert judge.use_case.name == "eval-judge"
    assert judge.use_case.profile == "batch"
    assert judge.model_name == DEFAULT_JUDGE_MODEL
    assert judge.max_tokens is not None


def test_every_metric_has_a_threshold(judge):
    """Each mode's metrics are named as their thresholds are."""
    for mode in MetricMode:
        for metric in build_metrics(mode, judge):
            assert THRESHOLDS[metric.name].metric == metric.name
    assert set(METRICS_BY_MODE) == set(MetricMode)


@pytest.mark.parametrize(
    ("mode", "output_args", "expected"),
    [
        # Opik's judge metrics, scored by the judge through ol-llm
        (
            MetricMode.reference_free,
            {"score": 0.2, "reason": ["one unsupported claim"]},
            0.2,
        ),
        # GEval scores 0 to 10, which Opik scales to 0 to 1
        (MetricMode.correctness, {"score": 8, "reason": "matches"}, 0.8),
    ],
)
def test_first_metric_scores_through_the_judge(judge, mode, output_args, expected):
    """A metric's judge calls are ol-llm model calls, never a provider of its own."""
    calls = []

    def respond(messages, info: AgentInfo) -> ModelResponse:
        calls.append(messages)
        if info.output_tools:
            return ModelResponse(
                parts=[ToolCallPart(info.output_tools[0].name, output_args)]
            )
        # GEval's evaluation steps, as text
        return ModelResponse(parts=[TextPart("Steps.")])

    metric = build_metrics(mode, judge)[0]

    with override_models(FunctionModel(respond)):
        score = metric.score(**ANSWER)

    assert score == Score(name=metric.name, value=expected, reason=score.reason)
    # GEval's steps are fixed, so it asks the judge once, for the verdict
    assert len(calls) == 1
    if mode == MetricMode.correctness:
        assert SCORE_SCALE in str(calls[0])


def test_geval_shows_its_fields(judge, mocker):
    """GEval scores one text, holding each field it is shown under its label."""
    metric = GEvalMetric(
        "Correctness",
        judge,
        task_introduction="Judge it.",
        criteria="Be right.",
        steps="1. Check it.",
        fields=[("Question", "input"), ("Retrieved material", "context")],
    )
    score = mocker.patch.object(
        metric.geval,
        "score",
        return_value=mocker.Mock(value=0.5, reason="ok", scoring_failed=False),
    )

    assert metric.score(**ANSWER).value == 0.5
    assert score.call_args.kwargs["output"] == (
        "Question:\nHow is this course graded?\n\n"
        "Retrieved material:\nGrading: exams 70%, problem sets 30%."
    )


class _Raises(Metric):
    def score(self, **inputs):
        """Fail if called."""
        raise AssertionError(inputs)


class _JudgeFails(Metric):
    def score(self, **_inputs):
        """Fail as a judge call does."""
        msg = "provider said: <the request>"
        raise LLMUnavailable(msg, use_case="eval-judge", model="bedrock:x")


def test_answered_only_names_a_judge_error_by_class():
    """A judge call that fails is a failed score, without the provider's message."""
    score = AnsweredOnly(_JudgeFails("x")).score(**ANSWER)

    assert (score.failed, score.reason) == (True, "the judge raised LLMUnavailable")


def test_answered_only_fails_without_calling_the_judge():
    """An item whose answer failed is a failed score, and no judge call."""
    score = AnsweredOnly(_Raises("x")).score(**{LLM_ERROR_FIELD: "no answer"})

    assert (score.failed, score.reason) == (True, "no answer")


def _never_called(messages, _info: AgentInfo) -> ModelResponse:
    raise AssertionError(messages)


@pytest.mark.parametrize(
    "mode", [MetricMode.reference_free, MetricMode.require_expected]
)
def test_context_relevance_does_not_apply_without_material(judge, mode):
    """An answer that retrieved nothing is not applicable, and no judge call."""
    (metric,) = [m for m in build_metrics(mode, judge) if m.name == CONTEXT_RELEVANCE]

    with override_models(FunctionModel(_never_called)):
        score = metric.score(**(ANSWER | {"context": []}))

    assert (score.not_applicable, score.failed) == (True, False)
    assert score.reason == "nothing was retrieved"


def test_retrieved_only_judges_material():
    """With retrieved material, the metric is judged as usual."""
    with pytest.raises(AssertionError):
        RetrievedOnly(_Raises("x")).score(**ANSWER)


@pytest.mark.parametrize(
    ("threshold", "score", "met"),
    [
        (Threshold(metric="m", minimum=0.7), 0.7, True),
        (Threshold(metric="m", minimum=0.7), 0.69, False),
        (Threshold(metric="m", maximum=0.3), 0.3, True),
        (Threshold(metric="m", maximum=0.3), 0.31, False),
    ],
)
def test_meets_threshold(threshold, score, met):
    """A score meets a threshold within its bounds, whichever way is better."""
    assert meets_threshold(threshold, score) is met
