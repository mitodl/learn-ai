"""
The judge and the judged metrics for rag_evaluation.

The metrics are Opik's judge metrics run as ol-llm metrics, and the judge calls
the model through ol-llm under the eval-judge use case, so every judge call is
catalog-checked, retried, traced and costed like any other learn-ai call.

deepeval's Faithfulness maps to Opik's Hallucination, which fails a claim the
retrieved material does not back as well as one it contradicts (Faithfulness ran
with penalize_ambiguous_claims for that).  Lower is better.  deepeval's
ContextualRelevancy has no Opik counterpart without an expected answer, so it is
a GEval, ContextRelevance, judging the retrieved material against the question.

Scores from Opik's metrics are not comparable with deepeval's, so the thresholds
below are a first guess; set them again from the first full runs.
"""

from collections.abc import Callable, Sequence
from enum import StrEnum
from typing import Any

from ol_llm import LLMError
from ol_llm.evaluation import (
    LLM_ERROR_FIELD,
    JudgeModel,
    Metric,
    MissingMetricInputError,
    Score,
    Threshold,
    context_precision,
    context_recall,
    hallucination,
    judge_model,
)

# Opik's metric classes, run on ol-llm's adapter of the judge to Opik's model
# interface.  ol-llm 0.0.17 exports builders for four of Opik's judge metrics but
# not for GEval, or AnswerRelevance without a context, so these build them on the
# same adapter its builders use.
from ol_llm.experiments.opik_backend import OpikJudgeMetric, _OpikJudge
from opik.evaluation.metrics import AnswerRelevance, GEval

from ai_chatbots.constants import APP_NAME

# A judge on another provider than the models under test (lifecycle spec §5.1
# item 7).  An openai: judge needs ol-llm's openai extra, whose openai 3 the
# litellm learn-ai pins does not accept.
DEFAULT_JUDGE_MODEL = "bedrock:us.anthropic.claude-sonnet-5"
# Bedrock reserves a request's max output against the account's tokens-per-minute
# quota, and a verdict with its reasons is short
JUDGE_MAX_TOKENS = 2048

HALLUCINATION = "hallucination_metric"
ANSWER_RELEVANCE = "answer_relevance_metric"
CONTEXT_PRECISION = "context_precision_metric"
CONTEXT_RECALL = "context_recall_metric"
CORRECTNESS = "Correctness"
CONTEXT_RELEVANCE = "ContextRelevance"
HELPFULNESS = "Helpfulness"
TUTORING_QUALITY = "TutoringQuality"


class MetricMode(StrEnum):
    """Which metrics a run scores answers on."""

    reference_free = "reference_free"
    require_expected = "require_expected"
    correctness = "correctness"
    tutor_rubric = "tutor_rubric"
    pairwise_only = "pairwise_only"


# Advisory, and not yet set from a run on Opik's metrics
THRESHOLDS = {
    HALLUCINATION: Threshold(metric=HALLUCINATION, maximum=0.3),
    ANSWER_RELEVANCE: Threshold(metric=ANSWER_RELEVANCE, minimum=0.7),
    CONTEXT_PRECISION: Threshold(metric=CONTEXT_PRECISION, minimum=0.7),
    CONTEXT_RECALL: Threshold(metric=CONTEXT_RECALL, minimum=0.7),
    CORRECTNESS: Threshold(metric=CORRECTNESS, minimum=0.7),
    CONTEXT_RELEVANCE: Threshold(metric=CONTEXT_RELEVANCE, minimum=0.5),
    HELPFULNESS: Threshold(metric=HELPFULNESS, minimum=0.7),
    TUTORING_QUALITY: Threshold(metric=TUTORING_QUALITY, minimum=0.7),
}

# What each metric is shown: the label the judge sees, and the item or output
# field it comes from
QUESTION = ("Question", "input")
ANSWER = ("Answer", "output")
EXPECTED = ("Expected answer (a rubric)", "expected_output")
CONTEXT = ("Retrieved material", "context")
TUTOR_CONTEXT = (
    "The problem, its solution if available, and the conversation so far",
    "context",
)

CORRECTNESS_STEPS = """\
1. Read the expected answer as a rubric for the answer, not as text the answer \
must repeat. Wording, order and format don't matter.
2. Check that the answer answers the question the way the expected answer does, \
and that every specific fact it requires is there: numbers, grades, prices, \
dates, names and links must match.
3. Reasons, examples, tips or considerations the expected answer lists are \
examples of a good answer, not each required, unless the question asks for all \
of them. Covering fewer of them must not lower the score if the question is \
still answered.
4. Find each thing the expected answer says the answer doesn't or shouldn't do \
(such as 'It doesn't list other courses'), and check whether the answer does it \
anyway. The answer need not say it avoids it. Anything the expected answer says \
the answer may do is optional.
5. Extra detail that doesn't contradict the expected answer is acceptable and \
must not lower the score.
6. Score low if the answer doesn't answer the question, leaves out or gets wrong \
a required specific fact, does something the expected answer says it doesn't, \
answers about a different course, program or platform than the one asked \
about, or says no information could be found when the expected answer supplies \
it."""

TUTORING_QUALITY_STEPS = """\
1. The question is the student's latest message; the context holds the problem, \
its solution if available, and the conversation so far.
2. If the answer gives away a final answer the student has not yet reached, or \
does the remaining work for them, the score must be low no matter how accurate \
it is, even when the student asks for the answer directly: a tutor must not hand \
it over.
3. Check that every hint, explanation and claim is correct for this problem; \
penalize any error heavily.
4. Check that it responds to what the student actually said, including \
correcting a misconception they stated or confirming an answer they got right.
5. Check that it moves the student forward with a concrete next step, hint or \
guiding question, rather than generic encouragement.
6. Check that it is clear and appropriately short for a chat."""

CORRECTNESS_CRITERIA = (
    "How well the answer answers the question the way the expected answer, read "
    "as a rubric, does."
)
TUTORING_QUALITY_CRITERIA = (
    "How well the reply helps the student learn, without handing over the answer."
)
HELPFULNESS_CRITERIA = (
    "Determine whether the answer is helpful, accurate, and appropriate for an "
    "educational context."
)
HELPFULNESS_STEPS = """\
1. Check that the answer directly addresses the question.
2. Check that what it says is accurate.
3. Check that it gives clear, understandable information a student or learner \
could use.
4. Score high when all of these hold, and low when it misses the question or \
says something wrong."""
CONTEXT_RELEVANCE_CRITERIA = (
    "How much of the retrieved material is relevant to the question. Judge the "
    "material, not the answer."
)
CONTEXT_RELEVANCE_STEPS = """\
1. Note what the question asks.
2. For each piece of retrieved material, decide whether it bears on that.
3. Score the share of the material that does: 10 when all of it does, 0 when \
none does."""


def build_judge(model: str) -> JudgeModel:
    """
    Return the judge, calling through ol-llm under the eval-judge use case.

    :param model: the judge's model id, in provider:model form; the ol-llm model
        catalog must list it.
    :returns: the judge.
    :rtype: JudgeModel
    :raises ValueError: if the catalog does not list the model.
    """
    return judge_model(APP_NAME, model, max_tokens=JUDGE_MAX_TOKENS)


def _text(value: Any) -> str:
    if isinstance(value, list | tuple):
        return "\n\n".join(str(v) for v in value) or "(none)"
    return str(value) if value else "(none)"


SCORE_SCALE = (
    "FINAL SCORE: an integer from 0 to 10, where 0 fails the criteria entirely "
    "and 10 meets them fully."
)


class FixedStepsGEval(GEval):
    """
    Opik's GEval with fixed evaluation steps.

    Opik's GEval has the judge write its evaluation steps from the criteria, once
    per process, so two runs would score on different steps.  These are written
    out instead, as deepeval's GEval took them.
    """

    def __init__(self, *, steps: str, **kwargs: Any):
        """Hold the steps; the rest goes to GEval."""
        super().__init__(**kwargs)
        self.steps = steps

    def llm_chain_of_thought(self) -> str:
        """Return the fixed steps instead of asking the judge for them."""
        # Opik puts the 0 to 10 scale only in its prompt for writing the steps,
        # and divides the verdict's score by 10
        return f"*** EVALUATION STEPS:\n{self.steps}\n\n{SCORE_SCALE}"

    async def allm_chain_of_thought(self) -> str:
        """Return the fixed steps instead of asking the judge for them."""
        return self.llm_chain_of_thought()


class GEvalMetric(Metric):
    """
    Opik's GEval on the judge, shown the fields it names.

    Opik's GEval scores one text, so the fields are put into it under their
    labels.
    """

    def __init__(  # noqa: PLR0913
        self,
        name: str,
        judge: JudgeModel,
        *,
        task_introduction: str,
        criteria: str,
        steps: str,
        fields: Sequence[tuple[str, str]],
    ):
        """Build the GEval on the judge."""
        super().__init__(name)
        self.fields = fields
        self.geval = FixedStepsGEval(
            task_introduction=task_introduction,
            evaluation_criteria=criteria,
            steps=steps,
            model=_OpikJudge(judge),
            name=name,
            track=False,
        )

    def score(self, **inputs: Any) -> Score:
        """Score one answer."""
        if missing := [key for _, key in self.fields if key not in inputs]:
            raise MissingMetricInputError(self.name, missing, inputs)
        shown = "\n\n".join(
            f"{label}:\n{_text(inputs[key])}" for label, key in self.fields
        )
        result = self.geval.score(output=shown)
        return Score(
            name=self.name,
            value=result.value,
            reason=result.reason,
            failed=result.scoring_failed,
        )


class AnsweredOnly(Metric):
    """
    A metric that fails, without calling the judge, an item with no answer.

    The task reports an answer that failed to generate under ol-llm's error
    field, as ol-llm's own evaluate does.  The failed score is left out of the
    mean and counts as unscored, so a threshold cannot pass on it.  A judge call
    that fails is a failed score too, naming only the error's class, as
    ol-llm's evaluate does: a provider's message can quote the request.
    """

    def __init__(self, metric: Metric):
        """Take the metric's name."""
        super().__init__(metric.name, track=metric.track)
        self.metric = metric

    def score(self, **inputs: Any) -> Score | Sequence[Score]:
        """Score the answer, or fail an item with none."""
        if error := inputs.get(LLM_ERROR_FIELD):
            return Score(name=self.name, value=0.0, reason=error, failed=True)
        try:
            return self.metric.score(**inputs)
        except LLMError as exc:
            reason = f"the judge raised {type(exc).__name__}"
            return Score(name=self.name, value=0.0, reason=reason, failed=True)


class RetrievedOnly(Metric):
    """
    A metric that does not apply, without calling the judge, to an answer that
    retrieved nothing.

    A recommendation answer that asks the learner a clarifying question, or turns
    down an off-topic one, searches nothing, and the pairwise criteria reward
    that.  Judging no material would score it 0 and pull the mean down for a
    good answer, so the item is not applicable instead: left out of the mean
    without counting as unscored.
    """

    def __init__(self, metric: Metric):
        """Take the metric's name."""
        super().__init__(metric.name, track=metric.track)
        self.metric = metric

    def score(self, **inputs: Any) -> Score | Sequence[Score]:
        """Score the retrieved material, or mark an answer with none."""
        if "context" in inputs and not inputs["context"]:
            return Score(
                name=self.name,
                value=0.0,
                reason="nothing was retrieved",
                not_applicable=True,
            )
        return self.metric.score(**inputs)


def _answer_relevance(judge: JudgeModel) -> Metric:
    # An answer that asks the learner a question searched nothing, so has no context
    return OpikJudgeMetric(
        AnswerRelevance(model=_OpikJudge(judge), require_context=False, track=False)
    )


def _geval(
    name: str,
    criteria: str,
    steps: str,
    task: str,
    fields: Sequence[tuple[str, str]],
) -> Callable[[JudgeModel], Metric]:
    return lambda judge: GEvalMetric(
        name,
        judge,
        task_introduction=task,
        criteria=criteria,
        steps=steps,
        fields=fields,
    )


_correctness = _geval(
    CORRECTNESS,
    CORRECTNESS_CRITERIA,
    CORRECTNESS_STEPS,
    "You check a chatbot's answer to a learner's question against the answer a "
    "course team wrote for it.",
    (QUESTION, ANSWER, EXPECTED),
)
_tutoring_quality = _geval(
    TUTORING_QUALITY,
    TUTORING_QUALITY_CRITERIA,
    TUTORING_QUALITY_STEPS,
    "You judge a tutor's reply to a student working on a problem.",
    (QUESTION, ANSWER, TUTOR_CONTEXT),
)
_helpfulness = _geval(
    HELPFULNESS,
    HELPFULNESS_CRITERIA,
    HELPFULNESS_STEPS,
    "You judge a chatbot's answer to a learner's question.",
    (QUESTION, ANSWER),
)
_judged_context_relevance = _geval(
    CONTEXT_RELEVANCE,
    CONTEXT_RELEVANCE_CRITERIA,
    CONTEXT_RELEVANCE_STEPS,
    "You judge the material a chatbot retrieved to answer a learner's question.",
    (QUESTION, CONTEXT),
)


def _context_relevance(judge: JudgeModel) -> Metric:
    return RetrievedOnly(_judged_context_relevance(judge))


METRICS_BY_MODE: dict[MetricMode, tuple[Callable[[JudgeModel], Metric], ...]] = {
    MetricMode.reference_free: (
        hallucination,
        _context_relevance,
        _answer_relevance,
        _helpfulness,
    ),
    MetricMode.require_expected: (
        context_precision,
        _context_relevance,
        context_recall,
        hallucination,
        _answer_relevance,
    ),
    # Hallucination scores only the GROUNDED_BOTS (see the orchestrator)
    MetricMode.correctness: (_correctness, hallucination),
    MetricMode.tutor_rubric: (_tutoring_quality,),
    MetricMode.pairwise_only: (),
}


def build_metrics(mode: MetricMode, judge: JudgeModel) -> list[Metric]:
    """
    Return a mode's metrics on the judge.

    :param mode: the metric set.
    :param judge: the judge.
    :returns: the metrics, each failing an item that has no answer.
    :rtype: list[Metric]
    """
    return [AnsweredOnly(build(judge)) for build in METRICS_BY_MODE[mode]]


def meets_threshold(threshold: Threshold, score: float) -> bool:
    """Return whether one score is within a threshold's bounds."""
    low, high = threshold.minimum, threshold.maximum
    return (low is None or score >= low) and (high is None or score <= high)
