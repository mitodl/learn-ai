"""
Each bot's evaluation gate: its golden cases, metrics, judge and thresholds.

`rag_evaluation --gate` runs a bot's gate on its default model and prompt and
reports each threshold (lifecycle spec §5.1).  Every gate is advisory: it reports
and does not fail.  A bot's owner makes it blocking once enough runs show the
thresholds can be trusted.

The golden cases are the data files, so changing them is a reviewed change in
git.  Each run seeds them as an Opik dataset named for their content (see
orchestrator.dataset_name), which pins the dataset the experiment ran on.

ol-llm's own gate declarations (ol_llm.gate) need the bot's prompts in the Opik
prompt library, through the app's pointer file, which learn-ai does not have
yet.  Until it does, the gates are declared here.
"""

from dataclasses import dataclass

from django.conf import settings
from ol_llm.evaluation import GateMode, Threshold

from ai_chatbots.evaluation.evaluators import BOT_EVALUATORS
from ai_chatbots.evaluation.metrics import (
    ANSWER_RELEVANCE,
    CONTEXT_RELEVANCE,
    CORRECTNESS,
    DEFAULT_JUDGE_MODEL,
    HALLUCINATION,
    HELPFULNESS,
    THRESHOLDS,
    TUTORING_QUALITY,
    MetricMode,
)

EVALUATION_SETS = "test_json/evaluation_sets"
SYLLABUS_FILES = (
    f"{EVALUATION_SETS}/qa_15_010.json",
    f"{EVALUATION_SETS}/qa_15_280.json",
    f"{EVALUATION_SETS}/qa_15_311.json",
    f"{EVALUATION_SETS}/qa_15_515.json",
    f"{EVALUATION_SETS}/account_tools.json",
)


@dataclass(frozen=True)
class EvaluationGate:
    """One bot's gate: what its answers are judged on, by which judge, how strictly."""

    data_files: tuple[str, ...]
    metric_mode: MetricMode
    thresholds: tuple[Threshold, ...]
    judge_model: str = DEFAULT_JUDGE_MODEL
    mode: GateMode = "advisory"

    def model(self, bot_name: str) -> str:
        """Return the model the bot runs by default, which the gate tests."""
        bot_class, _ = BOT_EVALUATORS[bot_name]
        return getattr(settings, bot_class.DEFAULT_MODEL_SETTING)


def _thresholds(*names: str) -> tuple[Threshold, ...]:
    return tuple(THRESHOLDS[name] for name in names)


REFERENCE_FREE = _thresholds(
    HALLUCINATION, CONTEXT_RELEVANCE, ANSWER_RELEVANCE, HELPFULNESS
)

GATES = {
    # The recommendation cases have no expected answers
    "recommendation": EvaluationGate(
        data_files=(f"{EVALUATION_SETS}/recommendation_questions.json",),
        metric_mode=MetricMode.reference_free,
        thresholds=REFERENCE_FREE,
    ),
    "syllabus": EvaluationGate(
        data_files=SYLLABUS_FILES,
        metric_mode=MetricMode.correctness,
        thresholds=_thresholds(CORRECTNESS, HALLUCINATION),
    ),
    # The Canvas bot answers the same cases with its own prompt
    "syllabus_canvas": EvaluationGate(
        data_files=SYLLABUS_FILES,
        metric_mode=MetricMode.correctness,
        thresholds=_thresholds(CORRECTNESS, HALLUCINATION),
    ),
    "video_gpt": EvaluationGate(
        data_files=(f"{EVALUATION_SETS}/video_questions.json",),
        metric_mode=MetricMode.reference_free,
        thresholds=REFERENCE_FREE,
    ),
    "tutor": EvaluationGate(
        data_files=(f"{EVALUATION_SETS}/tutor_problems.json",),
        metric_mode=MetricMode.tutor_rubric,
        thresholds=_thresholds(TUTORING_QUALITY),
    ),
    # Not grounded, so judged on Correctness alone (see orchestrator.GROUNDED_BOTS)
    "support": EvaluationGate(
        data_files=(f"{EVALUATION_SETS}/support_account_tools.json",),
        metric_mode=MetricMode.correctness,
        thresholds=_thresholds(CORRECTNESS),
    ),
}
