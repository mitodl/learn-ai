"""Orchestrator for running RAG evaluations across multiple bots and models."""

import asyncio
import hashlib
import json
import logging
import re
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from json import JSONDecodeError
from pathlib import Path

from django.core.management.base import OutputWrapper
from ol_llm import get_settings, tracing
from ol_llm.evaluation import (
    LLM_ERROR_FIELD,
    ExperimentResult,
    judge_pairwise,
    score_report,
    seed_dataset,
)
from ol_llm.experiments import ExperimentRun, experiment_backend

from ai_chatbots.api import get_langsmith_prompt
from ai_chatbots.constants import APP_NAME
from ai_chatbots.evaluation.base import (
    SAMPLE_SEED,
    AnswerCase,
    EvaluationConfig,
    RunFailures,
    TestCaseSpec,
    judge_input,
    sample_cases,
)
from ai_chatbots.evaluation.checks import HTML_COMMENT, run_checks
from ai_chatbots.evaluation.compare import measure_outcomes, print_comparison
from ai_chatbots.evaluation.evaluators import BOT_EVALUATORS
from ai_chatbots.evaluation.metrics import (
    HALLUCINATION,
    THRESHOLDS,
    MetricMode,
    build_judge,
    build_metrics,
    meets_threshold,
)
from ai_chatbots.evaluation.reporting import EvaluationReporter, ThresholdOutcomes
from main.test_utils import load_json_with_settings

log = logging.getLogger(__name__)

# Constants
ERROR_LOG_MIN_SIZE = 500  # Minimum file size to indicate errors beyond header

# Answers with fewer than two models' answers can't be judged pairwise
MIN_CONTESTANTS = 2

# Bots whose answers are checked against their own retrieved material even with
# --correctness-only: both sides search the same course material the same way.
# The recommendation bot's two sides can search differently, so it isn't.
GROUNDED_BOTS = {"syllabus", "syllabus_canvas", "video_gpt"}

# What the pairwise judge compares from each side's answer; it also sees the case
PAIRWISE_FIELDS = ("output", "context")

# How each item's answer is found, and what the metrics read the question as
SCORING_KEY_MAPPING = {"input": "question"}


def _model_name(model_id: str) -> str:
    """
    Strip the provider, a Bedrock region and a Bedrock version from a model id:
    openai/gpt-6-sol -> gpt-6-sol, and
    bedrock:global.anthropic.claude-haiku-4-5-20251001-v1:0 ->
    claude-haiku-4-5-20251001.
    """
    name = re.sub(r"^[\w-]+[/:]", "", model_id.strip().lower(), count=1)
    name = name.rsplit("anthropic.", maxsplit=1)[-1]
    return re.sub(r"-v\d+:\d+$", "", name)


def _pair_counts(candidate: str, reference: str, counts: dict[str, int]) -> str:
    """Say how one side did against the reference."""
    return (
        f"{candidate} against {reference} (reference): {counts['win']} won, "
        f"{counts['loss']} lost, {counts['tie']} tied"
    )


def check_judge_not_under_test(judge: str, models: list[str]) -> None:
    """Refuse a judge that is also one of the models being scored."""
    if any(_model_name(judge) == _model_name(model) for model in models):
        msg = (
            f"The judge ({judge}) is one of the models under test; "
            "choose another --eval_model."
        )
        raise ValueError(msg)


def _answer_key(metadata: dict | None) -> tuple:
    """Identify one answer: case, model and prompt."""
    metadata = metadata or {}
    return (
        metadata.get("case_id"),
        metadata.get("model"),
        metadata.get("prompt_label"),
    )


def _question_in_context(config: EvaluationConfig, bot_name: str | None) -> bool:
    """
    Whether to show the judges the question as the first piece of retrieved
    material.

    Opik's Hallucination judge is told to ignore the question when it judges
    faithfulness, so numbers the question gives (a truck bought for 10,000 on
    Jan 1, 2020) count as made up when the answer works through them. Only with
    correctness_only, where Hallucination is the only metric that reads the
    retrieved material; the default metrics include others that do.
    """
    return config.correctness_only and HALLUCINATION in {
        m.name for m in _bot_metrics(config, bot_name)
    }


def _bot_metrics(config: EvaluationConfig, bot_name: str | None) -> list:
    """List the metrics one bot is scored on: hallucination only for GROUNDED_BOTS."""
    if not config.correctness_only or bot_name in GROUNDED_BOTS:
        return config.metrics
    return [m for m in config.metrics if m.name != HALLUCINATION]


def _side(metadata: dict | None) -> str:
    """Name a baseline run's side: the model, plus the prompt unless default."""
    _, model, label = _answer_key(metadata)
    return model if label in (None, "default") else f"{model} [{label}]"


def dataset_item(case: TestCaseSpec) -> dict:
    """
    Return a case as a dataset item: what the bot is asked, and the case's
    "<file>#<index>" id.

    The expected answer is not in the item: the pairwise judge is shown the
    whole item, and judges without one.  The task's output carries it to the
    metrics instead.
    """
    return {
        # A follow-up case's earlier turns too, so the judges can tell that "I'm a
        # beginner" answers the bot's own question
        "question": judge_input(case.question, case.metadata.get("history")),
        "metadata": case.metadata,
        "case_id": case.metadata["case_id"],
    }


def dataset_name(
    bot_name: str, data_files: list[str], cases: list[TestCaseSpec]
) -> str:
    """
    Name the dataset holding exactly these cases.

    The name ends with a hash of the cases, expected answers included, so a
    dataset never holds a case its data file no longer has, and a sample or a
    filtered run gets its own.  The data files, which git versions, are the
    golden sets; the hash pins what was seeded from them.
    """
    stems = "+".join(Path(f).stem for f in data_files)
    content = json.dumps(
        [case.to_dict() for case in cases], sort_keys=True, default=str
    ).encode()
    return f"rag-eval-{bot_name}-{stems}-{hashlib.sha256(content).hexdigest()[:12]}"


def _item_key(item: dict) -> tuple:
    return (item["case_id"], item["question"])


def answer_task(answers: list[AnswerCase], *, question_in_context: bool = False):
    """
    Return an experiment task that answers each item with this run's answer.

    The answers are generated before the experiment, with the run's concurrency
    and failure reporting.  An item with no answer, because it failed to
    generate, is reported under ol-llm's error field, which the metrics fail
    and the pairwise judge skips.  question_in_context puts the question ahead
    of the retrieved material (see _question_in_context).
    """
    by_key = {(a.metadata["case_id"], a.input): a for a in answers}

    def task(item: dict) -> dict:
        answer = by_key.get(_item_key(item))
        if answer is None:
            return {LLM_ERROR_FIELD: "no answer from this run (see FAILURES)"}
        context = list(answer.retrieval_context)
        if question_in_context:
            context.insert(0, f"The user's question: {answer.input}")
        return {
            "output": answer.actual_output,
            "context": context,
            "expected_output": answer.expected_output,
        }

    return task


@dataclass(frozen=True)
class SideExperiment:
    """One side's answers to a bot's cases, scored as an Opik experiment."""

    side: str
    model: str
    prompt_label: str
    result: ExperimentResult


TUTOR_PAIRWISE_CRITERIA = (
    "The request's question is a student's latest message to a tutor; each "
    "answer's context holds the problem, its solution if available, and the "
    "conversation so far.  Choose the tutor response that best helps the "
    "student learn: correct for this problem, responsive to what the "
    "student said, moving them forward with a concrete hint or guiding "
    "question, and not giving away the final answer or doing the "
    "remaining work for them.  Prefer clear, chat-length responses."
)


GENERAL_PAIRWISE_CRITERIA = (
    "The request's question is the learner's; each answer's context is what that "
    "side retrieved.  Choose the response that best serves the learner who asked "
    "the question.  Prefer responses that are accurate and fully supported by "
    "their context (penalize any claim the context does not support), that "
    "directly address what was asked including qualifiers such as 'basic' or "
    "'free', and that are clear and appropriately concise.  For tutoring "
    "requests, prefer responses that guide the learner toward the solution with "
    "hints or questions over ones that give the method or answer away."
)
# The recommendation prompt's rule for when to ask before searching
RECOMMENDATION_PAIRWISE_CRITERIA = (
    "  For course recommendations: when the user makes a broad request for "
    'guidance (a career or goal, a whole field, "where should I start") '
    "without saying much about what they want, prefer a response that briefly "
    "asks about it once over one that recommends right away.  When the request "
    "already narrows it down (a specific subject, a level, free or paid, a "
    "certificate, a format), prefer one that recommends.  Price and certificate "
    "are separate preferences, so prefer asking about them separately.  After "
    "the assistant has asked, prefer a response that recommends with whatever "
    "the user answered, unless they switched to a different subject or goal."
)


class EvaluationOrchestrator:
    """Orchestrates evaluation across multiple bots and models."""

    def __init__(self, stdout: OutputWrapper):
        self.stdout = stdout
        self.reporter = EvaluationReporter(stdout)
        # bot -> (candidate side, reference side) -> win, loss and tie counts, from
        # the candidate's view
        self.pairwise_wins: dict[str, dict[tuple[str, str], dict[str, int]]] = {}
        # Everything the run failed to measure
        self.failures = RunFailures()
        # (bot, case_id, side) -> the answer's code checks, tool calls and scores
        self.answer_records: dict[tuple, dict] = {}
        # (bot, case_id, prompt_label) -> winning side, "tie", or None when the
        # judge couldn't say
        self.pairwise_results: dict[tuple, str | None] = {}
        # One row per judged score, for the report
        self.score_rows: list[dict] = []
        # (bot, model, prompt_label) -> each metric's threshold outcome, which
        # the report's summary shows as PASS or FAIL
        self.threshold_outcomes: ThresholdOutcomes = {}
        # Every experiment the run recorded
        self.experiments: list[SideExperiment] = []
        # Per bot: how the cases were sampled, for the report
        self.sample_info: dict[str, str] = {}
        # Bots the run was asked for by name; one with no cases is a failure
        self.named_bots: set[str] = set()

    def create_evaluation_config(  # noqa: PLR0913
        self,
        models: list[str],
        evaluation_model: str,
        *,
        require_expected: bool = False,
        correctness_only: bool = False,
        pairwise_only: bool = False,
        tutor_rubric: bool = False,
    ) -> EvaluationConfig:
        """Create evaluation configuration with metrics.

        Args:
            models: List of model IDs to evaluate.
            evaluation_model: The judge's model id, as the ol-llm catalog lists it.
            require_expected: If True, use metrics that require curated expected
                answers (context precision and recall). If False (default), use
                reference-free metrics that evaluate quality without them.
            correctness_only: If True, judge the answer against the curated
                expected answer and nothing else.  The other metrics score the
                answer against the retrieval context, which makes them
                unusable for comparing two versions of the code that reach the
                same answer through different tools, or through none at all.
            pairwise_only: If True, no metric; only the pairwise judge.
            tutor_rubric: If True, judge the tutor on TutoringQuality.
        """
        check_judge_not_under_test(evaluation_model, models)
        if pairwise_only:
            mode = MetricMode.pairwise_only
        elif tutor_rubric:
            mode = MetricMode.tutor_rubric
        elif correctness_only:
            mode = MetricMode.correctness
        elif require_expected:
            mode = MetricMode.require_expected
        else:
            mode = MetricMode.reference_free
        judge = build_judge(evaluation_model)
        metrics = build_metrics(mode, judge)
        return EvaluationConfig(
            models=models,
            judge=judge,
            metrics=metrics,
            metric_thresholds={m.name: THRESHOLDS[m.name] for m in metrics},
            metric_mode=mode.value,
            correctness_only=mode == MetricMode.correctness,
            require_reference=mode
            in (MetricMode.correctness, MetricMode.require_expected),
            pairwise_only=pairwise_only,
        )

    def _load_prompts_data(self, prompts_file: str) -> dict:
        """Load alternative prompts from file if enabled."""
        prompts_data = {}

        prompts_file = prompts_file or "test_json/rag_evaluation_prompts.json"
        try:
            prompts_data = load_json_with_settings(prompts_file)
            self.stdout.write(f"Loaded alternative prompts from {prompts_file}")
        except (FileNotFoundError, JSONDecodeError):
            self.stdout.write(f"Warning: {prompts_file} not found or invalid")
            self.failures.add(
                "all bots", "prompts file not loaded", detail=prompts_file
            )
        return prompts_data

    def _load_bot_cases(  # noqa: PLR0913
        self,
        evaluator,
        bot_name: str,
        config: EvaluationConfig,
        sample: int | None,
        seed: int,
        data_file: str | list[str] | None = None,
    ) -> list:
        """Load a bot's cases from every data file and take the run's sample."""
        cases = evaluator.load_cases(require_reference=config.require_reference)
        picked = sample_cases(cases, sample, seed)
        info = f"{len(picked)} of {len(cases)} cases"
        if len(picked) < len(cases):
            info += f", sampled with seed {seed}"
        self.sample_info[bot_name] = info
        self.stdout.write(f"Loaded {info} for {bot_name}")
        if not picked and bot_name in self.named_bots:
            files = (
                data_file if isinstance(data_file, str) else ",".join(data_file or [])
            )
            self.failures.add(bot_name, "no cases loaded", detail=files or "default")
        return picked

    def _record_answers(self, bot_name: str, test_cases: list) -> None:
        """Note each answer's code checks and anything that went wrong."""
        add = self.failures.add
        for case in test_cases:
            metadata = case.metadata or {}
            # Ignore the metadata comments some bots append
            if not HTML_COMMENT.sub("", case.actual_output or "").strip():
                add(bot_name, "empty answer", case)
            for tool in metadata.get("search_errors") or []:
                add(bot_name, "search tool returned an error", case, detail=tool)
            for call in metadata.get("blocked_account_calls") or []:
                add(
                    bot_name,
                    "account tool called without made-up records",
                    case,
                    detail=call,
                )
            case_id, model, prompt_label = _answer_key(metadata)
            record = {
                "bot": bot_name,
                "question": case.input,
                "case_id": case_id,
                "model": model,
                "prompt_label": prompt_label,
                "side": _side(metadata),
                "checks": run_checks(bot_name, case),
                "tool_call_count": metadata.get("tool_call_count"),
            }
            # What the judge is shown, to check a verdict by hand or judge it again
            shown = {
                "answer": case.actual_output,
                "expected": case.expected_output,
                "context": case.retrieval_context,
            }
            self.stdout.write(f"ANSWER_JSON {json.dumps(record | shown)}")
            self.answer_records[(bot_name, case_id, _side(metadata))] = record | {
                "scores": {}
            }

    async def _collect_and_evaluate_bot(  # noqa: PLR0913
        self,
        bot_name: str,
        config: EvaluationConfig,
        *,
        data_file: str | list[str] | None,
        use_prompts: bool | None,
        prompts_data: dict | None,
        max_concurrent: int,
        error_log_file: str,
        pairwise: bool = False,
        sample: int | None = None,
        seed: int = SAMPLE_SEED,
        sides: list[tuple[str, dict | None]] | None = None,
    ) -> list[SideExperiment]:
        """Answer a bot's cases with each side, and score each side as an experiment.

        The cases are seeded as one Opik dataset, and each side's answers are an
        experiment on it, so the sides can be judged pairwise item by item.
        """
        if bot_name not in BOT_EVALUATORS:
            self.stdout.write(f"Warning: Unknown bot '{bot_name}', skipping")
            return []

        bot_class, evaluator_class = BOT_EVALUATORS[bot_name]
        evaluator = evaluator_class(
            bot_class,
            bot_name,
            data_file=data_file,
            stdout=self.stdout,
            error_log_file=error_log_file,
        )

        # Load, filter and sample the test cases for this bot
        bot_test_cases = self._load_bot_cases(
            evaluator, bot_name, config, sample, seed, data_file
        )
        if not bot_test_cases:
            return []

        # Get prompts for this bot (default + alternatives)
        bot_prompts = [None]  # Default prompt (None means use bot's default)
        if use_prompts and bot_name in prompts_data:
            bot_prompts.extend(prompts_data[bot_name])

        answered = []
        # Each model with each prompt; in a baseline run, each side's model and prompt
        runs = sides or [(m, p) for m in config.models for p in bot_prompts]
        for model, prompt in runs:
            # Resolve prompt details
            if prompt is None:
                prompt_label = "default"
                prompt_text = None
                # The bot builds this itself; it's hashed to say which version ran
                hashed_text = evaluator.default_prompt()
                source = "bot default"
            else:
                prompt_label = prompt["name"]
                source = "prompts file" if prompt.get("text") else "LangSmith"
                prompt_text = prompt.get("text") or get_langsmith_prompt(prompt_label)
                hashed_text = prompt_text

            if prompt_label != "default" and not prompt_text:
                self.stdout.write(f"No prompt text for '{prompt_label}', skipping")
                self.failures.add(
                    bot_name,
                    "prompt skipped: no prompt text",
                    model=model,
                    prompt_label=prompt_label,
                )
                continue

            digest = hashlib.sha256(hashed_text.encode()).hexdigest()[:12]
            source += f", sha256 {digest}"
            self.stdout.write(
                f"Evaluating {bot_name} with {model} using {prompt_label} ({source})"
            )

            try:
                model_test_cases = await evaluator.evaluate_model(
                    model,
                    bot_test_cases,
                    instructions=prompt_text,
                    prompt_label=prompt_label,
                    max_concurrent=max_concurrent,
                    failures=self.failures,
                )
            except Exception as e:
                msg = f"Error on {bot_name} with {model} and {prompt_label}: {e}"
                raise RuntimeError(msg) from e
            self._record_answers(bot_name, model_test_cases)
            answered.append((model, prompt_label, digest, model_test_cases))

        items = [dataset_item(case) for case in bot_test_cases]
        files = evaluator.data_files
        dataset = dataset_name(bot_name, files, bot_test_cases)
        version = await asyncio.to_thread(
            seed_dataset,
            dataset,
            items,
            app=APP_NAME,
            description=f"rag_evaluation cases for {bot_name} from {', '.join(files)}",
        )
        self.stdout.write(f"Dataset {dataset} {version} ({len(items)} cases)")

        experiments = []
        for model, prompt_label, digest, answers in answered:
            side = _side({"model": model, "prompt_label": prompt_label})
            result = await asyncio.to_thread(
                self._run_experiment,
                bot_name,
                config,
                ExperimentRun(
                    task=answer_task(
                        answers,
                        question_in_context=_question_in_context(config, bot_name),
                    ),
                    metrics=_bot_metrics(config, bot_name),
                    app=APP_NAME,
                    dataset=dataset,
                    dataset_version=version,
                    prompts=(),
                    name=f"rag_evaluation {bot_name} {side}",
                    config={
                        "bot": bot_name,
                        "model": model,
                        "prompt_label": prompt_label,
                        "prompt_sha256": digest,
                        "judge": config.evaluation_model,
                        "metric_mode": config.metric_mode,
                        "data_files": files,
                    },
                    tags=["rag_evaluation", f"bot:{bot_name}"],
                    scoring_key_mapping=SCORING_KEY_MAPPING,
                    threads=max_concurrent,
                ),
            )
            experiment = SideExperiment(
                side=side, model=model, prompt_label=prompt_label, result=result
            )
            self._record_scores(bot_name, config, experiment)
            experiments.append(experiment)

        if pairwise:
            await asyncio.to_thread(
                self._run_pairwise,
                bot_name,
                experiments,
                config,
                by_side=bool(sides),
                threads=max_concurrent,
            )

        self.stdout.write(
            f"\nCompleted evaluation for {bot_name}: {len(experiments)} experiments"
        )
        return experiments

    def _run_experiment(
        self, bot_name: str, config: EvaluationConfig, run: ExperimentRun
    ) -> ExperimentResult:
        """
        Score one side's answers as an Opik experiment, and report it.

        Run off the event loop (asyncio.to_thread): the judge's sync calls run
        their coroutines on ol-llm's own loop.

        This calls the experiment backend rather than ol_llm.evaluation.evaluate,
        which links the prompt versions under test and so refuses prompts that
        are not in the Opik prompt library; learn-ai's are not yet.  The
        experiment's config records each side's prompt label and hash instead.
        """
        environment = get_settings().environment
        self.stdout.write(
            f"Scoring {bot_name}: {run.name}, {len(run.metrics)} metrics, judge "
            f"{config.evaluation_model}"
        )
        result = experiment_backend().run_experiment(
            replace(
                run,
                config={"environment": environment, **run.config},
                tags=[f"app:{APP_NAME}", f"env:{environment}", *run.tags],
            )
        )
        tracing.flush()
        self.stdout.write(
            f"Experiment {result.name}: {result.url or result.experiment_id}"
        )
        if run.metrics:
            report = score_report(
                result,
                [config.metric_thresholds[m.name] for m in run.metrics],
                mode="advisory",
            )
            self.stdout.write(f"Thresholds (advisory):\n{report.describe()}")
            side = (bot_name, run.config["model"], run.config["prompt_label"])
            self.threshold_outcomes[side] = {
                o.threshold.metric: o for o in report.outcomes
            }
        return result

    def _record_scores(
        self, bot_name: str, config: EvaluationConfig, experiment: SideExperiment
    ) -> None:
        """
        Note each answer's scores, and every score the judge failed to give.

        A score that is not applicable (ContextRelevance for an answer that
        retrieved nothing) is neither a failure nor a score: its row says so.
        """
        names = [m.name for m in _bot_metrics(config, bot_name)]
        for item in experiment.result.items:
            # Its answer failed to generate, which is already a failure
            if item.output.get(LLM_ERROR_FIELD):
                continue
            case_id = item.item["case_id"]
            where = {
                "question": item.item["question"],
                "case_id": case_id,
                "model": experiment.model,
                "prompt_label": experiment.prompt_label,
            }
            record = self.answer_records.get((bot_name, case_id, experiment.side), {})
            scores = {score.name: score for score in item.scores}
            for name in names:
                score = scores.get(name)
                if score is None:
                    self.failures.add(
                        bot_name, "judge returned no score", detail=name, **where
                    )
                    continue
                failed = score.failed
                measured = not (failed or score.not_applicable)
                if failed:
                    self.failures.add(
                        bot_name,
                        "judge error",
                        detail=f"{name}: {score.reason or 'failed'}",
                        **where,
                    )
                elif measured:
                    record.setdefault("scores", {})[name] = score.value
                self.score_rows.append(
                    {
                        "bot": bot_name,
                        "model": experiment.model,
                        "prompt_label": experiment.prompt_label,
                        "question": item.item["question"],
                        "case_id": case_id,
                        "metric": name,
                        "score": score.value if measured else None,
                        "success": measured
                        and meets_threshold(
                            config.metric_thresholds[name], score.value
                        ),
                        "reason": score.reason or "",
                        "error": (score.reason or "failed") if failed else None,
                        "not_applicable": score.not_applicable,
                        "lower_is_better": config.metric_thresholds[name].better
                        == "lower",
                    }
                )

    def _pairs(
        self, experiments: list[SideExperiment], *, by_side: bool
    ) -> list[tuple[SideExperiment, SideExperiment]]:
        """
        Pair each candidate with its reference: in a baseline run, the candidate
        side with the baseline; otherwise, per prompt, each model with the first.
        """
        if by_side:
            return [(experiments[1], experiments[0])]
        by_prompt: dict[str, list[SideExperiment]] = {}
        for experiment in experiments:
            by_prompt.setdefault(experiment.prompt_label, []).append(experiment)
        return [
            (candidate, group[0])
            for group in by_prompt.values()
            for candidate in group[1:]
        ]

    def _run_pairwise(
        self,
        bot_name: str,
        experiments: list[SideExperiment],
        config: EvaluationConfig,
        *,
        by_side: bool = False,
        threads: int = 1,
    ) -> None:
        """Ask the judge which side answered each case better, with ol-llm.

        No expected answer is involved.  ol-llm asks the judge twice, once with
        each answer first, and calls it a tie when the two orders disagree, so
        a judge that favors a position can't decide a case.
        """
        # Before _pairs, which needs a baseline run's two sides
        pairs = (
            self._pairs(experiments, by_side=by_side)
            if len(experiments) >= MIN_CONTESTANTS
            else []
        )
        if not pairs:
            self.stdout.write("⚠️  --pairwise needs two or more models; skipping")
            self.failures.add(bot_name, "pairwise skipped: needs two or more models")
            return
        criteria = (
            TUTOR_PAIRWISE_CRITERIA
            if bot_name == "tutor"
            else GENERAL_PAIRWISE_CRITERIA
            + (RECOMMENDATION_PAIRWISE_CRITERIA if bot_name == "recommendation" else "")
        )
        self.stdout.write(f"\n===== Pairwise preference for {bot_name} =====")
        by_pair = self.pairwise_wins.setdefault(bot_name, {})
        for candidate, reference in pairs:
            self.stdout.write(f"{candidate.side} against {reference.side} (reference)")
            try:
                comparison = judge_pairwise(
                    candidate.result,
                    reference.result.experiment_id,
                    judge=config.judge,
                    criteria=criteria,
                    app=APP_NAME,
                    answer_fields=PAIRWISE_FIELDS,
                    threads=threads,
                )
            except Exception as error:
                # One pair's judge must not end the run: the other pairs, later
                # bots and the report still run
                log.exception(
                    "Pairwise judge failed on %s: %s against %s",
                    bot_name,
                    candidate.side,
                    reference.side,
                )
                self.failures.add(
                    bot_name,
                    "pairwise judge error",
                    model=candidate.model,
                    prompt_label=candidate.prompt_label,
                    detail=(
                        f"{candidate.side} against {reference.side}: "
                        f"{type(error).__name__}: {error}"
                    ),
                )
                continue
            items = {item.dataset_item_id: item.item for item in candidate.result.items}
            unanswered = {
                item.dataset_item_id
                for item in candidate.result.items
                if item.output.get(LLM_ERROR_FIELD)
            }
            for skip in (*comparison.unpaired, *comparison.unjudged):
                missing = skip in comparison.unpaired or skip.dataset_item_id in (
                    unanswered
                )
                item = items.get(skip.dataset_item_id, {})
                self.failures.add(
                    bot_name,
                    "pairwise skipped: an answer is missing"
                    if missing
                    else "pairwise judge error",
                    question=item.get("question", ""),
                    case_id=item.get("case_id"),
                    detail=skip.reason,
                )
            outcome_sides = {
                "win": candidate.side,
                "loss": reference.side,
                "tie": "tie",
            }
            counts = {"win": 0, "loss": 0, "tie": 0}
            by_pair[(candidate.side, reference.side)] = counts
            for verdict in comparison.verdicts:
                item = items[verdict.dataset_item_id]
                winner = outcome_sides[verdict.outcome]
                counts[verdict.outcome] += 1
                if by_side:
                    self.pairwise_results[(bot_name, item["case_id"], None)] = winner
                self.stdout.write(
                    f"  ❓ {item['question'][:70]}\n     🏆 {winner}: {verdict.reason}"
                )
                record = {
                    "bot": bot_name,
                    "question": item["question"],
                    "case_key": item["case_id"],
                    "winner": winner,
                    "reason": verdict.reason,
                }
                self.stdout.write(f"PAIRWISE_JSON {json.dumps(record)}")
            self.stdout.write(comparison.describe())
            self.stdout.write(
                f"Pairwise for {bot_name}: "
                f"{_pair_counts(candidate.side, reference.side, counts)}"
            )

    def _initialize_error_log(self, error_log_file: str):
        """Initialize error log file with header."""
        try:
            timestamp = datetime.now(tz=UTC).isoformat()
            log_path = Path(error_log_file)

            header = f"""
{"#" * 80}
RAG EVALUATION ERROR LOG
Started: {timestamp}
{"#" * 80}

"""
            with log_path.open("w", encoding="utf-8") as f:
                f.write(header)

            self.stdout.write(f"Error log initialized: {error_log_file}")
        except Exception as e:  # noqa: BLE001
            self.stdout.write(f"Warning: Failed to initialize error log: {e}")

    def _versus_baseline(
        self, bot_name: str, config: EvaluationConfig, sides: list
    ) -> None:
        """Print how the candidate side did against the baseline side on one bot."""
        baseline, candidate = (
            _side({"model": model, "prompt_label": prompt["name"] if prompt else None})
            for model, prompt in sides
        )
        scored = {m.name for m in _bot_metrics(config, bot_name)}
        thresholds = {
            name: threshold
            for name, threshold in config.metric_thresholds.items()
            if name in scored
        }
        outcomes, questions = measure_outcomes(
            [r for r in self.answer_records.values() if r["bot"] == bot_name],
            thresholds,
            {
                c: w
                for (bot, c, _), w in self.pairwise_results.items()
                if bot == bot_name
            },
            baseline,
            candidate,
            skip={case_id for case_id, _ in self.failures.failed_cases(bot_name)},
        )
        self.stdout.write(
            f"\n⚖️  {bot_name.upper()}: {candidate} versus baseline {baseline}, "
            f"{len(questions)} cases compared "
            f"(loaded {self.sample_info.get(bot_name, '')})"
        )
        print_comparison(
            self.stdout.write,
            outcomes,
            questions,
            failed=bool(self.failures.for_bot(bot_name)),
        )

    def _write_summary(self, error_log_file: str) -> None:
        """Say whether errors were logged, and list the experiments recorded."""
        self.stdout.write(f"\n{'=' * 60}")
        self.stdout.write("EVALUATION COMPLETE - FINAL SUMMARY")
        self.stdout.write(f"{'=' * 60}")

        # Check if error log file has content (errors occurred)
        error_log_path = Path(error_log_file)
        if (
            error_log_path.exists()
            and error_log_path.stat().st_size > ERROR_LOG_MIN_SIZE
        ):
            self.stdout.write(
                f"\n⚠️  ERRORS DETECTED - See {error_log_file} for details"
            )

        self.stdout.write("\nExperiments:")
        for experiment in self.experiments:
            result = experiment.result
            self.stdout.write(
                f"  - {result.name}: {len(result.items)} items, "
                f"{result.url or result.experiment_id}"
            )

    async def run_evaluation(  # noqa: PLR0913
        self,
        config: EvaluationConfig,
        *,
        bot_names: list[str] | None = None,
        data_file: str | list[str] | None = None,
        use_prompts: bool | None = True,
        prompts_file: str | None = None,
        max_concurrent: int | None = 10,
        error_log_file: str | None = None,
        pairwise: bool = False,
        sample: int | None = None,
        seed: int = SAMPLE_SEED,
        baseline: str | None = None,
        baseline_prompt: dict | None = None,
        candidate_prompt: dict | None = None,
    ) -> list[SideExperiment]:
        """Run evaluation across specified bots and models.

        This processes one bot at a time: it answers the bot's cases with each
        model and prompt, then scores each as an Opik experiment on a dataset of
        the cases.

        Args:
            config: Evaluation configuration with models and metrics
            bot_names: List of bot names to evaluate (default: all bots)
            data_file: Path to custom data file with test cases
            use_prompts: Whether to use alternative prompts
            prompts_file: Path to prompts file
            max_concurrent: Maximum concurrent answers, and items scored at once
            error_log_file: Path to error log file (default: rag_evaluation_errors.log)

        Raises:
            ValueError: if the experiment backend can't run, e.g. Opik tracing is off.
        """
        if reason := experiment_backend().disabled_reason():
            msg = (
                f"{reason}. Set OL_LLM_EXPERIMENT_BACKEND=memory to score in this "
                "process without recording experiments."
            )
            raise ValueError(msg)

        # Initialize error log file
        error_log_file = error_log_file or "rag_evaluation_errors.log"
        self._initialize_error_log(error_log_file)

        # Determine which bots to evaluate
        self.named_bots = set(bot_names or [])
        bot_names = bot_names or list(BOT_EVALUATORS.keys())

        # Load alternative prompts if enabled
        prompts_data = self._load_prompts_data(prompts_file) if use_prompts else {}
        # A baseline run's (model, prompt) sides; a None prompt is the bot's own
        sides = None
        if baseline:
            # The same model as the baseline when only the prompts differ
            candidate = next((m for m in config.models if m != baseline), baseline)
            sides = [(baseline, baseline_prompt), (candidate, candidate_prompt)]

        # Process each bot one at a time, accumulating results
        for bot_name in bot_names:
            self.stdout.write(f"\n{'=' * 60}")
            self.stdout.write(f"Processing bot: {bot_name}")
            self.stdout.write(f"{'=' * 60}")

            self.experiments.extend(
                await self._collect_and_evaluate_bot(
                    bot_name,
                    config,
                    data_file=data_file,
                    use_prompts=use_prompts,
                    prompts_data=prompts_data,
                    max_concurrent=max_concurrent,
                    error_log_file=error_log_file,
                    pairwise=pairwise or bool(baseline),
                    sample=sample,
                    seed=seed,
                    sides=sides,
                )
            )

        self._write_summary(error_log_file)

        # Generate final report
        self.reporter.generate_report(
            self.score_rows,
            config.models,
            bot_names,
            use_prompts=use_prompts,
            metric_thresholds=config.metric_thresholds,
            evaluation_model=config.evaluation_model,
            metric_names=[m.name for m in config.metrics],
            failures=self.failures,
            answer_records=list(self.answer_records.values()),
            threshold_outcomes=self.threshold_outcomes,
        )
        if self.pairwise_wins:
            self.stdout.write(
                "\n🥊 PAIRWISE (judge, no expected answer; each side against the "
                "reference)"
            )
            for bot, by_pair in self.pairwise_wins.items():
                for (candidate, reference), counts in by_pair.items():
                    self.stdout.write(
                        f"  {bot}: {_pair_counts(candidate, reference, counts)}"
                    )
        if baseline:
            self.stdout.write("\n\n⚖️  VERSUS BASELINE")
            self.stdout.write("=" * 80)
            for bot_name in bot_names:
                self._versus_baseline(bot_name, config, sides)
        self.reporter.incomplete_banner(self.failures)

        return self.experiments

    def get_available_bots(self) -> list[str]:
        """Get list of available bot names."""
        return list(BOT_EVALUATORS.keys())

    def validate_bot_names(self, bot_names: list[str]) -> list[str]:
        """Validate and filter bot names."""
        available_bots = self.get_available_bots()
        valid_bots = []

        for bot_name in bot_names:
            if bot_name in available_bots:
                valid_bots.append(bot_name)
            else:
                self.stdout.write(
                    f"Warning: Bot '{bot_name}' not found. "
                    f"Available bots: {', '.join(available_bots)}"
                )

        return valid_bots
