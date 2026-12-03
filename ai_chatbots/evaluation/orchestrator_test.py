"""Unit tests for evaluation orchestrator."""

import hashlib
from unittest.mock import AsyncMock

import pytest
from ol_llm.evaluation import (
    LLM_ERROR_FIELD,
    Metric,
    PairVerdict,
    PairwiseComparison,
    Score,
    SkippedItem,
)
from ol_llm.experiments import (
    MemoryExperimentBackend,
    configure_experiment_backend,
)
from ol_llm.testing import override_models
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from ai_chatbots.chatbots import ResourceRecommendationBot
from ai_chatbots.evaluation import base
from ai_chatbots.evaluation import orchestrator as orchestration
from ai_chatbots.evaluation.base import AnswerCase, EvaluationConfig, judge_input
from ai_chatbots.evaluation.metrics import (
    CONTEXT_RELEVANCE,
    CORRECTNESS,
    DEFAULT_JUDGE_MODEL,
    HALLUCINATION,
    AnsweredOnly,
)
from ai_chatbots.evaluation.orchestrator import (
    RECOMMENDATION_PAIRWISE_CRITERIA,
    EvaluationOrchestrator,
    SideExperiment,
    _bot_metrics,
    _model_name,
    _question_in_context,
    answer_task,
    dataset_item,
    dataset_name,
)

JUDGE = DEFAULT_JUDGE_MODEL


def _answer(model, question="Q1", case_id=None, prompt_label="default"):
    """Build an answer shaped like the ones evaluate_model returns."""
    case_id = case_id or f"f.json#{question}"
    return AnswerCase(
        input=question,
        actual_output=f"{model} answer",
        retrieval_context=["evidence"],
        metadata={
            "bot_name": "test_bot",
            "model": model,
            "prompt_label": prompt_label,
            "case_id": case_id,
            "metadata": {"case_id": case_id},
        },
    )


def _case(question="Q1", case_id=None):
    """Build a loaded case, tagged with its id as load_cases tags it."""
    return base.TestCaseSpec(
        question=question, metadata={"case_id": case_id or f"f.json#{question}"}
    )


class ScriptedMetric(Metric):
    """Scores each answer by its text, or raises for one it has no score for."""

    def __init__(self, name, scores):
        super().__init__(name)
        self.scores = scores

    def score(self, **inputs):
        """Score the answer from the script."""
        value = self.scores[inputs["output"]]
        if isinstance(value, Exception):
            raise value
        return Score(name=self.name, value=value, reason="scripted")


@pytest.fixture(autouse=True)
def backend():
    """Keep datasets and experiments in memory."""
    backend = MemoryExperimentBackend()
    configure_experiment_backend(backend)
    yield backend
    configure_experiment_backend(None)


@pytest.fixture
def scripted(mocker):
    """Replace the judged metrics with scripted ones."""

    def script(**scores_by_metric):
        metrics = [
            AnsweredOnly(ScriptedMetric(name, scores))
            for name, scores in scores_by_metric.items()
        ]
        mocker.patch(
            "ai_chatbots.evaluation.orchestrator.build_metrics",
            return_value=metrics,
        )
        return metrics

    return script


@pytest.fixture
def orchestrator(mock_stdout):
    """Create orchestrator for testing."""
    orchestrator = EvaluationOrchestrator(mock_stdout)
    orchestrator.reporter.generate_report = lambda *_args, **_kwargs: None
    return orchestrator


@pytest.fixture
def bot(mocker):
    """Register "test_bot"; each model answers the cases in bot.answers."""
    evaluator = mocker.Mock()
    evaluator.data_files = ["f.json"]
    evaluator.default_prompt.return_value = "the bot's own prompt"
    evaluator.answers = {"Q1": "f.json#Q1"}
    evaluator.load_cases.side_effect = lambda **_: [
        _case(q, c) for q, c in evaluator.answers.items()
    ]

    def answers(model, *_args, prompt_label="default", **_kwargs):
        return [
            _answer(model, q, c, prompt_label) for q, c in evaluator.answers.items()
        ]

    evaluator.evaluate_model = AsyncMock(side_effect=answers)
    evaluator_class = mocker.Mock(return_value=evaluator)
    mocker.patch(
        "ai_chatbots.evaluation.orchestrator.BOT_EVALUATORS",
        {"test_bot": (mocker.Mock(), evaluator_class)},
    )
    evaluator.evaluator_class = evaluator_class
    return evaluator


def _output(mock_stdout) -> str:
    return " ".join(str(c.args[0]) for c in mock_stdout.write.call_args_list)


class TestConfig:
    """The metrics, thresholds and judge of each metric mode."""

    @pytest.mark.parametrize(
        ("flags", "names"),
        [
            (
                {},
                [
                    "hallucination_metric",
                    "ContextRelevance",
                    "answer_relevance_metric",
                    "Helpfulness",
                ],
            ),
            (
                {"require_expected": True},
                [
                    "context_precision_metric",
                    "ContextRelevance",
                    "context_recall_metric",
                    "hallucination_metric",
                    "answer_relevance_metric",
                ],
            ),
            ({"correctness_only": True}, ["Correctness", "hallucination_metric"]),
            ({"tutor_rubric": True}, ["TutoringQuality"]),
            ({"pairwise_only": True}, []),
        ],
    )
    def test_metrics_by_mode(self, orchestrator, flags, names):
        """Each mode scores its metrics, each with a threshold."""
        config = orchestrator.create_evaluation_config(["gpt-4o"], JUDGE, **flags)

        assert isinstance(config, EvaluationConfig)
        assert [m.name for m in config.metrics] == names
        assert list(config.metric_thresholds) == names
        assert config.evaluation_model == JUDGE
        assert config.judge.use_case.name == "eval-judge"
        assert config.judge.use_case.app == "learn-ai"

    def test_reference_filter(self, orchestrator):
        """Modes that compare with the expected answer leave out cases without one."""
        assert {
            mode: orchestrator.create_evaluation_config(
                ["gpt-4o"], JUDGE, **{mode: True}
            ).require_reference
            for mode in ("correctness_only", "require_expected", "tutor_rubric")
        } == {
            "correctness_only": True,
            "require_expected": True,
            "tutor_rubric": False,
        }

    def test_hallucination_is_lower_better(self, orchestrator):
        """Faithfulness maps to hallucination, which bounds the mean from above."""
        config = orchestrator.create_evaluation_config(
            ["gpt-4o"], JUDGE, correctness_only=True
        )
        threshold = config.metric_thresholds[HALLUCINATION]
        assert (threshold.minimum, threshold.maximum) == (None, 0.3)

    def test_uncataloged_judge_is_refused(self, orchestrator):
        """A judge must be in the ol-llm catalog, which prices its calls."""
        with pytest.raises(ValueError, match="not in the model catalog"):
            orchestrator.create_evaluation_config(["gpt-4o"], "openai:gpt-9")

    @pytest.mark.parametrize(
        ("bot_name", "correctness_only", "hallucination"),
        [
            ("syllabus", True, True),
            ("syllabus_canvas", True, True),
            ("video_gpt", True, True),
            # Its two sides can search differently
            ("recommendation", True, False),
            # Without correctness_only, every bot gets the default metrics
            ("recommendation", False, True),
        ],
    )
    def test_bot_metrics(self, orchestrator, bot_name, correctness_only, hallucination):
        """Hallucination is scored only for bots whose sides search alike."""
        config = orchestrator.create_evaluation_config(
            ["gpt-4o"], JUDGE, correctness_only=correctness_only
        )
        names = {m.name for m in _bot_metrics(config, bot_name)}
        assert (HALLUCINATION in names) is hallucination

    @pytest.mark.parametrize(
        ("judge", "models"),
        [
            ("openai:gpt-5.4", ["openai/gpt-5.4", "openai/gpt-4o-mini"]),
            ("openai:gpt-5.4", ["gpt-5.4"]),
            ("bedrock:us.anthropic.claude-sonnet-5", ["anthropic/claude-sonnet-5"]),
        ],
    )
    def test_judge_under_test_is_refused(self, orchestrator, judge, models):
        """The judge can't be a model under test, whatever its provider prefix."""
        with pytest.raises(ValueError, match="is one of the models under test"):
            orchestrator.create_evaluation_config(models, judge)

    @pytest.mark.parametrize(
        ("model_id", "name"),
        [
            ("openai/gpt-5.4", "gpt-5.4"),
            ("openai:gpt-5.4", "gpt-5.4"),
            ("bedrock:us.anthropic.claude-sonnet-5", "claude-sonnet-5"),
            (
                "bedrock:global.anthropic.claude-haiku-4-5-20251001-v1:0",
                "claude-haiku-4-5-20251001",
            ),
            ("anthropic/claude-haiku-4-5-20251001", "claude-haiku-4-5-20251001"),
        ],
    )
    def test_model_name(self, model_id, name):
        """A model id is compared without its provider, region or version."""
        assert _model_name(model_id) == name

    def test_get_available_bots(self, orchestrator):
        """Every bot with an evaluator is available."""
        assert set(orchestrator.get_available_bots()) == {
            "recommendation",
            "syllabus",
            "syllabus_canvas",
            "video_gpt",
            "tutor",
            "support",
        }

    def test_validate_bot_names(self, orchestrator, mock_stdout):
        """Unknown bot names are dropped with a warning."""
        assert orchestrator.validate_bot_names(
            ["recommendation", "invalid_bot", "syllabus"]
        ) == ["recommendation", "syllabus"]
        assert "invalid_bot" in _output(mock_stdout)


class TestDataset:
    """A run's cases as an Opik dataset, and each side's answers as its task."""

    def test_dataset_name_is_content_addressed(self):
        """The same cases name the same dataset; any change names another."""
        cases = [_case("Q1"), _case("Q2")]
        files = ["a/x.json", "b/y.json"]
        name = dataset_name("syllabus", files, cases)
        changed = _case("Q2")
        changed.expected_output = "A new expected answer"

        assert name.startswith("rag-eval-syllabus-x+y-")
        assert dataset_name("syllabus", files, [_case("Q1"), _case("Q2")]) == name
        assert dataset_name("syllabus", files, cases[:1]) != name
        assert dataset_name("syllabus", files, [cases[0], changed]) != name

    def test_item_leaves_out_the_expected_answer(self):
        """The pairwise judge sees the item, so the expected answer isn't in it."""
        case = _case("Q1")
        case.expected_output = "Expected"
        answer = _answer("model-a", "Q1")
        answer.expected_output = "Expected"

        assert dataset_item(case) == {
            "question": "Q1",
            "metadata": {"case_id": "f.json#Q1"},
            "case_id": "f.json#Q1",
        }
        # The metrics get it from the task's output
        assert answer_task([answer])(dataset_item(case)) == {
            "output": "model-a answer",
            "context": ["evidence"],
            "expected_output": "Expected",
        }
        assert LLM_ERROR_FIELD in answer_task([answer])(dataset_item(_case("Q2")))

    def test_a_follow_up_item_carries_the_conversation(self):
        """The judges see a follow-up's earlier turns, and the answer still pairs."""
        history = [
            {"role": "user", "content": "I want to learn quantum computing."},
            {"role": "assistant", "content": "What's your background?"},
        ]
        case = _case("Beginner.", "f.json#1")
        case.metadata["history"] = history
        answer = _answer("model-a", judge_input("Beginner.", history), "f.json#1")

        item = dataset_item(case)

        assert item["question"] == judge_input("Beginner.", history)
        assert answer_task([answer])(item)["output"] == "model-a answer"

    @pytest.mark.parametrize(
        ("bot_name", "correctness_only", "context"),
        [
            ("syllabus", True, ["The user's question: Q1", "evidence"]),
            # Not scored on hallucination, so its material is left alone
            ("recommendation", True, ["evidence"]),
            # The default metrics include others that read the material
            ("syllabus", False, ["evidence"]),
        ],
    )
    def test_hallucination_sees_the_question(
        self, orchestrator, bot_name, correctness_only, context
    ):
        """Facts from the question count as supported by the retrieved material."""
        config = orchestrator.create_evaluation_config(
            ["model-a"], JUDGE, correctness_only=correctness_only
        )
        answer = _answer("model-a")
        task = answer_task(
            [answer], question_in_context=_question_in_context(config, bot_name)
        )

        assert task(dataset_item(_case("Q1")))["context"] == context
        assert answer.retrieval_context == ["evidence"]


class TestRunEvaluation:
    """A run answers each side, then scores each side as an experiment."""

    @pytest.mark.usefixtures("bot")
    async def test_run_records_experiments(
        self, orchestrator, backend, scripted, mock_stdout
    ):
        """Each model is an experiment on one dataset, and its scores are recorded."""
        scripted(Correctness={"model-a answer": 0.9, "model-b answer": 0.4})
        config = orchestrator.create_evaluation_config(
            ["model-a", "model-b"], JUDGE, correctness_only=True
        )

        experiments = await orchestrator.run_evaluation(
            config, bot_names=["test_bot"], use_prompts=False
        )

        assert [e.side for e in experiments] == ["model-a", "model-b"]
        (dataset,) = backend.datasets.values()
        assert {
            backend.experiment_dataset_version(e.result.experiment_id)
            for e in experiments
        } == {f"{dataset.id}@v1"}
        scores = {
            side: record["scores"]
            for (_, _, side), record in orchestrator.answer_records.items()
        }
        assert scores == {
            "model-a": {CORRECTNESS: 0.9},
            "model-b": {CORRECTNESS: 0.4},
        }
        assert [(r["model"], r["success"]) for r in orchestrator.score_rows] == [
            ("model-a", True),
            ("model-b", False),
        ]
        output = _output(mock_stdout)
        assert "Thresholds (advisory):" in output
        assert "FAIL Correctness: mean 0.40, needs >= 0.70" in output
        assert not orchestrator.failures

    @pytest.mark.usefixtures("bot")
    async def test_experiment_config(self, orchestrator, backend, scripted):
        """An experiment records what was run, judged how, and where."""
        scripted(Correctness={"model-a answer": 0.9})
        config = orchestrator.create_evaluation_config(
            ["model-a"], JUDGE, correctness_only=True
        )

        (experiment,) = await orchestrator.run_evaluation(
            config, bot_names=["test_bot"], use_prompts=False
        )

        stored = backend.experiments[experiment.result.experiment_id]
        assert {"app:learn-ai", "rag_evaluation", "bot:test_bot"} <= stored.tags
        assert experiment.result.name == "rag_evaluation test_bot model-a"

    async def test_default_prompt_is_hashed(
        self, orchestrator, bot, backend, scripted, mocker
    ):
        """The bot's own prompt is hashed, so its experiment says which version ran."""
        scripted()
        run_experiment = mocker.spy(backend, "run_experiment")
        config = orchestrator.create_evaluation_config(["model-a"], JUDGE)

        await orchestrator.run_evaluation(
            config, bot_names=["test_bot"], use_prompts=False
        )

        (call,) = run_experiment.call_args_list
        digest = hashlib.sha256(b"the bot's own prompt").hexdigest()[:12]
        assert call.args[0].config["prompt_sha256"] == digest
        # The bot still builds its own prompt
        assert bot.evaluate_model.call_args.kwargs["instructions"] is None

    @pytest.mark.usefixtures("scripted")
    async def test_failed_answer_is_not_judged(self, orchestrator, bot, mocker):
        """A case whose answer failed is unscored, and not also a judge error."""
        bot.answers = {"Q1": "f.json#Q1", "Q2": "f.json#Q2"}
        bot.evaluate_model = AsyncMock(return_value=[_answer("model-a", "Q1")])
        metric = ScriptedMetric(CORRECTNESS, {"model-a answer": 0.9})
        mocker.patch.object(metric, "score", wraps=metric.score)
        mocker.patch(
            "ai_chatbots.evaluation.orchestrator.build_metrics",
            return_value=[AnsweredOnly(metric)],
        )
        config = orchestrator.create_evaluation_config(
            ["model-a"], JUDGE, correctness_only=True
        )

        (experiment,) = await orchestrator.run_evaluation(
            config, bot_names=["test_bot"], use_prompts=False
        )

        assert metric.score.call_count == 1
        failed = [
            score.failed for item in experiment.result.items for score in item.scores
        ]
        assert sorted(failed) == [False, True]
        assert not orchestrator.failures

    @pytest.mark.usefixtures("scripted")
    async def test_summary_agrees_with_the_threshold_report(
        self, bot, mocker, mock_stdout
    ):
        """An unscored answer fails the summary's metric, as it fails the report."""
        orchestrator = EvaluationOrchestrator(mock_stdout)
        bot.answers = {"Q1": "f.json#Q1", "Q2": "f.json#Q2"}
        bot.evaluate_model = AsyncMock(return_value=[_answer("model-a", "Q1")])
        mocker.patch(
            "ai_chatbots.evaluation.orchestrator.build_metrics",
            return_value=[
                AnsweredOnly(ScriptedMetric(CORRECTNESS, {"model-a answer": 0.9}))
            ],
        )
        config = orchestrator.create_evaluation_config(
            ["model-a"], JUDGE, correctness_only=True
        )

        await orchestrator.run_evaluation(
            config, bot_names=["test_bot"], use_prompts=False
        )

        output = _output(mock_stdout)
        assert (
            "FAIL Correctness: mean 0.90, needs >= 0.70 (1 scored, 1 unscored)"
            in output
        )
        assert "Correctness: 0.900 ❌ FAIL (1 unscored)" in output
        assert "✅ PASS" not in output

    @pytest.mark.usefixtures("bot")
    async def test_judge_error_is_a_failure(self, orchestrator, scripted):
        """A metric that raises is a judge error, and no score."""
        scripted(Correctness={"model-a answer": RuntimeError("throttled")})
        config = orchestrator.create_evaluation_config(
            ["model-a"], JUDGE, correctness_only=True
        )

        await orchestrator.run_evaluation(
            config, bot_names=["test_bot"], use_prompts=False
        )

        assert [(f.kind, f.case_id) for f in orchestrator.failures.items] == [
            ("judge error", "f.json#Q1")
        ]
        (record,) = orchestrator.answer_records.values()
        assert record["scores"] == {}
        assert orchestrator.score_rows[0]["score"] is None

    @pytest.mark.usefixtures("bot")
    async def test_not_applicable_is_not_a_failure(self, orchestrator, mocker):
        """A score that doesn't apply is no failure and no score, and says so."""
        metric = ScriptedMetric(CONTEXT_RELEVANCE, {})
        mocker.patch.object(
            metric,
            "score",
            return_value=Score(
                name=CONTEXT_RELEVANCE,
                value=0.0,
                reason="nothing was retrieved",
                not_applicable=True,
            ),
        )
        mocker.patch(
            "ai_chatbots.evaluation.orchestrator.build_metrics",
            return_value=[AnsweredOnly(metric)],
        )
        config = orchestrator.create_evaluation_config(["model-a"], JUDGE)

        await orchestrator.run_evaluation(
            config, bot_names=["test_bot"], use_prompts=False
        )

        assert not orchestrator.failures
        (record,) = orchestrator.answer_records.values()
        assert record["scores"] == {}
        (row,) = orchestrator.score_rows
        assert (row["score"], row["success"], row["error"]) == (None, False, None)
        assert (row["not_applicable"], row["reason"]) == (
            True,
            "nothing was retrieved",
        )

    async def test_disabled_backend_is_refused(self, orchestrator, backend, mocker):
        """With no Opik to record experiments, the run stops before answering."""
        mocker.patch.object(backend, "disabled_reason", return_value="Tracing is off")
        config = orchestrator.create_evaluation_config(["model-a"], JUDGE)

        with pytest.raises(ValueError, match="OL_LLM_EXPERIMENT_BACKEND=memory"):
            await orchestrator.run_evaluation(config, bot_names=["test_bot"])

    async def test_evaluator_error(self, orchestrator, bot, scripted):
        """An evaluator that raises stops the run."""
        scripted()
        bot.evaluate_model = AsyncMock(side_effect=Exception("Test error"))
        config = orchestrator.create_evaluation_config(["model-a"], JUDGE)

        with pytest.raises(RuntimeError, match="Test error"):
            await orchestrator.run_evaluation(config, bot_names=["test_bot"])

    async def test_unknown_bot(self, orchestrator, mock_stdout, mocker):
        """An unknown bot is skipped with a warning."""
        mocker.patch("ai_chatbots.evaluation.orchestrator.BOT_EVALUATORS", {})
        config = orchestrator.create_evaluation_config(["model-a"], JUDGE)

        assert await orchestrator.run_evaluation(config, bot_names=["nope"]) == []
        assert "Unknown bot 'nope'" in _output(mock_stdout)

    @pytest.mark.parametrize(
        ("prompt", "instructions"),
        [
            ({"name": "alt", "text": "my prompt"}, "my prompt"),
            ({"name": "langsmith_prompt"}, "langsmith text"),
        ],
    )
    async def test_prompts(  # noqa: PLR0913
        self, orchestrator, bot, scripted, mocker, prompt, instructions
    ):
        """An alternative prompt's text is its own, or LangSmith's for its name."""
        scripted()
        mocker.patch(
            "ai_chatbots.evaluation.orchestrator.load_json_with_settings",
            return_value={"test_bot": [prompt]},
        )
        langsmith = mocker.patch(
            "ai_chatbots.evaluation.orchestrator.get_langsmith_prompt",
            return_value="langsmith text",
        )
        config = orchestrator.create_evaluation_config(["model-a"], JUDGE)

        experiments = await orchestrator.run_evaluation(
            config, bot_names=["test_bot"], use_prompts=True
        )

        call = bot.evaluate_model.call_args_list[1]
        assert call.kwargs["prompt_label"] == prompt["name"]
        assert call.kwargs["instructions"] == instructions
        assert langsmith.called is ("text" not in prompt)
        assert [e.side for e in experiments] == [
            "model-a",
            f"model-a [{prompt['name']}]",
        ]

    async def test_data_file(self, orchestrator, bot, scripted, mocker):
        """The data file goes to the evaluator."""
        scripted()
        config = orchestrator.create_evaluation_config(["gpt-4"], JUDGE)
        mocker.patch(
            "ai_chatbots.evaluation.orchestrator.BOT_EVALUATORS",
            {"recommendation": (ResourceRecommendationBot, bot.evaluator_class)},
        )

        await orchestrator.run_evaluation(
            config,
            bot_names=["recommendation"],
            data_file="/path/to/custom_data.json",
        )

        bot.evaluator_class.assert_called_once_with(
            ResourceRecommendationBot,
            "recommendation",
            data_file="/path/to/custom_data.json",
            stdout=mocker.ANY,
            error_log_file=mocker.ANY,
        )

    @pytest.mark.parametrize(
        ("named", "recorded"), [(["test_bot"], True), (None, False)]
    )
    async def test_no_cases_loaded(self, orchestrator, bot, named, recorded):
        """A bot asked for by name that loads no cases is a failure."""
        bot.answers = {}
        config = orchestrator.create_evaluation_config(
            ["model-a", "model-b"], JUDGE, pairwise_only=True
        )

        await orchestrator.run_evaluation(
            config, bot_names=named, data_file="x.json", use_prompts=False
        )

        found = [(f.bot, f.kind, f.detail) for f in orchestrator.failures.items]
        assert found == (
            [("test_bot", "no cases loaded", "x.json")] if recorded else []
        )

    def test_record_answers(self, orchestrator):
        """Empty answers, search errors and blocked account calls are recorded."""
        empty, searched, blocked = (
            _answer("model-a", case_id=f"f#{i}") for i in range(3)
        )
        # Only a metadata comment: still empty
        empty.actual_output = '\n\n<!-- {"thread_id": "1"} -->\n\n'
        searched.metadata["search_errors"] = ["search_content_files"]
        blocked.metadata["blocked_account_calls"] = ["get_enrollments"]

        orchestrator._record_answers("syllabus", [empty, searched, blocked])  # noqa: SLF001

        assert [(f.kind, f.case_id) for f in orchestrator.failures.items] == [
            ("empty answer", "f#0"),
            ("search tool returned an error", "f#1"),
            ("account tool called without made-up records", "f#2"),
        ]
        record = next(iter(orchestrator.answer_records.values()))
        assert set(record["checks"]) == {"follow_up_offer"}
        # Each answer is saved with what the judge is shown
        saved = orchestrator.stdout.write.call_args.args[0]
        assert saved.startswith("ANSWER_JSON ")
        assert '"context": ["evidence"]' in saved


def _comparison(candidate, reference, outcomes, **skipped):
    """Build ol-llm's comparison of two experiments, one verdict per item."""
    return PairwiseComparison(
        metric="win_rate_vs_baseline",
        candidate=candidate.result.experiment_id,
        reference=reference.result.experiment_id,
        verdicts=tuple(
            PairVerdict(
                dataset_item_id=item.dataset_item_id,
                trace_id=item.trace_id,
                outcome=outcome,
                reason="because",
                orders_agreed=True,
            )
            for item, outcome in zip(candidate.result.items, outcomes, strict=False)
        ),
        **{
            kind: tuple(
                SkippedItem(dataset_item_id=item.dataset_item_id, reason="why")
                for item in candidate.result.items[len(outcomes) :]
            )
            for kind in skipped
        },
    )


@pytest.fixture
def pairwise_returns(orchestrator, mocker):
    """Make ol-llm's pairwise judge give these outcomes, item by item."""
    sides = []
    record_scores = orchestrator._record_scores  # noqa: SLF001

    def record(bot_name, config, experiment):
        sides.append(experiment)
        record_scores(bot_name, config, experiment)

    mocker.patch.object(orchestrator, "_record_scores", side_effect=record)

    def returns(outcomes, **skipped):
        def compare(candidate, reference, **_kwargs):
            return _comparison(
                next(e for e in sides if e.result is candidate),
                next(e for e in sides if e.result.experiment_id == reference),
                outcomes,
                **skipped,
            )

        return mocker.patch(
            "ai_chatbots.evaluation.orchestrator.judge_pairwise", side_effect=compare
        )

    return returns


class TestPairwise:
    """The pairwise judge is ol-llm's, comparing two sides' experiments."""

    async def test_pairwise_counts_wins(
        self, orchestrator, bot, scripted, pairwise_returns
    ):
        """Each other model is judged against the first, per prompt."""
        scripted()
        bot.answers = {f"Q{i}": f"f#{i}" for i in range(3)}
        judged = pairwise_returns(["win", "loss", "tie"])
        config = orchestrator.create_evaluation_config(
            ["model-a", "model-b"], JUDGE, pairwise_only=True
        )

        await orchestrator.run_evaluation(
            config, bot_names=["test_bot"], use_prompts=False, pairwise=True
        )

        assert judged.call_args.kwargs["answer_fields"] == ("output", "context")
        assert judged.call_args.kwargs["judge"] is config.judge
        assert orchestrator.pairwise_wins["test_bot"] == {
            ("model-b", "model-a"): {"win": 1, "loss": 1, "tie": 1},
        }
        # Only a baseline run keeps per-case winners
        assert orchestrator.pairwise_results == {}

    async def test_pairwise_counts_each_pair(
        self, orchestrator, bot, scripted, pairwise_returns, mock_stdout
    ):
        """With three models, each pair with the reference is counted on its own."""
        scripted()
        bot.answers = {f"Q{i}": f"f#{i}" for i in range(3)}
        pairwise_returns(["loss", "loss", "loss"])
        config = orchestrator.create_evaluation_config(
            ["model-a", "model-b", "model-c"], JUDGE, pairwise_only=True
        )

        await orchestrator.run_evaluation(
            config, bot_names=["test_bot"], use_prompts=False, pairwise=True
        )

        assert orchestrator.pairwise_wins["test_bot"] == {
            ("model-b", "model-a"): {"win": 0, "loss": 3, "tie": 0},
            ("model-c", "model-a"): {"win": 0, "loss": 3, "tie": 0},
        }
        output = _output(mock_stdout)
        assert "model-b against model-a (reference): 0 won, 3 lost, 0 tied" in output
        assert "model-c against model-a (reference): 0 won, 3 lost, 0 tied" in output

    @pytest.mark.usefixtures("bot")
    async def test_pairwise_judge_error_is_a_failure(
        self, orchestrator, scripted, mocker, mock_stdout
    ):
        """A pair whose judge raises is a failure; later pairs and bots still run."""
        scripted()
        registry = orchestration.BOT_EVALUATORS
        registry["other_bot"] = registry["test_bot"]
        judged = []

        def compare(candidate, reference, **_kwargs):
            judged.append(candidate.name)
            if len(judged) == 1:
                msg = "'NoneType' object has no attribute 'choices'"
                raise AttributeError(msg)
            return PairwiseComparison(
                metric="win_rate_vs_baseline",
                candidate=candidate.experiment_id,
                reference=reference,
                verdicts=(),
            )

        mocker.patch(
            "ai_chatbots.evaluation.orchestrator.judge_pairwise", side_effect=compare
        )
        config = orchestrator.create_evaluation_config(
            ["model-a", "model-b", "model-c"], JUDGE, pairwise_only=True
        )

        await orchestrator.run_evaluation(
            config,
            bot_names=["test_bot", "other_bot"],
            use_prompts=False,
            pairwise=True,
        )

        assert judged == [
            "rag_evaluation test_bot model-b",
            "rag_evaluation test_bot model-c",
            "rag_evaluation other_bot model-b",
            "rag_evaluation other_bot model-c",
        ]
        assert [
            (f.bot, f.kind, f.model, f.detail) for f in orchestrator.failures.items
        ] == [
            (
                "test_bot",
                "pairwise judge error",
                "model-b",
                "model-b against model-a: AttributeError: "
                "'NoneType' object has no attribute 'choices'",
            )
        ]
        assert "EVALUATION COMPLETE" in _output(mock_stdout)

    async def test_pairwise_skips_are_failures(
        self, orchestrator, bot, scripted, pairwise_returns
    ):
        """An unjudged item is a failure, named by its case."""
        scripted()
        bot.answers = {f"Q{i}": f"f#{i}" for i in range(3)}
        pairwise_returns(["win"], unjudged=True)
        config = orchestrator.create_evaluation_config(
            ["model-a", "model-b"], JUDGE, pairwise_only=True
        )

        await orchestrator.run_evaluation(
            config, bot_names=["test_bot"], use_prompts=False, pairwise=True
        )

        assert sorted((f.kind, f.case_id) for f in orchestrator.failures.items) == [
            ("pairwise judge error", "f#1"),
            ("pairwise judge error", "f#2"),
        ]

    async def test_missing_candidate_answer(
        self, orchestrator, bot, scripted, pairwise_returns
    ):
        """A candidate answer that failed is a missing answer, not a judge error."""
        scripted()
        bot.answers = {f"Q{i}": f"f#{i}" for i in range(2)}

        def answers(model, *_args, prompt_label="default", **_kwargs):
            found = [_answer(model, "Q0", "f#0", prompt_label)]
            if model == "model-a":
                found.append(_answer(model, "Q1", "f#1", prompt_label))
            return found

        bot.evaluate_model.side_effect = answers
        pairwise_returns(["win"], unjudged=True)
        config = orchestrator.create_evaluation_config(
            ["model-a", "model-b"], JUDGE, pairwise_only=True
        )

        await orchestrator.run_evaluation(
            config, bot_names=["test_bot"], use_prompts=False, pairwise=True
        )

        assert [(f.kind, f.case_id) for f in orchestrator.failures.items] == [
            ("pairwise skipped: an answer is missing", "f#1")
        ]

    @pytest.mark.usefixtures("bot")
    async def test_one_model_with_prompts_has_no_pairs(
        self, orchestrator, scripted, mocker
    ):
        """One model with two prompts has no other model to be judged against."""
        scripted()
        mocker.patch(
            "ai_chatbots.evaluation.orchestrator.load_json_with_settings",
            return_value={"test_bot": [{"name": "alt", "text": "Alt."}]},
        )
        judged = mocker.patch("ai_chatbots.evaluation.orchestrator.judge_pairwise")
        config = orchestrator.create_evaluation_config(
            ["model-a"], JUDGE, pairwise_only=True
        )

        await orchestrator.run_evaluation(
            config, bot_names=["test_bot"], use_prompts=True, pairwise=True
        )

        judged.assert_not_called()
        assert [f.kind for f in orchestrator.failures.items] == [
            "pairwise skipped: needs two or more models"
        ]

    @pytest.mark.usefixtures("bot")
    async def test_pairwise_needs_two_sides(self, orchestrator, scripted):
        """One model has nothing to be judged against."""
        scripted()
        config = orchestrator.create_evaluation_config(
            ["model-a"], JUDGE, pairwise_only=True
        )

        await orchestrator.run_evaluation(
            config, bot_names=["test_bot"], use_prompts=False, pairwise=True
        )

        assert [f.kind for f in orchestrator.failures.items] == [
            "pairwise skipped: needs two or more models"
        ]

    @pytest.mark.usefixtures("bot")
    @pytest.mark.parametrize(
        ("bot_name", "has_rule"), [("recommendation", True), ("test_bot", False)]
    )
    async def test_ask_first_rule(
        self, orchestrator, scripted, pairwise_returns, bot_name, has_rule
    ):
        """Only the recommendation judge is told when asking first is right."""
        scripted()
        # The bot fixture's registry, with the same evaluator as recommendation
        registry = orchestration.BOT_EVALUATORS
        registry["recommendation"] = registry["test_bot"]
        judged = pairwise_returns(["win"])
        config = orchestrator.create_evaluation_config(
            ["model-a", "model-b"], JUDGE, pairwise_only=True
        )

        await orchestrator.run_evaluation(
            config, bot_names=[bot_name], use_prompts=False, pairwise=True
        )

        criteria = judged.call_args.kwargs["criteria"]
        assert (RECOMMENDATION_PAIRWISE_CRITERIA in criteria) is has_rule

    def test_baseline_with_one_side_is_skipped(self, orchestrator, mocker):
        """A baseline run left with one side skips pairwise instead of failing."""
        config = orchestrator.create_evaluation_config(
            ["model-a"], JUDGE, pairwise_only=True
        )
        side = SideExperiment(
            side="model-a",
            model="model-a",
            prompt_label="default",
            result=mocker.Mock(),
        )

        orchestrator._run_pairwise("test_bot", [side], config, by_side=True)  # noqa: SLF001

        assert [f.kind for f in orchestrator.failures.items] == [
            "pairwise skipped: needs two or more models"
        ]


class TestBaseline:
    """A baseline run compares a candidate side with the baseline, case by case."""

    async def test_baseline_comparison(
        self, orchestrator, bot, scripted, pairwise_returns, mock_stdout
    ):
        """A baseline run answers once per side, with its prompt, then compares."""
        bot.answers = {f"Q{i}": f"f#{i}" for i in range(8)}
        scripted(Correctness={"model-a answer": 0.9, "model-b answer": 0.4})
        pairwise_returns(["loss"] * 8)

        await orchestrator.run_evaluation(
            orchestrator.create_evaluation_config(
                ["model-a", "model-b"], JUDGE, correctness_only=True
            ),
            bot_names=["test_bot"],
            baseline="model-a",
            candidate_prompt={"name": "short", "text": "Be short."},
            sample=0,
        )

        calls = bot.evaluate_model.call_args_list
        assert [(c.args[0], c.kwargs["instructions"]) for c in calls] == [
            ("model-a", None),
            ("model-b", "Be short."),
        ]
        output = _output(mock_stdout)
        for text in (
            "model-b [short] versus baseline model-a, 8 cases compared (loaded ",
            "pairwise: better 0, worse 8, same 0; p=0.008; 🚩 CLEARLY WORSE",
            "Correctness: better 0, worse 8, same 0",
            "↳ worse: f#0: Q0",
            "Regression found: clearly worse on pairwise, Correctness.",
        ):
            assert text in output
        assert "INCOMPLETE RUN" not in output

    async def test_baseline_ties_are_the_same(
        self, orchestrator, bot, scripted, pairwise_returns, mock_stdout
    ):
        """A model can be its own baseline, and a tie counts as the same."""
        bot.answers = {f"Q{i}": f"f#{i}" for i in range(8)}
        scripted()
        pairwise_returns(["tie"] * 8)

        await orchestrator.run_evaluation(
            orchestrator.create_evaluation_config(["model-a"], JUDGE),
            bot_names=["test_bot"],
            baseline="model-a",
            baseline_prompt={"name": "old", "text": "Old."},
            candidate_prompt={"name": "new", "text": "New."},
        )

        calls = bot.evaluate_model.call_args_list
        assert [(c.args[0], c.kwargs["instructions"]) for c in calls] == [
            ("model-a", "Old."),
            ("model-a", "New."),
        ]
        output = _output(mock_stdout)
        assert "model-a [new] versus baseline model-a [old], 8 cases" in output
        assert "pairwise: better 0, worse 0, same 8" in output


def _judge(messages, info: AgentInfo) -> ModelResponse:
    """Stand in for the judge: GEval steps as text, then each verdict."""
    if not info.output_tools:
        return ModelResponse(parts=[TextPart("Steps.")])
    tool = info.output_tools[0]
    properties = tool.parameters_json_schema["properties"]
    if "better" in properties:
        args = {"reason": "A is better.", "better": "A"}
    elif properties["reason"].get("type") == "array":
        args = {"score": 0.1, "reason": ["supported"]}
    else:
        args = {"score": 9, "reason": "matches"}
    return ModelResponse(parts=[ToolCallPart(tool.name, args)])


# An expected answer no other text in the run contains
EXPECTED_MARKER = "EXPECTED-a8d3f1: exams are 70 percent"


async def test_judged_through_ol_llm(orchestrator, bot, mock_stdout):
    """With the real metrics and pairwise judge, every verdict is an ol-llm call."""
    bot.load_cases.side_effect = lambda **_: [
        base.TestCaseSpec(
            question="Q1",
            expected_output=EXPECTED_MARKER,
            metadata={"case_id": "f.json#Q1"},
        )
    ]

    def answers(model, *_args, prompt_label="default", **_kwargs):
        answer = _answer(model, "Q1", "f.json#Q1", prompt_label)
        answer.expected_output = EXPECTED_MARKER
        return [answer]

    bot.evaluate_model.side_effect = answers
    config = orchestrator.create_evaluation_config(
        ["model-a", "model-b"], JUDGE, correctness_only=True
    )

    shown = []

    def judge(messages, info):
        shown.append(str(messages))
        return _judge(messages, info)

    with override_models(FunctionModel(judge)):
        experiments = await orchestrator.run_evaluation(
            config, bot_names=["test_bot"], use_prompts=False, pairwise=True
        )

    assert [
        {s.name: s.value for s in item.scores}
        for e in experiments
        for item in e.result.items
    ] == [{CORRECTNESS: 0.9}] * 2
    assert not orchestrator.failures
    # "A" in both orders: the orders disagree, so a tie
    assert orchestrator.pairwise_wins["test_bot"][("model-b", "model-a")]["tie"] == 1
    assert "All thresholds met." in _output(mock_stdout)
    # Correctness is shown the expected answer; the pairwise judge is not, under
    # any name
    assert any(
        "Expected answer (a rubric)" in s and EXPECTED_MARKER in s for s in shown
    )
    pairwise = [s for s in shown if "Answer A" in s]
    assert pairwise
    assert not any(EXPECTED_MARKER in s for s in pairwise)
