"""Unit tests for evaluation reporting classes."""

import tempfile
from pathlib import Path

import pandas as pd
import pytest
from ol_llm.evaluation import MetricOutcome, Threshold

from ai_chatbots.evaluation.base import RunFailures
from ai_chatbots.evaluation.reporting import (
    DualOutputWrapper,
    EvaluationReporter,
)


@pytest.fixture
def reporter(mock_stdout):
    """Create reporter for testing."""
    return EvaluationReporter(mock_stdout)


class TestDualOutputWrapper:
    """Test cases for DualOutputWrapper class."""

    def test_initialization_without_file(self, mocker):
        """Test DualOutputWrapper initialization without file."""
        stdout = mocker.Mock()
        wrapper = DualOutputWrapper(stdout, file_path=None)

        assert wrapper.stdout is stdout
        assert wrapper.file_path is None
        assert wrapper.file is None

    def test_initialization_with_file(self, mocker):
        """Test DualOutputWrapper initialization with file."""
        stdout = mocker.Mock()

        with tempfile.NamedTemporaryFile(mode="w", delete=False) as temp_file:
            temp_path = temp_file.name

            try:
                wrapper = DualOutputWrapper(stdout, file_path=temp_path)

                assert wrapper.stdout is stdout
                assert wrapper.file_path == temp_path
                assert wrapper.file is not None

                # Clean up
                wrapper.close()
            finally:
                Path(temp_path).unlink(missing_ok=True)

    def test_write_without_file(self, mocker):
        """Test write method without file output."""
        stdout = mocker.Mock()
        wrapper = DualOutputWrapper(stdout, file_path=None)

        wrapper.write("test message", style_func=None, ending=None)

        stdout.write.assert_called_once_with(
            "test message", style_func=None, ending=None
        )

    def test_write_with_file(self, mocker):
        """Test write method with file output."""
        stdout = mocker.Mock()

        with tempfile.NamedTemporaryFile(mode="w", delete=False) as temp_file:
            temp_path = temp_file.name

        try:
            wrapper = DualOutputWrapper(stdout, file_path=temp_path)

            wrapper.write("test message", ending="\n")

            # Verify stdout was called
            stdout.write.assert_called_once_with(
                "test message", style_func=None, ending="\n"
            )

            # Verify file content
            wrapper.close()
            with Path(temp_path).open("r") as f:
                content = f.read()
                assert "test message\n" in content

        finally:
            Path(temp_path).unlink(missing_ok=True)

    def test_context_manager(self, mocker):
        """Test DualOutputWrapper as context manager."""
        stdout = mocker.Mock()

        with tempfile.NamedTemporaryFile(mode="w", delete=False) as temp_file:
            temp_path = temp_file.name

        try:
            with DualOutputWrapper(stdout, file_path=temp_path) as wrapper:
                assert wrapper.file is not None
                wrapper.write("context test")

            with Path(temp_path).open("r") as f:
                content = f.read()
                assert "context test" in content

        finally:
            Path(temp_path).unlink(missing_ok=True)


class TestEvaluationReporter:
    """Test cases for EvaluationReporter."""

    @pytest.fixture
    def score_rows(self):
        """Rows as the orchestrator records them, one per answer and metric."""

        def row(bot, model, prompt, question, metric, score, **kwargs):  # noqa: PLR0913
            return {
                "bot": bot,
                "model": model,
                "prompt_label": prompt,
                "question": question,
                "case_id": f"f.json#{question}",
                "metric": metric,
                "score": score,
                "success": kwargs.get("success", True),
                "reason": kwargs.get("reason", ""),
                "error": None,
                "lower_is_better": False,
            }

        return [
            row("recommendation", "gpt-4", "default", "Courses?", "Helpfulness", 0.85),
            row(
                "recommendation",
                "gpt-4",
                "default",
                "Courses?",
                "answer_relevance_metric",
                0.45,
                success=False,
                reason="Answer was not relevant to the question",
            ),
            row("syllabus", "gpt-3.5", "#1", "Who teaches?", "Helpfulness", 0.75),
        ]

    def test_reporter_initialization(self, reporter, mock_stdout):
        """Test reporter initialization."""
        assert reporter.stdout == mock_stdout

    def test_create_results_dataframe(self, reporter, score_rows):
        """Test creation of results DataFrame."""
        df = reporter.create_results_dataframe(score_rows)

        assert isinstance(df, pd.DataFrame)
        assert len(df) == 3
        assert list(df.columns) == list(score_rows[0])

        # Check some values
        assert "recommendation" in df["bot"].values
        assert "syllabus" in df["bot"].values
        assert "gpt-4" in df["model"].values
        assert "gpt-3.5" in df["model"].values

    def test_summarize_per_bot_model(self, reporter, mock_stdout):
        """Test summary per bot and model."""
        # Create test DataFrame
        data = [
            {
                "bot": "recommendation",
                "model": "gpt-4",
                "prompt_label": "default",
                "metric": "ContextualRelevancy",
                "score": 0.85,
                "success": True,
                "reason": "",
            },
            {
                "bot": "recommendation",
                "model": "gpt-4",
                "prompt_label": "default",
                "metric": "AnswerRelevancy",
                "score": 0.45,
                "success": False,
                "reason": "Not relevant",
            },
            {
                "bot": "syllabus",
                "model": "gpt-3.5",
                "prompt_label": "#1",
                "metric": "ContextualRelevancy",
                "score": 0.75,
                "success": True,
                "reason": "",
            },
        ]
        df = pd.DataFrame(data)

        models = ["gpt-4", "gpt-3.5"]
        bot_names = ["recommendation", "syllabus"]

        reporter.summarize_per_bot_model(df, models, bot_names)

        # Verify stdout was called
        assert mock_stdout.write.call_count > 0

        # Check that bot names and models appear in output
        calls = [call[0][0] for call in mock_stdout.write.call_args_list]
        output_text = " ".join(calls)
        assert "RECOMMENDATION BOT" in output_text
        assert "SYLLABUS BOT" in output_text
        assert "gpt-4" in output_text
        assert "gpt-3.5" in output_text

    @pytest.mark.parametrize(
        ("threshold", "status"),
        [
            (Threshold(metric="m", minimum=0.7), "FAIL"),
            (Threshold(metric="m", maximum=0.7), "PASS"),
        ],
    )
    def test_summary_threshold_direction(
        self, reporter, mock_stdout, threshold, status
    ):
        """The summary shows the threshold report's result for the metric."""
        df = pd.DataFrame(
            [
                {
                    "bot": "tutor",
                    "model": "gpt-4",
                    "prompt_label": "default",
                    "metric": "m",
                    "score": 0.6,
                    "success": False,
                    "reason": "",
                }
            ]
        )

        outcome = MetricOutcome(threshold=threshold, mean=0.6, scored=1, unscored=0)

        reporter.summarize_per_bot_model(
            df, ["gpt-4"], ["tutor"], {("tutor", "gpt-4", "default"): {"m": outcome}}
        )

        output = " ".join(c[0][0] for c in mock_stdout.write.call_args_list)
        assert f"m: 0.600 ✅ {status}" in output or f"m: 0.600 ❌ {status}" in output

    def test_model_comparison(self, reporter, mock_stdout):
        """Test model comparison functionality."""
        data = [
            {"model": "gpt-4", "metric": "ContextualRelevancy", "score": 0.85},
            {"model": "gpt-4", "metric": "AnswerRelevancy", "score": 0.45},
            {"model": "gpt-3.5", "metric": "ContextualRelevancy", "score": 0.75},
            {"model": "gpt-3.5", "metric": "AnswerRelevancy", "score": 0.65},
        ]
        df = pd.DataFrame(data)

        reporter.model_comparison(df)

        # Verify output was generated
        assert mock_stdout.write.call_count > 0

        calls = [call[0][0] for call in mock_stdout.write.call_args_list]
        output_text = " ".join(calls)
        assert "MODEL COMPARISON" in output_text
        assert "ContextualRelevancy" in output_text
        assert "AnswerRelevancy" in output_text

    def test_overall_performance(self, reporter, mock_stdout):
        """Test overall performance calculation."""
        data = [
            {
                "model": "gpt-4",
                "prompt_label": "default",
                "metric": "ContextualRelevancy",
                "score": 0.85,
            },
            {
                "model": "gpt-4",
                "prompt_label": "#1",
                "metric": "AnswerRelevancy",
                "score": 0.45,
            },
            {
                "model": "gpt-3.5",
                "prompt_label": "default",
                "metric": "ContextualRelevancy",
                "score": 0.75,
            },
            {
                "model": "gpt-3.5",
                "prompt_label": "#1",
                "metric": "AnswerRelevancy",
                "score": 0.65,
            },
        ]
        df = pd.DataFrame(data)

        reporter.overall_performance(df)

        # Verify output was generated
        assert mock_stdout.write.call_count > 0

        calls = [call[0][0] for call in mock_stdout.write.call_args_list]
        output_text = " ".join(calls)
        assert "OVERALL PERFORMANCE" in output_text
        assert "gpt-4" in output_text
        assert "gpt-3.5" in output_text

    def test_detailed_results(self, reporter, mock_stdout):
        """Test detailed results display."""
        data = [
            {
                "bot": "recommendation",
                "model": "gpt-4",
                "prompt_label": "default",
                "question": "Test question",
                "metric": "ContextualRelevancy",
                "score": 0.85,
                "success": True,
                "reason": "",
            },
            {
                "bot": "recommendation",
                "model": "gpt-4",
                "prompt_label": "default",
                "question": "Test question",
                "metric": "AnswerRelevancy",
                "score": 0.45,
                "success": False,
                "reason": "Failed",
            },
        ]
        df = pd.DataFrame(data)

        models = ["gpt-4"]
        bot_names = ["recommendation"]

        reporter.detailed_results(df, models, bot_names)

        # Verify output was generated
        assert mock_stdout.write.call_count > 0

        calls = [call[0][0] for call in mock_stdout.write.call_args_list]
        output_text = " ".join(calls)
        assert "DETAILED RESULTS" in output_text
        assert "RECOMMENDATION BOT" in output_text
        assert "Test question" in output_text

    def test_generate_report(self, reporter, score_rows, mock_stdout):
        """Test complete report generation."""
        models = ["gpt-4", "gpt-3.5"]
        bot_names = ["recommendation", "syllabus"]

        reporter.generate_report(
            score_rows,
            models,
            bot_names,
            evaluation_model="gpt-4o-mini",
            metric_names=["Helpfulness", "answer_relevance_metric"],
        )

        # Verify report sections were generated
        assert mock_stdout.write.call_count > 0

        calls = [call[0][0] for call in mock_stdout.write.call_args_list]
        output_text = " ".join(calls)

        # Check for report sections
        assert "RAG EVALUATION REPORT" in output_text
        assert "RUN CONFIGURATION" in output_text
        assert "SUMMARY BY BOT, MODEL, PROMPT" in output_text
        assert "MODEL COMPARISON" in output_text
        assert "PROMPT COMPARISON" in output_text
        assert "OVERALL PERFORMANCE" in output_text
        assert "COMPOSITE LEADERBOARD" in output_text
        assert "DETAILED RESULTS" in output_text

    def test_empty_dataframe_handling(self, reporter):
        """Test handling of empty DataFrames."""
        df = pd.DataFrame()
        models = []
        bot_names = []

        # These should not crash with empty data
        reporter.summarize_per_bot_model(df, models, bot_names)
        reporter.model_comparison(df)
        reporter.overall_performance(df)
        reporter.detailed_results(df, models, bot_names)

    def test_run_manifest(self, reporter, mock_stdout):
        """Test run manifest displays configuration."""
        reporter.run_manifest(
            ["gpt-4o", "claude-3"],
            ["recommendation", "syllabus"],
            evaluation_model="gpt-4o-mini",
            metric_names=["Faithfulness", "Hallucination", "AnswerRelevancy"],
            metric_thresholds={
                "hallucination_metric": Threshold(
                    metric="hallucination_metric", maximum=0.3
                )
            },
            use_prompts=True,
        )

        calls = [call[0][0] for call in mock_stdout.write.call_args_list]
        output_text = " ".join(calls)
        assert "RUN CONFIGURATION" in output_text
        assert "gpt-4o" in output_text
        assert "claude-3" in output_text
        assert "gpt-4o-mini" in output_text
        assert "recommendation" in output_text
        assert "hallucination_metric <= 0.30" in output_text
        assert "Prompt sweep: enabled" in output_text

    def test_run_manifest_prompts_disabled(self, reporter, mock_stdout):
        """Test run manifest shows prompts disabled."""
        reporter.run_manifest(
            ["gpt-4o"],
            ["tutor"],
            evaluation_model="gpt-4o-mini",
            metric_names=["AnswerRelevancy"],
            use_prompts=False,
        )

        calls = [call[0][0] for call in mock_stdout.write.call_args_list]
        output_text = " ".join(calls)
        assert "Prompt sweep: disabled" in output_text

    def test_composite_leaderboard_default_weights(self, reporter, mock_stdout):
        """Test composite leaderboard with equal (default) weights."""
        data = [
            {
                "bot": "recommendation",
                "model": "gpt-4",
                "metric": "Faithfulness",
                "score": 0.9,
            },
            {
                "bot": "recommendation",
                "model": "gpt-4",
                "metric": "AnswerRelevancy",
                "score": 0.8,
            },
            {
                "bot": "recommendation",
                "model": "gpt-3.5",
                "metric": "Faithfulness",
                "score": 0.7,
            },
            {
                "bot": "recommendation",
                "model": "gpt-3.5",
                "metric": "AnswerRelevancy",
                "score": 0.6,
            },
        ]
        df = pd.DataFrame(data)

        reporter.composite_leaderboard(df)

        calls = [call[0][0] for call in mock_stdout.write.call_args_list]
        output_text = " ".join(calls)
        assert "COMPOSITE LEADERBOARD" in output_text
        assert "gpt-4" in output_text
        assert "recommendation" in output_text
        assert "equal (default)" in output_text

    def test_composite_leaderboard_custom_weights(self, reporter, mock_stdout):
        """Test composite leaderboard with custom metric weights."""
        data = [
            {
                "bot": "recommendation",
                "model": "gpt-4",
                "metric": "Faithfulness",
                "score": 0.9,
            },
            {
                "bot": "recommendation",
                "model": "gpt-4",
                "metric": "AnswerRelevancy",
                "score": 0.4,
            },
            {
                "bot": "recommendation",
                "model": "gpt-3.5",
                "metric": "Faithfulness",
                "score": 0.5,
            },
            {
                "bot": "recommendation",
                "model": "gpt-3.5",
                "metric": "AnswerRelevancy",
                "score": 0.9,
            },
        ]
        df = pd.DataFrame(data)

        reporter.composite_leaderboard(
            df,
            metric_weights={"Faithfulness": 3.0, "AnswerRelevancy": 1.0},
        )

        calls = [call[0][0] for call in mock_stdout.write.call_args_list]
        output_text = " ".join(calls)
        assert "COMPOSITE LEADERBOARD" in output_text
        assert "Metric weights used" in output_text

    def test_composite_leaderboard_with_hallucination(self, reporter, mock_stdout):
        """A lower-is-better metric ranks its lowest mean first."""
        data = [
            {
                "bot": "recommendation",
                "model": "gpt-4",
                "metric": "hallucination_metric",
                "score": 0.9,
                "lower_is_better": True,
            },
            {
                "bot": "recommendation",
                "model": "gpt-3.5",
                "metric": "hallucination_metric",
                "score": 0.5,
                "lower_is_better": True,
            },
        ]
        df = pd.DataFrame(data)

        reporter.composite_leaderboard(df)
        reporter.model_comparison(df)

        calls = [call[0][0] for call in mock_stdout.write.call_args_list]
        assert any("1. gpt-3.5 / recommendation: 0.500" in c for c in calls)
        assert any("2. gpt-4 / recommendation: 0.100" in c for c in calls)
        # The mean as scored, the lowest first
        assert any("1. gpt-3.5: 0.500" in c for c in calls)

    def test_composite_leaderboard_empty_df(self, reporter, mock_stdout):
        """Test composite leaderboard handles empty DataFrame."""
        df = pd.DataFrame()
        reporter.composite_leaderboard(df)

        calls = [call[0][0] for call in mock_stdout.write.call_args_list]
        output_text = " ".join(calls)
        assert "No data for composite leaderboard" in output_text


def _row(model, metric, score, *, error=None, question="How is this graded?"):
    return {
        "bot": "syllabus",
        "model": model,
        "prompt_label": "default",
        "question": question,
        "case_id": "f#1",
        "metric": metric,
        "score": score,
        "success": error is None,
        "reason": "",
        "error": error,
        "lower_is_better": False,
    }


def _not_applicable_row(model, metric, question="What should I study?"):
    return _row(model, metric, None, question=question) | {
        "success": False,
        "reason": "nothing was retrieved",
        "not_applicable": True,
    }


def _output(stdout):
    return "\n".join(str(c.args[0]) for c in stdout.write.call_args_list)


def test_end_to_end_reporting(reporter, mock_stdout):
    """Every section of the report is written."""
    reporter.generate_report(
        [_row("gpt-4", "Helpfulness", 0.85)], ["gpt-4"], ["syllabus"]
    )

    output = _output(mock_stdout)
    for section in (
        "RAG EVALUATION REPORT",
        "RUN CONFIGURATION",
        "SUMMARY BY BOT, MODEL, PROMPT",
        "MODEL COMPARISON",
        "PROMPT COMPARISON",
        "OVERALL PERFORMANCE",
        "COMPOSITE LEADERBOARD",
        "DETAILED RESULTS",
    ):
        assert section in output


def test_judge_error_is_not_a_score(reporter, mock_stdout):
    """A judge error is left out of scores; nothing judged shows "not judged"."""
    rows = [
        _row("model-a", "Correctness", None, error="timed out"),
        _row("model-a", "Helpfulness", 0.8),
        _row("model-b", "Correctness", 0.9),
        _row("model-b", "Helpfulness", 0.6),
    ]

    reporter.generate_report(
        rows, ["model-a", "model-b"], ["syllabus"], use_prompts=False
    )

    output = _output(mock_stdout)
    assert "1/1 judged metric checks passed, 1 judge errors" in output
    assert "Correctness: not judged" in output
    assert "model-a: not judged" in output
    assert "model-a: 0.000" not in output
    assert "judge error: timed out" in output
    # The composite for model-a uses only the metric it was judged on
    assert "model-a / syllabus: 0.800" in output


def test_not_applicable_is_neither_a_score_nor_an_error(reporter, mock_stdout):
    """A score that doesn't apply is counted apart, and shown as such."""
    rows = [
        _row("model-a", "ContextRelevance", 0.8),
        _not_applicable_row("model-a", "ContextRelevance"),
        _not_applicable_row("model-a", "Helpfulness"),
    ]

    threshold = Threshold(metric="ContextRelevance", minimum=0.5)
    outcome = MetricOutcome(
        threshold=threshold, mean=0.8, scored=1, unscored=0, not_applicable=1
    )

    reporter.generate_report(
        rows,
        ["model-a"],
        ["syllabus"],
        use_prompts=False,
        threshold_outcomes={
            ("syllabus", "model-a", "default"): {"ContextRelevance": outcome}
        },
    )

    output = _output(mock_stdout)
    assert "1/1 judged metric checks passed, 2 not applicable)" in output
    assert "judge errors" not in output
    assert "ContextRelevance: 0.800 ✅ PASS (1 not applicable)" in output
    assert "Helpfulness: not applicable" in output
    assert "⏭️ ContextRelevance: not applicable: nothing was retrieved" in output
    assert "model-a / syllabus: 0.800" in output


@pytest.mark.parametrize("failed", [True, False])
def test_failures_section_and_banner(reporter, mock_stdout, failed):
    """Every failure is listed and the run marked incomplete; a clean run isn't."""
    failures = RunFailures()
    if failed:
        failures.add(
            "syllabus",
            "search tool returned an error",
            question="How is this graded?",
            case_id="f#3",
            model="model-a",
            prompt_label="default",
            detail="search_content_files",
        )

    reporter.generate_report(
        [], ["model-a"], ["syllabus"], use_prompts=False, failures=failures
    )

    output = _output(mock_stdout)
    for text in (
        "INCOMPLETE RUN: 1 things could not be measured",
        "syllabus / model-a: search tool returned an error: 1",
        "(search_content_files): f#3 How is this graded?",
    ):
        assert (text in output) is failed


def test_code_checks_section(reporter, mock_stdout):
    """Code check failures and no-tool answers are counted per model."""
    records = [
        {
            "bot": "syllabus",
            "model": "model-a",
            "prompt_label": "default",
            "checks": {"follow_up_offer": ["Want more?"], "bare_url": []},
            "tool_call_count": 0,
        },
        {
            "bot": "syllabus",
            "model": "model-a",
            "prompt_label": "default",
            "checks": {"follow_up_offer": [], "bare_url": []},
            "tool_call_count": 2,
        },
    ]
    reporter.code_checks(records)
    assert (
        "syllabus / model-a: 2 answers; failed: bare_url 0, follow_up_offer 1; "
        "no tool call: 1"
    ) in _output(mock_stdout)
