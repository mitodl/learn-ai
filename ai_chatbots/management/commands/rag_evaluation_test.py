"""Tests for the rag_evaluation command's flag rules."""

from pathlib import Path

import pytest
from django.core.management import CommandError, call_command

from ai_chatbots.evaluation.evaluators import BOT_EVALUATORS
from ai_chatbots.evaluation.gates import GATES
from ai_chatbots.evaluation.metrics import DEFAULT_JUDGE_MODEL, MetricMode
from ai_chatbots.evaluation.orchestrator import EvaluationOrchestrator, _bot_metrics
from ai_chatbots.factories import LLMModelFactory
from ai_chatbots.models import LLMModel

pytestmark = pytest.mark.django_db

# A gate judged on a handful of cases says little about the bot
MIN_GATE_CASES = 10


@pytest.fixture
def run_evaluation(mocker):
    """Keep the command from generating or judging anything."""
    return mocker.patch(
        "ai_chatbots.management.commands.rag_evaluation."
        "EvaluationOrchestrator.run_evaluation",
        new=mocker.AsyncMock(),
    )


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ("--models a,b --baseline c", "exactly one other model"),
        (
            "--models a,b --baseline a --pairwise-only --prompts --bots syllabus",
            "one prompt per side",
        ),
        (
            "--models a,b --baseline a --candidate-prompt x",
            "need --baseline and one bot",
        ),
        ("--models a,b --pairwise-only --correctness-only", "can't be combined"),
        ("--models a,a --baseline a", "name the same model"),
        (
            "--models a --baseline a --bots syllabus "
            "--baseline-prompt x/p.txt --candidate-prompt y/p.txt",
            "name the same model",
        ),
        ("--models a,b --data-file x/c.json,y/c.json", "names must differ"),
        ("--models a --pairwise-only", "--pairwise-only needs two"),
    ],
)
def test_refused_flags(run_evaluation, args, message):
    """Flag combinations without a meaningful result are refused."""
    with pytest.raises(CommandError, match=message):
        call_command("rag_evaluation", *args.split())
    run_evaluation.assert_not_called()


@pytest.mark.parametrize(
    ("args", "sample"),
    [
        ("--baseline a --bots syllabus", None),
        ("--baseline a --pairwise-only --bots syllabus --sample 0", 0),
        ("--pairwise", None),
        ("--baseline a --bots tutor", None),
    ],
)
def test_defaults(run_evaluation, args, sample):
    """Every case runs unless --sample says; the judge is the default judge."""
    call_command("rag_evaluation", "--models", "a,b", *args.split())
    kwargs = run_evaluation.call_args.kwargs
    assert kwargs["sample"] == sample
    # A baseline run always judges pairwise
    assert kwargs["pairwise"] or kwargs["baseline"]
    config = run_evaluation.call_args.args[0]
    assert config.evaluation_model == DEFAULT_JUDGE_MODEL
    assert config.judge.use_case.name == "eval-judge"
    assert ("TutoringQuality" in config.metric_thresholds) == ("tutor" in args)
    # A comparison with no metric flag judges pairwise only, tutor aside
    assert config.pairwise_only == ("syllabus" in args)


def test_enabled_models_in_id_order(run_evaluation):
    """Without --models, the enabled models run sorted, so the reference is fixed."""
    LLMModel.objects.update(enabled=False)
    for litellm_id in ("m-c", "m-a", "m-b"):
        LLMModelFactory.create(litellm_id=litellm_id, enabled=True)
    LLMModelFactory.create(litellm_id="m-0", enabled=False)

    call_command("rag_evaluation", "--pairwise")

    assert run_evaluation.call_args.args[0].models == ["m-a", "m-b", "m-c"]


def test_baseline_joins_models(run_evaluation):
    """--models can name just the candidate."""
    call_command(
        "rag_evaluation", "--models", "b", "--baseline", "a", "--bots", "syllabus"
    )
    assert run_evaluation.call_args.args[0].models == ["a", "b"]


def test_baseline_same_model_two_prompts(run_evaluation, tmp_path):
    """One model can be its own baseline when the sides' prompts differ."""
    for name in ("old", "new"):
        (tmp_path / f"{name}.txt").write_text(f"{name} prompt")
    call_command(
        "rag_evaluation",
        *f"--models a --baseline a --bots syllabus --baseline-prompt {tmp_path}/old.txt "
        f"--candidate-prompt {tmp_path}/new.txt".split(),
    )
    kwargs = run_evaluation.call_args.kwargs
    assert run_evaluation.call_args.args[0].models == ["a"]
    assert (kwargs["baseline_prompt"]["name"], kwargs["candidate_prompt"]["name"]) == (
        "old",
        "new",
    )


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("Be brief.", "needs {problem_statement}"),
        ('{"problem": "Be brief."}', "Unknown tutor prompts"),
    ],
)
def test_tutor_side_prompt_refused(run_evaluation, tmp_path, text, message):
    """A tutor prompt it can't use is refused before anything runs."""
    (tmp_path / "p.txt").write_text(text)
    with pytest.raises(CommandError, match=message):
        call_command(
            "rag_evaluation",
            *f"--models a,b --baseline a --bots tutor --candidate-prompt {tmp_path}/p.txt".split(),
        )
    run_evaluation.assert_not_called()


@pytest.mark.parametrize("bot_name", sorted(GATES))
def test_gate_declarations(mock_stdout, bot_name):
    """A gate has one threshold per metric its bot is scored on, and its files."""
    gate = GATES[bot_name]
    config = EvaluationOrchestrator(mock_stdout).create_evaluation_config(
        [gate.model(bot_name)],
        gate.judge_model,
        correctness_only=gate.metric_mode == MetricMode.correctness,
        require_expected=gate.metric_mode == MetricMode.require_expected,
        tutor_rubric=gate.metric_mode == MetricMode.tutor_rubric,
    )

    assert {m.name for m in _bot_metrics(config, bot_name)} == {
        t.metric for t in gate.thresholds
    }
    assert gate.mode == "advisory"
    assert all(Path(f).exists() for f in gate.data_files)


@pytest.mark.parametrize("bot_name", sorted(GATES))
def test_gate_cases_load(bot_name):
    """Every case in a gate's files is valid for its bot, and enough load to judge."""
    gate = GATES[bot_name]
    bot_class, evaluator_class = BOT_EVALUATORS[bot_name]
    evaluator = evaluator_class(bot_class, bot_name, data_file=list(gate.data_files))
    in_files = []
    for data_file in gate.data_files:
        evaluator.data_file = data_file
        in_files.extend(evaluator.load_test_cases())

    cases = evaluator.load_cases(
        require_reference=gate.metric_mode
        in (MetricMode.correctness, MetricMode.require_expected)
    )

    assert all(evaluator.validate_test_case(case) for case in in_files)
    assert len(cases) >= MIN_GATE_CASES


def test_gate_runs_each_bot(run_evaluation):
    """--gate runs each bot's declared cases and metrics on its default model."""
    run_evaluation.return_value = []
    call_command("rag_evaluation", "--gate", "--bots", "syllabus,tutor")

    (syllabus, tutor) = run_evaluation.call_args_list
    assert syllabus.kwargs["bot_names"] == ["syllabus"]
    assert syllabus.kwargs["data_file"] == list(GATES["syllabus"].data_files)
    assert syllabus.kwargs["use_prompts"] is False
    assert syllabus.args[0].metric_mode == MetricMode.correctness
    assert set(syllabus.args[0].metric_thresholds) == {
        t.metric for t in GATES["syllabus"].thresholds
    }
    assert tutor.args[0].metric_mode == MetricMode.tutor_rubric


def test_gates_log_errors_to_their_own_files(run_evaluation):
    """Each run starts its error log afresh, so each gate logs to its own file."""
    run_evaluation.return_value = []
    call_command(
        "rag_evaluation",
        "--gate",
        "--bots",
        "syllabus,tutor",
        "--error-log-file",
        "logs/errors.log",
    )

    assert [c.kwargs["error_log_file"] for c in run_evaluation.call_args_list] == [
        "logs/errors_syllabus.log",
        "logs/errors_tutor.log",
    ]


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ("--gate --models a", "takes only --bots"),
        ("--gate --correctness-only", "takes only --bots"),
        ("--gate --eval_model openai:gpt-5.4", "takes only --bots"),
        ("--gate --bots nope", "No gate is declared for nope"),
    ],
)
def test_gate_refused_flags(run_evaluation, args, message):
    """A gate declares what it runs, so other choices are refused."""
    with pytest.raises(CommandError, match=message):
        call_command("rag_evaluation", *args.split())
    run_evaluation.assert_not_called()
