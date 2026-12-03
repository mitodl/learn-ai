"""Run RAG evaluations using the new evaluation framework."""

from contextlib import contextmanager
from pathlib import Path

from asgiref.sync import async_to_sync
from django.core.management import BaseCommand, CommandError
from ol_llm.evaluation import EvaluationGateError, check_thresholds

from ai_chatbots.evaluation.base import SAMPLE_SEED
from ai_chatbots.evaluation.evaluators import BOT_EVALUATORS, tutor_prompt_overrides
from ai_chatbots.evaluation.gates import GATES
from ai_chatbots.evaluation.metrics import DEFAULT_JUDGE_MODEL, MetricMode
from ai_chatbots.evaluation.orchestrator import EvaluationOrchestrator
from ai_chatbots.evaluation.reporting import DualOutputWrapper
from ai_chatbots.models import LLMModel


class Command(BaseCommand):
    """Run RAG evaluations."""

    help = "Run RAG evaluations using the new evaluation framework"

    def add_arguments(self, parser):
        """Add command arguments."""
        parser.add_argument(
            "--models",
            dest="models",
            required=False,
            help="Specify the models to test",
            default="",
        )
        parser.add_argument(
            "--eval_model",
            dest="eval_model",
            required=False,
            help=(
                f"The judge model, in the ol-llm catalog's provider:model form "
                f"(default: {DEFAULT_JUDGE_MODEL}). It must not be one of the "
                "models under test."
            ),
            default=DEFAULT_JUDGE_MODEL,
        )
        parser.add_argument(
            "--bots",
            dest="bots",
            required=False,
            help="Specify the bots to test",
            default="",
        )
        parser.add_argument(
            "--data-file",
            dest="data_file",
            required=False,
            help="The data file to use, or several separated by commas",
            default=None,
        )
        parser.add_argument(
            "--prompts",
            dest="prompts",
            action="store_true",
            help="Include alternative prompts in addition to default prompts",
        )
        parser.add_argument(
            "--prompts-file",
            dest="prompts_file",
            required=False,
            help="Specify the prompts file to use",
            default=None,
        )
        parser.add_argument(
            "--output-file",
            dest="output_file",
            required=False,
            help="Specify a file to save the evaluation report (in addition to "
            "console output)",
            default=None,
        )
        parser.add_argument(
            "--max-concurrent",
            dest="max_concurrent",
            required=False,
            type=int,
            help=(
                "Maximum number of test cases to answer, and to score, in "
                "parallel (default: 1)"
            ),
            default=1,
        )
        parser.add_argument(
            "--error-log-file",
            dest="error_log_file",
            required=False,
            help=(
                "Specify a file to save error logs (default: rag_evaluation_errors.log)"
            ),
            default="rag_evaluation_errors.log",
        )
        parser.add_argument(
            "--require-expected",
            dest="require_expected",
            action="store_true",
            help=(
                "Use metrics that require curated expected answers "
                "(context precision and recall). Without this flag, "
                "reference-free metrics are used (hallucination, answer "
                "relevance, context relevance, Helpfulness) that evaluate "
                "quality without expected answers."
            ),
        )
        parser.add_argument(
            "--correctness-only",
            dest="correctness_only",
            action="store_true",
            help=(
                "Judge answers against their curated expected answers, plus "
                "hallucination against the retrieved material for the syllabus "
                "and video bots.  Use this to compare two versions of the code: "
                "the other metrics score answers against the retrieval "
                "context, so they penalize an answer that needed fewer tool "
                "calls, or none."
            ),
        )
        parser.add_argument(
            "--pairwise",
            dest="pairwise",
            action="store_true",
            help=(
                "Also ask the judge whether each model answered each question "
                "better than the first model, without an expected answer.  "
                "Needs two or more models."
            ),
        )
        parser.add_argument(
            "--pairwise-only",
            action="store_true",
            help="Judge only pairwise, for cases without expected answers",
        )
        parser.add_argument(
            "--baseline",
            help="Compare the other model in --models with this one; give a verdict",
        )
        parser.add_argument(
            "--baseline-prompt", help="A text file with the baseline's prompt"
        )
        parser.add_argument(
            "--candidate-prompt", help="A text file with the candidate's prompt"
        )
        parser.add_argument(
            "--sample",
            type=int,
            help="Judge a seeded sample of this many cases per bot (default: all)",
        )
        parser.add_argument("--seed", type=int, default=SAMPLE_SEED)
        parser.add_argument(
            "--gate",
            action="store_true",
            help=(
                "Run each bot's declared evaluation gate (ai_chatbots/evaluation/"
                "gates.py) on its default model and prompt; --bots picks the bots"
            ),
        )

    def _check_options(self, options: dict, models: list[str]) -> None:
        """Refuse flag combinations without a meaningful result."""
        if options["pairwise_only"] and (
            options["correctness_only"] or options["require_expected"]
        ):
            msg = "--pairwise-only can't be combined with other metric modes"
            raise CommandError(msg)
        side_prompts = options["baseline_prompt"] or options["candidate_prompt"]
        if side_prompts and not (
            options["baseline"] and options["bots"] in BOT_EVALUATORS
        ):
            msg = "--baseline-prompt and --candidate-prompt need --baseline and one bot"
            raise CommandError(msg)
        names = [Path(f).name for f in (options["data_file"] or "").split(",") if f]
        if len(names) != len(set(names)):
            msg = "--data-file names must differ: eval cases are named by file"
            raise CommandError(msg)
        baseline = options["baseline"]
        if options["pairwise_only"] and len(models) < 2 and not baseline:  # noqa: PLR2004
            msg = "--pairwise-only needs two or more models"
            raise CommandError(msg)
        if baseline:
            if len(models) > 2:  # noqa: PLR2004
                msg = "--baseline needs exactly one other model in --models"
                raise CommandError(msg)
            # One model on both sides: only the prompts can differ
            labels = {
                Path(options[f"{side}_prompt"] or "default").stem
                for side in ("baseline", "candidate")
            }
            if len(models) == 1 and len(labels) == 1:
                msg = (
                    "--baseline and --models name the same model; give the sides "
                    "different --baseline-prompt and --candidate-prompt files"
                )
                raise CommandError(msg)
            if options["prompts"] or options["prompts_file"]:
                msg = (
                    "--baseline runs one prompt per side; use --baseline-prompt "
                    "or --candidate-prompt instead of --prompts"
                )
                raise CommandError(msg)

    def _tutor_rubric(self, options: dict) -> bool:
        """Tutor alone, with no other metric mode, is judged on TutoringQuality."""
        modes = ("pairwise_only", "correctness_only", "require_expected")
        return options["bots"] == "tutor" and not any(options[m] for m in modes)

    def _side_prompt(self, path: str | None, bot: str) -> dict | None:
        """
        Read a side's prompt file; the file name labels it. For tutor, a JSON
        file maps prompt names to text; other text is the tutor_problem prompt.
        """
        if path is None:
            return None
        text = Path(path).read_text(encoding="utf-8")
        if not text.strip():
            msg = f"{path} is empty"
            raise CommandError(msg)
        if bot == "tutor":
            try:
                tutor_prompt_overrides(text)
            except ValueError as error:
                msg = f"{path}: {error}"
                raise CommandError(msg) from error
        return {"name": Path(path).stem, "text": text}

    def _run_gates(self, options: dict, stdout) -> None:
        """Run each named bot's gate (every gated bot by default), one at a time."""
        unchosen = ("models", "data_file", "baseline", "sample", "prompts_file")
        prompts = ("prompts", "baseline_prompt", "candidate_prompt")
        modes = ("correctness_only", "require_expected", "pairwise", "pairwise_only")
        changed = (
            options["eval_model"] != DEFAULT_JUDGE_MODEL
            or options["seed"] != SAMPLE_SEED
        )
        if changed or any(options[o] for o in (*unchosen, *prompts, *modes)):
            msg = (
                "--gate runs each bot's declared cases, metrics, judge and default "
                "model and prompt; it takes only --bots, --max-concurrent and "
                "the output and error log files"
            )
            raise CommandError(msg)
        bot_names = options["bots"].split(",") if options["bots"] else list(GATES)
        if unknown := sorted(set(bot_names) - GATES.keys()):
            msg = f"No gate is declared for {', '.join(unknown)}"
            raise CommandError(msg)
        error_log = Path(options["error_log_file"])
        for bot_name in bot_names:
            gate = GATES[bot_name]
            stdout.write(
                f"\nGate for {bot_name} ({gate.mode}): {gate.metric_mode} on "
                f"{', '.join(gate.data_files)}"
            )
            orchestrator = EvaluationOrchestrator(stdout)
            try:
                config = orchestrator.create_evaluation_config(
                    models=[gate.model(bot_name)],
                    evaluation_model=gate.judge_model,
                    correctness_only=gate.metric_mode == MetricMode.correctness,
                    require_expected=gate.metric_mode == MetricMode.require_expected,
                    tutor_rubric=gate.metric_mode == MetricMode.tutor_rubric,
                )
                config.metric_thresholds = {t.metric: t for t in gate.thresholds}
                experiments = async_to_sync(orchestrator.run_evaluation)(
                    config,
                    bot_names=[bot_name],
                    data_file=list(gate.data_files),
                    use_prompts=False,
                    max_concurrent=options["max_concurrent"],
                    # Each run starts its log afresh, so each gate gets its own
                    error_log_file=str(
                        error_log.with_stem(f"{error_log.stem}_{bot_name}")
                    ),
                )
                # The run printed each advisory report; a blocking miss fails
                if gate.mode == "blocking":
                    for experiment in experiments:
                        check_thresholds(
                            experiment.result, gate.thresholds, mode=gate.mode
                        )
            except (ValueError, EvaluationGateError) as error:
                raise CommandError(str(error)) from error

    @contextmanager
    def _output(self, output_file: str | None):
        """Write the report to stdout, and to the output file if given."""
        if not output_file:
            yield self.stdout
            return
        output_wrapper = DualOutputWrapper(self.stdout, output_file)
        self.stdout.write(f"Report will be saved to: {output_file}")
        try:
            yield output_wrapper
        finally:
            output_wrapper.close()

    def handle(self, **options):
        """Run the command using the new evaluation framework."""
        if options["gate"]:
            with self._output(options["output_file"]) as stdout:
                self._run_gates(options, stdout)
            return
        # Parse command line arguments
        models = [m for m in options["models"].split(",") if m] or (
            # If you don't specify models, all the enabled models will be used;
            # so make sure you have any necessary API keys set in your environment.
            # Sorted, since the first is the reference --pairwise judges the
            # others against.
            list(
                LLMModel.objects.filter(enabled=True)
                .order_by("litellm_id")
                .values_list("litellm_id", flat=True)
            )
        )
        evaluation_model = options["eval_model"]
        bots = options["bots"]
        bot_names = bots.split(",") if bots else None
        data_file = options["data_file"] if options["data_file"] else None
        use_prompts = options["prompts"] or options["prompts_file"] is not None
        prompts_file = options["prompts_file"]
        output_file = options["output_file"]
        max_concurrent = options["max_concurrent"]
        error_log_file = options["error_log_file"]
        require_expected = options["require_expected"]
        correctness_only = options["correctness_only"]
        baseline = options["baseline"]
        if baseline:
            models = list(dict.fromkeys([baseline, *models]))
        self._check_options(options, models)
        # A comparison needs no metric flag: pairwise, or TutoringQuality for tutor
        tutor_rubric = self._tutor_rubric(options)
        pairwise_only = options["pairwise_only"] or bool(
            baseline and not (correctness_only or require_expected or tutor_rubric)
        )
        sample = options["sample"]

        with self._output(output_file) as output_wrapper:
            orchestrator = EvaluationOrchestrator(output_wrapper)
            try:
                config = orchestrator.create_evaluation_config(
                    models=models,
                    evaluation_model=evaluation_model,
                    require_expected=require_expected,
                    correctness_only=correctness_only,
                    pairwise_only=pairwise_only,
                    tutor_rubric=tutor_rubric,
                )
            except ValueError as error:
                raise CommandError(str(error)) from error

            # Validate bot names if provided
            if bot_names:
                bot_names = orchestrator.validate_bot_names(bot_names)
                if not bot_names:
                    self.stdout.write("No valid bot names provided. Exiting.")
                    return

            try:
                async_to_sync(orchestrator.run_evaluation)(
                    config,
                    bot_names=bot_names,
                    data_file=data_file,
                    use_prompts=use_prompts,
                    prompts_file=prompts_file,
                    max_concurrent=max_concurrent,
                    error_log_file=error_log_file,
                    pairwise=options["pairwise"] or pairwise_only,
                    sample=sample,
                    seed=options["seed"],
                    baseline=baseline,
                    baseline_prompt=self._side_prompt(options["baseline_prompt"], bots),
                    candidate_prompt=self._side_prompt(
                        options["candidate_prompt"], bots
                    ),
                )
            except ValueError as error:
                raise CommandError(str(error)) from error
