"""Run preparation, live LLM search, and protected evaluation from one YAML config."""

import argparse
from pathlib import Path
from time import perf_counter

from controller.artifacts import export_run
from controller.config import load_config
from controller.experiment import evaluate_selection, prepare_case
from controller.progress import ProgressSection, logger, terminal_progress
from controller.proposer import run_agent_search
from controller.search import SearchController
from pressure_case import PressureCase


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Infer flow barriers from synthetic pressure observations "
            "with a live LLM through a Pydantic AI model provider"
        ),
        epilog=(
            "LLM proposes model structures; ES-MDA fits permeability parameters. "
            "Truth and final observations are withheld during search. "
            "Live requests may incur provider charges. "
            "Progress and a short final summary are written to stderr. "
            "Set output in the YAML to export artifacts to a new directory."
        ),
    )
    parser.add_argument(
        "config",
        type=Path,
        help="YAML config",
    )
    args = parser.parse_args()

    with terminal_progress():
        started = perf_counter()
        logger.info("Loading config: %s", args.config)
        config = load_config(args.config)
        output = config.output
        if output is not None and output.exists():
            raise FileExistsError(
                f"output already exists: {output}; choose a different output path "
                "or delete it manually before running"
            )
        logger.info(
            "Run started: model=%s; realizations=%d; inference seed=%d; output=%s",
            config.model,
            config.realizations,
            config.seed,
            output if output is not None else "disabled",
        )
        logger.info("Preparing synthetic observations; truth and final readings stay protected")
        case = PressureCase()
        evidence, protected = prepare_case(case)
        logger.info("Search started: fit the homogeneous baseline, then request LLM proposals")
        search_controller = SearchController(
            evidence.conditioning_pa,
            evidence.validation_pa,
            case=case,
            realizations=config.realizations,
            seed=config.seed,
            max_evaluations=config.max_evaluations,
            max_model_calls=config.max_model_calls,
        )
        logger.info("Starting agent-guided history-matching search")
        selection, transcript = run_agent_search(search_controller, config.model)
        report, images = evaluate_selection(evidence, protected, selection, case)
        exports = ()
        if output is not None:
            logger.info("Exporting run artifacts: %s", output)
            exports = export_run(
                output,
                case=case,
                evidence=evidence,
                protected=protected,
                selection=selection,
                transcript=transcript,
                report=report,
                images=images,
            )
        _log_summary(report, perf_counter() - started, exports)


def _log_summary(
    report: dict[str, object], elapsed_seconds: float, exports: tuple[Path, ...]
) -> None:
    """Summarize the frozen selection and list any exported report files."""
    selected = next(
        candidate
        for candidate in report["candidates"]
        if candidate["candidate_id"] == report["selected_candidate_id"]
    )
    hypothesis = selected["hypothesis"]
    structure = str(report["selected_family"]).replace("_", " ").capitalize()
    if hypothesis["kind"] == "band":
        structure += (
            f", center {hypothesis['center_fraction']:.1%}"
            f", width {hypothesis['width_fraction']:.1%}"
        )
    scores = selected["final"]
    logger.info(
        ProgressSection(
            "EXPERIMENT COMPLETE",
            (
                f"Search outcome: {str(report['search_outcome']).capitalize()} "
                "(conditioning/validation checks)",
                f"Selected structure: {structure}",
                "Structural truth recovered: "
                f"{'Yes' if report['structural_truth_recovered'] else 'No'}",
                f"Protected final pressure RMSE: {scores['rmse_pa']:,.0f} Pa",
                f"Protected final 90% interval coverage: {scores['coverage_90']:.1%} "
                "of observations",
                f"Resources: {report['model_calls']} LLM requests; "
                f"{report['simulator_calls']} simulator calls",
                f"Run complete in {elapsed_seconds:.2f}s",
                *(f"Saved: {path}" for path in exports),
            ),
        )
    )


if __name__ == "__main__":
    main()
