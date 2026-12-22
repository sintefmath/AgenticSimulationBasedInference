"""Run both rounds of fault search around an adaptive well acquisition."""

import argparse
import asyncio
from pathlib import Path
from time import perf_counter

from pydantic_ai.models import Model

from adaptive_well.artifacts import export_run
from adaptive_well.experiment import (
    acquire_monitor,
    background_log_permeability_rmse,
    evaluate_selection,
    prepare_case,
)
from adaptive_well.pressure_case import MONITOR_DECISION_TIME_S, PressureCase
from adaptive_well.proposer import run_agent_search
from adaptive_well.search import SearchController
from adaptive_well.well_design import choose_monitor
from controller.model_setup import configured_model
from controller.progress import ProgressSection, logger, terminal_progress

REALIZATIONS = 50
SEED = 7
MAX_EVALUATIONS = 4  # Per round, including the no-fault baseline.
MAX_MODEL_CALLS = 6  # Per round.
OUTPUT = Path("runs/adaptive-well-02")  # Relative to this file.


def main(*, model: str | Model, output: Path = OUTPUT) -> None:
    output = (Path(__file__).resolve().parent / output).resolve()
    if output.exists():
        raise FileExistsError(f"output already exists: {output}; choose a new OUTPUT path")

    async def run_with_model() -> None:
        async with configured_model(model) as proposer_model:
            await _run_experiment(proposer_model, output)

    with terminal_progress():
        logger.info(
            "Run started: model=%s; realizations=%d; inference seed=%d; output=%s",
            model,
            REALIZATIONS,
            SEED,
            output,
        )
        asyncio.run(run_with_model())


async def _run_experiment(model: Model, output: Path) -> None:
    started = perf_counter()
    logger.info("Preparing synthetic observations; truth and final readings stay protected")
    # Limit the first search to readings available when we choose the monitor site.
    initial_case = PressureCase(
        validation_end_s=MONITOR_DECISION_TIME_S,
        final_end_s=MONITOR_DECISION_TIME_S,
    )
    evidence, protected = prepare_case(initial_case)
    logger.info("Search started: evaluate the no-fault baseline, then request fault placements")
    initial_selection, initial_transcript = await run_agent_search(
        SearchController(
            evidence.conditioning_pa,
            evidence.validation_pa,
            case=initial_case,
            background_prior=evidence.background_prior,
            realizations=REALIZATIONS,
            seed=SEED,
            max_evaluations=MAX_EVALUATIONS,
            max_model_calls=MAX_MODEL_CALLS,
        ),
        model,
    )
    initial_id = initial_selection.summary["selected_candidate_id"]
    initial_fit = initial_selection.candidates[initial_id]
    initial_layout = initial_fit.layout

    design = choose_monitor(initial_case, evidence.background_prior, evidence.conditioning_pa, SEED)
    well_design = design.summary
    site_m = well_design["selected_site_m"]
    information_bits = well_design["site_ranking"][0]["additional_information_bits"]
    x, y = site_m
    logger.info(
        "Passive monitor committed at (%.1f, %.1f) m: %.2f expected additional bits in %.2fs",
        x,
        y,
        information_bits,
        well_design["wall_seconds"],
    )
    first_readings = evidence.conditioning_pa.size
    case, evidence, protected = acquire_monitor(initial_case, evidence, protected, design.site)
    acquired = evidence.conditioning_pa[first_readings:].reshape(-1, len(case.gauge_ids))
    probabilities = design.acquired_probabilities(case, acquired)
    well_design["layout_probabilities_after_acquisition"] = probabilities
    logger.info("Starting fault search with the new monitor observations")
    selection, transcript = await run_agent_search(
        SearchController(
            evidence.conditioning_pa,
            evidence.validation_pa,
            case=case,
            background_prior=evidence.background_prior,
            realizations=REALIZATIONS,
            seed=SEED,
            max_evaluations=MAX_EVALUATIONS,
            max_model_calls=MAX_MODEL_CALLS,
        ),
        model,
        follow_up={
            "previous_selected_hypothesis": initial_layout.specification(case),
            "previous_evaluations": [
                {
                    "hypothesis": fit.layout.specification(case),
                    "conditioning_rmse_pa": fit.summary["conditioning_rmse_final_pa"],
                }
                for fit in initial_selection.candidates.values()
            ],
            "selected_site_m": site_m,
            "additional_information_bits": information_bits,
            "suggested_layouts": [item["hypothesis"] for item in probabilities[:5]],
        },
    )

    report, images = evaluate_selection(evidence, protected, selection, case)
    report["adaptive_well"] = {
        "well_count": len(case.gauge_ids),
        "selected_site_m": site_m,
        "additional_information_bits": information_bits,
        "west_only": {
            "selected_hypothesis": initial_layout.specification(case),
            "structural_truth_recovered": initial_layout == protected.layout,
            "fault_placement_recovery": {
                fault.orientation: fault in initial_layout.faults
                for fault in protected.layout.faults
            },
            "log_host_permeability_rmse": background_log_permeability_rmse(
                evidence.background_prior,
                initial_fit.parameters,
                protected.background_permeability_m2,
            ),
            "model_calls": initial_selection.summary["model_calls"],
            "simulator_calls": initial_selection.summary["simulator_calls"],
        },
    }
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
        initial_case=initial_case,
        initial_selection=initial_selection,
        initial_transcript=initial_transcript,
        well_design=well_design,
    )
    _log_summary(report, perf_counter() - started, exports)


def _log_summary(
    report: dict[str, object], elapsed_seconds: float, exports: tuple[Path, ...]
) -> None:
    """Summarize the frozen selection and list the exported report files."""
    selected = next(
        candidate
        for candidate in report["candidates"]
        if candidate["candidate_id"] == report["selected_candidate_id"]
    )
    layout_specification = selected["hypothesis"]
    structure = str(report["selected_family"]).replace("_", " ").capitalize()
    if layout_specification["kind"] == "fault":
        structure += f", center {layout_specification['center_fraction']:.1%}"
    elif layout_specification["kind"] == "fault_pair":
        structure += (
            f", x-center {layout_specification['vertical_center_fraction']:.1%}"
            f", y-center {layout_specification['horizontal_center_fraction']:.1%}"
        )
    scores = selected["final"]
    placements = report["fault_placement_recovery"]
    adaptive = report["adaptive_well"]
    west = adaptive["west_only"]
    x, y = adaptive["selected_site_m"]
    west_recovered = sum(west["fault_placement_recovery"].values())
    resources = (
        f"Resources: {west['model_calls'] + report['model_calls']} LLM requests; "
        f"{west['simulator_calls'] + report['simulator_calls']} search simulator calls"
    )
    logger.info(
        ProgressSection(
            "EXPERIMENT COMPLETE",
            (
                f"Search outcome: {str(report['search_outcome']).capitalize()} "
                "(conditioning/validation checks)",
                f"Selected structure: {structure}",
                f"Passive well: ({x:g}, {y:g}) m; "
                f"{adaptive['additional_information_bits']:.2f} expected additional bits",
                f"West-only fault placements recovered: {west_recovered}/{len(placements)}",
                f"Fault placements recovered: {sum(placements.values())}/{len(placements)}",
                "Log background permeability RMSE: "
                f"{west['log_host_permeability_rmse']:.3f} west-only; "
                f"{selected['log_host_permeability_rmse']:.3f} with monitor",
                f"Protected final pressure RMSE: {scores['rmse_pa']:,.0f} Pa",
                f"Protected final 90% interval coverage: {scores['coverage_90']:.1%} "
                "of observations",
                resources,
                f"Run complete in {elapsed_seconds:.2f}s",
                *(f"Saved: {path}" for path in exports),
            ),
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Model ID in provider:model_name form")
    parser.add_argument("--output", type=Path, default=OUTPUT, help="Choose a new output directory")
    args = parser.parse_args()
    main(model=args.model, output=args.output)
