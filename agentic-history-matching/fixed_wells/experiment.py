"""Prepare truth/observations and grade frozen selections separately from search."""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from controller.progress import logger
from fixed_wells.geology import (
    BandGeometry,
    Family,
    band_cells,
    encode_parameters,
    parameter_summary,
    permeability_field,
)
from fixed_wells.pressure_case import Phase, PressureCase
from fixed_wells.report import CandidateDiagnostics, diagnostic_pngs
from fixed_wells.search import FrozenSelection
from numerical.evaluation import predictive_scores
from numerical.pressure import PressureModel, Simulation


@dataclass(frozen=True)
class Evidence:
    """Observations available to search for conditioning and validation."""

    conditioning_pa: NDArray[np.float64]
    validation_pa: NDArray[np.float64]


@dataclass(frozen=True)
class ProtectedData:
    """Truth and held-out observations reserved for grading the frozen selection."""

    final_pa: NDArray[np.float64]
    permeability_m2: NDArray[np.float64]
    simulation: Simulation
    family: Family
    geometry: BandGeometry
    background_md: float
    band_ratio: float
    noise_seed: int
    noise_rng_state_after: dict[str, object]


def prepare_case(case: PressureCase) -> tuple[Evidence, ProtectedData]:
    """Generate fixed truth and split observations by their role in the experiment."""
    truth_family = Family.VERTICAL_BAND
    truth_geometry = BandGeometry(center_fraction=0.65, width_fraction=0.1)
    background_md = 100.0
    band_ratio = 0.01
    noise_seed = 2026
    parameters = encode_parameters(truth_family, background_md, band_ratio)
    model = PressureModel(case)
    field = permeability_field(truth_family, parameters, case, truth_geometry)
    logger.info("Simulating synthetic pressure history: %d time steps", case.total_steps)
    truth = model.simulate(field, case.total_steps)
    rng = np.random.default_rng(noise_seed)
    observed = truth.responses_pa + rng.normal(
        0, case.observation_std_pa, size=truth.responses_pa.shape
    )
    evidence = Evidence(
        conditioning_pa=observed[case.phase_mask(Phase.CONDITIONING)],
        validation_pa=observed[case.phase_mask(Phase.VALIDATION)],
    )
    protected = ProtectedData(
        final_pa=observed[case.phase_mask(Phase.FINAL)],
        permeability_m2=field,
        simulation=truth,
        family=truth_family,
        geometry=truth_geometry,
        background_md=background_md,
        band_ratio=band_ratio,
        noise_seed=noise_seed,
        noise_rng_state_after=rng.bit_generator.state,
    )
    logger.info(
        "Prepared observations: %d conditioning, %d validation, %d protected final",
        evidence.conditioning_pa.size,
        evidence.validation_pa.size,
        protected.final_pa.size,
    )
    return evidence, protected


def evaluate_selection(
    evidence: Evidence, protected: ProtectedData, selection: FrozenSelection, case: PressureCase
) -> tuple[dict[str, object], Iterator[bytes]]:
    """Grade the frozen selection and return the report and lazily rendered plots."""
    logger.info("Grading frozen selection against protected truth and final observations")
    summary = selection.summary
    final_mask = case.phase_mask(Phase.FINAL)
    log_truth_field = np.log(protected.permeability_m2)
    reports: list[dict[str, object]] = []
    diagnostics: list[CandidateDiagnostics] = []
    selected_id = summary["selected_candidate_id"]
    selected = selection.candidates[selected_id].hypothesis
    for candidate_id, fit in selection.candidates.items():
        hypothesis = fit.hypothesis
        family = hypothesis.family
        fields = np.stack(
            [
                permeability_field(family, values, case, hypothesis.geometry)
                for values in fit.parameters.T
            ]
        )
        mean_log_field = np.log(fields).mean(axis=0)
        diagnostics.append(
            CandidateDiagnostics(
                candidate_id,
                family,
                hypothesis.geometry,
                np.exp(mean_log_field),
                fit.predictions_pa,
                fit.summary["validation"]["crps_pa"],
            )
        )
        final_scores = predictive_scores(fit.predictions_pa[final_mask], protected.final_pa)
        reports.append(
            {
                "family": family.value,
                "candidate_id": candidate_id,
                "hypothesis": hypothesis.specification(),
                "final": final_scores,
                "log_permeability_rmse": float(
                    np.sqrt(np.mean((mean_log_field - log_truth_field) ** 2))
                ),
                "parameters": parameter_summary(family, fit.parameters),
            }
        )
        logger.info(
            "Graded candidate %s (%s): final RMSE=%.2f Pa; final CRPS=%.2f Pa",
            candidate_id,
            family.value,
            final_scores["rmse_pa"],
            final_scores["crps_pa"],
        )
    selected_report = next(report for report in reports if report["candidate_id"] == selected_id)
    family_recovered = selected.family == protected.family
    geometry_recovered = family_recovered
    if geometry_recovered and selected.geometry is not None:
        geometry_recovered = np.array_equal(
            band_cells(case, selected.geometry),
            band_cells(case, protected.geometry),
        )
    parameter_recovery = None
    if geometry_recovered:
        targets = {"background_md": protected.background_md}
        if selected.family != Family.HOMOGENEOUS:
            targets["band_ratio"] = protected.band_ratio
        parameter_recovery = {
            name: {
                "truth": target,
                "relative_median_error": abs(summary["median"] - target) / target,
                "covered_by_90_interval": summary["q05"] <= target <= summary["q95"],
            }
            for name, target in targets.items()
            for summary in [selected_report["parameters"][name]]
        }
    report: dict[str, object] = {
        "schema_version": 2,
        "selected_family": selected.family.value,
        "truth_family": protected.family.value,
        "family_recovered": family_recovered,
        "structural_truth_recovered": geometry_recovered,
        "selected_candidate_id": selected_id,
        "search_outcome": summary["outcome"],
        "proposer_mode": summary["proposer_mode"],
        "model_calls": summary["model_calls"],
        "proposer_models": summary["proposer_models"],
        "parameter_recovery": parameter_recovery,
        "candidates": reports,
        "simulator_calls": summary["simulator_calls"],
        "truth_simulator_calls": 1,
        "wall_seconds": summary["wall_seconds"],
        "interpretation": (
            "selection only ranks the evaluated hypotheses; observed interval coverage "
            "does not establish 90% coverage across other experiments"
        ),
    }
    images = diagnostic_pngs(
        case,
        protected.permeability_m2,
        protected.simulation.responses_pa,
        np.concatenate((evidence.conditioning_pa, evidence.validation_pa, protected.final_pa)),
        diagnostics,
        selected_id,
    )
    logger.info(
        "Final assessment: selected=%s; family recovered=%s; structural truth recovered=%s",
        selected_id,
        report["family_recovered"],
        report["structural_truth_recovered"],
    )
    return report, images
