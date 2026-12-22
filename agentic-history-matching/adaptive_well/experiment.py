"""Prepare truth/observations and grade frozen selections separately from search."""

from collections.abc import Iterator
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray
from scipy.special import expit

from adaptive_well.geology import (
    BackgroundPermeabilityPrior,
    build_background_prior,
    permeability_field,
)
from adaptive_well.hypotheses import FaultLayout, FaultPairProposal, build_fault_layout
from adaptive_well.pressure_case import Phase, PressureCase
from adaptive_well.report import CandidateDiagnostics, diagnostic_pngs
from adaptive_well.search import FrozenSelection
from controller.progress import logger
from numerical.evaluation import predictive_scores
from numerical.pressure import PressureModel, Simulation

MONITOR_NOISE_SEED = 1903
BACKGROUND_TRUTH_SEED = 11


@dataclass(frozen=True)
class Evidence:
    """Background prior and observations available for conditioning and validation."""

    conditioning_pa: NDArray[np.float64]
    validation_pa: NDArray[np.float64]
    background_prior: BackgroundPermeabilityPrior


@dataclass(frozen=True)
class ProtectedData:
    """Truth and held-out observations reserved for grading the frozen selection."""

    final_pa: NDArray[np.float64]
    permeability_m2: NDArray[np.float64]
    background_permeability_m2: NDArray[np.float64]
    background_seed: int
    simulation: Simulation
    layout: FaultLayout
    fault_contrasts: tuple[float, ...]
    noise_seed: int
    noise_rng_state_after: dict[str, object]
    truth_simulator_calls: int = 1
    monitor_noise_seed: int | None = None


def prepare_case(
    case: PressureCase, *, background_seed: int = BACKGROUND_TRUTH_SEED
) -> tuple[Evidence, ProtectedData]:
    """Draw the hidden background field, place the faults, and split observations."""
    background_prior = build_background_prior(case)
    log_permeability = background_prior.sample_log_permeability(
        np.random.default_rng(background_seed), 1
    )
    background = background_prior.permeability(log_permeability[:, 0])
    background.setflags(write=False)
    truth_layout = build_fault_layout(
        FaultPairProposal(
            kind="fault_pair", vertical_center_fraction=0.65, horizontal_center_fraction=0.55
        ),
        case,
    )
    fault_contrasts = (0.05, 0.10)
    noise_seed = 2026
    model = PressureModel(case)
    field = permeability_field(background, truth_layout.faults, fault_contrasts)
    logger.info("Simulating synthetic pressure history: %d time steps", case.total_steps)
    truth = model.simulate(field, case.total_steps)
    rng = np.random.default_rng(noise_seed)
    observed = truth.responses_pa + rng.normal(
        0, case.observation_std_pa, size=truth.responses_pa.shape
    )
    evidence = Evidence(
        conditioning_pa=observed[case.phase_mask(Phase.CONDITIONING)],
        validation_pa=observed[case.phase_mask(Phase.VALIDATION)],
        background_prior=background_prior,
    )
    protected = ProtectedData(
        final_pa=observed[case.phase_mask(Phase.FINAL)],
        permeability_m2=field,
        background_permeability_m2=background,
        background_seed=background_seed,
        simulation=truth,
        layout=truth_layout,
        fault_contrasts=fault_contrasts,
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


def acquire_monitor(
    initial_case: PressureCase,
    initial: Evidence,
    protected: ProtectedData,
    site: tuple[float, float],
) -> tuple[PressureCase, Evidence, ProtectedData]:
    """Acquire the chosen passive well at hour 32 and extend conditioning to hour 40."""
    schedule = PressureCase()
    case = replace(
        initial_case,
        monitor_sites=(site,),
        monitor_start_s=initial_case.conditioning_end_s,
        conditioning_end_s=schedule.monitor_fit_end_s,
        validation_end_s=schedule.validation_end_s,
        final_end_s=schedule.final_end_s,
    )
    truth = PressureModel(case).simulate(protected.permeability_m2, case.total_steps)
    clean = truth.responses_pa.reshape(case.total_steps, -1)
    observed = np.empty_like(clean)
    start = initial_case.conditioning_end_step
    remaining = case.total_steps - start
    west_rng = np.random.default_rng(protected.noise_seed)
    west_rng.bit_generator.state = protected.noise_rng_state_after
    observed[:start, 0] = initial.conditioning_pa
    observed[start:, 0] = clean[start:, 0] + west_rng.normal(0, case.observation_std_pa, remaining)
    monitor_rng = np.random.default_rng(MONITOR_NOISE_SEED)
    observed[:start, 1] = np.nan
    observed[start:, 1] = clean[start:, 1] + monitor_rng.normal(
        0, case.observation_std_pa, remaining
    )
    values = observed.ravel()
    evidence = Evidence(
        conditioning_pa=values[case.phase_mask(Phase.CONDITIONING)],
        validation_pa=values[case.phase_mask(Phase.VALIDATION)],
        background_prior=initial.background_prior,
    )
    protected = replace(
        protected,
        final_pa=values[case.phase_mask(Phase.FINAL)],
        simulation=truth,
        noise_rng_state_after=west_rng.bit_generator.state,
        truth_simulator_calls=protected.truth_simulator_calls + 1,
        monitor_noise_seed=MONITOR_NOISE_SEED,
    )
    logger.info(
        "Acquired monitor pressures: %d conditioning, %d validation, %d protected final readings",
        evidence.conditioning_pa.size,
        evidence.validation_pa.size,
        protected.final_pa.size,
    )
    return case, evidence, protected


def background_log_permeability_rmse(
    background_prior: BackgroundPermeabilityPrior,
    parameters: NDArray[np.float64],
    truth_m2: NDArray[np.float64],
) -> float:
    """Grade the posterior mean log background permeability against the unfaulted map."""
    mean_log_ratios = parameters[: background_prior.parameter_count].mean(axis=1)
    estimate = background_prior.permeability(mean_log_ratios)
    return float(np.sqrt(np.mean((np.log(estimate) - np.log(truth_m2)) ** 2)))


def evaluate_selection(
    evidence: Evidence, protected: ProtectedData, selection: FrozenSelection, case: PressureCase
) -> tuple[dict[str, object], Iterator[bytes]]:
    """Grade the frozen selection and return the report and lazily rendered plots."""
    logger.info("Grading frozen selection against protected truth and final observations")
    summary = selection.summary
    final_mask = case.phase_mask(Phase.FINAL)
    log_truth_field = np.log(protected.permeability_m2)
    background_prior = evidence.background_prior
    n_background_params = background_prior.parameter_count
    reports: list[dict[str, object]] = []
    diagnostics: list[CandidateDiagnostics] = []
    selected_id = summary["selected_candidate_id"]
    selected = selection.candidates[selected_id].layout
    for candidate_id, fit in selection.candidates.items():
        layout = fit.layout
        family = layout.family
        backgrounds = background_prior.permeability(fit.parameters[:n_background_params])
        ratios = expit(fit.parameters[n_background_params:]).T
        log_fields = [
            np.log(permeability_field(background, layout.faults, contrasts))
            for background, contrasts in zip(backgrounds.transpose(2, 0, 1), ratios, strict=True)
        ]
        mean_log_field = np.mean(log_fields, axis=0)
        diagnostics.append(
            CandidateDiagnostics(
                candidate_id,
                family,
                layout.faults,
                np.exp(mean_log_field),
                fit.predictions_pa,
                fit.summary["validation"]["crps_pa"],
            )
        )
        final_scores = predictive_scores(fit.predictions_pa[final_mask], protected.final_pa)
        reports.append(
            {
                "family": family,
                "candidate_id": candidate_id,
                "hypothesis": layout.specification(case),
                "final": final_scores,
                "log_host_permeability_rmse": background_log_permeability_rmse(
                    background_prior, fit.parameters, protected.background_permeability_m2
                ),
                "log_permeability_rmse": float(
                    np.sqrt(np.mean((mean_log_field - log_truth_field) ** 2))
                ),
                "parameters": fit.summary["parameters"],
            }
        )
        logger.info(
            "Graded candidate %s (%s): final RMSE=%.2f Pa; final CRPS=%.2f Pa",
            candidate_id,
            family,
            final_scores["rmse_pa"],
            final_scores["crps_pa"],
        )
    selected_report = next(report for report in reports if report["candidate_id"] == selected_id)
    family_recovered = selected.family == protected.layout.family
    geometry_recovered = selected.faults == protected.layout.faults
    fault_placement_recovery = {
        fault.orientation: fault in selected.faults for fault in protected.layout.faults
    }
    parameter_recovery = None
    if geometry_recovered:
        parameter_recovery = {}
        for name, target in zip(
            protected.layout.contrast_names, protected.fault_contrasts, strict=True
        ):
            contrast = selected_report["parameters"][name]
            parameter_recovery[name] = {
                "truth": target,
                "relative_median_error": abs(contrast["median"] - target) / target,
                "covered_by_90_interval": contrast["q05"] <= target <= contrast["q95"],
            }
    report: dict[str, object] = {
        "schema_version": 5,
        "selected_family": selected.family,
        "truth_family": protected.layout.family,
        "family_recovered": family_recovered,
        "structural_truth_recovered": geometry_recovered,
        "fault_placement_recovery": fault_placement_recovery,
        "selected_candidate_id": selected_id,
        "search_outcome": summary["outcome"],
        "proposer_mode": summary["proposer_mode"],
        "model_calls": summary["model_calls"],
        "proposer_models": summary["proposer_models"],
        "parameter_recovery": parameter_recovery,
        "candidates": reports,
        "simulator_calls": summary["simulator_calls"],
        "truth_simulator_calls": protected.truth_simulator_calls,
        "wall_seconds": summary["wall_seconds"],
        "interpretation": (
            "selection only ranks the evaluated hypotheses; observed interval coverage "
            "does not establish 90% coverage across other experiments"
        ),
    }
    observations = np.full(case.observation_ids.shape, np.nan)
    for phase, values in (
        (Phase.CONDITIONING, evidence.conditioning_pa),
        (Phase.VALIDATION, evidence.validation_pa),
        (Phase.FINAL, protected.final_pa),
    ):
        observations[case.phase_mask(phase)] = values
    images = diagnostic_pngs(
        case,
        protected.permeability_m2,
        protected.simulation.responses_pa,
        observations,
        diagnostics,
        selected_id,
    )
    logger.info(
        "Final assessment: selected=%s; fault family recovered=%s; placements recovered=%d/%d",
        selected_id,
        report["family_recovered"],
        sum(fault_placement_recovery.values()),
        len(fault_placement_recovery),
    )
    return report, images
