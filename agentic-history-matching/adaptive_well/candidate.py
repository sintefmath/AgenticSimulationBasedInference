"""Forecast one reviewed placement and expose public scores and residual diagnostics.

ES-MDA (Ensemble Smoother with Multiple Data Assimilation) fits one contrast per fault
using conditioning residuals and sampled observation-error perturbations. The
``iterative_ensemble_smoother`` implementation follows Emerick and Reynolds (2013):
https://doi.org/10.1016/j.cageo.2012.03.011
"""

from dataclasses import dataclass
from itertools import pairwise
from time import perf_counter

import numpy as np
from iterative_ensemble_smoother import ESMDA
from numpy.typing import NDArray
from scipy.special import expit, logit

from adaptive_well.hypotheses import Hypothesis
from adaptive_well.local import LocalExecutor
from adaptive_well.pressure_case import Phase, PressureCase
from controller.progress import logger
from numerical.evaluation import (
    conditioning_rmse,
    predictive_ensemble,
    predictive_scores,
    summarize_parameters,
)

NUMBER_OF_ITERATIONS = 4
FAULT_LOGIT_PRIOR_MEAN = float(logit(0.02))
FAULT_LOGIT_PRIOR_STD = 1.3


@dataclass(frozen=True)
class CandidateFit:
    """Keep a completed fit and its forecasts for grading after selection."""

    hypothesis: Hypothesis
    settings: dict[str, object]
    summary: dict[str, object]
    parameters: NDArray[np.float64]
    responses_pa: NDArray[np.float64]
    predictions_pa: NDArray[np.float64]


def condition_candidate(
    hypothesis: Hypothesis,
    executor: LocalExecutor,
    conditioning: NDArray[np.float64],
    validation: NDArray[np.float64],
    candidate_id: str,
    realizations: int,
    seed: int,
) -> CandidateFit:
    """Fit the contrasts for the proposed faults, then forecast and validate.

    Parameters
    ----------
    hypothesis : Hypothesis
        Hypothesis with fixed geometry.
    conditioning : numpy.ndarray
        The only observations used in the ES-MDA updates.
    """
    case = executor.model.case
    calls_before = executor.simulations
    started = perf_counter()
    specification = hypothesis.specification(case)
    contrast_names = hypothesis.contrast_names
    settings = {
        "recipe_id": "fixed_host_fault_zones_v2",
        "family": hypothesis.family,
        "case": case.settings(),
        "hypothesis": specification,
        "realizations": realizations,
        "parameter_names": [f"logit_{name}" for name in contrast_names],
        "algorithm": "fixed-field forecast",
        "failed_realization_policy": (
            "abort experiment; do not drop, retry, or zero-fill realizations"
        ),
    }
    history: list[float] = []
    parameters = np.empty((0, realizations))
    conditioning_mask = case.phase_mask(Phase.CONDITIONING)
    if hypothesis.faults:
        logger.info(
            "%s: sampling initial fault contrasts (%d realizations)", candidate_id, realizations
        )
        prior_rng = np.random.default_rng(np.random.SeedSequence([seed, 0]))
        update_rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
        parameters = prior_rng.normal(
            FAULT_LOGIT_PRIOR_MEAN, FAULT_LOGIT_PRIOR_STD, size=(len(contrast_names), realizations)
        )
        smoother = ESMDA(
            covariance=np.full_like(conditioning, case.observation_std_pa**2),
            observations=conditioning,
            alpha=NUMBER_OF_ITERATIONS,  # An integer gives equal inflation in every update.
            seed=update_rng,
        )
        settings.update(
            fault_contrast_prior={
                "distribution": "independent normal in logit(contrast) for each fault",
                "mean": FAULT_LOGIT_PRIOR_MEAN,
                "std": FAULT_LOGIT_PRIOR_STD,
            },
            prior_seed=[seed, 0],
            update_seed=[seed, 1],
            prior_rng_state_after=prior_rng.bit_generator.state,
            algorithm="ES-MDA",
            inflation=smoother.alpha.tolist(),
            truncation=1.0,
            localization=None,
        )
        updates = smoother.num_assimilations()
        for step in range(updates):
            stage = f"fitting update {step + 1}/{updates}"
            logger.info("%s: %s; simulating conditioning responses", candidate_id, stage)
            responses = executor.batch(hypothesis, parameters, case.conditioning_end_step)
            responses = responses[conditioning_mask[: responses.shape[0]]]
            history.append(conditioning_rmse(responses, conditioning))
            perturbations = update_rng.normal(0, case.observation_std_pa, size=responses.shape)
            logger.info(
                "%s: %s; updating fault contrasts; pre-update conditioning RMSE=%.2f Pa",
                candidate_id,
                stage,
                history[-1],
            )
            smoother.prepare_assimilation(
                Y=responses, truncation=1.0, observation_perturbations=perturbations
            )
            parameters = smoother.assimilate_batch(X=parameters)
            logger.info("%s: %s complete", candidate_id, stage)
    logger.info("%s: forecasting full history (%d time steps)", candidate_id, case.total_steps)
    responses = executor.batch(hypothesis, parameters, case.total_steps)
    predictive_rng = np.random.default_rng(np.random.SeedSequence([seed, 2]))
    predictions = predictive_ensemble(responses, case.observation_std_pa, predictive_rng)
    contrasts = dict(zip(contrast_names, expit(parameters), strict=True))
    logger.info("%s: forecast complete; scoring available observations", candidate_id)
    record = {
        "family": hypothesis.family,
        "hypothesis": specification,
        "conditioning_rmse_history_pa": history,
        "conditioning_rmse_final_pa": conditioning_rmse(responses[conditioning_mask], conditioning),
        "validation": (
            predictive_scores(predictions[case.phase_mask(Phase.VALIDATION)], validation)
            if validation.size
            else None
        ),
        "parameters": summarize_parameters(contrasts),
        "predictive_seed": [seed, 2],
        "predictive_rng_state_after": predictive_rng.bit_generator.state,
        "diagnostics": residual_diagnostics(responses[conditioning_mask], conditioning, case),
    }
    record["simulator_calls"] = executor.simulations - calls_before
    record["wall_seconds"] = perf_counter() - started
    record["max_balance_error_m3"] = executor.max_balance_error_m3
    return CandidateFit(
        hypothesis=hypothesis,
        settings=settings,
        summary=record,
        parameters=parameters,
        responses_pa=responses,
        predictions_pa=predictions,
    )


def residual_diagnostics(
    responses: NDArray[np.float64], observations: NDArray[np.float64], case: PressureCase
) -> dict[str, object]:
    """Return signed, noise-standardized conditioning residuals by gauge, time, and pulse.

    Residual = (predicted mean - observation) / observation std; positive means overprediction.
    Observed and predicted pressure changes are in bar.
    """
    times_s = case.observation_times_s[: case.conditioning_end_step]
    mean = responses.mean(axis=1)
    residual = case.conditioning_matrix((mean - observations) / case.observation_std_pa)
    observed = case.conditioning_matrix(case.pressure_change_bar(observations))
    predicted = case.conditioning_matrix(case.pressure_change_bar(mean))
    periods = []
    boundaries = {0.0, case.conditioning_end_s}
    for control in case.well_controls:
        boundaries.update(
            time_s
            for time_s in (control.start_s, control.end_s)
            if time_s < case.conditioning_end_s
        )
    if case.monitor_sites and 0 < case.monitor_start_s < case.conditioning_end_s:
        boundaries.add(case.monitor_start_s)
    for start_s, end_s in pairwise(sorted(boundaries)):
        values = residual[(times_s > start_s) & (times_s <= end_s)]
        periods.append(
            {
                "period": f"{start_s / 3600:g}-{end_s / 3600:g} hours",
                "mean_signed_residual_std": values.mean(axis=0).tolist(),
                "rmse_std": np.sqrt(np.mean(values**2, axis=0)).tolist(),
            }
        )
    return {
        "residual_definition": "(predicted mean - observation) / observation standard deviation",
        "gauge_ids": list(case.gauge_ids),
        "times_hours": (times_s / 3600).tolist(),
        "observed_pressure_change_bar": observed.tolist(),
        "predicted_pressure_change_bar": predicted.tolist(),
        "signed_residual_std": residual.tolist(),
        "periods": periods,
    }
