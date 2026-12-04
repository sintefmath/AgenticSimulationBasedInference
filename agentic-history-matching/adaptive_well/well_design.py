"""Rank passive well sites by information about the discrete fault layout."""

from dataclasses import dataclass, replace
from itertools import product

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares
from scipy.special import expit, logsumexp

from adaptive_well.candidate import FAULT_LOGIT_PRIOR_MEAN, FAULT_LOGIT_PRIOR_STD
from adaptive_well.geology import FaultGeometry, permeability_field
from adaptive_well.hypotheses import Hypothesis, fault_center_bounds
from adaptive_well.pressure_case import PressureCase
from controller.progress import logger
from numerical.pressure import PressureModel

INFORMATION_SAMPLES = 4096
RETAINED_PROBABILITY = 0.9999


@dataclass(frozen=True)
class _LayoutFit:
    hypothesis: Hypothesis
    logits: NDArray[np.float64]
    posterior_root: NDArray[np.float64]
    log_weight: float


@dataclass(frozen=True)
class WellDesign:
    """The committed location and the public evidence supporting it."""

    site: tuple[float, float]
    summary: dict[str, object]
    layouts: tuple[Hypothesis, ...]
    log_weights: NDArray[np.float64]
    means: NDArray[np.float64]
    factors: NDArray[np.float64]

    def acquired_probabilities(
        self, case: PressureCase, readings_pa: NDArray[np.float64]
    ) -> list[dict[str, object]]:
        """Update retained layout probabilities with the new west and monitor readings."""
        sample = (readings_pa.T.ravel() - case.initial_pressure_pa) / case.observation_std_pa
        log_weights = (
            self.log_weights
            + _predictive_log_likelihood(sample[None, :], self.means, self.factors)[0]
        )
        return _layout_probabilities(case, self.layouts, log_weights - logsumexp(log_weights))


def _layouts(case: PressureCase) -> list[tuple[Hypothesis, float]]:
    """Return every allowed fault layout with its prior probability.

    Include the no-fault layout, every allowed placement of a single vertical
    or horizontal fault, and every pairing of one vertical and one horizontal
    fault.

    Before seeing any pressure readings, assume the reservoir is equally
    likely to have zero, one, or two faults. For a given number of faults,
    treat all allowed layouts as equally likely.
    """
    lower, upper = fault_center_bounds(case)
    centers = range(round(lower * case.grid_size), round(upper * case.grid_size) + 1)
    vertical = [FaultGeometry("vertical", i) for i in centers]
    horizontal = [FaultGeometry("horizontal", i) for i in centers]
    return [
        (Hypothesis(), 1 / 3),
        *((Hypothesis((fault,)), 1 / (6 * len(centers))) for fault in (*vertical, *horizontal)),
        *(
            (Hypothesis(pair), 1 / (3 * len(centers) ** 2))
            for pair in product(vertical, horizontal)
        ),
    ]


def _pressure_and_jacobian(
    model: PressureModel[PressureCase],
    host: NDArray[np.float64],
    hypothesis: Hypothesis,
    logits: NDArray[np.float64],
    steps: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    ratios = expit(logits)
    field = permeability_field(host, hypothesis.faults, ratios)
    if not hypothesis.faults:
        responses = model.simulate(field, steps).responses_pa
        return responses, np.empty((responses.size, 0))
    # The permeability follows the lowest multiplier. At a tie, use the first fault's
    # one-sided derivative; the tied surface has zero measure under the contrast prior.
    jacobian = np.zeros((*host.shape, logits.size))
    assigned = np.zeros(host.shape, dtype=bool)
    for i, (fault, ratio) in enumerate(zip(hypothesis.faults, ratios, strict=True)):
        affected = fault.cell_slice
        controls_cell = (field[affected] == host[affected] * ratio) & ~assigned[affected]
        jacobian[affected[0], affected[1], i] = field[affected] * (1 - ratio) * controls_cell
        assigned[affected] |= controls_cell
    result = model.simulate_with_sensitivities(field, jacobian, steps)
    return result.responses_pa, result.response_jacobian_pa


def _fit_layout(
    model: PressureModel[PressureCase],
    host: NDArray[np.float64],
    observed: NDArray[np.float64],
    hypothesis: Hypothesis,
    prior_probability: float,
) -> tuple[_LayoutFit, int, bool]:
    """Fit one permeability multiplier per fault in a fixed layout.

    Use the early west-well pressure readings and the given host-rock
    permeability. The fit includes the multipliers on the logit scale, their
    approximate uncertainty, and a log weight for comparing layouts.
    """
    dimensions = len(hypothesis.faults)
    case = model.case
    calls = 0
    cached_logits = None
    residual, jacobian = np.empty(0), np.empty((0, dimensions))

    def evaluate(logits: NDArray[np.float64]) -> None:
        nonlocal cached_logits, residual, jacobian, calls
        if np.array_equal(cached_logits, logits):
            return
        pressure, derivative = _pressure_and_jacobian(
            model, host, hypothesis, logits, case.conditioning_end_step
        )
        residual = np.concatenate(
            (
                (pressure - observed) / case.observation_std_pa,
                (logits - FAULT_LOGIT_PRIOR_MEAN) / FAULT_LOGIT_PRIOR_STD,
            )
        )
        jacobian = np.vstack(
            (derivative / case.observation_std_pa, np.eye(dimensions) / FAULT_LOGIT_PRIOR_STD)
        )
        cached_logits = logits.copy()
        calls += 1

    def objective(logits: NDArray[np.float64]) -> NDArray[np.float64]:
        evaluate(logits)
        return residual

    def gradient(logits: NDArray[np.float64]) -> NDArray[np.float64]:
        evaluate(logits)
        return jacobian

    logits = np.full(dimensions, FAULT_LOGIT_PRIOR_MEAN)
    fit = least_squares(
        objective, logits, jac=gradient, bounds=(-15, 8), max_nfev=40, ftol=3e-5, xtol=3e-5
    )
    # Laplace evidence with Gauss–Newton curvature; see MacKay (1992), Eq. (2.6).
    # https://doi.org/10.1162/neco.1992.4.3.415
    curvature = fit.jac.T @ fit.jac
    root = np.linalg.cholesky(np.linalg.inv(curvature))
    log_weight = (
        np.log(prior_probability)
        - fit.cost
        - dimensions * np.log(FAULT_LOGIT_PRIOR_STD)
        - 0.5 * np.linalg.slogdet(curvature)[1]
    )
    return _LayoutFit(hypothesis, fit.x, root, float(log_weight)), calls, bool(fit.success)


def _forecast_sites(
    case: PressureCase,
    host: NDArray[np.float64],
    sites: tuple[tuple[float, float], ...],
    layouts: list[_LayoutFit],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Linearize future pressure about each fitted contrast, in observation-noise units."""
    start = case.conditioning_end_step
    end = int(case.monitor_fit_end_s / case.time_step_s)
    design_case = replace(case, monitor_sites=sites, final_end_s=case.monitor_fit_end_s)
    model = PressureModel(design_case)
    shape = (len(layouts), end - start, len(sites) + 1)
    means = np.empty(shape)
    factors = np.zeros((*shape, 2))
    for i, fit in enumerate(layouts):
        pressure, derivative = _pressure_and_jacobian(model, host, fit.hypothesis, fit.logits, end)
        means[i] = (
            pressure.reshape(end, -1)[start:] - case.initial_pressure_pa
        ) / case.observation_std_pa
        if fit.logits.size:
            loadings = (derivative @ fit.posterior_root).reshape(end, len(sites) + 1, -1)
            factors[i, :, :, : fit.logits.size] = loadings[start:] / case.observation_std_pa
    return means, factors


def _predictive_log_likelihood(
    samples: NDArray[np.float64],
    means: NDArray[np.float64],
    factors: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Evaluate each layout's Gaussian predictive, dropping the common normalizing constant."""
    # The Woodbury and determinant identities reduce calculations with I + F Fᵀ
    # to contrast space; see Rasmussen and Williams (2006), Eqs. (A.9) and (A.10).
    # https://gaussianprocess.org/gpml/chapters/RWA.pdf
    covariance = np.eye(2) + factors.swapaxes(-1, -2) @ factors
    inverse = np.linalg.inv(covariance)
    distance = (samples**2).sum(axis=1)[:, None] + (means**2).sum(axis=1) - 2 * samples @ means.T
    projected = np.einsum("sd,mdk->smk", samples, factors) - np.einsum("md,mdk->mk", means, factors)
    quadratic = distance - np.einsum(
        "smk,mkl,sml->sm", projected, inverse, projected, optimize=True
    )
    return -0.5 * (quadratic + np.linalg.slogdet(covariance)[1])


def _information_gain(
    means: NDArray[np.float64],
    factors: NDArray[np.float64],
    log_weights: NDArray[np.float64],
    labels: NDArray[np.int64],
    latent: NDArray[np.float64],
    noise: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Draw outcomes and return pointwise mutual information in bits.

    Each value is one term of the Monte Carlo model-discrimination estimator
    in Murphy (2026), Appendix A.9, Eq. (62):
    https://arxiv.org/html/2608.09696v5#A1.E62
    """
    latent_effect = np.matvec(factors[labels], latent)
    samples = means[labels] + latent_effect + noise
    log_likelihood = _predictive_log_likelihood(samples, means, factors)
    chosen = log_likelihood[np.arange(labels.size), labels]
    return (chosen - logsumexp(log_likelihood + log_weights, axis=1)) / np.log(2)


def _layout_probabilities(
    case: PressureCase, layouts: tuple[Hypothesis, ...], log_weights: NDArray[np.float64]
) -> list[dict[str, object]]:
    return [
        {"hypothesis": layouts[i].specification(case), "probability": float(np.exp(log_weights[i]))}
        for i in np.argsort(-log_weights)
    ]


def choose_monitor(
    case: PressureCase,
    host: NDArray[np.float64],
    conditioning_pa: NDArray[np.float64],
    seed: int,
) -> WellDesign:
    """Commit to a passive site using only the first west-well conditioning observations."""
    model = PressureModel(case)
    candidates = _layouts(case)
    fits = []
    calls = 0
    unconverged = 0
    logger.info("Well design: fitting %d allowed layouts to the west-well history", len(candidates))
    for hypothesis, prior_probability in candidates:
        fit, count, converged = _fit_layout(
            model, host, conditioning_pa, hypothesis, prior_probability
        )
        fits.append(fit)
        calls += count
        unconverged += not converged
    fits.sort(key=lambda fit: fit.log_weight, reverse=True)
    log_weights = np.array([fit.log_weight for fit in fits])
    log_weights -= logsumexp(log_weights)
    cutoff = np.searchsorted(np.cumsum(np.exp(log_weights)), RETAINED_PROBABILITY) + 1
    retained_mass = np.exp(log_weights[:cutoff]).sum()
    fits = fits[:cutoff]
    log_weights = log_weights[:cutoff] - logsumexp(log_weights[:cutoff])
    weights = np.exp(log_weights)
    logger.info("Well design: predicting at candidate sites from %d retained layouts", len(fits))

    sites = tuple(product((0.125, 0.375, 0.625, 0.875), repeat=2))
    means, factors = _forecast_sites(case, host, sites, fits)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 3]))
    labels = rng.choice(len(fits), size=INFORMATION_SAMPLES, p=weights)
    latent = rng.standard_normal((INFORMATION_SAMPLES, 2))
    steps = means.shape[1]
    noise = rng.standard_normal((INFORMATION_SAMPLES, 2 * steps))
    west_only = _information_gain(
        means[:, :, 0], factors[:, :, 0], log_weights, labels, latent, noise[:, :steps]
    )
    ranking = []
    joint_predictions = []
    for i, site in enumerate(sites, start=1):
        joint_means = np.concatenate((means[:, :, 0], means[:, :, i]), axis=1)
        joint_factors = np.concatenate((factors[:, :, 0], factors[:, :, i]), axis=1)
        joint_predictions.append((joint_means, joint_factors))
        joint = _information_gain(joint_means, joint_factors, log_weights, labels, latent, noise)
        # Mutual-information chain rule (Cover and Thomas, 2006, Theorem 2.5.2):
        # subtract the west-only term to isolate the monitor's additional information.
        gain = joint - west_only
        ranking.append(
            {
                "site_fraction": site,
                "site_m": tuple(coord * case.length_m for coord in site),
                "additional_information_bits": float(gain.mean()),
                "monte_carlo_se_bits": float(gain.std(ddof=1) / np.sqrt(gain.size)),
            }
        )
    ranking.sort(key=lambda row: row["additional_information_bits"], reverse=True)
    best = ranking[0]
    best_means, best_factors = joint_predictions[sites.index(best["site_fraction"])]
    layouts = tuple(fit.hypothesis for fit in fits)
    return WellDesign(
        best["site_fraction"],
        {
            "method": "layout mutual information with Laplace weights and linearized predictions",
            "layout_count": len(candidates),
            "retained_probability": float(retained_mass),
            "layouts_at_optimizer_limit": unconverged,
            "simulator_calls": calls + len(fits),
            "monte_carlo_samples": INFORMATION_SAMPLES,
            "layout_entropy_bits": float(-weights @ log_weights / np.log(2)),
            "west_only_information_bits": float(west_only.mean()),
            "decision_hour": case.conditioning_end_s / 3600,
            "acquisition_end_hour": case.monitor_fit_end_s / 3600,
            "selected_site_m": best["site_m"],
            "site_ranking": ranking,
            "layout_probabilities_before_acquisition": _layout_probabilities(
                case, layouts, log_weights
            ),
        },
        layouts,
        log_weights,
        best_means,
        best_factors,
    )
