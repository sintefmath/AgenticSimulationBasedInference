"""Rank passive well sites by information about the discrete fault layout."""

from dataclasses import dataclass, field, replace
from itertools import product
from time import perf_counter

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import cho_solve, solve_triangular
from scipy.optimize import least_squares
from scipy.special import expit, logsumexp

from adaptive_well.candidate import FAULT_LOGIT_PRIOR_MEAN, FAULT_LOGIT_PRIOR_STD
from adaptive_well.geology import BackgroundPermeabilityPrior, FaultGeometry, permeability_field
from adaptive_well.hypotheses import FaultLayout, fault_center_bounds
from adaptive_well.pressure_case import PressureCase
from controller.progress import logger, track_progress
from numerical.pressure import PressureModel

INFORMATION_SAMPLES = 4096
RETAINED_PROBABILITY = 0.9999


@dataclass(frozen=True)
class _LayoutFit:
    layout: FaultLayout
    parameters: NDArray[np.float64]
    conditioning_jacobian: NDArray[np.float64]
    conditioning_root: NDArray[np.float64]
    log_weight: float


@dataclass(frozen=True)
class _LayoutForecast:
    """The retained layout mixture for the joint west and monitor pressure forecast."""

    layouts: tuple[FaultLayout, ...]
    log_weights: NDArray[np.float64]
    means: NDArray[np.float64]
    roots: NDArray[np.float64]


@dataclass(frozen=True)
class WellDesign:
    """The committed location and the public evidence supporting it."""

    site: tuple[float, float]
    summary: dict[str, object]
    _predictive: _LayoutForecast = field(repr=False)

    def acquired_probabilities(
        self, case: PressureCase, readings_pa: NDArray[np.float64]
    ) -> list[dict[str, object]]:
        """Update retained layout probabilities with the new west and monitor readings."""
        predictive = self._predictive
        sample = (readings_pa.T.ravel() - case.initial_pressure_pa) / case.observation_std_pa
        log_weights = (
            predictive.log_weights
            + _predictive_log_likelihood(sample[None, :], predictive.means, predictive.roots)[0]
        )
        return _layout_probabilities(case, predictive.layouts, log_weights - logsumexp(log_weights))


def _layouts(case: PressureCase) -> list[tuple[FaultLayout, float]]:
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

    # There's only one layout with no faults, so it gets the full third.
    layouts = [(FaultLayout(), 1 / 3)]

    # Split a third across all single-fault placements, vertical or horizontal.
    single_faults = vertical + horizontal
    for fault in single_faults:
        probability = 1 / (3 * len(single_faults))
        layouts.append((FaultLayout((fault,)), probability))

    # Pair each vertical fault with every horizontal fault and split a third
    # evenly among those pairs.
    pair_count = len(vertical) * len(horizontal)
    for pair in product(vertical, horizontal):
        probability = 1 / (3 * pair_count)
        layouts.append((FaultLayout(pair), probability))

    return layouts


def _pressure_and_jacobian(
    model: PressureModel[PressureCase],
    background_prior: BackgroundPermeabilityPrior,
    layout: FaultLayout,
    parameters: NDArray[np.float64],
    steps: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    n_background_params = background_prior.parameter_count
    background = background_prior.permeability(parameters[:n_background_params])
    ratios = expit(parameters[n_background_params:])
    field = permeability_field(background, layout.faults, ratios)
    result = model.simulate_with_log_permeability_sensitivities(field, steps)
    background_jacobian = result.response_jacobian_pa
    fault_jacobian = np.empty((background_jacobian.shape[0], ratios.size))
    grid_jacobian = background_jacobian.reshape(background_jacobian.shape[0], *background.shape)
    # The permeability follows the lowest multiplier. At a tie, use the first fault's
    # one-sided derivative; the tied surface has zero measure under the contrast prior.
    assigned = np.zeros(background.shape, dtype=bool)
    for i, (fault, ratio) in enumerate(zip(layout.faults, ratios, strict=True)):
        affected = fault.cell_slice
        controls_cell = (field[affected] == background[affected] * ratio) & ~assigned[affected]
        fault_jacobian[:, i] = (1 - ratio) * grid_jacobian[:, affected[0], affected[1]][
            :, controls_cell
        ].sum(axis=1)
        assigned[affected] |= controls_cell
    return result.responses_pa, np.column_stack((background_jacobian, fault_jacobian))


def _scale_by_prior(
    jacobian: NDArray[np.float64], background_prior: BackgroundPermeabilityPrior
) -> NDArray[np.float64]:
    """Right-multiply the pressure derivatives by the joint prior covariance root."""
    n_background_params = background_prior.parameter_count
    return np.column_stack(
        (
            jacobian[:, :n_background_params] @ background_prior.log_covariance_root,
            jacobian[:, n_background_params:] * FAULT_LOGIT_PRIOR_STD,
        )
    )


def _fit_layout(
    model: PressureModel[PressureCase],
    background_prior: BackgroundPermeabilityPrior,
    observed: NDArray[np.float64],
    layout: FaultLayout,
    prior_probability: float,
) -> tuple[_LayoutFit, bool]:
    """Estimate permeability from pressure readings for one fixed fault layout.

    Fit the background permeability of each grid cell and one permeability
    multiplier per fault. ``observed`` contains the pressure readings we have
    from the west well when we choose the monitor site. Nonlinear least squares
    searches for a best fit by balancing pressure mismatch against the parameter
    priors.

    For m pressure readings and p fitted parameters, the Jacobian has shape
    ``(m + p, p)`` with one column per fitted parameter. The first m rows
    correspond to pressure mismatches divided by the observation standard
    deviation.

    ES-MDA fits an ensemble of permeability fields for a fixed layout.
    Comparing layouts also requires evidence: how well each layout predicts
    the west-well readings on average as we vary the rock's permeability and
    how much each fault reduces it. The average gives more weight to values
    we considered more likely before seeing the readings. The Laplace
    approximation estimates this average using a Gaussian around the best fit,
    with a width set by how quickly the fit worsens nearby. We multiply the
    evidence by the layout's prior probability to weight it when choosing the
    monitor site.

    Return the fit and the optimizer's success flag.
    """
    n_background_params = background_prior.parameter_count
    faults = len(layout.faults)
    n_params = n_background_params + faults
    prior_jacobian = np.eye(n_params)
    case = model.case

    def to_model_parameters(standardized: NDArray[np.float64]) -> NDArray[np.float64]:
        """Convert standardized inputs to cell log-permeability ratios and fault logits.

        The background prior scales and correlates the cell values. The fault
        prior scales and shifts the logits. The optimizer uses the standardized
        inputs directly as prior residuals.
        """
        background_log_ratios = (
            background_prior.log_covariance_root @ standardized[:n_background_params]
        )
        fault_logits = (
            FAULT_LOGIT_PRIOR_MEAN + FAULT_LOGIT_PRIOR_STD * standardized[n_background_params:]
        )
        return np.concatenate((background_log_ratios, fault_logits))

    def evaluate(
        standardized: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        pressure, derivative = _pressure_and_jacobian(
            model,
            background_prior,
            layout,
            to_model_parameters(standardized),
            case.conditioning_end_step,
        )
        data_residual = (pressure - observed) / case.observation_std_pa
        residual = np.concatenate((data_residual, standardized))
        data_jacobian = _scale_by_prior(derivative, background_prior) / case.observation_std_pa
        return residual, np.vstack((data_jacobian, prior_jacobian))

    def residual_at(standardized: NDArray[np.float64]) -> NDArray[np.float64]:
        return evaluate(standardized)[0]

    def jacobian_at(standardized: NDArray[np.float64]) -> NDArray[np.float64]:
        return evaluate(standardized)[1]

    fault_lower = (-15.0 - FAULT_LOGIT_PRIOR_MEAN) / FAULT_LOGIT_PRIOR_STD
    fault_upper = (8.0 - FAULT_LOGIT_PRIOR_MEAN) / FAULT_LOGIT_PRIOR_STD
    bounds = (
        np.concatenate((np.full(n_background_params, -np.inf), np.full(faults, fault_lower))),
        np.concatenate((np.full(n_background_params, np.inf), np.full(faults, fault_upper))),
    )

    # For this fault layout, adjust the background permeability and fault contrasts
    # to match the west-well readings, balancing fit against the parameter priors.
    #
    # Then estimate how likely this layout is to produce the observed pressures
    # across plausible values of permeability and fault contrast. Use the best
    # fit and how quickly it worsens when those values change. Combine that
    # estimate with how likely we thought the layout was before seeing the data.
    fit = least_squares(
        residual_at,
        np.zeros(n_params),
        jac=jacobian_at,
        bounds=bounds,
        tr_solver="lsmr",
        max_nfev=40,
        ftol=3e-5,
        xtol=3e-5,
    )
    # Laplace evidence with Gauss–Newton curvature; see MacKay (1992), Eq. (2.6).
    # https://doi.org/10.1162/neco.1992.4.3.415
    # J is conditioning_jacobian. It tells us how each pressure mismatch changes
    # when we nudge a fitted parameter: one row per reading, one column per parameter.
    conditioning_jacobian = fit.jac[: observed.size].copy()

    # The layout score uses the determinant of I + J.T @ J. Here I is the
    # identity matrix that accounts for the priors, with one row and column per
    # parameter. I + J @ J.T gives the same determinant using an identity matrix
    # with one row and column per reading. There are far fewer readings than
    # parameters, so this takes less work to compute.
    conditioning_root = np.linalg.cholesky(
        np.eye(observed.size) + conditioning_jacobian @ conditioning_jacobian.T
    )
    # Start with the layout's log prior. The fit cost penalizes pressure errors
    # and parameter values far from their prior means. The last term gives less
    # weight to layouts that fit well only over a narrow range of parameters.
    log_weight = np.log(prior_probability) - fit.cost - np.log(conditioning_root.diagonal()).sum()
    return (
        _LayoutFit(
            layout,
            to_model_parameters(fit.x),
            conditioning_jacobian,
            conditioning_root,
            float(log_weight),
        ),
        bool(fit.success),
    )


def _forecast_sites(
    case: PressureCase,
    background_prior: BackgroundPermeabilityPrior,
    sites: tuple[tuple[float, float], ...],
    layouts: list[_LayoutFit],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Linearize the joint posterior predictive in observation-noise units."""
    start = case.conditioning_end_step
    end = int(case.monitor_fit_end_s / case.time_step_s)
    design_case = replace(case, monitor_sites=sites, final_end_s=case.monitor_fit_end_s)
    model = PressureModel(design_case)
    n_steps = end - start
    n_gauges = len(sites) + 1
    means = np.empty((len(layouts), n_gauges * n_steps))
    covariances = np.empty((len(layouts), means.shape[1], means.shape[1]))
    after_cutoff = np.arange(start * n_gauges, end * n_gauges).reshape(n_steps, n_gauges).T.ravel()
    observation_noise = np.eye(means.shape[1])
    for i, fit in enumerate(track_progress(layouts, "Forecasting layouts")):
        pressure, derivative = _pressure_and_jacobian(
            model, background_prior, fit.layout, fit.parameters, end
        )
        # Store all west readings first, then the readings for each monitor site.
        means[i] = (pressure[after_cutoff] - case.initial_pressure_pa) / case.observation_std_pa
        future = (
            _scale_by_prior(derivative[after_cutoff], background_prior) / case.observation_std_pa
        )
        cross = future @ fit.conditioning_jacobian.T
        # Woodbury: apply (I + J.T @ J)^-1 without a parameter-space posterior root.
        update = cho_solve((fit.conditioning_root, True), cross.T)
        posterior = future - update.T @ fit.conditioning_jacobian
        covariance = posterior @ future.T
        covariances[i] = observation_noise + (covariance + covariance.T) * 0.5
    return means, covariances


def _predictive_log_likelihood(
    samples: NDArray[np.float64],
    means: NDArray[np.float64],
    roots: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Evaluate each layout's Gaussian predictive, dropping the common normalizing constant."""
    values = np.empty((means.shape[0], samples.shape[0]))
    for i, (mean, root) in enumerate(zip(means, roots, strict=True)):
        standardized = solve_triangular(root, (samples - mean).T, lower=True)
        values[i] = -0.5 * np.square(standardized).sum(axis=0) - np.log(root.diagonal()).sum()
    return values.T


def _information_gain(
    means: NDArray[np.float64],
    roots: NDArray[np.float64],
    log_weights: NDArray[np.float64],
    labels: NDArray[np.int64],
    noise: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Draw outcomes and return pointwise mutual information in bits.

    Each value is one term of the Monte Carlo model-discrimination estimator
    in Murphy (2026), Appendix A.9, Eq. (62):
    https://arxiv.org/html/2608.09696v5#A1.E62
    """
    samples = means[labels] + np.matvec(roots[labels], noise)
    log_likelihood = _predictive_log_likelihood(samples, means, roots)
    chosen = log_likelihood[np.arange(labels.size), labels]
    return (chosen - logsumexp(log_likelihood + log_weights, axis=1)) / np.log(2)


def _layout_probabilities(
    case: PressureCase, layouts: tuple[FaultLayout, ...], log_weights: NDArray[np.float64]
) -> list[dict[str, object]]:
    return [
        {"hypothesis": layouts[i].specification(case), "probability": float(np.exp(log_weights[i]))}
        for i in np.argsort(-log_weights)
    ]


def choose_monitor(
    case: PressureCase,
    background_prior: BackgroundPermeabilityPrior,
    conditioning_pa: NDArray[np.float64],
    seed: int,
) -> WellDesign:
    """Choose a passive monitor site to help distinguish fault layouts.

    Use the initial west-well pressure readings to estimate how likely each
    layout is. Forecast future pressures and rank sites by how much their
    readings would help tell layouts apart beyond what the west well alone
    would show. Return the top site, the ranking, and the forecast used to
    update layout probabilities when new readings arrive.
    """
    started = perf_counter()
    model = PressureModel(case)
    candidates = _layouts(case)
    sites = tuple(product((0.125, 0.375, 0.625, 0.875), repeat=2))
    logger.info(
        "Well design: comparing %d fault layouts and %d monitor sites", len(candidates), len(sites)
    )
    fits = []
    unconverged = 0
    for layout, prior_probability in track_progress(candidates, "Fitting layouts"):
        fit, converged = _fit_layout(
            model, background_prior, conditioning_pa, layout, prior_probability
        )
        fits.append(fit)
        unconverged += not converged
    fits.sort(key=lambda fit: fit.log_weight, reverse=True)
    log_weights = np.array([fit.log_weight for fit in fits])
    log_weights -= logsumexp(log_weights)
    cutoff = np.searchsorted(np.cumsum(np.exp(log_weights)), RETAINED_PROBABILITY) + 1
    retained_mass = np.exp(log_weights[:cutoff]).sum()
    fits = fits[:cutoff]
    log_weights = log_weights[:cutoff] - logsumexp(log_weights[:cutoff])
    weights = np.exp(log_weights)
    means, covariances = _forecast_sites(case, background_prior, sites, fits)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 3]))
    labels = rng.choice(len(fits), size=INFORMATION_SAMPLES, p=weights)
    steps = means.shape[1] // (len(sites) + 1)
    noise = rng.standard_normal((INFORMATION_SAMPLES, 2 * steps))
    # Use a west-first Cholesky factor so the same noise draws give the same west
    # readings for every site and the west-only forecast.
    west_columns = np.arange(steps)
    score_forecasts = [(None, west_columns)]
    for i, site in enumerate(sites, start=1):
        monitor_columns = np.arange(i * steps, (i + 1) * steps)
        columns = np.concatenate((west_columns, monitor_columns))
        score_forecasts.append((site, columns))
    ranking = []
    joint_predictions = []
    for site, columns in track_progress(score_forecasts, "Scoring forecasts"):
        pressures = means[:, columns]
        roots = np.linalg.cholesky(covariances[:, columns[:, None], columns])
        information = _information_gain(
            pressures, roots, log_weights, labels, noise[:, : len(columns)]
        )
        if site is None:
            west_only = information
            continue
        joint_predictions.append((pressures, roots))
        # Mutual-information chain rule (Cover and Thomas, 2006, Theorem 2.5.2):
        # subtract the west-only term to isolate the monitor's additional information.
        gain = information - west_only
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
    best_site = best["site_fraction"]
    best_means, best_roots = joint_predictions[sites.index(best_site)]
    layouts = tuple(fit.layout for fit in fits)
    summary = {
        "method": "layout mutual information with joint Laplace predictions for background "
        "permeability and fault contrasts",
        "host_parameter_count": background_prior.parameter_count,
        "layout_count": len(candidates),
        "retained_probability": float(retained_mass),
        "layouts_at_optimizer_limit": unconverged,
        "wall_seconds": perf_counter() - started,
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
    }
    winning_forecast = _LayoutForecast(
        layouts=layouts,
        log_weights=log_weights,
        means=best_means,
        roots=best_roots,
    )
    return WellDesign(site=best_site, summary=summary, _predictive=winning_forecast)
