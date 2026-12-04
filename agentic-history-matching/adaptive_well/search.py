"""Own sequential hypothesis evaluations, budget accounting, and frozen search decisions."""

from copy import deepcopy
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from adaptive_well.candidate import NUMBER_OF_ITERATIONS, CandidateFit, condition_candidate
from adaptive_well.geology import BackgroundPermeabilityPrior
from adaptive_well.hypotheses import build_fault_layout, fault_center_bounds
from adaptive_well.local import LocalExecutor
from adaptive_well.pressure_case import PressureCase
from controller.progress import ProgressSection, logger
from numerical.pressure import PressureModel


class ProposalRejected(ValueError):
    """Reject a hypothesis before numerical evaluation starts."""


@dataclass(frozen=True)
class FrozenSelection:
    """Keep the chosen candidate and completed fits on the host for final grading."""

    summary: dict[str, object]
    candidates: dict[str, CandidateFit]
    settings: dict[str, object]


class SearchController:
    """Run a bounded sequential search, storing only completed candidate evaluations."""

    def __init__(
        self,
        conditioning: NDArray[np.float64],
        validation: NDArray[np.float64],
        case: PressureCase,
        background_prior: BackgroundPermeabilityPrior,
        realizations: int,
        seed: int,
        max_evaluations: int,
        max_model_calls: int,
    ) -> None:
        self.case = case
        self.conditioning = conditioning
        self.validation = validation
        self.background_prior = background_prior
        self.realizations = realizations
        self.seed = seed
        self.max_model_calls = max_model_calls
        self.simulations_per_candidate = (NUMBER_OF_ITERATIONS + 1) * realizations
        self.max_simulations = self.simulations_per_candidate * max_evaluations
        self.max_evaluations = max_evaluations
        self.adequacy_threshold_pa = 2 * self.case.observation_std_pa
        self.model = PressureModel(self.case)
        self._evaluations: dict[str, tuple[CandidateFit, str]] = {}
        self._model_calls: list[dict[str, str]] = []
        self._selection: FrozenSelection | None = None
        logger.info(
            "Search budgets: candidates<=%d; simulator calls<=%d "
            "(%d per candidate, including the baseline); model requests<=%d",
            self.max_evaluations,
            self.max_simulations,
            self.simulations_per_candidate,
            self.max_model_calls,
        )
        logger.info(
            "Scores in Pa: RMSE=root mean squared error; "
            "CRPS=continuous ranked probability score (lower is better)"
        )
        self.ranking_metric = "validation CRPS" if self.validation.size else "conditioning RMSE"
        self.adequacy_rule = (
            "conditioning and validation RMSE <= 2 observation standard deviations"
            if self.validation.size
            else "conditioning RMSE <= 2 observation standard deviations"
        )
        logger.info("Pressure-error check: %s; passing is not proof of geology", self.adequacy_rule)

    def evaluate(self, specification: object, reason: str) -> dict[str, object]:
        """Validate and evaluate one hypothesis inline, reusing equivalent evaluations.

        Proposal rejections are correctable; numerical and host failures propagate unchanged.
        """
        if self._selection is not None:
            raise ProposalRejected("search is already closed")
        try:
            layout = build_fault_layout(specification, self.case)
            faults = layout.faults
            if faults and not self._evaluations:
                raise ValueError("evaluate the no-fault baseline before fault candidates")
            identifier = layout.identifier(self.case)
            existing = self._evaluations.get(identifier)
            if existing is None and len(self._evaluations) >= self.max_evaluations:
                raise ValueError("hypothesis-evaluation budget exhausted")
        except ValueError as error:
            raise ProposalRejected(str(error)) from error
        details = (f"ID: {identifier}",)
        if not faults:
            details += ("Structure: no fault; fit background permeability only",)
        else:
            cell_width_m = self.case.length_m / self.case.grid_size
            details += (f"Fault width: {2 * cell_width_m:g} m",)
            for fault in faults:
                axis = "x" if fault.orientation == "vertical" else "y"
                center_m = fault.center_index * cell_width_m
                details += (
                    f"{fault.orientation.capitalize()} fault center: {axis}={center_m:g} m",
                )
        if existing is not None:
            logger.info(
                ProgressSection(
                    "PROPOSAL REUSED",
                    (
                        *details,
                        "Reusing completed evaluation",
                    ),
                    rationale=reason,
                )
            )
            return self.public_evaluation(identifier)
        count = len(self._evaluations)
        title = "NEW HYPOTHESIS"
        if count == 0:
            title = "PREDECLARED BASELINE"
            details += ("Source: predeclared; not an LLM proposal",)
        planned_calls = self.simulations_per_candidate
        logger.info(
            ProgressSection(
                f"{title} - CANDIDATE {count + 1}/{self.max_evaluations}",
                (
                    *details,
                    f"Evaluating inline; at most {planned_calls} simulator calls",
                ),
                rationale=reason,
            )
        )
        executor = LocalExecutor(self.model, self.background_prior, planned_calls)
        fit = condition_candidate(
            layout,
            executor,
            self.conditioning,
            self.validation,
            identifier,
            self.realizations,
            self.seed,
        )
        self._evaluations[identifier] = (fit, reason)
        result = fit.summary
        pressure_check = "PASSED" if self.adequate(result) else "FAILED"
        logger.info(
            ProgressSection(
                "CANDIDATE RESULT",
                (
                    f"ID: {identifier}",
                    f"Conditioning RMSE: {result['conditioning_rmse_final_pa']:.2f} Pa",
                    *(
                        (
                            f"Validation RMSE: {result['validation']['rmse_pa']:.2f} Pa",
                            f"Validation CRPS: {result['validation']['crps_pa']:.2f} Pa",
                        )
                        if self.validation.size
                        else ()
                    ),
                    f"Pressure-error check: {pressure_check}",
                    f"Simulator calls: {executor.simulations}/{planned_calls}; "
                    f"elapsed time: {result['wall_seconds']:.2f}s",
                ),
            )
        )
        return self.public_evaluation(identifier)

    def public_evaluation(self, candidate_id: str) -> dict[str, object]:
        """Expose conditioning/validation scores and residuals without protected data."""
        fit, reason = self._evaluations[candidate_id]
        result = fit.summary
        public_result = {
            key: result[key]
            for key in (
                "conditioning_rmse_history_pa",
                "conditioning_rmse_final_pa",
                "validation",
                "parameters",
                "diagnostics",
                "simulator_calls",
                "wall_seconds",
            )
        }
        public_result["adequacy_gate_passed"] = self.adequate(result)
        return deepcopy(
            {
                "run_id": candidate_id,
                "hypothesis": result["hypothesis"],
                "reason": reason,
                "result": public_result,
            }
        )

    def adequate(self, result: dict[str, object]) -> bool:
        """Require observed pressure errors <= twice the observation-error std.

        The 2x cutoff is a heuristic allowance for noise and model mismatch,
        not a statistically calibrated acceptance test.
        """
        return result["conditioning_rmse_final_pa"] <= self.adequacy_threshold_pa and (
            not self.validation.size
            or result["validation"]["rmse_pa"] <= self.adequacy_threshold_pa
        )

    def _charged_simulator_calls(self) -> int:
        return sum(fit.summary["simulator_calls"] for fit, _ in self._evaluations.values())

    def snapshot(self) -> dict[str, object]:
        """Return completed evaluations and spent/remaining budgets."""
        calls = len(self._model_calls)
        simulator_calls = self._charged_simulator_calls()
        selection = self._selection
        return {
            "schema_version": 5,
            "closed": selection is not None,
            "outcome": selection.summary["outcome"] if selection is not None else None,
            "reason": selection.summary["reason"] if selection is not None else None,
            "evaluations": [self.public_evaluation(identifier) for identifier in self._evaluations],
            "remaining_evaluations": self.max_evaluations - len(self._evaluations),
            "remaining_simulator_calls": self.max_simulations - simulator_calls,
            "charged_simulator_calls": simulator_calls,
            "model_calls": calls,
            "remaining_model_calls": self.max_model_calls - calls,
        }

    def record_model_call(self, call_id: str, provider: str, model: str) -> None:
        """Record and count a model request before host dispatch."""
        self._model_calls.append({"provider": provider, "model": model})
        logger.info(
            ProgressSection(
                f"LLM REQUEST {len(self._model_calls)}/{self.max_model_calls}",
                (
                    f"Model: {provider} / {model}",
                    "Awaiting decision: propose a hypothesis or finish search",
                    f"Call: {call_id}",
                ),
            )
        )

    def public_evidence(self) -> dict[str, object]:
        """Expose controls and conditioning observations, not raw validation/final data or truth.

        Public means agent-visible. Validation scores arrive through public_evaluation.
        Gauges are colocated with wells, and observations follow well order.
        """
        values = self.case.conditioning_matrix(self.case.pressure_change_bar(self.conditioning))
        return {
            "schema_version": 8,
            "physics": self.case.settings(),
            "background_prior": self.background_prior.specification(),
            "boundary_condition": self.case.boundary_condition,
            "gauge_ids": list(self.case.gauge_ids),
            "well_positions_fraction": self.case.well_positions.tolist(),
            "well_order": list(self.case.gauge_ids),
            "observation_order": "time, then well",
            "rates_m3_s": self.case.rates.tolist(),
            "times_hours": (self.case.observation_times_s[: values.shape[0]] / 3600).tolist(),
            "observed_pressure_change_bar": values.tolist(),
            "hypothesis_grammar": {
                "kinds": ["fault", "fault_pair"],
                "orientations": ["vertical", "horizontal"],
                "fault_center_bounds": list(fault_center_bounds(self.case)),
                "fault_width_m": 2 * self.case.length_m / self.case.grid_size,
                "geometry_rule": (
                    "propose one fault or one of each orientation; center fractions are along x "
                    "for vertical faults or y for horizontal faults; centers snap to grid lines; "
                    "each fault spans the other axis and is two cells wide, with at least one "
                    "cell on either side"
                ),
                "intersection_rule": "the lower permeability multiplier applies at the crossing",
                "conditioned_parameters": [
                    f"{self.background_prior.parameter_count} "
                    "cellwise background log-permeabilities",
                    "one contrast (faulted / unfaulted permeability ratio) per fault",
                ],
                "fixed_inference": (
                    f"{self.realizations} realizations and {NUMBER_OF_ITERATIONS} equal-inflation "
                    "ES-MDA updates for every candidate; independent Gaussian observation error"
                ),
            },
            "adequacy_rule": (
                self.adequacy_rule + "; prototype error check, not proof of geological truth"
            ),
        }

    def finish(self, outcome: str, reason: str) -> dict[str, object]:
        """Freeze completed fits for the grader and return only the proposer-facing state."""
        if self._selection is not None:
            raise ValueError("search is already closed")
        candidates = {identifier: fit for identifier, (fit, _) in self._evaluations.items()}
        records = [
            {**fit.summary, "candidate_id": identifier} for identifier, fit in candidates.items()
        ]
        ranked = sorted(
            records,
            key=lambda record: (
                record["validation"]["crps_pa"]
                if self.validation.size
                else record["conditioning_rmse_final_pa"]
            ),
        )
        if outcome == "adequate" and not self.adequate(ranked[0]):
            raise ValueError(
                f"best evaluated hypothesis fails the pressure-error check: {self.adequacy_rule}"
            )
        models = dict.fromkeys((call["provider"], call["model"]) for call in self._model_calls)
        summary = {
            "schema_version": 5,
            "status": "succeeded",
            "outcome": outcome,
            "reason": reason,
            "candidates": records,
            "selected_candidate_id": ranked[0]["candidate_id"],
            "selected_family": ranked[0]["family"],
            ("validation_ranking" if self.validation.size else "conditioning_ranking"): [
                record["candidate_id"] for record in ranked
            ],
            "selection_rule": (
                f"lowest {self.ranking_metric} among tested hypotheses; adequacy checked separately"
            ),
            "simulator_calls": self._charged_simulator_calls(),
            "wall_seconds": sum(record.get("wall_seconds", 0) for record in records),
            "model_calls": len(self._model_calls),
            "proposer_models": [
                {"provider": provider, "model": model} for provider, model in models
            ],
            "proposer_mode": "live_llm",
        }
        settings = {
            "schema_version": 7,
            "case": self.case.settings(),
            "realizations": self.realizations,
            "seed": self.seed,
            "host_prior": self.background_prior.specification(),
            "max_simulations": self.max_simulations,
            "max_evaluations": self.max_evaluations,
            "max_model_calls": self.max_model_calls,
            "adequacy_rule": self.adequacy_rule,
            "mode": "hypothesis_search",
        }
        self._selection = FrozenSelection(summary, candidates, settings)
        logger.info(
            ProgressSection(
                "SEARCH DECISION",
                (
                    f"Search frozen; outcome: {outcome}",
                    f"Selected: {ranked[0]['candidate_id']}",
                    f"Completed candidates: {len(records)}",
                ),
                rationale=reason,
            )
        )
        for position, record in enumerate(ranked, start=1):
            logger.info(
                "Rank %d: %s (%s); %s=%.2f Pa (lower is better); pressure-error check=%s",
                position,
                record["candidate_id"],
                record["family"],
                self.ranking_metric,
                record["validation"]["crps_pa"]
                if self.validation.size
                else record["conditioning_rmse_final_pa"],
                "passed" if self.adequate(record) else "failed",
            )
        logger.info(
            "Search usage: model requests=%d/%d; charged simulator calls=%d/%d",
            summary["model_calls"],
            self.max_model_calls,
            summary["simulator_calls"],
            self.max_simulations,
        )
        return self.snapshot()

    @property
    def selection(self) -> FrozenSelection:
        """Expose the frozen selection to the experiment driver after search ends."""
        if self._selection is None:
            raise RuntimeError("search has not closed")
        return self._selection
