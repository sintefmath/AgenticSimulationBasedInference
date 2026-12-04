"""Execute labeled ensemble realizations serially and account for every attempted simulator call."""

import numpy as np
from numpy.typing import NDArray
from scipy.special import expit

from adaptive_well.geology import permeability_field
from adaptive_well.hypotheses import Hypothesis
from adaptive_well.pressure_case import PressureCase
from controller.progress import logger
from numerical.pressure import PressureModel


def realization_ids(count: int) -> NDArray[np.str_]:
    """Label ensemble columns in submission order; artifacts and failures share these IDs."""
    return np.array([f"realization_{realization:04d}" for realization in range(count)])


class RealizationFailure(RuntimeError):
    """Identify a failed realization; abort its candidate without dropping or zero-filling it."""

    def __init__(self, family: str, realization_id: str, reason: str) -> None:
        super().__init__(f"{family}/{realization_id}: {reason}")


class LocalExecutor:
    """Own serial ensemble execution and simulator-call accounting for one candidate."""

    def __init__(
        self,
        model: PressureModel[PressureCase],
        host_permeability_m2: NDArray[np.float64],
        max_simulations: int,
    ) -> None:
        self.model = model
        self.host_permeability_m2 = host_permeability_m2
        self.max_simulations = max_simulations
        self.simulations = 0
        self.max_balance_error_m3 = 0.0

    def batch(
        self,
        hypothesis: Hypothesis,
        parameters: NDArray[np.float64],
        steps: int,
    ) -> NDArray[np.float64]:
        """Return observations by realizations, or fail with a stable realization ID."""
        faults = hypothesis.faults
        if parameters.ndim != 2 or parameters.shape[0] != len(faults):
            raise ValueError("expected one parameter row per fault")
        contrasts = expit(parameters).T if faults else parameters.T[:1]
        observations = steps * len(self.model.case.gauge_ids)
        runs = len(contrasts)
        responses = np.empty((observations, runs))
        milestone = max(1, (runs + 4) // 5)
        for realization, ratios in enumerate(contrasts):
            try:
                field = permeability_field(self.host_permeability_m2, faults, ratios)
                self.simulations += 1
                result = self.model.simulate(field, steps)
                responses[:, realization] = result.responses_pa
                self.max_balance_error_m3 = max(
                    self.max_balance_error_m3, result.max_balance_error_m3
                )
            except (ValueError, FloatingPointError, RuntimeError) as error:
                realization_id = realization_ids(runs)[realization]
                raise RealizationFailure(hypothesis.family, realization_id, str(error)) from error
            completed = realization + 1
            if completed % milestone == 0 or completed == runs:
                logger.info(
                    "%s batch: %d/%d realizations complete; candidate simulator calls=%d/%d",
                    hypothesis.family,
                    completed,
                    runs,
                    self.simulations,
                    self.max_simulations,
                )
        if not faults:
            # One clean trajectory feeds independent draws of observation noise.
            return np.repeat(responses, parameters.shape[1], axis=1)
        return responses
