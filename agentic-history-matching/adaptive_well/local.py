"""Execute labeled ensemble realizations serially and account for every attempted simulator call."""

import numpy as np
from numpy.typing import NDArray
from scipy.special import expit

from adaptive_well.geology import BackgroundPermeabilityPrior, permeability_field
from adaptive_well.hypotheses import FaultLayout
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
        background_prior: BackgroundPermeabilityPrior,
        max_simulations: int,
    ) -> None:
        self.model = model
        self.background_prior = background_prior
        self.max_simulations = max_simulations
        self.simulations = 0
        self.max_balance_error_m3 = 0.0

    def batch(
        self,
        layout: FaultLayout,
        parameters: NDArray[np.float64],
        steps: int,
    ) -> NDArray[np.float64]:
        """Return observations by realizations, or fail with a stable realization ID."""
        faults = layout.faults
        n_background_params = self.background_prior.parameter_count
        if parameters.ndim != 2 or parameters.shape[0] != n_background_params + len(faults):
            raise ValueError("expected one background parameter per cell and one per fault")
        observations = steps * len(self.model.case.gauge_ids)
        runs = parameters.shape[1]
        responses = np.empty((observations, runs))
        milestone = max(1, (runs + 4) // 5)
        for realization, draw in enumerate(parameters.T):
            try:
                background = self.background_prior.permeability(draw[:n_background_params])
                field = permeability_field(background, faults, expit(draw[n_background_params:]))
                self.simulations += 1
                result = self.model.simulate(field, steps)
                responses[:, realization] = result.responses_pa
                self.max_balance_error_m3 = max(
                    self.max_balance_error_m3, result.max_balance_error_m3
                )
            except (ValueError, FloatingPointError, RuntimeError) as error:
                realization_id = realization_ids(runs)[realization]
                raise RealizationFailure(layout.family, realization_id, str(error)) from error
            completed = realization + 1
            if completed % milestone == 0 or completed == runs:
                logger.info(
                    "%s batch: %d/%d realizations complete; candidate simulator calls=%d/%d",
                    layout.family,
                    completed,
                    runs,
                    self.simulations,
                    self.max_simulations,
                )
        return responses
