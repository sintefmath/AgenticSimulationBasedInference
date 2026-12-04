"""Define the adaptive experiment's wells, controls, observations, and data cutoffs."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from numerical.observations import Phase as Phase
from numerical.well_controls import WellControlInterval as WellControlInterval

MONITOR_DECISION_TIME_S = 32 * 3600.0


@dataclass(frozen=True)
class PressureCase:
    """Describe the west-well controls and any passive observation sites in SI units."""

    boundary_condition = "zero_flux"
    grid_size = 20
    length_m = 100.0
    thickness_m = 10.0
    storage_per_pa = 1e-9
    viscosity_pa_s = 1e-3
    initial_pressure_pa = 2e7
    time_step_s = 3600.0
    rate_m3_s = 1e-4
    observation_std_pa = 1000.0
    monitor_fit_end_s = 40 * 3600.0
    well_controls = (
        WellControlInterval(start_s=0.0, end_s=8 * 3600.0, multipliers=(1.0,)),
        WellControlInterval(
            start_s=MONITOR_DECISION_TIME_S, end_s=40 * 3600.0, multipliers=(-0.6,)
        ),
        WellControlInterval(start_s=48 * 3600.0, end_s=56 * 3600.0, multipliers=(0.4,)),
    )
    conditioning_end_s: float = MONITOR_DECISION_TIME_S
    validation_end_s: float = 48 * 3600.0
    final_end_s: float = 64 * 3600.0
    monitor_sites: tuple[tuple[float, float], ...] = ()
    monitor_start_s: float = 0.0

    @property
    def conditioning_end_step(self) -> int:
        """Return the simulation-step index of the conditioning cutoff."""
        return int(self.conditioning_end_s / self.time_step_s)

    @property
    def total_steps(self) -> int:
        """Return the number of simulation steps through the final cutoff."""
        return int(self.final_end_s / self.time_step_s)

    @property
    def well_positions(self) -> NDArray[np.float64]:
        """Return fractional coordinates, west well first."""
        return np.array(((0.2, 0.25), *self.monitor_sites))

    @property
    def gauge_ids(self) -> tuple[str, ...]:
        """Return gauge names in well order."""
        return ("west", *(f"monitor_{i + 1}" for i in range(len(self.monitor_sites))))

    @property
    def rates(self) -> NDArray[np.float64]:
        """Expand [start, end) controls into per-step rates; monitors are passive."""
        rates = np.zeros((self.total_steps, len(self.well_positions)), dtype=np.float64)
        for control in self.well_controls:
            start = int(control.start_s / self.time_step_s)
            end = int(control.end_s / self.time_step_s)
            rates[start:end, : len(control.multipliers)] = (
                np.asarray(control.multipliers) * self.rate_m3_s
            )
        return rates

    @property
    def observation_steps(self) -> NDArray[np.int64]:
        """Return every completed simulation-step index, excluding the initial state."""
        return np.arange(1, self.total_steps + 1)

    @property
    def observation_times_s(self) -> NDArray[np.float64]:
        """Return the elapsed physical time of each observation sample."""
        return self.observation_steps * self.time_step_s

    @property
    def observation_ids(self) -> NDArray[np.str_]:
        """Label observations in time-major, then well order."""
        return np.array(
            [
                f"step_{step:04d}:{gauge}"
                for step in self.observation_steps
                for gauge in self.gauge_ids
            ]
        )

    @property
    def observation_mask(self) -> NDArray[np.bool_]:
        """Mark pressure samples available after each gauge is installed."""
        starts = np.array((0.0, *(self.monitor_start_s for _ in self.monitor_sites)))
        return self.observation_times_s[:, None] > starts

    def phase_mask(self, phase: Phase) -> NDArray[np.bool_]:
        """Select observations for the requested phase.

        Parameters
        ----------
        phase : Phase
            Conditioning, validation, or final evaluation.

        Returns
        -------
        numpy.ndarray
            Mask selecting observations in that phase.
        """
        times_s = self.observation_times_s
        match phase:
            case Phase.CONDITIONING:
                selected = times_s <= self.conditioning_end_s
            case Phase.VALIDATION:
                selected = (times_s > self.conditioning_end_s) & (times_s <= self.validation_end_s)
            case Phase.FINAL:
                selected = times_s > self.validation_end_s
        return (selected[:, None] & self.observation_mask).ravel()

    def conditioning_matrix(self, values: NDArray[np.float64]) -> np.ma.MaskedArray:
        """Lay measured conditioning values out by time and gauge, with gaps masked."""
        measured = self.observation_mask[: self.conditioning_end_step]
        rows = np.ma.masked_all(measured.shape, dtype=np.float64)
        rows[measured] = values
        return rows

    def pressure_change_bar(self, pressure_pa: NDArray[np.float64]) -> NDArray[np.float64]:
        """Convert pressure to a change from the initial pressure.

        Parameters
        ----------
        pressure_pa : numpy.ndarray
            Absolute pressure in Pa.

        Returns
        -------
        numpy.ndarray
            Change from initial pressure in bar.
        """
        return (pressure_pa - self.initial_pressure_pa) / 1e5

    def settings(self) -> dict[str, object]:
        """Return JSON-ready settings shared by artifacts and the proposer."""
        return {
            "grid_size": self.grid_size,
            "length_m": self.length_m,
            "thickness_m": self.thickness_m,
            "storage_per_pa": self.storage_per_pa,
            "viscosity_pa_s": self.viscosity_pa_s,
            "initial_pressure_pa": self.initial_pressure_pa,
            "time_step_s": self.time_step_s,
            "conditioning_end_s": self.conditioning_end_s,
            "validation_end_s": self.validation_end_s,
            "final_end_s": self.final_end_s,
            "rate_m3_s": self.rate_m3_s,
            "observation_std_pa": self.observation_std_pa,
            "well_positions_fraction": self.well_positions.tolist(),
            "gauge_ids": list(self.gauge_ids),
            "monitor_start_s": self.monitor_start_s,
            "well_controls": [
                {
                    "start_s": control.start_s,
                    "end_s": control.end_s,
                    "multipliers": list(control.multipliers),
                }
                for control in self.well_controls
            ],
        }
