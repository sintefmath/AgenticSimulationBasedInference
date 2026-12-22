"""Assemble pressure diffusion with FiPy and reuse its sparse solve per realization.

For single-phase Darcy flow and conservation, see Lie (2019), Section 4.2:
https://doi.org/10.1017/9781108591416.007
For FiPy's finite-volume discretization, see Guyer, Wheeler, and Warren (2009):
https://doi.org/10.1109/MCSE.2009.52
"""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from fipy import CellVariable, DiffusionTerm, Grid2D, TransientTerm
from fipy.solvers.scipy import LinearLUSolver
from numpy.typing import NDArray
from scipy.signal import fftconvolve
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import SuperLU, splu


@dataclass(frozen=True)
class Simulation:
    """Store pressure simulation results.

    Parameters
    ----------
    responses_pa : numpy.ndarray
        Gauge responses.
    max_balance_error_m3 : float
        Maximum volume-balance error.
    """

    responses_pa: NDArray[np.float64]
    max_balance_error_m3: float


@dataclass(frozen=True)
class SimulationSensitivity:
    """Pressure derivatives with respect to permeability perturbations, in Pa."""

    responses_pa: NDArray[np.float64]
    response_jacobian_pa: NDArray[np.float64]


class _PressureInputs(Protocol):
    """Grid, fluid properties, and ordered well controls needed by the solver."""

    grid_size: int
    length_m: float
    thickness_m: float
    storage_per_pa: float
    viscosity_pa_s: float
    initial_pressure_pa: float
    time_step_s: float

    @property
    def total_steps(self) -> int: ...

    @property
    def well_positions(self) -> NDArray[np.float64]: ...

    @property
    def rates(self) -> NDArray[np.float64]: ...

    @property
    def gauge_ids(self) -> tuple[str, ...]: ...


class PressureModel[Case: _PressureInputs]:
    """Simulate one permeability field with fixed controls and no-flow exterior boundaries."""

    def __init__(self, case: Case) -> None:
        self.case = case
        self.mesh = Grid2D(
            nx=case.grid_size,
            ny=case.grid_size,
            dx=case.length_m / case.grid_size,
            dy=case.length_m / case.grid_size,
        )
        self.cell_areas_m2 = np.asarray(self.mesh.cellVolumes, dtype=np.float64)
        self.well_cells = self.cell_indices(case.well_positions)
        self.source_rhs = np.zeros((case.total_steps, self.mesh.numberOfCells))
        for well, cell in enumerate(self.well_cells):
            # FiPy's 2D "volumes" are areas, so m3/s well rates need the physical thickness.
            self.source_rhs[:, cell] += case.rates[:, well] / case.thickness_m

    def cell_indices(self, positions: NDArray[np.float64]) -> NDArray[np.int64]:
        """Map points to their containing cells.

        Parameters
        ----------
        positions : numpy.ndarray
            Fractional coordinates of the points.

        Returns
        -------
        numpy.ndarray
            Index of the cell containing each point, using C-order cell numbering.
        """
        xy = np.floor(positions * self.case.grid_size).astype(np.int64)
        return xy[:, 1] * self.case.grid_size + xy[:, 0]

    def simulate(self, permeability_m2: NDArray[np.float64], steps: int) -> Simulation:
        """Return time-major gauge responses and verify volume conservation."""
        result, _ = self._simulate(permeability_m2, steps)
        return result

    def simulate_with_sensitivities(
        self,
        permeability_m2: NDArray[np.float64],
        permeability_jacobian: NDArray[np.float64],
        steps: int,
    ) -> SimulationSensitivity:
        """Differentiate gauge pressures with respect to permeability parameters."""
        result, cell_jacobian = self._simulate(permeability_m2, steps, sensitivities=True)
        parameter_jacobian = permeability_jacobian.reshape(permeability_m2.size, -1)
        return SimulationSensitivity(result.responses_pa, cell_jacobian @ parameter_jacobian)

    def simulate_with_log_permeability_sensitivities(
        self, permeability_m2: NDArray[np.float64], steps: int
    ) -> SimulationSensitivity:
        """Differentiate gauge pressures with respect to each cell's log permeability."""
        result, cell_jacobian = self._simulate(permeability_m2, steps, sensitivities=True)
        return SimulationSensitivity(result.responses_pa, cell_jacobian * permeability_m2.ravel())

    def _simulate(
        self,
        permeability_m2: NDArray[np.float64],
        steps: int,
        *,
        sensitivities: bool = False,
    ) -> tuple[Simulation, NDArray[np.float64]]:
        case = self.case
        permeability = CellVariable(mesh=self.mesh, value=permeability_m2.ravel(order="C"))
        pressure_change = CellVariable(mesh=self.mesh, value=0.0, hasOld=True)
        # Harmonic face mobility preserves resistance at low-permeability interfaces.
        equation = TransientTerm(coeff=case.storage_per_pa) == DiffusionTerm(
            coeff=permeability.harmonicFaceValue / case.viscosity_pa_s
        )
        equation.cacheMatrix()
        equation.justResidualVector(
            var=pressure_change,
            dt=case.time_step_s,
            solver=LinearLUSolver(tolerance=1e-12),
        )
        indptr, indices, data = equation.matrix.CSR
        matrix = csr_matrix(
            (data, indices, indptr), shape=(self.mesh.numberOfCells, self.mesh.numberOfCells)
        )
        # Fixed permeability and time step allow exact reuse of the LU factorization.
        factorization = splu(matrix.tocsc())
        mass = case.storage_per_pa * self.cell_areas_m2 / case.time_step_s
        change = np.zeros(self.mesh.numberOfCells)
        responses = np.empty((steps, len(case.gauge_ids)))
        history = np.empty((steps, change.size)) if sensitivities else None
        injected_m3 = 0.0
        balance_error = 0.0
        for step in range(steps):
            change = factorization.solve(mass * change + self.source_rhs[step])
            absolute_pressure = change + case.initial_pressure_pa
            if not np.isfinite(absolute_pressure).all() or not (absolute_pressure > 0).all():
                raise ValueError(f"invalid physical pressure at step {step + 1}")
            injected_m3 += self.source_rhs[step].sum() * case.thickness_m * case.time_step_s
            stored_m3 = float(
                np.sum(change * self.cell_areas_m2) * case.storage_per_pa * case.thickness_m
            )
            balance_error = max(balance_error, abs(stored_m3 - injected_m3))
            responses[step] = absolute_pressure[self.well_cells]
            if history is not None:
                history[step] = change

        if balance_error > 1e-8:
            raise ValueError(f"volume balance error exceeds tolerance: {balance_error} m3")
        jacobian = (
            np.empty((responses.size, 0))
            if history is None
            else self._cell_jacobian(factorization, mass, permeability_m2.ravel(), history)
        )
        return Simulation(responses.ravel(), balance_error), jacobian

    def _cell_jacobian(
        self,
        factorization: SuperLU,
        mass: NDArray[np.float64],
        permeability: NDArray[np.float64],
        history: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Use the time-invariant diffusion operator to propagate sensitivities from the gauges."""
        steps = len(history)
        gauges = len(self.well_cells)
        faces = np.asarray(self.mesh.faceCellIDs[:, ~self.mesh.exteriorFaces.value])
        first, second = faces
        if not (steps and gauges and first.size):
            return np.zeros((steps * gauges, permeability.size))

        # Each column starts at a gauge and is propagated one lag at a time by the adjoint.
        impulse = np.zeros((permeability.size, gauges))
        impulse[self.well_cells, np.arange(gauges)] = 1.0
        face_response = np.empty((steps, first.size, gauges))
        for lag in range(steps):
            adjoint = factorization.solve(impulse, trans="T")
            face_response[lag] = adjoint[first] - adjoint[second]
            impulse = mass[:, None] * adjoint

        # Sum each time step's pressure difference times the face response at the matching lag.
        pressure_difference = history[:, second] - history[:, first]
        signals = fftconvolve(face_response, pressure_difference[:, :, None], axes=0)[:steps]
        face_jacobian = signals.transpose(0, 2, 1).reshape(steps * gauges, first.size)

        # Differentiate harmonic face mobility with respect to the two neighboring cells.
        k_first, k_second = permeability[faces]
        fraction = k_second / (k_first + k_second)
        weights = (2 / self.case.viscosity_pa_s) * np.column_stack(
            (fraction**2, (1 - fraction) ** 2)
        )
        mobility_jacobian = csr_matrix(
            (weights.ravel(), (np.repeat(np.arange(first.size), 2), faces.T.ravel())),
            shape=(first.size, permeability.size),
        )
        return face_jacobian @ mobility_jacobian
