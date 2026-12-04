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
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import splu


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
        """Differentiate the same implicit diffusion solve for each parameter."""
        result, jacobian = self._simulate(permeability_m2, steps, permeability_jacobian)
        return SimulationSensitivity(result.responses_pa, jacobian)

    def _simulate(
        self,
        permeability_m2: NDArray[np.float64],
        steps: int,
        permeability_jacobian: NDArray[np.float64] | None = None,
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
        parameter_count = 0 if permeability_jacobian is None else permeability_jacobian.shape[-1]
        change = np.zeros((self.mesh.numberOfCells, 1 + parameter_count))
        responses = np.empty((steps, len(case.gauge_ids), 1 + parameter_count))
        if parameter_count:
            faces = np.asarray(self.mesh.faceCellIDs[:, ~self.mesh.exteriorFaces.value])
            first, second = faces
            k_first, k_second = permeability_m2.ravel()[faces]
            dk_first, dk_second = permeability_jacobian.reshape(-1, parameter_count)[faces]
            # Interior faces of square cells have unit face area / center distance.
            fractions = k_second / (k_first + k_second)
            mobility_derivative = (
                2
                * (fractions[:, None] ** 2 * dk_first + (1 - fractions[:, None]) ** 2 * dk_second)
                / case.viscosity_pa_s
            )
        injected_m3 = 0.0
        balance_error = 0.0
        for step in range(steps):
            change[:, 0] = factorization.solve(mass * change[:, 0] + self.source_rhs[step])
            if parameter_count:
                rhs = mass[:, None] * change[:, 1:]
                flux = mobility_derivative * (change[second, :1] - change[first, :1])
                np.add.at(rhs, first, flux)
                np.add.at(rhs, second, -flux)
                change[:, 1:] = factorization.solve(rhs)
            absolute_pressure = change[:, 0] + case.initial_pressure_pa
            if not np.isfinite(absolute_pressure).all() or not (absolute_pressure > 0).all():
                raise ValueError(f"invalid physical pressure at step {step + 1}")
            injected_m3 += self.source_rhs[step].sum() * case.thickness_m * case.time_step_s
            stored_m3 = float(
                np.sum(change[:, 0] * self.cell_areas_m2) * case.storage_per_pa * case.thickness_m
            )
            balance_error = max(balance_error, abs(stored_m3 - injected_m3))
            responses[step] = change[self.well_cells]
            responses[step, :, 0] = absolute_pressure[self.well_cells]

        if balance_error > 1e-8:
            raise ValueError(f"volume balance error exceeds tolerance: {balance_error} m3")
        rows = responses.reshape(-1, 1 + parameter_count)
        return Simulation(rows[:, 0], balance_error), rows[:, 1:]
