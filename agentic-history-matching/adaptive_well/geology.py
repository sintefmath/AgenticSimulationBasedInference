"""Draw the shared host permeability and apply candidate fault zones."""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.distance import cdist

from adaptive_well.pressure_case import PressureCase

MILLIDARCY_M2 = 9.869233e-16
HOST_MEDIAN_MD = 100.0
HOST_LOG_STD = 0.35
HOST_LENGTH_SCALE_M = 20.0
HOST_SEED = 11

type FaultOrientation = Literal["vertical", "horizontal"]


@dataclass(frozen=True)
class FaultGeometry:
    """Fix the two-cell-wide fault geometry throughout conditioning.

    Parameters
    ----------
    orientation : {"vertical", "horizontal"}
        Full-domain strike in the 2D map.
    center_index : int
        Grid line between columns or rows ``center_index - 1`` and ``center_index``.
    """

    orientation: FaultOrientation
    center_index: int

    @property
    def cell_slice(self) -> tuple[slice, slice]:
        """Index the two fault rows or columns in a field ordered by y, then x."""
        cells = slice(self.center_index - 1, self.center_index + 1)
        if self.orientation == "vertical":
            return slice(None), cells
        return cells, slice(None)


def sample_host_permeability(case: PressureCase) -> NDArray[np.float64]:
    """Draw the fixed Gaussian log-permeability on cell centers, in ``[y, x]`` order.

    The Matérn 3/2 covariance follows Rasmussen and Williams (2006), Eq. (4.17):
    https://gaussianprocess.org/gpml/chapters/RW4.pdf
    """
    centers = (np.arange(case.grid_size) + 0.5) * (case.length_m / case.grid_size)
    x, y = np.meshgrid(centers, centers)
    coordinates = np.column_stack((x.ravel(), y.ravel()))
    distance = np.sqrt(3.0) * cdist(coordinates, coordinates) / HOST_LENGTH_SCALE_M
    covariance = (1 + distance) * np.exp(-distance)  # Unit-variance Matérn 3/2.
    rng = np.random.default_rng(HOST_SEED)
    gaussian_field = np.linalg.cholesky(covariance) @ rng.standard_normal(coordinates.shape[0])
    field = HOST_MEDIAN_MD * MILLIDARCY_M2 * np.exp(HOST_LOG_STD * gaussian_field.reshape(x.shape))
    field.setflags(write=False)
    return field


def permeability_field(
    host_permeability_m2: NDArray[np.float64],
    faults: tuple[FaultGeometry, ...],
    contrasts: Iterable[float],
) -> NDArray[np.float64]:
    """Return permeability in square meters using the lower contrast at intersections.

    Parameters
    ----------
    host_permeability_m2 : numpy.ndarray
        Unfaulted map indexed as ``field[y, x]``.
    faults : tuple of FaultGeometry
        Two adjacent rows or columns per fault; empty for the unfaulted host.
    contrasts : iterable of float
        Per-fault ratios of faulted to unfaulted permeability, in the order of ``faults``.
    """
    field = host_permeability_m2.copy() if faults else host_permeability_m2
    for fault, contrast in zip(faults, contrasts, strict=True):
        if not 0 < contrast < 1:
            raise ValueError("fault contrast must be greater than 0 and less than 1")
        affected = fault.cell_slice
        field[affected] = np.minimum(field[affected], host_permeability_m2[affected] * contrast)
    if not np.isfinite(field).all() or not (field > 0).all():
        raise ValueError("generated permeability must be finite and positive")
    return field


def host_specification() -> dict[str, object]:
    """Describe the shared, unconditional host field for evidence and exports."""
    return {
        "recipe_id": "shared_gaussian_log_permeability_v1",
        "seed": HOST_SEED,
        "median_md": HOST_MEDIAN_MD,
        "log_std": HOST_LOG_STD,
        "covariance": "matern32",
        "length_scale_m": HOST_LENGTH_SCALE_M,
        "millidarcy_m2": MILLIDARCY_M2,
    }
