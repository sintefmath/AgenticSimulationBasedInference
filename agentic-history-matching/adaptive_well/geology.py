"""Represent uncertain background permeability and apply fault zones."""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal, TypedDict

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.distance import cdist

from adaptive_well.pressure_case import PressureCase

MILLIDARCY_M2 = 9.869233e-16
BACKGROUND_MEDIAN_MD = 100.0
BACKGROUND_LOG_STD = 0.35
BACKGROUND_LENGTH_SCALE_M = 20.0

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


class BackgroundPermeabilityPriorSpec(TypedDict):
    """Describe the background permeability prior in prompts and run settings."""

    median_md: float
    log_std: float
    covariance: Literal["matern32"]
    length_scale_m: float
    parameter_count: int
    parameters: str


@dataclass(frozen=True)
class BackgroundPermeabilityPrior:
    """Prior for the reservoir's permeability before applying fault multipliers.

    Each cell has one log-permeability parameter relative to the median.
    The prior correlates these parameters across cells.
    """

    grid_size: int
    log_covariance_root: NDArray[np.float64]

    @property
    def parameter_count(self) -> int:
        return self.grid_size**2

    def sample_log_permeability(
        self, rng: np.random.Generator, realizations: int
    ) -> NDArray[np.float64]:
        """Draw a full spatial field in each ensemble column."""
        return self.log_covariance_root @ rng.standard_normal((self.parameter_count, realizations))

    def permeability(self, log_ratios: NDArray[np.float64]) -> NDArray[np.float64]:
        """Convert cell log-ratios to SI permeability on a [y, x] grid."""
        grid = log_ratios.reshape(self.grid_size, self.grid_size, *log_ratios.shape[1:])
        return BACKGROUND_MEDIAN_MD * MILLIDARCY_M2 * np.exp(grid)

    def specification(self) -> BackgroundPermeabilityPriorSpec:
        """Describe the public prior without revealing the generating realization."""
        return {
            "median_md": BACKGROUND_MEDIAN_MD,
            "log_std": BACKGROUND_LOG_STD,
            "covariance": "matern32",
            "length_scale_m": BACKGROUND_LENGTH_SCALE_M,
            "parameter_count": self.parameter_count,
            "parameters": "log-permeability relative to the median, one per cell in [y, x] order",
        }


def build_background_prior(case: PressureCase) -> BackgroundPermeabilityPrior:
    """Build the full Matérn prior for log-permeability at the cell centers."""
    log_covariance_root = BACKGROUND_LOG_STD * np.linalg.cholesky(_background_correlation(case))
    log_covariance_root.setflags(write=False)
    return BackgroundPermeabilityPrior(case.grid_size, log_covariance_root)


def _background_correlation(case: PressureCase) -> NDArray[np.float64]:
    """Return the unit-variance Matérn 3/2 covariance at cell centers.

    The Matérn 3/2 covariance follows Rasmussen and Williams (2006), Eq. (4.17):
    https://gaussianprocess.org/gpml/chapters/RW4.pdf
    """
    centers = (np.arange(case.grid_size) + 0.5) * (case.length_m / case.grid_size)
    x, y = np.meshgrid(centers, centers)
    coordinates = np.column_stack((x.ravel(), y.ravel()))
    distance = np.sqrt(3.0) * cdist(coordinates, coordinates) / BACKGROUND_LENGTH_SCALE_M
    return (1 + distance) * np.exp(-distance)


def permeability_field(
    background_permeability_m2: NDArray[np.float64],
    faults: tuple[FaultGeometry, ...],
    contrasts: Iterable[float],
) -> NDArray[np.float64]:
    """Return permeability in square meters using the lower contrast at intersections.

    Parameters
    ----------
    background_permeability_m2 : numpy.ndarray
        Unfaulted map indexed as ``field[y, x]``.
    faults : tuple of FaultGeometry
        Two adjacent rows or columns per fault; empty for the background-only layout.
    contrasts : iterable of float
        Per-fault ratios of faulted to unfaulted permeability, in the order of ``faults``.
    """
    field = background_permeability_m2.copy() if faults else background_permeability_m2
    for fault, contrast in zip(faults, contrasts, strict=True):
        if not 0 < contrast < 1:
            raise ValueError("fault contrast must be greater than 0 and less than 1")
        affected = fault.cell_slice
        field[affected] = np.minimum(
            field[affected], background_permeability_m2[affected] * contrast
        )
    if not np.isfinite(field).all() or not (field > 0).all():
        raise ValueError("generated permeability must be finite and positive")
    return field
