"""Define the well control interval shared by both experiments."""

from dataclasses import dataclass


@dataclass(frozen=True)
class WellControlInterval:
    """Schedule well controls over an interval.

    Parameters
    ----------
    start_s, end_s : float
        Bounds of the half-open interval ``[start_s, end_s)``.
    multipliers : tuple of float
        Rate multipliers in well order.
    """

    start_s: float
    end_s: float
    multipliers: tuple[float, ...]
