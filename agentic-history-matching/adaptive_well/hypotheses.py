"""Validate fault placements and identify proposals covering the same grid cells."""

import hashlib
import json
from dataclasses import dataclass
from math import floor
from typing import Literal

from pydantic import BaseModel, Field, TypeAdapter

from adaptive_well.geology import FaultGeometry, FaultOrientation
from adaptive_well.pressure_case import PressureCase


class NoFaultProposal(BaseModel, extra="forbid", strict=True):
    """Fit background permeability without fault zones."""

    kind: Literal["no_fault"]


class FaultProposal(BaseModel, extra="forbid", strict=True, allow_inf_nan=False):
    """Propose a fault with fixed width and grid-aligned geometry."""

    kind: Literal["fault"]
    orientation: FaultOrientation
    center_fraction: float = Field(ge=0, le=1)


class FaultPairProposal(BaseModel, extra="forbid", strict=True, allow_inf_nan=False):
    """Place one vertical and one horizontal fault, each on a grid line."""

    kind: Literal["fault_pair"]
    vertical_center_fraction: float = Field(ge=0, le=1, description="Center along x")
    horizontal_center_fraction: float = Field(ge=0, le=1, description="Center along y")


type Proposal = NoFaultProposal | FaultProposal | FaultPairProposal

_PROPOSAL_ADAPTER: TypeAdapter[Proposal] = TypeAdapter(Proposal)


@dataclass(frozen=True)
class FaultLayout:
    """Fixed fault placements, with the vertical fault first when there are two."""

    faults: tuple[FaultGeometry, ...] = ()

    @property
    def family(self) -> str:
        if not self.faults:
            return "no_fault"
        if len(self.faults) == 1:
            return f"{self.faults[0].orientation}_fault"
        return "fault_pair"

    @property
    def contrast_names(self) -> tuple[str, ...]:
        if len(self.faults) == 1:
            return ("fault_contrast",)
        return tuple(f"{fault.orientation}_fault_contrast" for fault in self.faults)

    def specification(self, case: PressureCase) -> dict[str, object]:
        if not self.faults:
            return {"kind": "no_fault"}
        if len(self.faults) == 1:
            fault = self.faults[0]
            return {
                "kind": "fault",
                "orientation": fault.orientation,
                "center_fraction": fault.center_index / case.grid_size,
            }
        return {
            "kind": "fault_pair",
            **{
                f"{fault.orientation}_center_fraction": fault.center_index / case.grid_size
                for fault in self.faults
            },
        }

    def identifier(self, case: PressureCase) -> str:
        """Reuse proposals that snap to the same fault layout."""
        encoded = json.dumps(self.specification(case), sort_keys=True, separators=(",", ":"))
        return "h_" + hashlib.sha256(encoded.encode()).hexdigest()[:24]


def build_fault_layout(specification: object, case: PressureCase) -> FaultLayout:
    """Validate the specification and snap fault centers to legal grid lines."""
    proposal = _PROPOSAL_ADAPTER.validate_python(specification)
    if isinstance(proposal, NoFaultProposal):
        return FaultLayout()
    if isinstance(proposal, FaultProposal):
        return FaultLayout((_fault_geometry(case, proposal.orientation, proposal.center_fraction),))
    return FaultLayout(
        (
            _fault_geometry(case, "vertical", proposal.vertical_center_fraction),
            _fault_geometry(case, "horizontal", proposal.horizontal_center_fraction),
        )
    )


def _fault_geometry(
    case: PressureCase, orientation: FaultOrientation, center_fraction: float
) -> FaultGeometry:
    lower, upper = fault_center_bounds(case)
    if not lower <= center_fraction <= upper:
        raise ValueError(f"{orientation} fault center must lie in [{lower:g}, {upper:g}]")
    center_index = floor(center_fraction * case.grid_size + 0.5)
    return FaultGeometry(orientation, center_index)


def fault_center_bounds(case: PressureCase) -> tuple[float, float]:
    """Return center bounds as domain fractions, leaving at least one cell on either side."""
    return 2 / case.grid_size, (case.grid_size - 2) / case.grid_size
