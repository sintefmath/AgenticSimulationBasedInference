"""Define the observation phases shared by both experiments."""

from enum import StrEnum


class Phase(StrEnum):
    """Separate conditioning, validation, and protected final observations."""

    CONDITIONING = "conditioning"
    VALIDATION = "validation"
    FINAL = "final"
