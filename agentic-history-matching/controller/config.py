"""Load an operator-only YAML config for the fixed-truth LLM experiment."""

from pathlib import Path
from typing import Annotated

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
)


class RunConfig(BaseModel):
    """Configure the model, inference, and budgets without changing truth or observations."""

    model_config = ConfigDict(frozen=True, extra="forbid", validate_default=True)

    output: Path | None = None
    model: Annotated[str, StringConstraints(strict=True, strip_whitespace=True, min_length=1)]
    realizations: int = Field(default=50, strict=True, ge=2)
    seed: int = Field(default=7, strict=True, ge=0)
    max_evaluations: int = Field(default=3, strict=True, gt=0)
    max_model_calls: int = Field(default=6, strict=True, gt=0)

    @field_validator("output", mode="before")
    @classmethod
    def _nonempty_output(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            raise ValueError("output must be a non-empty path")
        return value


def load_config(path: Path) -> RunConfig:
    """Validate settings and resolve output relative to the config file.

    Parameters
    ----------
    path : pathlib.Path
        Path to the YAML config file.
    """
    with path.open(encoding="utf-8") as stream:
        value = yaml.safe_load(stream)
    config = RunConfig.model_validate(value)
    if config.output is not None:
        output = (path.resolve().parent / config.output).resolve()
        config = config.model_copy(update={"output": output})
    return config
