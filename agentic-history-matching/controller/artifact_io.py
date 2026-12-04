"""Write and publish completed runs for either experiment."""

import json
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from errno import EEXIST, ENOTEMPTY
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numpy.typing import NDArray


@contextmanager
def stage_run(output: Path) -> Iterator[Path]:
    """Publish the run once all artifacts have been written successfully."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".history-matching-") as temporary:
        staging = Path(temporary) / "run"
        yield staging
        if output.exists():
            raise FileExistsError(f"output already exists: {output}")
        try:
            staging.rename(output)
        except OSError as error:
            if error.errno in (EEXIST, ENOTEMPTY):
                raise FileExistsError(f"output already exists: {output}") from error
            raise


def write_json(path: Path, value: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def write_arrays(path: Path, **arrays: NDArray[np.generic]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, allow_pickle=False, **arrays)


def write_report(
    directory: Path, report: dict[str, object], images: Iterator[bytes]
) -> tuple[str, ...]:
    directory.mkdir()
    diagnostic_files = []
    for page, image in enumerate(images, start=1):
        filename = "diagnostics.png" if page == 1 else f"diagnostics_{page:02d}.png"
        (directory / filename).write_bytes(image)
        diagnostic_files.append(filename)
    write_json(directory / "report.json", {**report, "diagnostic_files": diagnostic_files})
    return "report.json", *diagnostic_files
