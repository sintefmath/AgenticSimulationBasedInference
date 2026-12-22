"""Export a completed experiment for later inspection."""

from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path

import numpy as np

from controller.artifact_io import stage_run, write_arrays, write_json, write_report
from fixed_wells.experiment import Evidence, ProtectedData
from fixed_wells.geology import parameter_names
from fixed_wells.local import realization_ids
from fixed_wells.pressure_case import Phase, PressureCase
from fixed_wells.search import FrozenSelection


def export_run(
    output: Path,
    *,
    case: PressureCase,
    evidence: Evidence,
    protected: ProtectedData,
    selection: FrozenSelection,
    transcript: str,
    report: dict[str, object],
    images: Iterator[bytes],
) -> tuple[Path, ...]:
    """Publish the run once all artifacts have been written successfully."""
    with stage_run(output) as staging:
        evidence_dir = staging / "evidence"
        protected_dir = staging / "protected"
        observation_ids = case.observation_ids
        for phase, directory, values in (
            (Phase.CONDITIONING, evidence_dir, evidence.conditioning_pa),
            (Phase.VALIDATION, evidence_dir, evidence.validation_pa),
            (Phase.FINAL, protected_dir, protected.final_pa),
        ):
            write_arrays(
                directory / f"{phase.value}.npz",
                values_pa=values,
                observation_ids=observation_ids[case.phase_mask(phase)],
            )
        write_arrays(
            protected_dir / "truth.npz",
            permeability_m2=protected.permeability_m2,
            clean_responses_pa=protected.simulation.responses_pa,
        )
        write_json(
            protected_dir / "truth.json",
            {
                "schema_version": 4,
                "family": protected.family.value,
                "background_md": protected.background_md,
                "band_ratio": protected.band_ratio,
                "geometry": asdict(protected.geometry),
                "noise_seed": protected.noise_seed,
                "noise_rng_state_after": protected.noise_rng_state_after,
                "truth_simulator_calls": report["truth_simulator_calls"],
                "max_balance_error_m3": protected.simulation.max_balance_error_m3,
            },
        )
        search = staging / "search"
        write_json(search / "selection.json", selection.summary)
        write_json(search / "run.json", selection.settings)
        for candidate_id, fit in selection.candidates.items():
            directory = search / candidate_id
            write_json(directory / "candidate.json", fit.settings)
            write_json(directory / "result.json", fit.summary)
            write_arrays(
                directory / "posterior.npz",
                parameters=fit.parameters,
                responses_pa=fit.responses_pa,
                predictions_pa=fit.predictions_pa,
                realization_ids=realization_ids(fit.parameters.shape[1]),
                parameter_names=np.array(parameter_names(fit.hypothesis.family)),
                observation_ids=observation_ids,
            )
        transcript_path = search / "proposer" / "messages.jsonl"
        transcript_path.parent.mkdir()
        transcript_path.write_text(transcript, encoding="utf-8")

        evaluation = protected_dir / "evaluation"
        filenames = write_report(evaluation, report, images)
    destination = output / evaluation.relative_to(staging)
    return tuple(destination / name for name in filenames)
