"""Export a completed experiment for later inspection."""

from collections.abc import Iterator, Mapping
from pathlib import Path

import numpy as np

from adaptive_well.experiment import Evidence, ProtectedData
from adaptive_well.local import realization_ids
from adaptive_well.pressure_case import Phase, PressureCase
from adaptive_well.search import FrozenSelection
from controller.artifact_io import stage_run, write_arrays, write_json, write_report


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
    initial_selection: FrozenSelection,
    initial_transcript: str,
    well_design: Mapping[str, object],
) -> tuple[Path, ...]:
    """Publish the run once all artifacts have been written successfully."""
    with stage_run(output) as staging:
        evidence_dir = staging / "evidence"
        protected_dir = staging / "protected"
        write_arrays(
            evidence_dir / "host_permeability.npz",
            permeability_m2=evidence.host_permeability_m2,
        )
        observation_ids = case.observation_ids
        observed = case.observation_mask.ravel()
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
            clean_responses_pa=protected.simulation.responses_pa[observed],
            observation_ids=observation_ids[observed],
        )
        write_json(
            protected_dir / "truth.json",
            {
                "schema_version": 7,
                "family": protected.hypothesis.family,
                "hypothesis": protected.hypothesis.specification(case),
                "fault_contrasts": dict(
                    zip(protected.hypothesis.contrast_names, protected.fault_contrasts, strict=True)
                ),
                "noise_seed": protected.noise_seed,
                "noise_rng_state_after": protected.noise_rng_state_after,
                "monitor_noise_seed": protected.monitor_noise_seed,
                "truth_simulator_calls": report["truth_simulator_calls"],
                "max_balance_error_m3": protected.simulation.max_balance_error_m3,
            },
        )
        search = staging / "search"
        write_json(search / "selection.json", selection.summary)
        write_json(search / "run.json", selection.settings)
        write_json(search / "well_design.json", well_design)
        west_search = search / "west_only"
        write_json(west_search / "run.json", initial_selection.settings)
        write_json(west_search / "selection.json", initial_selection.summary)
        (west_search / "messages.jsonl").write_text(initial_transcript, encoding="utf-8")
        for candidate_id, fit in selection.candidates.items():
            directory = search / candidate_id
            write_json(directory / "candidate.json", fit.settings)
            write_json(directory / "result.json", fit.summary)
            write_arrays(
                directory / "posterior.npz",
                parameters=fit.parameters,
                responses_pa=fit.responses_pa[observed],
                predictions_pa=fit.predictions_pa[observed],
                realization_ids=realization_ids(fit.parameters.shape[1]),
                parameter_names=np.array(fit.settings["parameter_names"], dtype=np.str_),
                observation_ids=observation_ids[observed],
            )
        transcript_path = search / "proposer" / "messages.jsonl"
        transcript_path.parent.mkdir()
        transcript_path.write_text(transcript, encoding="utf-8")

        evaluation = protected_dir / "evaluation"
        filenames = write_report(evaluation, report, images)
    destination = output / evaluation.relative_to(staging)
    return tuple(destination / name for name in filenames)
