"""Generate a whole-pelvis case for every sample below a directory."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

from .batch_generator import derive_case_seed
from .case_writer import BATCH_SUMMARY_FILENAME, _write_batch_summary
from .completed_case_checker import _completed_pelvis_metadata
from .fracture_config import FractureConfig, PelvisConfig
from .mask_reader import discover_pelvis_samples
from .pelvis_case_generator import generate_pelvis_case


def generate_pelvis_batch(
    input_root: str | Path,
    output_root: str | Path,
    *,
    master_seed: int = 42,
    config: FractureConfig | None = None,
    pelvis_config: PelvisConfig | None = None,
    make_preview: bool = True,
    limit: int | None = None,
    overwrite: bool = False,
    fail_fast: bool = False,
    progress_callback: Callable[[str], None] | None = None,
    save_fragment_files: bool = False,
) -> dict[str, Any]:
    """Make one whole-pelvis case for every sample (works like generate_batch).

    Output: output_root/<sample-id>/ and output_root/batch_summary.json.
    """

    if master_seed < 0:
        raise ValueError("master_seed must be non-negative")
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    input_root = Path(input_root).resolve()
    output_root = Path(output_root).resolve()
    config = config or FractureConfig()
    pelvis_config = pelvis_config or PelvisConfig()
    samples = discover_pelvis_samples(input_root)
    selected = samples[:limit] if limit is not None else samples
    output_root.mkdir(parents=True, exist_ok=True)
    summary_path = output_root / BATCH_SUMMARY_FILENAME
    summary: dict[str, Any] = {
        "schema_version": 1,
        "case_type": "whole_pelvis",
        "input_root": str(input_root),
        "output_root": str(output_root),
        "master_seed": int(master_seed),
        "config": asdict(config),
        "pelvis_config": asdict(pelvis_config),
        "make_preview": make_preview,
        "discovered_inputs": len(samples),
        "selected_inputs": len(selected),
        "cases": [],
    }
    _write_batch_summary(summary, summary_path)

    for index, sample_dir in enumerate(selected, start=1):
        relative = sample_dir.relative_to(input_root)
        output_dir = output_root / relative
        # "pelvis/" in the seed text, so a pelvis gets other random numbers than its single bones.
        case_seed = derive_case_seed(master_seed, Path("pelvis") / relative)
        prefix = f"[{index}/{len(selected)}] {relative.as_posix()}"
        record: dict[str, Any] = {"input": relative.as_posix(), "output_directory": relative.as_posix(), "seed": case_seed}

        done = None if overwrite else _completed_pelvis_metadata(
            output_dir, case_seed, config, pelvis_config, make_preview, save_fragment_files
        )
        if done is not None:
            record.update({"status": "skipped", "n_fragments": int(done["n_fragments"])})
            if progress_callback is not None:
                progress_callback(f"{prefix} - already complete")
        else:
            if progress_callback is not None:
                progress_callback(f"{prefix} - generating")
            try:
                metadata = generate_pelvis_case(
                    sample_dir, output_dir, seed=case_seed, config=config,
                    pelvis_config=pelvis_config, make_preview=make_preview,
                    save_fragment_files=save_fragment_files,
                )
            except Exception as exc:
                record.update({"status": "failed", "error_type": type(exc).__name__, "error": str(exc)})
                if progress_callback is not None:
                    progress_callback(f"{prefix} - FAILED: {exc}")
                summary["cases"].append(record)
                _write_batch_summary(summary, summary_path)
                if fail_fast:
                    raise
                continue
            record.update({"status": "created", "n_fragments": int(metadata["n_fragments"])})
            if progress_callback is not None:
                progress_callback(f"{prefix} - {metadata['n_fragments']} pieces")
        summary["cases"].append(record)
        _write_batch_summary(summary, summary_path)
    return summary
