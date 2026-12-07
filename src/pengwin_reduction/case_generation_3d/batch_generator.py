"""Generate a case for every mask (or whole pelvis) below a directory, each with its own seed;
a second run skips the cases that are already complete."""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from typing import Any, Callable

from .case_writer import BATCH_SUMMARY_FILENAME, _write_batch_summary
from .fracture_config import FractureConfig, PelvisConfig
from .mask_reader import discover_pelvis_samples, discover_template_masks
from .pelvis_case_generator import generate_pelvis_case
from .single_case_generator import generate_single_case


def derive_case_seed(master_seed: int, relative_input_path: str | Path) -> int:
    """Derive a stable, distinct seed for one input in a batch.

    A cryptographic digest is used instead of Python's process-randomized
    ``hash()`` and instead of a list index.  Consequently, adding a new case
    does not change the fractures generated for existing cases.
    """

    if master_seed < 0:
        raise ValueError("master_seed must be non-negative")
    relative_path = Path(relative_input_path)
    if relative_path.is_absolute():
        raise ValueError("relative_input_path must be relative")
    payload = f"{master_seed}\0{relative_path.as_posix()}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")


def _is_nonempty_file(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def _completed_case_metadata(
    output_dir: Path,
    input_path: Path,
    seed: int,
    config: FractureConfig,
    foreground_label: int | float | None,
    make_preview: bool,
) -> dict[str, Any] | None:
    """Return metadata only when a previous case output is complete and compatible."""

    metadata_path = output_dir / "metadata.json"
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if Path(metadata["source_nifti"]).resolve() != input_path.resolve():
            return None
        if metadata["seed"] != seed or metadata["config"] != asdict(config):
            return None
        if metadata["input"]["selected_foreground_label"] != foreground_label:
            return None
        if not metadata["validation"]["valid"]:
            return None
        previous_preview = metadata.get("outputs", {}).get("preview") is not None
        if previous_preview != make_preview:
            return None
        n_fragments = int(metadata["n_fragments"])
        if not config.min_fragments <= n_fragments <= config.max_fragments:
            return None
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
        return None

    required_files = (
        "fracture_labels.nii.gz",
        "reduced-fragments.obj",
        "peripelvic-fracture-fragments.obj",
        "plan_pl_gt.json",
    )
    if any(not _is_nonempty_file(output_dir / filename) for filename in required_files):
        return None
    fragments_dir = output_dir / "fragments"
    if any(
        not _is_nonempty_file(fragments_dir / f"fragment_{fragment_id}_{state}.obj")
        for fragment_id in range(1, n_fragments + 1)
        for state in ("intact", "displaced")
    ):
        return None
    if make_preview and not _is_nonempty_file(output_dir / "preview.png"):
        return None
    return metadata


def _completed_pelvis_metadata(
    output_dir: Path, seed: int, config: FractureConfig, pelvis_config: PelvisConfig, make_preview: bool,
    save_fragment_files: bool = False,
) -> dict[str, Any] | None:
    """Metadata of an earlier run of this case, if it is complete and made with the same settings."""

    try:
        metadata = json.loads((output_dir / "metadata.json").read_text(encoding="utf-8"))
        if metadata.get("case_type") != "whole_pelvis" or metadata["seed"] != seed:
            return None
        if metadata["config"] != asdict(config) or metadata["pelvis_config"] != asdict(pelvis_config):
            return None
        if (metadata["outputs"].get("preview") is not None) != make_preview:
            return None
        if (metadata["outputs"].get("individual_fragment_meshes") is not None) != save_fragment_files:
            return None
        fragment_ids = list(metadata["fragments"])
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
        return None
    needed = [output_dir / name for name in ("reduced-fragments.obj", "peripelvic-fracture-fragments.obj", "plan_pl_gt.json")]
    if save_fragment_files:
        needed += [output_dir / "fragments" / f"fragment_{fid}_{state}.obj" for fid in fragment_ids for state in ("intact", "displaced")]
    if make_preview:
        needed.append(output_dir / "preview.png")
    return metadata if all(_is_nonempty_file(path) for path in needed) else None


def generate_batch(
    input_root: str | Path,
    output_root: str | Path,
    *,
    master_seed: int = 42,
    config: FractureConfig | None = None,
    foreground_label: int | float | None = None,
    make_preview: bool = True,
    limit: int | None = None,
    overwrite: bool = False,
    fail_fast: bool = False,
    progress_callback: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Generate one deterministic synthetic fracture for every template mask.

    Inputs are processed sequentially to keep peak memory bounded.  Completed
    compatible outputs are resumed automatically unless ``overwrite`` is set.
    A summary is updated after every case so interrupted or partially failing
    runs remain inspectable.
    """

    if master_seed < 0:
        raise ValueError("master_seed must be non-negative")
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")

    input_root = Path(input_root).resolve()
    output_root = Path(output_root).resolve()
    config = config or FractureConfig()
    discovered_inputs = discover_template_masks(input_root)
    selected_inputs = discovered_inputs[:limit] if limit is not None else discovered_inputs
    output_root.mkdir(parents=True, exist_ok=True)
    summary_path = output_root / BATCH_SUMMARY_FILENAME
    summary: dict[str, Any] = {
        "schema_version": 1,
        "input_root": str(input_root),
        "output_root": str(output_root),
        "master_seed": int(master_seed),
        "config": asdict(config),
        "foreground_label": foreground_label,
        "make_preview": make_preview,
        "discovered_inputs": len(discovered_inputs),
        "selected_inputs": len(selected_inputs),
        "cases": [],
    }
    _write_batch_summary(summary, summary_path)

    total = len(selected_inputs)
    for index, input_path in enumerate(selected_inputs, start=1):
        relative_input = input_path.relative_to(input_root)
        output_dir = output_root / relative_input.parent
        case_seed = derive_case_seed(master_seed, relative_input)
        prefix = f"[{index}/{total}] {relative_input.as_posix()}"
        record: dict[str, Any] = {
            "input": relative_input.as_posix(),
            "output_directory": output_dir.relative_to(output_root).as_posix(),
            "seed": case_seed,
        }

        completed_metadata = None
        if not overwrite:
            completed_metadata = _completed_case_metadata(
                output_dir,
                input_path,
                case_seed,
                config,
                foreground_label,
                make_preview,
            )
        if completed_metadata is not None:
            record.update(
                {
                    "status": "skipped",
                    "n_fragments": int(completed_metadata["n_fragments"]),
                }
            )
            if progress_callback is not None:
                progress_callback(f"{prefix} - already complete")
        else:
            if progress_callback is not None:
                progress_callback(f"{prefix} - generating")
            try:
                metadata = generate_single_case(
                    input_path,
                    output_dir,
                    seed=case_seed,
                    config=config,
                    foreground_label=foreground_label,
                    make_preview=make_preview,
                )
            except Exception as exc:
                record.update(
                    {
                        "status": "failed",
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    }
                )
                if progress_callback is not None:
                    progress_callback(f"{prefix} - FAILED: {exc}")
                summary["cases"].append(record)
                _write_batch_summary(summary, summary_path)
                if fail_fast:
                    raise
                continue
            record.update(
                {
                    "status": "created",
                    "n_fragments": int(metadata["n_fragments"]),
                }
            )

        summary["cases"].append(record)
        _write_batch_summary(summary, summary_path)

    return summary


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
