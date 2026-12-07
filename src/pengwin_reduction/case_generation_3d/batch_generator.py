"""Generate a case for every mask below a directory, each with its own seed."""

from __future__ import annotations

from dataclasses import asdict
import hashlib
from pathlib import Path
from typing import Any, Callable

from .case_writer import BATCH_SUMMARY_FILENAME, _write_batch_summary
from .completed_case_checker import _completed_case_metadata
from .fracture_config import FractureConfig
from .mask_reader import discover_template_masks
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
