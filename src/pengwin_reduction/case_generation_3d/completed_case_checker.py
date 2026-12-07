"""Is a case from an earlier batch run complete, so it can be skipped?"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

from .fracture_config import FractureConfig, PelvisConfig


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
