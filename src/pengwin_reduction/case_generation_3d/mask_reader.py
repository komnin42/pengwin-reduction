"""Find and read the NIfTI bone masks the cases are made from."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage as ndi

from .fracture_config import PELVIS_BONES


TEMPLATE_FILENAMES = frozenset({"template.nii", "template.nii.gz"})


# Face connectivity is intentionally stricter than 26-connectivity. Two voxel
# clusters touching at only an edge or corner do not form a physically useful
# fragment and can produce non-manifold marching-cubes surfaces.
VOXEL_CONNECTIVITY = ndi.generate_binary_structure(3, 1)


def _require_nibabel():
    try:
        import nibabel as nib
    except ImportError as exc:  # pragma: no cover - depends on local environment
        raise RuntimeError(
            "NIfTI input requires nibabel. Install the project with "
            "`python -m pip install -e .` or install nibabel directly."
        ) from exc
    return nib


def load_nifti_mask(
    path: str | Path,
    foreground_label: int | float | None = None,
) -> tuple[np.ndarray, np.ndarray, Any, dict[str, Any]]:
    """Load a 3-D NIfTI mask without discarding its world-coordinate affine.

    If ``foreground_label`` is omitted, every finite non-zero voxel is treated
    as bone. Supplying a label is useful for multi-label segmentations.
    """

    nib = _require_nibabel()
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)

    image = nib.load(str(path))
    data = np.asanyarray(image.dataobj)
    data = np.squeeze(data)
    if data.ndim != 3:
        raise ValueError(f"Expected a 3-D NIfTI image, got shape {data.shape}")

    finite = np.isfinite(data)
    mask = finite & (data == foreground_label) if foreground_label is not None else finite & (data != 0)
    if not mask.any():
        selected = f"label {foreground_label}" if foreground_label is not None else "non-zero voxels"
        raise ValueError(f"The image contains no foreground for {selected}")

    values = np.unique(data[finite])
    info = {
        "shape": [int(x) for x in data.shape],
        "dtype": str(data.dtype),
        "input_values": [float(x) for x in values[:32]],
        "input_values_truncated": bool(len(values) > 32),
        "selected_foreground_label": foreground_label,
        "foreground_voxels_before_cleaning": int(mask.sum()),
    }
    return mask.astype(bool, copy=False), np.asarray(image.affine, dtype=float), image.header.copy(), info


def clean_mask(mask: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Keep the largest face-connected foreground component.

    Small disconnected islands are usually segmentation artefacts. The number
    of removed voxels is returned rather than silently hidden.
    """

    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 3 or not mask.any():
        raise ValueError("mask must be a non-empty 3-D boolean array")
    components, n_components = ndi.label(mask, structure=VOXEL_CONNECTIVITY)
    sizes = np.bincount(components.ravel())
    largest = int(np.argmax(sizes[1:]) + 1)
    cleaned = components == largest
    return cleaned, {
        "connected_components_before_cleaning": int(n_components),
        "foreground_voxels": int(cleaned.sum()),
        "removed_foreground_voxels": int(mask.sum() - cleaned.sum()),
    }


def voxel_to_world(voxels: np.ndarray, affine: np.ndarray) -> np.ndarray:
    """Map NIfTI voxel coordinates to physical world coordinates in mm."""

    voxels = np.asarray(voxels, dtype=float)
    affine = np.asarray(affine, dtype=float)
    return voxels @ affine[:3, :3].T + affine[:3, 3]


def discover_template_masks(input_root: str | Path) -> list[Path]:
    """Find the intact template masks below ``input_root``.

    The PENGWIN simulation data also contains thousands of files named
    ``fracture_*.nii.gz``.  Those are existing fracture variants and must not
    be fed into this synthetic generator again, so discovery deliberately
    accepts only the exact template filenames.
    """

    input_root = Path(input_root).resolve()
    if not input_root.exists():
        raise FileNotFoundError(input_root)
    if not input_root.is_dir():
        raise NotADirectoryError(input_root)

    inputs = [
        path
        for path in input_root.rglob("template.nii*")
        if path.is_file() and path.name.lower() in TEMPLATE_FILENAMES
    ]
    inputs.sort(key=lambda path: path.relative_to(input_root).as_posix())
    if not inputs:
        expected = " or ".join(sorted(TEMPLATE_FILENAMES))
        raise FileNotFoundError(f"No {expected} found below {input_root}")

    output_parents: dict[str, Path] = {}
    for path in inputs:
        relative_parent = path.parent.relative_to(input_root)
        key = relative_parent.as_posix().casefold()
        if key in output_parents:
            raise ValueError(
                "Multiple template masks would share one output directory: "
                f"{output_parents[key]} and {path}"
            )
        output_parents[key] = path
    return inputs


def discover_pelvis_samples(input_root: str | Path) -> list[Path]:
    """Sample folders below ``input_root`` that have a template for all three bones."""

    input_root = Path(input_root).resolve()
    if not input_root.is_dir():
        raise NotADirectoryError(input_root)
    samples = []
    for folder in sorted(p for p in input_root.iterdir() if p.is_dir()):
        if all(_find_template(folder / bone) is not None for bone in PELVIS_BONES):
            samples.append(folder)
    if not samples:
        raise FileNotFoundError(f"No sample folder with SA, LI and RI templates found below {input_root}")
    return samples


def _find_template(bone_dir: Path) -> Path | None:
    for name in ("template.nii.gz", "template.nii"):
        if (bone_dir / name).is_file():
            return bone_dir / name
    return None
