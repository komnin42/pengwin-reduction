"""Cut a bone mask into connected fragments with rough, gently undulating planes, and check the result."""

from __future__ import annotations

from dataclasses import replace
import math
from typing import Any

import numpy as np
from scipy import ndimage as ndi

from .fracture_config import FractureConfig
from .mask_reader import VOXEL_CONNECTIVITY, voxel_to_world


def _is_connected(coords: np.ndarray) -> bool:
    if len(coords) == 0:
        return False
    lo = coords.min(axis=0)
    local = coords - lo
    shape = tuple((local.max(axis=0) + 1).tolist())
    volume = np.zeros(shape, dtype=bool)
    volume[tuple(local.T)] = True
    _, count = ndi.label(volume, structure=VOXEL_CONNECTIVITY)
    return count == 1


def _plane_basis(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    reference = np.eye(3)[int(np.argmin(np.abs(normal)))]
    first = np.cross(normal, reference)
    first /= np.linalg.norm(first)
    second = np.cross(normal, first)
    second /= np.linalg.norm(second)
    return first, second


def _rough_surface(
    world: np.ndarray,
    normal: np.ndarray,
    rng: np.random.Generator,
    config: FractureConfig,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Evaluate a memory-efficient random wavy surface on selected points."""

    first, second = _plane_basis(normal)
    raw = np.zeros(len(world), dtype=float)
    waves: list[dict[str, Any]] = []
    for _ in range(config.roughness_waves):
        angle = float(rng.uniform(0, 2 * math.pi))
        direction = math.cos(angle) * first + math.sin(angle) * second
        wavelength = float(
            rng.uniform(config.roughness_wavelength_min_mm, config.roughness_wavelength_max_mm)
        )
        phase = float(rng.uniform(0, 2 * math.pi))
        raw += np.sin((2 * math.pi / wavelength) * (world @ direction) + phase)
        waves.append(
            {
                "direction": [float(x) for x in direction],
                "wavelength_mm": wavelength,
                "phase_rad": phase,
            }
        )
    raw -= raw.mean()
    scale = float(raw.std())
    if scale > 1e-12:
        raw *= config.roughness_mm / scale
    else:
        raw.fill(0.0)
    return raw, waves


def _find_valid_split(
    coords: np.ndarray,
    affine: np.ndarray,
    total_bone_voxels: int,
    rng: np.random.Generator,
    config: FractureConfig,
) -> tuple[np.ndarray, dict[str, Any]] | None:
    world = voxel_to_world(coords, affine)
    minimum = max(
        config.min_fragment_voxels,
        int(math.ceil(config.min_fragment_fraction * total_bone_voxels)),
    )
    if len(coords) < 2 * minimum:
        return None

    for attempt in range(1, config.split_attempts_per_fragment + 1):
        normal = rng.normal(size=3)
        normal /= np.linalg.norm(normal)
        projection = world @ normal
        quantile = float(rng.uniform(config.split_quantile_min, config.split_quantile_max))
        offset = float(np.quantile(projection, quantile))
        roughness, waves = _rough_surface(world, normal, rng, config)
        first_side = projection - offset + roughness <= 0

        first_size = int(first_side.sum())
        second_size = int(len(coords) - first_size)
        if first_size < minimum or second_size < minimum:
            continue
        if not _is_connected(coords[first_side]) or not _is_connected(coords[~first_side]):
            continue

        return first_side, {
            "attempt": attempt,
            "normal": [float(x) for x in normal],
            "offset_mm": offset,
            "quantile": quantile,
            "roughness_mm": config.roughness_mm,
            "waves": waves,
            "child_voxels": [first_size, second_size],
        }
    return None


def split_mask_into_fragments(
    mask: np.ndarray,
    affine: np.ndarray,
    n_fragments: int,
    rng: np.random.Generator,
    config: FractureConfig,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Partition ``mask`` into exactly ``n_fragments`` connected labels.

    The largest currently splittable fragment is tried first. A candidate cut
    is accepted only if both children satisfy the global minimum size and are
    each face-connected. The returned labels form an exact, disjoint partition of
    the input foreground.
    """

    mask = np.asarray(mask, dtype=bool)
    if not _is_connected(np.argwhere(mask)):
        raise ValueError("split_mask_into_fragments expects one connected component; call clean_mask first")
    if not config.min_fragments <= n_fragments <= config.max_fragments:
        raise ValueError("Requested fragment count lies outside the configured interval")

    labels = np.zeros(mask.shape, dtype=np.uint8)
    labels[mask] = 1
    total = int(mask.sum())
    cuts: list[dict[str, Any]] = []

    for new_label in range(2, n_fragments + 1):
        ids, counts = np.unique(labels[labels > 0], return_counts=True)
        candidates = [int(x) for x in ids[np.argsort(counts)[::-1]]]
        accepted = False

        for parent_label in candidates:
            coords = np.argwhere(labels == parent_label)
            result = _find_valid_split(coords, affine, total, rng, config)
            if result is None:
                continue
            first_side, record = result
            # Keep one child under the old ID and assign the other a new ID.
            new_coords = coords[~first_side]
            labels[tuple(new_coords.T)] = new_label
            record.update({"parent_label": parent_label, "new_label": new_label})
            cuts.append(record)
            accepted = True
            break

        if not accepted:
            raise RuntimeError(
                f"Could not create fragment {new_label}/{n_fragments}. "
                "Try a smaller min_fragment_fraction/min_fragment_voxels, "
                "less roughness, or a different seed."
            )
    return labels, cuts


def _split_bone(
    mask: np.ndarray,
    affine: np.ndarray,
    wanted: int,
    rng: np.random.Generator,
    config: FractureConfig,
) -> tuple[np.ndarray, list[dict[str, Any]], int]:
    """Cut one bone into ``wanted`` pieces, or fewer if that is not possible.

    Returns (labels, cuts, number of pieces). One piece = the bone stays intact.
    """

    for pieces in range(wanted, 1, -1):  # e.g. 4, 3, 2
        bone_config = replace(config, n_fragments=None, min_fragments=2, max_fragments=max(pieces, 2))
        try:
            labels, cuts = split_mask_into_fragments(mask, affine, pieces, rng, bone_config)
            return labels, cuts, pieces
        except RuntimeError:
            continue  # this bone can't be cut into so many pieces -> try one fewer
    return mask.astype(np.uint8), [], 1  # intact


def validate_fragment_labels(
    labels: np.ndarray,
    source_mask: np.ndarray,
    expected_fragments: int,
    raise_on_error: bool = True,
) -> dict[str, Any]:
    """Check coverage, disjoint labels, count, and face connectivity."""

    labels = np.asarray(labels)
    source_mask = np.asarray(source_mask, dtype=bool)
    errors: list[str] = []
    ids = [int(x) for x in np.unique(labels) if x != 0]
    expected_ids = list(range(1, expected_fragments + 1))
    if ids != expected_ids:
        errors.append(f"labels are {ids}, expected {expected_ids}")
    if not np.array_equal(labels > 0, source_mask):
        errors.append("fragment union does not exactly equal the source mask")
    if np.any(labels[~source_mask] != 0):
        errors.append("labels extend outside the source mask")

    fragments: list[dict[str, Any]] = []
    for fragment_id in ids:
        fragment = labels == fragment_id
        _, components = ndi.label(fragment, structure=VOXEL_CONNECTIVITY)
        count = int(fragment.sum())
        fragments.append(
            {
                "fragment_id": str(fragment_id),
                "voxels": count,
                "fraction": float(count / source_mask.sum()),
                "connected_components": int(components),
            }
        )
        if components != 1:
            errors.append(f"fragment {fragment_id} has {components} connected components")

    report = {"valid": not errors, "errors": errors, "fragments": fragments}
    if errors and raise_on_error:
        raise ValueError("Invalid fracture labels: " + "; ".join(errors))
    return report
