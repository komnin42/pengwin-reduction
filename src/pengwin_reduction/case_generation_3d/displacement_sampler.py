"""Draw how far each fragment is moved away, optionally with clinical displacement sizes."""

from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from scipy.spatial.transform import Rotation

from .fracture_config import FractureConfig
from .mesh_builder import Mesh


CLINICAL_DISPLACEMENTS_FILE = Path(__file__).with_name("clinical_displacements.json")


@lru_cache(maxsize=4)
def load_clinical_displacements(path: str | None = None) -> np.ndarray:
    """(rotation_deg, movement_mm) of every moving fragment in the clinical PENGWIN cases.

    One row per fragment, 811 rows for the 170 training cases. Made with
    scripts/3D_clinical_analysis/clinical_dataset_summarizer.py.
    """

    data = json.loads(Path(path or CLINICAL_DISPLACEMENTS_FILE).read_text(encoding="utf-8"))
    table = np.asarray(data["fragments"], dtype=float)
    if table.ndim != 2 or table.shape[1] != 2 or len(table) == 0:
        raise ValueError("Expected a non-empty list of [rotation_deg, movement_mm] pairs")
    return table


def _shift_for_mean_movement(
    vertices: np.ndarray,
    rotation: np.ndarray,
    pivot: np.ndarray,
    direction: np.ndarray,
    extra_shift: np.ndarray,
    target_mm: float,
) -> float:
    """How far to shift along ``direction`` so the fragment moves ``target_mm`` on average.

    "Movement" is measured like in the clinical statistics: the mean distance the
    fragment's points travel. The rotation alone already moves the points a bit, so the
    shift only has to add the rest (0 if the rotation alone is already enough).
    """

    points = vertices[:: max(1, len(vertices) // 2000)]  # a few thousand points are enough
    rotated = (points - pivot) @ rotation.T + pivot

    def mean_movement(shift: float) -> float:
        return float(np.linalg.norm(rotated + shift * direction + extra_shift - points, axis=1).mean())

    if mean_movement(0.0) >= target_mm:
        return 0.0
    low, high = 0.0, max(1.0, target_mm)
    while mean_movement(high) < target_mm:  # make high big enough
        high *= 2
    for _ in range(40):  # bisection: halve the interval until it is tiny
        middle = (low + high) / 2
        if mean_movement(middle) < target_mm:
            low = middle
        else:
            high = middle
    return (low + high) / 2


def sample_fragment_displacements(
    meshes: Mapping[str, Mesh],
    voxel_counts: Mapping[str, int],
    bone_centroid_world: np.ndarray,
    rng: np.random.Generator,
    config: FractureConfig,
    directions: Mapping[str, np.ndarray] | None = None,
    anchor_id: str | None = None,
    pivots: Mapping[str, np.ndarray] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]], str | None]:
    """Sample rigid intact-to-fractured transforms in world coordinates.

    By default every fragment is pushed outwards (away from the bone centre).
    ``directions`` can give another push direction per fragment, e.g. away from its
    neighbours (used when the outward push makes fragments overlap).
    ``anchor_id`` fixes a given fragment instead of the largest one (for a whole
    pelvis the anchor is the largest sacrum fragment, not the largest fragment).
    ``pivots`` gives a point per fragment to rotate about (like a hinge) instead of
    the fragment's own centre.
    """

    if anchor_id is not None:
        anchor = anchor_id
    else:
        anchor = max(voxel_counts, key=voxel_counts.get) if config.keep_largest_fixed else None
    transforms: dict[str, np.ndarray] = {}
    details: dict[str, dict[str, Any]] = {}

    for fragment_id in sorted(meshes, key=int):
        mesh = meshes[fragment_id]
        center = mesh.vertices.mean(axis=0)
        transform = np.eye(4)
        angle_deg = 0.0
        translation = np.zeros(3)

        clinical_sample = None
        if fragment_id != anchor and config.displacement_model == "clinical":
            # Take the rotation and movement of a random real fragment from the clinical cases.
            table = load_clinical_displacements(config.clinical_displacements_file)
            clinical_rotation, clinical_movement = table[int(rng.integers(len(table)))]
            clinical_sample = {"rotation_deg": float(clinical_rotation), "movement_mm": float(clinical_movement)}
            axis = rng.normal(size=3)
            axis /= np.linalg.norm(axis)
            angle_deg = float(clinical_rotation) * config.rotation_scale
            rotation = Rotation.from_rotvec(np.deg2rad(angle_deg) * axis).as_matrix()
            pivot = np.asarray(pivots[fragment_id], dtype=float) if pivots is not None and fragment_id in pivots else center

            outward = center - bone_centroid_world
            if np.linalg.norm(outward) < 1e-9:
                outward = rng.normal(size=3)
            outward /= np.linalg.norm(outward)
            if directions is not None and fragment_id in directions:
                outward = np.asarray(directions[fragment_id], dtype=float)
            tangent = rng.normal(size=3)
            tangent -= np.dot(tangent, outward) * outward
            if np.linalg.norm(tangent) > 1e-9:
                tangent /= np.linalg.norm(tangent)
            tangential = float(rng.uniform(-config.tangential_jitter_mm, config.tangential_jitter_mm)) * tangent
            # Shift outwards just as far as needed to reach the clinical movement.
            radial_distance = _shift_for_mean_movement(
                mesh.vertices, rotation, pivot, outward, tangential, float(clinical_movement)
            )
            translation = radial_distance * outward + tangential
            transform[:3, :3] = rotation
            transform[:3, 3] = pivot + translation - rotation @ pivot

        elif fragment_id != anchor:
            axis = rng.normal(size=3)
            axis /= np.linalg.norm(axis)
            angle_deg = float(rng.uniform(-config.max_rotation_deg, config.max_rotation_deg))
            rotation = Rotation.from_rotvec(np.deg2rad(angle_deg) * axis).as_matrix()

            outward = center - bone_centroid_world
            if np.linalg.norm(outward) < 1e-9:
                outward = rng.normal(size=3)
            outward /= np.linalg.norm(outward)
            # Use the given direction instead of "away from the bone centre", if there is one.
            if directions is not None and fragment_id in directions:
                outward = np.asarray(directions[fragment_id], dtype=float)
            tangent = rng.normal(size=3)
            tangent -= np.dot(tangent, outward) * outward
            if np.linalg.norm(tangent) > 1e-9:
                tangent /= np.linalg.norm(tangent)
            radial_distance = float(rng.uniform(config.translation_min_mm, config.translation_max_mm))
            tangential_distance = float(rng.uniform(-config.tangential_jitter_mm, config.tangential_jitter_mm))
            translation = radial_distance * outward + tangential_distance * tangent

            transform[:3, :3] = rotation
            # Rotate about the fragment centroid (or the given pivot), then translate outwards.
            pivot = np.asarray(pivots[fragment_id], dtype=float) if pivots is not None and fragment_id in pivots else center
            transform[:3, 3] = pivot + translation - rotation @ pivot

        transforms[fragment_id] = transform
        details[fragment_id] = {
            "anchor": fragment_id == anchor,
            "centroid_world_mm": [float(x) for x in center],
            "rotation_deg": angle_deg,
            "net_translation_mm": [float(x) for x in translation],
            "clinical_sample": clinical_sample,
            "intact_to_fractured": transform.tolist(),
            "fractured_to_intact_ground_truth": np.linalg.inv(transform).tolist(),
        }
    return transforms, details, anchor
