"""Redraw displacements until no fragments stick into each other at the start."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Mapping

import numpy as np

from ..collision_detection_3d.penetration_depth_estimator import PreparedFragment
from ..collision_detection_3d.start_overlap_checker import overlapping_pairs
from .displacement_sampler import sample_fragment_displacements
from .fracture_config import FractureConfig
from .mesh_builder import Mesh, _displaced_meshes


# ------------------------------------------------------------------ start overlap check
# After the fragments are moved, some of them can stick into each other. That is not
# realistic (real bone pieces can't be inside each other), so we check for it here.


def find_start_overlaps(meshes: Mapping[str, Mesh], config: FractureConfig) -> list[dict[str, Any]]:
    """Find pairs of fragments that stick into each other.

    A pair overlaps if at least ``overlap_min_points`` sample points are deeper than
    ``overlap_tolerance_mm`` inside the other fragment (2 mm and 3 points by default,
    like in our proposal).

    Returns a list like [{"pair": ["2", "3"], "points_inside": 15}], empty if all is fine.
    """
    fragments = {fid: PreparedFragment(fid, mesh.vertices, mesh.faces) for fid, mesh in meshes.items()}
    return overlapping_pairs(fragments, config.overlap_tolerance_mm, config.overlap_min_points)


def away_from_neighbour_directions(meshes: Mapping[str, Mesh], contact_mm: float = 1.0) -> dict[str, np.ndarray]:
    """For every fragment, a direction that points away from the fragments it touches.

    Works on the intact meshes, where the fragments still touch at the fracture faces.
    For fragment a and each neighbour b we take the middle of their contact area and
    point from there to the middle of a. Bigger contact areas count more. Fragments
    without neighbours get no direction (they keep the normal outward push).
    """

    from scipy.spatial import cKDTree

    trees = {fid: cKDTree(mesh.vertices) for fid, mesh in meshes.items()}
    directions = {}
    for a, mesh in meshes.items():
        center = mesh.vertices.mean(axis=0)
        total = np.zeros(3)
        for b in meshes:
            if a == b:
                continue
            # Points of a that touch b (closer than contact_mm) = fracture face between a and b.
            distance, _ = trees[b].query(mesh.vertices, distance_upper_bound=contact_mm)
            contact = mesh.vertices[np.isfinite(distance)]
            if len(contact) == 0:
                continue
            away = center - contact.mean(axis=0)  # from the contact area to the middle of a
            if np.linalg.norm(away) > 1e-9:
                total += len(contact) * away / np.linalg.norm(away)  # weighted by contact size
        if np.linalg.norm(total) > 1e-9:
            directions[a] = total / np.linalg.norm(total)
    return directions


def contact_pivots(
    meshes: Mapping[str, Mesh], anchor_id: str, contact_mm: float = 1.0
) -> tuple[dict[str, np.ndarray], set[str]]:
    """For every fragment, the point to rotate about: the middle of its contact area.

    Used for a whole pelvis. Some pieces are very big (a whole ilium is ~20 cm), so
    rotating them about their own centre swings the far end into the sacrum. Rotating
    about the place where the piece touches its neighbour (like a hinge) is more
    realistic and keeps the contact area close to where it was.
    Contact with the fixed anchor is used first; else contact with any other piece.
    Returns (pivot per fragment, the fragments that touch the anchor).
    """

    from scipy.spatial import cKDTree

    trees = {fid: cKDTree(mesh.vertices) for fid, mesh in meshes.items()}

    def contact_points(a: str, b: str) -> np.ndarray:
        distance, _ = trees[b].query(meshes[a].vertices, distance_upper_bound=contact_mm)
        return meshes[a].vertices[np.isfinite(distance)]

    pivots = {}
    touches_anchor = set()
    for a in meshes:
        if a == anchor_id:
            continue
        with_anchor = contact_points(a, anchor_id)
        if len(with_anchor):
            pivots[a] = with_anchor.mean(axis=0)
            touches_anchor.add(a)
            continue
        with_any = [contact_points(a, b) for b in meshes if b != a]
        with_any = [points for points in with_any if len(points)]
        if with_any:
            pivots[a] = np.vstack(with_any).mean(axis=0)
    return pivots, touches_anchor


def _attempt_plan(attempt: int, config: FractureConfig) -> tuple[float, bool]:
    """Max rotation and push direction for one try (see the three steps in FractureConfig).

    Returns (max_rotation_deg, push_away_from_neighbours).
    """

    if attempt < config.full_rotation_attempts:
        return config.max_rotation_deg, False  # step 1
    if attempt < config.full_rotation_attempts + config.away_direction_attempts:
        return config.max_rotation_deg, True  # step 2
    shrink_steps = attempt - config.full_rotation_attempts - config.away_direction_attempts + 1
    return config.max_rotation_deg * config.retry_rotation_scale**shrink_steps, True  # step 3


def _displace_without_overlap(
    meshes: Mapping[str, Mesh],
    voxel_counts: Mapping[str, int],
    centroid_world: np.ndarray,
    rng: np.random.Generator,
    config: FractureConfig,
    anchor_id: str | None = None,
    pivots: Mapping[str, np.ndarray] | None = None,
    away_directions: Mapping[str, np.ndarray] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]], str | None, dict[str, Mesh], list[dict[str, Any]]]:
    """Move the fragments so that none of them sticks into another one.

    Returns (transforms, transform_details, anchor, displaced meshes, all tries).
    Used for a single bone (generate_single_case) and for a whole pelvis
    (generate_pelvis_case).
    """

    # Move the fragments away from their correct position (the "fracture").
    # If some fragments stick into each other afterwards, we try again (see FractureConfig):
    #   step 1: new random draw, same rotation (up to 12 deg), pushed away from the bone centre
    #   step 2: same rotation, but each fragment pushed away from its neighbours
    #   step 3: away from neighbours and a smaller rotation (9.6, 7.7, ... deg)
    # We change as little as possible first, so the cases stay as realistic as possible.
    # The first try uses the random numbers exactly as before, so cases without
    # overlap stay exactly the same as in earlier runs.
    # Push directions for steps 2 and 3: given by the caller, else computed when step 2 is reached.
    displacement_attempts: list[dict[str, Any]] = []  # saved in metadata.json, to see what happened
    for attempt in range(config.max_displacement_attempts):
        max_rotation_deg, push_away = _attempt_plan(attempt, config)
        if push_away and away_directions is None:
            away_directions = away_from_neighbour_directions(meshes)
        # Uniform model: smaller max_rotation_deg. Clinical model: smaller rotation_scale.
        scale = max_rotation_deg / config.max_rotation_deg if config.max_rotation_deg > 0 else 1.0
        attempt_config = replace(config, max_rotation_deg=max_rotation_deg, rotation_scale=scale)
        # Pick a random rotation and shift for every fragment (the biggest one stays fixed).
        transforms, transform_details, anchor = sample_fragment_displacements(
            meshes, voxel_counts, centroid_world, rng, attempt_config,
            directions=away_directions if push_away else None,
            anchor_id=anchor_id,
            pivots=pivots,
        )
        displaced = _displaced_meshes(meshes, transforms)
        # Do any fragments stick into each other now?
        overlaps = find_start_overlaps(displaced, config)
        displacement_attempts.append(
            {
                "max_rotation_deg": max_rotation_deg,
                "direction": "away_from_neighbours" if push_away else "outward",
                "overlaps": overlaps,
            }
        )
        if not overlaps:
            break  # no overlap -> keep this displacement
    else:
        # All tries had an overlap. The case fails; in a batch it is recorded as
        # "failed" in batch_summary.json and the next case is processed.
        raise RuntimeError(
            f"Fragments still overlap at the start after {config.max_displacement_attempts} "
            f"displacement attempts: {overlaps}. Try a different seed or a smaller rotation."
        )

    return transforms, transform_details, anchor, displaced, displacement_attempts
