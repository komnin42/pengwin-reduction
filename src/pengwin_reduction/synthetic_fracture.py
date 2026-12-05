"""Generate reproducible synthetic fractures from binary NIfTI bone masks.

The pipeline deliberately separates the medical-image representation from the
mesh representation:

1. Load a binary NIfTI mask and keep its largest connected component.
2. Recursively split the bone with random, gently undulating planes until the
   requested number of connected fragments exists.
3. Convert each fragment to a mesh in NIfTI world coordinates (millimetres).
4. Keep the largest fragment as an anchor and rigidly displace the others.
5. Export a PENGWIN-style OBJ and the inverse transforms needed to reconstruct
   the intact bone.

This is a data-generation baseline, not a biomechanical fracture simulator.
Every result is validated and its random seed and parameters are recorded.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
import hashlib
from importlib.metadata import PackageNotFoundError, version as package_version
import json
import math
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components as graph_connected_components
from scipy.spatial.transform import Rotation
from skimage.measure import marching_cubes


# Face connectivity is intentionally stricter than 26-connectivity. Two voxel
# clusters touching at only an edge or corner do not form a physically useful
# fragment and can produce non-manifold marching-cubes surfaces.
VOXEL_CONNECTIVITY = ndi.generate_binary_structure(3, 1)
TEMPLATE_FILENAMES = frozenset({"template.nii", "template.nii.gz"})
BATCH_SUMMARY_FILENAME = "batch_summary.json"


@dataclass(frozen=True)
class FractureConfig:
    """Parameters controlling fracture geometry and fragment displacement."""

    n_fragments: int | None = None
    min_fragments: int = 3
    max_fragments: int = 5
    min_fragment_voxels: int = 1_000
    min_fragment_fraction: float = 0.06
    split_quantile_min: float = 0.32
    split_quantile_max: float = 0.68
    split_attempts_per_fragment: int = 80
    roughness_mm: float = 2.0
    roughness_waves: int = 4
    roughness_wavelength_min_mm: float = 10.0
    roughness_wavelength_max_mm: float = 28.0
    max_rotation_deg: float = 12.0
    translation_min_mm: float = 4.0
    translation_max_mm: float = 12.0
    tangential_jitter_mm: float = 2.0
    keep_largest_fixed: bool = True
    # How far the fragments are moved:
    #   "uniform":  rotation up to max_rotation_deg and a shift of translation_min_mm..translation_max_mm
    #   "clinical": every fragment gets the (rotation, movement) of a real moving fragment from the
    #               170 clinical PENGWIN cases (see clinical_displacements.json)
    displacement_model: str = "uniform"
    clinical_displacements_file: str | None = None  # None = clinical_displacements.json next to this file
    rotation_scale: float = 1.0  # set by the overlap tries (step 3) to make the clinical rotation smaller
    # Start overlap check: if moved fragments stick into each other, they are moved again.
    # The tries go in three steps, from "change as little as possible" to "change more":
    #   1. full_rotation_attempts:  new random draw, same rotation, same outward direction
    #   2. away_direction_attempts: same rotation, but push each fragment away from its neighbours
    #   3. the rest:                away from neighbours AND a smaller rotation (x retry_rotation_scale each try)
    max_displacement_attempts: int = 15  # how many tries in total before the case counts as failed
    full_rotation_attempts: int = 5      # step 1 tries (the first one is the original draw)
    away_direction_attempts: int = 5     # step 2 tries
    retry_rotation_scale: float = 0.8    # step 3: max rotation x 0.8 each try (12 -> 9.6 -> 7.7 deg ...)
    overlap_tolerance_mm: float = 2.0    # deeper than this inside the other fragment = overlap (proposal: 2 mm)
    overlap_min_points: int = 3          # at least this many such points (same rule as order_matters.py)

    def __post_init__(self) -> None:
        if not 2 <= self.min_fragments <= self.max_fragments:
            raise ValueError("Expected 2 <= min_fragments <= max_fragments")
        if self.n_fragments is not None and not self.min_fragments <= self.n_fragments <= self.max_fragments:
            raise ValueError("n_fragments must lie between min_fragments and max_fragments")
        if self.min_fragment_voxels < 1:
            raise ValueError("min_fragment_voxels must be positive")
        if not 0.0 < self.min_fragment_fraction < 0.5:
            raise ValueError("min_fragment_fraction must lie between 0 and 0.5")
        if not 0.0 < self.split_quantile_min < self.split_quantile_max < 1.0:
            raise ValueError("Split quantiles must satisfy 0 < min < max < 1")
        if self.split_attempts_per_fragment < 1:
            raise ValueError("split_attempts_per_fragment must be positive")
        if self.roughness_mm < 0 or self.roughness_waves < 1:
            raise ValueError("Roughness must be non-negative and use at least one wave")
        if not 0 < self.roughness_wavelength_min_mm <= self.roughness_wavelength_max_mm:
            raise ValueError("Invalid roughness wavelength interval")
        if self.max_rotation_deg < 0:
            raise ValueError("max_rotation_deg must be non-negative")
        if not 0 <= self.translation_min_mm <= self.translation_max_mm:
            raise ValueError("Invalid translation interval")
        if self.tangential_jitter_mm < 0:
            raise ValueError("tangential_jitter_mm must be non-negative")
        if self.displacement_model not in ("uniform", "clinical"):
            raise ValueError('displacement_model must be "uniform" or "clinical"')
        if not 0.0 <= self.rotation_scale <= 1.0:
            raise ValueError("rotation_scale must lie in [0, 1]")
        if self.max_displacement_attempts < 1:
            raise ValueError("max_displacement_attempts must be positive")
        if self.full_rotation_attempts < 1 or self.away_direction_attempts < 0:
            raise ValueError("full_rotation_attempts must be positive, away_direction_attempts non-negative")
        if not 0.0 < self.retry_rotation_scale <= 1.0:
            raise ValueError("retry_rotation_scale must lie in (0, 1]")
        if self.overlap_tolerance_mm < 0 or self.overlap_min_points < 1:
            raise ValueError("Invalid overlap check settings")

    def choose_fragment_count(self, rng: np.random.Generator) -> int:
        if self.n_fragments is not None:
            return self.n_fragments
        return int(rng.integers(self.min_fragments, self.max_fragments + 1))


@dataclass(frozen=True)
class Mesh:
    """A triangular surface mesh in world coordinates."""

    vertices: np.ndarray
    faces: np.ndarray


def _require_nibabel():
    try:
        import nibabel as nib
    except ImportError as exc:  # pragma: no cover - depends on local environment
        raise RuntimeError(
            "NIfTI input requires nibabel. Install the project with "
            "`python -m pip install -e .` or install nibabel directly."
        ) from exc
    return nib


def _software_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for distribution in ("numpy", "scipy", "scikit-image", "nibabel"):
        try:
            versions[distribution] = package_version(distribution)
        except PackageNotFoundError:
            versions[distribution] = "not installed"
    return versions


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


def fragment_mask_to_mesh(fragment_mask: np.ndarray, affine: np.ndarray) -> Mesh:
    """Extract a closed fragment surface and convert it to NIfTI world mm."""

    coords = np.argwhere(fragment_mask)
    if len(coords) < 4:
        raise ValueError("A fragment needs at least four voxels for meshing")
    lo = coords.min(axis=0)
    hi = coords.max(axis=0) + 1
    slices = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    cropped = np.asarray(fragment_mask[slices], dtype=np.uint8)
    padded = np.pad(cropped, 1, mode="constant")
    vertices, faces, _, _ = marching_cubes(padded, level=0.5, allow_degenerate=False)
    vertices += lo - 1
    vertices = voxel_to_world(vertices, affine)
    faces = np.asarray(faces, dtype=np.int64)
    if np.linalg.det(np.asarray(affine)[:3, :3]) < 0:
        faces[:, [1, 2]] = faces[:, [2, 1]]
    return Mesh(vertices=vertices, faces=faces)


def labels_to_meshes(labels: np.ndarray, affine: np.ndarray) -> dict[str, Mesh]:
    return {
        str(int(fragment_id)): fragment_mask_to_mesh(labels == fragment_id, affine)
        for fragment_id in np.unique(labels)
        if fragment_id != 0
    }


def mesh_topology(mesh: Mesh) -> dict[str, Any]:
    """Report surface components and edge-manifoldness of a triangle mesh."""

    faces = np.asarray(mesh.faces, dtype=np.int64)
    edges = np.vstack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    edges = np.sort(edges, axis=1)
    unique_edges, edge_counts = np.unique(edges, axis=0, return_counts=True)
    graph = coo_matrix(
        (np.ones(len(unique_edges), dtype=np.uint8), (unique_edges[:, 0], unique_edges[:, 1])),
        shape=(len(mesh.vertices), len(mesh.vertices)),
    )
    surface_components = int(graph_connected_components(graph, directed=False, return_labels=False))
    boundary_edges = int((edge_counts == 1).sum())
    non_manifold_edges = int((edge_counts > 2).sum())
    return {
        "surface_components": surface_components,
        "boundary_edges": boundary_edges,
        "non_manifold_edges": non_manifold_edges,
        "watertight_edge_manifold": boundary_edges == 0 and non_manifold_edges == 0,
    }


def apply_transform(transform: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply a 4x4 homogeneous transform to row-vector points."""

    return points @ transform[:3, :3].T + transform[:3, 3]


CLINICAL_DISPLACEMENTS_FILE = Path(__file__).with_name("clinical_displacements.json")


@lru_cache(maxsize=4)
def load_clinical_displacements(path: str | None = None) -> np.ndarray:
    """(rotation_deg, movement_mm) of every moving fragment in the clinical PENGWIN cases.

    One row per fragment, 811 rows for the 170 training cases. Made with
    tools/clinic_dataset_analysis/pengwin_dataset_stats.py.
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


# ------------------------------------------------------------------ start overlap check
# After the fragments are moved, some of them can stick into each other. That is not
# realistic (real bone pieces can't be inside each other), so we check for it here.


def _outward_vertex_normals(mesh: Mesh) -> np.ndarray:
    """For every vertex, a direction that points out of the fragment (its "normal").

    We need it to tell if a point is inside or outside the fragment.
    """

    vertices, faces = mesh.vertices, mesh.faces
    # The three corners of every triangle.
    a, b, c = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    # Cross product = a direction standing straight up on the triangle.
    # Its length is twice the triangle area, so big triangles count more.
    face_normals = np.cross(b - a, c - a)
    # Add the triangle normals to their three corners ...
    normals = np.zeros_like(vertices)
    for corner in range(3):
        np.add.at(normals, faces[:, corner], face_normals)
    # ... and make every normal 1 long (1e-12 avoids dividing by zero).
    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12
    # The normals could all point inwards instead of outwards. A closed surface whose
    # normals point outwards has a positive volume, so if the volume is negative we flip them.
    if np.einsum("ij,ij->i", a, np.cross(b, c)).sum() < 0:
        normals = -normals
    return normals


def _voxel_sample(points: np.ndarray, spacing_mm: float = 3.0) -> np.ndarray:
    """Keep only one point per 3 mm cube, so the check stays fast.

    A fragment has many thousand vertices; checking every one is slow and not needed.
    """

    # Which 3 mm cube each point falls into (cube number in x, y and z).
    keys = np.floor(points / spacing_mm).astype(np.int64)
    # Keep the first point of every cube.
    _, index = np.unique(keys, axis=0, return_index=True)
    return points[np.sort(index)]


def find_start_overlaps(meshes: Mapping[str, Mesh], config: FractureConfig) -> list[dict[str, Any]]:
    """Find pairs of fragments that stick into each other.

    Same rule as tools/clinic_dataset_analysis/order_matters.py and tools/prepare_3d_cases.py: a pair overlaps
    if at least ``overlap_min_points`` points are deeper than ``overlap_tolerance_mm``
    inside the other fragment (2 mm and 3 points by default, like in our proposal).

    Returns a list like [{"pair": ["2", "3"], "points_inside": 15}], empty if all is fine.
    """

    from scipy.spatial import cKDTree  # fast way to find the closest point

    # Prepare every fragment once:
    #   search tree (to find its closest vertex fast), its vertices, its outward normals,
    #   and a few sample points (one per 3 mm) that we test against the other fragments.
    prepared = {}
    for fragment_id, mesh in meshes.items():
        prepared[fragment_id] = (
            cKDTree(mesh.vertices),
            mesh.vertices,
            _outward_vertex_normals(mesh),
            _voxel_sample(mesh.vertices),
        )

    def points_inside(points: np.ndarray, other_id: str) -> int:
        """How many of these points lie deeper than the allowed depth inside fragment other_id."""
        tree, vertices, normals, _ = prepared[other_id]
        # Closest vertex of the other fragment for every point. Points further away than
        # 20 mm can't be inside, so they get distance "inf" and are skipped.
        distance, nearest = tree.query(points, distance_upper_bound=20.0)
        close = np.isfinite(distance)
        # Depth = how far the point lies behind the surface, measured along the outward normal.
        # Positive = inside the other fragment, negative = outside.
        depth = -np.einsum(
            "ij,ij->i", points[close] - vertices[nearest[close]], normals[nearest[close]]
        )
        return int((depth > config.overlap_tolerance_mm).sum())

    overlaps = []
    ids = sorted(meshes, key=int)
    # Every pair only once: (1,2), (1,3), (2,3), ...
    for i, first in enumerate(ids):
        for second in ids[i + 1:]:
            # Check both directions: points of first inside second, and points of second inside first.
            inside = points_inside(prepared[first][3], second) + points_inside(prepared[second][3], first)
            if inside >= config.overlap_min_points:
                overlaps.append({"pair": [first, second], "points_inside": inside})
    return overlaps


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


def write_multi_object_obj(meshes: Mapping[str, Mesh], path: str | Path, decimals: int = 6) -> None:
    """Write triangle meshes using global 1-based OBJ indices and object IDs.

    ``decimals``: digits after the point for the coordinates (mm). 3 digits = 0.001 mm,
    which is more than precise enough and makes the files about a third smaller.
    """

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    vertex_offset = 0
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("# Generated by pengwin_reduction.synthetic_fracture\n")
        for fragment_id in sorted(meshes, key=int):
            mesh = meshes[fragment_id]
            handle.write(f"o {fragment_id}\n")
            handle.writelines(f"v {x:.{decimals}f} {y:.{decimals}f} {z:.{decimals}f}\n" for x, y, z in mesh.vertices)
            handle.writelines(
                f"f {a + 1 + vertex_offset} {b + 1 + vertex_offset} {c + 1 + vertex_offset}\n"
                for a, b, c in mesh.faces
            )
            vertex_offset += len(mesh.vertices)


def _displaced_meshes(meshes: Mapping[str, Mesh], transforms: Mapping[str, np.ndarray]) -> dict[str, Mesh]:
    return {
        fragment_id: Mesh(apply_transform(transforms[fragment_id], mesh.vertices), mesh.faces.copy())
        for fragment_id, mesh in meshes.items()
    }


def _save_label_nifti(labels: np.ndarray, affine: np.ndarray, header: Any, path: Path) -> None:
    nib = _require_nibabel()
    output_header = header.copy()
    output_header.set_data_dtype(np.uint8)
    image = nib.Nifti1Image(labels.astype(np.uint8), affine, header=output_header)
    nib.save(image, str(path))


def _save_preview(
    intact: Mapping[str, Mesh],
    displaced: Mapping[str, Mesh],
    path: Path,
    max_faces_per_fragment: int = 6_000,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    colors = plt.cm.tab10.colors
    all_vertices = np.vstack(
        [mesh.vertices for mesh in intact.values()] + [mesh.vertices for mesh in displaced.values()]
    )
    lo, hi = all_vertices.min(axis=0), all_vertices.max(axis=0)
    center = (lo + hi) / 2
    radius = max(float((hi - lo).max() / 2), 1.0)

    fig = plt.figure(figsize=(14, 7))
    for panel, (title, meshes) in enumerate(
        [("Intact fragment partition", intact), ("Synthetic displaced fracture", displaced)], start=1
    ):
        ax = fig.add_subplot(1, 2, panel, projection="3d")
        for index, fragment_id in enumerate(sorted(meshes, key=int)):
            mesh = meshes[fragment_id]
            step = max(1, math.ceil(len(mesh.faces) / max_faces_per_fragment))
            triangles = mesh.vertices[mesh.faces[::step]]
            collection = Poly3DCollection(
                triangles,
                facecolor=colors[index % len(colors)],
                edgecolor="none",
                alpha=0.92,
            )
            ax.add_collection3d(collection)
        ax.set_xlim(center[0] - radius, center[0] + radius)
        ax.set_ylim(center[1] - radius, center[1] + radius)
        ax.set_zlim(center[2] - radius, center[2] + radius)
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev=18, azim=-75)
        ax.set_title(title)
        ax.set_xlabel("x [mm]")
        ax.set_ylabel("y [mm]")
        ax.set_zlabel("z [mm]")
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def generate_single_case(
    input_path: str | Path,
    output_dir: str | Path,
    *,
    seed: int = 42,
    config: FractureConfig | None = None,
    foreground_label: int | float | None = None,
    make_preview: bool = True,
) -> dict[str, Any]:
    """Run the complete single-file pipeline and return its metadata."""

    config = config or FractureConfig()
    input_path = Path(input_path).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    n_fragments = config.choose_fragment_count(rng)

    raw_mask, affine, header, input_info = load_nifti_mask(input_path, foreground_label)
    mask, cleaning_info = clean_mask(raw_mask)
    labels, cuts = split_mask_into_fragments(mask, affine, n_fragments, rng, config)
    validation = validate_fragment_labels(labels, mask, n_fragments)
    meshes = labels_to_meshes(labels, affine)
    topology = {fragment_id: mesh_topology(mesh) for fragment_id, mesh in meshes.items()}
    invalid_meshes = [
        fragment_id
        for fragment_id, report in topology.items()
        if not report["watertight_edge_manifold"]
    ]
    if invalid_meshes:
        raise RuntimeError(
            "Marching Cubes produced a non-manifold surface for fragment(s) "
            f"{', '.join(invalid_meshes)}. Try a different seed or less roughness."
        )

    voxel_counts = {item["fragment_id"]: int(item["voxels"]) for item in validation["fragments"]}
    bone_centroid_world = voxel_to_world(np.argwhere(mask), affine).mean(axis=0)
    # Move the fragments away from their correct position (the "fracture").
    # If they stick into each other afterwards, they are moved again (see _displace_without_overlap).
    transforms, transform_details, anchor, displaced, displacement_attempts = _displace_without_overlap(
        meshes, voxel_counts, bone_centroid_world, rng, config
    )

    label_path = output_dir / "fracture_labels.nii.gz"
    reduced_obj_path = output_dir / "reduced-fragments.obj"
    fractured_obj_path = output_dir / "peripelvic-fracture-fragments.obj"
    plan_path = output_dir / "plan_pl_gt.json"
    metadata_path = output_dir / "metadata.json"
    preview_path = output_dir / "preview.png"
    fragments_dir = output_dir / "fragments"
    fragments_dir.mkdir(exist_ok=True)
    # Reusing an output folder must not leave fragments from an earlier run
    # with a different fragment count.
    for pattern in ("fragment_*_intact.obj", "fragment_*_displaced.obj"):
        for stale_path in fragments_dir.glob(pattern):
            stale_path.unlink()
    if not make_preview and preview_path.exists():
        preview_path.unlink()

    _save_label_nifti(labels, affine, header, label_path)
    write_multi_object_obj(meshes, reduced_obj_path)
    write_multi_object_obj(displaced, fractured_obj_path)
    for fragment_id in sorted(meshes, key=int):
        write_multi_object_obj({fragment_id: meshes[fragment_id]}, fragments_dir / f"fragment_{fragment_id}_intact.obj")
        write_multi_object_obj(
            {fragment_id: displaced[fragment_id]}, fragments_dir / f"fragment_{fragment_id}_displaced.obj"
        )

    plan = [
        {
            "fragment_id": fragment_id,
            "transformation": np.linalg.inv(transforms[fragment_id]).tolist(),
        }
        for fragment_id in sorted(meshes, key=int)
    ]
    plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")

    reconstruction_errors: dict[str, float] = {}
    for fragment_id in meshes:
        reconstructed = apply_transform(np.linalg.inv(transforms[fragment_id]), displaced[fragment_id].vertices)
        reconstruction_errors[fragment_id] = float(
            np.linalg.norm(reconstructed - meshes[fragment_id].vertices, axis=1).max()
        )

    metadata: dict[str, Any] = {
        "schema_version": 1,
        "source_nifti": str(input_path),
        "output_directory": str(output_dir),
        "seed": int(seed),
        "n_fragments": int(n_fragments),
        "software_versions": _software_versions(),
        "coordinate_system": "NIfTI world coordinates in millimetres",
        "transform_convention": (
            "intact_to_fractured displaces a reduced fragment; "
            "fractured_to_intact_ground_truth is its inverse and is written to plan_pl_gt.json"
        ),
        "config": asdict(config),
        "input": {**input_info, **cleaning_info, "affine": affine.tolist()},
        "cuts": cuts,
        "validation": validation,
        "anchor_fragment_id": anchor,
        "displacement_attempts": displacement_attempts,
        "fragments": {
            fragment_id: {
                "voxels": voxel_counts[fragment_id],
                "mesh_vertices": int(len(meshes[fragment_id].vertices)),
                "mesh_faces": int(len(meshes[fragment_id].faces)),
                "mesh_topology": topology[fragment_id],
                **transform_details[fragment_id],
                "max_roundtrip_error_mm": reconstruction_errors[fragment_id],
            }
            for fragment_id in sorted(meshes, key=int)
        },
        "outputs": {
            "fracture_labels": label_path.name,
            "intact_fragments_obj": reduced_obj_path.name,
            "displaced_fragments_obj": fractured_obj_path.name,
            "ground_truth_plan": plan_path.name,
            "preview": preview_path.name if make_preview else None,
            "individual_fragment_meshes": fragments_dir.name,
        },
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    if make_preview:
        _save_preview(meshes, displaced, preview_path)
    return metadata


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


def _write_batch_summary(summary: dict[str, Any], path: Path) -> None:
    statuses = [case["status"] for case in summary["cases"]]
    summary["summary"] = {
        "discovered": summary["discovered_inputs"],
        "selected": summary["selected_inputs"],
        "created": statuses.count("created"),
        "skipped": statuses.count("skipped"),
        "failed": statuses.count("failed"),
        "pending": summary["selected_inputs"] - len(statuses),
    }
    temporary_path = path.with_name(path.name + ".tmp")
    temporary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    temporary_path.replace(path)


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



# ------------------------------------------------------------------ whole pelvis
# A whole pelvis = the three bones of one sample (sacrum SA, left ilium LI, right
# ilium RI) in one case. Each bone is cut with the same generator as above, then
# all pieces are moved together. The README of the PENGWIN simulation data says the
# bones of one sample can be combined; they are in the same world coordinates (mm).

PELVIS_BONES = ("SA", "LI", "RI")
# Fragment ids like in PENGWIN: 1-100 sacrum, 101-200 left ilium, 201-300 right ilium.
PELVIS_ID_OFFSETS = {"SA": 0, "LI": 100, "RI": 200}


@dataclass(frozen=True)
class PelvisConfig:
    """How many pieces a whole pelvis gets (the cutting itself uses FractureConfig)."""

    min_fragments: int = 4           # pieces in the whole pelvis, at least
    max_fragments: int = 8           # ... and at most
    max_sacrum_fragments: int = 2    # the sacrum is hard to cut, so it gets 1-2 pieces
    max_fragments_per_bone: int = 4  # each ilium gets 1-4 pieces

    def __post_init__(self) -> None:
        if not 3 <= self.min_fragments <= self.max_fragments:
            raise ValueError("Expected 3 <= min_fragments <= max_fragments")
        if not 1 <= self.max_sacrum_fragments <= self.max_fragments_per_bone:
            raise ValueError("Expected 1 <= max_sacrum_fragments <= max_fragments_per_bone")
        if self.max_fragments > self.max_sacrum_fragments + 2 * self.max_fragments_per_bone:
            raise ValueError("max_fragments is more than the bones can give")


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


def generate_pelvis_case(
    sample_dir: str | Path,
    output_dir: str | Path,
    *,
    seed: int = 42,
    config: FractureConfig | None = None,
    pelvis_config: PelvisConfig | None = None,
    make_preview: bool = True,
    save_fragment_files: bool = False,
) -> dict[str, Any]:
    """Make one whole-pelvis case from the SA, LI and RI templates of one sample.

    To save disk space (a pelvis is big), the coordinates are written with 3 decimals and
    the extra one-file-per-fragment copies in fragments/ are only written if
    ``save_fragment_files`` is True. The two combined OBJ files contain all fragments.
    """

    config = config or FractureConfig()
    pelvis_config = pelvis_config or PelvisConfig()
    sample_dir = Path(sample_dir).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    # 1. How many pieces in total, and how many for the sacrum.
    target = int(rng.integers(pelvis_config.min_fragments, pelvis_config.max_fragments + 1))
    wanted = {"SA": int(rng.integers(1, pelvis_config.max_sacrum_fragments + 1))}

    # 2. Cut the bones one after another. If a bone gets fewer pieces than planned,
    #    the next bones get more (up to max_fragments_per_bone), so we stay near the target.
    meshes: dict[str, Mesh] = {}
    voxel_counts: dict[str, int] = {}
    bone_of: dict[str, str] = {}
    bones_info: dict[str, Any] = {}
    all_voxels_world = []
    for index, bone in enumerate(PELVIS_BONES):
        if bone != "SA":
            remaining = target - sum(info["n_fragments"] for info in bones_info.values())
            bones_left = len(PELVIS_BONES) - index  # this bone and the ones after it
            # Leave at least 1 piece for every later bone, take at most max_fragments_per_bone.
            low = max(1, remaining - pelvis_config.max_fragments_per_bone * (bones_left - 1))
            high = max(1, min(pelvis_config.max_fragments_per_bone, remaining - (bones_left - 1)))
            wanted[bone] = int(rng.integers(min(low, high), high + 1))

        template = _find_template(sample_dir / bone)
        raw_mask, affine, header, input_info = load_nifti_mask(template)
        mask, cleaning_info = clean_mask(raw_mask)
        labels, cuts, pieces = _split_bone(mask, affine, wanted[bone], rng, config)
        validation = validate_fragment_labels(labels, mask, pieces)
        bone_meshes = labels_to_meshes(labels, affine)

        # Give the pieces PENGWIN ids (SA 1.., LI 101.., RI 201..).
        offset = PELVIS_ID_OFFSETS[bone]
        ids = []
        for local_id, mesh in bone_meshes.items():
            fragment_id = str(offset + int(local_id))
            meshes[fragment_id] = mesh
            voxel_counts[fragment_id] = int(np.count_nonzero(labels == int(local_id)))
            bone_of[fragment_id] = bone
            ids.append(fragment_id)
        _save_label_nifti(
            np.where(labels > 0, labels.astype(np.int32) + offset, 0).astype(np.uint8),
            affine, header, output_dir / f"fracture_labels_{bone}.nii.gz",
        )
        all_voxels_world.append(voxel_to_world(np.argwhere(mask), affine))
        bones_info[bone] = {
            "source_nifti": str(template),
            "wanted_fragments": wanted[bone],
            "n_fragments": pieces,
            "fragment_ids": sorted(ids, key=int),
            "cuts": cuts,
            "validation": validation,
            "input": {**input_info, **cleaning_info, "affine": affine.tolist()},
        }

    n_fragments = len(meshes)
    if n_fragments < pelvis_config.min_fragments:
        raise RuntimeError(
            f"The pelvis has only {n_fragments} pieces (at least {pelvis_config.min_fragments} wanted): "
            "the bones could not be cut into enough pieces."
        )

    # 3. Every mesh must be closed and clean.
    topology = {fragment_id: mesh_topology(mesh) for fragment_id, mesh in meshes.items()}
    invalid = [fid for fid, report in topology.items() if not report["watertight_edge_manifold"]]
    if invalid:
        raise RuntimeError(
            "Marching Cubes produced a non-manifold surface for fragment(s) "
            f"{', '.join(sorted(invalid, key=int))}. Try a different seed or less roughness."
        )

    # 4. The largest sacrum piece stays fixed (reference, like in the proposal).
    sacrum_ids = bones_info["SA"]["fragment_ids"]
    anchor_id = max(sacrum_ids, key=voxel_counts.get)
    pelvis_centroid = np.vstack(all_voxels_world).mean(axis=0)

    # 5. Move the other pieces, without overlaps (same steps as for one bone).
    #    Each piece rotates about the place where it touches its neighbour (see contact_pivots).
    pivots, _ = contact_pivots(meshes, anchor_id)
    transforms, transform_details, anchor, displaced, displacement_attempts = _displace_without_overlap(
        meshes, voxel_counts, pelvis_centroid, rng, config, anchor_id=anchor_id, pivots=pivots
    )

    # 6. Save everything (same files as for one bone, plus one label file per bone).
    fragments_dir = output_dir / "fragments"
    fragments_dir.mkdir(exist_ok=True)
    for pattern in ("fragment_*_intact.obj", "fragment_*_displaced.obj"):
        for stale_path in fragments_dir.glob(pattern):
            stale_path.unlink()
    preview_path = output_dir / "preview.png"
    if not make_preview and preview_path.exists():
        preview_path.unlink()

    write_multi_object_obj(meshes, output_dir / "reduced-fragments.obj", decimals=3)
    write_multi_object_obj(displaced, output_dir / "peripelvic-fracture-fragments.obj", decimals=3)
    if save_fragment_files:
        for fragment_id in sorted(meshes, key=int):
            write_multi_object_obj({fragment_id: meshes[fragment_id]}, fragments_dir / f"fragment_{fragment_id}_intact.obj", decimals=3)
            write_multi_object_obj({fragment_id: displaced[fragment_id]}, fragments_dir / f"fragment_{fragment_id}_displaced.obj", decimals=3)
    elif not any(fragments_dir.iterdir()):
        fragments_dir.rmdir()
    plan = [
        {"fragment_id": fragment_id, "transformation": np.linalg.inv(transforms[fragment_id]).tolist()}
        for fragment_id in sorted(meshes, key=int)
    ]
    (output_dir / "plan_pl_gt.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")

    metadata: dict[str, Any] = {
        "schema_version": 1,
        "case_type": "whole_pelvis",
        "source_sample": str(sample_dir),
        "output_directory": str(output_dir),
        "seed": int(seed),
        "n_fragments": n_fragments,
        "target_fragments": target,
        "software_versions": _software_versions(),
        "coordinate_system": "NIfTI world coordinates in millimetres",
        "fragment_ids": "1-100 sacrum (SA), 101-200 left ilium (LI), 201-300 right ilium (RI)",
        "transform_convention": (
            "intact_to_fractured displaces a reduced fragment; "
            "fractured_to_intact_ground_truth is its inverse and is written to plan_pl_gt.json"
        ),
        "config": asdict(config),
        "pelvis_config": asdict(pelvis_config),
        "bones": bones_info,
        "validation": {"valid": True},
        "anchor_fragment_id": anchor,
        "displacement_attempts": displacement_attempts,
        "fragments": {
            fragment_id: {
                "bone": bone_of[fragment_id],
                "voxels": voxel_counts[fragment_id],
                "mesh_vertices": int(len(meshes[fragment_id].vertices)),
                "mesh_faces": int(len(meshes[fragment_id].faces)),
                "mesh_topology": topology[fragment_id],
                **transform_details[fragment_id],
            }
            for fragment_id in sorted(meshes, key=int)
        },
        "outputs": {
            "fracture_labels": [f"fracture_labels_{bone}.nii.gz" for bone in PELVIS_BONES],
            "intact_fragments_obj": "reduced-fragments.obj",
            "displaced_fragments_obj": "peripelvic-fracture-fragments.obj",
            "ground_truth_plan": "plan_pl_gt.json",
            "preview": preview_path.name if make_preview else None,
            "individual_fragment_meshes": fragments_dir.name if save_fragment_files else None,
        },
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    if make_preview:
        _save_preview(meshes, displaced, preview_path)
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


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Create reproducible 3-5 fragment synthetic fractures from one NIfTI mask "
            "or every template mask below a directory."
        )
    )
    parser.add_argument(
        "input",
        type=Path,
        help="one .nii/.nii.gz mask, or a directory containing template.nii.gz files",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help=(
            "output directory; defaults to results/synthetic_single_case for a file "
            "and results/synthetic_batch for a directory"
        ),
    )
    parser.add_argument("--fragments", type=int, choices=(3, 4, 5), help="default: randomly choose 3-5")
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="single-case seed or batch master seed (default: 42)",
    )
    parser.add_argument("--foreground-label", type=float, help="select one label; default: all non-zero voxels")
    parser.add_argument("--roughness-mm", type=float, default=2.0)
    parser.add_argument("--min-fragment-fraction", type=float, default=0.06)
    parser.add_argument("--min-fragment-voxels", type=int, default=1_000)
    parser.add_argument("--max-rotation-deg", type=float, default=12.0)
    parser.add_argument(
        "--translation-mm",
        type=float,
        nargs=2,
        metavar=("MIN", "MAX"),
        default=(4.0, 12.0),
    )
    parser.add_argument(
        "--max-displacement-attempts",
        type=int,
        default=15,
        help="how often to move the fragments again if they overlap at the start",
    )
    parser.add_argument(
        "--clinical-displacements",
        action="store_true",
        help="draw every fragment's rotation and movement from the clinical PENGWIN cases",
    )
    parser.add_argument(
        "--pelvis",
        action="store_true",
        help="whole pelvis: input is the mask directory, one case = SA + LI + RI of one sample",
    )
    parser.add_argument(
        "--fragment-files",
        action="store_true",
        help="whole pelvis only: also save one OBJ file per fragment in fragments/ (needs more disk space)",
    )
    parser.add_argument(
        "--pelvis-fragments",
        type=int,
        nargs=2,
        metavar=("MIN", "MAX"),
        default=(4, 8),
        help="whole pelvis only: number of pieces (default: 4 8)",
    )
    parser.add_argument("--move-all", action="store_true", help="also move the largest reference fragment")
    parser.add_argument("--no-preview", action="store_true", help="do not render preview.png")
    parser.add_argument("--limit", type=int, help="batch only: process the first N templates")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="batch only: regenerate complete compatible outputs",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="batch only: stop at the first failed case instead of recording and continuing",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_argument_parser()
    args = parser.parse_args(argv)
    if args.seed < 0:
        parser.error("--seed must be non-negative")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if not args.input.exists():
        parser.error(f"input does not exist: {args.input}")

    config = replace(
        FractureConfig(),
        n_fragments=args.fragments,
        roughness_mm=args.roughness_mm,
        min_fragment_fraction=args.min_fragment_fraction,
        min_fragment_voxels=args.min_fragment_voxels,
        max_rotation_deg=args.max_rotation_deg,
        translation_min_mm=args.translation_mm[0],
        translation_max_mm=args.translation_mm[1],
        keep_largest_fixed=not args.move_all,
        max_displacement_attempts=args.max_displacement_attempts,
        displacement_model="clinical" if args.clinical_displacements else "uniform",
    )

    if args.pelvis:
        if not args.input.is_dir():
            parser.error("--pelvis needs the mask directory as input")
        output = args.output or Path("results/synthetic_pelvis_batch")
        summary = generate_pelvis_batch(
            args.input,
            output,
            master_seed=args.seed,
            config=config,
            pelvis_config=PelvisConfig(min_fragments=args.pelvis_fragments[0], max_fragments=args.pelvis_fragments[1]),
            make_preview=not args.no_preview,
            limit=args.limit,
            overwrite=args.overwrite,
            fail_fast=args.fail_fast,
            progress_callback=print,
            save_fragment_files=args.fragment_files,
        )
        counts = summary["summary"]
        print(
            f"Batch complete: {counts['created']} created, {counts['skipped']} skipped, "
            f"{counts['failed']} failed"
        )
        print(f"Summary: {Path(summary['output_root']) / BATCH_SUMMARY_FILENAME}")
        return

    if args.input.is_dir():
        output = args.output or Path("results/synthetic_batch")
        summary = generate_batch(
            args.input,
            output,
            master_seed=args.seed,
            config=config,
            foreground_label=args.foreground_label,
            make_preview=not args.no_preview,
            limit=args.limit,
            overwrite=args.overwrite,
            fail_fast=args.fail_fast,
            progress_callback=print,
        )
        counts = summary["summary"]
        print(
            f"Batch complete: {counts['created']} created, {counts['skipped']} skipped, "
            f"{counts['failed']} failed"
        )
        print(f"Summary: {Path(summary['output_root']) / BATCH_SUMMARY_FILENAME}")
        if counts["failed"]:
            raise SystemExit(1)
        return

    if args.limit is not None:
        parser.error("--limit can only be used when input is a directory")
    if args.overwrite:
        parser.error("--overwrite can only be used when input is a directory")
    if args.fail_fast:
        parser.error("--fail-fast can only be used when input is a directory")
    output = args.output or Path("results/synthetic_single_case")
    metadata = generate_single_case(
        args.input,
        output,
        seed=args.seed,
        config=config,
        foreground_label=args.foreground_label,
        make_preview=not args.no_preview,
    )
    print(f"Created {metadata['n_fragments']} fragments in {metadata['output_directory']}")
    print(f"Anchor fragment: {metadata['anchor_fragment_id'] or 'none'}")
    print("Ground truth: plan_pl_gt.json")
    print("Preview: preview.png" if not args.no_preview else "Preview disabled")


if __name__ == "__main__":
    main()
