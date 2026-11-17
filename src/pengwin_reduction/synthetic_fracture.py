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


def sample_fragment_displacements(
    meshes: Mapping[str, Mesh],
    voxel_counts: Mapping[str, int],
    bone_centroid_world: np.ndarray,
    rng: np.random.Generator,
    config: FractureConfig,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]], str | None]:
    """Sample rigid intact-to-fractured transforms in world coordinates."""

    anchor = max(voxel_counts, key=voxel_counts.get) if config.keep_largest_fixed else None
    transforms: dict[str, np.ndarray] = {}
    details: dict[str, dict[str, Any]] = {}

    for fragment_id in sorted(meshes, key=int):
        mesh = meshes[fragment_id]
        center = mesh.vertices.mean(axis=0)
        transform = np.eye(4)
        angle_deg = 0.0
        translation = np.zeros(3)

        if fragment_id != anchor:
            axis = rng.normal(size=3)
            axis /= np.linalg.norm(axis)
            angle_deg = float(rng.uniform(-config.max_rotation_deg, config.max_rotation_deg))
            rotation = Rotation.from_rotvec(np.deg2rad(angle_deg) * axis).as_matrix()

            outward = center - bone_centroid_world
            if np.linalg.norm(outward) < 1e-9:
                outward = rng.normal(size=3)
            outward /= np.linalg.norm(outward)
            tangent = rng.normal(size=3)
            tangent -= np.dot(tangent, outward) * outward
            if np.linalg.norm(tangent) > 1e-9:
                tangent /= np.linalg.norm(tangent)
            radial_distance = float(rng.uniform(config.translation_min_mm, config.translation_max_mm))
            tangential_distance = float(rng.uniform(-config.tangential_jitter_mm, config.tangential_jitter_mm))
            translation = radial_distance * outward + tangential_distance * tangent

            transform[:3, :3] = rotation
            # Rotate about the fragment centroid, then translate outwards.
            transform[:3, 3] = center + translation - rotation @ center

        transforms[fragment_id] = transform
        details[fragment_id] = {
            "anchor": fragment_id == anchor,
            "centroid_world_mm": [float(x) for x in center],
            "rotation_deg": angle_deg,
            "net_translation_mm": [float(x) for x in translation],
            "intact_to_fractured": transform.tolist(),
            "fractured_to_intact_ground_truth": np.linalg.inv(transform).tolist(),
        }
    return transforms, details, anchor


def write_multi_object_obj(meshes: Mapping[str, Mesh], path: str | Path) -> None:
    """Write triangle meshes using global 1-based OBJ indices and object IDs."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    vertex_offset = 0
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("# Generated by pengwin_reduction.synthetic_fracture\n")
        for fragment_id in sorted(meshes, key=int):
            mesh = meshes[fragment_id]
            handle.write(f"o {fragment_id}\n")
            handle.writelines(f"v {x:.6f} {y:.6f} {z:.6f}\n" for x, y, z in mesh.vertices)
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
    transforms, transform_details, anchor = sample_fragment_displacements(
        meshes, voxel_counts, bone_centroid_world, rng, config
    )
    displaced = _displaced_meshes(meshes, transforms)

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
    )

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
