"""Generate one fractured bone from one mask."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

import numpy as np

from ..point_geometry.point_transformer import apply_transform
from .case_writer import _save_label_nifti, _software_versions, write_multi_object_obj
from .fracture_config import FractureConfig
from .fragment_label_checker import validate_fragment_labels
from .mask_reader import clean_mask, load_nifti_mask, voxel_to_world
from .mask_splitter import split_mask_into_fragments
from .mesh_builder import labels_to_meshes, mesh_topology
from .overlap_free_displacement_sampler import _displace_without_overlap
from .preview_plotter import _save_preview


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
