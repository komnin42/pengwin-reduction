"""Generate one fractured whole pelvis (sacrum, left and right ilium)."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

import numpy as np

from .case_writer import _save_label_nifti, _software_versions, write_multi_object_obj
from .fracture_config import FractureConfig, PELVIS_BONES, PELVIS_ID_OFFSETS, PelvisConfig
from .fragment_label_checker import validate_fragment_labels
from .mask_reader import _find_template, clean_mask, load_nifti_mask, voxel_to_world
from .mask_splitter import _split_bone
from .mesh_builder import Mesh, labels_to_meshes, mesh_topology
from .overlap_free_displacement_sampler import _displace_without_overlap, contact_pivots
from .preview_plotter import _save_preview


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
