"""Turn fragment masks into triangle meshes in world coordinates (mm)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components as graph_connected_components
from skimage.measure import marching_cubes

from ..point_geometry.point_transformer import apply_transform
from .mask_reader import voxel_to_world


@dataclass(frozen=True)
class Mesh:
    """A triangular surface mesh in world coordinates."""

    vertices: np.ndarray
    faces: np.ndarray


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


def _displaced_meshes(meshes: Mapping[str, Mesh], transforms: Mapping[str, np.ndarray]) -> dict[str, Mesh]:
    return {
        fragment_id: Mesh(apply_transform(transforms[fragment_id], mesh.vertices), mesh.faces.copy())
        for fragment_id, mesh in meshes.items()
    }
