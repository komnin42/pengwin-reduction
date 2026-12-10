"""Estimate outward vertex normals of a closed triangle mesh."""

import numpy as np


def vertex_normals(vertices, faces):
    """Compute a unit normal per vertex that points out of a closed mesh.

    Needed to tell whether a point lies inside or outside a fragment.

    Parameters
    ----------
    vertices : numpy.ndarray, shape (N, 3)
        Mesh vertices.
    faces : numpy.ndarray, shape (F, 3)
        Triangles as vertex indices.

    Returns
    -------
    numpy.ndarray, shape (N, 3)
        Outward unit normals.
    """
    # The three corners of every triangle.
    a, b, c = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    # Cross product = a direction standing straight up on the triangle. Its length
    # is twice the triangle area, so big triangles count more.
    face_normals = np.cross(b - a, c - a)
    # Add the triangle normals to their three corners, then make every normal 1 long
    # (1e-12 avoids dividing by zero).
    normals = np.zeros_like(vertices)
    for corner in range(3):
        np.add.at(normals, faces[:, corner], face_normals)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12
    # A closed surface whose normals point outwards has a positive volume, so if the
    # volume is negative all normals point inwards and are flipped.
    if np.einsum("ij,ij->i", a, np.cross(b, c)).sum() < 0:
        normals = -normals
    return normals
