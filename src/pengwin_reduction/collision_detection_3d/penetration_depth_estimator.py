"""How deep the points of one fragment sit inside another fragment mesh."""

import numpy as np
from scipy.spatial import cKDTree

from ..point_geometry.normal_estimator import vertex_normals
from ..point_geometry.point_sampler import voxel_sample

SAMPLE_SPACING_MM = 3.0  # one test point per 3 mm cube: a fragment has many thousand vertices
SEARCH_RADIUS_MM = 20.0  # points further than this from a fragment cannot be inside it


class PreparedFragment:
    """A fragment mesh prepared for depth queries.

    Parameters
    ----------
    fragment_id : str
        Fragment id from the OBJ file.
    vertices : numpy.ndarray, shape (N, 3)
        Mesh vertices.
    faces : numpy.ndarray, shape (F, 3)
        Triangles as vertex indices.

    Attributes
    ----------
    size : int
        Number of vertices, used as the fragment size by "largest first".
    normals : numpy.ndarray, shape (N, 3)
        Outward vertex normals.
    tree : scipy.spatial.cKDTree
        Search tree over the vertices.
    sample_points : numpy.ndarray, shape (M, 3)
        One vertex per 3 mm cube, the points tested against other fragments.
    """

    def __init__(self, fragment_id, vertices, faces):
        self.fragment_id = fragment_id
        self.vertices = vertices
        self.size = len(vertices)
        self.normals = vertex_normals(vertices, faces)
        self.tree = cKDTree(vertices)
        self.sample_points = voxel_sample(vertices, SAMPLE_SPACING_MM)


def penetration_depths(points, fragment):
    """Measure how deep each point lies inside a fragment.

    Parameters
    ----------
    points : numpy.ndarray, shape (N, 3)
        Points in the fragment's own (input) frame.
    fragment : PreparedFragment
        The fragment the points may be inside.

    Returns
    -------
    numpy.ndarray, shape (N,)
        Depth behind the surface along the closest vertex's outward normal:
        positive inside, negative outside, 0 for points far from the fragment.
    """
    distance, nearest = fragment.tree.query(points, distance_upper_bound=SEARCH_RADIUS_MM)
    depths = np.zeros(len(points))
    close = np.isfinite(distance)
    depths[close] = -np.einsum("ij,ij->i", points[close] - fragment.vertices[nearest[close]], fragment.normals[nearest[close]])
    return depths
