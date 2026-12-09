"""Ground-truth fracture faces of a 2D puzzle: which outline points touch which fragment."""

import numpy as np
import shapely
from shapely.geometry import LinearRing

from ..point_geometry.point_transformer import apply_transform


def contact_labels(fragments, plan, tol=1e-3):
    """Label every outline point with the fragment it touches when reduced.

    Parameters
    ----------
    fragments : dict of str to numpy.ndarray
        Fragment id to outline in the fractured pose, shape ``(N_i, 2)``.
    plan : dict of str to numpy.ndarray
        Fragment id to fractured-to-intact transform, shape ``(3, 3)``.
    tol : float, optional
        Largest distance in millimetres to another fragment's outline, in the
        intact pose, for a point to count as touching it.

    Returns
    -------
    dict of str to numpy.ndarray
        Fragment id to integer array of shape ``(N_i,)``: the id of the
        fragment each point touches (fracture surface), or 0 on the original
        outer outline. A point touching several fragments gets the closest.
    """
    intact = {k: apply_transform(plan[k], f) for k, f in fragments.items()}
    contacts = {}
    for k, points in intact.items():
        labels = np.zeros(len(points), dtype=int)
        closest = np.full(len(points), tol)
        for j, other in intact.items():
            if j != k:
                distance = shapely.distance(shapely.points(points), LinearRing(other))
                hit = distance < closest
                labels[hit], closest[hit] = int(j), distance[hit]
        contacts[k] = labels
    return contacts


def fracture_faces(fragments, plan, tol=1e-3, min_points=5):
    """Split every fragment's fracture surface into the faces to be aligned.

    Parameters
    ----------
    fragments : dict of str to numpy.ndarray
        Fragment id to outline in the fractured pose, shape ``(N_i, 2)``.
    plan : dict of str to numpy.ndarray
        Fragment id to fractured-to-intact transform, shape ``(3, 3)``.
    tol : float, optional
        Passed on to :func:`contact_labels`.
    min_points : int, optional
        A pair of faces is kept only if both sides have at least this many
        points. Fragments that only touch at a corner, where three fragments
        meet, share one or two points, which is not a fracture face.

    Returns
    -------
    dict of str to numpy.ndarray
        Key ``"k_to_j"`` to the points of fragment ``k``, in the fractured
        pose, that touch fragment ``j`` when reduced, shape ``(M, 2)``. Aligning
        ``"k_to_j"`` with ``"j_to_k"`` puts the two fragments together. Points
        keep their outline order, except that a face crossing the outline's
        first point comes in two runs.
    """
    faces = {}
    for k, labels in contact_labels(fragments, plan, tol).items():
        for j in np.unique(labels[labels > 0]):
            faces[f"{k}_to_{j}"] = fragments[k][labels == j]
    return {key: points for key, points in faces.items()
            if min(len(points), len(faces.get("_to_".join(key.split("_to_")[::-1]), []))) >= min_points}
