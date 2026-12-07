"""Does a straight-line move of one 2D fragment pass through another fragment?

Only overlap beyond what is already there at the start or end of the move counts.
"""

from shapely.geometry import Polygon

from ..point_geometry.point_transformer import apply_transform


def collides(outline, path, obstacle, tol=1.0):
    """Check whether a moving outline overlaps an obstacle along a path.

    Parameters
    ----------
    outline : numpy.ndarray, shape (N, 2)
        Outline of the moving fragment before the move.
    path : list of numpy.ndarray
        Poses of the move, each of shape ``(3, 3)``.
    obstacle : shapely.geometry.Polygon
        Fragment that stays in place during the move.
    tol : float, optional
        Overlap area in square millimetres tolerated beyond the start and end overlap.

    Returns
    -------
    bool
        True if the move collides with the obstacle.
    """
    areas = [Polygon(apply_transform(T, outline)).intersection(obstacle).area for T in path]
    return max(areas[1:-1]) > max(areas[0], areas[-1]) + tol
