"""Does a straight-line move of one fragment pass through another fragment?

Fragments touch slightly in both their fractured and reduced positions, so only
penetration beyond what is already there at the start or end of the move counts.
"""

import numpy as np

from ..point_geometry.point_transformer import apply_transform
from .penetration_depth_estimator import penetration_depths


def depth_profiles(moving, path, obstacle, obstacle_pose):
    """Measure penetration in both directions at every pose of a move.

    Parameters
    ----------
    moving : PreparedFragment
        Fragment that moves along ``path``.
    path : list of numpy.ndarray
        Poses of the move, each ``(4, 4)``, in the moving fragment's input frame.
    obstacle : PreparedFragment
        Fragment that stays where it is during the move.
    obstacle_pose : numpy.ndarray, shape (4, 4)
        Where the obstacle is: identity if still fractured, its plan if already reduced.

    Returns
    -------
    moving_in_obstacle, obstacle_in_moving : numpy.ndarray, shape (len(path), M)
        Depth of each sample point inside the other fragment, per pose.
    """
    obstacle_inverse = np.linalg.inv(obstacle_pose)
    moving_in_obstacle = np.array([penetration_depths(apply_transform(obstacle_inverse @ pose, moving.sample_points), obstacle)
                                   for pose in path])
    obstacle_in_moving = np.array([penetration_depths(apply_transform(np.linalg.inv(pose) @ obstacle_pose, obstacle.sample_points), moving)
                                   for pose in path])
    return moving_in_obstacle, obstacle_in_moving


def collides(profiles, tolerance_mm, min_points):
    """Decide from the depth profiles whether the move collides.

    Parameters
    ----------
    profiles : tuple of numpy.ndarray
        Output of :func:`depth_profiles`.
    tolerance_mm : float
        Depth a point must exceed to count as inside.
    min_points : int
        Extra points inside, beyond the start and end of the move, that make a collision.

    Returns
    -------
    bool
        True if, in either direction, some pose along the way has at least
        ``min_points`` more points inside than the start or the end.
    """
    for depths in profiles:
        counts = (depths > tolerance_mm).sum(axis=1)
        if counts[1:-1].max() >= max(counts[0], counts[-1]) + min_points:
            return True
    return False
