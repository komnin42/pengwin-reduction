"""Poses along a straight-line reduction move of a 3D fragment."""

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def straight_path(transform, center, steps):
    """Interpolate a move: the center travels in a straight line while the fragment turns evenly.

    Parameters
    ----------
    transform : numpy.ndarray, shape (4, 4)
        Final pose of the move (fractured to reduced).
    center : numpy.ndarray, shape (3,)
        Point that travels in a straight line, usually the fragment's centre.
    steps : int
        Number of intervals; the path has ``steps + 1`` poses.

    Returns
    -------
    list of numpy.ndarray
        Poses from the identity to ``transform``, each of shape ``(4, 4)``.
    """
    end_rotation = transform[:3, :3]
    end_center = end_rotation @ center + transform[:3, 3]
    turn = Slerp([0, 1], Rotation.from_matrix([np.eye(3), end_rotation]))
    poses = []
    for t in np.linspace(0, 1, steps + 1):
        rotation = turn([t]).as_matrix()[0]
        position = (1 - t) * center + t * end_center
        pose = np.eye(4)
        pose[:3, :3] = rotation
        pose[:3, 3] = position - rotation @ center
        poses.append(pose)
    return poses
