"""Poses along a straight-line reduction move of a 2D fragment."""

import numpy as np

from ..point_geometry.point_transformer import apply_transform
from ..point_geometry.rigid_transform_builder import rigid_transform, rotation_angle


def straight_path(transform, center, steps=20):
    """Interpolate a move: the center travels in a straight line while the fragment turns evenly.

    Parameters
    ----------
    transform : numpy.ndarray, shape (3, 3)
        Final pose of the move (fractured to reduced).
    center : numpy.ndarray, shape (2,)
        Point that travels in a straight line, usually the fragment's centre.
    steps : int, optional
        Number of intervals; the path has ``steps + 1`` poses.

    Returns
    -------
    list of numpy.ndarray
        Poses from the identity to ``transform``, each of shape ``(3, 3)``.
    """
    angle = rotation_angle(transform)
    shift = apply_transform(transform, center[None])[0] - center
    return [rigid_transform(s * angle, s * shift, center) for s in np.linspace(0.0, 1.0, steps + 1)]
