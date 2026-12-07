"""Which fragments actually move under a reduction plan?

A fragment counts as moving if it rotates more than 1 degree or its points move
more than 1 mm on average: the rule behind the proposal's case counts. Clinical
plans contain tiny non-identity transforms for fragments that do not really move.
"""

import math

import numpy as np

from .point_transformer import apply_transform

MIN_MOVEMENT_MM = 1.0
MIN_ROTATION_DEG = 1.0


def mean_movement(transform, points):
    """Mean distance the points travel under a transform (mm)."""
    return float(np.linalg.norm(apply_transform(transform, points) - points, axis=1).mean())


def rotation_angle_deg(transform):
    """Size of the rotation of a 2D or 3D homogeneous transform, in degrees."""
    rotation = transform[:-1, :-1]
    if len(rotation) == 2:
        return abs(math.degrees(math.atan2(rotation[1, 0], rotation[0, 0])))
    return math.degrees(math.acos(np.clip((np.trace(rotation) - 1) / 2, -1, 1)))


def moving_fragments(points, plan):
    """List the fragments that move.

    Parameters
    ----------
    points : dict of str to numpy.ndarray
        Fragment id to its points (3D sample points or a 2D outline), shape ``(N, d)``.
    plan : dict of str to numpy.ndarray
        Fragment id to fractured-to-reduced transform, shape ``(d + 1, d + 1)``.

    Returns
    -------
    list of str
        Ids of moving fragments, in the order of ``points``.
    """
    return [k for k, p in points.items()
            if mean_movement(plan[k], p) > MIN_MOVEMENT_MM or rotation_angle_deg(plan[k]) > MIN_ROTATION_DEG]
