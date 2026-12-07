"""Rigid transforms as homogeneous matrices acting on row-vector points."""

import numpy as np

from ...point_geometry.point_transformer import apply_transform  # noqa: F401  (imported from here by the puzzle code and notebooks)


def rigid_transform(angle_deg, translation, center=(0.0, 0.0)):
    """Build a 2D rotation about a center followed by a translation.

    Parameters
    ----------
    angle_deg : float
        Positive (counter-clockwise) rotation angle in degrees.
    translation : array_like, shape (2,)
        Translation applied after the rotation.
    center : array_like, shape (2,), optional
        Point the rotation is performed about. Default is the origin.

    Returns
    -------
    numpy.ndarray, shape (3, 3)
        Homogeneous transform mapping ``center`` to ``center + translation after rotation``.
    """
    angle = np.deg2rad(angle_deg)
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    center = np.asarray(center, dtype=float)
    transform = np.eye(3)
    transform[:2, :2] = rotation
    transform[:2, 2] = center - rotation @ center + np.asarray(translation, dtype=float)
    return transform


def rotation_angle(transform):
    """Return the rotation angle of a 2D homogeneous transform.

    Parameters
    ----------
    transform : numpy.ndarray, shape (3, 3)
        Rigid homogeneous transform.

    Returns
    -------
    float
        Counter-clockwise rotation angle in degrees, in ``(-180, 180]``.
    """
    return float(np.degrees(np.arctan2(transform[1, 0], transform[0, 0])))
