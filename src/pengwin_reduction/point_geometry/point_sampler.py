"""Thin out dense point sets to one point per grid cube."""

import numpy as np


def voxel_sample(points, spacing_mm):
    """Keep one point per cube of a grid, to thin out dense vertices.

    A fragment has many thousand vertices; checking every one is slow and not
    needed, so collision and overlap checks use one point per cube.

    Parameters
    ----------
    points : numpy.ndarray, shape (N, d)
        Points to thin out.
    spacing_mm : float
        Edge length of the grid cubes.

    Returns
    -------
    numpy.ndarray, shape (M, d)
        The first point of every occupied cube, in their original order.
    """
    # Which cube each point falls into (cube number along every axis).
    keys = np.floor(points / spacing_mm).astype(np.int64)
    # Keep the first point of every cube.
    _, index = np.unique(keys, axis=0, return_index=True)
    return points[np.sort(index)]
