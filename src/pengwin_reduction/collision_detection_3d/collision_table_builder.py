"""The collision table of a 3D case: which move collides with which fragment, in which state.

The order search only needs this table: ``table[p, r]`` is ``(collides while r is
still fractured, collides once r is reduced)`` for a moving fragment ``p`` and every
other fragment ``r``.
"""

import numpy as np

from .move_collision_checker import collides, depth_profiles
from .path_interpolator import straight_path


def build_collision_tables(fragments, plan, moving, tolerances_mm, min_points=3, steps=20):
    """Build one collision table per tolerance, measuring the depths only once.

    Parameters
    ----------
    fragments : dict of str to PreparedFragment
        All fragments of the case, in their fractured position.
    plan : dict of str to numpy.ndarray
        Fragment id to fractured-to-reduced transform, ``(4, 4)``.
    moving : list of str
        Fragments that are moved back.
    tolerances_mm : iterable of float
        Allowed extra penetration depths, e.g. ``[1, 2, 3]``.
    min_points : int, optional
        Extra points inside that make a collision.
    steps : int, optional
        Intervals per straight-line move.

    Returns
    -------
    dict of float to dict
        Tolerance to collision table (see the module docstring).
    """
    tables = {tolerance: {} for tolerance in tolerances_mm}
    for p in moving:
        path = straight_path(plan[p], fragments[p].sample_points.mean(0), steps)
        for r in fragments:
            if r == p:
                continue
            # r is either still fractured or, if it moves itself, possibly already reduced.
            obstacle_poses = [np.eye(4)] + ([plan[r]] if r in moving else [])
            profiles = [depth_profiles(fragments[p], path, fragments[r], pose) for pose in obstacle_poses]
            for tolerance in tables:
                flags = [collides(profile, tolerance, min_points) for profile in profiles]
                tables[tolerance][p, r] = (flags[0], flags[-1])
    return tables
