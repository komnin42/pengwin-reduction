"""Which reduction orders of a 2D puzzle are collision-free.

Mirrors ``tools/clinic_dataset_analysis/order_matters.py``: each moving
fragment travels along a straight path from its fractured to its intact pose,
and an order is feasible if no move overlaps another fragment in that
fragment's state at that moment (still fractured, or already reduced).
"""

from itertools import permutations
from math import factorial

import numpy as np
from shapely.geometry import Polygon

from .transforms import apply_transform, rigid_transform, rotation_angle


def straight_path(transform, center, steps=20):
    """Interpolate a rigid move linearly in angle and in the position of a center.

    Parameters
    ----------
    transform : numpy.ndarray, shape (3, 3)
        Final transform of the move.
    center : numpy.ndarray, shape (2,)
        Point that moves along a straight line.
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


def collides(outline, path, obstacle, tol=1.0):
    """Check whether a moving outline overlaps an obstacle along a path.

    Overlap already present at the start or end of the path is allowed.

    Parameters
    ----------
    outline : numpy.ndarray, shape (N, 2)
        Outline of the moving fragment before the move.
    path : list of numpy.ndarray
        Poses of the move, each of shape ``(3, 3)``.
    obstacle : shapely.geometry.Polygon
        Fragment that stays in place during the move.
    tol : float, optional
        Overlap area in square millimetres tolerated beyond the start and end
        overlap.

    Returns
    -------
    bool
        True if the move collides with the obstacle.
    """
    areas = [Polygon(apply_transform(T, outline)).intersection(obstacle).area for T in path]
    return max(areas[1:-1]) > max(areas[0], areas[-1]) + tol


def collision_table(fragments, plan, steps=20, tol=1.0):
    """Test every move against every other fragment in both of its states.

    Parameters
    ----------
    fragments : dict of str to numpy.ndarray
        Fragment id to outline in the fractured pose, shape ``(N_i, 2)``.
    plan : dict of str to numpy.ndarray
        Fragment id to fractured-to-intact transform, shape ``(3, 3)``.
    steps : int, optional
        Number of intervals per path.
    tol : float, optional
        Tolerated overlap area in square millimetres.

    Returns
    -------
    moving : list of str
        Ids of fragments whose transform is not the identity.
    table : dict of tuple to tuple of bool
        ``table[p, r]`` is ``(collides while r is fractured, collides once r
        is reduced)`` for moving ``p`` and every other fragment ``r``.
    """
    moving = [k for k in fragments if not np.allclose(plan[k], np.eye(3))]
    table = {}
    for p in moving:
        path = straight_path(plan[p], fragments[p].mean(axis=0), steps)
        for r in fragments:
            if r != p:
                states = [Polygon(fragments[r]), Polygon(apply_transform(plan[r], fragments[r]))]
                table[p, r] = tuple(collides(fragments[p], path, s, tol) for s in states)
    return moving, table


def first_block(order, table, fragment_ids):
    """Find the first move of an order that collides.

    Parameters
    ----------
    order : sequence of str
        Moving fragment ids in reduction order.
    table : dict of tuple to tuple of bool
        Output of :func:`collision_table`.
    fragment_ids : iterable of str
        All fragment ids.

    Returns
    -------
    tuple of str or None
        ``(blocked fragment, blocking fragment)``, or None if the order is
        feasible.
    """
    done = set()
    for p in order:
        for r in fragment_ids:
            if r != p and table[p, r][int(r in done)]:
                return p, r
        done.add(p)
    return None


def order_report(fragments, plan, steps=20, tol=1.0):
    """Summarise which reduction orders of a puzzle are feasible.

    Parameters
    ----------
    fragments : dict of str to numpy.ndarray
        Fragment id to outline in the fractured pose, shape ``(N_i, 2)``.
    plan : dict of str to numpy.ndarray
        Fragment id to fractured-to-intact transform, shape ``(3, 3)``.
    steps : int, optional
        Number of intervals per path.
    tol : float, optional
        Tolerated overlap area in square millimetres.

    Returns
    -------
    dict
        Number of moving fragments, orders and feasible orders, whether
        largest-first and smallest-first are feasible.
    """
    moving, table = collision_table(fragments, plan, steps, tol)
    n_feasible = sum(first_block(o, table, fragments) is None for o in permutations(moving))
    by_size = sorted(moving, key=lambda k: Polygon(fragments[k]).area)
    return {
        "n_moving": len(moving),
        "n_orders": factorial(len(moving)),
        "n_feasible": n_feasible,
        "largest_first_ok": first_block(by_size[::-1], table, fragments) is None,
        "smallest_first_ok": first_block(by_size, table, fragments) is None,
    }
