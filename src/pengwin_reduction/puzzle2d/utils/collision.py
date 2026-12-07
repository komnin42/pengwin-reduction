"""Which reduction orders of a 2D puzzle are collision-free.

An order is feasible if no move overlaps another fragment in that fragment's
state at that moment (still fractured, or already reduced). The moves themselves
are checked in ``collision_detection_2d``.
"""

from itertools import permutations
from math import factorial

from shapely.geometry import Polygon

# collision_table moved to collision_detection_2d; re-exported for the notebooks.
from ...collision_detection_2d.collision_table_builder import collision_table  # noqa: F401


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
