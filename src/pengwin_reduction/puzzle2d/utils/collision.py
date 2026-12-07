"""Which reduction orders of a 2D puzzle are collision-free.

An order is feasible if no move overlaps another fragment in that fragment's
state at that moment (still fractured, or already reduced). The moves themselves
are checked in ``collision_detection_2d``.
"""

from shapely.geometry import Polygon

# collision_table moved to collision_detection_2d; re-exported for the notebooks.
from ...collision_detection_2d.collision_table_builder import collision_table  # noqa: F401
from ...reduction_order_search.baseline_orderer import size_order
from ...reduction_order_search.order_checker import follow, n_feasible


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
    fixed = [k for k in fragments if k not in moving]
    feasible, total = n_feasible(moving, fixed, table, fragments)
    area = {k: Polygon(f).area for k, f in fragments.items()}
    return {
        "n_moving": len(moving),
        "n_orders": total,
        "n_feasible": feasible,
        "largest_first_ok": follow(size_order(moving, area), fixed, table, fragments),
        "smallest_first_ok": follow(size_order(moving, area, largest_first=False), fixed, table, fragments),
    }
