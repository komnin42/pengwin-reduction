"""Which reduction orders of a 3D case are collision-free (a summary per case and tolerance).

The 3D twin of ``puzzle_order_summarizer``; used by the clinical order check and
by the case preparation (``--order-check``).
"""

import os

from ..case_data_assembly.case_assembler import assemble_mesh_case
from ..collision_detection_3d.collision_table_builder import build_collision_tables
from .baseline_orderer import size_order
from .order_checker import first_block, follow, n_feasible


def analyse_case(case_dir, tols, min_points, steps, max_orders):
    """Count the collision-free reduction orders of one 3D case, per tolerance.

    Parameters
    ----------
    case_dir : str
        Case folder with the fractured OBJ and ``plan_pl_gt.json``.
    tols : list of float
        Allowed extra penetration depths in mm.
    min_points : int
        Points that must go deeper than the tolerance for a collision.
    steps : int
        Intervals per straight-line move.
    max_orders : int
        With more orders than this, test this many random orders instead.

    Returns
    -------
    list of dict
        One row per tolerance: fragment counts, colliding pairs, feasible orders,
        whether largest / smallest first work, and where largest first gets blocked.
    """
    fr, gt, moving = assemble_mesh_case(case_dir)
    coll = build_collision_tables(fr, gt, moving, tols, min_points, steps)

    fixed = [k for k in fr if k not in moving]
    size = {k: f.size for k, f in fr.items()}
    rows = []
    for t in tols:
        c = coll[t]
        feasible, total = n_feasible(moving, fixed, c, fr, max_orders)
        largest = size_order(moving, size)
        blk = first_block(largest, fixed, c, fr)
        if blk is not None:  # r counts as reduced if it moved back before p
            blk = (*blk, "reduced" if blk[1] in largest[:largest.index(blk[0])] else "not yet reduced")
        rows.append(dict(
            case=os.path.basename(os.path.normpath(case_dir)), tol_mm=t, n_fragments=len(fr), n_moving=len(moving),
            colliding_pairs=sum(1 for v in c.values() if any(v)),
            order_dependent_pairs=sum(1 for (p, r), v in c.items() if r in moving and v[0] != v[1]),
            orders_checked=total, feasible_orders=feasible, feasible_share=round(feasible / total, 3),
            largest_first_ok=blk is None, smallest_first_ok=follow(size_order(moving, size, largest_first=False), fixed, c, fr),
            largest_first_blocked=("" if blk is None else f"{blk[0]} blocked by {blk[1]} ({blk[2]})"),
        ))
    return rows
