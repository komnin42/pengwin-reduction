"""Which reduction orders of a 3D case are collision-free (a summary per case and tolerance).

The 3D twin of ``puzzle_order_summarizer``; used by the clinical order check and
by the case preparation (``--order-check``).
"""

import os

import numpy as np

from ..case_data_assembly.mesh_reader import load_obj
from ..case_data_assembly.plan_reader import load_plan
from ..collision_detection_3d.collision_table_builder import build_collision_tables
from ..collision_detection_3d.penetration_depth_estimator import PreparedFragment
from ..point_geometry.moving_fragment_checker import moving_fragments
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
    # Generated cases have two OBJ files (intact and displaced): use the displaced one.
    objs = sorted(f for f in os.listdir(case_dir) if f.endswith(".obj"))
    obj = "peripelvic-fracture-fragments.obj" if "peripelvic-fracture-fragments.obj" in objs else objs[0]
    fr = {k: PreparedFragment(k, V, F) for k, (V, F) in load_obj(os.path.join(case_dir, obj)).items()}
    gt = load_plan(os.path.join(case_dir, "plan_pl_gt.json"))
    gt = {k: gt.get(k, np.eye(4)) for k in fr}

    moving = moving_fragments({k: f.sample_points for k, f in fr.items()}, gt)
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
