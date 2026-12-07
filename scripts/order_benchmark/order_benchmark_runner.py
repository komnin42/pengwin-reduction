"""Compare the order search with brute force and simple strategies, with known final positions.

    python scripts/order_benchmark/order_benchmark_runner.py <cases> [--n 30] [--with-astar] [--tol 1 2 3]

``<cases>`` is a 2D puzzle run or a folder of 3D cases (simulated output of
the 3D generator, or the clinical ``mesh`` folder). Collisions: more than
1 mm^2 of extra overlap in 2D, more than ``--tol`` mm (2 by default) of extra
penetration depth in 3D (``collision_detection_2d`` / ``collision_detection_3d``),
along straight-line moves. Several 3D tolerances are compared in one run, since the
depths are measured only once.
"""

import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from shapely.geometry import Polygon

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from pengwin_reduction.case_data_assembly.case_loader import find_cases
from pengwin_reduction.case_data_assembly.mesh_reader import load_obj
from pengwin_reduction.case_data_assembly.plan_reader import load_plan
from pengwin_reduction.collision_detection_2d.collision_table_builder import collision_table
from pengwin_reduction.collision_detection_3d.collision_table_builder import build_collision_tables
from pengwin_reduction.collision_detection_3d.penetration_depth_estimator import PreparedFragment
from pengwin_reduction.point_geometry.moving_fragment_checker import mean_movement, moving_fragments
from pengwin_reduction.case_data_assembly.puzzle_reader import load_puzzle
from pengwin_reduction.reduction_order_search.astar_order_searcher import astar
from pengwin_reduction.reduction_order_search.baseline_orderer import greedy, size_order
from pengwin_reduction.reduction_order_search.order_checker import follow, n_feasible
from pengwin_reduction.reduction_order_search.order_searcher import ucs


def puzzle_table(case):
    """Build the collision table of a 2D puzzle.

    Parameters
    ----------
    case : pathlib.Path
        Puzzle folder.

    Returns
    -------
    dict
        ``moving``, ``fixed``, ``table``, ``ids``, ``cost`` (mean travel of a
        fragment's points, mm) and ``size`` (area).
    """
    fragments, plan, _ = load_puzzle(case)
    moving, table = collision_table(fragments, plan)
    cost = {k: mean_movement(plan[k], f) for k, f in fragments.items()}
    return dict(moving=moving, fixed=[k for k in fragments if k not in moving], table=table, ids=list(fragments),
                cost=cost, size={k: Polygon(f).area for k, f in fragments.items()})


def mesh_tables(case, tolerances, min_points=3, steps=20):
    """Build the collision tables of a 3D case, one per tolerance.

    Parameters
    ----------
    case : pathlib.Path
        Case folder with the OBJ and ``plan_pl_gt.json``.
    tolerances : list of float
        Allowed extra penetration depths in mm.
    min_points : int, optional
        Points that must go deeper than the tolerance for a collision.
    steps : int, optional
        Intervals per straight path.

    Returns
    -------
    dict of float to dict
        Tolerance to ``moving``, ``fixed``, ``table``, ``ids``, ``cost`` (mean
        travel of a fragment's points, mm) and ``size`` (vertex count).
    """
    fr = {k: PreparedFragment(k, V, F) for k, (V, F) in load_obj(case / "peripelvic-fracture-fragments.obj").items()}
    gt = load_plan(case / "plan_pl_gt.json")
    gt = {k: gt.get(k, np.eye(4)) for k in fr}
    points = {k: f.sample_points for k, f in fr.items()}
    moving = moving_fragments(points, gt)
    tables = build_collision_tables(fr, gt, moving, tolerances, min_points, steps)
    common = dict(moving=moving, fixed=[k for k in fr if k not in moving], ids=list(fr),
                  cost={k: mean_movement(gt[k], p) for k, p in points.items()}, size={k: f.size for k, f in fr.items()})
    return {tol: dict(common, table=tables[tol]) for tol in tolerances}


def evaluate(cases, built, with_astar, brute_force_max):
    """Run every method on the collision tables of a set of cases and print a summary.

    Parameters
    ----------
    cases : list of dict
        Output of :func:`puzzle_table` or one tolerance of :func:`mesh_tables`, per case.
    built : float
        Seconds spent building the tables, for the summary.
    with_astar : bool
        Also run A* and compare it with uniform-cost search.
    brute_force_max : int
        Skip brute force above this many moving fragments.

    Returns
    -------
    dict
        Number of cases solved by each method, and how many have an order.
    """
    if not cases:
        raise ValueError("no cases with moving fragments to benchmark (wrong folder?)")
    solved = dict(search=0, largest_first=0, smallest_first=0, greedy=0, exists=0, order_matters=0, random=0.0)
    expanded, orders = [], []
    if with_astar:
        solved["astar"] = 0
        astar_expanded = []
    for c in cases:
        args_ = (c["moving"], c["fixed"], c["table"], c["ids"])
        order, n_expanded = ucs(*args_, c["cost"])
        expanded.append(n_expanded)
        orders.append(math.factorial(len(c["moving"])))
        solved["search"] += order is not None
        if with_astar:
            astar_order, astar_states = astar(*args_, c["cost"])
            solved["astar"] += astar_order is not None
            astar_expanded.append(astar_states)
        solved["largest_first"] += follow(size_order(c["moving"], c["size"]), *args_[1:])
        solved["smallest_first"] += follow(size_order(c["moving"], c["size"], largest_first=False), *args_[1:])
        solved["greedy"] += greedy(*args_, c["cost"])
        if len(c["moving"]) <= brute_force_max:
            feasible, total = n_feasible(*args_)
            solved["exists"] += feasible > 0
            solved["order_matters"] += feasible < total
            solved["random"] += feasible / total
    n = len(cases)
    print(f"{n} cases, moving fragments median {int(np.median([len(c['moving']) for c in cases]))} "
          f"(max {max(len(c['moving']) for c in cases)}); collision tables {built:.0f} s")
    print(f"order matters in {solved['order_matters']}; a collision-free order exists in {solved['exists']} "
          f"(brute force, up to {brute_force_max} moving fragments)")
    print(f"found an order: search {solved['search']}, largest first {solved['largest_first']}, "
          f"smallest first {solved['smallest_first']}, greedy {solved['greedy']}, "
          f"random {solved['random']:.1f} expected")
    print(f"search effort: median {int(np.median(expanded))} states vs {int(np.median(orders))} orders "
          f"(max {max(expanded)} vs {max(orders)})")
    if with_astar:
        solved["ucs_expanded"] = sum(expanded)
        solved["astar_expanded"] = sum(astar_expanded)
        print(f"cases solved: A* {solved['astar']}/{n}, UCS {solved['search']}/{n}")
        print(f"states popped (total): A* {solved['astar_expanded']}, UCS {solved['ucs_expanded']}")
    return solved


def main(argv=None):
    """Run the benchmark and print a summary.

    Parameters
    ----------
    argv : list of str, optional
        Command-line arguments; defaults to ``sys.argv[1:]``.

    Returns
    -------
    dict
        Number of cases solved by each method, and how many have an order;
        with several ``--tol`` values on 3D cases, one such dict per tolerance.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cases", type=Path, help="2D puzzle run or folder of 3D cases")
    parser.add_argument("--n", type=int, default=30, help="number of cases")
    parser.add_argument("--with-astar", action="store_true",
                        help="also compare A* and uniform-cost search on the same collision tables")
    parser.add_argument("--brute-force-max", type=int, default=8,
                        help="skip brute force above this many moving fragments")
    parser.add_argument("--tol", type=float, nargs="+", default=[2.0],
                        help="3D only: allowed extra penetration depths in mm, e.g. --tol 1 2 3")
    args = parser.parse_args(argv)

    start = time.time()
    folders = find_cases(args.cases)[: args.n]
    if any((c / "fragments.npz").exists() for c in folders):
        groups = {None: [puzzle_table(c) for c in folders]}  # 2D puzzles: overlap area, --tol does not apply
    else:
        per_case = [mesh_tables(c, args.tol) for c in folders]
        groups = {tol: [tables[tol] for tables in per_case] for tol in args.tol}
    built = time.time() - start
    results = {}
    for tol, cases in groups.items():
        if len(groups) > 1:
            print(f"== tolerance {tol:g} mm")
        results[tol] = evaluate([c for c in cases if c["moving"]], built, args.with_astar, args.brute_force_max)
    return next(iter(results.values())) if len(results) == 1 else results


if __name__ == "__main__":
    main()
