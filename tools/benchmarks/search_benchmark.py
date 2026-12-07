"""Compare the order search with brute force and simple strategies, with known final positions.

    python tools/benchmarks/search_benchmark.py <cases> [--n 30] [--with-astar]

``<cases>`` is a 2D puzzle run or a folder of 3D cases (simulated output of
the 3D generator, or the clinical ``mesh`` folder). Collisions: more than
1 mm^2 of extra overlap in 2D, more than 2 mm of extra penetration depth in
3D (the same rule as ``order_matters.py``), along straight-line moves.
"""

import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from shapely.geometry import Polygon

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cases import find_cases
from order_matters import Frag, depths, straight_path
from pengwin_reduction.astar import astar
from pengwin_reduction.point_geometry.point_transformer import apply_transform
from pengwin_reduction.case_data_assembly.mesh_reader import load_obj
from pengwin_reduction.case_data_assembly.plan_reader import load_plan
from pengwin_reduction.puzzle2d.utils.collision import collision_table
from pengwin_reduction.puzzle2d.utils.io import load_puzzle
from pengwin_reduction.search import follow, greedy, n_feasible, ucs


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
    cost = {k: float(np.linalg.norm(apply_transform(plan[k], f) - f, axis=1).mean()) for k, f in fragments.items()}
    return dict(moving=moving, fixed=[k for k in fragments if k not in moving], table=table, ids=list(fragments),
                cost=cost, size={k: Polygon(f).area for k, f in fragments.items()})


def mesh_table(case, tol=2.0, min_points=3, steps=20):
    """Build the collision table of a 3D case, as ``order_matters.py`` does for one tolerance.

    Parameters
    ----------
    case : pathlib.Path
        Case folder with the OBJ and ``plan_pl_gt.json``.
    tol : float, optional
        Allowed extra penetration depth in mm.
    min_points : int, optional
        Points that must go deeper than ``tol`` for a collision.
    steps : int, optional
        Intervals per straight path.

    Returns
    -------
    dict
        ``moving``, ``fixed``, ``table``, ``ids``, ``cost`` (mean travel of a
        fragment's points, mm) and ``size`` (vertex count).
    """
    fr = {k: Frag(k, V, F) for k, (V, F) in load_obj(case / "peripelvic-fracture-fragments.obj").items()}
    gt = load_plan(case / "plan_pl_gt.json")
    gt = {k: gt.get(k, np.eye(4)) for k in fr}
    cost = {k: float(np.linalg.norm(apply_transform(gt[k], f.pts) - f.pts, axis=1).mean()) for k, f in fr.items()}
    angle = {k: math.degrees(math.acos(np.clip((np.trace(gt[k][:3, :3]) - 1) / 2, -1, 1))) for k in fr}
    moving = [k for k in fr if cost[k] > 1 or angle[k] > 1]
    table = {}
    for p in moving:
        path = straight_path(gt[p], fr[p].pts.mean(0), steps)
        for r in fr:
            if r == p:
                continue
            flags = []
            for Xr in [np.eye(4)] + ([gt[r]] if r in moving else []):
                inv = np.linalg.inv(Xr)
                p_in_r = np.array([depths(apply_transform(inv @ T, fr[p].pts), fr[r]) for T in path])
                r_in_p = np.array([depths(apply_transform(np.linalg.inv(T) @ Xr, fr[r].pts), fr[p]) for T in path])
                hit = False
                for D in (p_in_r, r_in_p):
                    counts = (D > tol).sum(axis=1)
                    hit = hit or bool(counts[1:-1].max() >= max(counts[0], counts[-1]) + min_points)
                flags.append(hit)
            table[p, r] = (flags[0], flags[-1])
    return dict(moving=moving, fixed=[k for k in fr if k not in moving], table=table, ids=list(fr),
                cost=cost, size={k: f.size for k, f in fr.items()})


def main(argv=None):
    """Run the benchmark and print a summary.

    Parameters
    ----------
    argv : list of str, optional
        Command-line arguments; defaults to ``sys.argv[1:]``.

    Returns
    -------
    dict
        Number of cases solved by each method, and how many have an order.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cases", type=Path, help="2D puzzle run or folder of 3D cases")
    parser.add_argument("--n", type=int, default=30, help="number of cases")
    parser.add_argument("--with-astar", action="store_true",
                        help="also compare A* and uniform-cost search on the same collision tables")
    parser.add_argument("--brute-force-max", type=int, default=8,
                        help="skip brute force above this many moving fragments")
    args = parser.parse_args(argv)

    start = time.time()
    folders = find_cases(args.cases)[: args.n]
    cases = [puzzle_table(c) if (c / "fragments.npz").exists() else mesh_table(c) for c in folders]
    cases = [c for c in cases if c["moving"]]
    built = time.time() - start
    solved = dict(search=0, largest_first=0, smallest_first=0, greedy=0, exists=0, order_matters=0, random=0.0)
    expanded, orders = [], []
    if args.with_astar:
        solved["astar"] = 0
        astar_expanded = []
    for c in cases:
        args_ = (c["moving"], c["fixed"], c["table"], c["ids"])
        order, n_expanded = ucs(*args_, c["cost"])
        expanded.append(n_expanded)
        orders.append(math.factorial(len(c["moving"])))
        solved["search"] += order is not None
        if args.with_astar:
            astar_order, astar_states = astar(*args_, c["cost"])
            solved["astar"] += astar_order is not None
            astar_expanded.append(astar_states)
        solved["largest_first"] += follow(sorted(c["moving"], key=c["size"].get, reverse=True), *args_[1:])
        solved["smallest_first"] += follow(sorted(c["moving"], key=c["size"].get), *args_[1:])
        solved["greedy"] += greedy(*args_, c["cost"])
        if len(c["moving"]) <= args.brute_force_max:
            feasible, total = n_feasible(*args_)
            solved["exists"] += feasible > 0
            solved["order_matters"] += feasible < total
            solved["random"] += feasible / total
    n = len(cases)
    print(f"{n} cases, moving fragments median {int(np.median([len(c['moving']) for c in cases]))} "
          f"(max {max(len(c['moving']) for c in cases)}); collision tables {built:.0f} s")
    print(f"order matters in {solved['order_matters']}; a collision-free order exists in {solved['exists']} "
          f"(brute force, up to {args.brute_force_max} moving fragments)")
    print(f"found an order: search {solved['search']}, largest first {solved['largest_first']}, "
          f"smallest first {solved['smallest_first']}, greedy {solved['greedy']}, "
          f"random {solved['random']:.1f} expected")
    print(f"search effort: median {int(np.median(expanded))} states vs {int(np.median(orders))} orders "
          f"(max {max(expanded)} vs {max(orders)})")
    if args.with_astar:
        solved["ucs_expanded"] = sum(expanded)
        solved["astar_expanded"] = sum(astar_expanded)
        print(f"cases solved: A* {solved['astar']}/{n}, UCS {solved['search']}/{n}")
        print(f"states popped (total): A* {solved['astar_expanded']}, UCS {solved['ucs_expanded']}")
    return solved


if __name__ == "__main__":
    main()
