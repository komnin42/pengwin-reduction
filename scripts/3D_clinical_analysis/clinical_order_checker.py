"""Does the ORDER of fragment reduction matter? Checker on PENGWIN 2026 Task 3 clinical data.

For each case:
  1. Load the fragments in their fractured positions (.obj) and the ground-truth transforms (.json).
  2. Every fragment that moves is pushed along a straight path from its fractured position to its
     ground-truth position (translation interpolated, rotation interpolated about its centre).
  3. For every pair (p, r): does p's move collide with r
        - while r is still in its fractured position (r not yet reduced), and
        - once r is in its ground-truth position (r already reduced)?
     Collision = at least --min-points points of p go deeper than TOL mm inside r, OR at least
     --min-points points of r go deeper than TOL mm inside p, somewhere along the path, beyond what is
     already the case at the start and end of the move (fragments touch slightly in both positions).
  4. Every order of the moving fragments is tested (or a random sample if there are too many).
     An order is feasible if no move collides with the other fragments in their state at that moment.

Usage (needs numpy and scipy):
    python3 clinical_order_checker.py PENGWIN26_task3_clinical_fractures_train/mesh --n 30
    python3 clinical_order_checker.py PENGWIN26_task3_clinical_fractures_train/mesh --cases 002 003 021 --tol 2 3 5

Outputs: a table per case and tolerance, a summary, order_matters.csv, and for each case one example
of a blocked "largest first" order (which fragment gets blocked by which).
"""
import argparse, csv, itertools, json, math, os, sys, time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from pengwin_reduction.case_data_assembly.mesh_reader import load_obj  # noqa: E402
from pengwin_reduction.case_data_assembly.plan_reader import load_plan  # noqa: E402
from pengwin_reduction.collision_detection_3d.collision_table_builder import build_collision_tables  # noqa: E402
from pengwin_reduction.collision_detection_3d.penetration_depth_estimator import PreparedFragment  # noqa: E402
from pengwin_reduction.point_geometry.moving_fragment_checker import moving_fragments  # noqa: E402


# ------------------------------------------------------------------ per case
def analyse_case(case_dir, tols, min_points, steps, max_orders):
    # Generated cases have two OBJ files (intact and displaced): use the displaced one.
    objs = sorted(f for f in os.listdir(case_dir) if f.endswith(".obj"))
    obj = "peripelvic-fracture-fragments.obj" if "peripelvic-fracture-fragments.obj" in objs else objs[0]
    fr = {k: PreparedFragment(k, V, F) for k, (V, F) in load_obj(os.path.join(case_dir, obj)).items()}
    gt = load_plan(os.path.join(case_dir, "plan_pl_gt.json"))
    gt = {k: gt.get(k, np.eye(4)) for k in fr}

    moving = moving_fragments({k: f.sample_points for k, f in fr.items()}, gt)
    coll = build_collision_tables(fr, gt, moving, tols, min_points, steps)

    size = lambda p: fr[p].size
    rows = []
    for t in tols:
        c = coll[t]

        def first_block(order):
            done = set()
            for p in order:
                for r in fr:
                    if r != p and c[(p, r)][1 if r in done else 0]:
                        return p, r, ("reduced" if r in done else "not yet reduced")
                done.add(p)
            return None

        n = len(moving)
        total = math.factorial(n)
        if total <= max_orders:
            orders = itertools.permutations(moving)
        else:
            rng = np.random.default_rng(0)
            orders = (tuple(rng.permutation(moving)) for _ in range(max_orders)); total = max_orders
        feasible = sum(first_block(o) is None for o in orders)
        largest = sorted(moving, key=size, reverse=True)
        smallest = sorted(moving, key=size)
        blk = first_block(largest)
        rows.append(dict(
            case=os.path.basename(os.path.normpath(case_dir)), tol_mm=t, n_fragments=len(fr), n_moving=n,
            colliding_pairs=sum(1 for v in c.values() if any(v)),
            order_dependent_pairs=sum(1 for (p, r), v in c.items() if r in moving and v[0] != v[1]),
            orders_checked=total, feasible_orders=feasible, feasible_share=round(feasible / total, 3),
            largest_first_ok=blk is None, smallest_first_ok=first_block(smallest) is None,
            largest_first_blocked=("" if blk is None else f"{blk[0]} blocked by {blk[1]} ({blk[2]})"),
        ))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mesh_root", help="…/PENGWIN26_task3_clinical_fractures_train/mesh")
    ap.add_argument("--n", type=int, default=20, help="number of cases (first N with >= 3 moving fragments)")
    ap.add_argument("--cases", nargs="*", help="explicit case ids instead of --n")
    ap.add_argument("--tol", type=float, nargs="+", default=[2.0, 3.0, 5.0], help="collision depths in mm")
    ap.add_argument("--min-points", type=int, default=3, help="points that must go deeper than tol")
    ap.add_argument("--steps", type=int, default=20, help="points along each path")
    ap.add_argument("--max-orders", type=int, default=50000)
    ap.add_argument("--out", default="order_matters.csv")
    a = ap.parse_args()

    if a.cases:
        cases = a.cases
    else:
        cases = []
        for cid in sorted(os.listdir(a.mesh_root)):
            p = os.path.join(a.mesh_root, cid, "plan_pl_gt.json")
            if not os.path.exists(p):
                continue
            n_mov = sum(1 for T in load_plan(p).values() if not np.allclose(T, np.eye(4), atol=1e-3))
            if n_mov >= 3:
                cases.append(cid)
            if len(cases) == a.n:
                break

    rows, t0 = [], time.time()
    print(f"{'case':>5} {'tol':>4} {'frag':>4} {'mov':>3} {'pairs':>5} {'order-dep':>9} {'feasible orders':>20} {'largest1st':>10}  example")
    for i, cid in enumerate(cases, 1):
        for r in analyse_case(os.path.join(a.mesh_root, cid), a.tol, a.min_points, a.steps, a.max_orders):
            rows.append(r)
            print(f"{r['case']:>5} {r['tol_mm']:>4.0f} {r['n_fragments']:>4} {r['n_moving']:>3} {r['colliding_pairs']:>5} "
                  f"{r['order_dependent_pairs']:>9} {r['feasible_orders']:>8}/{r['orders_checked']:<6} ({100*r['feasible_share']:3.0f}%) "
                  f"{str(r['largest_first_ok']):>10}  {r['largest_first_blocked']}", flush=True)
        print(f"   [{i}/{len(cases)} cases, {time.time() - t0:.0f}s]", flush=True)

    print("\n===== summary =====")
    for t in a.tol:
        sel = [r for r in rows if r["tol_mm"] == t]
        sh = np.array([r["feasible_share"] for r in sel])
        print(f"collision = >= {a.min_points} points deeper than {t:g} mm, {len(sel)} cases:")
        print(f"   every order works:        {(sh == 1).sum()}")
        print(f"   order matters:            {((sh > 0) & (sh < 1)).sum()}   (some orders work, some get stuck)")
        print(f"   no straight order works:  {(sh == 0).sum()}")
        print(f"   'largest first' works:    {sum(r['largest_first_ok'] for r in sel)}")
        print(f"   'smallest first' works:   {sum(r['smallest_first_ok'] for r in sel)}")
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
