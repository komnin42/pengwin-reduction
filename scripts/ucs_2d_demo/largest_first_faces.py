"""Baselines: largest first and smallest first, with ICP told exactly which fracture faces belong together.

Next piece: the largest (or smallest) remaining piece that touches a placed piece (otherwise it has nothing to align to).
ICP: notebook 06's multi-start trimmed ICP (same starts, same iterations, same refinement), but
  source = only the new piece's faces toward placed pieces,
  target = only the placed pieces' faces toward the new piece (at their placed poses).
Then the same cost as notebook 06 (fit + 5 x collision, ``cost_of``) and the same mm error.

Runs on the puzzles saved by pelvis_holes_ai_vs_rule.py and adds "largest_first_faces" and "smallest_first_faces"
entries to each row.
Usage: PYTHONPATH=src .venv/bin/python scripts/ucs_2d_demo/largest_first_faces.py results/pelvis_holes_small [spacing_mm]
"""

import json
import os
import pickle
import sys
import types
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.modules.setdefault("pandas", types.ModuleType("pandas"))   # only all_orders() needs pandas, and it is not called

import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import Polygon

import pengwin_reduction.ucs_2d.ucs_2d as U
from pengwin_reduction.case_generation_2d.fracture_face_builder import contact_labels
from pengwin_reduction.point_geometry.point_transformer import apply_transform
from pengwin_reduction.point_geometry.rigid_transform_builder import rigid_transform

COLLIDES = 0.10
SPACING = 10.0       # mm between ICP start points (notebook 06 uses 10); second argument overrides it


def face_icp(pz, labels, k, placed, spacing=None, refine=20):
    """candidates() from ucs_2d.py with the source/target restricted to the matching face pairs."""
    source = pz.fragments[k][np.isin(labels[k], [int(j) for j in placed])]
    target = U.resample(np.vstack([apply_transform(T, pz.fragments[j][labels[j] == int(k)])
                                   for j, T in placed.items() if np.any(labels[j] == int(k))]))
    spacing = SPACING if spacing is None else spacing
    tree = cKDTree(target)
    quick = []
    for s in U.spread(source, spacing):
        for t in U.spread(target, spacing):
            for angle in range(0, 360, 30):
                poses = U.icp_trimmed(source, target, rigid_transform(angle, t - s, s), iterations=15, tree=tree)
                quick.append((np.minimum(tree.query(apply_transform(poses[-1], source))[0], U.M).mean(), poses))
    quick.sort(key=lambda q: q[0])
    runs = []
    for _, first in quick[:refine]:
        poses = first + U.icp_trimmed(source, target, first[-1], far=2.0, tree=tree)[1:]
        cost, fit, collision = U.cost_of(pz, k, poses[-1], placed)
        mm, _ = U.placement_error(pz, k, poses[-1])
        runs.append(dict(pose=poses[-1], cost=cost, fit=fit, collision=collision, mm=mm))
    return min(runs, key=lambda r: r["cost"])


def run(path):
    d = pickle.load(open(path, "rb"))
    return d["row"]["i"], {f"{name}_faces": run_rule(d, sign) for name, sign in (("largest_first", -1),
                                                                                 ("smallest_first", 1))}


def run_rule(d, sign):
    """sign -1: largest first; +1: smallest first."""
    pz = U.Puzzle(d["fragments"], d["plan"], w_collision=5.0)
    labels = contact_labels(d["fragments"], d["plan"])
    area = {k: Polygon(pz.fragments[k]).area for k in pz.fragments}
    placed, order, total, worst, mm = {pz.anchor: np.eye(3)}, [], 0.0, 0.0, []
    while len(placed) < len(pz.fragments):
        touching = [k for k in pz.fragments if k not in placed and np.isin(labels[k], [int(j) for j in placed]).any()]
        k = min(touching, key=lambda j: sign * area[j])
        r = face_icp(pz, labels, k, placed)
        order.append(pz.name[k])
        total += r["cost"]
        worst = max(worst, r["collision"])
        mm.append(r["mm"])
        placed[k] = r["pose"]
    return dict(order="".join(order), total=float(total), worst_collision=float(worst),
                               mm=float(np.mean(mm)), collides=bool(worst >= COLLIDES))


def main():
    global SPACING
    out = Path(sys.argv[1])
    if len(sys.argv) > 2:
        SPACING = float(sys.argv[2])
    suffix = "" if SPACING == 10.0 else f"_spacing{SPACING:g}"
    paths = sorted((out / "puzzles").glob("puzzle_*.pkl"))
    with Pool(6) as pool:
        results = dict(pool.map(run, paths))
    rows = [json.loads(line) for line in (out / "rows.jsonl").read_text().splitlines()]
    for row in rows:
        row.update(results[row["i"]])
    (out / f"rows_with_faces{suffix}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    for row in sorted(rows, key=lambda r: r["i"]):
        print(f"#{row['i']}: " + " | ".join(
            f"{m} {row[m]['order']} {row[m]['total']:.2f} {row[m]['mm']:.1f}mm{' COLLIDES' if row[m]['collides'] else ''}"
            for m in ("ucs", "greedy", "largest_first_faces", "smallest_first_faces")))


if __name__ == "__main__":
    main()
