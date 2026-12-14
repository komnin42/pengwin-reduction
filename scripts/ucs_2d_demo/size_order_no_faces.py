"""Baselines without faces: largest first and smallest first, with exactly the search's ICP and information.

Order: all moving pieces sorted by area (largest or smallest first); the rule is not told which pieces touch.
Placement: notebook 06's own ``chosen_runs`` (ICP of the piece's whole broken edge onto the open edge of the placed
pieces, starts every 10 mm), scored with the same ``replay`` as UCS and greedy. So the only difference from the
search is how the next piece is chosen.

Runs on the puzzles saved by pelvis_holes_ai_vs_rule.py, reusing their ICP cache, and writes rows_no_faces.jsonl.
Usage: PYTHONPATH=src .venv/bin/python scripts/ucs_2d_demo/size_order_no_faces.py results/pelvis_anatomical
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
sys.path.insert(0, str(Path(__file__).parent))

from shapely.geometry import Polygon

import pengwin_reduction.ucs_2d.ucs_2d as U
from pelvis_holes_ai_vs_rule import replay


def run(path):
    d = pickle.load(open(path, "rb"))
    pz = U.Puzzle(d["fragments"], d["plan"], w_collision=5.0)
    pz.cache.update(d["cache"])
    moving = [k for k in pz.fragments if k != pz.anchor]
    area = {k: Polygon(pz.fragments[k]).area for k in moving}
    by_size = sorted(moving, key=area.get, reverse=True)
    out = {"largest_first": replay(pz, [pz.name[k] for k in by_size]),
           "smallest_first": replay(pz, [pz.name[k] for k in reversed(by_size)])}
    return d["row"]["i"], out


def main():
    out = Path(sys.argv[1])
    paths = sorted((out / "puzzles").glob("puzzle_*.pkl"))
    with Pool(8) as pool:
        results = dict(pool.map(run, paths))
    rows = [json.loads(line) for line in (out / "rows_with_faces_spacing3.jsonl").read_text().splitlines()]
    for row in rows:
        row.update(results[row["i"]])
    (out / "rows_no_faces.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    for row in sorted(rows, key=lambda r: r["i"]):
        print(f"#{row['i']}: " + " | ".join(
            f"{m} {row[m]['order']} {row[m]['total']:.2f} {row[m]['mm']:.1f}mm{' COLLIDES' if row[m]['collides'] else ''}"
            for m in ("ucs", "largest_first", "smallest_first")), flush=True)


if __name__ == "__main__":
    main()
