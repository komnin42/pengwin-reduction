"""AI vs no AI on pelvis puzzles with holes: notebook 06's UCS and greedy vs fixed orders, all with the same ICP and cost.

Outline: the front-view pelvis WITH its two obturator foramina (pelvis_holes_outline.py; the two holes higher up are
dropped, they are gaps between the separate bone masks). Puzzles: the 2D generator (fracture_cut, protrusion check,
displace_fragments), with one extra rule: a break is kept only if every hole is cut open, so every piece is a simple
outline, which notebook 06's code needs.

Per puzzle, with Puzzle / ucs / run_greedy / chosen_runs from ucs_2d.py unchanged (cost = fit + 5 x collision):
  AI:    UCS, greedy                 (both look at collisions before moving a piece)
  no AI: run separately by largest_first_faces.py: largest / smallest first, told the correct faces
Recorded per method: order, total cost, worst collision of any step, mean mm from the true position.

Usage (from the repository root; resumes where it stopped):
    PYTHONPATH=src .venv/bin/python scripts/ucs_2d_demo/pelvis_holes_ai_vs_rule.py --n 10 --workers 6
    PYTHONPATH=src .venv/bin/python scripts/ucs_2d_demo/pelvis_holes_ai_vs_rule.py --preview 0    # draw puzzle 0 only
"""

import argparse
import json
import os
import pickle
import sys
import time
import types
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.modules.setdefault("pandas", types.ModuleType("pandas"))   # only all_orders() needs pandas, and it is not called

import numpy as np
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient

import pengwin_reduction.ucs_2d.ucs_2d as U
from pengwin_reduction.case_generation_2d.outline_splitter import fracture_cut, protrusion
from pengwin_reduction.case_generation_2d.puzzle_builder import assemble_puzzle, displace_fragments

COLLIDES = 0.10      # a step with at least this share of the piece inside others counts as a collision


SCALE = 1.0          # set from --scale: 0.32 gives the cartoon bone's area


def load_pelvis(path="data/2d_pelvis/pelvis_0002_holes.npz"):
    d = np.load(path)
    holes = [d[k] for k in d.files if k.startswith("hole_") and d[k][:, 1].mean() < -40]   # the obturator foramina
    return Polygon(d["exterior"] * SCALE, [h * SCALE for h in holes]).simplify(0.3)


def split_with_holes(whole, n_fragments, rng, min_fraction=0.08, min_width=6.0, max_protrusion=10.0, attempts=200):
    """split_into_fragments (outline_splitter.py) on a polygon with holes; same checks, same cuts."""
    pieces = [whole]
    while len(pieces) < n_fragments:
        pieces.sort(key=lambda p: p.area)
        target = pieces.pop()
        for _ in range(attempts):
            parts = fracture_cut(target, rng)
            if all(p.geom_type == "Polygon" and p.area >= min_fraction * whole.area
                   and protrusion(p, min_width) <= max_protrusion for p in parts):
                break
        else:
            raise RuntimeError("no valid cut")
        pieces.extend(parts)
    return pieces


BREAKS = "random"    # set from --breaks: "random" (the 2D generator) or "anatomical" (split_anatomical)


def make_puzzle_with_holes(whole, n_fragments, rng, tries=300):
    """Cut until no piece keeps a hole, then displace like make_puzzle."""
    for _ in range(tries):
        try:
            pieces = split_anatomical(whole, rng) if BREAKS == "anatomical" else split_with_holes(whole, n_fragments, rng)
        except RuntimeError:
            continue
        if any(len(p.interiors) for p in pieces):
            continue
        outlines = [U.outline_of(p) for p in pieces]          # counter-clockwise, a point at least every 1 mm
        transforms = displace_fragments(outlines, rng)
        if transforms is not None:
            return assemble_puzzle(outlines, transforms)
    raise RuntimeError("no puzzle with every hole cut open")


# Anatomical breaks (full-size mm, scaled with SCALE): one front-ring line through both foramina, then one roughly
# vertical line on each side of the centre through the upper part -> lower ring, left side, centre, right side.
FRONT_RING_Y, FRONT_RING_TILT = (-82.0, -72.0), 8.0
SIDE_X, SIDE_TILT = ((-50.0, -25.0), (25.0, 50.0)), 12.0


def band_cut(piece, point, angle_deg, rng, roughness=1.0, bend=2.0, spacing=1.0):
    """fracture_cut (outline_splitter.py) with a chosen line: through `point` at `angle_deg`, same bend and bumps."""
    if piece.geom_type != "Polygon":          # an earlier cut fell apart into several bits: redraw the break
        raise RuntimeError("bad anatomical cut")
    angle = np.deg2rad(angle_deg)
    direction = np.array([np.cos(angle), np.sin(angle)])
    normal = np.array([-direction[1], direction[0]])
    coords = np.asarray(piece.exterior.coords)
    offset = float(np.asarray(point) @ normal)
    along = coords @ direction
    margin = 4.0 * (roughness + bend) + 5.0 * spacing
    t = np.arange(along.min() - margin, along.max() + margin, spacing)
    shift = U.smooth_noise(rng, len(t), bend, 20.0, spacing) + U.smooth_noise(rng, len(t), roughness, 5.0, spacing)
    line = np.outer(t, direction) + np.outer(offset + shift, normal)
    far = 2.0 * np.ptp(coords, axis=0).max() * normal
    half_plane = Polygon(np.vstack([line, line[-1] + far, line[0] + far]))
    return piece.intersection(half_plane), piece.difference(half_plane)


def split_anatomical(whole, rng, min_fraction=0.08, min_width=6.0, max_protrusion=10.0):
    """Lower ring / left / centre / right, each line placed at random within its band."""
    s = SCALE
    upper, lower = sorted(band_cut(whole, (0.0, rng.uniform(*FRONT_RING_Y) * s), rng.uniform(-1, 1) * FRONT_RING_TILT,
                                   rng), key=lambda g: -g.centroid.y)
    left_x, right_x = (rng.uniform(*band) * s for band in SIDE_X)
    left, rest = sorted(band_cut(upper, (left_x, 0.0), 90 + rng.uniform(-1, 1) * SIDE_TILT, rng), key=lambda g: g.centroid.x)
    centre, right = sorted(band_cut(rest, (right_x, 0.0), 90 + rng.uniform(-1, 1) * SIDE_TILT, rng),
                           key=lambda g: g.centroid.x)
    pieces = [lower, left, centre, right]
    if not all(p.geom_type == "Polygon" and p.area >= min_fraction * whole.area
               and protrusion(p, min_width) <= max_protrusion for p in pieces):
        raise RuntimeError("bad anatomical cut")
    return pieces


def replay(pz, order):
    """Place the fragments in a fixed order (letters) with notebook 06's ICP; total cost, worst collision, mean mm off."""
    placed, total, worst, mm = {pz.anchor: np.eye(3)}, 0.0, 0.0, []
    for letter in order:
        k = pz.id[letter]
        r = U.chosen_runs(pz, k, placed)[0]
        total += r["cost"]
        worst = max(worst, r["collision"])
        mm.append(r["mm"])
        placed[k] = r["poses"][-1]
    return dict(order="".join(order), total=float(total), worst_collision=float(worst), mm=float(np.mean(mm)),
                collides=bool(worst >= COLLIDES))


def run_one(job):
    global SCALE, BREAKS
    i, seed, n_fragments, out_dir, SCALE, BREAKS = job
    rng = np.random.default_rng([seed, n_fragments, i])
    fragments, plan = make_puzzle_with_holes(load_pelvis(), n_fragments, rng)
    t = time.time()
    pz = U.Puzzle(fragments, plan, w_collision=5.0)
    moving = [k for k in pz.fragments if k != pz.anchor]
    area = {k: Polygon(pz.fragments[k]).area for k in moving}
    orders = {   # AI only; the no-AI rules run with the correct faces in largest_first_faces.py
        "ucs": U.ucs(pz, verbose=False)[0],
        "greedy": U.run_greedy(pz, verbose=False)[0],
    }
    row = dict(i=i, n=n_fragments, **{m: replay(pz, o) for m, o in orders.items()},
               icp_searches=len(pz.cache), seconds=time.time() - t)
    with open(Path(out_dir) / f"puzzle_{i}.pkl", "wb") as f:
        pickle.dump(dict(fragments=fragments, plan=plan, cache=pz.cache, row=row), f)
    return row


def preview(i, seed, n_fragments, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    whole = load_pelvis()
    fragments, plan = make_puzzle_with_holes(whole, n_fragments, np.random.default_rng([seed, n_fragments, i]))
    pz = U.Puzzle(fragments, plan)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5))
    for ax, intact, title in zip(axes, (True, False), ("intact, cut", "fractured: what the search gets")):
        for k in pz.fragments:
            P = pz.outline(k, pz.plan[k] if intact else None)
            ax.fill(*P.T, color=pz.colour[k], alpha=0.6, ec="k", lw=0.6)
            ax.text(*P.mean(axis=0), pz.name[k], ha="center", weight="bold", fontsize=14)
        ax.set(aspect="equal", title=title)
        ax.axis("off")
    fig.suptitle(f"Pelvis with obturator foramina, puzzle {i}: {n_fragments} pieces, A fixed")
    fig.savefig(path, dpi=80, bbox_inches="tight")
    print("preview ->", path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--fragments", type=int, default=4)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--out", default="results/pelvis_holes_ai_vs_rule")
    p.add_argument("--breaks", choices=("random", "anatomical"), default="random")
    p.add_argument("--scale", type=float, default=1.0, help="0.32 = the cartoon bone's area")
    p.add_argument("--preview", type=int, help="only draw this puzzle and stop")
    a = p.parse_args()
    out = Path(a.out)
    (out / "puzzles").mkdir(parents=True, exist_ok=True)
    global SCALE, BREAKS
    SCALE, BREAKS = a.scale, a.breaks
    if a.preview is not None:
        preview(a.preview, a.seed, a.fragments, out / f"preview_{a.preview}.png")
        return
    done_file = out / "rows.jsonl"
    done = {json.loads(l)["i"] for l in done_file.read_text().splitlines()} if done_file.exists() else set()
    jobs = [(i, a.seed, a.fragments, str(out / "puzzles"), a.scale, a.breaks) for i in range(a.n) if i not in done]
    print(f"{len(jobs)} puzzles to run ({len(done)} already done), {a.workers} workers", flush=True)
    t0 = time.time()
    with Pool(a.workers) as pool:
        for row in pool.imap_unordered(run_one, jobs):
            with open(done_file, "a") as f:
                f.write(json.dumps(row) + "\n")
            print(f"[{time.time() - t0:.0f} s] #{row['i']} ({row['seconds']:.0f} s, {row['icp_searches']} ICP): "
                  + " | ".join(f"{m} {row[m]['order']} {row[m]['total']:.2f}{' COLLIDES' if row[m]['collides'] else ''}"
                               for m in ("ucs", "greedy")), flush=True)


if __name__ == "__main__":
    main()
