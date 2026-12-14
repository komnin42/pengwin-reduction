"""Side-by-side GIF: the same puzzle reduced in two orders (e.g. UCS vs largest first), from saved ICP results.

Left and right move their step 1, then step 2, ... at the same time. Each piece slides along notebook 06's straight
path (``move_path``) to the pose ICP chose; it turns red while more than 1 % of it is inside another piece. The last
frame shows the true positions dashed. No ICP is run: the puzzle file holds the cache from pelvis_holes_ai_vs_rule.py.

Usage:
    PYTHONPATH=src .venv/bin/python scripts/ucs_2d_demo/compare_orders_gif.py <puzzle.pkl> <out.gif> \
        [--left ucs] [--right largest_first] [--title "..."]
"""

import argparse
import json
import pickle
from pathlib import Path
import sys
import types

sys.modules.setdefault("pandas", types.ModuleType("pandas"))   # only all_orders() needs pandas, and it is not called

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

import pengwin_reduction.ucs_2d.ucs_2d as U

NAMES = {"ucs": "AI: UCS search", "greedy": "AI: greedy search", "largest_first": "No AI: largest piece first",
         "smallest_first": "No AI: smallest piece first", "random": "No AI: random order",
         "largest_first_faces": "No AI: largest first, told the correct faces",
         "smallest_first_faces": "No AI: smallest first, told the correct faces"}
INK, INK2, HOT, GOOD = "#191919", "#666666", "#ec4647", "#257de0"


def plan_steps(pz, order):
    """Per step: (fragment id, chosen ICP run, placed poses before it)."""
    placed, steps = {pz.anchor: np.eye(3)}, []
    for letter in order:
        k = pz.id[letter]
        r = U.chosen_runs(pz, k, placed)[0]
        steps.append((k, r, dict(placed)))
        placed[k] = r["poses"][-1]
    return steps, placed


def face_steps(pz, d, sign=-1):
    """Steps of a face-matched baseline (largest_first_faces.py; sign -1 largest, +1 smallest first), recomputed."""
    from shapely.geometry import Polygon
    from pengwin_reduction.case_generation_2d.fracture_face_builder import contact_labels
    from largest_first_faces import face_icp
    labels = contact_labels(d["fragments"], d["plan"])
    area = {k: Polygon(pz.fragments[k]).area for k in pz.fragments}
    placed, steps, order = {pz.anchor: np.eye(3)}, [], []
    while len(placed) < len(pz.fragments):
        touching = [k for k in pz.fragments if k not in placed and np.isin(labels[k], [int(j) for j in placed]).any()]
        k = min(touching, key=lambda j: sign * area[j])
        r = face_icp(pz, labels, k, placed)
        r["poses"] = [r["pose"]]
        steps.append((k, r, dict(placed)))
        placed[k] = r["pose"]
        order.append(pz.name[k])
    return tuple(order), steps, placed


def main():
    p = argparse.ArgumentParser()
    p.add_argument("puzzle")
    p.add_argument("out")
    p.add_argument("--left", default="ucs")
    p.add_argument("--right", default="largest_first")
    p.add_argument("--title", default="Same fracture, two orders")
    p.add_argument("--spacing", type=float, default=10.0, help="ICP start spacing (mm) of the face-matched rules")
    a = p.parse_args()

    d = pickle.load(open(a.puzzle, "rb"))
    pz = U.Puzzle(d["fragments"], d["plan"], w_collision=5.0)
    pz.cache = d["cache"]
    sides = []
    import largest_first_faces
    largest_first_faces.SPACING = a.spacing
    suffix = "" if a.spacing == 10.0 else f"_spacing{a.spacing:g}"
    rows_file = Path(a.puzzle).parent.parent / f"rows_with_faces{suffix}.jsonl"
    if rows_file.exists():   # results of the face-matched baseline, if it was run
        for line in rows_file.read_text().splitlines():
            row = json.loads(line)
            if row["i"] == d["row"]["i"]:
                d["row"] = row
    for method in (a.left, a.right):
        if method in ("largest_first_faces", "smallest_first_faces"):
            order, steps, final = face_steps(pz, d, -1 if method.startswith("largest") else 1)
        else:
            order = tuple(d["row"][method]["order"])
            steps, final = plan_steps(pz, order)
        sides.append(dict(method=method, order=order, steps=steps, final=final))

    # axis limits: everything that will be shown
    pts = [pz.outline(k) for k in pz.fragments] + [pz.outline(k, pz.plan[k]) for k in pz.fragments]
    for s in sides:
        for k, r, _ in s["steps"]:
            pts += [pz.outline(k, P) for P in U.move_path(pz, k, r["poses"][-1])]
    pts = np.vstack(pts)
    lo, hi = pts.min(axis=0) - 3, pts.max(axis=0) + 3

    fig, axes = plt.subplots(1, 2, figsize=(15, 7.4), dpi=90)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.74, bottom=0.02, wspace=0.05)
    frames, durations = [], []

    def draw(states, caption, ms, show_truth=False):
        """states: per side dict(poses={k: T}, placed=set, moving=(k, share) or None, line1, line2, colour)."""
        fig.texts.clear()
        fig.text(0.02, 0.985, caption, fontsize=19, weight="bold", color=INK, va="top")
        for ax, side, st in zip(axes, sides, states):
            ax.clear()
            ax.axis("off")
            for k in pz.fragments:
                P = pz.outline(k, st["poses"].get(k))
                moving = st["moving"] and st["moving"][0] == k
                hot = moving and st["moving"][1] > 0.01
                if k in st["placed"] or moving or k == pz.anchor:
                    ax.fill(*P.T, color=HOT if hot else pz.colour[k], alpha=0.85 if moving else 0.7, ec="k",
                            lw=1.0 if moving else 0.6)
                else:
                    ax.fill(*P.T, color=pz.colour[k], alpha=0.22, ec="#7a7a7a", lw=1.0, ls="--")
                ax.text(*P.mean(axis=0), pz.name[k], ha="center", va="center", fontsize=14, weight="bold")
                if show_truth:
                    ax.plot(*np.vstack([pz.outline(k, pz.plan[k]), pz.outline(k, pz.plan[k])[:1]]).T, "k--", lw=0.9)
            ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), aspect="equal")
            ax.text(0.0, 1.13, NAMES.get(side["method"], side["method"]), transform=ax.transAxes, fontsize=16,
                    weight="bold", color=st["colour"], va="bottom")
            ax.text(0.0, 1.07, st["line1"], transform=ax.transAxes, fontsize=12.5, color=INK, va="bottom")
            ax.text(0.0, 1.01, st["line2"], transform=ax.transAxes, fontsize=12.5,
                    color=HOT if "inside" in st["line2"] or "collides" in st["line2"] else INK2, va="bottom",
                    weight="bold" if "collides" in st["line2"] else "normal")
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()))
        durations.append(ms)

    def order_text(side):
        return "order: A → " + " → ".join(side["order"])

    base = [dict(poses={}, placed={pz.anchor}, moving=None, line1=order_text(s), line2="", colour=INK) for s in sides]
    draw(base, f"{a.title}: A stays fixed, B, C and D go back one at a time", 3000)

    totals = [0.0, 0.0]
    n_steps = len(sides[0]["steps"])
    for j in range(n_steps):
        paths = []
        for s in sides:
            k, r, before = s["steps"][j]
            T = r["poses"][-1]
            paths.append((k, r, before, U.move_path(pz, k, T), U.collision_along(pz, k, T, before)))
        idx = list(range(0, 21, 2)) + [20]
        for f in idx:
            states = []
            for s, (k, r, before, path, shares) in zip(sides, paths):
                poses = dict(before)
                poses[k] = path[f]
                states.append(dict(poses=poses, placed=set(before), moving=(k, shares[f]),
                                   line1=f"step {j + 1}: moving {pz.name[k]}",
                                   line2=(f"{pz.name[k]} is {shares[f]:.0%} inside another piece" if shares[f] > 0.01
                                          else ""), colour=INK))
            draw(states, f"Step {j + 1}", 110)
        states = []
        for i, (s, (k, r, before, path, shares)) in enumerate(zip(sides, paths)):
            totals[i] += r["cost"]
            poses = dict(before)
            poses[k] = r["poses"][-1]
            hit = r["collision"] >= 0.10
            states.append(dict(poses=poses, placed=set(before) | {k}, moving=None,
                               line1=f"step {j + 1}: {pz.name[k]}  fit {r['fit']:.2f} + 5 × collision {r['collision']:.2f}"
                                     f" = {r['cost']:.2f}",
                               line2=(f"{pz.name[k]} collides on its way in" if hit else f"total so far {totals[i]:.2f}"),
                               colour=INK))
        draw(states, f"Step {j + 1}", 2600)

    final = []
    for s, total in zip(sides, totals):
        row = d["row"][s["method"]]
        good = not row["collides"]
        final.append(dict(poses=s["final"], placed=set(pz.fragments), moving=None, line1=order_text(s),
                          line2=(f"total {total:.2f}, no collision, pieces {row['mm']:.1f} mm from true" if good else
                                 f"total {total:.2f}, collides, pieces {row['mm']:.1f} mm from true"),
                          colour=GOOD if good else HOT))
    draw(final, "Result (dashed = true positions)", 6000, show_truth=True)

    frames[0].save(a.out, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)
    print(f"{len(frames)} frames, {sum(durations) / 1000:.0f} s -> {a.out}")


if __name__ == "__main__":
    main()
