"""Before/after picture for the overlap fix in the fracture generator.

Shows the same case twice, side by side:
  left:  generated with the old generator (fragments may stick into each other)
  right: generated with the new generator (moves the fragments again if they overlap)
Points that are more than 2 mm inside another fragment are drawn in red.

Usage:
    python tools/compare_overlap_fix.py results/synthetic_batch_old/<case-id>/RI \
                                        results/synthetic_batch/<case-id>/RI \
                                        --out overlap_example.png

    # or let it find examples itself (cases that overlapped before and are fixed now):
    python tools/compare_overlap_fix.py results/synthetic_batch_old results/synthetic_batch --find 3
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))
from pengwin_reduction.case_data_assembly.mesh_reader import load_obj  # noqa: E402
from tools.clinic_dataset_analysis.order_matters import Frag, depths  # noqa: E402

OVERLAP_MM = 2.0  # same allowance as in the proposal and in prepare_3d_cases.py


def overlap_points(case_dir):
    """Load the fragments in their broken position and find the points that stick into another fragment.

    Returns (fragments, inside): fragments = {id: sample points}, inside = {id: True/False per point}.
    """
    displaced = load_obj(Path(case_dir) / "peripelvic-fracture-fragments.obj")
    frags = {fid: Frag(fid, V, F) for fid, (V, F) in displaced.items()}
    inside = {}
    for a in frags:
        # A point of a is "inside" if it is deeper than OVERLAP_MM in any other fragment.
        flags = np.zeros(len(frags[a].pts), dtype=bool)
        for b in frags:
            if a != b:
                flags |= depths(frags[a].pts, frags[b]) > OVERLAP_MM
        inside[a] = flags
    return {fid: f.pts for fid, f in frags.items()}, inside


def draw(ax, case_dir, title):
    """Draw one case: each fragment in its own light colour, overlapping points in red."""
    import matplotlib.pyplot as plt

    points, inside = overlap_points(case_dir)
    colors = plt.cm.tab10.colors
    for i, fid in enumerate(sorted(points, key=int)):
        P, bad = points[fid], inside[fid]
        ax.scatter(*P[~bad].T, s=3, color=colors[i % 10], alpha=0.6, label=f"fragment {fid}")
        if bad.any():
            ax.scatter(*P[bad].T, s=25, color="red", edgecolor="black", linewidth=0.3)
    n_bad = int(sum(b.sum() for b in inside.values()))
    ax.set_title(f"{title}\n{n_bad} points more than {OVERLAP_MM:g} mm inside another fragment", fontsize=10)
    ax.set_xlabel("x [mm]"); ax.set_ylabel("y [mm]"); ax.set_zlabel("z [mm]")
    ax.legend(loc="upper left", fontsize=7, markerscale=6)
    return points


def compare(old_case, new_case, out_png):
    """Make the side-by-side picture and save it as a PNG."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(14, 7))
    ax_old = fig.add_subplot(1, 2, 1, projection="3d")
    ax_new = fig.add_subplot(1, 2, 2, projection="3d")
    pts = draw(ax_old, old_case, "Before: old generator")
    draw(ax_new, new_case, "After: new generator (overlap fixed)")

    # Same zoom and viewing angle in both pictures, so they are easy to compare.
    allp = np.vstack(list(pts.values()))
    c, r = (allp.min(0) + allp.max(0)) / 2, (allp.max(0) - allp.min(0)).max() / 2
    for ax in (ax_old, ax_new):
        ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_zlim(c[2] - r, c[2] + r)
        ax.set_box_aspect((1, 1, 1)); ax.view_init(elev=18, azim=-75)

    fig.suptitle(Path(old_case).relative_to(Path(old_case).parents[1]).as_posix())
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    plt.close(fig)
    print("saved", out_png)




def find_examples(old_root, new_root, n):
    """Cases that had an overlap with the old generator and are usable now (biggest overlaps first).

    Needs case_3d.json in both folders, so run prepare_3d_cases.py on both batches first.
    """
    found = []
    for old_info in Path(old_root).glob("**/case_3d.json"):
        case = old_info.parent.relative_to(old_root)
        new_info = Path(new_root) / case / "case_3d.json"
        if not new_info.exists():
            continue
        old, new = json.loads(old_info.read_text()), json.loads(new_info.read_text())
        if old["start_overlaps"] and new["usable"]:
            worst = max(o["points_inside"] for o in old["start_overlaps"])
            found.append((worst, case))
    return [case for _, case in sorted(found, reverse=True)[:n]]





def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("old", type=Path, help="case folder (or batch folder with --find) from the old generator")
    ap.add_argument("new", type=Path, help="same case folder (or batch folder with --find) from the new generator")
    ap.add_argument("--out", default="overlap_example.png", help="name of the picture (one case)")
    ap.add_argument("--find", type=int, help="find this many example cases automatically in two batch folders")
    a = ap.parse_args()

    if a.find:
        cases = find_examples(a.old, a.new, a.find)
        if not cases:
            print("No fixed cases found. Did you run prepare_3d_cases.py on both batch folders?")
        for i, case in enumerate(cases, 1):
            compare(a.old / case, a.new / case, f"overlap_example_{i}.png")
    else:
        compare(a.old, a.new, a.out)


if __name__ == "__main__":
    main()
