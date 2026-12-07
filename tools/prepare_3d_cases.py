"""
Turn the synthetic fracture cases (from generate_synthetic_fracture.py) into ready 3D test cases for ICP and the search.
For every case it adds what the search needs and the generator does not save yet:
  1. fracture faces: which vertices of each fragment lie on the break, and which fragment
     they fit against (found on the intact meshes, where the pieces still touch)
  2. neighbour pairs: fragments that share a fracture face
  3. start overlap check: cases where fragments already stick into each other in the
     displaced (fractured) position are flagged, so we can leave them out
  4. order check (with --order-check): does the order matter? Every order of moving the
     fragments back in straight lines is tried (tools/clinic_dataset_analysis/order_matters.py).
     Only cases where some orders work and some get stuck are picked.

Vertex indices are the same in the intact and the displaced mesh (the displaced mesh is just
the intact one moved), so the saved indices work for both.

Usage:
    python tools/prepare_3d_cases.py results/synthetic_batch            # every successful case
    python tools/prepare_3d_cases.py results/synthetic_single_case      # one case folder
    python tools/prepare_3d_cases.py results/synthetic_pelvis_batch --order-check   # pick cases where the order matters

Writes into each case folder:
    fracture_faces.npz   arrays "<a>_<b>": vertex indices of fragment a that touch fragment b
    case_3d.json         anchor, fragments, neighbours, overlap check result
and, for a batch, results/.../cases_3d.json with the usable cases split into tune / test.
"""


import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree 



REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))
from pengwin_reduction.case_data_assembly.mesh_reader import load_obj  # noqa: E402
from pengwin_reduction.case_data_assembly.plan_reader import load_plan  # noqa: E402
from tools.clinic_dataset_analysis.order_matters import Frag, analyse_case, depths  


# settings
# All distances are in millimetres (the meshes are in mm).
CONTACT_MM = 1.0         # a point is on the fracture face if the other fragment is closer than this.
                         # 1 mm works because the PENGWIN voxels are 1 mm big.
MIN_CONTACT_POINTS = 30  # two fragments only count as neighbours if they share at least this many points
                         # (a few touching points at a corner are not a real fracture face)
OVERLAP_MM = 2.0         # same allowance as in our proposal (m = 2 mm)
OVERLAP_POINTS = 3       # same rule as order_matters.py: at least 3 points deeper than 2 mm = overlap




#  step 0: load one case
def load_case(case_dir):
    """ Read all files of one case that the fracture generator wrote."""
    case_dir = Path(case_dir)
    meta = json.loads((case_dir / "metadata.json").read_text(encoding="utf-8"))
    return {
        "dir": case_dir,
        # the biggest fragment; it stays fixed and is the reference for the others
        "anchor": meta["anchor_fragment_id"],
        # fragments in their correct (intact) position -> used to find the fracture faces
        "intact": load_obj(case_dir / "reduced-fragments.obj"),
        # fragments in their broken (displaced) position -> this is the input for the search
        "displaced": load_obj(case_dir / "peripelvic-fracture-fragments.obj"),
        # ground truth: for each fragment the 4x4 matrix that moves it back to its correct position
        "gt": load_plan(case_dir / "plan_pl_gt.json"),
    }


# step 1: fracture faces
def fracture_faces(intact, contact_mm=CONTACT_MM, min_points=MIN_CONTACT_POINTS):
    """Find the fracture faces.

    Idea: in the intact position the fragments still touch exactly where the bone was cut.
    So a point of fragment a that is very close to fragment b lies on the fracture face
    between a and b.

    Returns {(a, b): indices of the points of a that touch b}, only for real neighbours.
    """
    # One search tree per fragment, so "closest point of fragment b" is fast to look up.
    trees = {fid: cKDTree(V) for fid, (V, _) in intact.items()}
    faces = {}
    ids = sorted(intact, key=int)  # fragment ids as text ("1", "2", ...), sorted as numbers

    # Check every pair (a, b). We do it in both directions (a->b and b->a),
    # because both fragments need their own list of fracture face points.
    for a in ids:
        for b in ids:
            if a == b:
                continue
            # For every point of a: distance to the closest point of b.
            # Points further away than contact_mm get the distance "inf" (infinity).
            dist, _ = trees[b].query(intact[a][0], distance_upper_bound=contact_mm)
            # Keep the index numbers of the points that are close enough (distance is not inf).
            idx = np.flatnonzero(np.isfinite(dist))
            # Only keep the pair if enough points touch (otherwise not real neighbours).
            if len(idx) >= min_points:
                faces[(a, b)] = idx
    return faces



# step 2: neighbours
def neighbour_pairs(faces):
    """Turn the fracture faces into a simple list of neighbour pairs, e.g. [("1","2"), ("1","3")].

    faces has both (a, b) and (b, a); sorting each pair and putting them in a set keeps each pair once.
    """
    return sorted({tuple(sorted(pair, key=int)) for pair in faces}, key=lambda p: (int(p[0]), int(p[1])))




# step 3: overlap check
def start_overlaps(displaced, overlap_mm=OVERLAP_MM, min_points=OVERLAP_POINTS):
    """Find pairs of fragments that already stick into each other in the broken position.

    Such cases are not realistic (real bone pieces can't be inside each other),
    so we leave them out (proposal, section 4).
    """
    # Prepare every fragment for the depth check (reused from order_matters.py).
    frags = {fid: Frag(fid, V, F) for fid, (V, F) in displaced.items()}
    bad = []
    ids = sorted(frags, key=int)

    # Every pair only once: (1,2), (1,3), (2,3), ...
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            # Count points of a that are more than overlap_mm inside b, and the other way round.
            inside = (depths(frags[a].pts, frags[b]) > overlap_mm).sum() + \
                     (depths(frags[b].pts, frags[a]) > overlap_mm).sum()
            # Enough points inside -> this pair overlaps.
            if inside >= min_points:
                bad.append({"pair": [a, b], "points_inside": int(inside)})
    return bad






# all steps for one case
# ------------------------------------------------------------------ step 4: does the order matter?
def order_check(case_dir, tol_mm=OVERLAP_MM):
    """Does the order matter in this case? (uses order_matters.py)

    Every moving fragment is moved in a straight line back to its correct position, in
    every possible order. An order works if no fragment passes through another one on the
    way (same 2 mm rule). The case is interesting for our search if SOME orders work and
    some get stuck: then the order matters and a good order exists.
    """
    row = analyse_case(str(case_dir), [tol_mm], OVERLAP_POINTS, 20, 50000)[0]
    return {
        "moving_fragments": int(row["n_moving"]),
        "orders_checked": int(row["orders_checked"]),
        "orders_that_work": int(row["feasible_orders"]),
        "share_that_works": float(row["feasible_share"]),
        "largest_first_works": bool(row["largest_first_ok"]),
        "smallest_first_works": bool(row["smallest_first_ok"]),
        "largest_first_blocked": row["largest_first_blocked"],  # e.g. "103 blocked by 1 (not yet reduced)"
        # some orders work, some don't -> the order matters and a good order exists
        "order_matters": 0.0 < float(row["feasible_share"]) < 1.0,
    }


def prepare_case(case_dir, check_order=False):
    """Run steps 0-3 (and step 4 if check_order) for one case and save the results."""
    case = load_case(case_dir)
    faces = fracture_faces(case["intact"])
    overlaps = start_overlaps(case["displaced"])

    # Save the fracture face points. Each pair gets its own array named "a_b",
    # e.g. "1_2" = indices of the points of fragment 1 that touch fragment 2.
    # The indices work for the intact AND the displaced mesh (same points, just moved).
    np.savez_compressed(case["dir"] / "fracture_faces.npz",
                        **{f"{a}_{b}": idx for (a, b), idx in faces.items()})

    # Save a short, readable summary of the case.
    info = {
        "anchor": case["anchor"],                                  # fixed reference fragment
        "fragments": sorted(case["intact"], key=int),              # all fragment ids
        "neighbours": [list(p) for p in neighbour_pairs(faces)],   # which fragments touch
        "fracture_face_points": {f"{a}_{b}": int(len(idx))         # how many points per fracture face
                                 for (a, b), idx in faces.items()},
        "start_overlaps": overlaps,                                # pairs that overlap at the start
        "usable": not overlaps,                                    # True if no overlap
    }
    # Step 4 (only for usable cases, it takes a few seconds per case).
    if check_order and info["usable"]:
        info["order"] = order_check(case["dir"])
    (case["dir"] / "case_3d.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return info






#  helper for the rest of the team
def load_fracture_faces(case_dir):
    """Read fracture_faces.npz back as {(a, b): indices of the points of a that touch b}.

    Example (e.g. for ICP):
        faces = load_fracture_faces(case_dir)
        V1, _ = case["displaced"]["1"]
        points_1_on_face_to_2 = V1[faces[("1", "2")]]
    """
    data = np.load(Path(case_dir) / "fracture_faces.npz")
    return {tuple(key.split("_")): data[key] for key in data.files}






def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", type=Path, help="one case folder, or a batch folder with batch_summary.json")
    ap.add_argument("--n-tune", type=int, default=20)  # cases for tuning 
    ap.add_argument("--n-test", type=int, default=30)  # cases for testing
    ap.add_argument("--seed", type=int, default=0)     # makes the random split the same every time
    # Step 4: only pick cases where the order matters (some orders work, some get stuck).
    ap.add_argument("--order-check", action="store_true",
                    help="only pick cases where the order matters and an order exists")
    a = ap.parse_args()





    # Case 1: the folder is a single case (no batch_summary.json) -> preparing it and stop.
    summary_path = a.path / "batch_summary.json"
    if not summary_path.exists():
        info = prepare_case(a.path, check_order=a.order_check)
        print(json.dumps(info, indent=2))
        return





    # Case 2: the folder is a batch -> take only the cases that the fracture generator made
    # successfully ("created" = made now, "skipped" = made in an earlier run; "failed" is left out).
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    case_dirs = [c["output_directory"] for c in summary["cases"] if c["status"] in ("created", "skipped")]




    # Prepare every case and remember the usable ones (no overlap at the start).
    usable = []        # no overlap at the start
    order_matters = [] # usable and the order matters (only with --order-check)
    largest_first_stuck = 0
    for i, rel in enumerate(case_dirs, 1):
        info = prepare_case(a.path / rel, check_order=a.order_check)
        status = "ok" if info["usable"] else f"overlap {info['start_overlaps']}"
        if "order" in info:
            o = info["order"]
            status += (f", {o['orders_that_work']}/{o['orders_checked']} orders work"
                       f"{', order matters' if o['order_matters'] else ''}"
                       f"{', largest first gets stuck' if not o['largest_first_works'] else ''}")
            if o["order_matters"]:
                order_matters.append(rel)
                largest_first_stuck += not o["largest_first_works"]
        print(f"[{i}/{len(case_dirs)}] {rel}: {len(info['fragments'])} fragments, "
              f"{len(info['neighbours'])} neighbour pairs, {status}", flush=True)
        if info["usable"]:
            usable.append(rel)
    # The cases we pick from: with --order-check only the ones where the order matters.
    pool = order_matters if a.order_check else usable





    # Shuffle the usable cases (always the same way because of the seed)
    # split them: first n_tune for tuning, the next n_test for testing.
    rng = np.random.default_rng(a.seed)
    order = [pool[i] for i in rng.permutation(len(pool))]
    split = {"tune": order[:a.n_tune], "test": order[a.n_tune:a.n_tune + a.n_test],
             "usable": len(usable), "checked": len(case_dirs)}
    if a.order_check:
        split["order_matters"] = len(order_matters)
        split["largest_first_stuck"] = largest_first_stuck
    (a.path / "cases_3d.json").write_text(json.dumps(split, indent=2) + "\n", encoding="utf-8")




   
    print(f"\n{len(usable)} of {len(case_dirs)} cases usable; "
          f"tune {len(split['tune'])}, test {len(split['test'])} -> {a.path / 'cases_3d.json'}")
    if a.order_check:
        print(f"order matters in {len(order_matters)} of {len(usable)} usable cases "
              f"(largest first gets stuck in {largest_first_stuck} of them)")
    if len(pool) < a.n_tune + a.n_test:
        print("Not enough usable cases yet: generate more with --limit.")


if __name__ == "__main__":
    main()
