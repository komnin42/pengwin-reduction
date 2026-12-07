"""How well do the fragments fit in the ground-truth reduced pose? (PENGWIN Task 3 clinical)
Applies every transform from plan_pl_gt.json and reports, per pair of touching fragments:
  - overlap: points of one fragment inside the other (deeper than 1 / 2 / 3 mm), and max depth
  - fit: on the contact surface (points within 5 mm of the other fragment), the median gap and the
    share of points within 1 mm / 2 mm.
Usage: python3 ground_truth_fit_checker.py <mesh_root> --cases 002 003 ...   (or --n 20)
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from pengwin_reduction.collision_detection_3d.penetration_depth_estimator import PreparedFragment, penetration_depths
from pengwin_reduction.point_geometry.point_transformer import apply_transform
from pengwin_reduction.case_data_assembly.mesh_reader import load_obj
from pengwin_reduction.case_data_assembly.plan_reader import load_plan
from scipy.spatial import cKDTree

ap = argparse.ArgumentParser(); ap.add_argument("mesh_root"); ap.add_argument("--cases", nargs="*"); ap.add_argument("--n", type=int, default=20)
a = ap.parse_args()
cases = a.cases or sorted(os.listdir(a.mesh_root))[:a.n]
allpairs = []
for cid in cases:
    d = os.path.join(a.mesh_root, cid)
    fr = {k: PreparedFragment(k, V, F) for k, (V, F) in load_obj(os.path.join(d, "peripelvic-fracture-fragments.obj")).items()}
    gt = load_plan(os.path.join(d, "plan_pl_gt.json"))
    G = {k: gt.get(k, np.eye(4)) for k in fr}
    W = {k: apply_transform(G[k], fr[k].vertices) for k in fr}
    trees = {k: cKDTree(W[k]) for k in fr}
    for p in fr:
        for r in fr:
            if p >= r: continue
            dist, _ = trees[r].query(W[p], distance_upper_bound=5)
            contact = np.isfinite(dist)
            if contact.sum() < 30: continue
            # overlap: p's sample points (in r's input frame) inside r, and vice versa
            Pp = apply_transform(np.linalg.inv(G[r]) @ G[p], fr[p].sample_points); Pr = apply_transform(np.linalg.inv(G[p]) @ G[r], fr[r].sample_points)
            dp, dr = penetration_depths(Pp, fr[r]), penetration_depths(Pr, fr[p])
            row = dict(case=cid, pair=f"{p}-{r}", contact_pts=int(contact.sum()),
                       gap_median=float(np.median(dist[contact])), within1=float((dist[contact] < 1).mean()), within2=float((dist[contact] < 2).mean()),
                       inside1=int((dp > 1).sum() + (dr > 1).sum()), inside2=int((dp > 2).sum() + (dr > 2).sum()), inside3=int((dp > 3).sum() + (dr > 3).sum()),
                       max_depth=float(max(dp.max(), dr.max())))
            allpairs.append(row)
            print(f"{cid} {row['pair']:>9}: contact {row['contact_pts']:5d} pts, median gap {row['gap_median']:.2f} mm, within 1 mm {100*row['within1']:3.0f}%, "
                  f"within 2 mm {100*row['within2']:3.0f}% | inside >1mm {row['inside1']:4d} >2mm {row['inside2']:4d} >3mm {row['inside3']:4d}, max depth {row['max_depth']:.1f} mm")
g = np.array([r["gap_median"] for r in allpairs]); w1 = np.array([r["within1"] for r in allpairs])
i2 = np.array([r["inside2"] for r in allpairs]); md = np.array([r["max_depth"] for r in allpairs])
print(f"\n{len(allpairs)} touching pairs in {len(cases)} cases")
print(f"median gap on contact surface: median {np.median(g):.2f} mm (pairs range {g.min():.2f}-{g.max():.2f})")
print(f"share of contact surface within 1 mm: median {100*np.median(w1):.0f}%")
print(f"pairs with any point >2 mm inside the other: {(i2>0).sum()}/{len(allpairs)}; >=3 points: {(i2>=3).sum()}; max depth over all pairs {md.max():.1f} mm, median {np.median(md):.1f} mm")
