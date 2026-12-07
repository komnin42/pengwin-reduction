"""How much do fragments actually move in PENGWIN 2026 Task 3? Compare several dataset folders.

Usage (one or more folders, optionally labelled with name=path):
    python3 clinical_dataset_summarizer.py \
        clinical=PENGWIN26_task3_clinical_fractures_train/mesh \
        simulated=PENGWIN26_task3_simulated_fractures_train/mesh

Each case folder (anywhere below the given folder) should contain one fragment .obj and one
plan .json (a list of {"fragment_id", "transformation"}). Cases without a plan are reported.

Movement = mean distance each vertex of a fragment travels under its ground-truth transform, in
mm. (The translation column of the 4x4 matrix is NOT the movement: the matrix rotates about the
CT origin, which is far from the bone.) A fragment counts as "moving" if it rotates > 1 deg or
moves > 1 mm.

Outputs (in the current folder):
    pengwin_fragments.csv   one row per fragment
    pengwin_cases.csv       one row per case
    pengwin_stats.png       histograms per dataset
"""
import csv, glob, json, os, sys, time
import numpy as np

MOVE_DEG, MOVE_MM = 1.0, 1.0


def load_vertices(obj_path):
    """{object name: vertex array}. Vertices are assigned to the most recent 'o' line."""
    out, cur = {}, None
    with open(obj_path) as f:
        for line in f:
            if line.startswith("v "):
                out.setdefault(cur, []).append(line.split()[1:4])
            elif line.startswith("o "):
                cur = line.split()[1]
    return {k: np.asarray(v, dtype=float) for k, v in out.items()}


def find_plan(folder):
    cands = sorted(glob.glob(os.path.join(folder, "plan*.json"))) or sorted(glob.glob(os.path.join(folder, "*.json")))
    for c in cands:
        try:
            d = json.load(open(c))
            if isinstance(d, list) and d and "transformation" in d[0]:
                return c, d
        except Exception:
            pass
    return None, None


def analyse(label, root):
    objs = sorted(glob.glob(os.path.join(root, "**", "*.obj"), recursive=True))
    if not objs:
        print(f"[{label}] no .obj files found under {root}")
        return [], []
    frag_rows, case_rows, t0 = [], [], time.time()
    for i, obj in enumerate(objs, 1):
        folder = os.path.dirname(obj)
        case = os.path.relpath(folder, root)
        plan_path, plan = find_plan(folder)
        verts = load_vertices(obj)
        if plan is None:
            case_rows.append({"dataset": label, "case": case, "n_fragments": len(verts), "n_moving": "",
                              "max_rot_deg": "", "max_move_mm": "", "note": "no plan json"})
            continue
        rots, moves = [], []
        for frag in plan:
            fid = str(frag["fragment_id"])
            T = np.asarray(frag["transformation"], dtype=float)
            rot = float(np.degrees(np.arccos(np.clip((np.trace(T[:3, :3]) - 1) / 2, -1, 1))))
            V = verts.get(fid)
            move = float(np.linalg.norm(V @ T[:3, :3].T + T[:3, 3] - V, axis=1).mean()) if V is not None else np.nan
            rots.append(rot); moves.append(move)
            frag_rows.append({"dataset": label, "case": case, "fragment": fid,
                              "n_vertices": 0 if V is None else len(V),
                              "rot_deg": round(rot, 2), "move_mm": round(move, 2),
                              "moving": int(rot > MOVE_DEG or move > MOVE_MM)})
        n_mov = sum(r > MOVE_DEG or m > MOVE_MM for r, m in zip(rots, moves))
        case_rows.append({"dataset": label, "case": case, "n_fragments": len(plan), "n_moving": n_mov,
                          "max_rot_deg": round(max(rots), 2), "max_move_mm": round(np.nanmax(moves), 2),
                          "note": "" if all(np.isfinite(moves)) else "mesh missing for some fragment"})
        if i % 20 == 0 or i == len(objs):
            print(f"[{label}] {i}/{len(objs)} cases ({time.time() - t0:.0f}s)", flush=True)
    return frag_rows, case_rows


def summary(label, frag_rows, case_rows):
    cases = [c for c in case_rows if c["n_moving"] != ""]
    print(f"\n===== {label} =====")
    print(f"cases: {len(case_rows)} ({len(case_rows) - len(cases)} without plan)")
    if not cases:
        return
    nf = np.array([c["n_fragments"] for c in cases]); nm = np.array([c["n_moving"] for c in cases])
    print(f"fragments per case:        median {np.median(nf):.0f}, mean {nf.mean():.1f}, max {nf.max()}")
    print(f"moving fragments per case: median {np.median(nm):.0f}, mean {nm.mean():.1f}, max {nm.max()}")
    for k in range(nm.max() + 1):
        print(f"  {k} moving: {(nm == k).sum():4d} cases")
    print(f"  3+ moving: {(nm >= 3).sum():4d} cases ({100 * (nm >= 3).mean():.0f}%)")
    mov = [r for r in frag_rows if r["moving"]]
    if mov:
        R = np.array([r["rot_deg"] for r in mov]); D = np.array([r["move_mm"] for r in mov])
        D = D[np.isfinite(D)]
        for name, x, u in [("rotation", R, "deg"), ("movement", D, "mm")]:
            print(f"moving fragments, {name}: median {np.median(x):.1f}, 90th pct {np.percentile(x, 90):.1f}, "
                  f"max {x.max():.1f} {u}")
        print(f"  fragments rotated > 15 deg: {(R > 15).sum()} of {len(R)};  moved > 20 mm: {(D > 20).sum()} of {len(D)}")


def plot(all_frag, all_case, labels):
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed, skipping plot"); return
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for lab in labels:
        nm = [c["n_moving"] for c in all_case if c["dataset"] == lab and c["n_moving"] != ""]
        mov = [r for r in all_frag if r["dataset"] == lab and r["moving"]]
        if not nm:
            continue
        axes[0].hist(nm, bins=np.arange(max(nm) + 2) - 0.5, alpha=0.6, density=True, label=lab)
        axes[1].hist([r["rot_deg"] for r in mov], bins=30, alpha=0.6, density=True, label=lab)
        axes[2].hist([r["move_mm"] for r in mov if np.isfinite(r["move_mm"])], bins=30, alpha=0.6, density=True, label=lab)
    for ax, t in zip(axes, ["Moving fragments per case", "Rotation of moving fragments [deg]",
                            "Movement of moving fragments [mm]"]):
        ax.set_title(t); ax.set_ylabel("share"); ax.legend()
    plt.tight_layout(); plt.savefig("pengwin_stats.png", dpi=130)
    print("\nwrote pengwin_stats.png")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    all_frag, all_case, labels = [], [], []
    for arg in sys.argv[1:]:
        label, path = arg.split("=", 1) if "=" in arg else (os.path.basename(os.path.normpath(arg)), arg)
        fr, ca = analyse(label, path)
        all_frag += fr; all_case += ca; labels.append(label)
    for lab in labels:
        summary(lab, [r for r in all_frag if r["dataset"] == lab], [c for c in all_case if c["dataset"] == lab])
    for name, rows in [("pengwin_fragments.csv", all_frag), ("pengwin_cases.csv", all_case)]:
        if rows:
            with open(name, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print("\nwrote pengwin_fragments.csv, pengwin_cases.csv")
    plot(all_frag, all_case, labels)
