"""Visualize a PENGWIN 2026 Task 3 case: fragments as given vs. after applying the GT plan.

Usage:
    python clinical_case_visualizer.py fragments.obj plan_gt.json            # static before/after PNG (matplotlib only)
    python clinical_case_visualizer.py fragments.obj plan_gt.json --open3d   # interactive 3D windows (pip install open3d)

The .obj holds one object per fragment ("o 1", "o 101", ...); the JSON holds a 4x4
homogeneous transform per fragment_id. A transform is applied as  p' = R p + t.
"""
import json, sys
import numpy as np


def load_obj_fragments(path):
    """Return {fragment_id: (V, F)} with per-fragment 0-based face indices."""
    verts, objs, cur = [], {}, None
    with open(path) as f:
        for line in f:
            if line.startswith("v "):
                verts.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("o "):
                cur = line.split()[1]
                objs[cur] = []
            elif line.startswith("f "):
                # "f a b c" or "f a/b/c ..." ; OBJ indices are global and 1-based
                objs[cur].append([int(tok.split("/")[0]) - 1 for tok in line.split()[1:4]])
    verts = np.asarray(verts)
    out = {}
    for fid, faces in objs.items():
        faces = np.asarray(faces)
        used = np.unique(faces)
        remap = np.full(verts.shape[0], -1)
        remap[used] = np.arange(len(used))
        out[fid] = (verts[used], remap[faces])
    return out


def load_plan(path):
    return {d["fragment_id"]: np.asarray(d["transformation"]) for d in json.load(open(path))}


def apply(T, V):
    return V @ T[:3, :3].T + T[:3, 3]


def plot_matplotlib(frags, plan, out_png="pengwin_before_after.png", max_faces=15000):
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    colors = plt.cm.tab10.colors
    allV = np.vstack([V for V, _ in frags.values()])
    lo, hi = allV.min(0), allV.max(0)
    c, r = (lo + hi) / 2, (hi - lo).max() / 2

    fig = plt.figure(figsize=(14, 7))
    for k, (title, moved) in enumerate([("Input (displaced)", False), ("After GT plan (reduced)", True)]):
        ax = fig.add_subplot(1, 2, k + 1, projection="3d")
        for i, (fid, (V, F)) in enumerate(sorted(frags.items(), key=lambda x: int(x[0]))):
            if moved and fid in plan:
                V = apply(plan[fid], V)
            step = max(1, len(F) // max_faces)  # thin out faces so matplotlib stays responsive
            tris = V[F[::step]]
            ax.add_collection3d(Poly3DCollection(tris, facecolor=colors[i % 10], edgecolor="none",
                                                 alpha=0.9, label=f"fragment {fid}"))
        ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_zlim(c[2] - r, c[2] + r)
        ax.set_box_aspect((1, 1, 1)); ax.view_init(elev=10, azim=-90)
        ax.set_title(title); ax.set_xlabel("x [mm]"); ax.set_ylabel("y [mm]"); ax.set_zlabel("z [mm]")
        if k == 0:
            ax.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    print("saved", out_png)
    plt.show()


def show_open3d(frags, plan):
    import open3d as o3d
    colors = [(0.9, 0.4, 0.3), (0.3, 0.6, 0.9), (0.4, 0.8, 0.4), (0.9, 0.8, 0.3), (0.7, 0.4, 0.9)]
    for title, moved in [("Input (displaced)", False), ("After GT plan (reduced)", True)]:
        meshes = []
        for i, (fid, (V, F)) in enumerate(sorted(frags.items(), key=lambda x: int(x[0]))):
            if moved and fid in plan:
                V = apply(plan[fid], V)
            m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(F))
            m.compute_vertex_normals(); m.paint_uniform_color(colors[i % len(colors)])
            meshes.append(m)
        o3d.visualization.draw_geometries(meshes, window_name=title)  # close window to see the next


if __name__ == "__main__":
    obj_path, plan_path = sys.argv[1], sys.argv[2]
    frags, plan = load_obj_fragments(obj_path), load_plan(plan_path)
    for fid, (V, F) in frags.items():
        T = plan.get(fid, np.eye(4))
        ang = np.degrees(np.arccos(np.clip((np.trace(T[:3, :3]) - 1) / 2, -1, 1)))
        print(f"fragment {fid}: {len(V)} verts, {len(F)} faces, GT move = {ang:.1f} deg, "
              f"{np.linalg.norm(T[:3, 3]):.1f} mm")
    if "--open3d" in sys.argv:
        show_open3d(frags, plan)
    else:
        plot_matplotlib(frags, plan)
