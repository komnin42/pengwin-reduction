"""Visualize a PENGWIN 2026 Task 3 case: fragments as given vs. after applying the GT plan.

Usage:
    python clinical_case_plotter.py fragments.obj plan_gt.json            # static before/after PNG (matplotlib only)
    python clinical_case_plotter.py fragments.obj plan_gt.json --open3d   # interactive 3D windows (pip install open3d)

The .obj holds one object per fragment ("o 1", "o 101", ...); the JSON holds a 4x4
homogeneous transform per fragment_id. A transform is applied as  p' = R p + t.
"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from pengwin_reduction.point_geometry.point_transformer import apply_transform  # noqa: E402
from pengwin_reduction.case_data_assembly.mesh_reader import load_obj  # noqa: E402
from pengwin_reduction.case_data_assembly.plan_reader import load_plan  # noqa: E402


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
                V = apply_transform(plan[fid], V)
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
                V = apply_transform(plan[fid], V)
            m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(F))
            m.compute_vertex_normals(); m.paint_uniform_color(colors[i % len(colors)])
            meshes.append(m)
        o3d.visualization.draw_geometries(meshes, window_name=title)  # close window to see the next


if __name__ == "__main__":
    # No argparse here: the arguments are read from sys.argv directly, so print the usage
    # from the module docstring when they are missing or --help is asked for.
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    if len(args) < 2 or {"-h", "--help"} & set(sys.argv):
        sys.exit(__doc__)
    obj_path, plan_path = args[0], args[1]
    frags, plan = load_obj(obj_path), load_plan(plan_path)
    for fid, (V, F) in frags.items():
        T = plan.get(fid, np.eye(4))
        ang = np.degrees(np.arccos(np.clip((np.trace(T[:3, :3]) - 1) / 2, -1, 1)))
        print(f"fragment {fid}: {len(V)} verts, {len(F)} faces, GT move = {ang:.1f} deg, "
              f"{np.linalg.norm(T[:3, 3]):.1f} mm")
    if "--open3d" in sys.argv:
        show_open3d(frags, plan)
    else:
        plot_matplotlib(frags, plan)
