"""Preview picture of a generated case."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Mapping

import numpy as np

from .mesh_builder import Mesh


def _save_preview(
    intact: Mapping[str, Mesh],
    displaced: Mapping[str, Mesh],
    path: Path,
    max_faces_per_fragment: int = 6_000,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    colors = plt.cm.tab10.colors
    all_vertices = np.vstack(
        [mesh.vertices for mesh in intact.values()] + [mesh.vertices for mesh in displaced.values()]
    )
    lo, hi = all_vertices.min(axis=0), all_vertices.max(axis=0)
    center = (lo + hi) / 2
    radius = max(float((hi - lo).max() / 2), 1.0)

    fig = plt.figure(figsize=(14, 7))
    for panel, (title, meshes) in enumerate(
        [("Intact fragment partition", intact), ("Synthetic displaced fracture", displaced)], start=1
    ):
        ax = fig.add_subplot(1, 2, panel, projection="3d")
        for index, fragment_id in enumerate(sorted(meshes, key=int)):
            mesh = meshes[fragment_id]
            step = max(1, math.ceil(len(mesh.faces) / max_faces_per_fragment))
            triangles = mesh.vertices[mesh.faces[::step]]
            collection = Poly3DCollection(
                triangles,
                facecolor=colors[index % len(colors)],
                edgecolor="none",
                alpha=0.92,
            )
            ax.add_collection3d(collection)
        ax.set_xlim(center[0] - radius, center[0] + radius)
        ax.set_ylim(center[1] - radius, center[1] + radius)
        ax.set_zlim(center[2] - radius, center[2] + radius)
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev=18, azim=-75)
        ax.set_title(title)
        ax.set_xlabel("x [mm]")
        ax.set_ylabel("y [mm]")
        ax.set_zlabel("z [mm]")
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
