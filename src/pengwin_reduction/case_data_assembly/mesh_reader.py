"""Read fragment meshes from a multi-object OBJ file.

The clinical data and our generated cases share one layout: all fragments in
one OBJ, one object per fragment id ("o 1", "o 101", ...).
"""

import numpy as np


def load_obj(path):
    """Read a multi-object OBJ into one mesh per fragment.

    Parameters
    ----------
    path : str or pathlib.Path
        OBJ file with one object per fragment and triangle faces.

    Returns
    -------
    dict of str to tuple
        Fragment id to ``(vertices, faces)``: vertices of shape ``(N, 3)``
        and faces of shape ``(F, 3)`` with 0-based indices into that
        fragment's own vertices.
    """
    vertices, objects, current = [], {}, None
    with open(path) as f:
        for line in f:
            if line.startswith("v "):
                vertices.append(line.split()[1:4])
            elif line.startswith("o "):
                current = line.split()[1]
                objects[current] = []
            elif line.startswith("f "):
                # "f a b c" or "f a/b/c ..."; OBJ indices are global and 1-based.
                objects[current].append([int(token.split("/")[0]) - 1 for token in line.split()[1:4]])
    vertices = np.asarray(vertices, dtype=float)
    meshes = {}
    for fragment_id, faces in objects.items():
        faces = np.asarray(faces)
        # Keep only this fragment's vertices and renumber its faces to match.
        used = np.unique(faces)
        renumber = np.full(len(vertices), -1)
        renumber[used] = np.arange(len(used))
        meshes[fragment_id] = (vertices[used], renumber[faces])
    return meshes
