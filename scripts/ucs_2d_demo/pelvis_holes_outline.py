"""Front-view 2D outline of one PENGWIN pelvis, keeping its holes (obturator foramina).

The SA + LI + RI masks are projected along the front-back axis (1 mm pixels, small gaps closed), without
``binary_fill_holes``, so the foramina stay open. Holes smaller than --min-hole mm^2
are dropped (speckle).

Usage:
    .venv/bin/python scripts/ucs_2d_demo/pelvis_holes_outline.py <mask_root> [--sample ...] [--out ...]
Writes ``exterior`` (N, 2) and ``hole_0``, ``hole_1``, ... (M, 2), in mm, centred like pelvis_0002.npz.
"""

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
from shapely.geometry import Polygon
from skimage.measure import find_contours


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mask_root")
    p.add_argument("--sample", default="1.3.6.1.4.1.9328.50.4.0002")
    p.add_argument("--min-hole", type=float, default=200.0)
    p.add_argument("--out", default="data/2d_pelvis/pelvis_0002_holes.npz")
    a = p.parse_args()

    points = []
    for bone in ("SA", "LI", "RI"):
        image = nib.load(Path(a.mask_root) / a.sample / bone / "template.nii.gz")
        voxels = np.argwhere(np.asarray(image.dataobj) > 0)
        points.append((voxels @ image.affine[:3, :3].T + image.affine[:3, 3])[:, [0, 2]])   # drop front-back
    points = np.vstack(points)
    origin = points.min(axis=0)
    pixels = np.floor(points - origin).astype(int)
    image = np.zeros(pixels.max(axis=0) + 1, dtype=bool)
    image[pixels[:, 0], pixels[:, 1]] = True
    image = ndi.binary_closing(image)                                  # same as the projector, but no hole filling

    contours = [c - 1 for c in find_contours(np.pad(image, 1).astype(float), 0.5)]
    polys = []
    for c in contours:
        xy = origin + c
        xy[:, 0] *= -1                                                 # patient's right on the left, as on an X-ray
        poly = Polygon(xy).buffer(0)
        if poly.area > 0:
            polys.append(poly.simplify(0.5))
    exterior = max(polys, key=lambda q: q.area)
    holes = [q for q in polys if q is not exterior and q.area >= a.min_hole and exterior.contains(q.centroid)]
    pelvis = Polygon(exterior.exterior.coords, [h.exterior.coords for h in holes]).buffer(0)
    centre = np.asarray(pelvis.centroid.coords[0])
    out = {"exterior": np.asarray(pelvis.exterior.coords)[:-1] - centre}
    for i, ring in enumerate(pelvis.interiors):
        out[f"hole_{i}"] = np.asarray(ring.coords)[:-1] - centre
    np.savez(a.out, **out)
    print(f"{len(pelvis.interiors)} holes, areas " +
          ", ".join(f"{Polygon(r).area:.0f}" for r in pelvis.interiors) + f" mm^2; bone area {pelvis.area:.0f} mm^2 -> {a.out}")


if __name__ == "__main__":
    main()
