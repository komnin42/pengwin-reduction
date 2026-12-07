"""Build a whole 2D puzzle: cut an outline, move the pieces away like a clinical fracture, store the plan."""

import numpy as np
from shapely.geometry import Polygon

from .outline_splitter import split_into_fragments
from ..point_geometry.point_transformer import apply_transform
from ..point_geometry.rigid_transform_builder import rigid_transform


def displace_fragments(fragments, rng, max_rotation_deg=12.0, translation_range=(4.0, 12.0),
                       tangential_jitter=2.0, attempts=200):
    """Move fragments slightly apart, keeping the largest one fixed.

    Each other fragment is rotated about its own center and pushed away from
    the center of the intact shape, so fragments stay close to where they
    belong as in a clinical fracture. Displaced fragments never overlap.

    Parameters
    ----------
    fragments : list of numpy.ndarray
        Fragment outlines in the intact pose, each of shape ``(N_i, 2)``.
    rng : numpy.random.Generator
        Random number generator.
    max_rotation_deg : float, optional
        Largest absolute rotation in degrees.
    translation_range : tuple of float, optional
        Range of the outward translation in millimetres.
    tangential_jitter : float, optional
        Largest translation perpendicular to the outward direction in
        millimetres.
    attempts : int, optional
        Displacements tried per fragment before giving up.

    Returns
    -------
    list of numpy.ndarray or None
        Intact-to-fractured transform of each fragment, shape ``(3, 3)``. The
        largest fragment gets the identity. None if a fragment cannot be
        placed without overlap within ``attempts``.
    """
    polygons = [Polygon(f) for f in fragments]
    areas = np.array([p.area for p in polygons])
    centers = np.array([f.mean(axis=0) for f in fragments])
    whole_center = areas @ np.array([p.centroid.coords[0] for p in polygons]) / areas.sum()
    anchor = int(np.argmax(areas))
    transforms = [np.eye(3) for _ in fragments]
    placed = [polygons[anchor]]
    for i in [j for j in range(len(fragments)) if j != anchor]:
        outward = centers[i] - whole_center
        outward /= np.linalg.norm(outward) + 1e-12
        tangent = np.array([-outward[1], outward[0]])
        for _ in range(attempts):
            translation = rng.uniform(*translation_range) * outward + rng.uniform(-1, 1) * tangential_jitter * tangent
            transform = rigid_transform(rng.uniform(-max_rotation_deg, max_rotation_deg), translation, centers[i])
            moved = Polygon(apply_transform(transform, fragments[i]))
            if all(moved.intersection(p).area < 1e-6 for p in placed):
                break
        else:
            return None
        transforms[i] = transform
        placed.append(moved)
    return transforms


def make_puzzle(outline, n_fragments, rng, max_rotation_deg=12.0, translation_range=(4.0, 12.0), roughness=1.0,
                bend=2.0, attempts=20):
    """Cut an outline into fragments and displace them, re-cutting if they cannot be displaced.

    Parameters
    ----------
    outline : numpy.ndarray, shape (N, 2)
        Intact outline, first vertex not repeated.
    n_fragments : int
        Number of fragments.
    rng : numpy.random.Generator
        Random number generator.
    max_rotation_deg : float, optional
        Largest rotation in degrees.
    translation_range : tuple of float, optional
        Range of the outward translation in millimetres.
    roughness : float, optional
        Size of the small bumps of the cuts in millimetres (rms), see
        :func:`fracture_cut`.
    bend : float, optional
        Size of the slow curve of the cuts in millimetres (rms); 0 for both
        gives straight cuts.
    attempts : int, optional
        Cuts tried before giving up.

    Returns
    -------
    fragments : dict of str to numpy.ndarray
        Fragment id (``"1"``, ``"2"``, ...) to outline in the fractured pose,
        shape ``(N_i, 2)``.
    plan : dict of str to numpy.ndarray
        Fragment id to fractured-to-intact transform, shape ``(3, 3)``.

    Raises
    ------
    RuntimeError
        If no cut can be displaced without overlap within ``attempts``.
    """
    for _ in range(attempts):
        pieces = split_into_fragments(outline, n_fragments, rng, roughness=roughness, bend=bend)
        transforms = displace_fragments(pieces, rng, max_rotation_deg, translation_range)
        if transforms is not None:
            break
    else:
        raise RuntimeError(f"No displaceable cut found in {attempts} attempts")
    return assemble_puzzle(pieces, transforms)


def assemble_puzzle(pieces, transforms):
    """Number displaced pieces and build the ground-truth plan.

    Parameters
    ----------
    pieces : list of numpy.ndarray
        Fragment outlines in the intact pose, each of shape ``(N_i, 2)``.
    transforms : list of numpy.ndarray
        Intact-to-fractured transform of each piece, shape ``(3, 3)``.

    Returns
    -------
    fragments : dict of str to numpy.ndarray
        Fragment id (``"1"``, ``"2"``, ...) to outline in the fractured pose,
        shape ``(N_i, 2)``.
    plan : dict of str to numpy.ndarray
        Fragment id to fractured-to-intact transform, shape ``(3, 3)``.
    """
    ids = [str(i + 1) for i in range(len(pieces))]
    fragments = {k: apply_transform(T, p) for k, T, p in zip(ids, transforms, pieces)}
    plan = {k: np.linalg.inv(T) for k, T in zip(ids, transforms)}
    return fragments, plan
