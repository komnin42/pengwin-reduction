"""Cut a 2D outline into fragments and displace them like a clinical fracture."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
import shapely
from shapely.geometry import LinearRing, Polygon
from shapely.geometry.polygon import orient

from .transforms import apply_transform, rigid_transform


def smooth_noise(rng, n, rms, correlation_mm, spacing=1.0):
    """Draw smooth, non-repeating random noise along a line.

    Parameters
    ----------
    rng : numpy.random.Generator
        Random number generator.
    n : int
        Number of samples.
    rms : float
        Root-mean-square size of the noise in millimetres; 0 gives zeros.
    correlation_mm : float
        Distance in millimetres at which the noise's autocorrelation drops
        to 1/e, i.e. the typical size of one bump.
    spacing : float, optional
        Distance between samples in millimetres.

    Returns
    -------
    numpy.ndarray, shape (n,)
        Gaussian-smoothed white noise scaled to ``rms``.
    """
    noise = gaussian_filter1d(rng.normal(size=n), correlation_mm / 2.0 / spacing)
    return rms * noise / noise.std()


def fracture_cut(piece, rng, roughness=1.0, bend=2.0, roughness_mm=5.0, bend_mm=20.0,
                 quantile_range=(0.35, 0.65), spacing=1.0):
    """Split a polygon in two along a random fracture line.

    Parameters
    ----------
    piece : shapely.geometry.Polygon
        Polygon to split.
    rng : numpy.random.Generator
        Random number generator.
    roughness : float, optional
        Root-mean-square size of the small irregular bumps in millimetres.
    bend : float, optional
        Root-mean-square size of the slow overall curve in millimetres.
        ``roughness=0`` and ``bend=0`` give a straight cut.
    roughness_mm : float, optional
        Typical size of one bump along the cut in millimetres.
    bend_mm : float, optional
        Typical length of one slow curve along the cut in millimetres.
    quantile_range : tuple of float, optional
        The cut passes through this quantile range of the piece's extent
        perpendicular to the cut, which avoids slivers.
    spacing : float, optional
        Distance between consecutive points of the cut in millimetres.

    Returns
    -------
    tuple of shapely.geometry.base.BaseGeometry
        The parts on either side of the cut. Either may be a MultiPolygon or
        empty if the cut was poor.

    Notes
    -----
    The cut is a straight line shifted sideways by a slow random curve
    (``bend``) plus small random bumps (``roughness``), both smoothed white
    noise, so the pattern never repeats.

    Why this shape: it copies PENGWIN's simulated 3D fractures. Measured on
    887 fracture surfaces (5 cases, all 5 simulation methods), each surface
    is a gently curved sheet, 1.4-2.0 mm off its best-fit plane, with
    irregular bumps of 0.9-1.3 mm (rms) whose autocorrelation drops to 1/e
    after 4-6 mm and shows no repetition (second peak 0.01-0.06). The
    defaults match those numbers. The earlier sum of sine waves had the right
    size (1.2 mm, 4 mm) but repeated (second peak 0.49), which gives ICP false
    fits one wavelength along the face.

    Why one sideways offset per position: the cut can never cross itself, so
    it always splits the piece cleanly.
    """
    angle = rng.uniform(0.0, np.pi)
    direction = np.array([np.cos(angle), np.sin(angle)])
    normal = np.array([-direction[1], direction[0]])
    coords = np.asarray(piece.exterior.coords)
    offset = np.quantile(coords @ normal, rng.uniform(*quantile_range))
    along = coords @ direction
    margin = 4.0 * (roughness + bend) + 5.0 * spacing
    t = np.arange(along.min() - margin, along.max() + margin, spacing)
    shift = smooth_noise(rng, len(t), bend, bend_mm, spacing)
    shift += smooth_noise(rng, len(t), roughness, roughness_mm, spacing)
    line = np.outer(t, direction) + np.outer(offset + shift, normal)
    far = 2.0 * np.ptp(coords, axis=0).max() * normal
    half_plane = Polygon(np.vstack([line, line[-1] + far, line[0] + far]))
    return piece.intersection(half_plane), piece.difference(half_plane)


def protrusion(polygon, min_width):
    """Measure how far the thin parts of a polygon stick out.

    Parameters
    ----------
    polygon : shapely.geometry.Polygon
        Fragment.
    min_width : float
        Parts thinner than this many millimetres count as thin.

    Returns
    -------
    float
        Largest distance in millimetres from the polygon to what is left after
        shrinking it by ``min_width / 2`` and growing it back.

    Notes
    -----
    Shrinking and growing back (a morphological opening) removes every part
    narrower than ``min_width``: tails, necks and wedges, but also the tips of
    sharp corners. The distance tells them apart. On 171 fragments with
    ``min_width=6``, ordinary polygon corners stuck out at most about 9 mm,
    while the thin tails left where two cuts meet at a shallow angle stuck out
    14-36 mm. The default limit of 10 mm in :func:`split_into_fragments`
    rejected about 5% of fragments before this check existed.
    """
    return polygon.hausdorff_distance(polygon.buffer(-min_width / 2).buffer(min_width / 2))


def split_into_fragments(outline, n_fragments, rng, min_fraction=0.08, min_width=6.0, max_protrusion=10.0,
                         attempts=200, **cut_options):
    """Cut an outline into connected fragments by repeatedly splitting the largest one.

    Parameters
    ----------
    outline : numpy.ndarray, shape (N, 2)
        Closed outline of the intact shape, first vertex not repeated.
    n_fragments : int
        Number of fragments to produce.
    rng : numpy.random.Generator
        Random number generator.
    min_fraction : float, optional
        Smallest allowed fragment area as a fraction of the intact area.
    min_width : float, optional
        Parts of a fragment thinner than this many millimetres count as thin.
    max_protrusion : float, optional
        A cut is rejected if a thin part of either piece sticks out further
        than this many millimetres, see :func:`protrusion`.
    attempts : int, optional
        Cuts tried per split before giving up.
    **cut_options
        Passed on to :func:`fracture_cut`.

    Returns
    -------
    list of numpy.ndarray
        Counter-clockwise outline of each fragment, shape ``(N_i, 2)``, first
        vertex not repeated, in the intact pose.

    Raises
    ------
    RuntimeError
        If no valid cut is found within ``attempts``.
    """
    whole = Polygon(outline)
    pieces = [whole]
    while len(pieces) < n_fragments:
        pieces.sort(key=lambda p: p.area)
        target = pieces.pop()
        for _ in range(attempts):
            parts = fracture_cut(target, rng, **cut_options)
            if all(p.geom_type == "Polygon" and p.area >= min_fraction * whole.area
                   and protrusion(p, min_width) <= max_protrusion for p in parts):
                break
        else:
            raise RuntimeError(f"No valid cut found in {attempts} attempts")
        pieces.extend(parts)
    return [np.asarray(orient(p).exterior.coords)[:-1] for p in pieces]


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


def contact_labels(fragments, plan, tol=1e-3):
    """Label every outline point with the fragment it touches when reduced.

    Parameters
    ----------
    fragments : dict of str to numpy.ndarray
        Fragment id to outline in the fractured pose, shape ``(N_i, 2)``.
    plan : dict of str to numpy.ndarray
        Fragment id to fractured-to-intact transform, shape ``(3, 3)``.
    tol : float, optional
        Largest distance in millimetres to another fragment's outline, in the
        intact pose, for a point to count as touching it.

    Returns
    -------
    dict of str to numpy.ndarray
        Fragment id to integer array of shape ``(N_i,)``: the id of the
        fragment each point touches (fracture surface), or 0 on the original
        outer outline. A point touching several fragments gets the closest.
    """
    intact = {k: apply_transform(plan[k], f) for k, f in fragments.items()}
    contacts = {}
    for k, points in intact.items():
        labels = np.zeros(len(points), dtype=int)
        closest = np.full(len(points), tol)
        for j, other in intact.items():
            if j != k:
                distance = shapely.distance(shapely.points(points), LinearRing(other))
                hit = distance < closest
                labels[hit], closest[hit] = int(j), distance[hit]
        contacts[k] = labels
    return contacts


def fracture_faces(fragments, plan, tol=1e-3, min_points=5):
    """Split every fragment's fracture surface into the faces to be aligned.

    Parameters
    ----------
    fragments : dict of str to numpy.ndarray
        Fragment id to outline in the fractured pose, shape ``(N_i, 2)``.
    plan : dict of str to numpy.ndarray
        Fragment id to fractured-to-intact transform, shape ``(3, 3)``.
    tol : float, optional
        Passed on to :func:`contact_labels`.
    min_points : int, optional
        A pair of faces is kept only if both sides have at least this many
        points. Fragments that only touch at a corner, where three fragments
        meet, share one or two points, which is not a fracture face.

    Returns
    -------
    dict of str to numpy.ndarray
        Key ``"k_to_j"`` to the points of fragment ``k``, in the fractured
        pose, that touch fragment ``j`` when reduced, shape ``(M, 2)``. Aligning
        ``"k_to_j"`` with ``"j_to_k"`` puts the two fragments together. Points
        keep their outline order, except that a face crossing the outline's
        first point comes in two runs.
    """
    faces = {}
    for k, labels in contact_labels(fragments, plan, tol).items():
        for j in np.unique(labels[labels > 0]):
            faces[f"{k}_to_{j}"] = fragments[k][labels == j]
    return {key: points for key, points in faces.items()
            if min(len(points), len(faces.get("_to_".join(key.split("_to_")[::-1]), []))) >= min_points}
