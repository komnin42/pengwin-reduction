"""Cut a 2D outline into fragments along rough fracture lines, without thin protrusions."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient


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
