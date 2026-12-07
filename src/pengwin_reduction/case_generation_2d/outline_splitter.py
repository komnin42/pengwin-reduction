"""Cut a 2D outline into fragments without thin protrusions."""

import numpy as np
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient

from .fracture_line_generator import fracture_cut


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
