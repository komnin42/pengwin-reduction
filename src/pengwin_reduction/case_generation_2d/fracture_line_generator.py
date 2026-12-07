"""Rough fracture lines that cut a 2D piece in two."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from shapely.geometry import Polygon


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
