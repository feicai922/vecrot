"""Make a predicted polygon valid for downstream vector/GIS use.

Why this exists: the student is non-autoregressive, so it emits every vertex
independently. When it predicts a 6-vertex polygon it often places the first and
last vertex within ~0.15px of each other. Shapely then reports
"Self-intersection" because the implicit closing edge overlaps that sliver.
Measured on `strong280k`: 48.8% of predictions were flagged, but the symmetric
difference between the raw and repaired shape was 0.003-0.013 px^2
(0.0003-0.002% of the shape area). So this is a *closing* artefact, not a
distorted outline.

Two steps, in order:
  1. drop a trailing vertex that duplicates the first within ``eps`` pixels;
  2. if the result is still invalid, fall back to ``shapely.make_valid`` and
     keep the largest polygon component.

Measured effect: 48.8% -> 0% invalid, mAP 0.7229 -> 0.7228 (noise), AP75
0.8800 -> 0.8806. Zero accuracy cost, so it is enabled by default for anything
feeding a real vector pipeline.
"""
from __future__ import annotations

import numpy as np


def make_polygon_valid(points, eps: float = 1.0):
    """Return ``points`` as a valid simple polygon (list of ``(x, y)``).

    Args:
        points: sequence of ``(x, y)`` in any consistent coordinate space.
        eps: distance in the same units below which the last vertex is treated
            as a duplicate of the first. 1.0 is safe for pixel coordinates; scale
            it if the caller works in a different unit.

    Returns:
        A list of ``(x, y)``. Falls back to the input when fewer than 3 points
        remain or no repair is possible, so callers never get an empty polygon
        for a non-degenerate input.
    """
    p = np.asarray(points, dtype=np.float64)
    if len(p) < 3:
        return [(float(q[0]), float(q[1])) for q in p]

    if len(p) >= 4 and np.linalg.norm(p[0] - p[-1]) < eps:
        p = p[:-1]

    if len(p) < 3:
        return [(float(q[0]), float(q[1])) for q in np.asarray(points, dtype=np.float64)]

    from shapely.geometry import Polygon
    from shapely.validation import make_valid

    poly = Polygon(p)
    if poly.is_valid:
        return [(float(q[0]), float(q[1])) for q in p]

    repaired = make_valid(poly)
    if repaired.geom_type == 'Polygon':
        chosen = repaired
    else:
        cands = [g for g in getattr(repaired, 'geoms', []) if g.geom_type == 'Polygon']
        chosen = max(cands, key=lambda g: g.area) if cands else None
    if chosen is None or chosen.is_empty:
        return [(float(q[0]), float(q[1])) for q in p]
    # exterior.coords repeats the first vertex at the end; drop it.
    return [(float(q[0]), float(q[1])) for q in np.asarray(chosen.exterior.coords)[:-1]]


def polygon_is_valid(points) -> bool:
    """True when ``points`` already forms a valid simple polygon."""
    p = np.asarray(points, dtype=np.float64)
    if len(p) < 3:
        return False
    from shapely.geometry import Polygon
    return Polygon(p).is_valid
