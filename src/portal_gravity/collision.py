"""
Convex-polygon collision geometry (no dependencies beyond numpy).

Polygons are (k, 2) arrays of vertices in counter-clockwise order.
Contacts are returned as (normal, points, depths) with the normal pointing
from the first shape towards the second.
"""

from __future__ import annotations

import numpy as np


def polygon_area(P):
    x, y = P[:, 0], P[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def polygon_centroid(P):
    x, y = P[:, 0], P[:, 1]
    xn, yn = np.roll(x, -1), np.roll(y, -1)
    cr = x * yn - xn * y
    A = 0.5 * cr.sum()
    return np.array([((x + xn) * cr).sum(), ((y + yn) * cr).sum()]) / (6 * A)


def edge_normals(P):
    """Outward unit normals of a CCW polygon's edges (edge i = P[i] -> P[i+1])."""
    e = np.roll(P, -1, axis=0) - P
    n = np.column_stack([e[:, 1], -e[:, 0]])
    return n / np.linalg.norm(n, axis=1, keepdims=True)


def clip_halfplane(P, p0, n):
    """Keep the part of polygon P with (x - p0) . n >= 0 (Sutherland-Hodgman)."""
    d = (P - p0) @ n
    out = []
    k = len(P)
    for i in range(k):
        a, b = P[i], P[(i + 1) % k]
        da, db = d[i], d[(i + 1) % k]
        if da >= 0:
            out.append(a)
        if (da >= 0) != (db >= 0):
            out.append(a + (b - a) * (da / (da - db)))
    return np.array(out) if len(out) >= 3 else None


def _max_separation(A, nA, B):
    """Largest separation of B from A over A's edge normals."""
    # sep[i] = min_j nA[i] . (B[j] - A[i])
    sep = (nA[:, None, :] * (B[None, :, :] - A[:, None, :])).sum(-1).min(axis=1)
    i = int(np.argmax(sep))
    return sep[i], i


def polygon_contact(A, B, slop=0.0):
    """Contact between convex polygons A and B (CCW).

    Returns None if separated, else (n, points, depths) with n pointing from A
    to B, up to two contact points (world coordinates) and penetration depths."""
    nA, nB = edge_normals(A), edge_normals(B)
    sepA, iA = _max_separation(A, nA, B)
    if sepA > slop:
        return None
    sepB, iB = _max_separation(B, nB, A)
    if sepB > slop:
        return None

    if sepB > sepA + 1e-3 * abs(sepA) + 1e-9:
        ref, nref, inc, nin, i, flip = B, nB, A, nA, iB, True
    else:
        ref, nref, inc, nin, i, flip = A, nA, B, nB, iA, False

    n = nref[i]
    v1, v2 = ref[i], ref[(i + 1) % len(ref)]
    # incident edge: most anti-parallel to the reference normal
    j = int(np.argmin(nin @ n))
    c = [inc[j], inc[(j + 1) % len(inc)]]

    # clip the incident edge to the side planes of the reference edge
    t = (v2 - v1) / np.linalg.norm(v2 - v1)
    for plane_p, plane_n in ((v1, t), (v2, -t)):
        d0 = (c[0] - plane_p) @ plane_n
        d1 = (c[1] - plane_p) @ plane_n
        pts = []
        if d0 >= 0:
            pts.append(c[0])
        if d1 >= 0:
            pts.append(c[1])
        if d0 * d1 < 0:
            pts.append(c[0] + (c[1] - c[0]) * (d0 / (d0 - d1)))
        if len(pts) < 2:
            if not pts:
                return None
            pts = pts * 2
        c = pts[:2]

    points, depths = [], []
    for p in c:
        sep = (p - v1) @ n
        if sep <= slop:
            points.append(p)
            depths.append(-sep)
    if not points:
        return None
    if len(points) == 2 and np.allclose(points[0], points[1]):
        points, depths = points[:1], depths[:1]
    return (-n if flip else n), np.array(points), np.array(depths)


def polygon_circle_contact(P, center, radius):
    """Contact between convex polygon P and a circle. Normal points P -> circle."""
    n_edges = edge_normals(P)
    sep = ((center - P) * n_edges).sum(1)
    i = int(np.argmax(sep))
    if sep[i] > radius:
        return None
    if sep[i] < 0:
        # centre inside the polygon: push out along the least-penetrated edge
        n = n_edges[i]
        return n, np.array([center - n * radius]), np.array([radius - sep[i]])
    # closest point on the polygon boundary
    best, best_d = None, np.inf
    k = len(P)
    for e in range(k):
        a, b = P[e], P[(e + 1) % k]
        ab = b - a
        u = np.clip((center - a) @ ab / (ab @ ab), 0, 1)
        q = a + u * ab
        d = np.hypot(*(center - q))
        if d < best_d:
            best, best_d = q, d
    if best_d > radius or best_d < 1e-12:
        return None
    n = (center - best) / best_d
    return n, np.array([best]), np.array([radius - best_d])


def segments_inside(P, seg_a, seg_e):
    """Indices of the segments a + tau e (tau in [0,1]) that pass through the
    interior of convex polygon P (Cyrus-Beck clipping, vectorised over segments)."""
    m = edge_normals(P)                                  # outward normals
    lo = np.zeros(len(seg_a))
    hi = np.ones(len(seg_a))
    for v, mk in zip(P, m):
        num = (seg_a - v) @ mk                           # <= 0 means inside this edge
        den = seg_e @ mk
        with np.errstate(divide="ignore", invalid="ignore"):
            tau = -num / den
        entering = den < 0
        leaving = den > 0
        lo = np.where(entering, np.maximum(lo, tau), lo)
        hi = np.where(leaving, np.minimum(hi, tau), hi)
        parallel_out = (den == 0) & (num > 0)
        hi = np.where(parallel_out, -1.0, hi)
    return np.where(hi - lo > 1e-9)[0]


def split_by_curve(P, portal, center):
    """Split convex polygon P along a portal curve that passes through it.

    Returns (same_side, other_side): lists of convex polygons on the side of the
    curve that `center` is on, and on the other side; None if the curve does not
    pass through P. The curve must be convex (it bends one way, as an ellipse
    arc does): the inner piece is P clipped by every crossing segment's inner
    half-plane, and the outer remainder is decomposed into convex pieces as
    P ∩ H1 ∩ ... ∩ H(i-1) ∩ not(Hi)."""
    lo, hi = portal.V.min(0), portal.V.max(0)
    if np.any(P.max(0) < lo) or np.any(P.min(0) > hi):
        return None
    segs = segments_inside(P, portal.seg_a, portal.seg_e)
    if len(segs) == 0:
        return None
    inner_n = portal.convex_sign * portal.seg_n
    outer, rem = [], P
    for j in segs:
        part = clip_halfplane(rem, portal.seg_a[j], -inner_n[j])
        if part is not None and abs(polygon_area(part)) > 1e-9:
            outer.append(part)
        rem = clip_halfplane(rem, portal.seg_a[j], inner_n[j])
        if rem is None:
            break
    inner = [rem] if rem is not None and abs(polygon_area(rem)) > 1e-9 else []
    center_inner = portal.convex_sign * portal.signed_distance(np.atleast_2d(center))[0] >= 0
    return (inner, outer) if center_inner else (outer, inner)
