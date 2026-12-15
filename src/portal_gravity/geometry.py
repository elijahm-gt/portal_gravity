"""Portal geometry: portal curves, linked pairs and the rigid map between them.

A portal is an open polyline: a straight segment (2 vertices) or a sampled
curve such as a semi-ellipse. A portal pair is two *congruent* portals A and B:
a rigid motion T (rotation R + translation) maps every vertex of A onto the
matching vertex of B. Each segment has a normal n = tangent rotated +90
degrees, which defines the portal's "+" side (n points into it) and "-" side.

The plane is cut along both curves and the cut edges are re-glued crosswise:

    A(+ side)  <->  B(- side)
    A(- side)  <->  B(+ side)

so anything crossing A continues as its image under T beyond B, and anything
crossing B continues under T^-1 beyond A. Because T is an isometry this works
for any curve shape, as long as both portals have the same shape.
"""

from __future__ import annotations

import numpy as np


def _rot(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


class Portal:
    """A portal curve. `Portal(p0, p1)` is a straight segment; use
    `Portal.polyline(...)` or `Portal.semi_ellipse(...)` for curved portals."""

    def __init__(self, p0=None, p1=None, vertices=None):
        if vertices is None:
            vertices = [p0, p1]
        V = np.asarray(vertices, float)
        if V.ndim != 2 or len(V) < 2:
            raise ValueError("a portal needs at least two vertices")
        e = np.diff(V, axis=0)
        L = np.hypot(e[:, 0], e[:, 1])
        if np.any(L <= 1e-12):
            raise ValueError("portal has a zero-length segment")
        self.V = V
        self.seg_a = V[:-1]
        self.seg_e = e
        self.seg_len = L
        self.seg_t = e / L[:, None]
        self.seg_n = np.column_stack([-self.seg_t[:, 1], self.seg_t[:, 0]])
        self.cum = np.concatenate([[0.0], np.cumsum(L)])     # arclength at vertices
        self.length = float(self.cum[-1])
        # tangent / normal at the arclength midpoint (= the segment's for straight portals)
        k = int(np.clip(np.searchsorted(self.cum, 0.5 * self.length) - 1, 0, len(L) - 1))
        self.t, self.n = self.seg_t[k], self.seg_n[k]
        # turning direction: +1 if the curve bends towards its + side (CCW), -1 if
        # towards its - side; the bending side is the convex region's side.
        turn = float(np.sum(self.seg_t[:-1, 0] * self.seg_t[1:, 1]
                            - self.seg_t[:-1, 1] * self.seg_t[1:, 0]))
        self.convex_sign = 1.0 if turn >= 0 else -1.0

    # ------------------------------------------------------------ builders
    @classmethod
    def polyline(cls, vertices):
        return cls(vertices=vertices)

    @classmethod
    def semi_ellipse(cls, center, a, b, angle=0.0, segments=40, flip=False):
        """Half of the ellipse with semi-axes a (along `angle`) and b, centred at
        `center`, from +a through the +b vertex to -a. Traversed CCW, so the
        normal points into the ellipse (towards `center`); `flip` reverses the
        direction, which swaps the + and - sides."""
        th = np.linspace(0.0, np.pi, segments + 1)
        pts = np.column_stack([a * np.cos(th), b * np.sin(th)]) @ _rot(angle).T + np.asarray(center, float)
        return cls(vertices=pts[::-1] if flip else pts)

    def transformed(self, R, t):
        return Portal(vertices=self.V @ np.asarray(R).T + t)

    def translated(self, d):
        return Portal(vertices=self.V + np.asarray(d, float))

    def copy_to(self, center, angle=0.0, anchor="center"):
        """A congruent copy: rotate by `angle` about an anchor point of this
        portal, then move that anchor to `center`. Use it to build the partner
        of a curved portal. anchor="center" is the arclength midpoint of the
        curve; anchor="chord" is the midpoint of the two end points, so the
        copy's edges do not move when only the curvature changes."""
        R = _rot(angle)
        ref = self.chord_center if anchor == "chord" else self.center
        return self.transformed(R, np.asarray(center, float) - R @ ref)

    # ------------------------------------------------------------ queries
    @property
    def p0(self):
        return self.V[0]

    @property
    def p1(self):
        return self.V[-1]

    @property
    def is_straight(self):
        return len(self.V) == 2

    @property
    def chord_center(self):
        """Midpoint between the two edges (end points)."""
        return 0.5 * (self.V[0] + self.V[-1])

    @property
    def center(self):
        """The point halfway along the curve."""
        return self.point_at(0.5 * self.length)

    def point_at(self, s):
        k = int(np.clip(np.searchsorted(self.cum, s) - 1, 0, len(self.seg_len) - 1))
        return self.seg_a[k] + (s - self.cum[k]) * self.seg_t[k]

    def _nearest(self, pts):
        """For each point: distance, signed distance and index of nearest segment."""
        pts = np.atleast_2d(np.asarray(pts, float))
        w = pts[:, None, :] - self.seg_a[None, :, :]                 # (N, S, 2)
        s = np.clip((w * self.seg_t[None]).sum(-1), 0.0, self.seg_len[None])
        d = w - s[..., None] * self.seg_t[None]
        dist = np.hypot(d[..., 0], d[..., 1])
        k = np.argmin(dist, axis=1)
        rows = np.arange(len(pts))
        signed = (w[rows, k] * self.seg_n[k]).sum(-1)
        return dist[rows, k], signed, k

    def distance(self, pts):
        """Euclidean distance from points to the curve."""
        return self._nearest(pts)[0]

    def signed_distance(self, pts):
        """Signed distance to the nearest segment's line (+ on the normal side).
        For a straight portal this is the distance to its infinite line."""
        if self.is_straight:
            return (np.asarray(pts) - self.p0) @ self.n
        return self._nearest(pts)[1]

    def intersect(self, a, b):
        """Earliest crossing of step a->b with the curve: (s, q) with s in
        [0,1] the fraction along the step and q the crossing point, or None."""
        hit, s = crossing(a, b, self)
        if not hit[0]:
            return None
        return s[0], np.asarray(a, float) + s[0] * (np.asarray(b, float) - np.asarray(a, float))


class PortalPair:
    """Two linked, congruent portals. Crossing A applies T, crossing B applies T^-1."""

    def __init__(self, A: Portal, B: Portal):
        if len(A.V) != len(B.V) or abs(A.length - B.length) > 1e-9 * max(A.length, 1.0):
            raise ValueError("linked portals must have the same shape "
                             f"(lengths {A.length:.6g} vs {B.length:.6g}, "
                             f"vertices {len(A.V)} vs {len(B.V)})")
        self.A, self.B = A, B
        ca, cb = A.p1 - A.p0, B.p1 - B.p0
        if np.hypot(*ca) > 1e-9:
            theta = np.arctan2(cb[1], cb[0]) - np.arctan2(ca[1], ca[0])
        else:   # closed-ish curve: use the first segment
            theta = (np.arctan2(B.seg_t[0, 1], B.seg_t[0, 0])
                     - np.arctan2(A.seg_t[0, 1], A.seg_t[0, 0]))
        theta = (theta + np.pi) % (2 * np.pi) - np.pi      # wrap to [-pi, pi)
        self.angle = float(theta)
        self.R = _rot(theta)
        err = np.abs(self.forward(A.V) - B.V).max()
        if err > 1e-6 * max(1.0, A.length):
            raise ValueError(f"linked portals must be congruent (shape mismatch {err:.3g}); "
                             "build B with A.copy_to(center, angle)")

    def transform(self, forward=True):
        """The map as an affine (R, t): p -> R p + t."""
        if forward:
            return self.R, self.B.p0 - self.R @ self.A.p0
        return self.R.T, self.A.p0 - self.R.T @ self.B.p0

    def forward(self, x):      # A-frame -> B-frame
        return (np.asarray(x) - self.A.p0) @ self.R.T + self.B.p0

    def inverse(self, x):      # B-frame -> A-frame
        return (np.asarray(x) - self.B.p0) @ self.R + self.A.p0

    def rotate(self, v):
        return np.asarray(v) @ self.R.T

    def rotate_inv(self, v):
        return np.asarray(v) @ self.R


def crossing(a, b, P):
    """Vectorised test of steps a->b (N,2) against portal curve P.
    Returns (hit mask, fraction s along each step of the earliest crossing)."""
    a = np.atleast_2d(np.asarray(a, float))
    b = np.atleast_2d(np.asarray(b, float))
    n = len(a)
    hit = np.zeros(n, bool)
    s_out = np.full(n, np.nan)
    # cheap rejection: step bounding boxes that miss the portal's bounding box
    lo, hi = P.V.min(0), P.V.max(0)
    near = ((np.minimum(a, b) <= hi) & (np.maximum(a, b) >= lo)).all(1)
    if not near.any():
        return hit, s_out
    a, b = a[near], b[near]
    d = (b - a)[:, None, :]                                # (m, 1, 2)
    e = P.seg_e[None]                                      # (1, S, 2)
    w = P.seg_a[None] - a[:, None, :]                      # (m, S, 2)
    den = d[..., 0] * e[..., 1] - d[..., 1] * e[..., 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (w[..., 0] * e[..., 1] - w[..., 1] * e[..., 0]) / den
        u = (w[..., 0] * d[..., 1] - w[..., 1] * d[..., 0]) / den
    ok = (np.abs(den) > 1e-14) & (s >= 0) & (s <= 1) & (u >= 0) & (u <= 1)
    s = np.where(ok, s, np.inf).min(axis=1)
    h = np.isfinite(s)
    hit[near] = h
    s_out[np.where(near)[0][h]] = s[h]
    return hit, s_out


def portal_maps(pairs):
    """Yield (portal, pair, forward?) for every portal: crossing A applies the
    pair's forward map, crossing B the inverse."""
    for pr in pairs:
        yield pr.A, pr, True
        yield pr.B, pr, False
