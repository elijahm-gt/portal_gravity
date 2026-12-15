"""Portal-conforming triangle mesh, cut and re-glued along portal pairs.

In the FEA a portal is pure topology: nodes on each portal are duplicated (one
copy per side), then degrees of freedom are merged across the glued edges.
Element geometry stays in plane coordinates (T is an isometry), so the standard
P1 stiffness matrix is exact for the glued surface.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import Delaunay


@dataclass
class _PortalNodes:
    ends: tuple          # (node at p0, node at p1), original indices
    plus: np.ndarray     # interior nodes, + side copy (ordered p0 -> p1)
    minus: np.ndarray    # interior nodes, - side copy (same order)


@dataclass
class PortalMesh:
    points: np.ndarray        # (N0, 2) geometric nodes (uncut)
    tris: np.ndarray          # (M, 3) uncut connectivity
    exp_points: np.ndarray    # (Ne, 2) nodes after cutting (duplicates on portals)
    exp_tris: np.ndarray      # (M, 3) connectivity into exp_points
    dof: np.ndarray           # (Ne,) expanded node -> global DOF (after gluing)
    ndof: int
    boundary_dofs: np.ndarray
    pairs: list
    h: float
    Lx: float
    Ly: float
    portal_nodes: list = field(default_factory=list)
    center: np.ndarray = field(default_factory=lambda: np.zeros(2))
    boundary_nodes: np.ndarray = None   # original indices of outer-boundary nodes
    _locator: object = None

    def find_triangles(self, pts):
        """Index into `tris` of the triangle containing each point (-1 outside)."""
        if self._locator is None:
            self._locator = GridLocator(self.points, self.tris, self.h)
        return self._locator(pts)

    @property
    def n_elements(self):
        return len(self.tris)

    @property
    def xlim(self):
        return (self.center[0] - self.Lx, self.center[0] + self.Lx)

    @property
    def ylim(self):
        return (self.center[1] - self.Ly, self.center[1] + self.Ly)

    def inside(self, pts):
        pts = np.atleast_2d(pts)
        return ((np.abs(pts[:, 0] - self.center[0]) <= self.Lx)
                & (np.abs(pts[:, 1] - self.center[1]) <= self.Ly))


class GridLocator:
    """Point-in-triangle lookup on a uniform grid of buckets (cell ~ mesh size).
    Builds in milliseconds, which matters when many keyframe meshes are used."""

    def __init__(self, points, tris, h):
        self.points, self.tris = points, tris
        P = points[tris]                                   # (M, 3, 2)
        self.lo = points.min(0)
        self.cell = 1.5 * h
        lo = np.floor((P.min(1) - self.lo) / self.cell).astype(int)
        hi = np.floor((P.max(1) - self.lo) / self.cell).astype(int)
        self.shape = hi.max(0) + 1
        span = hi - lo + 1
        tri_ids, cells = [], []
        for dx in range(span[:, 0].max()):
            for dy in range(span[:, 1].max()):
                ok = (dx < span[:, 0]) & (dy < span[:, 1])
                tri_ids.append(np.where(ok)[0])
                cells.append((lo[ok, 0] + dx) * self.shape[1] + lo[ok, 1] + dy)
        tri_ids = np.concatenate(tri_ids)
        cells = np.concatenate(cells)
        order = np.argsort(cells, kind="stable")
        cells, tri_ids = cells[order], tri_ids[order]
        n_cells = int(self.shape[0] * self.shape[1])
        counts = np.bincount(cells, minlength=n_cells)
        K = int(counts.max())
        start = np.concatenate([[0], np.cumsum(counts)[:-1]])
        slot = np.arange(len(cells)) - start[cells]
        self.table = np.full((n_cells, K), -1)
        self.table[cells, slot] = tri_ids
        # precomputed barycentric transforms
        a, b, c = P[:, 0], P[:, 1], P[:, 2]
        self.a = a
        v0, v1 = b - a, c - a
        den = v0[:, 0] * v1[:, 1] - v0[:, 1] * v1[:, 0]
        self.inv = np.stack([np.stack([v1[:, 1], -v1[:, 0]], -1),
                             np.stack([-v0[:, 1], v0[:, 0]], -1)], 1) / den[:, None, None]

    def __call__(self, pts):
        pts = np.atleast_2d(pts)
        out = np.full(len(pts), -1)
        ij = np.floor((pts - self.lo) / self.cell).astype(int)
        ok = (ij >= 0).all(1) & (ij < self.shape).all(1)
        if not ok.any():
            return out
        cand = self.table[ij[ok, 0] * self.shape[1] + ij[ok, 1]]      # (n, K)
        valid = cand >= 0
        c = np.where(valid, cand, 0)
        w = pts[ok][:, None, :] - self.a[c]                           # (n, K, 2)
        l12 = np.einsum("nkij,nkj->nki", self.inv[c], w)
        inside = valid & (l12 >= -1e-12).all(-1) & (l12.sum(-1) <= 1 + 1e-12)
        has = inside.any(1)
        first = np.argmax(inside, axis=1)
        res = np.where(has, cand[np.arange(len(cand)), first], -1)
        out[ok] = res
        return out


def _box_points(Lx, Ly, h, rng, jitter):
    """Hexagonal lattice interior plus evenly spaced boundary nodes."""
    dy = h * np.sqrt(3) / 2
    ys = np.arange(-Ly, Ly + 1e-12, dy)
    pts = []
    for j, y in enumerate(ys):
        xs = np.arange(-Lx + (0.5 * h if j % 2 else 0.0), Lx + 1e-12, h)
        pts.append(np.column_stack([xs, np.full_like(xs, y)]))
    pts = np.vstack(pts)
    keep = (np.abs(pts[:, 0]) < Lx - 0.5 * h) & (np.abs(pts[:, 1]) < Ly - 0.5 * h)
    inner = pts[keep]
    inner = inner + rng.uniform(-1, 1, inner.shape) * jitter * h

    nx = int(np.ceil(2 * Lx / h))
    ny = int(np.ceil(2 * Ly / h))
    xb = np.linspace(-Lx, Lx, nx + 1)
    yb = np.linspace(-Ly, Ly, ny + 1)[1:-1]
    bnd = np.vstack([
        np.column_stack([xb, np.full_like(xb, -Ly)]),
        np.column_stack([xb, np.full_like(xb, Ly)]),
        np.column_stack([np.full_like(yb, -Lx), yb]),
        np.column_stack([np.full_like(yb, Lx), yb]),
    ])
    return inner, bnd


def build_mesh(Lx=10.0, Ly=10.0, h=0.1, pairs=(), jitter=0.08, seed=0,
               center=(0.0, 0.0)) -> PortalMesh:
    """Triangulate the box center +- (Lx, Ly), with mesh edges lying exactly
    along every portal, then cut and re-glue the mesh along the portal pairs."""
    pairs = list(pairs)
    portals = [p for pr in pairs for p in (pr.A, pr.B)]
    center = np.asarray(center, float)
    rng = np.random.default_rng(seed)
    inner, bnd = _box_points(Lx, Ly, h, rng, jitter)
    inner, bnd = inner + center, bnd + center

    # Sanity: portals inside the box and not touching each other
    for P in portals:
        q = np.abs(P.V - center)
        if np.any(q[:, 0] > Lx - 1.5 * h) or np.any(q[:, 1] > Ly - 1.5 * h):
            raise ValueError("portal too close to (or outside) the boundary")
    for i, P in enumerate(portals):
        samples = np.array([P.point_at(s) for s in np.linspace(0, P.length, 100)])
        for Q in portals[i + 1:]:
            if Q.distance(samples).min() < 4 * h:
                raise ValueError("portals overlap or are closer than 4h")

    # Portal-conforming strips: nodes along every segment of the portal curve plus
    # one offset row on each side give (near-)equilateral triangles whose base
    # edges lie exactly on the portal. A and B are congruent, so both get the
    # same subdivision and their nodes correspond one-to-one.
    seg_pts, strip_pts = [], []
    for P in portals:
        nodes, strip = [], []
        for a, t, nrm, L in zip(P.seg_a, P.seg_t, P.seg_n, P.seg_len):
            n = max(2 if P.is_straight else 1, int(np.ceil(L / h - 1e-9)))
            hs = L / n
            nodes.append(a + (np.arange(n) * hs)[:, None] * t)
            base = a + ((np.arange(n) + 0.5) * hs)[:, None] * t
            off = hs * np.sqrt(3) / 2
            strip += [base + off * nrm, base - off * nrm]
        nodes.append(P.p1[None])
        seg_pts.append(np.vstack(nodes))
        strip = np.vstack(strip)
        # strip points that a strongly curved portal pushed too close to the curve
        strip_pts.append(strip[P.distance(strip) > 0.45 * h])
        inner = inner[P.distance(inner) > 1.4 * h]

    seg_offsets = []
    all_pts = [bnd, inner]
    count = len(bnd) + len(inner)
    for sp_, st_ in zip(seg_pts, strip_pts):
        seg_offsets.append(np.arange(count, count + len(sp_)))
        count += len(sp_)
        all_pts.append(sp_)
        all_pts.append(st_)
        count += len(st_)
    points = np.vstack(all_pts)
    n_bnd = len(bnd)

    tri = Delaunay(points)
    tris = tri.simplices.copy()
    p = points[tris]
    area2 = ((p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1])
             - (p[:, 2, 0] - p[:, 0, 0]) * (p[:, 1, 1] - p[:, 0, 1]))
    tris = tris[np.abs(area2) > 1e-10 * h * h]
    # orient counter-clockwise
    p = points[tris]
    area2 = ((p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1])
             - (p[:, 2, 0] - p[:, 0, 0]) * (p[:, 1, 1] - p[:, 0, 1]))
    neg = area2 < 0
    tris[neg] = tris[neg][:, [0, 2, 1]]

    # Verify every portal sub-segment is a mesh edge
    edges = np.sort(np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
    N = len(points)
    edge_keys = edges[:, 0].astype(np.int64) * N + edges[:, 1]
    for idx in seg_offsets:
        seg = np.sort(np.column_stack([idx[:-1], idx[1:]]), axis=1)
        if not np.isin(seg[:, 0].astype(np.int64) * N + seg[:, 1], edge_keys).all():
            raise RuntimeError("mesh does not conform to portal; try a smaller h "
                               "or a less sharply curved portal")

    # ---- Cut: duplicate interior portal nodes for triangles on the - side ----
    exp_points = [points]
    exp_tris = tris.copy()
    next_id = len(points)
    portal_nodes = []
    centroids = points[tris].mean(axis=1)
    for P, idx in zip(portals, seg_offsets):
        interior = idx[1:-1]
        copies = np.arange(next_id, next_id + len(interior))
        next_id += len(interior)
        exp_points.append(points[interior])
        lookup = np.full(len(points), -1)
        lookup[interior] = copies
        touch = np.isin(tris, interior)
        rows = np.where(touch.any(axis=1))[0]
        rows = rows[P.signed_distance(centroids[rows]) < 0]
        sub = exp_tris[rows]
        mapped = lookup[tris[rows]]
        exp_tris[rows] = np.where(mapped >= 0, mapped, sub)
        portal_nodes.append(_PortalNodes(ends=(idx[0], idx[-1]), plus=interior, minus=copies))
    exp_points = np.vstack(exp_points)

    # ---- Glue: merge DOFs across linked portal sides (union-find) ----
    parent = np.arange(len(exp_points))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)

    for k, pr in enumerate(pairs):
        a, b = portal_nodes[2 * k], portal_nodes[2 * k + 1]
        for i, j in zip(a.plus, b.minus):
            union(i, j)
        for i, j in zip(a.minus, b.plus):
            union(i, j)
        union(a.ends[0], b.ends[0])
        union(a.ends[1], b.ends[1])

    roots = np.array([find(i) for i in range(len(exp_points))])
    _, dof = np.unique(roots, return_inverse=True)
    ndof = int(dof.max()) + 1
    boundary_dofs = np.unique(dof[:n_bnd])

    return PortalMesh(points, tris, exp_points, exp_tris, dof, ndof, boundary_dofs,
                      pairs, h, Lx, Ly, portal_nodes, center, np.arange(n_bnd))
