"""
2D finite-element gravity on a plane with portals.

The Newtonian potential in 2D satisfies Poisson's equation

    laplacian(phi) = 2*pi*G*rho,        g = -grad(phi)

solved with linear (P1) triangles on the glued mesh from `mesh.py`. Boundary
conditions, either:

  * "space" (default): phi = 0 on the whole outer box, or
  * "planet surface": a flat-surface approximation of standing on a planet.
    The ground (bottom edge) is an equipotential phi = 0, a uniform field of
    strength g0 enters through the top edge (d phi/dy = g0) and the side
    walls carry no flux. Without portals this gives exactly g = (0, -g0).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .mesh import PortalMesh

G = 1.0  # gravitational constant (natural units)


@dataclass
class Mass:
    """A Gaussian mass blob of total mass M (smooths the 2D log singularity)."""
    x: float
    y: float
    M: float = 1.0
    sigma: float = 0.3

    def density(self, pts):
        r2 = (pts[:, 0] - self.x) ** 2 + (pts[:, 1] - self.y) ** 2
        return self.M / (2 * np.pi * self.sigma ** 2) * np.exp(-0.5 * r2 / self.sigma ** 2)


def _element_geometry(mesh: PortalMesh):
    p = mesh.exp_points[mesh.exp_tris]
    x, y = p[..., 0], p[..., 1]
    b = np.stack([y[:, 1] - y[:, 2], y[:, 2] - y[:, 0], y[:, 0] - y[:, 1]], axis=1)
    c = np.stack([x[:, 2] - x[:, 1], x[:, 0] - x[:, 2], x[:, 1] - x[:, 0]], axis=1)
    area2 = b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0]   # = 2 * signed area
    return b, c, area2


@dataclass
class Solution:
    mesh: PortalMesh
    phi: np.ndarray            # per DOF
    phi_nodes: np.ndarray      # per expanded node
    g_elem: np.ndarray         # (M, 2) field per element
    g_nodes: np.ndarray        # (Ne, 2) field per expanded node (side-aware average)
    masses: list
    surface_gravity: float = None

    # ---- point evaluation --------------------------------------------------
    def _locate(self, pts):
        pts = np.atleast_2d(np.asarray(pts, float))
        return pts, self.mesh.find_triangles(pts)

    def _bary(self, pts, t):
        ok = t >= 0
        lam = np.full((len(pts), 3), np.nan)
        if ok.any():
            P = self.mesh.exp_points[self.mesh.exp_tris[t[ok]]]
            v0, v1 = P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]
            w = pts[ok] - P[:, 0]
            den = v0[:, 0] * v1[:, 1] - v0[:, 1] * v1[:, 0]
            l1 = (w[:, 0] * v1[:, 1] - w[:, 1] * v1[:, 0]) / den
            l2 = (v0[:, 0] * w[:, 1] - v0[:, 1] * w[:, 0]) / den
            lam[ok] = np.column_stack([1 - l1 - l2, l1, l2])
        return lam

    def field_at(self, pts):
        """Linearly interpolated field g at plane points (NaN outside the box).
        Points next to a portal get the value from their own side."""
        pts, t = self._locate(pts)
        lam = self._bary(pts, t)
        out = np.full((len(pts), 2), np.nan)
        ok = t >= 0
        if ok.any():
            nodes = self.mesh.exp_tris[t[ok]]
            out[ok] = np.einsum("ij,ijk->ik", lam[ok], self.g_nodes[nodes])
        return out

    def potential_at(self, pts):
        pts, t = self._locate(pts)
        lam = self._bary(pts, t)
        out = np.full(len(pts), np.nan)
        ok = t >= 0
        if ok.any():
            nodes = self.mesh.exp_tris[t[ok]]
            out[ok] = np.einsum("ij,ij->i", lam[ok], self.phi_nodes[nodes])
        return out

    # ---- field lines (they pass through portals) --------------------------------------
    def trace_field_line(self, start, ds=None, max_steps=None):
        """Follow -g (uphill in phi) from `start`, i.e. trace a field line
        backwards out of a mass. Returns (pieces, n_teleports) where pieces
        is a list of (k,2) arrays split at each portal crossing."""
        mesh = self.mesh
        ds = ds or 0.5 * mesh.h
        max_steps = max_steps or int(8 * (mesh.Lx + mesh.Ly) / ds)

        def direction(p):
            g = self.field_at(p)[0]
            n = np.hypot(*g)
            if not np.isfinite(n) or n < 1e-14:
                return None
            return -g / n

        p = np.asarray(start, float)
        pieces, cur, teleports = [], [p.copy()], 0
        for _ in range(max_steps):
            d1 = direction(p)
            if d1 is None:
                break
            d2 = direction(p + 0.5 * ds * d1)
            if d2 is None:
                break
            pn = p + ds * d2
            # portal crossing?
            hit = None
            for pr in mesh.pairs:
                for P, fwd in ((pr.A, True), (pr.B, False)):
                    r = P.intersect(p, pn)
                    if r is not None and (hit is None or r[0] < hit[0]):
                        hit = (r[0], r[1], pr, fwd)
            if hit is not None:
                _, q, pr, fwd = hit
                rest = pn - q
                cur.append(q)
                pieces.append(np.array(cur))
                if fwd:
                    q2, rest2 = pr.forward(q), pr.rotate(rest)
                else:
                    q2, rest2 = pr.inverse(q), pr.rotate_inv(rest)
                pn = q2 + rest2
                cur = [q2]
                teleports += 1
            p = pn
            if not mesh.inside(p)[0]:
                break
            cur.append(p.copy())
        pieces.append(np.array(cur))
        return pieces, teleports


def solve(mesh: PortalMesh, masses=None, density=None, surface_gravity=None) -> Solution:
    """Assemble and solve  K phi = -2 pi G M rho  (+ boundary flux).

    Supply `masses` (list of Mass) and/or `density` (callable pts -> rho).

    surface_gravity=None : phi = 0 on the whole box boundary ("space").
    surface_gravity=g0   : planet-surface approximation. phi = 0 on the ground
                           (bottom edge), d phi/dn = g0 on the top edge (uniform
                           field g0 pointing down enters from above), zero flux
                           through the side walls."""
    masses = list(masses or [])
    b, c, area2 = _element_geometry(mesh)
    area = 0.5 * np.abs(area2)
    T = mesh.dof[mesh.exp_tris]  # element -> DOF

    # Stiffness  K_ij = (b_i b_j + c_i c_j) / (4 A)
    Ke = (b[:, :, None] * b[:, None, :] + c[:, :, None] * c[:, None, :]) / (4 * area)[:, None, None]
    rows = np.repeat(T, 3, axis=1).ravel()
    cols = np.tile(T, (1, 3)).ravel()
    K = sp.coo_matrix((Ke.ravel(), (rows, cols)), shape=(mesh.ndof, mesh.ndof)).tocsr()

    # Load: consistent mass matrix applied to nodal density
    rho = np.zeros(len(mesh.exp_points))
    for m in masses:
        rho += m.density(mesh.exp_points)
    if density is not None:
        rho += density(mesh.exp_points)
    rho_e = rho[mesh.exp_tris]
    Fe = (area / 12)[:, None] * (rho_e + rho_e.sum(axis=1, keepdims=True))
    F = np.bincount(T.ravel(), weights=Fe.ravel(), minlength=mesh.ndof)

    # Weak form: int grad(phi).grad(v) = -2 pi G int rho v
    rhs = -2 * np.pi * G * F
    free = np.ones(mesh.ndof, bool)
    if surface_gravity is None:
        free[mesh.boundary_dofs] = False
    else:
        bn = mesh.boundary_nodes
        by = mesh.points[bn, 1]
        ymin, ymax = mesh.ylim
        tol = 1e-9 * max(1.0, mesh.Ly)
        ground = bn[np.abs(by - ymin) < tol]
        top = bn[np.abs(by - ymax) < tol]
        free[mesh.dof[ground]] = False
        # Neumann flux on the top edge: + g0 * int v ds (trapezoid = exact for P1)
        top = top[np.argsort(mesh.points[top, 0])]
        ds = np.diff(mesh.points[top, 0])
        w = np.zeros(len(top))
        w[:-1] += 0.5 * ds
        w[1:] += 0.5 * ds
        np.add.at(rhs, mesh.dof[top], surface_gravity * w)
    phi = np.zeros(mesh.ndof)
    Kff = K[free][:, free].tocsc()
    phi[free] = spla.spsolve(Kff, rhs[free])

    # Post-processing
    phi_nodes = phi[mesh.dof]
    pe = phi_nodes[mesh.exp_tris]
    grad = np.column_stack([(pe * b).sum(1), (pe * c).sum(1)]) / area2[:, None]
    g_elem = -grad
    # area-weighted average onto expanded nodes: each side of a portal only
    # averages its own triangles, so the field stays sharp across the cut
    w = np.repeat(area, 3)
    idx = mesh.exp_tris.ravel()
    acc = np.zeros((len(mesh.exp_points), 2))
    np.add.at(acc, idx, np.repeat(g_elem, 3, axis=0) * w[:, None])
    wsum = np.bincount(idx, weights=w, minlength=len(mesh.exp_points))
    g_nodes = acc / wsum[:, None]
    return Solution(mesh, phi, phi_nodes, g_elem, g_nodes, masses, surface_gravity)
