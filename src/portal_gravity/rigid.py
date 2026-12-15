"""
Rigid convex bodies (boxes, general convex polygons) moving in the FEA gravity
field, colliding with each other, the ground, the walls and the portal rims,
and passing through portals.

Physics model
-------------
* Each body has its own mass and moment of inertia (from density x area), but
  it is a test mass: it does not source the gravitational field.
* Gravity is integrated over the body with a quadrature rule, so a body in a
  non-uniform field (e.g. next to a portal) feels both a net force and a torque.
* Contacts use sequential impulses (Box2D-style) with Coulomb friction,
  restitution and Baumgarte position correction.

Bodies straddling a portal
--------------------------
A body that is part-way through portal A is split along the portal line into a
main piece (the side its centre of mass is on) and a ghost piece, which is the
rest of the body mapped through the portal to sit at B. Every piece carries the
affine map (Rm, tm) from the body's own frame to where that piece actually is,
so:
  * gravity on ghost sample points is read at B and rotated back,
  * collisions of the ghost piece (with other bodies, the ground...) are mapped
    back into the body frame before impulses are applied,
  * when the centre of mass crosses the portal the body is re-anchored at the
    other side (position mapped, orientation and velocity rotated).
Portal endpoints are solid posts, so a convex body can only cross the portal
line entirely inside the opening (it can never be torn across a rim).

Flexible bodies
---------------
`add_flexible_box` builds a box from an n x n grid of small rigid cells tied
together by soft point joints (Box2D-v3 style "soft step": a spring of given
frequency and damping ratio, solved implicitly, so it is stable at any
stiffness the step can resolve). Each body records how often it has crossed
each portal (`portal_net`); a joint between cells on different sides of a
portal is evaluated through the portal's *current* map (position, rotation and
velocity offset). So when a moving portal changes speed, the cells already
through are pulled by their neighbours that are not - the box is strained
rather than having its velocity switched instantaneously.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .collision import (polygon_area, polygon_centroid, split_by_curve,
                        polygon_contact, polygon_circle_contact)
from .environment import as_environment
from .geometry import crossing


def _rot(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


def _cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


_I2 = np.eye(2)
_Z2 = np.zeros(2)


# ---------------------------------------------------------------------------
# Bodies
# ---------------------------------------------------------------------------
@dataclass
class RigidBody:
    shape: np.ndarray            # local vertices, CCW, centroid at the origin
    mass: float
    inertia: float
    samples: np.ndarray          # local quadrature points for gravity
    weights: np.ndarray          # quadrature weights (sum to 1)
    x: np.ndarray = field(default_factory=lambda: np.zeros(2))
    theta: float = 0.0
    v: np.ndarray = field(default_factory=lambda: np.zeros(2))
    omega: float = 0.0
    restitution: float = 0.3
    friction: float = 0.6
    color: object = "tab:orange"
    alive: bool = True
    teleports: int = 0
    collided: bool = False
    portal_net: dict = field(default_factory=dict)   # pair index -> net A->B crossings

    @classmethod
    def from_polygon(cls, vertices, density=1.0, **kw):
        P = np.asarray(vertices, float)
        if polygon_area(P) < 0:
            P = P[::-1]
        c = polygon_centroid(P)
        P = P - c
        area = polygon_area(P)
        x, y = P[:, 0], P[:, 1]
        xn, yn = np.roll(x, -1), np.roll(y, -1)
        cr = x * yn - xn * y
        inertia = density * (cr * (x * x + x * xn + xn * xn + y * y + y * yn + yn * yn)).sum() / 12
        # quadrature: fan triangles from the centroid, 3-point rule on each
        samples, weights = [], []
        for i in range(len(P)):
            a, b, o = P[i], P[(i + 1) % len(P)], np.zeros(2)
            tri_area = 0.5 * _cross(a, b)
            for p, q, r in ((o, a, b), (a, b, o), (b, o, a)):
                samples.append(2 / 3 * p + 1 / 6 * q + 1 / 6 * r)
                weights.append(tri_area / 3)
        weights = np.array(weights) / area
        return cls(P, density * area, inertia, np.array(samples), weights, **kw)

    @classmethod
    def box(cls, width, height=None, density=1.0, **kw):
        height = width if height is None else height
        w, h = width / 2, height / 2
        return cls.from_polygon([(-w, -h), (w, -h), (w, h), (-w, h)], density, **kw)

    def world_vertices(self):
        return self.shape @ _rot(self.theta).T + self.x

    @property
    def radius(self):
        return float(np.linalg.norm(self.shape, axis=1).max())


@dataclass
class Piece:
    body: int
    poly: np.ndarray       # vertices where this piece really is (plane coordinates)
    Rm: np.ndarray         # body-frame -> piece placement rotation
    tm: np.ndarray         # ... and translation (p_piece = Rm p + tm)
    w: np.ndarray = None   # velocity offset of this placement (moving portals)

    def __post_init__(self):
        if self.w is None:
            self.w = _Z2


@dataclass
class Joint:
    """Soft point joint: local anchor la of body a coincides with local anchor
    lb of body b (seen through the portals, see module docstring)."""
    a: int
    b: int
    la: np.ndarray
    lb: np.ndarray
    hertz: float = 5.0
    damping: float = 0.5
    impulse: np.ndarray = field(default_factory=lambda: np.zeros(2))


@dataclass
class _Contact:
    a: int
    b: int                 # -1 for static geometry
    ra: np.ndarray
    na: np.ndarray
    ta: np.ndarray
    rb: np.ndarray
    nb: np.ndarray
    tb: np.ndarray
    depth: float
    mu: float
    e: float
    off_n: float = 0.0     # relative velocity added by moving portals / posts
    off_t: float = 0.0


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------
class RigidBodySim:
    def __init__(self, env, substeps=4, iterations=12, post_radius=0.06,
                 beta=0.2, slop=0.005, ground_friction=0.7, ground_restitution=0.3):
        """`env` is a Solution (static portals) or an environment object
        (see environment.py, e.g. MovingPortalEnvironment)."""
        self.env = as_environment(env)
        self.bodies: list[RigidBody] = []
        self.substeps = substeps
        self.iterations = iterations
        self.post_radius = post_radius
        self.beta, self.slop = beta, slop
        self.ground_mu, self.ground_e = ground_friction, ground_restitution
        self.t = 0.0
        self.total_teleports = 0
        self.warm_start = 0.85
        self._impulse_cache = {}
        self.obstacles = []      # static convex polygons (CCW), e.g. platforms
        self.joints: list[Joint] = []
        self._jointed = set()    # body pairs that do not collide with each other
        self._teleported = set()

    def add_obstacle(self, vertices):
        """Add a fixed convex polygon that bodies collide with (it does not
        gravitate: the FEA field is unchanged)."""
        P = np.asarray(vertices, float)
        if polygon_area(P) < 0:
            P = P[::-1]
        self.obstacles.append(P)
        return len(self.obstacles) - 1

    # ------------------------------------------------------------------
    def add(self, body: RigidBody):
        self.bodies.append(body)
        return len(self.bodies) - 1

    def add_joint(self, a, b, anchor, hertz=5.0, damping=0.5):
        """Pin bodies a and b together at world point `anchor` (both bodies in
        their current, un-teleported placement)."""
        A, B = self.bodies[a], self.bodies[b]
        anchor = np.asarray(anchor, float)
        la = _rot(A.theta).T @ (anchor - A.x)
        lb = _rot(B.theta).T @ (anchor - B.x)
        self.joints.append(Joint(a, b, la, lb, hertz, damping))
        self._jointed.add((min(a, b), max(a, b)))
        return len(self.joints) - 1

    def add_flexible_box(self, size, n=3, density=1.0, x=(0.0, 0.0), theta=0.0,
                         hertz=5.0, damping=0.5, gap=0.02, **kw):
        """A size x size box made of n x n rigid cells joined at the corners of
        every shared edge by soft joints. Cells are shrunk by `gap` (fraction of
        a cell) so neighbours never touch; their density is raised so the total
        mass equals that of a solid box. Returns the cell indices."""
        c = size / n
        x = np.asarray(x, float)
        R = _rot(theta)
        dens = density / (1.0 - gap) ** 2
        idx = {}
        for i in range(n):
            for j in range(n):
                off = np.array([(i + 0.5) * c - size / 2, (j + 0.5) * c - size / 2])
                body = RigidBody.box(c * (1.0 - gap), density=dens, x=x + R @ off, theta=theta, **kw)
                idx[i, j] = self.add(body)
        corner = lambda i, j: x + R @ np.array([i * c - size / 2, j * c - size / 2])
        for i in range(n):
            for j in range(n):
                if i + 1 < n:      # shared vertical edge at x index i+1
                    for jj in (j, j + 1):
                        self.add_joint(idx[i, j], idx[i + 1, j], corner(i + 1, jj), hertz, damping)
                if j + 1 < n:      # shared horizontal edge at y index j+1
                    for ii in (i, i + 1):
                        self.add_joint(idx[i, j], idx[i, j + 1], corner(ii, j + 1), hertz, damping)
        return [idx[i, j] for j in range(n) for i in range(n)]

    def relative_map(self, a, b):
        """(R, t, w) taking body b's placement into body a's: positions
        p_a = R p_b + t, velocities v_a = R v_b + w, using the portals'
        current maps for every crossing one has made and the other has not."""
        A, B = self.bodies[a], self.bodies[b]
        R, t, w = _I2, _Z2, _Z2
        links = self.env.links
        for pair in set(A.portal_net) | set(B.portal_net):
            d = B.portal_net.get(pair, 0) - A.portal_net.get(pair, 0)
            if d == 0:
                continue
            # b is d crossings further A->B: bring it back through B (or forward through A)
            L = links[2 * pair + 1] if d > 0 else links[2 * pair]
            for _ in range(abs(d)):
                R, t, w = L.R @ R, L.R @ t + L.t, L.R @ w + L.w
        return R, t, w

    def group_velocity(self, idx):
        """Mass-weighted centre-of-mass velocity of bodies idx, seen from the
        placement of idx[0] (cells on the far side mapped back)."""
        M, P = 0.0, np.zeros(2)
        for i in idx:
            R, _, w = self.relative_map(idx[0], i)
            b = self.bodies[i]
            P += b.mass * (R @ b.v + w)
            M += b.mass
        return P / M

    def active(self):
        return [i for i, b in enumerate(self.bodies) if b.alive]

    # ---------------------------------------------------------- mapping
    def _map_points(self, centers, pts):
        """Where body points really are: walk the straight line from the body
        centre to each point, applying a portal map if that line crosses a
        portal. Returns (mapped points, rotation matrices (N,2,2))."""
        out = pts.copy()
        R = np.broadcast_to(_I2, (len(pts), 2, 2)).copy()
        for L in self.env.links:
            hit, _ = crossing(centers, pts, L.entry)
            if hit.any():
                out[hit] = pts[hit] @ L.R.T + L.t
                R[hit] = L.R
        return out, R

    def pieces(self, i):
        """Split body i along any portal it straddles (see module docstring)."""
        b = self.bodies[i]
        W = b.world_vertices()
        for L in self.env.links:
            split = split_by_curve(W, L.entry, b.x)
            if split is None:
                continue
            same, other = split
            out = [Piece(i, p, _I2, _Z2) for p in same]
            out += [Piece(i, p @ L.R.T + L.t, L.R, L.t, L.w) for p in other]
            return out
        return [Piece(i, W, _I2, _Z2)]

    # ---------------------------------------------------------- energy
    def energy(self, i):
        """Kinetic + rotational + gravitational potential energy of body i."""
        b = self.bodies[i]
        pts = b.samples @ _rot(b.theta).T + b.x
        mapped, _ = self._map_points(np.broadcast_to(b.x, pts.shape), pts)
        pe = b.mass * float(b.weights @ self.env.potential_at(mapped))
        return 0.5 * b.mass * b.v @ b.v + 0.5 * b.inertia * b.omega ** 2 + pe

    # ---------------------------------------------------------- stepping
    def step(self, dt):
        h = dt / self.substeps
        t0 = self.t
        for k in range(self.substeps):
            self.env.set_time(t0 + k * h)
            self._substep(h)
        self.t = t0 + dt
        self.env.set_time(self.t)

    def _gravity(self, idx):
        if not idx:
            return
        bodies = [self.bodies[i] for i in idx]
        centers, pts, owner = [], [], []
        for k, b in enumerate(bodies):
            p = b.samples @ _rot(b.theta).T + b.x
            pts.append(p)
            centers.append(np.broadcast_to(b.x, p.shape))
            owner.append(np.full(len(p), k))
        pts = np.vstack(pts)
        centers = np.vstack(centers)
        owner = np.concatenate(owner)
        mapped, R = self._map_points(centers, pts)
        g = self.env.field_at(mapped)
        g[~np.isfinite(g)] = 0.0
        g = np.einsum("nji,nj->ni", R, g)            # rotate back into the body frame
        r = pts - centers
        for k, b in enumerate(bodies):
            sel = owner == k
            w = b.weights[:, None]
            F = b.mass * (w * g[sel]).sum(0)
            tau = b.mass * (b.weights * (r[sel, 0] * g[sel, 1] - r[sel, 1] * g[sel, 0])).sum()
            b._force, b._torque = F, tau

    def _substep(self, dt):
        idx = self.active()
        self._gravity(idx)
        for i in idx:
            b = self.bodies[i]
            b.v = b.v + dt * b._force / b.mass
            b.omega += dt * b._torque / b.inertia

        self._solve_contacts(self._contacts(idx), dt)

        self._teleported = set()
        for i in idx:
            b = self.bodies[i]
            x_old = b.x.copy()
            b.x = b.x + dt * b.v
            b.theta += dt * b.omega
            self._teleport(b, x_old, dt)

    def _teleport(self, b, x_old, dt):
        """Re-anchor b on the far side if its centre crossed a portal. Done in
        the frame of the (possibly moving) entry portal: the portal sits still
        at its start-of-step position and the body moves by x_new - u_in dt."""
        for k, L in enumerate(self.env.links):
            rel = b.x - L.u_in * dt
            hit, _ = crossing(x_old, rel, L.entry)
            if hit[0]:
                u_out = L.w + L.R @ L.u_in
                b.x = L.R @ rel + L.t + u_out * dt
                b.v = L.R @ b.v + L.w
                b.theta += L.angle
                b.teleports += 1
                b.portal_net[k // 2] = b.portal_net.get(k // 2, 0) + (1 if L.forward else -1)
                self.total_teleports += 1
                self._teleported.add(id(b))
                return

    # ---------------------------------------------------------- contacts
    def _make_contact(self, pa, pb, n, p, depth, w_static=_Z2):
        """Contact between piece pa and piece pb (or static geometry moving at
        w_static if pb is None), normal n (plane frame) from a to b at plane
        point p. Pieces seen through a moving portal move at R v + w, so the
        relative velocity gets the constant offset (w_b - w_a)."""
        A = self.bodies[pa.body]
        pa_local = pa.Rm.T @ (p - pa.tm)                  # body-a native plane point
        na = pa.Rm.T @ n
        ra = pa_local - A.x
        off = (pb.w if pb is not None else w_static) - pa.w
        off_n, off_t = float(off @ n), float(off[1] * n[0] - off[0] * n[1])
        if pb is None:
            return _Contact(pa.body, -1, ra, na, np.array([-na[1], na[0]]), _Z2, _Z2, _Z2,
                            depth, np.sqrt(A.friction * self.ground_mu),
                            min(A.restitution, self.ground_e), off_n, off_t)
        B = self.bodies[pb.body]
        nb = pb.Rm.T @ n
        rb = pb.Rm.T @ (p - pb.tm) - B.x
        return _Contact(pa.body, pb.body, ra, na, np.array([-na[1], na[0]]),
                        rb, nb, np.array([-nb[1], nb[0]]), depth,
                        np.sqrt(A.friction * B.friction), min(A.restitution, B.restitution),
                        off_n, off_t)

    def _contacts(self, idx):
        pieces = [pc for i in idx for pc in self.pieces(i)]
        contacts = []
        if not pieces:
            return contacts
        (xmin, xmax), (ymin, ymax) = self.env.xlim, self.env.ylim
        posts = [(q, L.u_in) for L in self.env.links for q in (L.entry.p0, L.entry.p1)]
        # --- static: walls, ground, ceiling, portal rims
        # (coordinate index, limit, outward normal from the body into the wall)
        walls = ((0, xmin, np.array([-1.0, 0.0])), (0, xmax, np.array([1.0, 0.0])),
                 (1, ymin, np.array([0.0, -1.0])), (1, ymax, np.array([0.0, 1.0])))
        for pc in pieces:
            V = pc.poly
            for ax, lim, n in walls:
                depth = (V[:, ax] - lim) * n[ax]
                for k in np.where(depth > 0)[0]:
                    contacts.append(self._make_contact(pc, None, n, V[k], depth[k]))
            lo, hi = V.min(0), V.max(0)
            for O in self.obstacles:
                if np.any(lo > O.max(0)) or np.any(hi < O.min(0)):
                    continue
                r = polygon_contact(V, O)
                if r is not None:
                    n, pts, depths = r
                    for p, d in zip(pts, depths):
                        contacts.append(self._make_contact(pc, None, n, p, d))
            for q, uq in posts:
                if np.all(q > lo - self.post_radius) and np.all(q < hi + self.post_radius):
                    r = polygon_circle_contact(V, q, self.post_radius)
                    if r is not None:
                        n, pts, depths = r
                        for p, d in zip(pts, depths):
                            contacts.append(self._make_contact(pc, None, n, p, d, uq))
        # --- body-body: AABB broad phase over pieces
        lo = np.array([pc.poly.min(0) for pc in pieces])
        hi = np.array([pc.poly.max(0) for pc in pieces])
        owner = np.array([pc.body for pc in pieces])
        ov = ((lo[:, None, 0] <= hi[None, :, 0]) & (lo[None, :, 0] <= hi[:, None, 0])
              & (lo[:, None, 1] <= hi[None, :, 1]) & (lo[None, :, 1] <= hi[:, None, 1]))
        ov &= owner[:, None] != owner[None, :]
        for i, j in zip(*np.where(np.triu(ov, 1))):
            if self._jointed and (min(owner[i], owner[j]), max(owner[i], owner[j])) in self._jointed:
                continue
            r = polygon_contact(pieces[i].poly, pieces[j].poly)
            if r is None:
                continue
            n, pts, depths = r
            for p, d in zip(pts, depths):
                contacts.append(self._make_contact(pieces[i], pieces[j], n, p, d))
        return contacts

    # ---------------------------------------------------------- impulses
    def _solve_contacts(self, contacts, dt):
        """Sequential impulses with accumulated clamping. The inner loop runs on
        plain floats (numpy overhead on 2-vectors would dominate otherwise)."""
        jrows = self._prepare_joints(dt)
        if not contacts:
            self._impulse_cache = {}
        if not contacts and not jrows:
            return
        bodies = self.bodies
        used = sorted({c.a for c in contacts} | {c.b for c in contacts if c.b >= 0}
                      | {r[0] for r in jrows} | {r[1] for r in jrows})
        vx = {i: float(bodies[i].v[0]) for i in used}
        vy = {i: float(bodies[i].v[1]) for i in used}
        w = {i: float(bodies[i].omega) for i in used}
        rows = []
        for c in contacts:
            A = bodies[c.a]
            ima, iia = 1.0 / A.mass, 1.0 / A.inertia
            rna, rta = _cross(c.ra, c.na), _cross(c.ra, c.ta)
            kn = ima + rna * rna * iia
            kt = ima + rta * rta * iia
            A.collided = True
            if c.b >= 0:
                Bb = bodies[c.b]
                imb, iib = 1.0 / Bb.mass, 1.0 / Bb.inertia
                rnb, rtb = _cross(c.rb, c.nb), _cross(c.rb, c.tb)
                kn += imb + rnb * rnb * iib
                kt += imb + rtb * rtb * iib
                Bb.collided = True
            else:
                imb = iib = rnb = rtb = 0.0
            nax, nay, tax, tay = float(c.na[0]), float(c.na[1]), float(c.ta[0]), float(c.ta[1])
            nbx, nby, tbx, tby = float(c.nb[0]), float(c.nb[1]), float(c.tb[0]), float(c.tb[1])
            # initial approach speed -> restitution target
            vn = c.off_n - (vx[c.a] * nax + vy[c.a] * nay + w[c.a] * rna)
            if c.b >= 0:
                vn += vx[c.b] * nbx + vy[c.b] * nby + w[c.b] * rnb
            bounce = -c.e * vn if vn < -1.0 else 0.0
            target = max(bounce, self.beta / dt * max(c.depth - self.slop, 0.0))
            # warm start: reuse last step's impulse for the same contact feature
            # (key = contact point in body-a local coordinates, on a 4 cm grid)
            cth, sth = np.cos(A.theta), np.sin(A.theta)
            lx = cth * c.ra[0] + sth * c.ra[1]
            ly = -sth * c.ra[0] + cth * c.ra[1]
            key = (c.a, c.b, round(lx / 0.04), round(ly / 0.04))
            jn0, jt0 = self._impulse_cache.get(key, (0.0, 0.0))
            jn0, jt0 = self.warm_start * jn0, self.warm_start * jt0
            rows.append([c.a, c.b, nax, nay, tax, tay, rna, rta, nbx, nby, tbx, tby, rnb, rtb,
                         ima, iia, imb, iib, 1.0 / kn, 1.0 / kt, c.mu, target, jn0, jt0, key,
                         c.off_n, c.off_t])
            if jn0 or jt0:
                vx[c.a] -= (jn0 * nax + jt0 * tax) * ima
                vy[c.a] -= (jn0 * nay + jt0 * tay) * ima
                w[c.a] -= (jn0 * rna + jt0 * rta) * iia
                if c.b >= 0:
                    vx[c.b] += (jn0 * nbx + jt0 * tbx) * imb
                    vy[c.b] += (jn0 * nby + jt0 * tby) * imb
                    w[c.b] += (jn0 * rnb + jt0 * rtb) * iib

        for r in jrows:                        # warm start joints
            self._apply_joint(r, r[19], r[20], vx, vy, w)

        for _ in range(self.iterations):
            for r in jrows:
                self._solve_joint(r, vx, vy, w)
            for r in rows:
                (a, b, nax, nay, tax, tay, rna, rta, nbx, nby, tbx, tby, rnb, rtb,
                 ima, iia, imb, iib, mn, mt, mu, target, jn, jt, _, offn, offt) = r
                vn = offn - (vx[a] * nax + vy[a] * nay + w[a] * rna)
                vt = offt - (vx[a] * tax + vy[a] * tay + w[a] * rta)
                if b >= 0:
                    vn += vx[b] * nbx + vy[b] * nby + w[b] * rnb
                    vt += vx[b] * tbx + vy[b] * tby + w[b] * rtb
                jn_new = jn + mn * (target - vn)
                if jn_new < 0.0:
                    jn_new = 0.0
                dn = jn_new - jn
                lim = mu * jn_new
                jt_new = jt - mt * vt
                jt_new = -lim if jt_new < -lim else (lim if jt_new > lim else jt_new)
                dt_ = jt_new - jt
                r[22], r[23] = jn_new, jt_new
                vx[a] -= (dn * nax + dt_ * tax) * ima
                vy[a] -= (dn * nay + dt_ * tay) * ima
                w[a] -= (dn * rna + dt_ * rta) * iia
                if b >= 0:
                    vx[b] += (dn * nbx + dt_ * tbx) * imb
                    vy[b] += (dn * nby + dt_ * tby) * imb
                    w[b] += (dn * rnb + dt_ * rtb) * iib

        self._impulse_cache = {r[24]: (r[22], r[23]) for r in rows}
        for r in jrows:
            r[21].impulse = np.array([r[19], r[20]])
        for i in used:
            bodies[i].v = np.array([vx[i], vy[i]])
            bodies[i].omega = w[i]

    # ---------------------------------------------------------- joints
    def _prepare_joints(self, dt):
        """Per joint, everything in the frame of body a, as plain floats:
        [a, b, rax, ray, rbx', rby', R00, R01, R10, R11, wx, wy, Cx, Cy,
         K^-1 (4), bias rate, mass scale -> 18/19.., impulse x, y, joint, ...]"""
        rows = []
        if not self.joints:
            return rows
        bodies = self.bodies
        for J in self.joints:
            A, B = bodies[J.a], bodies[J.b]
            if not (A.alive and B.alive):
                continue
            R, t, w = self.relative_map(J.a, J.b)
            ra = _rot(A.theta) @ J.la
            rb_b = _rot(B.theta) @ J.lb                  # in b's own placement
            rb = R @ rb_b                               # ... seen from a
            C = (A.x + ra) - (R @ (B.x + rb_b) + t)
            ima, iia, imb, iib = 1 / A.mass, 1 / A.inertia, 1 / B.mass, 1 / B.inertia
            k11 = ima + imb + iia * ra[1] ** 2 + iib * rb[1] ** 2
            k12 = -iia * ra[0] * ra[1] - iib * rb[0] * rb[1]
            k22 = ima + imb + iia * ra[0] ** 2 + iib * rb[0] ** 2
            det = k11 * k22 - k12 * k12
            # soft step (Box2D v3): spring of J.hertz, damping ratio J.damping
            om = 2 * np.pi * J.hertz
            a1 = 2 * J.damping + dt * om
            a2 = dt * om * a1
            a3 = 1 / (1 + a2)
            if id(A) in self._teleported or id(B) in self._teleported:
                J.impulse = np.zeros(2)                 # frame changed: drop warm start
            jx, jy = self.warm_start * J.impulse
            rows.append([J.a, J.b, ra[0], ra[1], rb[0], rb[1], R[0, 0], R[0, 1], R[1, 0], R[1, 1],
                         w[0], w[1], C[0], C[1], k22 / det, -k12 / det, k11 / det,
                         om / a1, a2 * a3, float(jx), float(jy), J, a3, ima, iia, imb, iib,
                         rb_b[0], rb_b[1]])
        return rows

    @staticmethod
    def _apply_joint(r, px, py, vx, vy, w):
        """Apply impulse P (a's frame) to a, and -P (mapped into b's frame) to b."""
        a, b = r[0], r[1]
        ima, iia, imb, iib = r[23], r[24], r[25], r[26]
        vx[a] += ima * px
        vy[a] += ima * py
        w[a] += iia * (r[2] * py - r[3] * px)
        R00, R01, R10, R11 = r[6], r[7], r[8], r[9]
        qx, qy = -(R00 * px + R10 * py), -(R01 * px + R11 * py)   # R^T (-P)
        vx[b] += imb * qx
        vy[b] += imb * qy
        w[b] += iib * (r[27] * qy - r[28] * qx)

    def _solve_joint(self, r, vx, vy, w):
        a, b = r[0], r[1]
        rax, ray, rbx, rby = r[2], r[3], r[4], r[5]
        R00, R01, R10, R11 = r[6], r[7], r[8], r[9]
        # anchor velocities: a directly, b in its own frame then mapped
        va_x = vx[a] - w[a] * ray
        va_y = vy[a] + w[a] * rax
        ub_x = vx[b] - w[b] * r[28]
        ub_y = vy[b] + w[b] * r[27]
        vb_x = R00 * ub_x + R01 * ub_y + r[10]
        vb_y = R10 * ub_x + R11 * ub_y + r[11]
        cx = va_x - vb_x + r[17] * r[12]
        cy = va_y - vb_y + r[17] * r[13]
        i11, i12, i22 = r[14], r[15], r[16]
        px = -r[18] * (i11 * cx + i12 * cy) - r[22] * r[19]
        py = -r[18] * (i12 * cx + i22 * cy) - r[22] * r[20]
        r[19] += px
        r[20] += py
        self._apply_joint(r, px, py, vx, vy, w)
