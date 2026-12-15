"""
Point particles moving in an FEA gravity field, passing through portals.

Integration is velocity Verlet on the interpolated FEA field g(x). When a
step crosses portal A the particle's position is mapped with T (A -> B) and its
velocity rotated by R. Crossing B uses the inverse. Since the potential is
single-valued on the glued surface, (1/2)|v|^2 + phi is conserved through portals.

Collisions: inelastic bounce on the ground (bottom edge), elastic reflection off
the side walls and the ceiling.
"""

from __future__ import annotations

import numpy as np

from .environment import as_environment
from .geometry import crossing


class ParticleSim:
    """Massless point particles (see module docstring)."""

    def __init__(self, env, restitution=0.55, friction=3.0, substeps=8):
        self.env = as_environment(env)
        self.e = restitution
        self.mu = friction          # rolling-friction rate on the ground [1/s]
        self.substeps = substeps
        self.x = np.zeros((0, 2))
        self.v = np.zeros((0, 2))
        self.a = np.zeros((0, 2))
        self.alive = np.zeros(0, bool)
        self.age = np.zeros(0)
        self.teleports = np.zeros(0, int)
        self.collided = np.zeros(0, bool)
        self.just_teleported = np.zeros(0, bool)
        self.t = 0.0
        self.total_teleports = 0
        self.boxes = []          # static axis-aligned obstacles (xmin, xmax, ymin, ymax)

    def add_obstacle(self, vertices):
        """Static obstacle; points use its axis-aligned bounding box."""
        P = np.asarray(vertices, float)
        self.boxes.append((P[:, 0].min(), P[:, 0].max(), P[:, 1].min(), P[:, 1].max()))

    # ------------------------------------------------------------------
    def add(self, pos, vel):
        pos = np.atleast_2d(np.asarray(pos, float))
        vel = np.atleast_2d(np.asarray(vel, float))
        self.x = np.vstack([self.x, pos])
        self.v = np.vstack([self.v, vel])
        self.a = np.vstack([self.a, self._accel(pos)])
        n = len(pos)
        self.alive = np.concatenate([self.alive, np.ones(n, bool)])
        self.age = np.concatenate([self.age, np.zeros(n)])
        self.teleports = np.concatenate([self.teleports, np.zeros(n, int)])
        self.collided = np.concatenate([self.collided, np.zeros(n, bool)])
        self.just_teleported = np.concatenate([self.just_teleported, np.zeros(n, bool)])
        return np.arange(len(self.x) - n, len(self.x))

    def kill(self, idx):
        self.alive[idx] = False

    def _accel(self, pts):
        g = self.env.field_at(pts)
        g[~np.isfinite(g)] = 0.0
        return g

    def energy(self, idx=None):
        """Specific mechanical energy  |v|^2/2 + phi."""
        idx = np.arange(len(self.x)) if idx is None else idx
        return 0.5 * (self.v[idx] ** 2).sum(1) + self.env.potential_at(self.x[idx])

    # ------------------------------------------------------------------
    def step(self, dt):
        """Advance by dt (split into substeps). Returns bool mask of particles
        that went through a portal during this call."""
        tele_any = np.zeros(len(self.x), bool)
        h = dt / self.substeps
        t0 = self.t
        for k in range(self.substeps):
            self.env.set_time(t0 + k * h)
            tele_any |= self._substep(h)
        self.t = t0 + dt
        self.env.set_time(self.t)
        self.age[self.alive] += dt
        return tele_any

    def _substep(self, dt):
        idx = np.where(self.alive)[0]
        tele = np.zeros(len(self.x), bool)
        if len(idx) == 0:
            return tele
        x, v, a = self.x[idx], self.v[idx], self.a[idx]
        v_half = v + 0.5 * dt * a
        x_new = x + dt * v_half

        # --- portals -------------------------------------------------------
        # (tested in the frame of each entry portal, which may be moving)
        for L in self.env.links:
            rel = x_new - L.u_in * dt
            hit, _ = crossing(x, rel, L.entry)
            if not hit.any():
                continue
            u_out = L.w + L.R @ L.u_in
            x_new[hit] = rel[hit] @ L.R.T + L.t + u_out * dt
            v_half[hit] = v_half[hit] @ L.R.T + L.w
            tele[idx[hit]] = True
            # prevent a second crossing test against the exit portal
            x[hit] = x_new[hit] - 1e-9 * v_half[hit]

        # --- walls / ground ------------------------------------------------
        (xmin, xmax), (ymin, ymax) = self.env.xlim, self.env.ylim
        eps = 1e-6
        lo = x_new[:, 0] < xmin + eps
        hi = x_new[:, 0] > xmax - eps
        x_new[lo, 0] = 2 * (xmin + eps) - x_new[lo, 0]
        x_new[hi, 0] = 2 * (xmax - eps) - x_new[hi, 0]
        v_half[lo | hi, 0] *= -1
        top = x_new[:, 1] > ymax - eps
        x_new[top, 1] = 2 * (ymax - eps) - x_new[top, 1]
        v_half[top, 1] *= -1
        gnd = x_new[:, 1] < ymin + eps
        if gnd.any():
            slow = gnd & (np.abs(v_half[:, 1]) < 0.5)
            bounce = gnd & ~slow
            x_new[bounce, 1] = 2 * (ymin + eps) - x_new[bounce, 1]
            v_half[bounce, 1] *= -self.e
            # resting contact: sit on the ground and roll with friction
            x_new[slow, 1] = ymin + eps
            v_half[slow, 1] = 0.0
            v_half[slow, 0] *= np.exp(-self.mu * dt)
        self.collided[idx[lo | hi | top | gnd]] = True

        for (bx0, bx1, by0, by1) in self.boxes:
            inside = ((x_new[:, 0] > bx0) & (x_new[:, 0] < bx1)
                      & (x_new[:, 1] > by0) & (x_new[:, 1] < by1))
            for k in np.where(inside)[0]:
                # push out through the nearest face, bounce like the ground
                d = [x_new[k, 0] - bx0, bx1 - x_new[k, 0], x_new[k, 1] - by0, by1 - x_new[k, 1]]
                f = int(np.argmin(d))
                ax, lim = (0, bx0) if f == 0 else (0, bx1) if f == 1 else (1, by0) if f == 2 else (1, by1)
                x_new[k, ax] = lim
                v_half[k, ax] *= -self.e
                if f == 3:
                    v_half[k, 0] *= np.exp(-self.mu * dt)
                self.collided[idx[k]] = True

        a_new = self._accel(x_new)
        resting = gnd & (np.abs(v_half[:, 1]) < 1e-12)
        a_new[resting, 1] = np.maximum(a_new[resting, 1], 0.0)  # ground normal force
        v_new = v_half + 0.5 * dt * a_new

        self.x[idx], self.v[idx], self.a[idx] = x_new, v_new, a_new
        self.teleports[tele] += 1
        self.total_teleports += int(tele.sum())
        return tele
