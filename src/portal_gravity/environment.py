"""
What the dynamics see: the portals (with their velocities), the box bounds and
the gravitational field at the current time.

StaticEnvironment          wraps one FEA Solution (portals fixed).
MovingPortalEnvironment    one portal translates along a straight path. The
                           FEA is solved at keyframe positions along the path
                           and the field is blended linearly between the two
                           nearest keyframes. Portal geometry and velocity are
                           always exact; only the field is interpolated.

Moving portals and velocity
---------------------------
Crossing a portal maps motion *relative to the portals*:

    v_out = R (v_in - u_in) + u_out

where u_in / u_out are the velocities of the entry / exit portal. Written as
v_out = R v_in + w, with w = u_out - R u_in. A box at rest that is swallowed by
portal A moving at u therefore leaves a static B with speed |u|.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .fea import Solution, solve
from .geometry import PortalPair
from .mesh import build_mesh

_Z2 = np.zeros(2)


@dataclass
class PortalLink:
    """One traversable side of a portal pair, as the dynamics use it."""
    entry: Portal          # the portal being crossed
    pair: PortalPair
    forward: bool          # True: A -> B
    R: np.ndarray          # rotation applied on crossing
    t: np.ndarray          # translation: p_out = R p_in + t
    u_in: np.ndarray       # velocity of the entry portal
    w: np.ndarray          # velocity offset: v_out = R v_in + w

    @property
    def angle(self):
        return self.pair.angle if self.forward else -self.pair.angle


def links(pairs, velocities):
    out = []
    for pr, (uA, uB) in zip(pairs, velocities):
        R, t = pr.transform(True)
        out.append(PortalLink(pr.A, pr, True, R, t, uA, uB - R @ uA))
        Ri, ti = pr.transform(False)
        out.append(PortalLink(pr.B, pr, False, Ri, ti, uB, uA - Ri @ uB))
    return out


class StaticEnvironment:
    def __init__(self, sol: Solution):
        self.sol = sol
        self.solutions = [sol]
        mesh = sol.mesh
        self.xlim, self.ylim = mesh.xlim, mesh.ylim
        self.pairs = list(mesh.pairs)
        self.velocities = [(_Z2, _Z2)] * len(self.pairs)
        self.links = links(self.pairs, self.velocities)
        self.t = 0.0

    def set_time(self, t):
        self.t = t

    def keyframe(self):
        return 0

    @property
    def moving(self):
        return False

    def field_at(self, pts):
        return self.sol.field_at(pts)

    def potential_at(self, pts):
        return self.sol.potential_at(pts)


def as_environment(obj):
    return StaticEnvironment(obj) if isinstance(obj, Solution) else obj


# ---------------------------------------------------------------------------
@dataclass
class PortalMotion:
    """Translate one portal of one pair by `distance` along `direction` at
    constant `speed`, starting at `t_start`. With `brake_time` = 0 it stops
    dead at `distance`; with `brake_time` > 0 it decelerates uniformly over
    that time and comes to rest exactly at `distance` (braking starts early;
    if the path is too short for that, the brake time is shortened)."""
    pair: int = 0
    portal: str = "A"
    direction: tuple = (0.0, -1.0)
    distance: float = 5.0
    speed: float = 4.0
    t_start: float = 0.5
    brake_time: float = 0.0

    def __post_init__(self):
        d = np.asarray(self.direction, float)
        self.dir = d / np.linalg.norm(d)
        # braking covers speed * tau / 2; never more than the whole path
        self.tau = float(min(max(self.brake_time, 0.0), 2.0 * self.distance / self.speed))
        self.s_brake = self.distance - 0.5 * self.speed * self.tau
        self.t_brake = self.t_start + self.s_brake / self.speed
        self.t_stop = self.t_brake + self.tau

    def travel(self, t):
        if t <= self.t_start:
            return 0.0
        if t < self.t_brake:
            return self.speed * (t - self.t_start)
        if t < self.t_stop:
            d = t - self.t_brake
            return float(self.s_brake + self.speed * d - 0.5 * self.speed / self.tau * d * d)
        return float(self.distance)

    def speed_at(self, t):
        if t < self.t_start or t >= self.t_stop:
            return 0.0
        if t < self.t_brake:
            return self.speed
        return self.speed * (1.0 - (t - self.t_brake) / self.tau)

    def velocity(self, t):
        u = self.speed_at(t)
        return self.dir * u if u > 0 else _Z2

    def apply(self, base_pairs, s):
        """The portal pairs with the moving portal displaced by travel s."""
        out = list(base_pairs)
        pr = out[self.pair]
        d = self.dir * s
        if self.portal == "A":
            out[self.pair] = PortalPair(pr.A.translated(d), pr.B)
        else:
            out[self.pair] = PortalPair(pr.A, pr.B.translated(d))
        return out


def _geometry_key(pairs, mesh_kwargs, surface_gravity, masses):
    """Hashable identity of one FEA problem (portal vertices rounded to 1e-6)."""
    geo = tuple(np.round(np.concatenate([pr.A.V.ravel(), pr.B.V.ravel()]), 6).tobytes()
                for pr in pairs)
    mk = tuple(sorted((k, tuple(v) if isinstance(v, (tuple, list)) else v)
                      for k, v in mesh_kwargs.items()))
    ms = None if not masses else tuple((m.x, m.y, m.M, m.sigma) for m in masses)
    return geo, mk, surface_gravity, ms


class SolutionCache:
    """Small LRU of FEA solutions keyed by geometry, so re-running a scene
    with only the portal speed (or anything not affecting the field) changed
    costs no FEA solves at all."""

    def __init__(self, maxsize=120):
        from collections import OrderedDict
        self.maxsize = maxsize
        self._d = OrderedDict()
        self.hits = self.misses = 0

    def get(self, key):
        sol = self._d.get(key)
        if sol is not None:
            self._d.move_to_end(key)
            self.hits += 1
        else:
            self.misses += 1
        return sol

    def put(self, key, sol):
        self._d[key] = sol
        self._d.move_to_end(key)
        while len(self._d) > self.maxsize:
            self._d.popitem(last=False)

    def __len__(self):
        return len(self._d)


class MovingPortalEnvironment:
    def __init__(self, base_pairs, motion: PortalMotion, mesh_kwargs, surface_gravity=None,
                 masses=None, spacing=0.2, verbose=True, progress=None, cache=None,
                 workers=1):
        """`progress(k, n)` is called after each keyframe solve, if given.

        Keyframes sit on the fixed grid s = 0, spacing, 2 spacing, ... plus
        the stop position, so scenes that share a start position share
        keyframes. `cache` (a SolutionCache) reuses solves across instances;
        `workers` > 1 solves keyframes in threads (spsolve releases the GIL).
        """
        self.base_pairs = list(base_pairs)
        self.motion = motion
        keys = np.arange(0.0, motion.distance - 0.25 * spacing, spacing)
        self.s_keys = np.append(keys, motion.distance) if len(keys) else np.array([0.0, motion.distance])
        n = len(self.s_keys)
        self.solutions = [None] * n
        todo = []
        for k, s in enumerate(self.s_keys):
            pairs = motion.apply(self.base_pairs, s)
            key = _geometry_key(pairs, mesh_kwargs, surface_gravity, masses)
            sol = cache.get(key) if cache is not None else None
            if sol is None:
                todo.append((k, pairs, key))
            else:
                self.solutions[k] = sol

        def one(item):
            k, pairs, key = item
            return k, key, solve(build_mesh(pairs=pairs, **mesh_kwargs), masses,
                                 surface_gravity=surface_gravity)

        done = n - len(todo)
        if progress is not None and done:
            progress(done, n)
        if workers > 1 and len(todo) > 1:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(min(workers, len(todo))) as ex:
                results = ex.map(one, todo)
                for k, key, sol in results:
                    done = self._store(k, key, sol, cache, done, n, verbose, progress)
        else:
            for item in todo:
                k, key, sol = one(item)
                done = self._store(k, key, sol, cache, done, n, verbose, progress)
        mesh = self.solutions[0].mesh
        self.xlim, self.ylim = mesh.xlim, mesh.ylim
        self.set_time(0.0)

    def _store(self, k, key, sol, cache, done, n, verbose, progress):
        self.solutions[k] = sol
        if cache is not None:
            cache.put(key, sol)
        done += 1
        if verbose and done % 10 == 0:
            print(f"  keyframe {done}/{n}", flush=True)
        if progress is not None:
            progress(done, n)
        return done

    @property
    def moving(self):
        return True

    def set_time(self, t):
        self.t = t
        s = self.motion.travel(t)
        k = int(np.clip(np.searchsorted(self.s_keys, s, side="right") - 1, 0, len(self.s_keys) - 2))
        self._k = k
        self._alpha = float(np.clip((s - self.s_keys[k]) / (self.s_keys[k + 1] - self.s_keys[k]), 0, 1))
        self.pairs = self.motion.apply(self.base_pairs, s)
        u = self.motion.velocity(t)
        self.velocities = []
        for i in range(len(self.pairs)):
            if i == self.motion.pair:
                self.velocities.append((u, _Z2) if self.motion.portal == "A" else (_Z2, u))
            else:
                self.velocities.append((_Z2, _Z2))
        self.links = links(self.pairs, self.velocities)

    def keyframe(self):
        """Index of the keyframe nearest to the current portal position."""
        return self._k + (1 if self._alpha > 0.5 else 0)

    def _blend(self, fn, pts):
        a = self._alpha
        lo = getattr(self.solutions[self._k], fn)(pts)
        if a < 1e-9:
            return lo
        hi = getattr(self.solutions[self._k + 1], fn)(pts)
        return (1 - a) * lo + a * hi

    def field_at(self, pts):
        return self._blend("field_at", pts)

    def potential_at(self, pts):
        return self._blend("potential_at", pts)
