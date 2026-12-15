"""
Interactive portal-paradox explorer (matplotlib widgets, no extra dependencies).

Sliders set the portal curvature (both portals keep the same shape), the
platform height, the height of exit portal B relative to the platform top, and
the speed of portal A. Moving a slider redraws the geometry preview; "Simulate"
builds the FEA keyframes for those parameters, runs the rigid-body simulation
and plays it back with the field magnitude, the box speed and its energy.

    python paradox_gui.py

Speed: FEA keyframes sit on a fixed grid along A's path, are solved in
threads and kept in an LRU cache, so re-simulating with only the speed changed
skips the FEA. Playback blits: the field image plus static artists are cached
per keyframe and only the moving artists are redrawn each frame.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np

from .scenes import (G0, SURFACE_HEIGHT, SURFACE_WIDTH, paradox_exit_range, paradox_platform_min,
                     paradox_scene)

QUALITY = {"fast": dict(h=0.15, spacing=0.4), "fine": dict(h=0.1, spacing=0.2)}
FPS = 30
WORKERS = max(1, min(4, (os.cpu_count() or 2) - 1))

# FEA solves shared between runs: changing only the portal speed (or anything
# else that leaves the geometry alone) re-uses every keyframe.
_SOLUTIONS = None


def solution_cache():
    global _SOLUTIONS
    if _SOLUTIONS is None:
        from .environment import SolutionCache
        _SOLUTIONS = SolutionCache(maxsize=150)
    return _SOLUTIONS


# ---------------------------------------------------------------------------
# Simulation backend (no GUI code: testable headless)
# ---------------------------------------------------------------------------
@dataclass
class ParadoxParams:
    curvature: float = 0.0          # signed bulge of both portals [m]
    platform_height: float = 3.0    # [m]
    exit_height: float = 3.0        # midpoint of B's edges above the ground [m]
    speed: float = 4.0              # speed of portal A [m/s]
    seconds: float = 5.0
    quality: str = "fast"
    gradual_stop: bool = False      # A decelerates over brake_time instead of stopping dead
    brake_time: float = 0.5         # [s]
    flexible: bool = False          # box = cells x cells rigid cells on soft joints
    cells: int = 3
    stiffness: float = 10.0         # joint spring frequency [Hz]
    damping: float = 0.5            # joint damping ratio

    def scene(self):
        return paradox_scene(platform_height=self.platform_height, exit_height=self.exit_height,
                             speed=self.speed, curvature=self.curvature,
                             brake_time=self.brake_time if self.gradual_stop else 0.0)


def check_scene(sc, h):
    """Raise ValueError with a readable message if the mesh cannot be built."""
    x0, x1 = -SURFACE_WIDTH / 2, SURFACE_WIDTH / 2
    pr = sc.pairs[0]
    A_stop = pr.A.translated(sc.motion.dir * sc.motion.distance)
    for name, P in (("B", pr.B), ("A", pr.A), ("A (stopped)", A_stop)):
        V = P.V
        if (V[:, 0].min() < x0 + 1.5 * h or V[:, 0].max() > x1 - 1.5 * h
                or V[:, 1].min() < 1.5 * h or V[:, 1].max() > SURFACE_HEIGHT - 1.5 * h):
            raise ValueError(f"portal {name} leaves the domain - lower/raise it")
    samples = np.array([pr.B.point_at(s) for s in np.linspace(0, pr.B.length, 60)])
    for P in (pr.A, A_stop):
        if P.distance(samples).min() < 4 * h:
            raise ValueError("portals A and B are too close together")


@dataclass
class ParadoxRun:
    params: ParadoxParams
    scene: object
    t: np.ndarray
    pieces: list                 # per frame: list of (k,2) polygons
    A: list                      # per frame: vertices of portal A
    B: np.ndarray
    keyframe: np.ndarray         # per frame: background index
    backgrounds: list            # per keyframe: |g|/g0 on a grid
    extent: tuple
    speed: np.ndarray
    energy: np.ndarray           # E/m - E0/m
    portal_speed: np.ndarray
    stats: dict = field(default_factory=dict)


def _field_grid(sol, res=0.1):
    cached = getattr(sol, "_gui_grid", None)
    if cached is not None and cached[0] == res:
        return cached[1]
    xs = np.arange(-SURFACE_WIDTH / 2 + res / 2, SURFACE_WIDTH / 2, res)
    ys = np.arange(res / 2, SURFACE_HEIGHT, res)
    X, Y = np.meshgrid(xs, ys)
    g = sol.field_at(np.column_stack([X.ravel(), Y.ravel()]))
    grid = (np.hypot(g[:, 0], g[:, 1]) / G0).reshape(X.shape).astype(np.float32)
    sol._gui_grid = (res, grid)
    return grid


def _field_grids(solutions):
    if WORKERS > 1 and len(solutions) > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(WORKERS) as ex:
            return list(ex.map(_field_grid, solutions))
    return [_field_grid(s) for s in solutions]


def simulate_paradox(params: ParadoxParams, progress=None) -> ParadoxRun:
    """Build the FEA keyframes and run the box. `progress(stage, fraction)`
    is called now and then so a GUI can report status."""
    from .environment import MovingPortalEnvironment
    from .rigid import RigidBody, RigidBodySim

    q = QUALITY[params.quality]
    sc = params.scene()
    check_scene(sc, q["h"])
    mesh_kw = dict(Lx=SURFACE_WIDTH / 2, Ly=SURFACE_HEIGHT / 2, h=q["h"],
                   center=(0.0, SURFACE_HEIGHT / 2))
    report = progress or (lambda *a: None)
    env = MovingPortalEnvironment(sc.pairs, sc.motion, mesh_kw, surface_gravity=G0,
                                  spacing=q["spacing"], verbose=False, cache=solution_cache(),
                                  workers=WORKERS,
                                  progress=lambda k, n: report(f"FEA keyframe {k}/{n}", 0.6 * k / n))
    report("field images", 0.6)
    backgrounds = _field_grids(env.solutions)
    report("simulating", 0.6)

    sim = RigidBodySim(env, substeps=4)
    for P in sc.platforms:
        sim.add_obstacle(P)
    x, y, size, rho, th = sc.initial_boxes[0]
    if params.flexible:
        idx = sim.add_flexible_box(size, params.cells, density=rho, x=(x, y), theta=th,
                                   hertz=params.stiffness, damping=params.damping)
    else:
        idx = [sim.add(RigidBody.box(size, density=rho, x=np.array([x, y]), theta=th))]
    bodies = [sim.bodies[i] for i in idx]
    M = sum(b.mass for b in bodies)
    energy = lambda: sum(sim.energy(i) for i in idx) / M
    E0 = energy()

    def crossed_fraction():
        return sum(b.mass for b in bodies if any(b.portal_net.values())) / M

    n = int(round(params.seconds * FPS))
    ts, pieces, As, kf, sp, en, ups, strain = [], [], [], [], [], [], [], []
    stats = dict(exit_speed=np.nan, transit_time=np.nan, dE_approach=np.nan, dE_out=np.nan,
                 max_strain=np.nan)
    for f in range(n):
        sim.step(1.0 / FPS)
        pcs = [p for i in idx for p in sim.pieces(i)]
        frac = crossed_fraction()
        # speed of the centre of mass, seen from the side most of the box is on
        ref = [i for i, b in zip(idx, bodies) if bool(any(b.portal_net.values())) == (frac >= 0.5)]
        v = sim.group_velocity(ref + [i for i in idx if i not in ref])
        E = energy() - E0
        straddling = len(pcs) > len(idx) or 0.0 < frac < 1.0
        ts.append(sim.t)
        pieces.append([p.poly.copy() for p in pcs])
        As.append(env.pairs[0].A.V.copy())
        kf.append(env.keyframe())
        sp.append(float(np.hypot(*v)))
        en.append(E)
        ups.append(float(np.hypot(*env.velocities[0][0])))
        if params.flexible and np.isnan(stats["dE_out"]) and (straddling or frac > 0):
            strain.append(_joint_strain(sim))     # only while the box is going through
        if np.isnan(stats["dE_approach"]) and straddling:
            stats["dE_approach"] = en[-2] if len(en) > 1 else 0.0
        if frac >= 0.5 and np.isnan(stats["transit_time"]):
            stats["transit_time"], stats["exit_speed"] = sim.t, sp[-1]
        if frac >= 1.0 and np.isnan(stats["dE_out"]) and not straddling:
            stats["dE_out"] = E
        if f % 15 == 0:
            report(f"simulating t = {sim.t:.1f} s", 0.6 + 0.4 * f / n)
    # final centre of mass, all cells mapped to the side of the first one
    xs = [sim.relative_map(idx[0], i) for i in idx]
    stats["final"] = sum(b.mass * (R @ b.x + t) for b, (R, t, _) in zip(bodies, xs)) / M
    stats["transits"] = min(b.teleports for b in bodies)
    if strain:
        stats["max_strain"] = float(max(strain))
    report("done", 1.0)
    return ParadoxRun(params, sc, np.array(ts), pieces, As, env.pairs[0].B.V.copy(),
                      np.array(kf), backgrounds,
                      (-SURFACE_WIDTH / 2, SURFACE_WIDTH / 2, 0.0, SURFACE_HEIGHT),
                      np.array(sp), np.array(en), np.array(ups), stats)


def _joint_strain(sim):
    """Largest joint separation (m) right now: how far the flexible box is torn
    open at its worst joint, measured through the portals."""
    worst = 0.0
    for J in sim.joints:
        A, B = sim.bodies[J.a], sim.bodies[J.b]
        R, t, _ = sim.relative_map(J.a, J.b)
        pa = A.x + _rot2(A.theta) @ J.la
        pb = R @ (B.x + _rot2(B.theta) @ J.lb) + t
        worst = max(worst, float(np.hypot(*(pa - pb))))
    return worst


def _rot2(th):
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, -s], [s, c]])


def describe(run: ParadoxRun):
    s = run.stats
    p = run.params
    mode = [m for m, on in (("gradual stop", p.gradual_stop), ("flexible box", p.flexible)) if on]
    lines = ([", ".join(mode)] if mode else []) + [
             f"exit speed     {s['exit_speed']:.2f} m/s  (portal {p.speed:g} m/s)"
             if not np.isnan(s["exit_speed"]) else "box never went through portal A"]
    if not np.isnan(s["dE_approach"]):
        lines.append(f"dE before contact {s['dE_approach']:6.2f} J/kg")
    if not np.isnan(s["dE_out"]):
        lines.append(f"dE until fully out {s['dE_out']:6.2f} J/kg")
        lines.append(f"  (u^2/2 = {0.5 * p.speed ** 2:.2f} J/kg)")
    if not np.isnan(s.get("max_strain", np.nan)):
        lines.append(f"max joint gap  {100 * s['max_strain']:.1f} cm")
    fx, fy = s["final"]
    lines.append(f"final position ({fx:+.2f}, {fy:.2f})")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# GUI
# ---------------------------------------------------------------------------
class ParadoxGUI:
    def __init__(self, params: ParadoxParams | None = None):
        import matplotlib.pyplot as plt
        from matplotlib.collections import PolyCollection
        from matplotlib.patches import Rectangle
        from matplotlib.widgets import Button, CheckButtons, RadioButtons, Slider

        self.plt = plt
        self.params = params or ParadoxParams()
        self.run = None
        self.frame = 0
        self.timer = None

        fig = plt.figure(figsize=(14.5, 8.6))
        self.fig = fig
        fig.canvas.manager.set_window_title("Portal paradox explorer") if fig.canvas.manager else None
        ax = fig.add_axes([0.04, 0.33, 0.62, 0.62])
        self.ax = ax
        ax.set_xlim(-SURFACE_WIDTH / 2, SURFACE_WIDTH / 2)
        ax.set_ylim(-0.6, SURFACE_HEIGHT)
        ax.set_aspect("equal")
        ax.set_xlabel("x [m]")
        ax.set_ylabel("height [m]")
        self.ground = ax.add_patch(Rectangle((-SURFACE_WIDTH / 2, -0.6), SURFACE_WIDTH, 0.6,
                                             color="#7a5230", zorder=4))
        self.bg = ax.imshow(np.zeros((2, 2)), extent=(-SURFACE_WIDTH / 2, SURFACE_WIDTH / 2, 0,
                                                       SURFACE_HEIGHT),
                            origin="lower", cmap="Blues", vmin=0, vmax=2.5,
                            interpolation="bilinear", zorder=0, alpha=0.0)
        fig.colorbar(self.bg, ax=ax, shrink=0.7, pad=0.01, label=r"$|\mathbf{g}|/g_0$")
        self.platform_patch = None
        (self.A_start,) = ax.plot([], [], color="tab:blue", lw=2, ls="--", alpha=0.5, zorder=5)
        (self.A_line,) = ax.plot([], [], color="tab:blue", lw=4, zorder=6, label="A (moving)")
        (self.B_line,) = ax.plot([], [], color="tab:orange", lw=4, zorder=6, label="B")
        self.A_arrow = None
        self.B_arrow = None
        self.box = PolyCollection([], facecolors="#f0a030", edgecolors="k", linewidths=1, zorder=8)
        ax.add_collection(self.box)
        self.legend = ax.legend(loc="upper right", fontsize=9)
        self.title = ax.set_title("")
        self.time_text = ax.text(0.01, 0.97, "", transform=ax.transAxes, va="top",
                                 bbox=dict(fc="white", alpha=0.8, ec="none"), zorder=10)

        # speed / energy plots
        self.ax_v = fig.add_axes([0.74, 0.66, 0.24, 0.27])
        self.ax_v.set_ylabel("speed [m/s]")
        self.ax_v.set_title("box speed", fontsize=10)
        (self.v_line,) = self.ax_v.plot([], [], color="tab:red", label="box")
        (self.u_line,) = self.ax_v.plot([], [], color="tab:blue", ls="--", label="portal A")
        self.v_cursor = self.ax_v.axvline(0, color="k", lw=0.8)
        self.ax_v.legend(fontsize=8, loc="upper right")
        self.ax_e = fig.add_axes([0.74, 0.40, 0.24, 0.19])
        self.ax_e.set_xlabel("t [s]")
        self.ax_e.set_ylabel(r"$\Delta E/m$ [J/kg]")
        self.ax_e.set_title("mechanical energy (KE + FEA potential)", fontsize=10)
        (self.e_line,) = self.ax_e.plot([], [], color="k")
        self.e_cursor = self.ax_e.axvline(0, color="k", lw=0.8)

        # sliders
        p = self.params
        mk = lambda y: fig.add_axes([0.13, y, 0.42, 0.03])
        curv = (-1.0, 1.0)                     # curvature slider range
        self.s_curv = Slider(mk(0.215), "portal curvature [m]", *curv, valinit=p.curvature,
                             valstep=0.05)
        plat_lo = paradox_platform_min(curv)  # no slider combination is invalid
        p.platform_height = float(np.clip(p.platform_height, plat_lo, 5.0))
        self.s_plat = Slider(mk(0.165), "platform height [m]", plat_lo, 5.0, valinit=p.platform_height,
                             valstep=0.1)
        lo, hi = paradox_exit_range(curvature=curv, clearance=1.5 * max(q["h"] for q in QUALITY.values()) + 0.03)
        p.exit_height = float(np.clip(p.exit_height, lo, hi))
        self.s_exit = Slider(mk(0.115), "portal B height [m]", lo, hi, valinit=p.exit_height,
                             valstep=0.1)
        self.s_speed = Slider(mk(0.065), "portal A speed [m/s]", 0.5, 10.0, valinit=p.speed,
                              valstep=0.1)
        self.s_brake = Slider(mk(0.015), "brake time [s]", 0.05, 1.0, valinit=p.brake_time,
                              valstep=0.05)
        fig.text(0.13, 0.25, "curvature < 0 bowl, > 0 dome; portal edges stay fixed.  "
                 "B height: midpoint of B's edges.  Brake time: with gradual stop.",
                 fontsize=8, color="0.3")
        for s in (self.s_curv, self.s_plat, self.s_exit, self.s_speed, self.s_brake):
            s.on_changed(self._on_slider)

        self.c_modes = CheckButtons(fig.add_axes([0.62, 0.215, 0.11, 0.075]),
                                    ("gradual stop", "flexible box"),
                                    (p.gradual_stop, p.flexible))
        self.c_modes.on_clicked(self._on_toggle)
        self.b_sim = Button(fig.add_axes([0.62, 0.135, 0.1, 0.06]), "Simulate", color="#cfe8cf",
                            hovercolor="#a8d8a8")
        self.b_sim.on_clicked(self.on_simulate)
        self.b_play = Button(fig.add_axes([0.62, 0.06, 0.1, 0.06]), "Replay")
        self.b_play.on_clicked(lambda _e: self.play())
        self.r_quality = RadioButtons(fig.add_axes([0.74, 0.03, 0.08, 0.1]), ("fast", "fine"),
                                      active=0 if p.quality == "fast" else 1)
        self.r_quality.on_clicked(self._on_quality)
        fig.text(0.74, 0.14, "FEA resolution", fontsize=9)
        self.status = fig.text(0.84, 0.13, "", fontsize=9, va="top", family="monospace")
        self.stats_text = fig.text(0.74, 0.335, "", fontsize=9, va="top", family="monospace")
        # Blitting: everything that changes during playback (plus whatever
        # overlaps it in the scene axes) is "animated": a full draw renders the
        # static rest, we keep that as a bitmap and per frame only restore it
        # and draw the animated artists on top.
        self._blit_bg = None
        self._scene_cache = {}
        self._busy = self._changed_while_busy = False
        fig.canvas.mpl_connect("draw_event", self._on_draw)
        self.preview()

    # ------------------------------------------------------------ blitting
    # Three layers:
    #   base     everything not animated (one full draw, kept as a bitmap)
    #   scene    field image + the static artists over it, cached per
    #            keyframe as a bitmap of the scene axes (the image is the
    #            expensive part and changes only every few frames)
    #   moving   portal A, its arrow, the box, labels and the plot lines,
    #            drawn every frame
    def _scene_layer(self):
        layer = [self.ground, self.platform_patch, *self.ax.spines.values(), self.A_start,
                 self.B_line, self.B_arrow, self.legend]
        return [self.bg] + sorted((a for a in layer if a is not None), key=lambda a: a.get_zorder())

    def _moving_layer(self):
        return [a for a in (self.A_line, self.A_arrow, self.box, self.time_text, self.v_line,
                            self.u_line, self.v_cursor, self.e_line, self.e_cursor)
                if a is not None]

    def _mark_animated(self):
        for a in self._scene_layer() + self._moving_layer():
            a.set_animated(True)

    def _draw_artists(self, artists):
        for a in artists:
            self.fig.draw_artist(a)

    def _on_draw(self, event):
        cv = self.fig.canvas
        if event is not None and event.canvas is not cv:
            return
        self._scene_cache = {}
        self._blit_bg = cv.copy_from_bbox(self.fig.bbox) if hasattr(cv, "copy_from_bbox") else None
        self._draw_artists(self._scene_layer() + self._moving_layer())

    def _blit(self, scene_key=None):
        """Redraw the animated artists only (falls back to a full draw).
        `scene_key` names the current field image; equal keys share the
        cached scene layer."""
        cv = self.fig.canvas
        if self._blit_bg is None:
            cv.draw_idle()
            return
        cv.restore_region(self._blit_bg)
        cached = self._scene_cache.get(scene_key) if scene_key is not None else None
        if cached is None:
            self._draw_artists(self._scene_layer())
            if scene_key is not None:
                self._scene_cache[scene_key] = cv.copy_from_bbox(self.ax.bbox.padded(4))
        else:
            cv.restore_region(cached)
        self._draw_artists(self._moving_layer())
        cv.blit(self.fig.bbox)        # no flush_events here: it would run slider
                                      # callbacks in the middle of a playback tick

    # ------------------------------------------------------------ helpers
    def _set_status(self, msg, color="0.15"):
        self.status.set_text(msg)
        self.status.set_color(color)

    def _read_params(self):
        p = self.params
        p.curvature = float(self.s_curv.val)
        p.platform_height = float(self.s_plat.val)
        p.exit_height = float(self.s_exit.val)
        p.speed = float(self.s_speed.val)
        p.brake_time = float(self.s_brake.val)
        if hasattr(self, "c_modes"):
            p.gradual_stop, p.flexible = self.c_modes.get_status()
        return p

    def _draw_arrow(self, old, P, color):
        if old is not None:
            old.remove()
        c = P.center
        arrow = self.ax.annotate("", xy=c + 0.7 * P.n, xytext=c, zorder=7,
                                 arrowprops=dict(arrowstyle="->", color=color, lw=1.5))
        arrow.set_animated(True)
        return arrow

    def _draw_geometry(self, sc, A_vertices=None):
        from matplotlib.patches import Polygon
        if self.platform_patch is not None:
            self.platform_patch.remove()
            self.platform_patch = None
        if sc.platforms:
            self.platform_patch = self.ax.add_patch(
                Polygon(sc.platforms[0], fc="#8c8c8c", ec="#3a3a3a", lw=1.2, zorder=4,
                        animated=True))
        pr = sc.pairs[0]
        self.A_start.set_data(*pr.A.V.T)
        A = pr.A.translated(sc.motion.dir * sc.motion.distance) if A_vertices is None else None
        V = A.V if A is not None else A_vertices
        self.A_line.set_data(*V.T)
        self.B_line.set_data(*pr.B.V.T)
        self.B_arrow = self._draw_arrow(self.B_arrow, pr.B, "tab:orange")
        if A is not None:
            self.A_arrow = self._draw_arrow(self.A_arrow, A, "tab:blue")

    # ------------------------------------------------------------ callbacks
    def _on_toggle(self, _label):
        self._on_change()

    def _on_quality(self, label):
        self.params.quality = label

    def _on_slider(self, _val):
        self._on_change()

    def _on_change(self):
        """A parameter changed. While a simulation is running (its progress
        updates let the GUI process events) only remember that; the finished
        run is then discarded instead of played with stale parameters."""
        if self._busy:
            self._changed_while_busy = True
            return
        self.stop()
        self.preview()

    def preview(self):
        """Geometry only: platform, box, A at start (dashed) and stop, B."""
        p = self._read_params()
        self.run = None
        self._mark_animated()
        self.bg.set_alpha(0.0)
        for l in (self.v_line, self.u_line, self.e_line):
            l.set_data([], [])
        for c in (self.v_cursor, self.e_cursor):
            c.set_xdata([0, 0])
        self.ax_v.set_xlim(0, p.seconds)
        self.ax_v.set_ylim(0, 1.6 * p.speed)
        self.ax_e.set_xlim(0, p.seconds)
        self.ax_e.set_ylim(-10, max(20, 1.5 * p.speed ** 2))
        self.time_text.set_text("")
        self.stats_text.set_text("")
        try:
            sc = p.scene()
            check_scene(sc, QUALITY[p.quality]["h"])
        except ValueError as e:
            self._set_status(f"invalid: {e}", "tab:red")
            self.fig.canvas.draw_idle()
            return
        self._draw_geometry(sc)
        x, y, size, *_ = sc.initial_boxes[0]
        n = p.cells if p.flexible else 1
        c = size / n
        sq = lambda x0, y0: np.array([(x0, y0), (x0 + c, y0), (x0 + c, y0 + c), (x0, y0 + c)])
        self.box.set_verts([sq(x - size / 2 + i * c, y - size / 2 + j * c)
                            for i in range(n) for j in range(n)])
        self.title.set_text(sc.description)
        self._set_status("preview - press Simulate")
        self.fig.canvas.draw_idle()

    def on_simulate(self, _event=None):
        if self._busy:                # Simulate clicked again during a run
            return
        self.stop()
        p = self._read_params()

        def progress(stage, frac):
            self._set_status(f"{stage}\n[{'#' * int(20 * frac):20s}]")
            self.fig.canvas.draw_idle()
            self.fig.canvas.flush_events()

        self._busy, self._changed_while_busy = True, False
        try:
            run = simulate_paradox(p, progress)
        except (ValueError, RuntimeError) as e:
            self._set_status(f"failed: {e}", "tab:red")
            self.fig.canvas.draw_idle()
            return
        finally:
            self._busy = False
        if self._changed_while_busy:
            self.preview()
            self._set_status("parameters changed while simulating\n- press Simulate again")
            self.fig.canvas.draw_idle()
            return
        self.run = r = run
        self._draw_geometry(r.scene, r.A[0])
        self.A_arrow = self._draw_arrow(self.A_arrow, r.scene.pairs[0].A, "tab:blue")
        for axp, y in ((self.ax_v, np.concatenate([r.speed, r.portal_speed])), (self.ax_e, r.energy)):
            axp.set_xlim(0, r.t[-1])
            lo, hi = float(np.min(y)), float(np.max(y))
            pad = 0.1 * max(1.0, hi - lo)
            axp.set_ylim(lo - pad, hi + pad)
        self.stats_text.set_text(describe(r))
        self._set_status("playing")
        self.bg.set_alpha(1.0)
        self.play()

    # ------------------------------------------------------------ playback
    def show_frame(self, k):
        r = self.run
        k = int(np.clip(k, 0, len(r.t) - 1))
        self.bg.set_data(r.backgrounds[r.keyframe[k]])
        self.A_line.set_data(*r.A[k].T)
        if self.A_arrow is not None:          # normal arrow rides along with A
            A0 = r.scene.pairs[0].A
            c = A0.center + (r.A[k][0] - A0.V[0])
            self.A_arrow.xy = tuple(c + 0.7 * A0.n)
            self.A_arrow.set_position(tuple(c))
        self.box.set_verts(r.pieces[k])
        self.v_line.set_data(r.t[:k + 1], r.speed[:k + 1])
        self.u_line.set_data(r.t[:k + 1], r.portal_speed[:k + 1])
        self.e_line.set_data(r.t[:k + 1], r.energy[:k + 1])
        for c in (self.v_cursor, self.e_cursor):
            c.set_xdata([r.t[k], r.t[k]])
        self.time_text.set_text(f"t = {r.t[k]:4.2f} s   |v| = {r.speed[k]:4.2f} m/s")

    def _tick(self):
        run = self.run
        if run is None or self.timer is None:
            return
        self.show_frame(self.frame)
        self._blit(int(run.keyframe[min(self.frame, len(run.t) - 1)]))
        if self.run is not run:       # a callback replaced / cleared the run meanwhile
            return
        self.frame += 1
        if self.frame >= len(run.t):
            self.stop()
            self._set_status("finished - Replay or change sliders")
            self.fig.canvas.draw_idle()

    def play(self):
        if self.run is None:
            return
        self.stop()
        self.frame = 0
        self.show_frame(0)
        self.fig.canvas.draw()        # refresh the static bitmap (limits, texts) once
        self.timer = self.fig.canvas.new_timer(interval=int(1000 / FPS))
        self.timer.add_callback(self._tick)
        self.timer.start()

    def stop(self):
        if self.timer is not None:
            self.timer.stop()
            self.timer = None

    def show(self):
        self.plt.show()


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Interactive portal-paradox explorer.")
    ap.add_argument("--curvature", type=float, default=0.0)
    ap.add_argument("--platform-height", type=float, default=3.0)
    ap.add_argument("--exit-height", type=float, default=3.0,
                    help="height of the midpoint of B's edges above the ground [m]")
    ap.add_argument("--speed", type=float, default=4.0)
    ap.add_argument("--quality", choices=list(QUALITY), default="fast")
    ap.add_argument("--gradual-stop", action="store_true", help="A decelerates instead of stopping dead")
    ap.add_argument("--brake-time", type=float, default=0.5, help="deceleration time [s]")
    ap.add_argument("--flexible", action="store_true", help="box of soft-jointed cells")
    ap.add_argument("--cells", type=int, default=3, help="flexible box: cells per side")
    ap.add_argument("--stiffness", type=float, default=10.0, help="flexible box: joint frequency [Hz]")
    ap.add_argument("--damping", type=float, default=0.5, help="flexible box: joint damping ratio")
    a = ap.parse_args(argv)
    ParadoxGUI(ParadoxParams(a.curvature, a.platform_height, a.exit_height, a.speed,
                             quality=a.quality, gradual_stop=a.gradual_stop,
                             brake_time=a.brake_time, flexible=a.flexible, cells=a.cells,
                             stiffness=a.stiffness, damping=a.damping)).show()
