"""Planet-surface animation: objects (points or rigid boxes) moving in the FEA field."""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.patches import Polygon, Rectangle
from PIL import Image

from .environment import as_environment
from .particles import ParticleSim
from .plotting import draw_portals, render_surface_background
from .rigid import RigidBody, RigidBodySim


class SurfaceAnimation:
    """Owns the simulation and the figure; `update` advances one frame."""

    def __init__(self, env, scene, g0, objects="boxes", fps=30, max_objects=40,
                 restitution=0.55, seed=1, trail_len=25):
        """`env` is a Solution (static portals) or a MovingPortalEnvironment."""
        self.env = as_environment(env)
        self.scene, self.g0 = scene, g0
        self.mode = objects
        self.fps = fps
        self.max_objects = max_objects
        self.rng = np.random.default_rng(seed)
        self.trail_len = trail_len
        self.next_drop = [0.0] * len(scene.droppers)
        self.order = []                     # spawn order of live objects
        self.trails, self.colors = {}, {}
        self.cmap = plt.get_cmap("tab10")
        self.density_cmap = plt.get_cmap("YlOrBr")

        if objects == "points":
            self.sim = ParticleSim(self.env, restitution=restitution)
        elif objects == "boxes":
            self.sim = RigidBodySim(self.env, ground_restitution=restitution)
            for (x, y, size, rho, th) in scene.initial_boxes:
                self._add_box(np.array([x, y]), np.zeros(2), size, rho, th, 0.0)
        else:
            raise ValueError("objects must be 'points' or 'boxes'")
        for P in scene.platforms:
            self.sim.add_obstacle(P)
        self._build_figure()

    # ------------------------------------------------------------ figure
    def _build_figure(self):
        env = self.env
        (x0, x1), (y0, y1) = env.xlim, env.ylim
        self.fig, ax = plt.subplots(figsize=(11, 7.2))
        self.ax = ax
        # one pre-rendered background per FEA keyframe (just one if portals are static)
        if env.moving:
            print(f"  rendering {len(env.solutions)} background keyframes", flush=True)
        px = 45 if env.moving else 60
        self.backgrounds = [render_surface_background(s, self.g0, px_per_m=px)
                            for s in env.solutions]
        self._bg_index = env.keyframe()
        self.bg = ax.imshow(self.backgrounds[self._bg_index], extent=(x0, x1, y0, y1),
                            origin="upper", interpolation="bilinear")
        sm = plt.cm.ScalarMappable(cmap="Blues", norm=plt.Normalize(0, 2.5))
        self.fig.colorbar(sm, ax=ax, shrink=0.8,
                          label=r"$|\mathbf{g}|\,/\,g_0$  (lines: equipotentials)")
        ax.add_patch(Rectangle((x0, y0 - 0.8), x1 - x0, 0.8, color="#7a5230", zorder=4))
        for P in self.scene.platforms:
            ax.add_patch(Polygon(P, closed=True, fc="#8c8c8c", ec="#3a3a3a", lw=1.2, zorder=4))
        self.portal_artists = draw_portals(ax, env.pairs)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0 - 0.8, y1)
        ax.set_aspect("equal")
        ax.set_title(f"Planet surface, $g_0$ = {self.g0} m/s$^2$ - {self.scene.description}")
        ax.set_xlabel("x [m]")
        ax.set_ylabel("height [m]")
        self.lines = LineCollection([], linewidths=1.6, zorder=8)
        ax.add_collection(self.lines)
        if self.mode == "points":
            self.dots = ax.scatter([], [], s=55, edgecolors="k", linewidths=0.8, zorder=9)
        else:
            self.polys = PolyCollection([], edgecolors="k", linewidths=0.8, zorder=9)
            ax.add_collection(self.polys)
        self.info = ax.text(0.01, 0.98, "", transform=ax.transAxes, va="top", fontsize=10,
                            bbox=dict(fc="white", alpha=0.8, ec="none"), zorder=10)
        self.speed_ax = None
        if self.scene.track_speed:
            sa = ax.inset_axes([0.64, 0.66, 0.34, 0.31])
            sa.set_facecolor((1, 1, 1, 0.85))
            sa.set_xlabel("t [s]", fontsize=8, labelpad=1)
            sa.set_ylabel("speed [m/s]", fontsize=8, labelpad=1)
            sa.tick_params(labelsize=7)
            self.speed_t, self.speed_box, self.speed_portal = [], [], []
            (self.box_line,) = sa.plot([], [], color="tab:red", lw=1.5, label="box")
            (self.portal_line,) = sa.plot([], [], color="tab:blue", lw=1.2, ls="--",
                                          label="moving portal")
            sa.legend(fontsize=7, loc="upper right")
            self.speed_ax = sa
        self.fig.tight_layout()

    # ------------------------------------------------------------ objects
    def _add_box(self, pos, vel, size, rho, theta, omega):
        body = RigidBody.box(size, density=rho, x=pos.astype(float), v=vel.astype(float),
                             theta=theta, omega=omega)
        body.color = self.density_cmap(0.25 + 0.6 * np.clip((rho - 0.5) / 1.5, 0, 1))
        i = self.sim.add(body)
        self.order.append(i)
        self.trails[i] = [pos.copy()]
        return i

    def _spawn(self):
        for k, d in enumerate(self.scene.droppers):
            if self.sim.t < self.next_drop[k]:
                continue
            pos = np.array(d.pos, float) + [self.rng.uniform(-0.5, 0.5) * d.jitter, 0]
            vel = np.array(d.vel, float)
            if self.mode == "points":
                i = int(self.sim.add(pos, vel)[0])
                self.order.append(i)
                self.colors[i] = self.cmap(i % 10)
                self.trails[i] = [pos.copy()]
            else:
                size = self.rng.uniform(*d.size)
                # wait if the drop point is still occupied
                if any(b.alive and np.hypot(*(b.x - pos)) < b.radius + 0.75 * size
                       for b in self.sim.bodies):
                    continue
                rho = self.rng.uniform(*d.density)
                self._add_box(pos, vel, size, rho, self.rng.uniform(0, np.pi / 2),
                              self.rng.uniform(-2, 2))
            self.next_drop[k] += d.every
        alive = [i for i in self.order if self._alive(i)]
        for i in alive[: max(0, len(alive) - self.max_objects)]:
            self._kill(i)
        self.order = [i for i in self.order if self._alive(i)]

    def _alive(self, i):
        return self.sim.alive[i] if self.mode == "points" else self.sim.bodies[i].alive

    def _kill(self, i):
        if self.mode == "points":
            self.sim.kill(i)
        else:
            self.sim.bodies[i].alive = False
        self.trails.pop(i, None)

    # ------------------------------------------------------------ frame
    def _update_environment_artists(self):
        if not self.env.moving:
            return
        k = self.env.keyframe()
        if k != self._bg_index:
            self.bg.set_data(self.backgrounds[k])
            self._bg_index = k
        for a in self.portal_artists:
            a.remove()
        self.portal_artists = draw_portals(self.ax, self.env.pairs)

    def _update_speed_plot(self):
        if self.speed_ax is None or self.mode != "boxes" or not self.sim.bodies:
            return
        self.speed_t.append(self.sim.t)
        self.speed_box.append(float(np.hypot(*self.sim.bodies[0].v)))
        u = max((np.hypot(*ua) + np.hypot(*ub) for ua, ub in self.env.velocities), default=0.0)
        self.speed_portal.append(float(u))
        self.box_line.set_data(self.speed_t, self.speed_box)
        self.portal_line.set_data(self.speed_t, self.speed_portal)
        self.speed_ax.set_xlim(0, max(1.0, self.sim.t))
        self.speed_ax.set_ylim(0, 1.15 * max(1.0, max(self.speed_box), max(self.speed_portal)))

    def update(self, _frame=None):
        self._spawn()
        dt = 1.0 / self.fps
        if self.mode == "points":
            tele = self.sim.step(dt)
            pos = {i: self.sim.x[i] for i in self.order}
        else:
            before = {i: self.sim.bodies[i].teleports for i in self.order}
            self.sim.step(dt)
            tele = {i: self.sim.bodies[i].teleports != before[i] for i in self.order}
            pos = {i: self.sim.bodies[i].x for i in self.order}

        segs, cols = [], []
        for i in self.order:
            tr = self.trails[i]
            if tele[i]:
                tr.append(np.array([np.nan, np.nan]))
            tr.append(pos[i].copy())
            del tr[:-self.trail_len]
            arr = np.array(tr)
            for piece in np.split(arr, np.where(np.isnan(arr[:, 0]))[0]):
                piece = piece[~np.isnan(piece[:, 0])]
                if len(piece) > 1:
                    segs.append(piece)
                    cols.append(self.colors[i] if self.mode == "points" else (0, 0, 0, 0.35))
        self.lines.set_segments(segs)
        self.lines.set_color(cols)

        if self.mode == "points":
            xy = np.array([pos[i] for i in self.order]) if self.order else np.zeros((0, 2))
            self.dots.set_offsets(xy)
            self.dots.set_facecolors([self.colors[i] for i in self.order])
            artists = (self.dots, self.lines, self.info)
        else:
            verts, fcs = [], []
            for i in self.order:
                for pc in self.sim.pieces(i):
                    verts.append(pc.poly)
                    fcs.append(self.sim.bodies[i].color)
            self.polys.set_verts(verts)
            self.polys.set_facecolors(fcs)
            artists = (self.polys, self.lines, self.info)
        self._update_environment_artists()
        self._update_speed_plot()
        self.info.set_text(f"t = {self.sim.t:5.2f} s   objects: {len(self.order)}   "
                           f"portal transits: {self.sim.total_teleports}")
        return artists

    # ------------------------------------------------------------ output
    def save_gif(self, path, n_frames, dpi=80, progress=None):
        """One draw per frame, fast palette quantisation, GIF written by Pillow."""
        self.fig.set_dpi(dpi)
        frames = []
        for f in range(n_frames):
            self.update(f)
            self.fig.canvas.draw()
            img = Image.fromarray(np.asarray(self.fig.canvas.buffer_rgba())[..., :3])
            frames.append(img.quantize(colors=128, method=Image.Quantize.FASTOCTREE))
            if progress and (f + 1) % progress == 0:
                print(f"  frame {f + 1}/{n_frames}", flush=True)
        frames[0].save(path, save_all=True, append_images=frames[1:], loop=0,
                       duration=round(1000 / self.fps), optimize=False)

    def show(self, n_frames):
        # blitting cannot redraw moving portals / inset graphs
        blit = not self.env.moving and self.speed_ax is None
        self._anim = FuncAnimation(self.fig, self.update, frames=n_frames,
                                   interval=1000 / self.fps, blit=blit, repeat=False)
        plt.show()
