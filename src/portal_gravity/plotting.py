"""Static figures: potential, field magnitude, field lines, portals, masses."""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.colors import LogNorm

PAIR_COLORS = [("tab:blue", "tab:orange"), ("tab:green", "tab:red"), ("tab:purple", "tab:brown")]


def triangulation(mesh):
    """Triangulation on the cut mesh (duplicate nodes keep portal jumps sharp)."""
    return mtri.Triangulation(mesh.exp_points[:, 0], mesh.exp_points[:, 1], mesh.exp_tris)


def draw_portals(ax, pairs, normal_len=0.8):
    """Draw portal pairs (thick segment, normal arrow, label). Returns the artists."""
    artists = []
    for k, pr in enumerate(pairs):
        ca, cb = PAIR_COLORS[k % len(PAIR_COLORS)]
        for P, col, lab in ((pr.A, ca, f"A{k + 1}"), (pr.B, cb, f"B{k + 1}")):
            artists += ax.plot(*P.V.T, color=col, lw=4,
                               solid_capstyle="butt", zorder=5)
            c = P.center
            artists.append(ax.annotate("", xy=c + normal_len * P.n, xytext=c,
                                       arrowprops=dict(arrowstyle="->", color=col, lw=1.5),
                                       zorder=6))
            artists.append(ax.text(*(c - 0.6 * P.n), lab, color=col, fontsize=10,
                                   fontweight="bold", ha="center", va="center", zorder=6,
                                   bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none",
                                             alpha=0.8)))
    return artists


def draw_masses(ax, masses):
    for m in masses:
        ax.add_patch(plt.Circle((m.x, m.y), 2 * m.sigma, fc="white", ec="black", lw=1, zorder=7))


def field_lines(sol, n_per_unit_mass=4.0):
    """Trace field lines out of every mass. Returns ([(pieces, n_teleports)], n_through)."""
    lines, n_tel = [], 0
    for m in sol.masses:
        n = max(8, int(round(n_per_unit_mass * m.M)))
        for a in np.linspace(0, 2 * np.pi, n, endpoint=False):
            start = np.array([m.x, m.y]) + 2.5 * m.sigma * np.array([np.cos(a), np.sin(a)])
            pieces, t = sol.trace_field_line(start)
            lines.append((pieces, t))
            n_tel += t > 0
    return lines, n_tel


def _finish(ax, mesh):
    ax.set_aspect("equal")
    ax.set_xlim(mesh.xlim)
    ax.set_ylim(mesh.ylim)


def plot_potential(ax, sol, title=""):
    tri = triangulation(sol.mesh)
    pc = ax.tripcolor(tri, sol.phi_nodes, shading="gouraud", cmap="viridis")
    ax.tricontour(tri, sol.phi_nodes, levels=30, colors="k", linewidths=0.4, alpha=0.6)
    plt.colorbar(pc, ax=ax, shrink=0.8, label=r"potential $\phi$")
    ax.set_title(f"{title}\npotential and equipotentials" if title else "potential")
    draw_portals(ax, sol.mesh.pairs)
    draw_masses(ax, sol.masses)
    _finish(ax, sol.mesh)


def plot_field(ax, sol, lines, title=None, vmax=None, arrows=True):
    """|g| on a log scale, field lines (cyan if they went through a portal)."""
    mesh = sol.mesh
    tri = triangulation(mesh)
    gmag = np.hypot(*sol.g_nodes.T)
    vmax = vmax or gmag.max()
    pc = ax.tripcolor(tri, np.clip(gmag, vmax * 1e-4, None), shading="gouraud", cmap="magma",
                      norm=LogNorm(vmin=vmax * 1e-3, vmax=vmax))
    plt.colorbar(pc, ax=ax, shrink=0.8, label=r"$|\mathbf{g}|$")
    for pieces, t in lines:
        col = "cyan" if t else "white"
        for seg in pieces:
            if len(seg) > 1:
                ax.plot(seg[:, 0], seg[:, 1], color=col, lw=0.7, alpha=0.9)
    if arrows:
        xs = np.linspace(*mesh.xlim, 25)[1:-1]
        ys = np.linspace(*mesh.ylim, 25)[1:-1]
        X, Y = np.meshgrid(xs, ys)
        g = sol.field_at(np.column_stack([X.ravel(), Y.ravel()]))
        gn = g / np.hypot(*g.T)[:, None]
        ax.quiver(X.ravel(), Y.ravel(), gn[:, 0], gn[:, 1], color="lightgray",
                  scale=40, width=0.002, alpha=0.6)
    ax.set_title(title or r"field $\mathbf{g}=-\nabla\phi$ (cyan lines pass through a portal)")
    draw_portals(ax, mesh.pairs)
    draw_masses(ax, sol.masses)
    _finish(ax, mesh)


def render_surface_background(sol, g0, px_per_m=60, gmax=2.5):
    """Static planet-surface picture (|g|/g0, equipotentials, direction arrows)
    as an RGB array, so animation frames only redraw the moving objects."""
    mesh = sol.mesh
    w, h = 2 * mesh.Lx, 2 * mesh.Ly
    fig = plt.figure(figsize=(w * px_per_m / 100, h * px_per_m / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    tri = triangulation(mesh)
    gmag = np.hypot(*sol.g_nodes.T) / g0
    ax.tripcolor(tri, gmag, shading="gouraud", cmap="Blues", vmin=0, vmax=gmax)
    top = float(sol.phi_nodes.max())
    ax.tricontour(tri, sol.phi_nodes, levels=np.arange(0, top + g0, g0 * 0.5),
                  colors="k", linewidths=0.4, alpha=0.35)
    xs = np.linspace(*mesh.xlim, 29)[1:-1]
    ys = np.linspace(*mesh.ylim, 18)[1:-1]
    X, Y = np.meshgrid(xs, ys)
    g = sol.field_at(np.column_stack([X.ravel(), Y.ravel()]))
    gn = g / np.hypot(*g.T)[:, None]
    ax.quiver(X.ravel(), Y.ravel(), gn[:, 0], gn[:, 1], color="0.35", scale=45,
              width=0.0018, alpha=0.7)
    ax.set_xlim(mesh.xlim)
    ax.set_ylim(mesh.ylim)
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return img
