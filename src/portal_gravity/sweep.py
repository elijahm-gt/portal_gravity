"""
Portal-paradox parameter sweep: how does the height of the exit portal B
(relative to the platform the box rests on) change what the box does?

For every exit offset the FEA keyframes are built, the paradox is simulated
headless, and the box's trajectory, speed and mechanical energy are recorded.
Cases run in parallel processes.

Energy bookkeeping
------------------
E/m = |v|^2/2 + I w^2/(2m) + <phi>, with phi the FEA potential, which is
continuous through the portals. The moving portal does work on the box while
the box straddles it; afterwards E is conserved until the box hits something.

The naive estimate assumes the field is not reshaped by the portals
(phi = g0 * y everywhere), so a box teleported up by dh would gain g0 * dh
for free on top of the u^2/2 the moving portal gives it.
"""

from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np

from .scenes import G0, SURFACE_HEIGHT, SURFACE_WIDTH, paradox_scene


@dataclass
class CaseResult:
    exit_offset: float
    t: np.ndarray
    x: np.ndarray            # (n, 2) box centre
    speed: np.ndarray
    energy: np.ndarray       # mechanical energy per unit mass
    transit_time: float      # centre crossed portal A (nan if never)
    exit_speed: float        # |v| right after the centre crossed
    out_time: float          # box fully out of B (no longer split)
    dE_portal: float         # E/m gained from start until fully out
    dE_approach: float       # ... of which before the box first touched portal A
    dE_naive: float          # u^2/2 + g0 * (y_out - y_in)
    climb: float             # highest centre height after exit, above the exit point
    transits: int
    final_x: np.ndarray
    B: tuple                 # exit portal endpoints, for plotting
    A_stop: tuple            # moving portal's final endpoints
    platform: np.ndarray
    build_s: float
    sim_s: float


def run_case(exit_offset, platform_height=3.0, speed=4.0, seconds=5.0, h=0.1,
             spacing=0.2, fps=60, gif=None):
    """Build the environment, simulate the paradox, return a CaseResult.
    If `gif` is a path, also render an animation of the same case."""
    import matplotlib
    matplotlib.use("Agg")
    from .environment import MovingPortalEnvironment
    from .rigid import RigidBody, RigidBodySim

    sc = paradox_scene(platform_height=platform_height, exit_offset=exit_offset, speed=speed)
    t0 = time.perf_counter()
    mesh_kw = dict(Lx=SURFACE_WIDTH / 2, Ly=SURFACE_HEIGHT / 2, h=h,
                   center=(0.0, SURFACE_HEIGHT / 2))
    env = MovingPortalEnvironment(sc.pairs, sc.motion, mesh_kw, surface_gravity=G0,
                                  spacing=spacing, verbose=False)
    build_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    sim = RigidBodySim(env, substeps=8)
    for P in sc.platforms:
        sim.add_obstacle(P)
    x, y, size, rho, th = sc.initial_boxes[0]
    i = sim.add(RigidBody.box(size, density=rho, x=np.array([x, y]), theta=th))
    b = sim.bodies[i]
    m = b.mass

    ts, xs, vs, Es = [], [], [], []
    transit_time = exit_speed = out_time = np.nan
    E_out = np.nan
    E_touch = np.nan
    y_in = y
    y_exit = np.nan
    for _ in range(int(round(seconds * fps))):
        sim.step(1.0 / fps)
        E = sim.energy(i) / m
        ts.append(sim.t)
        xs.append(b.x.copy())
        vs.append(float(np.hypot(*b.v)))
        if np.isnan(E_touch) and len(sim.pieces(i)) > 1:
            E_touch = Es[-1]                  # last energy before the box touched A
        Es.append(E)
        if b.teleports >= 1 and np.isnan(transit_time):
            transit_time, exit_speed = sim.t, float(np.hypot(*b.v))
        if not np.isnan(transit_time) and np.isnan(out_time) and len(sim.pieces(i)) == 1:
            out_time, E_out, y_exit = sim.t, E, float(b.x[1])
    sim_s = time.perf_counter() - t0
    xs = np.array(xs)
    ts = np.array(ts)

    after = ts >= (out_time if not np.isnan(out_time) else np.inf)
    climb = float(xs[after, 1].max() - y_exit) if after.any() else np.nan
    pr = env.pairs[0]
    res = CaseResult(
        exit_offset=exit_offset, t=ts, x=xs, speed=np.array(vs), energy=np.array(Es),
        transit_time=transit_time, exit_speed=exit_speed, out_time=out_time,
        dE_portal=float(E_out - Es[0]) if not np.isnan(E_out) else np.nan,
        dE_approach=float(E_touch - Es[0]) if not np.isnan(E_touch) else np.nan,
        dE_naive=0.5 * speed ** 2 + G0 * (y_exit - y_in) if not np.isnan(y_exit) else np.nan,
        climb=climb, transits=b.teleports, final_x=b.x.copy(),
        B=(pr.B.p0.copy(), pr.B.p1.copy()), A_stop=(pr.A.p0.copy(), pr.A.p1.copy()),
        platform=sc.platforms[0] if sc.platforms else None, build_s=build_s, sim_s=sim_s)

    if gif:
        from .animation import SurfaceAnimation
        env.set_time(0.0)
        anim = SurfaceAnimation(env, sc, G0, objects="boxes", fps=30)
        anim.save_gif(gif, int(round(seconds * 30)))
    return res


# ---------------------------------------------------------------------------
def plot_sweep(results, speed, path):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon, Rectangle

    results = sorted(results, key=lambda r: r.exit_offset)
    cmap = plt.get_cmap("viridis")
    cols = [cmap(k / max(1, len(results) - 1)) for k in range(len(results))]
    fig, axs = plt.subplots(2, 2, figsize=(15, 10))

    # (a) geometry + trajectories after the box is fully out
    ax = axs[0, 0]
    r0 = results[0]
    ax.add_patch(Rectangle((-SURFACE_WIDTH / 2, -0.5), SURFACE_WIDTH, 0.5, color="#7a5230"))
    if r0.platform is not None:
        ax.add_patch(Polygon(r0.platform, fc="#8c8c8c", ec="#3a3a3a"))
    ax.plot(*np.array(r0.A_stop).T, color="tab:blue", lw=4, solid_capstyle="butt")
    ax.text(*np.mean(r0.A_stop, axis=0) + [0, 0.35], "A (stopped)", color="tab:blue",
            ha="center", fontsize=9)
    for r, c in zip(results, cols):
        ax.plot(*np.array(r.B).T, color=c, lw=4, solid_capstyle="butt", alpha=0.9)
        sel = r.t >= (r.transit_time if not np.isnan(r.transit_time) else np.inf)
        ax.plot(r.x[sel, 0], r.x[sel, 1], color=c, lw=1.6, label=f"B {r.exit_offset:+g} m")
        ax.plot(*r.final_x, "s", color=c, ms=7, mec="k")
    ax.set_xlim(-SURFACE_WIDTH / 2, SURFACE_WIDTH / 2)
    ax.set_ylim(-0.5, SURFACE_HEIGHT)
    ax.set_aspect("equal")
    ax.set_title("Exit portals B and box-centre paths after transit (squares: final position)")
    ax.legend(fontsize=8, loc="upper right", title="exit offset", title_fontsize=8)

    # (b) speed
    ax = axs[0, 1]
    for r, c in zip(results, cols):
        ax.plot(r.t, r.speed, color=c, lw=1.4, label=f"{r.exit_offset:+g} m")
    ax.axhline(speed, color="tab:blue", ls="--", lw=1, label="portal speed")
    ax.set_xlabel("t [s]")
    ax.set_ylabel("box speed [m/s]")
    ax.set_title("Box speed")
    ax.legend(fontsize=8)

    # (c) mechanical energy
    ax = axs[1, 0]
    for r, c in zip(results, cols):
        ax.plot(r.t, r.energy - r.energy[0], color=c, lw=1.4, label=f"{r.exit_offset:+g} m")
    ax.axhline(0.5 * speed ** 2, color="tab:blue", ls="--", lw=1, label=r"$u^2/2$")
    ax.set_xlabel("t [s]")
    ax.set_ylabel(r"$\Delta E/m$  [J/kg]  (KE + FEA potential)")
    ax.set_title("Mechanical energy change (drops are collisions)")
    ax.legend(fontsize=8)

    # (d) summary vs exit offset
    ax = axs[1, 1]
    off = np.array([r.exit_offset for r in results])
    ax.plot(off, [r.dE_portal for r in results], "o-", color="k",
            label=r"$\Delta E/m$ total, start until fully out (FEA)")
    ax.plot(off, [r.dE_approach for r in results], "o:", color="tab:purple",
            label="  ... gained at rest, before contact (field reshaping)")
    ax.plot(off, [r.dE_portal - r.dE_approach for r in results], "o:", color="tab:green",
            label="  ... gained during transit")
    ax.plot(off, [r.dE_naive for r in results], "s--", color="gray",
            label=r"naive: $u^2/2 + g_0\,\Delta y$ (unreshaped field)")
    ax.axhline(0.5 * speed ** 2, color="tab:blue", ls=":", lw=1, label=r"$u^2/2$")
    ax.set_xlabel("exit portal offset above platform top [m]")
    ax.set_ylabel("energy per mass [J/kg]")
    ax2 = ax.twinx()
    ax2.plot(off, [r.exit_speed for r in results], "^-", color="tab:red", label="exit speed")
    ax2.plot(off, [r.climb for r in results], "v-", color="tab:orange", label="climb after exit [m]")
    ax2.set_ylabel("exit speed [m/s]  /  climb [m]")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper left")
    ax.set_title("Summary vs exit-portal height")

    fig.suptitle(f"Portal paradox sweep: portal speed {speed:g} m/s, $g_0$ = {G0} m/s$^2$")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def print_table(results):
    print(f"{'offset':>7} {'exit v':>7} {'dE tot':>7} {'approach':>8} {'transit':>8} "
          f"{'naive':>7} {'climb':>6}  final position")
    for r in sorted(results, key=lambda r: r.exit_offset):
        print(f"{r.exit_offset:+7.2f} {r.exit_speed:7.2f} {r.dE_portal:7.2f} {r.dE_approach:8.2f} "
              f"{r.dE_portal - r.dE_approach:8.2f} {r.dE_naive:7.2f} {r.climb:6.2f}  "
              f"({r.final_x[0]:+.2f}, {r.final_x[1]:.2f})")


def sweep(offsets, jobs=4, **kw):
    t0 = time.perf_counter()
    gif_dir = kw.pop("gif_dir", None)
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        futs = []
        for off in offsets:
            gif = None if gif_dir is None else str(gif_dir / f"paradox_offset_{off:+g}.gif")
            futs.append(ex.submit(run_case, off, gif=gif, **kw))
        results = []
        for f in futs:
            r = f.result()
            print(f"  offset {r.exit_offset:+g} m done "
                  f"(build {r.build_s:.0f}s, sim {r.sim_s:.0f}s)", flush=True)
            results.append(r)
    print(f"sweep finished in {time.perf_counter() - t0:.0f}s")
    return results
