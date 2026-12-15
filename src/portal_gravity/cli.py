"""Command-line entry points.

    portal-static   --scenario rotated          (static field plot of a space scenario)
    portal-animate  --scene fling --objects boxes   (planet-surface animation)

Without installing, use the launchers in the project root: run_sim.py, animate_surface.py.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib


def _out_path(out, default_name, outdir):
    if out:
        return Path(out)
    d = Path(outdir)
    d.mkdir(parents=True, exist_ok=True)
    return d / default_name


# ---------------------------------------------------------------------------
def static_main(argv=None):
    from .scenes import SPACE

    ap = argparse.ArgumentParser(description="Static FEA gravity field with portals (space).")
    ap.add_argument("--scenario", default="rotated", choices=list(SPACE))
    ap.add_argument("--h", type=float, default=0.1, help="mesh size")
    ap.add_argument("--L", type=float, default=10.0, help="half-width of the square domain")
    ap.add_argument("--no-reference", action="store_true",
                    help="skip the comparison solve without portals")
    ap.add_argument("--outdir", default="outputs")
    ap.add_argument("--out", default=None, help="output PNG (default outputs/<scenario>.png)")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args(argv)

    if args.list:
        for k, f in SPACE.items():
            print(f"{k:10s} {f().description}")
        return
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .mesh import build_mesh
    from .fea import solve
    from .plotting import plot_potential, plot_field, field_lines, draw_masses

    sc = SPACE[args.scenario]()
    t0 = time.perf_counter()
    mesh = build_mesh(args.L, args.L, args.h, sc.pairs)
    t1 = time.perf_counter()
    sol = solve(mesh, sc.masses)
    t2 = time.perf_counter()
    lines, n_tel = field_lines(sol)
    print(f"scenario   : {args.scenario} - {sc.description}")
    print(f"mesh       : {len(mesh.points)} nodes, {mesh.n_elements} triangles, "
          f"{mesh.ndof} DOFs ({t1 - t0:.2f}s)")
    print(f"solve      : {t2 - t1:.2f}s   phi range [{sol.phi.min():.3f}, {sol.phi.max():.3f}]")
    print(f"field lines: {len(lines)} traced, {n_tel} pass through a portal")

    reference = bool(sc.pairs) and not args.no_reference
    ncols = 3 if reference else 2
    fig, axes = plt.subplots(1, ncols, figsize=(7.2 * ncols, 6.4))
    plot_potential(axes[0], sol, sc.description)
    plot_field(axes[1], sol, lines)
    if reference:
        ref = solve(build_mesh(args.L, args.L, args.h, []), sc.masses)
        ref_lines, _ = field_lines(ref)
        import numpy as np
        plot_field(axes[2], ref, ref_lines, title="reference: same masses, no portals",
                   vmax=np.hypot(*sol.g_nodes.T).max(), arrows=False)
        for pr in sc.pairs:
            for P in (pr.A, pr.B):
                axes[2].plot(*P.V.T, color="gray", lw=1.5, ls="--")
    fig.tight_layout()
    out = _out_path(args.out, f"{args.scenario}.png", args.outdir)
    fig.savefig(out, dpi=130)
    print(f"saved      : {out}")
    if args.show:
        plt.show()


# ---------------------------------------------------------------------------
def animate_main(argv=None):
    from .scenes import SURFACE, G0, SURFACE_WIDTH, SURFACE_HEIGHT

    ap = argparse.ArgumentParser(description="Planet-surface animation with portals.")
    ap.add_argument("--scene", default="fling", choices=list(SURFACE))
    ap.add_argument("--objects", default="boxes", choices=["boxes", "points"],
                    help="rigid colliding boxes, or massless points")
    ap.add_argument("--h", type=float, default=0.1, help="mesh size [m]")
    ap.add_argument("--seconds", type=float, default=10.0, help="simulated time")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--max-objects", type=int, default=40, help="oldest objects removed beyond this")
    ap.add_argument("--restitution", type=float, default=0.4, help="ground bounciness 0..1")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--portal-speed", type=float, default=None,
                    help="speed of the moving portal [m/s] (scenes with a moving portal)")
    ap.add_argument("--exit-offset", type=float, default=None,
                    help="paradox: height of exit portal B's centre above the platform top [m]")
    ap.add_argument("--platform-height", type=float, default=None,
                    help="paradox: height of the static platform under the box [m]")
    ap.add_argument("--keyframe-spacing", type=float, default=0.2,
                    help="distance between FEA keyframes along a moving portal's path [m]")
    ap.add_argument("--dpi", type=int, default=80, help="GIF resolution")
    ap.add_argument("--outdir", default="outputs")
    ap.add_argument("--out", default=None, help="output GIF (default outputs/<scene>_<objects>.gif)")
    ap.add_argument("--show", action="store_true", help="play live in a window instead of saving")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args(argv)

    if args.list:
        for k, f in SURFACE.items():
            print(f"{k:9s} {f().description}")
        return
    if not args.show:
        matplotlib.use("Agg")
    from .mesh import build_mesh
    from .fea import solve
    from .animation import SurfaceAnimation
    from .environment import MovingPortalEnvironment

    scene_kw = {k: v for k, v in (("exit_offset", args.exit_offset),
                                  ("platform_height", args.platform_height),
                                  ("speed", args.portal_speed)) if v is not None}
    if scene_kw and args.scene != "paradox":
        ap.error("--exit-offset/--platform-height/--portal-speed only apply to --scene paradox")
    sc = SURFACE[args.scene](**scene_kw)
    print(f"scene : {args.scene} ({args.objects}) - {sc.description}")
    t0 = time.perf_counter()
    mesh_kw = dict(Lx=SURFACE_WIDTH / 2, Ly=SURFACE_HEIGHT / 2, h=args.h,
                   center=(0.0, SURFACE_HEIGHT / 2))
    if sc.motion is not None:
        env = MovingPortalEnvironment(sc.pairs, sc.motion, mesh_kw, surface_gravity=G0,
                                      spacing=args.keyframe_spacing)
        print(f"field : {len(env.solutions)} FEA keyframes along the portal path "
              f"({time.perf_counter() - t0:.1f}s)")
    else:
        env = solve(build_mesh(pairs=sc.pairs, **mesh_kw), surface_gravity=G0)
        print(f"mesh  : {env.mesh.ndof} DOFs, solved in {time.perf_counter() - t0:.2f}s")

    anim = SurfaceAnimation(env, sc, G0, objects=args.objects, fps=args.fps,
                            max_objects=args.max_objects, restitution=args.restitution,
                            seed=args.seed)
    n_frames = int(round(args.seconds * args.fps))
    if args.show:
        anim.show(n_frames)
        return
    out = _out_path(args.out, f"{args.scene}_{args.objects}.gif", args.outdir)
    t1 = time.perf_counter()
    anim.save_gif(out, n_frames, dpi=args.dpi, progress=max(1, n_frames // 4))
    print(f"saved : {out} ({n_frames} frames, {time.perf_counter() - t1:.1f}s)")


# ---------------------------------------------------------------------------
def sweep_main(argv=None):
    import os

    ap = argparse.ArgumentParser(
        description="Portal paradox: sweep the height of the exit portal relative to the platform.")
    ap.add_argument("--offsets", type=float, nargs="+", default=[-1.5, 0.0, 1.5, 3.0, 4.5, 6.0],
                    help="exit portal centre heights above the platform top [m]")
    ap.add_argument("--platform-height", type=float, default=3.0)
    ap.add_argument("--portal-speed", type=float, default=4.0)
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--h", type=float, default=0.1, help="mesh size [m]")
    ap.add_argument("--keyframe-spacing", type=float, default=0.2)
    ap.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1),
                    help="parallel processes (each holds one set of FEA keyframes)")
    ap.add_argument("--gifs", action="store_true", help="also render a GIF for every offset")
    ap.add_argument("--outdir", default="outputs")
    ap.add_argument("--out", default=None, help="summary figure (default outputs/paradox_sweep.png)")
    args = ap.parse_args(argv)
    matplotlib.use("Agg")
    from .sweep import sweep, plot_sweep, print_table

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    print(f"sweeping exit offsets {args.offsets} with {args.jobs} processes ...")
    results = sweep(args.offsets, jobs=args.jobs, platform_height=args.platform_height,
                    speed=args.portal_speed, seconds=args.seconds, h=args.h,
                    spacing=args.keyframe_spacing, gif_dir=outdir if args.gifs else None)
    print_table(results)
    out = _out_path(args.out, "paradox_sweep.png", args.outdir)
    plot_sweep(results, args.portal_speed, out)
    print(f"saved : {out}")
