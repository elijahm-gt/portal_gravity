"""Ready-made scenarios.

SPACE      : point masses in empty space (phi = 0 on the box), for static plots.
SURFACE    : planet-surface (flat ground, uniform g0) scenes for animation.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .environment import PortalMotion
from .fea import Mass
from .geometry import Portal, PortalPair

G0 = 9.81                      # surface gravity [m/s^2]
SURFACE_WIDTH = 20.0           # x in [-10, 10]
SURFACE_HEIGHT = 12.0          # y in [0, 12], ground at y = 0


# ---------------------------------------------------------------------------
# Space scenarios (static field plots)
# ---------------------------------------------------------------------------
@dataclass
class SpaceScenario:
    pairs: list
    masses: list
    description: str


def _space_rotated():
    # Mass on A's + side. B is horizontal and rotated -90 deg relative to A,
    # so the mass "appears" above B and pulls on the region below it.
    A = Portal((-2, -1), (-2, 1))
    B = Portal((2, 4), (4, 4))
    return SpaceScenario([PortalPair(A, B)], [Mass(-5, 0, M=10, sigma=0.35)],
                         "Mass left of portal A; B rotated 90 degrees")


def _space_straight():
    A = Portal((-2, -1.5), (-2, 1.5))
    B = Portal((4, 3.5), (4, 6.5))
    return SpaceScenario([PortalPair(A, B)], [Mass(-5, 0, M=10, sigma=0.35)],
                         "Parallel portals (pure translation)")


def _space_binary():
    A = Portal((-1.5, -1.5), (-1.5, 1.5))
    B = Portal((1.5, 1.5), (1.5, -1.5))
    return SpaceScenario([PortalPair(A, B)],
                         [Mass(-5, 0, M=10, sigma=0.35), Mass(5, 0, M=6, sigma=0.35)],
                         "Two masses, portals facing each other (180 degree rotation)")


def _space_two_pairs():
    p1 = PortalPair(Portal((-3, -1), (-3, 1)), Portal((3, 5), (5, 5)))
    p2 = PortalPair(Portal((1, -6), (3, -6)), Portal((6, -1), (6, 1)))
    return SpaceScenario([p1, p2], [Mass(-6, 0, M=10, sigma=0.35), Mass(2, -2, M=5, sigma=0.35)],
                         "Two independent portal pairs")


def _space_curved():
    # Semi-elliptical portals. A bulges towards the mass (its convex back faces
    # the mass, normal pointing into the ellipse); B is the same shape, rotated.
    A = Portal.semi_ellipse((-2.0, 0.0), a=1.8, b=1.0, angle=np.pi / 2)
    B = A.copy_to((4.0, 3.5), angle=-np.pi / 2)
    return SpaceScenario([PortalPair(A, B)], [Mass(-5, 0, M=10, sigma=0.35)],
                         "Curved (semi-ellipse) portals, B rotated -90 degrees")


def _space_none():
    return SpaceScenario([], [Mass(-5, 0, M=10, sigma=0.35)], "No portals (reference)")


SPACE = {
    "rotated": _space_rotated,
    "straight": _space_straight,
    "binary": _space_binary,
    "two_pairs": _space_two_pairs,
    "curved": _space_curved,
    "none": _space_none,
}


# ---------------------------------------------------------------------------
# Planet-surface scenes (animation)
# ---------------------------------------------------------------------------
@dataclass
class Dropper:
    """Releases an object at `pos` every `every` seconds (x jittered by +-jitter/2)."""
    pos: tuple
    vel: tuple = (0.0, 0.0)
    every: float = 0.5
    jitter: float = 0.0
    size: tuple = (0.4, 0.8)        # box edge length range [m]
    density: tuple = (0.5, 2.0)     # box density range [kg/m^2]


@dataclass
class SurfaceScene:
    pairs: list
    droppers: list
    description: str
    initial_boxes: list = field(default_factory=list)   # (x, y, size, density, theta)
    motion: PortalMotion = None     # a moving portal, if any
    track_speed: bool = False       # show an inset graph of the first box's speed
    platforms: list = field(default_factory=list)  # static convex polygons (solid, massless)


def _surface_fling():
    # Floor portal A (facing up) linked to a wall portal B facing right.
    # Fall into A and you are thrown out of B horizontally to the left.
    A = Portal((-7.5, 0.5), (-4.5, 0.5))
    B = Portal((6.0, 5.5), (6.0, 2.5))
    return SurfaceScene([PortalPair(A, B)], [Dropper((-6.0, 10.5), every=0.35, jitter=1.0)],
                        "Fall into floor portal A, get flung out of wall portal B")


def _surface_launcher():
    # Floor portal A linked to a 45-degree portal B: objects leave B heading up
    # and to the right, arc over, and fall back into A.
    A = Portal((2.0, 0.5), (5.0, 0.5))
    t = np.array([-1.0, 1.0]) / np.sqrt(2)
    p0 = np.array([-6.5, 1.5])
    B = Portal(p0, p0 + 3.0 * t)
    return SurfaceScene([PortalPair(A, B)], [Dropper((3.5, 10.0), every=0.6, jitter=0.6)],
                        "45-degree launcher: A on the floor, B tilted")


def _surface_loop():
    # The "infinite fall" layout: B directly above A, same orientation. A
    # conservative field cannot do work around a closed loop, so the FEA field
    # between the portals reorganises: no perpetual acceleration.
    A = Portal((-1.5, 1.5), (1.5, 1.5))
    B = Portal((-1.5, 8.5), (1.5, 8.5))
    return SurfaceScene([PortalPair(A, B)],
                        [Dropper((0.0, 5.0), every=0.5, jitter=2.0),
                         Dropper((0.0, 11.0), every=1.0, jitter=1.5),
                         Dropper((-6.0, 11.0), every=1.0, jitter=2.0)],
                        "Stacked portals: no infinite fall in a conservative field")


def _surface_pile():
    # Boxes rain through a ceiling-facing portal pair into a corner pile.
    A = Portal((-6.0, 9.0), (-3.0, 9.0))       # normal +y: enter from above
    B = Portal((8.0, 2.0), (8.0, 5.0))         # normal -x: exit on the +x side
    return SurfaceScene([PortalPair(A, B)],
                        [Dropper((-4.5, 11.5), every=0.45, jitter=2.0, size=(0.5, 0.9))],
                        "Boxes enter a sky portal and pile up in the right-hand corner",
                        initial_boxes=[(-1.0, 0.5, 1.0, 3.0, 0.0), (-1.0, 1.5, 1.0, 3.0, 0.0),
                                       (0.2, 0.4, 0.8, 1.0, 0.0)])


PARADOX_A_X = (2.0, 5.0)        # horizontal extent of the moving portal A
PARADOX_B_X = -7.56             # x of the centre of the 45-degree exit portal B


def paradox_portal(curvature=0.0, chord_height=9.0, segments=32):
    """Portal A for the paradox: spans PARADOX_A_X at `chord_height`, normal
    facing down (towards the box). `curvature` is the signed bulge b in metres:
    0 straight, > 0 a dome (arc above the chord), < 0 a bowl (arc below)."""
    x0, x1 = PARADOX_A_X
    xm, half = 0.5 * (x0 + x1), 0.5 * (x1 - x0)
    if abs(curvature) < 0.02:
        return Portal((x1, chord_height), (x0, chord_height))
    if curvature > 0:   # dome, CCW from the right end: normal points inside = down
        return Portal.semi_ellipse((xm, chord_height), half, curvature, 0.0, segments)
    # bowl: flip so it also runs right -> left with the normal pointing down/out
    return Portal.semi_ellipse((xm, chord_height), half, -curvature, np.pi, segments, flip=True)


def paradox_exit_range(clearance=0.25, curvature=(-1.0, 1.0), step=0.1):
    """Absolute heights of B's edge midpoint for which B stays at least
    `clearance` inside the domain for every curvature in the given range,
    rounded inwards to `step`. Used for the GUI slider limits."""
    lo, hi = -np.inf, np.inf
    for c in np.linspace(curvature[0], curvature[1], 41):
        B = paradox_portal(c).copy_to((PARADOX_B_X, 0.0), angle=-np.pi / 4, anchor="chord")
        lo = max(lo, clearance - B.V[:, 1].min())
        hi = min(hi, SURFACE_HEIGHT - clearance - B.V[:, 1].max())
    return float(np.ceil(lo / step) * step), float(np.floor(hi / step) * step)


def paradox_platform_min(curvature=(-1.0, 1.0), gap=0.02, ground_clearance=0.3, step=0.1):
    """Lowest platform height for which A can stop (edges `gap` above the
    platform top) for every curvature in the range: the deepest bowl must
    keep `ground_clearance`. Rounded up to `step`."""
    depth = max(0.0, -min(curvature))           # how far the bowl dips below its edges
    return float(np.ceil((ground_clearance + depth - gap) / step - 1e-9) * step)


def paradox_stop_distance(A, platform_top, gap=0.02, ground_clearance=0.3):
    """How far A is lowered: until its edges (end points) are `gap` above the
    platform top, whatever its curvature, as in the usual statement of the
    paradox. A bowl then dips into the platform (the platform only blocks the
    box; it is not part of the field). Raises ValueError if the lowest point
    of the curve would come closer than `ground_clearance` to the ground."""
    edge = 0.5 * (A.p0[1] + A.p1[1])
    distance = float(edge - (platform_top + gap))
    if distance <= 0:
        raise ValueError("portal A starts below the platform top")
    if A.V[:, 1].min() - distance < ground_clearance:
        raise ValueError("bowl too deep for this platform height - raise the platform "
                         "or reduce the curvature")
    return distance


def paradox_scene(platform_height=3.0, exit_offset=0.0, speed=4.0, box_size=1.0,
                  start_height=9.0, gap=0.02, curvature=0.0, exit_height=None,
                  brake_time=0.0):
    """The "portal paradox".

    A box rests on a static platform. Portal A (facing down) is driven down
    over it at `speed` and stops dead when its edges are `gap` above the
    platform top, for any curvature, so the whole box passes through. B is a congruent copy of A turned 45 degrees (as in the
    launcher scene). Both portals are positioned by their edges: A's edges
    start at PARADOX_A_X x `start_height`, and the midpoint of B's edges sits at
    x = PARADOX_B_X, `exit_offset` metres above the platform top (or at the
    absolute height `exit_height` above the ground, if given). `curvature`
    bends both portals between those fixed edges (see paradox_portal).
    `brake_time` > 0 makes A decelerate uniformly over that time instead of
    stopping dead (its edges still come to rest at the same height).

    Velocities through a moving portal are mapped relative to the portals
    (v_out = R (v_in - u_A) + u_B), so the resting box leaves B at `speed`.
    What happens next depends on where B is, because the FEA field around the
    portals (and therefore the energy bookkeeping) depends on the geometry.
    """
    top = platform_height
    A = paradox_portal(curvature, start_height)
    yB = top + exit_offset if exit_height is None else exit_height
    B = A.copy_to((PARADOX_B_X, yB), angle=-np.pi / 4, anchor="chord")
    xm = 0.5 * sum(PARADOX_A_X)
    w = 0.5 * (box_size + 0.4)
    platforms = [np.array([(xm - w, 0.0), (xm + w, 0.0), (xm + w, top), (xm - w, top)])] \
        if top > 0 else []
    distance = paradox_stop_distance(A, top, gap)
    motion = PortalMotion(pair=0, portal="A", direction=(0.0, -1.0),
                          distance=distance, speed=speed, t_start=0.5, brake_time=brake_time)
    shape = "straight" if abs(curvature) < 0.02 else f"curvature {curvature:+g} m"
    return SurfaceScene([PortalPair(A, B)], [],
                        f"Portal paradox: {shape}, platform {top:g} m, exit portal at "
                        f"{yB:g} m ({yB - top:+g} m relative)",
                        initial_boxes=[(xm, top + box_size / 2, box_size, 1.0, 0.0)],
                        motion=motion, track_speed=True, platforms=platforms)


def _surface_curved():
    # A semi-elliptical bowl portal on the floor (opening upward, + side inside
    # the bowl) linked to the same shape turned on its side at the right.
    # Things that fall into the bowl come out of the convex back of B.
    A = Portal.semi_ellipse((-5.0, 2.4), a=1.7, b=1.5, angle=np.pi)
    B = A.copy_to((6.5, 6.0), angle=-np.pi / 2)
    return SurfaceScene([PortalPair(A, B)],
                        [Dropper((-5.0, 11.0), every=0.5, jitter=2.0, size=(0.4, 0.7))],
                        "Curved portals: semi-elliptical bowl A, sideways dome B")


def _surface_flat():
    return SurfaceScene([], [Dropper((0.0, 11.0), vel=(2.0, 0.0), every=0.5, jitter=4.0)],
                        "No portals: plain uniform gravity (reference)")


SURFACE = {
    "fling": _surface_fling,
    "launcher": _surface_launcher,
    "loop": _surface_loop,
    "pile": _surface_pile,
    "paradox": paradox_scene,
    "curved": _surface_curved,
    "flat": _surface_flat,
}
