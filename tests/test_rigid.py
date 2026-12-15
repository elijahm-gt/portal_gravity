"""Rigid bodies: collision geometry, contact dynamics, portal transit."""

import numpy as np
import pytest

from portal_gravity import Portal, PortalPair, RigidBody, RigidBodySim, build_mesh, solve
from portal_gravity.collision import polygon_area, polygon_contact, polygon_circle_contact
from portal_gravity.scenes import G0


def square(cx, cy, s, theta=0.0):
    b = RigidBody.box(s, x=np.array([cx, cy]), theta=theta)
    return b.world_vertices()


def surface_sim(pairs=(), h=0.1, **kw):
    sol = solve(build_mesh(10, 6, h, list(pairs), center=(0, 6)), surface_gravity=G0)
    return RigidBodySim(sol, **kw)


FLING = PortalPair(Portal((-7.5, 0.5), (-4.5, 0.5)), Portal((6.0, 5.5), (6.0, 2.5)))


# ---------------------------------------------------------------- geometry
def test_polygon_contact_overlapping_squares():
    n, pts, depth = polygon_contact(square(0, 0, 1), square(0.9, 0.2, 1))
    assert np.allclose(n, [1, 0])
    assert len(pts) == 2 and np.allclose(depth, 0.1)
    assert polygon_contact(square(0, 0, 1), square(1.2, 0, 1)) is None


def test_polygon_circle_contact():
    n, pts, depth = polygon_circle_contact(square(0, 0, 1), np.array([0.55, 0.0]), 0.1)
    assert np.allclose(n, [1, 0]) and np.allclose(depth, 0.05)
    assert polygon_circle_contact(square(0, 0, 1), np.array([0.7, 0.0]), 0.1) is None


def test_box_mass_properties():
    b = RigidBody.box(2.0, 0.5, density=3.0)
    assert np.isclose(b.mass, 3.0)
    assert np.isclose(b.inertia, b.mass * (2.0 ** 2 + 0.5 ** 2) / 12)
    assert np.isclose(b.weights.sum(), 1) and np.allclose(b.weights @ b.samples, 0)


# ---------------------------------------------------------------- dynamics
def test_free_fall_matches_uniform_gravity_without_spin():
    sim = surface_sim()
    i = sim.add(RigidBody.box(0.5, x=np.array([0.0, 10.0])))
    for _ in range(30):
        sim.step(1 / 60)
    b = sim.bodies[i]
    assert np.isclose(b.v[1], -G0 * 0.5, rtol=1e-3)
    assert np.isclose(b.x[1], 10 - 0.5 * G0 * 0.25, atol=0.03)
    assert abs(b.omega) < 1e-9


def test_box_comes_to_rest_on_ground():
    sim = surface_sim()
    i = sim.add(RigidBody.box(0.6, x=np.array([0.0, 2.0]), theta=0.4, omega=3.0))
    for _ in range(90):
        sim.step(1 / 30)
    b = sim.bodies[i]
    assert np.hypot(*b.v) < 0.02 and abs(b.omega) < 0.05
    assert abs(b.x[1] - 0.3) < 0.02
    assert min(abs(((b.theta + np.pi / 4) % (np.pi / 2)) - np.pi / 4), 1) < 0.02   # lies flat


def test_stack_is_stable():
    sim = surface_sim()
    ids = [sim.add(RigidBody.box(1.0, x=np.array([0.0, 0.5 + k]))) for k in range(4)]
    for _ in range(90):
        sim.step(1 / 30)
    for k, i in enumerate(ids):
        b = sim.bodies[i]
        assert abs(b.x[0]) < 0.05 and abs(b.x[1] - (0.5 + k)) < 0.03
        assert np.hypot(*b.v) < 0.02


def test_midair_collision_conserves_horizontal_momentum():
    sim = surface_sim(substeps=8)
    a = sim.add(RigidBody.box(0.6, density=1.0, x=np.array([-1.0, 9.0]), v=np.array([4.0, 0.0])))
    b = sim.add(RigidBody.box(0.6, density=3.0, x=np.array([1.0, 9.0]), v=np.array([-2.0, 0.0])))
    A, B = sim.bodies[a], sim.bodies[b]
    p0 = A.mass * A.v[0] + B.mass * B.v[0]
    for _ in range(30):
        sim.step(1 / 60)
    assert A.collided and B.collided
    assert A.v[0] < B.v[0] + 1e-6           # they bounced apart / no longer approaching
    assert np.isclose(A.mass * A.v[0] + B.mass * B.v[0], p0, rtol=1e-6)


# ---------------------------------------------------------------- portals
def test_box_passes_through_portal_conserving_energy():
    sim = surface_sim([FLING], h=0.07, substeps=8)
    i = sim.add(RigidBody.box(0.8, x=np.array([-6.0, 9.0]), theta=0.3, omega=1.0))
    b = sim.bodies[i]
    E0 = sim.energy(i)
    split_seen = False
    theta_before = None
    for _ in range(200):
        theta_prev = b.theta
        sim.step(1 / 60)
        pcs = sim.pieces(i)
        if len(pcs) == 2:
            split_seen = True
            area = sum(abs(polygon_area(p.poly)) for p in pcs)
            assert np.isclose(area, 0.64, rtol=1e-6)
        if b.teleports and theta_before is None:
            theta_before = theta_prev
            theta_after = b.theta
        if b.collided:
            break
        assert abs(sim.energy(i) - E0) < 0.005 * b.mass * G0 * 9
    assert b.teleports == 1 and split_seen
    # orientation rotated by the portal angle (-90 deg) plus a frame of spin
    assert abs(theta_after - theta_before - FLING.angle) < 0.1


def test_box_wider_than_portal_cannot_pass():
    """A 3.6 m plank dropped onto the 3 m floor portal lands on the rims: it is
    never split by the portal and never transits (the field just above the
    portal is strongly sideways, so it then slides off and settles)."""
    sim = surface_sim([FLING])
    i = sim.add(RigidBody.box(3.6, 0.4, x=np.array([-6.0, 3.0])))
    b = sim.bodies[i]
    for _ in range(120):
        sim.step(1 / 30)
        assert len(sim.pieces(i)) == 1
    assert b.teleports == 0
    assert np.hypot(*b.v) < 0.05


def test_box_rests_on_static_platform():
    sim = surface_sim()
    sim.add_obstacle([(-1.0, 0.0), (1.0, 0.0), (1.0, 2.0), (-1.0, 2.0)])
    i = sim.add(RigidBody.box(0.8, x=np.array([0.2, 3.0])))
    for _ in range(90):
        sim.step(1 / 30)
    b = sim.bodies[i]
    assert abs(b.x[1] - 2.4) < 0.02 and np.hypot(*b.v) < 0.02


def test_flexible_box_holds_together_and_stiff_limit_is_rigid():
    from portal_gravity.scenes import G0
    sol = solve(build_mesh(10, 6, 0.3, [], center=(0, 6)), surface_gravity=G0)
    for hz, tol in ((20.0, 0.02), (5.0, 0.15)):
        sim = RigidBodySim(sol, substeps=4)
        idx = sim.add_flexible_box(1.0, 3, x=(0.0, 0.5), hertz=hz)
        for _ in range(60):
            sim.step(1 / 30)
        ys = np.array([sim.bodies[i].x[1] for i in idx]).reshape(3, 3)
        # rows 1/3 m apart when rigid; softer joints sag more, but nothing falls apart
        spacing = ys[2].mean() - ys[0].mean()
        assert abs(spacing - 2 / 3) < tol * 2 / 3, (hz, spacing)
        assert np.linalg.norm(sim.group_velocity(idx)) < 0.05


def test_flexible_box_momentum_shared_across_portal():
    """Dome portal stops with the bottom row of a 3x3 flexible box not yet
    swallowed: the joints share momentum, so the box leaves at about 2/3 of
    the portal speed (a rigid box is dragged out at the full speed)."""
    from portal_gravity.gui import ParadoxParams, simulate_paradox
    rigid = simulate_paradox(ParadoxParams(0.4, 3.0, 4.0, 5.0, seconds=2.5))
    flex = simulate_paradox(ParadoxParams(0.4, 3.0, 4.0, 5.0, seconds=2.5, flexible=True))
    assert abs(rigid.stats["exit_speed"] - 5.0) < 0.1
    assert abs(flex.stats["exit_speed"] - 5.0 * 2 / 3) < 0.4
