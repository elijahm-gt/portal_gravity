"""Moving portals: velocity mapping and the 'portal paradox'."""

import numpy as np
import pytest

from portal_gravity import Portal, PortalPair, RigidBody, RigidBodySim, ParticleSim
from portal_gravity.environment import MovingPortalEnvironment, PortalMotion, links
from portal_gravity.scenes import G0

SPEED = 5.0


def tilted_B():
    t = np.array([-1.0, 1.0]) / np.sqrt(2)
    p0 = np.array([-6.5, 1.5])
    return Portal(p0, p0 + 3.0 * t)


@pytest.fixture(scope="module")
def paradox_env():
    """Small, coarse paradox: A (facing down) starts at y=2.5 and stops at 0.25."""
    A = Portal((5.0, 2.5), (2.0, 2.5))
    motion = PortalMotion(direction=(0.0, -1.0), distance=2.25, speed=SPEED, t_start=0.2)
    return MovingPortalEnvironment([PortalPair(A, tilted_B())], motion,
                                   dict(Lx=10, Ly=6, h=0.15, center=(0, 6)),
                                   surface_gravity=G0, spacing=0.5, verbose=False)


def test_velocity_mapping_round_trip_and_moving_entry():
    pr = PortalPair(Portal((5.0, 2.5), (2.0, 2.5)), tilted_B())
    uA = np.array([0.0, -3.0])
    fwd, back = links([pr], [(uA, np.zeros(2))])
    v = np.array([0.7, -1.2])
    assert np.allclose(back.R @ (fwd.R @ v + fwd.w) + back.w, v)
    # an object at rest, swallowed by A moving at uA, leaves B at |uA| along -n_B
    out = fwd.R @ np.zeros(2) + fwd.w
    assert np.isclose(np.hypot(*out), 3.0)
    assert np.allclose(out / 3.0, -pr.B.n)


def test_paradox_box_leaves_at_portal_speed(paradox_env):
    sim = RigidBodySim(paradox_env, substeps=8)
    i = sim.add(RigidBody.box(1.0, x=np.array([3.5, 0.5])))
    b = sim.bodies[i]
    v_exit = None
    for _ in range(60):
        sim.step(1 / 60)
        if b.teleports == 0:
            assert np.hypot(*b.v) < 0.05          # sits still until it goes through
        elif v_exit is None:
            v_exit = b.v.copy()
            break
    assert v_exit is not None, "box never went through the moving portal"
    assert abs(np.hypot(*v_exit) - SPEED) < 0.05 * SPEED
    assert np.dot(v_exit / np.hypot(*v_exit), -paradox_env.pairs[0].B.n) > 0.99


def test_paradox_point_particle_leaves_at_portal_speed(paradox_env):
    sim = ParticleSim(paradox_env, substeps=8)
    i = sim.add((3.5, 0.6), (0.0, 0.0))[0]
    sim.v[i] = 0.0
    sim.a[i] = 0.0
    for _ in range(150):
        # hold the particle in place (as if resting on a pedestal) until it transits
        if sim.teleports[i] == 0:
            sim.x[i] = (3.5, 0.6)
            sim.v[i] = 0.0
        tele = sim.step(1 / 120)
        if tele[i]:
            break
    assert sim.teleports[i] == 1
    assert abs(np.hypot(*sim.v[i]) - SPEED) < 0.1 * SPEED


def test_environment_blends_keyframes_and_tracks_portal(paradox_env):
    env = paradox_env
    env.set_time(0.0)
    assert np.isclose(env.pairs[0].A.p0[1], 2.5)
    env.set_time(0.2 + 1.0 / SPEED)               # travelled 1.0 m
    assert np.isclose(env.pairs[0].A.p0[1], 1.5)
    assert np.allclose(env.velocities[0][0], [0, -SPEED])
    env.set_time(10.0)
    assert np.isclose(env.pairs[0].A.p0[1], 0.25)
    assert np.allclose(env.velocities[0][0], 0)
    # far from the portals the field is still close to plain surface gravity
    g = env.field_at(np.array([[0.0, 10.0]]))[0]
    assert g[1] < -0.95 * G0 and abs(g[0]) < 0.1 * G0


def test_paradox_with_platform_sweep_case():
    """Coarse run of one sweep case: the whole box passes through (A stops
    just above the platform), exits at the portal speed, and the energy gained
    through the portal stays far below the naive 'free height' estimate."""
    from portal_gravity.sweep import run_case
    r = run_case(4.5, platform_height=3.0, speed=SPEED, seconds=3.0, h=0.15, spacing=0.5)
    assert r.transits >= 1 and not np.isnan(r.out_time)
    assert abs(r.exit_speed - SPEED) < 0.05 * SPEED
    assert r.dE_portal < 0.6 * r.dE_naive
    assert 0 < r.dE_approach < r.dE_portal


def test_particle_bounces_off_platform():
    from portal_gravity import build_mesh, solve
    sim = ParticleSim(solve(build_mesh(10, 6, 0.2, [], center=(0, 6)), surface_gravity=G0))
    sim.add_obstacle([(-1.0, 0.0), (1.0, 0.0), (1.0, 2.0), (-1.0, 2.0)])
    i = sim.add((0.0, 4.0), (0.0, 0.0))[0]
    for _ in range(120):
        sim.step(1 / 60)
        assert not (abs(sim.x[i, 0]) < 1.0 and sim.x[i, 1] < 2.0 - 1e-9)
    assert abs(sim.x[i, 1] - 2.0) < 0.05
