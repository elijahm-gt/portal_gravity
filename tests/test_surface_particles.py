"""Planet-surface boundary conditions and point-particle dynamics."""

import numpy as np

from portal_gravity import Portal, PortalPair, build_mesh, solve, ParticleSim
from portal_gravity.scenes import G0


def surface_mesh(pairs, h=0.1):
    return build_mesh(10, 6, h, pairs, center=(0, 6))   # x in [-10,10], y in [0,12]


def test_surface_bc_without_portals_is_exactly_uniform():
    sol = solve(surface_mesh([]), surface_gravity=G0)
    pts = np.random.default_rng(0).uniform([-9, 0.5], [9, 11.5], (50, 2))
    assert np.allclose(sol.field_at(pts), [0, -G0], atol=1e-8)
    assert np.allclose(sol.potential_at(pts), G0 * pts[:, 1], atol=1e-8)


def test_energy_is_conserved_through_portal():
    A = Portal((-7.5, 0.5), (-4.5, 0.5))
    B = Portal((6.0, 5.5), (6.0, 2.5))
    sol = solve(surface_mesh([PortalPair(A, B)], h=0.07), surface_gravity=G0)
    sim = ParticleSim(sol, substeps=20)
    i = sim.add((-6.0, 10.0), (0.0, 0.0))
    E0 = sim.energy(i)[0]
    energies = []
    for _ in range(300):
        sim.step(1 / 120)
        if sim.collided[i[0]]:
            break
        energies.append(sim.energy(i)[0])
    assert sim.teleports[i[0]] == 1, "particle should pass through the portal once"
    drift = np.abs(np.array(energies) - E0).max() / (G0 * 10)
    assert drift < 0.02, drift


def test_stacked_portals_give_no_net_fall():
    """B directly above A: walking down the column from just above A to just
    below B returns you to the start, so the potential difference must be zero
    and the mean vertical field in the column far weaker than g0."""
    A = Portal((-1.5, 1.5), (1.5, 1.5))
    B = Portal((-1.5, 8.5), (1.5, 8.5))
    sol = solve(surface_mesh([PortalPair(A, B)]), surface_gravity=G0)
    y = np.linspace(1.6, 8.4, 100)
    col = np.column_stack([np.zeros_like(y), y])
    phi = sol.potential_at(col)
    gy = sol.field_at(col)[:, 1]
    assert abs(phi[0] - phi[-1]) < 0.05 * G0 * (y[-1] - y[0])
    assert abs(gy.mean()) < 0.1 * G0
    # away from the column gravity still points down (portals disturb a wide region)
    assert sol.field_at(np.array([[-8.0, 6.0]]))[0, 1] < -0.5 * G0
