"""Curved (semi-ellipse) portals: geometry, FEA gluing, particles and boxes."""

import numpy as np
import pytest

from portal_gravity import (Portal, PortalPair, RigidBody, RigidBodySim, ParticleSim,
                            build_mesh, solve, Mass)
from portal_gravity.collision import polygon_area, split_by_curve, edge_normals
from portal_gravity.scenes import G0


def curved_pair():
    A = Portal.semi_ellipse((-2.0, 0.0), a=1.8, b=1.0, angle=np.pi / 2)
    return PortalPair(A, A.copy_to((4.0, 3.5), angle=-np.pi / 2))


def bowl_pair():
    A = Portal.semi_ellipse((-5.0, 2.4), a=1.7, b=1.5, angle=np.pi)    # opens upward
    return PortalPair(A, A.copy_to((6.5, 6.0), angle=-np.pi / 2))


# ---------------------------------------------------------------- geometry
def test_semi_ellipse_geometry():
    A = Portal.semi_ellipse((0, 0), a=2.0, b=1.0, segments=400)
    # Ramanujan: half the ellipse perimeter
    h = ((2 - 1) / (2 + 1)) ** 2
    half = 0.5 * np.pi * 3 * (1 + 3 * h / (10 + np.sqrt(4 - 3 * h)))
    assert np.isclose(A.length, half, rtol=1e-4)
    assert A.convex_sign == 1                     # normal points into the ellipse
    assert A.signed_distance([[0.0, 0.5]])[0] > 0 and A.signed_distance([[0.0, 1.5]])[0] < 0
    assert np.allclose(A.center, [0, 1], atol=1e-3)


def test_pair_requires_congruent_shapes():
    A = Portal.semi_ellipse((0, 0), 2.0, 1.0)
    with pytest.raises(ValueError):
        PortalPair(A, Portal.semi_ellipse((6, 0), 2.0, 1.2))       # different shape
    pr = PortalPair(A, A.copy_to((6, 3), angle=0.7))
    assert np.allclose(pr.forward(A.V), pr.B.V)
    assert np.isclose(pr.angle, 0.7)


def test_split_by_curve_gives_convex_pieces_covering_the_polygon():
    A = Portal.semi_ellipse((0, 0), 2.0, 1.0)
    sq = RigidBody.box(1.0, x=np.array([0.0, 1.0]), theta=0.3).world_vertices()
    same, other = split_by_curve(sq, A, np.array([0.0, 1.2]))
    pieces = same + other
    assert len(same) >= 1 and len(other) >= 1
    assert np.isclose(sum(polygon_area(p) for p in pieces), 1.0, rtol=1e-9)
    for p in pieces:                       # convex & CCW: every vertex inside every edge
        n = edge_normals(p)
        assert ((p[None, :, :] - p[:, None, :]) * n[:, None, :]).sum(-1).max() < 1e-9
    # the centre (outside the ellipse) is on the same side as the pieces in `same`
    for p in same:
        assert np.all(A.signed_distance(p.mean(0)[None]) <= 1e-9)
    assert split_by_curve(sq + [0, 5], A, np.array([0.0, 6.0])) is None


# ---------------------------------------------------------------- FEA
def test_curved_mesh_glue_counts():
    mesh = build_mesh(10, 10, 0.15, [curved_pair()])
    nA = len(mesh.portal_nodes[0].plus)
    assert len(mesh.portal_nodes[1].plus) == nA
    assert mesh.ndof == len(mesh.exp_points) - 2 * nA - 2


def test_field_continuous_through_curved_portal():
    pr = curved_pair()
    sol = solve(build_mesh(10, 10, 0.05, [pr]), [Mass(-5, 0, M=10, sigma=0.35)])
    A = pr.A
    eps = 0.04
    s = np.linspace(0.3, 0.7, 9) * A.length
    q = np.array([A.point_at(si) for si in s])
    _, _, k = A._nearest(q)
    nA = A.seg_n[k]
    nB = nA @ pr.R.T
    qB = pr.forward(q)
    gA_plus = sol.field_at(q + eps * nA)
    gA_minus = sol.field_at(q - eps * nA)
    gB_minus = sol.field_at(qB - eps * nB)
    gB_plus = sol.field_at(qB + eps * nB)
    scale = np.linalg.norm(gA_minus, axis=1).mean()
    glue1 = np.linalg.norm(pr.rotate(gA_plus) - gB_minus, axis=1).mean()
    glue2 = np.linalg.norm(pr.rotate(gA_minus) - gB_plus, axis=1).mean()
    across = np.linalg.norm(gA_plus - gA_minus, axis=1).mean()
    assert glue1 < 0.12 * scale and glue2 < 0.12 * scale, (glue1, glue2, scale)
    assert across > 0.5 * scale


# ---------------------------------------------------------------- dynamics
@pytest.fixture(scope="module")
def bowl_solution():
    return solve(build_mesh(10, 6, 0.08, [bowl_pair()], center=(0, 6)), surface_gravity=G0)


def test_particle_energy_conserved_through_curved_portal(bowl_solution):
    sim = ParticleSim(bowl_solution, substeps=20)
    i = sim.add((-5.3, 9.0), (0.0, 0.0))
    E0 = sim.energy(i)[0]
    drift = 0.0
    for _ in range(240):
        sim.step(1 / 120)
        if sim.collided[i[0]]:
            break
        drift = max(drift, abs(sim.energy(i)[0] - E0))
    assert sim.teleports[i[0]] >= 1
    assert drift < 0.02 * G0 * 9


def test_box_through_curved_portal(bowl_solution):
    sim = RigidBodySim(bowl_solution, substeps=8)
    i = sim.add(RigidBody.box(0.6, x=np.array([-5.2, 8.0]), theta=0.2))
    b = sim.bodies[i]
    E0 = sim.energy(i)
    split_seen = False
    for _ in range(150):
        sim.step(1 / 60)
        pcs = sim.pieces(i)
        if len(pcs) > 1:
            split_seen = True
            assert np.isclose(sum(abs(polygon_area(p.poly)) for p in pcs), 0.36, rtol=1e-6)
        if b.collided:
            break
        assert abs(sim.energy(i) - E0) < 0.01 * b.mass * G0 * 8
    assert split_seen and b.teleports >= 1
