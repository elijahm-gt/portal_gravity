"""FEA and portal-topology verification."""

import numpy as np

from portal_gravity import Portal, PortalPair, Mass, build_mesh, solve, G


def rotated_pair():
    A = Portal((-2, -1), (-2, 1))   # normal -x
    B = Portal((2, 4), (4, 4))      # normal +y, rotated -90 deg w.r.t. A
    return PortalPair(A, B)


def test_manufactured_solution_converges_second_order():
    """No portals: phi = sin(pi x) sin(pi y) on [-1,1]^2 -> nodal error ~ h^2."""
    exact = lambda p: np.sin(np.pi * p[:, 0]) * np.sin(np.pi * p[:, 1])
    # laplacian(phi) = -2 pi^2 phi = 2 pi G rho  =>  rho = -pi phi / G
    rho = lambda p: -np.pi * exact(p) / G
    errs = []
    for h in (0.1, 0.05):
        mesh = build_mesh(1, 1, h, [], jitter=0.0)
        sol = solve(mesh, density=rho)
        errs.append(np.abs(sol.phi_nodes - exact(mesh.exp_points)).max())
    rate = np.log2(errs[0] / errs[1])
    assert errs[1] < 5e-3, errs
    assert rate > 1.7, (errs, rate)


def test_mesh_cut_and_glue_counts():
    pr = rotated_pair()
    mesh = build_mesh(8, 8, 0.2, [pr])
    nA = len(mesh.portal_nodes[0].plus)
    # each portal adds nA duplicates; gluing merges 2*nA interior + 2 endpoint pairs
    assert len(mesh.exp_points) == len(mesh.points) + 2 * nA
    assert mesh.ndof == len(mesh.exp_points) - 2 * nA - 2


def test_transform_maps_A_onto_B():
    pr = rotated_pair()
    assert np.allclose(pr.forward(pr.A.p0), pr.B.p0)
    assert np.allclose(pr.forward(pr.A.p1), pr.B.p1)
    assert np.allclose(pr.rotate(pr.A.n), pr.B.n)
    x = np.array([0.3, -7.1])
    assert np.allclose(pr.inverse(pr.forward(x)), x)


def test_field_is_continuous_through_portal_but_not_across_it():
    """Just in front of A (+ side) is glued to just behind B (- side): the field
    there must agree (after rotating by R), while A's two geometric sides differ."""
    pr = rotated_pair()
    mesh = build_mesh(10, 10, 0.05, [pr])
    sol = solve(mesh, [Mass(-5, 0, M=10, sigma=0.35)])
    s = np.linspace(0.25, 0.75, 7)
    ptsA = pr.A.p0 + s[:, None] * (pr.A.p1 - pr.A.p0)
    ptsB = pr.forward(ptsA)

    def mismatch(eps):
        gA_plus = sol.field_at(ptsA + eps * pr.A.n)
        gA_minus = sol.field_at(ptsA - eps * pr.A.n)
        gB_plus = sol.field_at(ptsB + eps * pr.B.n)
        gB_minus = sol.field_at(ptsB - eps * pr.B.n)
        glue1 = np.linalg.norm(pr.rotate(gA_plus) - gB_minus, axis=1).mean()
        glue2 = np.linalg.norm(pr.rotate(gA_minus) - gB_plus, axis=1).mean()
        across = np.linalg.norm(gA_plus - gA_minus, axis=1).mean()
        scale = np.linalg.norm(gA_plus, axis=1).mean()
        return glue1, glue2, across, scale

    g1_far, g2_far, _, _ = mismatch(0.3)
    glue1, glue2, across, scale = mismatch(0.04)
    # glued neighbours converge as they approach each other ...
    assert glue1 < 0.1 * scale and glue2 < 0.1 * scale, (glue1, glue2, scale)
    assert glue1 < 0.3 * g1_far and glue2 < 0.3 * g2_far
    # ... while A's two geometric sides stay discontinuous
    assert across > 0.5 * scale, (across, scale)


def test_mass_is_felt_through_portal():
    """Below B (its - side) the mass appears through the portal at T(mass) = (3, 7),
    so g points up toward B. Without portals it points toward (-5, 0) instead."""
    pr = rotated_pair()
    m = Mass(-5, 0, M=10, sigma=0.35)
    assert np.allclose(pr.forward([m.x, m.y]), [3, 7])
    probe = np.array([[3.0, 3.3]])
    g_portal = solve(build_mesh(10, 10, 0.1, [pr]), [m]).field_at(probe)[0]
    g_plain = solve(build_mesh(10, 10, 0.1, []), [m]).field_at(probe)[0]
    assert g_portal[1] > 0 and g_portal[1] > abs(g_portal[0])
    assert g_plain[0] < 0 and g_plain[1] < 0


def test_portal_solution_converges_with_mesh_refinement():
    pr = rotated_pair()
    m = Mass(-5, 0, M=10, sigma=0.4)
    probes = np.array([[3.0, 3.0], [0.0, 0.0], [-1.0, 0.0], [5.0, 6.0]])
    vals = [solve(build_mesh(8, 8, h, [pr]), [m]).potential_at(probes) for h in (0.2, 0.1, 0.05)]
    d1 = np.abs(vals[1] - vals[0]).max()
    d2 = np.abs(vals[2] - vals[1]).max()
    assert d2 < 0.6 * d1, (d1, d2)


def test_field_line_teleports():
    pr = rotated_pair()
    sol = solve(build_mesh(10, 10, 0.1, [pr]), [Mass(-5, 0, M=10, sigma=0.35)])
    pieces, n = sol.trace_field_line(np.array([-4.1, 0.0]))
    assert n == 1
    assert np.isclose(pieces[0][-1][0], -2.0)          # entered A
    assert np.isclose(pieces[1][0][1], 4.0)            # emerged from B
    assert pieces[1][5][1] < 4.0                       # heading into B's - side


def test_grid_locator_matches_matplotlib():
    import matplotlib.tri as mtri
    mesh = build_mesh(10, 10, 0.2, [rotated_pair()])
    pts = np.random.default_rng(1).uniform(-10.5, 10.5, (5000, 2))
    ref = mtri.Triangulation(mesh.points[:, 0], mesh.points[:, 1], mesh.tris).get_trifinder()
    assert np.array_equal(mesh.find_triangles(pts), np.asarray(ref(pts[:, 0], pts[:, 1])))
