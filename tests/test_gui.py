"""Portal-paradox GUI: simulation backend and widget wiring (headless, Agg)."""

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pytest

from portal_gravity.gui import ParadoxGUI, ParadoxParams, check_scene, simulate_paradox
from portal_gravity.scenes import paradox_scene


@pytest.mark.parametrize("curv", [0.0, 0.5, -0.6])
def test_paradox_portal_shapes_face_the_box(curv):
    sc = paradox_scene(curvature=curv)
    A, B = sc.pairs[0].A, sc.pairs[0].B
    assert A.n[1] < -0.95                       # normal faces down at the middle
    assert np.allclose(sc.pairs[0].forward(A.V), B.V)
    # A stops with its edges just above the platform top (a bowl dips into it)
    stop = A.translated(sc.motion.dir * sc.motion.distance)
    assert np.allclose(stop.V[[0, -1], 1], 3.02)


def test_too_deep_bowl_is_rejected():
    with pytest.raises(ValueError, match="bowl too deep"):
        paradox_scene(platform_height=0.6, curvature=-1.0)


def test_check_scene_rejects_portal_outside_domain():
    with pytest.raises(ValueError):
        check_scene(paradox_scene(exit_offset=9.5), 0.15)


def test_simulate_backend_exit_speed():
    r = simulate_paradox(ParadoxParams(curvature=0.3, platform_height=3.0, exit_height=4.0,
                                       speed=6.0, seconds=2.5))
    assert r.stats["transits"] >= 1
    assert abs(r.stats["exit_speed"] - 6.0) < 0.3
    assert len(r.pieces) == len(r.t) == len(r.A)
    assert max(r.keyframe) < len(r.backgrounds)


def test_gui_sliders_have_no_dead_zones():
    """Every corner of the slider box previews as valid, in both qualities."""
    g = ParadoxGUI(ParadoxParams())
    assert "preview" in g.status.get_text()
    for q in ("fast", "fine"):
        g.params.quality = q
        for c in (g.s_curv.valmin, 0.0, g.s_curv.valmax):
            g.s_curv.set_val(c)
            for plat in (g.s_plat.valmin, g.s_plat.valmax):
                g.s_plat.set_val(plat)
                for yB in (g.s_exit.valmin, g.s_exit.valmax):
                    g.s_exit.set_val(yB)
                    assert "preview" in g.status.get_text(), (q, c, plat, yB, g.status.get_text())


def test_exit_height_slider_range_always_valid():
    """Every B height the slider allows is valid for every curvature,
    platform height and quality."""
    g = ParadoxGUI(ParadoxParams())
    lo, hi = g.s_exit.valmin, g.s_exit.valmax
    assert hi - lo > 6.0
    for yB in (lo, hi):
        for c in (-1.0, -0.5, 0.0, 0.5, 1.0):
            for plat in (3.0, 5.0):
                sc = ParadoxParams(curvature=c, platform_height=plat, exit_height=yB).scene()
                for q in ("fast", "fine"):
                    check_scene(sc, {"fast": 0.15, "fine": 0.1}[q])
                B = sc.pairs[0].B
                assert np.isclose(B.chord_center[1], yB)


def test_portal_edges_fixed_across_curvature():
    """Changing the curvature bends the portals between the same two edges."""
    from portal_gravity.gui import ParadoxParams
    ref = None
    for c in (-1.0, -0.4, 0.0, 0.3, 1.0):
        pr = ParadoxParams(curvature=c, platform_height=3.0, exit_height=4.0).scene().pairs[0]
        edges = np.array([pr.A.p0, pr.A.p1, pr.B.p0, pr.B.p1])
        if ref is None:
            ref = edges
        assert np.allclose(edges, ref, atol=1e-9), c
        # A always stops with its edges just above the platform top
        sc = ParadoxParams(curvature=c, platform_height=3.0).scene()
        A = sc.pairs[0].A
        assert np.allclose(A.V[[0, -1], 1] - sc.motion.distance, 3.02), c
    # B's edge midpoint sits at exit_height
    assert np.allclose(0.5 * (ref[2] + ref[3]), (-7.56, 4.0))


def test_gradual_stop_motion():
    from portal_gravity.environment import PortalMotion
    m = PortalMotion(distance=6.0, speed=5.0, brake_time=0.5)
    assert np.isclose(m.travel(100.0), 6.0)                  # still stops at the same place
    assert np.isclose(m.speed_at(m.t_brake - 1e-6), 5.0)
    assert np.isclose(m.speed_at(m.t_brake + 0.25), 2.5)     # linear ramp
    assert m.speed_at(m.t_stop + 1e-6) == 0.0
    ts = np.linspace(m.t_start + 0.01, m.t_stop + 0.5, 4001)
    s = np.array([m.travel(t) for t in ts])
    v = np.array([m.speed_at(t) for t in ts])
    assert np.abs(np.gradient(s, ts) - v)[1:-1].max() < 0.05  # travel is the integral of speed
    short = PortalMotion(distance=0.5, speed=5.0, brake_time=1.0)   # brake time shortened
    assert np.isclose(short.travel(100.0), 0.5) and short.tau <= 0.2 + 1e-12


def test_gui_toggles_set_params():
    g = ParadoxGUI(ParadoxParams())
    g.c_modes.set_active(0)
    g.c_modes.set_active(1)
    p = g._read_params()
    assert p.gradual_stop and p.flexible
    assert len(g.box.get_paths()) == p.cells ** 2              # preview shows the cells
    assert p.scene().motion.tau > 0


def test_slider_change_during_playback_and_simulation():
    """Regression: moving a slider while a run plays (or is being computed)
    must not crash the playback tick or play a stale run."""
    g = ParadoxGUI(ParadoxParams(seconds=1.0))
    g.on_simulate()
    assert g.run is not None
    # a slider callback firing inside a tick (e.g. via the GUI event loop)
    orig = g._blit
    g._blit = lambda key=None: (orig(key), g.s_brake.set_val(0.8))
    g._tick()                                   # used to raise AttributeError
    assert g.run is None and "preview" in g.status.get_text()
    g._blit = orig
    # a slider moved while simulating: the result is discarded, not played
    import portal_gravity.gui as gui
    real = gui.simulate_paradox
    def sim_and_move(p, progress=None):
        r = real(p, progress)
        g.s_speed.set_val(7.0)
        return r
    gui.simulate_paradox = sim_and_move
    try:
        g.on_simulate()
    finally:
        gui.simulate_paradox = real
    assert g.run is None and "changed while simulating" in g.status.get_text()
