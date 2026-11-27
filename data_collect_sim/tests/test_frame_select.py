"""duckrt.frame_select: the pure selection rule, and the simulator's candidate snapshots."""

from __future__ import annotations

import numpy as np
import pytest

from duckrt.config import ROOT
from duckrt.frame_select import decision_times, load_cfg, metric, select_frame


def test_select_min_latest_on_tie_and_window():
    t = np.arange(10) / 30.0
    m = np.array([5, 1, 3, 1, 4, 2, 2, 9, 9, 9], float)
    s = select_frame(t, m, t_decision=t[9], window_s=0.3)       # window (t9 - 0.3, t9] = t1..t9 (t0 excluded)
    assert s.window == list(range(1, 10))
    assert s.index == 3 and s.metric == 1.0                      # tie between 1 and 3 -> latest
    assert s.latest_index == 9 and abs(s.staleness - (t[9] - t[3])) < 1e-12
    s = select_frame(t, m, t_decision=t[6], window_s=0.1)       # t4..t6 -> 2 at t5 and t6 -> t6
    assert s.index == 6 and s.staleness == 0.0
    assert select_frame(t, m, t_decision=-1.0, window_s=0.3) is None


def test_metric_and_decisions():
    cfg = load_cfg()
    g = np.array([[3.0, 4.0, 100.0]])
    assert metric(g, None, cfg)[0] == 5.0                        # yaw rate ignored
    c2 = {**cfg, "metric": {**cfg["metric"], "head_joint_vel": True, "head_joint_weight": 2.0}}
    assert metric(g, np.array([[0.0, 0.0, 0.0, 1.0]]), c2)[0] == 7.0
    d = decision_times(0.0, 2.0, cfg)
    assert np.allclose(np.diff(d), 1 / cfg["decision_hz"]) and d[0] == pytest.approx(cfg["window_s"])
    assert cfg["enabled"] is False
    fk = {**cfg, "metric": {**cfg["metric"], "source": "camera_fk", "camera_axes_weight": [1.0, 1.0, 0.0]}}
    assert metric(g, None, fk, cam_w_meas=np.array([[3.0, 4.0, 50.0]]))[0] == 5.0   # pitch + pan, roll ignored
    with pytest.raises(ValueError):
        metric(g, None, fk)


@pytest.mark.skipif(not (ROOT.parent / "third_party" / "Microduck-kissqy").exists(), reason="third_party/ not fetched")
def test_snapshot_render_matches_live_capture():
    from duckrt.config import load_camera_cfg, load_sim_cfg
    from duckrt.frame_select import SimCandidates
    from duckrt.messages import Mode
    from duckrt.runtime import SimRuntime
    from duckrt.shake import ShakeInjector
    from duckrt.config import CONFIG_DIR, load_yaml

    rt = SimRuntime(load_sim_cfg(robot="hd1910"), camera_cfg=load_camera_cfg(robot="hd1910"), render_head=True, seed=0)
    rt.camera.enable_shake(ShakeInjector(load_yaml(CONFIG_DIR / "shake.yaml"), seed=1, multiplier=2.0, dt=0.02))
    rt.camera.fps = 30.0
    sc = SimCandidates(rt)
    frames = []
    nxt = 0.0
    while rt.t < 1.5:
        if rt.t >= nxt - 1e-9:
            rt.send(Mode.WALK_FLAT, (0.3, 0.0, 0.0))
            nxt += rt.upper_period
        _, f = rt.tick()
        if f is not None:
            frames.append(f)
    ts = np.array([c["t"] for c in sc.items])
    # the camera rate computed from gyro + head joint rates (what the robot can do) equals the true one
    assert max(np.abs(c["cam_w_meas"] - c["cam_w"]).max() for c in sc.items) < 1e-4
    assert np.allclose(np.diff(ts), 1 / 30, atol=rt.backend.physics_dt + 1e-9)
    # same instants as the runtime's own 30 fps frames; rendering a snapshot later gives the same picture
    for f in frames[-5:]:
        c = sc.items[int(np.argmin(np.abs(ts - f.t_exposure)))]
        assert c["t"] == f.t_exposure
        assert np.allclose(c["T_world_cam"], f.cam_extrinsics.T_world_cam, atol=1e-9)
        img = sc.render(c, rt.camera.width, rt.camera.height)
        assert np.array_equal(img, f.image)
    # the live camera pose is restored after a snapshot render
    T_before = rt.camera.extrinsics().T_world_cam
    sc.render(sc.items[3], rt.camera.width, rt.camera.height)
    assert np.allclose(rt.camera.extrinsics().T_world_cam, T_before)
    rt.backend.close()
