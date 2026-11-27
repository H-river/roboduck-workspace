"""Dynamic camera shake and the measurable camera attitude (phase 3 supplement, step 2)."""

from __future__ import annotations

import numpy as np
import pytest

from duckrt.config import CONFIG_DIR, ROOT, load_yaml

pytestmark = pytest.mark.skipif(not (ROOT.parent / "third_party" / "Microduck-kissqy").exists(),
                                reason="third_party/ not fetched")


@pytest.fixture(scope="module")
def rt():
    from duckrt.config import load_camera_cfg, load_sim_cfg
    from duckrt.runtime import SimRuntime

    r = SimRuntime(load_sim_cfg(robot="hd1910"), camera_cfg=load_camera_cfg(robot="hd1910"), seed=0)
    yield r
    r.backend.close()


def _walk(rt, seconds=3.0):
    from duckrt.evaluation import hold
    from duckrt.messages import Mode

    hold(rt, seconds, Mode.WALK_FLAT, (0.2, 0.0, 0.0))


def test_mount_offset_not_in_cam_att_meas_dynamic_is(rt):
    from duckrt.evaluation import cam_angles

    c = rt.camera
    rt.reset(0)
    _walk(rt, 1.0)
    d = rt.backend.data
    meas0 = np.array(c.measurable_attitude(d))
    true0 = np.array(cam_angles(c.extrinsics().T_world_cam))
    assert np.allclose(meas0, true0, atol=1e-6)            # nothing perturbed: measurable == true
    c.set_perturbation({"pitch_deg": 5.0, "roll_deg": -3.0})
    true1 = np.array(cam_angles(c.extrinsics().T_world_cam))
    assert abs(true1[0] - true0[0] - 5.0) < 0.1               # the picture moved ...
    assert np.allclose(c.measurable_attitude(d), meas0, atol=1e-6)   # ... the robot cannot see the mount offset
    c.dynamic = {"pitch_deg": 2.0, "roll_deg": 0.0, "yaw_deg": 0.0, "height_m": 0.0}
    c._apply_pose()
    assert abs(c.measurable_attitude(d)[0] - meas0[0] - 2.0) < 0.05   # dynamic shake is measurable
    c.set_perturbation(None)
    c.reset_shake()


def test_injector_deterministic_and_active(rt):
    from duckrt.shake import ShakeInjector

    cfg = load_yaml(CONFIG_DIR / "shake.yaml")
    runs = []
    for _ in range(2):
        rt.camera.enable_shake(ShakeInjector(cfg, seed=3, multiplier=2.0, dt=0.02))
        rt.reset(3)
        offs = []
        for _k in range(150):
            if _k % 5 == 0:
                from duckrt.messages import Mode
                rt.send(Mode.WALK_FLAT, (0.2, 0.0, 0.0))
            rt.tick()
            offs.append(list(rt.camera.dynamic.values()))
        runs.append(np.array(offs))
    assert np.array_equal(runs[0], runs[1])
    assert np.abs(runs[0][50:, 1]).max() > 0.5            # roll offset in degrees while walking
    rt.camera.enable_shake(None)


def test_multiplier_sampling_in_range():
    from duckrt.shake import ShakeInjector

    cfg = load_yaml(CONFIG_DIR / "shake.yaml")
    ms = [ShakeInjector.sample_multiplier(cfg, s) for s in range(50)]
    lo, hi = cfg["multiplier_range"]
    assert all(lo <= m <= hi for m in ms) and ms == [ShakeInjector.sample_multiplier(cfg, s) for s in range(50)]
