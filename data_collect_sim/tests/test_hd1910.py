"""hd1910 robot config: model vs contract, IMU convention, command slots, kick window, filters.

Needs third_party/ (scripts/fetch_third_party.sh); skipped when it is missing.
"""

from __future__ import annotations

import numpy as np
import pytest

from duckrt.config import ROOT, load_sim_cfg

pytestmark = pytest.mark.skipif(not (ROOT.parent / "third_party" / "Microduck-kissqy").exists(),
                                reason="third_party/ not fetched (scripts/fetch_third_party.sh)")


@pytest.fixture(scope="module")
def rt():
    from duckrt.runtime import SimRuntime

    return SimRuntime(load_sim_cfg(robot="hd1910"), seed=0)


def test_xl330_default_unchanged():
    """The default robot config merges back to exactly the pre-split sim.yaml content."""
    cfg = load_sim_cfg()
    assert cfg["robot_name"] == "xl330"
    assert cfg["robot"]["mjcf"].endswith("mjlab_microduck/robot/microduck/robot_allcollisions.xml")
    assert cfg["runtime"]["policies"] == {"walk_flat": "walk_flat", "stand": "walk_flat_2600", "kick": "kick"}
    assert "imu_convention" not in cfg["robot"] and "type" not in cfg["actuator"]


def test_model_matches_contract(rt):
    m = rt.backend.model
    assert abs(m.body_subtreemass[rt.backend.trunk_id] - 0.82) < 1e-9
    assert sum(1 for j in range(m.njnt) if m.joint(j).name.startswith("passive_")) == 14
    assert m.nu == 14


def test_imu_upright_and_roundtrip(rt):
    b = rt.backend
    rt.reset(0)
    pol = rt.policies["walk_flat"]
    g = pol.obs_builder.imu.obs_gravity(b.imu_quat())
    assert np.allclose(g, [0, 0, -1], atol=2e-3)       # training: projected_gravity_b, upright (0, 0, -1)
    w = np.array([0.3, -0.2, 0.5])
    b.data.qvel[b.free_vadr + 3:b.free_vadr + 6] = w
    assert np.allclose(pol.obs_builder.imu.obs_gyro(b.imu_gyro()), w, atol=1e-12)   # trunk-frame gyro
    q = b.imu.body_quat(b.imu_quat())
    assert np.allclose(np.abs(q), np.abs(b.base_quat()), atol=1e-12)
    rt.reset(0)


def test_shared_policy_and_head_command(rt):
    from duckrt.messages import Mode

    assert rt.policies["walk_flat"] is rt.policies["stand"]
    rt.reset(0)
    rt.send(Mode.STAND, head_cmd=(-0.2, 0.3, 0.0, 0.0))
    rt.tick()
    obs = rt.switcher.active.last_obs
    assert np.allclose(obs[51:55], [-0.2, 0.3, 0.0, 0.0]) and np.allclose(obs[55:61], 0.0)
    rt.send(Mode.STAND, head_pitch_down_deg=30.0)
    rt.tick()
    x = np.radians(30.0) / 2
    assert np.allclose(rt.switcher.active.last_obs[51:53], [-x, x], atol=1e-6)
    rt.reset(0)


def test_kick_window_25_ticks_history_carried(rt):
    from duckrt.messages import Mode

    rt.reset(0)
    for _ in range(10):
        rt.send(Mode.STAND)
        rt.tick()
    walk = rt.policies["walk_flat"]
    kick = rt.policies["kick"]
    last_walk = walk.last_action.copy()
    rt.send(Mode.KICK, kick_foot="left")
    ticks, first = 0, None
    while True:
        rt.tick()
        if rt.switcher.active is kick:
            ticks += 1
            if first is None:
                first = kick.last_obs.copy()
        if rt.switcher.kick is None:
            break
    assert ticks == 25
    assert np.allclose(first[34:48], last_walk)          # previous action carried over, not reset
    assert np.allclose(first[48:61], 0.0)                # all 13 command slots zero during the window
    assert rt.switcher.active is walk                    # back to walk on the tick the window ends
    rt.send(Mode.KICK, kick_foot="right")                # no kick_right policy -> ignored
    assert rt.switcher.kick is None
    rt.reset(0)


def test_deploy_target_filter(rt):
    from duckrt.messages import Mode

    rt.reset(0)
    sw = rt.switcher
    assert sw.target_filter == "deploy"
    pol = rt.policies["walk_flat"]
    sw._filter_prev = np.zeros(14)
    out = sw.filter_targets(np.ones(14), pol)
    head = np.array([n in ("neck_pitch", "head_pitch", "head_yaw", "head_roll") for n in pol.card.joint_names])
    assert np.allclose(out[head], 0.5) and np.allclose(out[~head], 0.7)
    kick = rt.policies["kick"]
    sw._filter_prev = np.zeros(14)
    assert np.allclose(sw.filter_targets(np.ones(14), kick), 1.0)   # kick: passthrough
    rt.reset(0)
    rt.send(Mode.STAND)
    rt.tick()


def test_camera_pitch_signs():
    """camera pitch down = -d(neck_pitch) + d(head_pitch) (head_override signs)."""
    from duckrt.backend_sim import SimBackend
    from duckrt.camera import HEAD_CAM
    from duckrt.config import load_camera_cfg

    b = SimBackend(load_sim_cfg(robot="hd1910"), camera_cfg=load_camera_cfg(robot="hd1910"))
    m, d = b.model, b.data

    def pitch():
        rd = b.sync_render_data()
        f = -rd.cam_xmat[m.camera(HEAD_CAM).id].reshape(3, 3)[:, 2]
        return np.degrees(np.arcsin(-f[2]))

    p0 = pitch()
    for jn, sign in (("neck_pitch", -1), ("head_pitch", 1)):
        a = m.jnt_qposadr[m.joint(jn).id]
        d.qpos[a] += 0.2
        assert np.sign(pitch() - p0) == sign
        d.qpos[a] -= 0.2


def test_real_camera_model_and_perturbation():
    """Sim head camera = upright pinhole with the calibrated K; K_model == preprocess K_model;
    perturbations change pose / K and are reported in the FrameMsg."""
    from duckrt.camera import HEAD_CAM, ground_to_pixel
    from duckrt.config import load_camera_cfg
    from duckrt.preprocess import Preprocess
    from duckrt.runtime import SimRuntime

    rt = SimRuntime(load_sim_cfg(robot="hd1910"), camera_cfg=load_camera_cfg(robot="hd1910"), render_head=True, seed=0)
    c = rt.camera
    pp = Preprocess()
    assert c.real and (c.width, c.height) == (360, 640)
    assert np.allclose(c.K_model, pp.K_model)
    f = c.capture()
    assert f.image.shape == (640, 360, 3) and f.meta["image_frame"] == "upright"
    assert np.allclose(f.meta["K_model"], pp.K_model)
    T0 = c.extrinsics().T_world_cam.copy()
    c.set_perturbation({"pitch_deg": 5.0, "focal_scale": 1.03, "principal_px": [10, -6]})
    T1 = c.extrinsics().T_world_cam
    fwd0, fwd1 = T0[:3, 2], T1[:3, 2]
    assert np.degrees(np.arcsin(-fwd1[2])) - np.degrees(np.arcsin(-fwd0[2])) == pytest.approx(5.0, abs=0.05)
    assert c.K[0, 0] == pytest.approx(c.K_nominal[0, 0] * 1.03)
    assert c.K[0, 2] == pytest.approx(c.K_nominal[0, 2] + 5.0)          # 10 px at full res = 5 px at 360
    assert c.capture().meta["perturbation"]["focal_scale"] == 1.03
    c.set_perturbation(None)
    assert np.allclose(c.K, c.K_nominal) and np.allclose(c.extrinsics().T_world_cam, T0)
    # projection of a far ground point lands inside the upright image
    assert ground_to_pixel([1.5, 0.0, 0.0], c.K, T0, c.width, c.height) is not None
    rt.backend.close()
