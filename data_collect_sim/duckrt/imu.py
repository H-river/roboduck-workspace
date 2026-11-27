"""IMU models: how the simulated sensor reports, and how the deploy code turns that into the
policy's base_ang_vel / projected_gravity observation terms.

Each robot config names its convention (robot.imu_convention):

* bno080_af (XL330 / AI-FanGe, default). Sensor frame = body (x) conj(mount);
  gyro_sensor = R(mount) w_body; obs gyro = gyro_sensor; obs gravity =
  quat_apply_inverse(q_sensor, +z) (deploy microduck/src/observer.py:76-85). Upright gravity
  obs = (1, 0, 0). NOTES §0.1-1b.
* sflp_pollen (HD1910 / official 0.15.1 decoder, third_party/microduck/duck-control/src/imu.rs:
  107-156). mount = sensor->trunk: q_trunk = q_sensor (x) conj(mount),
  gyro_trunk = R(mount) gyro_sensor, gravity = normalise(R(q_trunk)^T (0, 0, -1)); upright
  gravity obs = (0, 0, -1). The simulated sensor is synthesised with the same mount so the
  round trip is exact: q_sensor = q_trunk (x) mount, gyro_sensor = R(mount)^T w_trunk.
  Training (RL/tasks/mdp.py:3760-3803) uses trunk-frame values with a <= 6 deg random
  misalignment (nominal 0), so obs == training at nominal. The deploy decoder's 3-sample
  median (spike rejection) is not modelled (NOTES §0.4).
"""

from __future__ import annotations

import mujoco
import numpy as np

from duckrt.upstream import imu_quat_to_body, quat_apply_inverse

_UP = (0.0, 0.0, 1.0)


def _mul(a, b) -> np.ndarray:
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, np.asarray(a, float), np.asarray(b, float))
    return out


def _conj(q) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def _rot(q, v) -> np.ndarray:
    out = np.zeros(3)
    mujoco.mju_rotVecQuat(out, np.asarray(v, float), np.asarray(q, float))
    return out


class Bno080AF:
    """XL330 / AI-FanGe convention. The arithmetic is exactly what SimBackend / ObsBuilder /
    Switcher did before robot configs existed, so the XL330 results stay bit-identical."""

    name = "bno080_af"

    def __init__(self, mount_quat):
        m = np.asarray(mount_quat, dtype=np.float64)
        self.mount = m / np.linalg.norm(m)

    # sim side: synthesise the sensor
    def sensor_quat(self, q_body: np.ndarray) -> np.ndarray:
        return _mul(q_body, _conj(self.mount))

    def sensor_gyro(self, w_body: np.ndarray) -> np.ndarray:
        return _rot(self.mount, w_body)

    def sensor_acc(self, a_site: np.ndarray) -> np.ndarray:
        return _rot(self.mount, _rot(self.mount, a_site))

    # deploy side: sensor -> observation
    def obs_gyro(self, gyro) -> np.ndarray:
        return np.asarray(gyro, dtype=np.float64)

    def obs_gravity(self, imu_quat) -> np.ndarray:
        return np.asarray(quat_apply_inverse(imu_quat, _UP))

    def body_quat(self, imu_quat) -> np.ndarray:
        return np.asarray(imu_quat_to_body(tuple(float(v) for v in imu_quat)), dtype=np.float64)

    def body_up_z(self, imu_quat) -> float:
        w, x, y, z = imu_quat_to_body(tuple(float(v) for v in imu_quat))
        return 1.0 - 2.0 * (x * x + y * y)


class SflpPollen:
    """Official 0.15.1 SflpDecoder convention (mount = sensor -> trunk)."""

    name = "sflp_pollen"

    def __init__(self, mount_quat):
        m = np.asarray(mount_quat, dtype=np.float64)
        self.mount = m / np.linalg.norm(m)

    def sensor_quat(self, q_body: np.ndarray) -> np.ndarray:
        return _mul(q_body, self.mount)

    def sensor_gyro(self, w_body: np.ndarray) -> np.ndarray:
        return _rot(_conj(self.mount), w_body)

    def sensor_acc(self, a_trunk: np.ndarray) -> np.ndarray:
        return _rot(_conj(self.mount), a_trunk)

    def body_quat(self, imu_quat) -> np.ndarray:
        q = _mul(np.asarray(imu_quat, float), _conj(self.mount))
        return q / np.linalg.norm(q)

    def obs_gyro(self, gyro) -> np.ndarray:
        return _rot(self.mount, gyro)

    def obs_gravity(self, imu_quat) -> np.ndarray:
        g = _rot(_conj(self.body_quat(imu_quat)), np.array([0.0, 0.0, -1.0]))
        n = np.linalg.norm(g)
        return g / n if n > 0.1 else np.array([0.0, 0.0, -1.0])

    def body_up_z(self, imu_quat) -> float:
        w, x, y, z = self.body_quat(imu_quat)
        return float(1.0 - 2.0 * (x * x + y * y))


CONVENTIONS = {c.name: c for c in (Bno080AF, SflpPollen)}


def make_imu(robot_cfg: dict):
    conv = robot_cfg.get("imu_convention", Bno080AF.name)
    if conv not in CONVENTIONS:
        raise ValueError(f"imu_convention {conv!r} not in {sorted(CONVENTIONS)}")
    return CONVENTIONS[conv](robot_cfg["imu_mount_quat"])
