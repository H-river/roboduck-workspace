"""Head camera: model edits, intrinsics, extrinsics, pixel <-> ground projection.

Conventions
* Pixels: (u, v) with u to the right, v down, pixel centres at integer coordinates
  (pixel (0, 0) covers [-0.5, 0.5]^2), as OpenCV.
* Camera frame (returned extrinsics): OpenCV, x right, y down, z forward.
  MuJoCo cameras look along -z with y up; converted with diag(1, -1, -1).
* Robot frame: origin = trunk position projected on z = 0, x = trunk heading (yaw only), z up.
* The ground is the plane z = 0 in world.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import mujoco
import numpy as np

from duckrt.messages import CameraExtrinsics, FrameMsg

if TYPE_CHECKING:
    from duckrt.backend_sim import SimBackend

HEAD_CAM = "head_cam"
TOP_CAM = "top_cam"
_MJ_TO_CV = np.diag([1.0, -1.0, -1.0])


# -- model edits ----------------------------------------------------------------------------
def head_cam_local_pose(site_pos, site_quat, pos_offset, pitch_down_deg, roll_deg: float = 0.0,
                        yaw_deg: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Camera pose in the mount body from the site frame (site +x forward, +z up).

    Mount angles relative to the site: yaw about site +z (positive = left), then pitch about the
    yawed +y (positive = optical axis down), then roll about the optical axis (positive = the
    camera's up vector tilts to its right, i.e. the camera turns clockwise seen from behind)."""
    th = math.radians(pitch_down_deg)
    if roll_deg == 0.0 and yaw_deg == 0.0:   # original construction (bit-identical for the XL330 camera)
        fwd = np.array([math.cos(th), 0.0, -math.sin(th)])
        up = np.array([math.sin(th), 0.0, math.cos(th)])
        right = np.array([0.0, -1.0, 0.0])
    else:
        ps, rl = math.radians(yaw_deg), math.radians(roll_deg)
        Rz = np.array([[math.cos(ps), -math.sin(ps), 0.0], [math.sin(ps), math.cos(ps), 0.0], [0.0, 0.0, 1.0]])
        Ry = np.array([[math.cos(th), 0.0, math.sin(th)], [0.0, 1.0, 0.0], [-math.sin(th), 0.0, math.cos(th)]])
        Rx = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(rl), math.sin(rl)], [0.0, -math.sin(rl), math.cos(rl)]])
        R = Rz @ Ry @ Rx
        fwd, up, right = R @ np.array([1.0, 0.0, 0.0]), R @ np.array([0.0, 0.0, 1.0]), R @ np.array([0.0, -1.0, 0.0])
    R_site_cam = np.column_stack([right, up, -fwd])  # MuJoCo camera axes in site coords
    q_sc = np.zeros(4)
    mujoco.mju_mat2Quat(q_sc, R_site_cam.flatten())
    q = np.zeros(4)
    mujoco.mju_mulQuat(q, np.asarray(site_quat, float), q_sc)
    R_site = np.zeros(9)
    mujoco.mju_quat2Mat(R_site, np.asarray(site_quat, float))
    pos = np.asarray(site_pos, float) + R_site.reshape(3, 3) @ np.asarray(pos_offset, float)
    return pos, q


def add_cameras(spec: mujoco.MjSpec, camera_cfg: dict, layout: dict | None) -> None:
    hc = camera_cfg["head_camera"]
    body = spec.body(hc["mount_body"])
    site = next(s for s in spec.sites if s.name == hc["mount_site"])
    site_pos, site_quat = site.pos, site.quat
    if hc.get("site_pose_override"):   # robot config (e.g. HD1910: vendor runtime kinematics site)
        site_pos, site_quat = hc["site_pose_override"]["pos"], hc["site_pose_override"]["quat"]
    pos, quat = head_cam_local_pose(site_pos, site_quat, hc["pos_offset_m"], hc["pitch_down_deg"],
                                    hc.get("roll_deg", 0.0), hc.get("yaw_deg", 0.0))
    cam = body.add_camera()
    cam.name = HEAD_CAM
    cam.pos = pos
    cam.quat = quat
    if hc.get("intrinsics_from"):
        # real-camera model (configs/camera_real.yaml): render the UPRIGHT pinhole image with the
        # calibrated, off-centre K (scaled to render_size). MuJoCo needs a sensor size for
        # focal / principal in pixels; only the ratios matter (NOTES phase 3 §0.8).
        W, H = (int(v) for v in hc["render_size"])
        K = real_camera_K(hc)
        pitch = float(hc["sensor_pixel_pitch_m"])
        cam.resolution = [W, H]
        cam.sensor_size = [W * pitch, H * pitch]
        cam.focal_pixel = [K[0, 0], K[1, 1]]
        cam.principal_pixel = [(W - 1) / 2 - K[0, 2], (H - 1) / 2 - K[1, 2]]
    else:
        cam.fovy = float(hc["fovy_deg"])

    tc = camera_cfg["top_cam"]
    if layout is not None:
        ext = layout["_arena_size"]
        centre = layout["_arena_centre"]
    else:
        ext, centre = tc["default_extent_m"], [0.0, 0.0]
    half_w = ext[0] / 2 + tc["margin_m"]
    half_h = ext[1] / 2 + tc["margin_m"]
    aspect = tc["width"] / tc["height"]
    half_fov = math.radians(tc["fovy_deg"]) / 2
    z = max(half_h, half_w / aspect) / math.tan(half_fov)
    top = spec.worldbody.add_camera()
    top.name = TOP_CAM
    top.pos = [centre[0], centre[1], z]
    top.quat = [1.0, 0.0, 0.0, 0.0]  # looks down -z, image up = +y (world)
    top.fovy = float(tc["fovy_deg"])


def real_camera_K(hc: dict) -> np.ndarray:
    """Upright K at the render size, from configs/camera_real.yaml."""
    from duckrt.config import load_yaml
    from duckrt.preprocess import Preprocess

    pp = Preprocess(load_yaml(hc["intrinsics_from"]))
    W, H = (int(v) for v in hc["render_size"])
    if abs(H - W * pp.up_h / pp.up_w) > 1e-6:
        raise ValueError(f"render_size {W} x {H} is not a scale of the upright {pp.up_w} x {pp.up_h}")
    return pp.K_upright_at(W)


# -- intrinsics / extrinsics ----------------------------------------------------------------
def intrinsics(fovy_deg: float, width: int, height: int) -> np.ndarray:
    """Pinhole K for a MuJoCo camera (fovy is vertical, square pixels)."""
    f = (height / 2.0) / math.tan(math.radians(fovy_deg) / 2.0)
    return np.array([[f, 0.0, width / 2.0 - 0.5], [0.0, f, height / 2.0 - 0.5], [0.0, 0.0, 1.0]])


def _T(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def robot_frame(base_pos: np.ndarray, base_yaw: float) -> np.ndarray:
    c, s = math.cos(base_yaw), math.sin(base_yaw)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return _T(R, np.array([base_pos[0], base_pos[1], 0.0]))


def extrinsics_from_data(model, data, cam_name: str, base_pos, base_yaw) -> CameraExtrinsics:
    cid = model.camera(cam_name).id
    R_mj = data.cam_xmat[cid].reshape(3, 3)
    T_wc = _T(R_mj @ _MJ_TO_CV, data.cam_xpos[cid].copy())
    T_wr = robot_frame(base_pos, base_yaw)
    return CameraExtrinsics(T_world_cam=T_wc, T_robot_cam=np.linalg.inv(T_wr) @ T_wc, T_world_robot=T_wr)


# -- projection -----------------------------------------------------------------------------
def pixel_to_ground(u: float, v: float, K: np.ndarray, T_world_cam: np.ndarray, ground_z: float = 0.0):
    """Intersect the pixel ray with the plane z = ground_z (world). Returns the 3-D world
    point, or None if the ray does not point down to the plane (horizon / above)."""
    d_cam = np.linalg.solve(K, np.array([u, v, 1.0]))
    R, t = T_world_cam[:3, :3], T_world_cam[:3, 3]
    d = R @ d_cam
    if d[2] >= -1e-9:
        return None
    s = (ground_z - t[2]) / d[2]
    if s <= 0:
        return None
    return t + s * d


def ground_to_pixel(p_world, K: np.ndarray, T_world_cam: np.ndarray, width: int | None = None,
                    height: int | None = None):
    """Project a world point to pixels. Returns (u, v) or None if behind the camera (or,
    when width/height are given, outside the image)."""
    R, t = T_world_cam[:3, :3], T_world_cam[:3, 3]
    p_cam = R.T @ (np.asarray(p_world, float) - t)
    if p_cam[2] <= 1e-9:
        return None
    uvw = K @ p_cam
    u, v = uvw[0] / uvw[2], uvw[1] / uvw[2]
    if width is not None and height is not None and not (-0.5 <= u <= width - 0.5 and -0.5 <= v <= height - 0.5):
        return None
    return float(u), float(v)


def world_to_robot(p_world, T_world_robot: np.ndarray) -> np.ndarray:
    T = np.linalg.inv(T_world_robot)
    return T[:3, :3] @ np.asarray(p_world, float) + T[:3, 3]


# -- runtime wrapper ------------------------------------------------------------------------
class HeadCamera:
    """Head camera at runtime. Two models:
    * fovy (XL330 default, configs/camera.yaml): symmetric pinhole from fovy_deg, width x height.
    * real (head_camera.intrinsics_from = configs/camera_real.yaml, HD1910): renders the UPRIGHT
      image (720 x 1280 scaled to render_size) with the calibrated K, no distortion; K_model is the
      VLA input's K after duckrt.preprocess crop + resize.

    Perturbations (set_perturbation; scene randomisation, phase-3 step 5), relative to the mount:
    pitch_deg / roll_deg / yaw_deg (same sense as the mount angles), height_m (along the site +z),
    focal_scale (fx, fy x), principal_px ([du, dv] at the FULL upright resolution 720 x 1280).
    Every FrameMsg carries the K actually used and the perturbation."""

    PERTURB_KEYS = ("pitch_deg", "roll_deg", "yaw_deg", "height_m", "focal_scale", "principal_px")

    def __init__(self, camera_cfg: dict, backend: "SimBackend"):
        hc = camera_cfg["head_camera"]
        self.cfg = hc
        self.backend = backend
        self.cid = backend.model.camera(HEAD_CAM).id
        self.debug_segmentation = False   # recorder debug: also render a segmentation image per frame
        self.real = bool(hc.get("intrinsics_from"))
        self.fps = float(hc["fps"])
        if self.real:
            from duckrt.config import load_yaml
            from duckrt.preprocess import Preprocess

            self.pp = Preprocess(load_yaml(hc["intrinsics_from"]))
            self.width, self.height = (int(v) for v in hc["render_size"])
            self.K_nominal = real_camera_K(hc)
            self.fovy = None
            self._nominal_pose = (backend.model.cam_pos[self.cid].copy(), backend.model.cam_quat[self.cid].copy())
            self._nominal_intrinsic = backend.model.cam_intrinsic[self.cid].copy()
            self.perturbation = self.zero_perturbation()
            self.K = self.K_nominal.copy()
        else:
            self.width, self.height = int(hc["width"]), int(hc["height"])
            self.fovy = float(backend.model.cam_fovy[self.cid])
            self.K = intrinsics(self.fovy, self.width, self.height)
            self.perturbation = None

    # -- real-camera model -------------------------------------------------------------------
    @staticmethod
    def zero_perturbation() -> dict:
        return {"pitch_deg": 0.0, "roll_deg": 0.0, "yaw_deg": 0.0, "height_m": 0.0, "focal_scale": 1.0,
                "principal_px": [0.0, 0.0]}

    @property
    def K_model(self) -> np.ndarray | None:
        """K of the model (VLA) image for the current K (None for the fovy camera)."""
        if not self.real:
            return None
        return self.pp.model_K_from_upright(self.K, self.width)

    def set_perturbation(self, p: dict | None = None) -> None:
        """Apply mount / intrinsic perturbations (None or {} = nominal). Changes the compiled
        model's camera pose / intrinsics in place (rendering reads them every frame)."""
        if not self.real:
            raise RuntimeError("camera perturbations need the real-camera model (intrinsics_from)")
        q = self.zero_perturbation()
        for k, v in (p or {}).items():
            if k not in self.PERTURB_KEYS:
                raise KeyError(f"unknown camera perturbation {k!r}")
            q[k] = v
        hc, m = self.cfg, self.backend.model
        spec_site = self.backend.world.spec.site(hc["mount_site"])
        site_pos, site_quat = spec_site.pos, spec_site.quat
        if hc.get("site_pose_override"):
            site_pos, site_quat = hc["site_pose_override"]["pos"], hc["site_pose_override"]["quat"]
        off = np.asarray(hc["pos_offset_m"], float) + np.array([0.0, 0.0, float(q["height_m"])])
        pos, quat = head_cam_local_pose(site_pos, site_quat, off, hc["pitch_down_deg"] + q["pitch_deg"],
                                        hc.get("roll_deg", 0.0) + q["roll_deg"], hc.get("yaw_deg", 0.0) + q["yaw_deg"])
        m.cam_pos[self.cid] = pos
        m.cam_quat[self.cid] = quat
        K = self.K_nominal.copy()
        K[0, 0] *= q["focal_scale"]
        K[1, 1] *= q["focal_scale"]
        sc = self.width / self.pp.up_w
        K[0, 2] += q["principal_px"][0] * sc
        K[1, 2] += q["principal_px"][1] * sc
        W, H = self.width, self.height
        sw, sh = m.cam_sensorsize[self.cid]
        m.cam_intrinsic[self.cid] = [K[0, 0] * sw / W, K[1, 1] * sh / H, ((W - 1) / 2 - K[0, 2]) * sw / W,
                                     ((H - 1) / 2 - K[1, 2]) * sh / H]
        self.K = K
        self.perturbation = q

    def extrinsics(self) -> CameraExtrinsics:
        """Camera pose at the current sim time (world and robot frame)."""
        b = self.backend
        rd = b.sync_render_data()
        return extrinsics_from_data(b.model, rd, HEAD_CAM, b.base_pos(), b.base_yaw())

    def capture(self) -> FrameMsg:
        b = self.backend
        img = b.render(HEAD_CAM, self.width, self.height)
        ext = extrinsics_from_data(b.model, b.rdata, HEAD_CAM, b.base_pos(), b.base_yaw())
        meta = {"K": self.K.copy(), "fovy_deg": self.fovy}
        if self.real:
            meta.update({"image_frame": "upright", "K_model": self.K_model, "perturbation": dict(self.perturbation)})
        if self.debug_segmentation:
            meta["segmentation"] = b.render(HEAD_CAM, self.width, self.height, segmentation=True)
        return FrameMsg(t_exposure=b.time, image=img, head_q=b.head_q(), imu_quat=b.imu_quat(),
                        cam_extrinsics=ext, meta=meta)
