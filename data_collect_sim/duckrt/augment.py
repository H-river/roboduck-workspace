"""Online augmentations of UPRIGHT frames (applied before duckrt.preprocess makes the model image).

Each augmentation returns (image, map_points, params): map_points(uv) takes pixel coordinates of the
input upright image to the augmented one, so label points follow the image. Parameters:
configs/augment.yaml (ranges marked as placeholders where they wait for real-robot data).

Motion (blur + rolling shutter), the one that needs the camera's angular velocity omega (camera
OpenCV frame, rad/s; recorder column cam_ang_vel at the exposure time): pure rotation, so a pixel p of
the image at reference time 0 is seen at time t at  K exp(-[omega] t) K^-1 p.
  * rolling shutter: the sensor reads raw ROWS one after another; the camera is mounted a quarter turn
    off, so raw rows are upright COLUMNS: column x is exposed at t(x) (readout_s over the width; which
    side reads first is a config assumption).
  * motion blur: each column integrates over its exposure window [t(x) - e/2, t(x) + e/2] (e =
    exposure time; the rendered pose is the window centre of the reference column).
  Output pixel p_out (column x) averages, over n samples tau of the window,
      src = K exp([omega] (t(x) + tau)) K^-1 p_out      (remap from the input image)
  With omega = 0, or e = readout = 0, this is the identity.
  map_points: solves K exp([omega] t(x_out)) K^-1 p_out = p_in for p_out (fixed-point, column time
  depends on the output column), i.e. where the blur centroid / the rolled feature lands.
Compression: JPEG at a sampled quality with chroma subsampling (WebRTC frames are lossy video).
Photometric: brightness / contrast / colour-temperature gains.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import cv2
import numpy as np

from duckrt.config import CONFIG_DIR, load_yaml


def _rotvec_to_R(w: np.ndarray) -> np.ndarray:
    R, _ = cv2.Rodrigues(np.asarray(w, dtype=np.float64).reshape(3, 1))
    return R


def identity_map(uv):
    return np.asarray(uv, dtype=np.float64)


@dataclass
class AugResult:
    image: np.ndarray
    map_points: Callable = identity_map
    params: dict = field(default_factory=dict)


def column_times(width: int, readout_s: float, readout_from: str) -> np.ndarray:
    """Exposure-centre time of every upright column relative to the frame's reference (centre) column."""
    x = np.arange(width, dtype=np.float64)
    frac = (width - 1 - x) / max(width - 1, 1) if readout_from == "upright_right" else x / max(width - 1, 1)
    return (frac - 0.5) * readout_s


def motion(img: np.ndarray, K: np.ndarray, omega: np.ndarray, exposure_s: float, readout_s: float,
           readout_from: str = "upright_right", n_samples: int = 9) -> AugResult:
    omega = np.asarray(omega, dtype=np.float64)
    h, w = img.shape[:2]
    params = {"omega": omega.tolist(), "exposure_s": float(exposure_s), "readout_s": float(readout_s),
              "readout_from": readout_from, "n_samples": int(n_samples)}
    if not np.any(omega) or (exposure_s <= 0 and readout_s <= 0):
        return AugResult(img.copy(), identity_map, params)
    K = np.asarray(K, dtype=np.float64)
    Kinv = np.linalg.inv(K)
    tcol = column_times(w, readout_s, readout_from)
    if exposure_s > 0:
        # at least one sample per pixel of blur (else the blur shows as ghost copies): longest image
        # motion over the exposure ~ |omega_xy| f + |omega_z| r_max
        r_max = float(np.hypot(max(K[0, 2], w - K[0, 2]), max(K[1, 2], h - K[1, 2])))
        blur_px = exposure_s * (np.hypot(omega[0], omega[1]) * max(K[0, 0], K[1, 1]) + abs(omega[2]) * r_max)
        n_samples = int(min(max(n_samples, np.ceil(blur_px) + 1), 96))
        params["n_samples"] = n_samples
    taus = np.linspace(-exposure_s / 2, exposure_s / 2, n_samples) if exposure_s > 0 else np.zeros(1)
    # one homography per column: H(x) = K R(t(x) + tau) K^-1 (R = Rodrigues about omega), applied to (u, v, 1);
    # identical maths to motion_reference (bit-identical output there), ~4x faster
    nrm = np.linalg.norm(omega)
    axis = omega / nrm
    ax = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    aa = np.outer(axis, axis)
    u = np.arange(w, dtype=np.float64)[None, :]
    v = np.arange(h, dtype=np.float64)[:, None]
    acc = np.zeros(img.shape, dtype=np.float64)
    for tau in taus:
        th = nrm * (tcol + tau)                                        # (w,)
        c, s = np.cos(th), np.sin(th)
        R = c[:, None, None] * np.eye(3) + s[:, None, None] * ax + (1 - c)[:, None, None] * aa
        H = np.einsum("ij,cjk,kl->cil", K, R, Kinv)                    # (w, 3, 3)
        den = H[:, 2, 0] * u + H[:, 2, 1] * v + H[:, 2, 2]
        mx = ((H[:, 0, 0] * u + H[:, 0, 1] * v + H[:, 0, 2]) / den).astype(np.float32)
        my = ((H[:, 1, 0] * u + H[:, 1, 1] * v + H[:, 1, 2]) / den).astype(np.float32)
        cv2.accumulate(cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), acc)
    out = np.clip(acc / len(taus) + 0.5, 0, 255).astype(img.dtype) if img.dtype == np.uint8 else (acc / len(taus)).astype(img.dtype)

    def map_points(uv):
        uv = np.atleast_2d(np.asarray(uv, dtype=np.float64))
        pin = np.concatenate([uv, np.ones((len(uv), 1))], 1)
        pout = uv.copy()
        for _ in range(6):     # column time depends on where the point lands
            x = np.clip(pout[:, 0], 0, w - 1)
            frac = (w - 1 - x) / max(w - 1, 1) if readout_from == "upright_right" else x / max(w - 1, 1)
            t = (frac - 0.5) * readout_s
            for i in range(len(uv)):
                R = _rotvec_to_R(-omega * t[i])                       # inverse of exp([omega] t)
                q = K @ R @ Kinv @ pin[i]
                pout[i] = q[:2] / q[2]
        return pout

    return AugResult(out, map_points, params)


def motion_reference(img: np.ndarray, K: np.ndarray, omega: np.ndarray, exposure_s: float, readout_s: float,
           readout_from: str = "upright_right", n_samples: int = 9) -> AugResult:
    """Per-pixel Rodrigues version of motion() (slow, kept as the reference; tests/test_augment.py checks they agree)."""
    omega = np.asarray(omega, dtype=np.float64)
    h, w = img.shape[:2]
    params = {"omega": omega.tolist(), "exposure_s": float(exposure_s), "readout_s": float(readout_s),
              "readout_from": readout_from, "n_samples": int(n_samples)}
    if not np.any(omega) or (exposure_s <= 0 and readout_s <= 0):
        return AugResult(img.copy(), identity_map, params)
    Kinv = np.linalg.inv(K)
    tcol = column_times(w, readout_s, readout_from)
    if exposure_s > 0:
        # at least one sample per pixel of blur (else the blur shows as ghost copies): longest image
        # motion over the exposure ~ |omega_xy| f + |omega_z| r_max
        r_max = float(np.hypot(max(K[0, 2], w - K[0, 2]), max(K[1, 2], h - K[1, 2])))
        blur_px = exposure_s * (np.hypot(omega[0], omega[1]) * max(K[0, 0], K[1, 1]) + abs(omega[2]) * r_max)
        n_samples = int(min(max(n_samples, np.ceil(blur_px) + 1), 96))
        params["n_samples"] = n_samples
    taus = np.linspace(-exposure_s / 2, exposure_s / 2, n_samples) if exposure_s > 0 else np.zeros(1)
    v, u = np.mgrid[0:h, 0:w].astype(np.float64)
    rays = np.stack([u, v, np.ones_like(u)], -1) @ Kinv.T            # (h, w, 3)
    acc = np.zeros(img.shape, dtype=np.float64)
    # rotation for each (column time + tau): first order in omega * t is exact enough per column (|wt| < 0.1 rad),
    # but use the exact Rodrigues rotation per distinct time to keep it a true rotation
    for tau in taus:
        t = tcol + tau                                                 # (w,)
        th = np.linalg.norm(omega) * t
        axis = omega / np.linalg.norm(omega)
        c, s = np.cos(th), np.sin(th)
        # Rodrigues applied per column: R(t) r = r c + (axis x r) s + axis (axis . r)(1 - c)
        cr = np.cross(axis, rays)
        dot = rays @ axis
        src = rays * c[None, :, None] + cr * s[None, :, None] + axis[None, None, :] * (dot * (1 - c)[None, :])[..., None]
        p = src @ K.T
        mx = (p[..., 0] / p[..., 2]).astype(np.float32)
        my = (p[..., 1] / p[..., 2]).astype(np.float32)
        acc += cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float64)
    out = np.clip(acc / len(taus) + 0.5, 0, 255).astype(img.dtype) if img.dtype == np.uint8 else (acc / len(taus)).astype(img.dtype)

    def map_points(uv):
        uv = np.atleast_2d(np.asarray(uv, dtype=np.float64))
        pin = np.concatenate([uv, np.ones((len(uv), 1))], 1)
        pout = uv.copy()
        for _ in range(6):     # column time depends on where the point lands
            x = np.clip(pout[:, 0], 0, w - 1)
            frac = (w - 1 - x) / max(w - 1, 1) if readout_from == "upright_right" else x / max(w - 1, 1)
            t = (frac - 0.5) * readout_s
            for i in range(len(uv)):
                R = _rotvec_to_R(-omega * t[i])                       # inverse of exp([omega] t)
                q = K @ R @ Kinv @ pin[i]
                pout[i] = q[:2] / q[2]
        return pout

    return AugResult(out, map_points, params)


def jpeg(img: np.ndarray, quality: int, chroma: str = "420") -> AugResult:
    flags = [cv2.IMWRITE_JPEG_QUALITY, int(quality)]
    sf = {"420": "IMWRITE_JPEG_SAMPLING_FACTOR_420", "422": "IMWRITE_JPEG_SAMPLING_FACTOR_422",
          "444": "IMWRITE_JPEG_SAMPLING_FACTOR_444"}[chroma]
    if hasattr(cv2, "IMWRITE_JPEG_SAMPLING_FACTOR") and hasattr(cv2, sf):
        flags += [cv2.IMWRITE_JPEG_SAMPLING_FACTOR, getattr(cv2, sf)]
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), flags)
    out = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return AugResult(out, identity_map, {"quality": int(quality), "chroma": chroma})


def photometric(img: np.ndarray, brightness: float, contrast: float, rb_gain: tuple[float, float]) -> AugResult:
    x = img.astype(np.float32)
    mean = x.mean()
    x = (x - mean) * contrast + mean
    x *= brightness
    x[..., 0] *= rb_gain[0]
    x[..., 2] *= rb_gain[1]
    out = np.clip(x + 0.5, 0, 255).astype(np.uint8)
    return AugResult(out, identity_map, {"brightness": brightness, "contrast": contrast, "rb_gain": list(rb_gain)})


class Augmenter:
    """Applies the enabled augmentations (configs/augment.yaml) with their probabilities, in the order
    motion -> photometric -> jpeg; returns the image, the composed point map and every sampled value."""

    def __init__(self, cfg: dict | None = None):
        self.cfg = cfg or load_yaml(CONFIG_DIR / "augment.yaml")

    def __call__(self, img: np.ndarray, K: np.ndarray, omega, rng: np.random.Generator) -> AugResult:
        c = self.cfg
        maps, params = [], {}
        out = img
        m = c["motion"]
        if (m["blur"]["enabled"] or m["rolling_shutter"]["enabled"]) and rng.uniform() < m["probability"]:
            exp_s = float(rng.uniform(*m["blur"]["exposure_ms"])) / 1000 if m["blur"]["enabled"] else 0.0
            ro_s = float(m["rolling_shutter"]["readout_ms"]) / 1000 if m["rolling_shutter"]["enabled"] else 0.0
            r = motion(out, K, omega, exp_s, ro_s, m["rolling_shutter"]["readout_from"], int(m["blur"]["n_samples"]))
            out, params["motion"] = r.image, r.params
            maps.append(r.map_points)
        p = c["photometric"]
        if p["enabled"] and rng.uniform() < p["probability"]:
            r = photometric(out, float(rng.uniform(*p["brightness"])), float(rng.uniform(*p["contrast"])),
                            (float(rng.uniform(*p["rb_gain"])), float(rng.uniform(*p["rb_gain"]))))
            out, params["photometric"] = r.image, r.params
        j = c["jpeg"]
        if j["enabled"] and rng.uniform() < j["probability"]:
            r = jpeg(out, int(rng.integers(j["quality"][0], j["quality"][1] + 1)), j["chroma"][int(rng.integers(len(j["chroma"])))])
            out, params["jpeg"] = r.image, r.params

        def map_points(uv):
            for f in maps:
                uv = f(uv)
            return np.asarray(uv, dtype=np.float64)

        return AugResult(out, map_points, params)


# -- self-test helper (tests/test_augment.py, scripts/augment_demo.py) ------------------------------
def checkerboard(h: int, w: int, sq: int) -> tuple[np.ndarray, np.ndarray]:
    """A black / white checkerboard (uint8 RGB) and its inner corners (x, y) in pixel-centre coordinates."""
    v, u = np.mgrid[0:h, 0:w]
    img = (((u // sq) + (v // sq)) % 2 * 255).astype(np.uint8)[..., None].repeat(3, -1)
    xs = np.arange(sq, w - sq + 1, sq) - 0.5
    ys = np.arange(sq, h - sq + 1, sq) - 0.5
    return img, np.array([(x, y) for y in ys for x in xs], dtype=np.float64)


def checker_corner_errors(K, omega, exposure_s: float, readout_s: float, readout_from: str = "upright_right",
                          h: int = 640, w: int = 360, sq: int = 40, n_samples: int = 31, margin_px: int = 24):
    """Augment a checkerboard with `motion`, find every inner corner in the result with sub-pixel
    refinement started from its ORIGINAL position, compare with map_points. Returns (errors px,
    shifts px, result) for corners whose prediction stays margin_px inside the image."""
    import cv2 as _cv

    img, corners = checkerboard(h, w, sq)
    r = motion(img, K, omega, exposure_s, readout_s, readout_from, n_samples)
    pred = r.map_points(corners)
    keep = (pred[:, 0] > margin_px) & (pred[:, 0] < w - 1 - margin_px) & (pred[:, 1] > margin_px) & (pred[:, 1] < h - 1 - margin_px)
    g = _cv.cvtColor(r.image, _cv.COLOR_RGB2GRAY).astype(np.float32)
    found = _cv.cornerSubPix(g, corners[keep].astype(np.float32).reshape(-1, 1, 2).copy(), (sq // 3, sq // 3), (-1, -1),
                             (_cv.TERM_CRITERIA_EPS + _cv.TERM_CRITERIA_MAX_ITER, 100, 1e-4)).reshape(-1, 2)
    err = np.linalg.norm(found - pred[keep], axis=1)
    shift = np.linalg.norm(pred[keep] - corners[keep], axis=1)
    return err, shift, r
