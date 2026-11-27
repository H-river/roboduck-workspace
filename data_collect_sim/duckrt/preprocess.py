"""Shared head-camera preprocessing: raw frame -> VLA model input, and pixel coordinates between
the four image frames. Used by the sim renderer, the label projection and the real-robot side;
every number comes from configs/camera_real.yaml.

Image frames (names fixed; [width x height]):
  raw      1280 x 720   real frame as streamed: distorted, lying on its side
  undist   1280 x 720   undistorted pinhole image, same K as raw, zero distortion
  upright   720 x 1280  undist rotated 90 deg clockwise: u' = H - 1 - v, v' = u (H = 720)
  model     224 x 224   rows crop_r0 .. crop_r0 + crop_size of upright, all columns, area-resized

Pixel convention: OpenCV (integer coordinates at pixel centres; pixel (0, 0) covers
[-0.5, 0.5]^2). Resizing by s maps x -> (x + 0.5) s - 0.5.

Camera frames (OpenCV, x right / y down / z forward) of the raw and upright images share the
optical axis; x_upright = -y_raw, y_upright = x_raw (R_UPRIGHT_FROM_RAW). The simulator renders
the upright image directly (pinhole, no distortion) at any scale of 720 x 1280 (K scaled), and
upright_to_model() accepts that scale. K_model is exact (crop + resize of a pinhole image).

API: images  raw_to_model(img), upright_to_model(img), raw_to_upright(img);
     points  <a>_to_<b>_px(uv) for every adjacent pair (both directions) plus model <-> raw;
     K_raw / K_undist / K_upright / K_upright_at(width) / K_model; pixel_to_patch / patch_to_pixel;
     valid_model_mask(). Module-level raw_to_model(img) / upright_to_model(img) use camera_real.yaml.

raw_to_model(img): one precomputed remap (undistort + rotate + crop, bilinear) to the 720 x 720
crop, then cv2.INTER_AREA to 224 -- the same final resize as upright_to_model(). (cv2.remap has no
area interpolation, so the resize cannot be folded into the map.)
"""

from __future__ import annotations

from functools import cached_property

import cv2
import numpy as np

from duckrt.config import CONFIG_DIR, load_yaml

R_UPRIGHT_FROM_RAW = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


def K_matrix(fx, fy, cx, cy) -> np.ndarray:
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])


def scale_K(K: np.ndarray, s: float) -> np.ndarray:
    """K of the same image resized by s (pixel-centre convention)."""
    return K_matrix(K[0, 0] * s, K[1, 1] * s, (K[0, 2] + 0.5) * s - 0.5, (K[1, 2] + 0.5) * s - 0.5)


class Preprocess:
    def __init__(self, cfg: dict | None = None):
        cfg = cfg or load_yaml(CONFIG_DIR / "camera_real.yaml")
        self.cfg = cfg
        r = cfg["raw"]
        self.raw_w, self.raw_h = (int(v) for v in r["size"])
        k = r["K"]
        self.K_raw = K_matrix(k["fx"], k["fy"], k["cx"], k["cy"])
        self.dist = np.asarray(r["distortion"]["coeffs"], dtype=np.float64)
        if r["distortion"]["model"] != "opencv_brown_conrady" or self.dist.shape != (5,):
            raise ValueError("camera_real.yaml: expected opencv_brown_conrady [k1, k2, p1, p2, k3]")
        if cfg["upright"]["rotation"] != "cw90":
            raise ValueError("only the cw90 upright rotation is implemented")
        m = cfg["model"]
        self.model_size = int(m["size"])
        self.r0 = int(m["crop_r0"])
        self.crop = int(m["crop_size"])
        self.grid = int(m["patch_grid"])
        self.patch = int(m["patch_size"])
        if self.grid * self.patch != self.model_size:
            raise ValueError("patch_grid x patch_size != model size")
        self.up_w, self.up_h = self.raw_h, self.raw_w            # 720 x 1280
        if self.crop != self.up_w or not 0 <= self.r0 <= self.up_h - self.crop:
            raise ValueError("crop must span the full upright width and stay inside the image")
        self.s = self.model_size / self.crop                       # 224 / 720
        self.valid_margin = float(m.get("valid_margin_px", 0.0))

    # -- intrinsics ------------------------------------------------------------------------
    @property
    def K_undist(self) -> np.ndarray:
        return self.K_raw.copy()

    @cached_property
    def K_upright(self) -> np.ndarray:
        fx, fy, cx, cy = self.K_raw[0, 0], self.K_raw[1, 1], self.K_raw[0, 2], self.K_raw[1, 2]
        return K_matrix(fy, fx, self.raw_h - 1 - cy, cx)

    @cached_property
    def K_crop(self) -> np.ndarray:
        K = self.K_upright.copy()
        K[1, 2] -= self.r0
        return K

    @cached_property
    def K_model(self) -> np.ndarray:
        return scale_K(self.K_crop, self.s)

    def model_K_from_upright(self, K_upright_render: np.ndarray, width: int) -> np.ndarray:
        """K of the model image produced by upright_to_model() from an upright image of `width`
        pixels whose K is K_upright_render (e.g. a perturbed sim camera)."""
        K = scale_K(np.asarray(K_upright_render, dtype=np.float64), self.up_w / width)
        K[1, 2] -= self.r0
        return scale_K(K, self.s)

    def K_upright_at(self, width: int) -> np.ndarray:
        """K of an upright image rendered at `width` x (width * 1280 / 720)."""
        return scale_K(self.K_upright, width / self.up_w)

    # -- crop rule (scripts/choose_crop.py) -----------------------------------------------------
    @property
    def max_r0(self) -> int:
        return self.up_h - self.crop

    def r0_for_pitch(self, standing_pitch_down_deg: float, horizon_margin_deg: float) -> int:
        """Crop rule: with the camera pitched down by standing_pitch_down_deg, put the crop's top
        edge horizon_margin_deg above the horizon, i.e. at elevation e = pitch + margin above the
        optical axis: row cy_up - fy_up tan(e), rounded and clamped to [0, max_r0]."""
        e = np.radians(standing_pitch_down_deg + horizon_margin_deg)
        r0 = int(round(self.K_upright[1, 2] - self.K_upright[1, 1] * np.tan(e)))
        return int(min(max(r0, 0), self.max_r0))

    def K_model_for_r0(self, r0: int) -> np.ndarray:
        """K_model if the crop started at row r0 instead of the configured one."""
        K = self.K_upright.copy()
        K[1, 2] -= r0
        return scale_K(K, self.s)

    # -- point transforms (arrays (..., 2), float) -------------------------------------------
    def model_to_upright_px(self, uv) -> np.ndarray:
        uv = np.asarray(uv, dtype=np.float64)
        out = (uv + 0.5) / self.s - 0.5
        out[..., 1] += self.r0
        return out

    def upright_to_model_px(self, uv) -> np.ndarray:
        uv = np.asarray(uv, dtype=np.float64).copy()
        uv[..., 1] -= self.r0
        return (uv + 0.5) * self.s - 0.5

    def upright_to_undist_px(self, uv) -> np.ndarray:
        uv = np.asarray(uv, dtype=np.float64)
        return np.stack([uv[..., 1], self.raw_h - 1 - uv[..., 0]], axis=-1)

    def undist_to_upright_px(self, uv) -> np.ndarray:
        uv = np.asarray(uv, dtype=np.float64)
        return np.stack([self.raw_h - 1 - uv[..., 1], uv[..., 0]], axis=-1)

    def _distort_normalised(self, x, y):
        k1, k2, p1, p2, k3 = self.dist
        r2 = x * x + y * y
        rad = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
        xd = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        yd = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        return xd, yd

    def undist_to_raw_px(self, uv) -> np.ndarray:
        """Add the lens distortion (OpenCV model, same as cv2.projectPoints)."""
        uv = np.asarray(uv, dtype=np.float64)
        K = self.K_raw
        x = (uv[..., 0] - K[0, 2]) / K[0, 0]
        y = (uv[..., 1] - K[1, 2]) / K[1, 1]
        xd, yd = self._distort_normalised(x, y)
        return np.stack([xd * K[0, 0] + K[0, 2], yd * K[1, 1] + K[1, 2]], axis=-1)

    def raw_to_undist_px(self, uv) -> np.ndarray:
        """Remove the lens distortion: OpenCV's fixed-point iteration (cv2.undistortPoints
        algorithm, 50 iterations) followed by Newton refinement on the 2-D distortion map. Only
        meaningful inside the invertible region (valid_model_mask)."""
        uv = np.asarray(uv, dtype=np.float64)
        shp = uv.shape
        K = self.K_raw
        k1, k2, p1, p2, k3 = self.dist
        xd = (uv.reshape(-1, 2)[:, 0] - K[0, 2]) / K[0, 0]
        yd = (uv.reshape(-1, 2)[:, 1] - K[1, 2]) / K[1, 1]
        x, y = xd.copy(), yd.copy()
        for _ in range(50):
            r2 = x * x + y * y
            icdist = 1.0 / (1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2)
            dx = 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
            dy = p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
            x, y = (xd - dx) * icdist, (yd - dy) * icdist
        for _ in range(4):  # Newton on the 2-D distortion map
            fx_, fy_ = self._distort_normalised(x, y)
            ex, ey = fx_ - xd, fy_ - yd
            h = 1e-7
            ax, ay = self._distort_normalised(x + h, y)
            bx, by = self._distort_normalised(x, y + h)
            j11, j21, j12, j22 = (ax - fx_) / h, (ay - fy_) / h, (bx - fx_) / h, (by - fy_) / h
            det = j11 * j22 - j12 * j21
            det = np.where(np.abs(det) < 1e-12, 1e-12, det)
            x = x - (j22 * ex - j12 * ey) / det
            y = y - (-j21 * ex + j11 * ey) / det
        out = np.stack([x * K[0, 0] + K[0, 2], y * K[1, 1] + K[1, 2]], axis=-1)
        return out.reshape(shp)

    def model_to_raw_px(self, uv) -> np.ndarray:
        return self.undist_to_raw_px(self.upright_to_undist_px(self.model_to_upright_px(uv)))

    def raw_to_model_px(self, uv) -> np.ndarray:
        return self.upright_to_model_px(self.undist_to_upright_px(self.raw_to_undist_px(uv)))

    # -- distortion validity -----------------------------------------------------------------
    @cached_property
    def radius_limit(self) -> tuple[float, float]:
        """(undistorted r*, distorted r_d*) where the radial polynomial stops increasing."""
        k1, k2, _, _, k3 = self.dist
        r = np.linspace(0.0, 4.0, 400001)
        rd = r * (1 + k1 * r**2 + k2 * r**4 + k3 * r**6)
        dec = np.nonzero(np.diff(rd) <= 0)[0]
        i = int(dec[0]) if len(dec) else len(r) - 1
        return float(r[i]), float(rd[i])

    def undist_radius(self, uv_undist) -> np.ndarray:
        uv = np.asarray(uv_undist, dtype=np.float64)
        K = self.K_raw
        return np.hypot((uv[..., 0] - K[0, 2]) / K[0, 0], (uv[..., 1] - K[1, 2]) / K[1, 1])

    def valid_model_mask(self) -> np.ndarray:
        """(224, 224) bool: the model pixel's raw preimage lies inside the raw frame and the
        distortion is invertible there (undistorted radius below the monotonic limit)."""
        n = self.model_size
        v, u = np.mgrid[0:n, 0:n].astype(np.float64)
        uv = np.stack([u, v], axis=-1)
        und = self.upright_to_undist_px(self.model_to_upright_px(uv))
        raw = self.undist_to_raw_px(und)
        m = self.valid_margin
        inside = ((raw[..., 0] >= -0.5 + m) & (raw[..., 0] <= self.raw_w - 0.5 - m)
                  & (raw[..., 1] >= -0.5 + m) & (raw[..., 1] <= self.raw_h - 0.5 - m))
        return inside & (self.undist_radius(und) < self.radius_limit[0])

    # -- images -------------------------------------------------------------------------------
    @cached_property
    def _raw_to_crop_maps(self) -> tuple[np.ndarray, np.ndarray]:
        v, u = np.mgrid[0:self.crop, 0:self.crop].astype(np.float64)
        up = np.stack([u, v + self.r0], axis=-1)
        raw = self.undist_to_raw_px(self.upright_to_undist_px(up))
        return raw[..., 0].astype(np.float32), raw[..., 1].astype(np.float32)

    def raw_to_model(self, img: np.ndarray) -> np.ndarray:
        if img.shape[:2] != (self.raw_h, self.raw_w):
            raise ValueError(f"raw frame must be {self.raw_h} x {self.raw_w}, got {img.shape[:2]}")
        mx, my = self._raw_to_crop_maps
        crop = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return cv2.resize(crop, (self.model_size, self.model_size), interpolation=cv2.INTER_AREA)

    def upright_crop(self, img: np.ndarray) -> np.ndarray:
        """Crop rows r0 .. r0 + crop of an upright image at any scale of 720 x 1280."""
        h, w = img.shape[:2]
        sc = w / self.up_w
        r0, r1 = self.r0 * sc, (self.r0 + self.crop) * sc
        if abs(h - self.up_h * sc) > 1e-6 or abs(r0 - round(r0)) > 1e-6 or abs(r1 - round(r1)) > 1e-6:
            raise ValueError(f"upright image {w} x {h} is not an integer-crop scale of {self.up_w} x {self.up_h}")
        return img[int(round(r0)):int(round(r1))]

    def upright_to_model(self, img: np.ndarray) -> np.ndarray:
        return cv2.resize(self.upright_crop(img), (self.model_size, self.model_size), interpolation=cv2.INTER_AREA)

    def raw_to_upright(self, img: np.ndarray) -> np.ndarray:
        """Full undistorted upright image (for viewing / labelling tools)."""
        v, u = np.mgrid[0:self.up_h, 0:self.up_w].astype(np.float64)
        raw = self.undist_to_raw_px(self.upright_to_undist_px(np.stack([u, v], axis=-1)))
        return cv2.remap(img, raw[..., 0].astype(np.float32), raw[..., 1].astype(np.float32), cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    # -- patches ------------------------------------------------------------------------------
    def pixel_to_patch(self, uv) -> tuple[np.ndarray, np.ndarray]:
        """model pixel -> (patch index 0..255 row-major, offset in [0, 1)^2 inside the patch)."""
        uv = np.asarray(uv, dtype=np.float64)
        g = (uv + 0.5) / self.patch
        cell = np.clip(np.floor(g), 0, self.grid - 1)
        idx = (cell[..., 1] * self.grid + cell[..., 0]).astype(np.int64)
        return idx, g - cell

    def patch_to_pixel(self, idx, offset) -> np.ndarray:
        idx = np.asarray(idx)
        offset = np.asarray(offset, dtype=np.float64)
        cell = np.stack([idx % self.grid, idx // self.grid], axis=-1).astype(np.float64)
        return (cell + offset) * self.patch - 0.5

    # -- summary ------------------------------------------------------------------------------
    def summary(self) -> dict:
        mask = self.valid_model_mask()
        return {"K_raw": self.K_raw.round(4).tolist(), "K_upright": self.K_upright.round(4).tolist(),
                "K_model": self.K_model.round(4).tolist(), "dist": self.dist.tolist(),
                "radius_limit_undist_dist": [round(v, 4) for v in self.radius_limit],
                "valid_coverage": float(mask.mean()), "crop_r0": self.r0}


_DEFAULT: Preprocess | None = None


def default() -> Preprocess:
    """Preprocess built from configs/camera_real.yaml (cached)."""
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = Preprocess()
    return _DEFAULT


def raw_to_model(img: np.ndarray) -> np.ndarray:
    return default().raw_to_model(img)


def upright_to_model(img: np.ndarray) -> np.ndarray:
    return default().upright_to_model(img)
