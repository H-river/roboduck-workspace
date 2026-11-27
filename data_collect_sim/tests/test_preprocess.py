"""duckrt.preprocess: K values, round trips (< 0.01 px), OpenCV agreement, synthetic checkerboard."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from duckrt.preprocess import Preprocess

RT_TOL = 0.01   # px, required round-trip accuracy


@pytest.fixture(scope="module")
def pp():
    return Preprocess()


def grid(n, lo, hi_u, hi_v):
    u, v = np.meshgrid(np.linspace(lo, hi_u, n), np.linspace(lo, hi_v, n))
    return np.stack([u.ravel(), v.ravel()], -1)


def test_model_K_reference(pp):
    """K_model from the configured crop: fx, fy, cx do not depend on r0 (~216.3, 215.5, 85.4 with
    the current intrinsics); cy_model = (cy_up - r0 + 0.5) * 224 / 720 - 0.5."""
    K = pp.K_model
    s = pp.model_size / pp.crop
    cy = (pp.K_upright[1, 2] - pp.r0 + 0.5) * s - 0.5
    assert np.allclose([K[0, 0], K[1, 1], K[0, 2]], [216.3, 215.5, 85.4], atol=0.06)
    assert K[1, 2] == pytest.approx(cy, abs=1e-9)
    assert np.allclose(pp.K_model_for_r0(pp.r0), K)


def test_crop_rule(pp):
    """r0 = round(cy_up - fy_up tan(pitch + margin)), clamped to [0, 560]; the configured r0 is
    the rule's value for the recorded standing pitch (configs/camera_real.yaml crop_r0_source)."""
    src = pp.cfg["model"].get("crop_r0_source")
    if src:
        assert pp.r0_for_pitch(src["standing_pitch_down_deg"], src["horizon_margin_deg"]) == pp.r0
    assert pp.r0_for_pitch(0.0, 0.0) == min(round(pp.K_upright[1, 2]), pp.max_r0)
    assert pp.r0_for_pitch(10.0, 5.0) == round(pp.K_upright[1, 2] - pp.K_upright[1, 1] * np.tan(np.radians(15.0)))
    assert pp.r0_for_pitch(-30.0, 0.0) == pp.max_r0 and pp.r0_for_pitch(60.0, 10.0) == 0


def test_upright_K_and_rotation(pp):
    K = pp.K_upright
    assert np.isclose(K[0, 0], pp.K_raw[1, 1]) and np.isclose(K[1, 1], pp.K_raw[0, 0])
    assert np.isclose(K[0, 2], pp.raw_h - 1 - pp.K_raw[1, 2]) and np.isclose(K[1, 2], pp.K_raw[0, 2])
    # raw right edge -> upright bottom edge (clockwise)
    assert np.allclose(pp.undist_to_upright_px([[pp.raw_w - 1, 0.0]]), [[pp.raw_h - 1, pp.raw_w - 1]])


def test_round_trips(pp):
    m = grid(41, -0.5, pp.model_size - 0.5, pp.model_size - 0.5)
    assert np.abs(pp.upright_to_model_px(pp.model_to_upright_px(m)) - m).max() < RT_TOL
    up = grid(41, 0, pp.up_w - 1, pp.up_h - 1)
    assert np.abs(pp.undist_to_upright_px(pp.upright_to_undist_px(up)) - up).max() < RT_TOL
    und = pp.upright_to_undist_px(up)
    ok = pp.undist_radius(und) < pp.radius_limit[0] * 0.98
    raw = pp.undist_to_raw_px(und[ok])
    assert np.abs(pp.raw_to_undist_px(raw) - und[ok]).max() < RT_TOL
    # model <-> raw over the valid region
    mask = pp.valid_model_mask()
    v, u = np.nonzero(mask)
    mm = np.stack([u, v], -1).astype(float)
    assert np.abs(pp.raw_to_model_px(pp.model_to_raw_px(mm)) - mm).max() < RT_TOL
    # raw -> model -> raw on raw pixels whose undistortion is valid
    r = grid(33, 0, pp.raw_w - 1, pp.raw_h - 1)
    back = pp.raw_to_undist_px(r)
    good = (np.abs(pp.undist_to_raw_px(back) - r).max(-1) < 1e-6) & (pp.undist_radius(back) < pp.radius_limit[0])
    assert good.mean() > 0.9
    assert np.abs(pp.model_to_raw_px(pp.raw_to_model_px(r[good])) - r[good]).max() < RT_TOL


def test_distortion_matches_opencv(pp):
    und = grid(15, 100, 1180, 620)
    K = pp.K_raw
    pts = np.stack([(und[:, 0] - K[0, 2]) / K[0, 0], (und[:, 1] - K[1, 2]) / K[1, 1], np.ones(len(und))], -1)
    cv, _ = cv2.projectPoints(pts, np.zeros(3), np.zeros(3), K, pp.dist)
    assert np.abs(cv.reshape(-1, 2) - pp.undist_to_raw_px(und)).max() < 1e-6


def test_patches(pp):
    uv = np.array([[-0.5, -0.5], [13.4, 0.0], [13.5, 13.5], [223.4, 223.4], [100.25, 37.9]])
    idx, off = pp.pixel_to_patch(uv)
    assert idx.tolist()[:4] == [0, 0, 17, 255]
    assert ((off >= 0) & (off < 1)).all()
    assert np.abs(pp.patch_to_pixel(idx, off) - uv).max() < 1e-9


def test_valid_mask_and_limit(pp):
    r_u, r_d = pp.radius_limit
    assert 1.0 < r_d < 1.15 and r_u > r_d        # "not invertible beyond ~1.07" (task B)
    mask = pp.valid_model_mask()
    assert 0.5 < mask.mean() <= 1.0


def _checker_upright(pp, uv_up, sq=48.0, soft=1.5):
    """Analytic smooth checkerboard in upright pixel coordinates (no aliasing)."""
    a = np.tanh(np.sin(np.pi * uv_up[..., 0] / sq) * sq / (np.pi * soft))
    b = np.tanh(np.sin(np.pi * uv_up[..., 1] / sq) * sq / (np.pi * soft))
    return (127.5 + 127.5 * a * b).astype(np.float32)


def test_raw_to_model_image_matches_point_transform(pp):
    """Synthetic raw frame (a checkerboard defined in upright coordinates, distorted and rotated
    into raw), run through raw_to_model(); the corners found in the model image must sit where the
    point transform puts them."""
    sq = 48.0
    v, u = np.mgrid[0:pp.raw_h, 0:pp.raw_w].astype(np.float64)
    und = pp.raw_to_undist_px(np.stack([u, v], -1))
    raw_img = _checker_upright(pp, pp.undist_to_upright_px(und), sq)
    model = pp.raw_to_model(raw_img)
    assert model.shape == (pp.model_size, pp.model_size)
    # corners of the checkerboard in upright coordinates -> predicted model positions
    # the pattern's corners are at absolute multiples of sq (upright coordinates), whatever the crop
    v0 = math.ceil((pp.r0 + 1) / sq) * sq
    cu, cv_ = np.meshgrid(np.arange(sq, pp.up_w - 1, sq), np.arange(v0, pp.r0 + pp.crop - 1, sq))
    pred = pp.upright_to_model_px(np.stack([cu.ravel(), cv_.ravel()], -1))
    inner = (pred[:, 0] > 6) & (pred[:, 0] < pp.model_size - 7) & (pred[:, 1] > 6) & (pred[:, 1] < pp.model_size - 7)
    mask = pp.valid_model_mask()
    keep = inner & mask[np.round(pred[:, 1]).astype(int), np.round(pred[:, 0]).astype(int)]
    p0 = pred[keep].astype(np.float32).reshape(-1, 1, 2)
    found = cv2.cornerSubPix(model, p0.copy(), (4, 4), (-1, -1),
                             (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-4)).reshape(-1, 2)
    err = np.linalg.norm(found - pred[keep], axis=1)
    assert len(err) > 30
    assert np.median(err) < 0.1 and err.max() < 0.35, (np.median(err), err.max())


def test_upright_to_model_scale_invariant(pp):
    """A 360 x 640 sim render and the full-res upright image give the same model image (up to
    resampling) and the same K_model."""
    v, u = np.mgrid[0:pp.up_h, 0:pp.up_w].astype(np.float64)
    full = _checker_upright(pp, np.stack([u, v], -1))
    half = cv2.resize(full, (pp.up_w // 2, pp.up_h // 2), interpolation=cv2.INTER_AREA)
    a, b = pp.upright_to_model(full), pp.upright_to_model(half)
    assert np.abs(a.astype(float) - b.astype(float)).mean() < 2.0
    with pytest.raises(ValueError):
        pp.upright_to_model(np.zeros((641, 360), np.float32))
