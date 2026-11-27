"""duckrt.augment: identity at zero angular velocity; the point map follows the image (blob centroids)."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from duckrt.augment import Augmenter, jpeg, motion, motion_reference, photometric
from duckrt.config import CONFIG_DIR, load_yaml
from duckrt.preprocess import Preprocess

CFG = load_yaml(CONFIG_DIR / "augment.yaml")
W, H = 360, 640


@pytest.fixture(scope="module")
def K():
    return Preprocess().K_upright_at(W)


def blobs(pts, sigma=2.0):
    v, u = np.mgrid[0:H, 0:W].astype(np.float64)
    img = np.zeros((H, W))
    for x, y in pts:
        img += np.exp(-((u - x) ** 2 + (v - y) ** 2) / (2 * sigma ** 2))
    return np.clip(img * 255, 0, 255).astype(np.uint8)[..., None].repeat(3, -1)


def centroid(img, near, r=14):
    g = img[..., 0].astype(np.float64)
    x0, y0 = int(round(near[0])), int(round(near[1]))
    win = g[max(0, y0 - r):y0 + r + 1, max(0, x0 - r):x0 + r + 1]
    v, u = np.mgrid[max(0, y0 - r):y0 + r + 1, max(0, x0 - r):x0 + r + 1]
    return np.array([(u * win).sum() / win.sum(), (v * win).sum() / win.sum()])


def test_zero_rate_is_identity(K):
    img = blobs([(100, 200), (250, 500)])
    r = motion(img, K, np.zeros(3), 0.0114, 0.0206)
    assert np.array_equal(r.image, img)
    uv = np.array([[10.0, 20.0], [300.0, 600.0]])
    assert np.allclose(r.map_points(uv), uv)
    r = motion(img, K, np.array([1.0, 0.5, 2.0]), 0.0, 0.0)
    assert np.array_equal(r.image, img)


@pytest.mark.parametrize("omega", CFG["selftest"]["omegas_rad_s"][1:])
@pytest.mark.parametrize("exp_ms", CFG["selftest"]["exposures_ms"])
def test_point_map_follows_image(K, omega, exp_ms):
    pts = [(60, 120), (180, 320), (300, 520), (90, 560), (280, 100)]
    img = blobs(pts)
    r = motion(img, K, np.array(omega, float), exp_ms / 1000, CFG["motion"]["rolling_shutter"]["readout_ms"] / 1000,
               CFG["motion"]["rolling_shutter"]["readout_from"], n_samples=31)
    pred = r.map_points(np.array(pts, float))
    for p in pred:
        assert np.linalg.norm(centroid(r.image, p) - p) < CFG["selftest"]["tolerance_px"]
    # and it actually moved (rolling shutter alone shifts by ~omega x readout x f)
    assert np.abs(pred - np.array(pts)).max() > 1.0


def test_other_augs_and_pipeline(K):
    img = (np.random.default_rng(0).uniform(0, 255, (H, W, 3))).astype(np.uint8)
    assert jpeg(img, 50).image.shape == img.shape
    assert photometric(img, 1.0, 1.0, (1.0, 1.0)).image.shape == img.shape
    a = Augmenter(CFG)
    r1 = a(img, K, np.array([0.5, 0.0, 1.0]), np.random.default_rng(3))
    r2 = a(img, K, np.array([0.5, 0.0, 1.0]), np.random.default_rng(3))
    assert np.array_equal(r1.image, r2.image) and r1.params == r2.params      # seeded = reproducible


@pytest.mark.parametrize("omega", [[1.0, 0.0, 0.0], [0.0, 1.5, 0.0], [0.0, 0.0, 2.0], [1.2, -0.8, 1.5]])
def test_checkerboard_corners_follow_map(K, omega):
    from duckrt.augment import checker_corner_errors

    rs = CFG["motion"]["rolling_shutter"]
    for exp_ms in (0.0, 11.4):
        err, shift, _ = checker_corner_errors(K, np.array(omega), exp_ms / 1000, rs["readout_ms"] / 1000, rs["readout_from"], h=H, w=W)
        assert len(err) > 20 and err.max() < CFG["selftest"]["tolerance_px"], (exp_ms, err.max())
        assert shift.max() > 1.0


def test_fast_motion_matches_reference(K):
    rng = np.random.default_rng(3)
    for _ in range(8):
        img = cv2.GaussianBlur(rng.uniform(0, 255, (120, 160, 3)).astype(np.uint8), (0, 0), 2)
        om, e = rng.normal(0, 1.2, 3), float(rng.uniform(0.002, 0.0229))
        a = motion(img, K, om, e, 0.0206, "upright_right")
        b = motion_reference(img, K, om, e, 0.0206, "upright_right")
        assert np.abs(a.image.astype(int) - b.image.astype(int)).max() <= 1 and a.params == b.params
        uv = rng.uniform(0, 119, (4, 2))
        assert np.allclose(a.map_points(uv), b.map_points(uv))
