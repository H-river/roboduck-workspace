"""Format contract (duckrt/vla_io.py): encode / decode round trip, ground round trip, soft labels, vocabulary."""

from __future__ import annotations

import math

import numpy as np
import pytest

from duckrt import vla_io as io
from duckrt.camera import ground_to_pixel, pixel_to_ground
from duckrt.preprocess import Preprocess


def test_roundtrip_random_and_boundaries():
    rng = np.random.default_rng(0)
    u = rng.uniform(-0.5, 223.5 - 1e-6, 20000)
    v = rng.uniform(-0.5, 223.5 - 1e-6, 20000)
    idx, off = io.encode_point(u, v)
    assert idx.min() >= 0 and idx.max() <= 255
    assert (off >= 0).all() and (off < 1).all()
    uu, vv = io.decode_point(idx, off)
    assert np.abs(uu - u).max() < 1e-3 and np.abs(vv - v).max() < 1e-3
    for b in (-0.5, 0.0, 13.0, 13.4999, 13.5, 13.5001, 111.5, 223.0, 223.49, 223.4999):
        for w in (-0.5, 13.5, 223.49):
            k, o = io.encode_point(b, w)
            bu, bw = io.decode_point(k, o)
            assert abs(bu - b) < 1e-3 and abs(bw - w) < 1e-3, (b, w)
            assert 0 <= o[0] < 1 and 0 <= o[1] < 1
    # patch boundaries: u = 13.5 is the first pixel edge of column 1
    assert io.encode_point(13.4999, 0.0)[0] == 0 and io.encode_point(13.5, 0.0)[0] == 1
    assert io.encode_point(0.0, 13.5)[0] == 16
    with pytest.raises(ValueError):
        io.encode_point(223.5, 0.0)


def test_ground_roundtrip_through_preprocess():
    """label point -> encode -> decode -> (model -> upright pixel, upright K) -> ground: < 5 mm on flat ground."""
    pp = Preprocess()
    K_m = pp.K_model
    rng = np.random.default_rng(1)
    worst = 0.0
    for _ in range(200):
        pitch = math.radians(rng.uniform(3, 25))
        h = rng.uniform(0.20, 0.26)
        # camera looking along world +x, pitched down; OpenCV axes (x right, y down, z forward)
        z = np.array([math.cos(pitch), 0.0, -math.sin(pitch)])
        x = np.array([0.0, -1.0, 0.0])
        y = np.cross(z, x)
        T = np.eye(4)
        T[:3, :3] = np.column_stack([x, y, z])
        T[:3, 3] = [0.0, 0.0, h]
        p = np.array([rng.uniform(0.3, 2.5), rng.uniform(-0.6, 0.6), 0.0])
        uv = ground_to_pixel(p, K_m, T, 224, 224)
        if uv is None or not io.point_valid("go_to", uv, pp.valid_model_mask()):
            continue
        sid, uv2 = io.roundtrip("go_to", uv, pp.valid_model_mask())
        up = pp.model_to_upright_px(np.array(uv2))
        q = pixel_to_ground(up[0], up[1], pp.K_upright, T)
        worst = max(worst, float(np.linalg.norm(q[:2] - p[:2])))
    assert worst < 0.005, worst


def test_soft_target_and_decode():
    t = io.soft_position_target(np.array([0, 17, 255]))
    assert t.shape == (3, 256)
    assert np.allclose(t.sum(1), 1.0)
    assert t[1].argmax() == 17
    logits = np.log(io.soft_position_target(40) + 1e-12)
    off = np.full((256, 2), 0.25)
    m = io.skill_mask(kick=False)
    d = io.decode_outputs(logits, off, np.arange(8.0), m)
    assert d["patch_index"] == 40 and d["skill"] in ("go_to", "turn_right", "stand")
    assert not m[io.skill_id("approach_kick_left")] and m[io.skill_id("turn_right")] and not m[io.skill_id("turn_left")]


def test_vocab_and_labels():
    v = io.instruction_vocab()
    assert len(v) == len(set(v)) > 20
    assert "walk to the red flag" in v and "walk over the ramp" in v and "wait here" in v
    f = io.label_fields("turn_right", None)
    assert f["patch_index"] == -1 and not f["point_valid"]
    f = io.label_fields("go_to", (100.2, 150.7))
    assert f["point_valid"] and io.decode_point(f["patch_index"], f["patch_offset"]) == pytest.approx((100.2, 150.7))
