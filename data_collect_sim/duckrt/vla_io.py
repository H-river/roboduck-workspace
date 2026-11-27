"""VLA format contract (configs/vla_io.yaml): the ONLY place where labels / model outputs are encoded and decoded.

    from duckrt import vla_io as io
    idx, off = io.encode_point(u, v)                  # patch_index 0..255, offset (dx, dy) in [0, 1)
    u, v = io.decode_point(idx, off)                  # exact inverse (float64)
    t = io.soft_position_target(idx)                  # (256,) Gaussian soft label (sigma in patches), sums to 1
    m = io.skill_mask(kick=True)                      # (8,) bool: classes with data
    d = io.decode_outputs(pos_logits, offsets, skill_logits, m)   # model output -> point, skill, p_point, p_skill
    io.instruction_vocab(); io.instruction_id(text)   # fixed sub-instruction vocabulary
    io.contract_info()                                # {"version", "sha256", ...} for dataset / checkpoint metadata

Conventions: (u, v) are model-image (224 x 224) pixels with pixel centres at integer coordinates, so the image spans
[-0.5, 223.5). row = floor((v + 0.5) / 14), col = floor((u + 0.5) / 14), index = row * 16 + col,
dx = ((u + 0.5) mod 14) / 14 (dy likewise); decoding: u = (col + dx) * 14 - 0.5.
"""

from __future__ import annotations

import hashlib
import math
from functools import lru_cache

import numpy as np

from duckrt.config import CONFIG_DIR, load_yaml

CONTRACT_PATH = CONFIG_DIR / "vla_io.yaml"


@lru_cache(maxsize=1)
def contract() -> dict:
    return load_yaml(CONTRACT_PATH)


def contract_info() -> dict:
    c = contract()
    return {"version": int(c["version"]), "sha256": hashlib.sha256(CONTRACT_PATH.read_bytes()).hexdigest(),
            "path": "data_collect_sim/configs/vla_io.yaml"}


def _geom():
    im = contract()["image"]
    return int(im["size"]), int(im["patch"]), int(im["grid"])


# -- point <-> (patch_index, offset) --------------------------------------------------------------------
def encode_point(u, v):
    """(u, v) (scalars or arrays) -> (patch_index int, offset float (..., 2)). Points must lie in [-0.5, size - 0.5)."""
    size, P, G = _geom()
    u = np.asarray(u, np.float64)
    v = np.asarray(v, np.float64)
    if np.any(u < -0.5) or np.any(v < -0.5) or np.any(u >= size - 0.5) or np.any(v >= size - 0.5):
        raise ValueError("point outside the model image")
    uu, vv = u + 0.5, v + 0.5
    col = np.minimum(np.floor(uu / P).astype(np.int64), G - 1)
    row = np.minimum(np.floor(vv / P).astype(np.int64), G - 1)
    dx = (uu - col * P) / P
    dy = (vv - row * P) / P
    idx = row * G + col
    off = np.stack([dx, dy], axis=-1)
    if idx.ndim == 0:
        return int(idx), off
    return idx, off


def decode_point(patch_index, offset):
    """Inverse of encode_point."""
    _, P, G = _geom()
    idx = np.asarray(patch_index, np.int64)
    off = np.asarray(offset, np.float64)
    row, col = idx // G, idx % G
    u = (col + off[..., 0]) * P - 0.5
    v = (row + off[..., 1]) * P - 0.5
    if np.ndim(u) == 0:
        return float(u), float(v)
    return u, v


def soft_position_target(patch_index, sigma: float | None = None) -> np.ndarray:
    """(N,) indices -> (N, 256) Gaussian soft labels over the patch grid (sigma in patches), each summing to 1."""
    _, _, G = _geom()
    s = float(contract()["position"]["soft_label_sigma_patches"] if sigma is None else sigma)
    idx = np.atleast_1d(np.asarray(patch_index, np.int64))
    r, c = idx // G, idx % G
    rr, cc = np.meshgrid(np.arange(G), np.arange(G), indexing="ij")
    d2 = (rr.reshape(1, -1) - r[:, None]) ** 2 + (cc.reshape(1, -1) - c[:, None]) ** 2
    w = np.exp(-0.5 * d2 / (s * s))
    w /= w.sum(axis=1, keepdims=True)
    return w if np.ndim(patch_index) else w[0]


# -- skills ----------------------------------------------------------------------------------------------
@lru_cache(maxsize=1)
def skill_names() -> tuple[str, ...]:
    from duckrt.skills import load_skills

    return tuple(load_skills(check_robot=False).names)


def skill_id(name: str) -> int:
    return skill_names().index(name)


def needs_point(skill: int | str) -> bool:
    name = skill if isinstance(skill, str) else skill_names()[int(skill)]
    return name in contract()["skills"]["needs_point"]


def skill_mask(kick: bool = True) -> np.ndarray:
    """(8,) bool: True for classes with data (approach_kick_left only when kick=True)."""
    names = skill_names()
    ok = set(contract()["skills"]["with_data"])
    if not kick:
        ok.discard("approach_kick_left")
    return np.array([n in ok for n in names], bool)


def point_valid(skill: int | str, uv, valid_mask: np.ndarray | None = None) -> bool:
    """The skill needs a point, the point exists and lies inside the model image (and its valid region, when given)."""
    if uv is None or not needs_point(skill):
        return False
    u, v = float(uv[0]), float(uv[1])
    if not (math.isfinite(u) and math.isfinite(v)):
        return False
    size, _, _ = _geom()
    if not (-0.5 <= u < size - 0.5 and -0.5 <= v < size - 0.5):
        return False
    if valid_mask is not None and not valid_mask[int(round(min(max(v, 0), size - 1))), int(round(min(max(u, 0), size - 1)))]:
        return False
    return True


def label_fields(skill: int | str, uv, valid_mask: np.ndarray | None = None) -> dict:
    """Ground-truth fields of one frame (contract `labels`, without phase / train_mask)."""
    sid = skill if isinstance(skill, int) else skill_id(skill)
    pv = point_valid(sid, uv, valid_mask)
    if pv:
        idx, off = encode_point(uv[0], uv[1])
        return {"skill_id": sid, "point_valid": True, "target_uv": [float(uv[0]), float(uv[1])], "patch_index": int(idx),
                "patch_offset": [float(off[0]), float(off[1])]}
    tuv = [float(uv[0]), float(uv[1])] if uv is not None else [math.nan, math.nan]
    return {"skill_id": sid, "point_valid": False, "target_uv": tuv, "patch_index": -1, "patch_offset": [math.nan, math.nan]}


def roundtrip(skill: int | str, uv, valid_mask: np.ndarray | None = None):
    """What a model trained on the contract can express: (skill_id, (u, v) or None) after encode + decode."""
    f = label_fields(skill, uv, valid_mask)
    if not f["point_valid"]:
        return f["skill_id"], None
    return f["skill_id"], decode_point(f["patch_index"], f["patch_offset"])


def decode_outputs(pos_logits, offsets, skill_logits, mask: np.ndarray | None = None) -> dict:
    """Model outputs of ONE sample: pos_logits (256,), offsets (256, 2) already in [0, 1), skill_logits (8,)."""
    pl = np.asarray(pos_logits, np.float64)
    p = np.exp(pl - pl.max())
    p /= p.sum()
    k = int(np.argmax(pl))
    u, v = decode_point(k, np.asarray(offsets, np.float64)[k])
    sl = np.asarray(skill_logits, np.float64).copy()
    if mask is not None:
        sl[~np.asarray(mask, bool)] = -np.inf
    ps = np.exp(sl - sl.max())
    ps /= ps.sum()
    s = int(np.argmax(sl))
    return {"skill_id": s, "skill": skill_names()[s], "p_skill": float(ps[s]), "patch_index": k, "uv": (u, v), "p_point": float(p[k])}


# -- sub-instruction vocabulary ----------------------------------------------------------------------------
@lru_cache(maxsize=1)
def instruction_vocab() -> tuple[str, ...]:
    """Every sub-instruction the generator can emit (configs/randomize.yaml subinstructions, expanded), sorted."""
    sc = load_yaml(CONFIG_DIR / "randomize.yaml")["subinstructions"]
    colors = sorted(load_yaml(CONFIG_DIR / "randomize.yaml")["flag"]["modules"])
    ball_names = sorted(set(sc["ball_color_names"].values()))
    out = set()
    for key, tmpls in sc.items():
        if not isinstance(tmpls, list):
            continue
        for t in tmpls:
            if "{color}" in t:
                out.update(t.format(color=c) for c in colors)
            elif "{ball_color}" in t:
                out.update(t.format(ball_color=c) for c in ball_names)
            else:
                out.add(t)
    return tuple(sorted(out))


def instruction_id(text: str) -> int:
    return instruction_vocab().index(text)
