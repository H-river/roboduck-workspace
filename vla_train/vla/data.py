"""Training samples from oracle episodes (data_collect_sim/duckrt recorder output) or the exported samples table.

    samples = from_episodes([root], streams=("fixed", "latest"))      # list of dicts (train_mask & stage_ok frames)
    samples = from_export(".../export/samples_train.parquet", streams=...)
    ds = VLADataset(samples, text_table, augment=True)
Each item: img uint8 [224, 224, 3] (model image via duckrt.preprocess), text [512], att [2] (rad), skill_id, point_valid,
patch_index, patch_offset, target_uv -- labels re-derived with duckrt.vla_io after augmentation (duckrt.augment; the label
point follows map_points; a point that leaves the valid region makes point_valid false).
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from vla import DCS  # noqa: F401
from duckrt import vla_io
from duckrt.preprocess import Preprocess

_PP = None


def _K_model(K_render, w):
    global _PP
    if _PP is None:
        _PP = Preprocess()
    return _PP.model_K_from_upright(np.asarray(K_render, float), w).tolist()


COLS = ["T_world_cam", "episode_id", "step", "stream", "k", "image_file", "skill_id", "skill_name", "point_valid", "target_uv", "patch_index",
        "patch_offset", "phase", "train_mask", "stage_ok", "subinstr_id", "subinstr_text", "cam_att_meas_rad", "imu_pitch_roll_rad",
        "cam_ang_vel", "stage_kind", "staleness_s"]


def _episode_dirs(root: Path):
    for p in sorted(root.glob("*/labels.parquet")):
        yield p.parent
    for p in sorted(root.glob("failed/*/labels.parquet")):
        yield p.parent


def from_episodes(roots, streams=("fixed", "latest"), only_train: bool = True, splits=None, kick: bool = True) -> list[dict]:
    out = []
    for root in roots:
        for ep in _episode_dirs(Path(root)):
            meta = json.loads((ep / "meta.json").read_text())
            split = meta.get("scene_extra", {}).get("split") or meta.get("oracle", {}).get("split")
            if splits and split not in splits:
                continue
            cam = meta["camera"]
            for r in pq.read_table(ep / "labels.parquet", columns=COLS).to_pylist():
                if r["stream"] not in streams or not r["image_file"]:
                    continue
                if only_train and not (r["train_mask"] and r["stage_ok"]):
                    continue
                if not kick and r["skill_name"] == "approach_kick_left":
                    continue
                r["image"] = str(ep / ("frames" if r["stream"] == "fixed" else "decision_frames") / r["image_file"])
                r["K_render"] = cam["K_upright_render"]
                r["render_w"] = int(cam["render_size"][0])
                r["K_model"] = _K_model(cam["K_upright_render"], int(cam["render_size"][0]))
                r["split"] = split
                r["shake"] = (meta.get("shake") or {}).get("multiplier")
                out.append(r)
    return out


EXPORT_COLS = ["episode_id", "step", "stream", "stage_kind", "subinstr_text", "subinstr_id", "skill_id", "skill_name", "point_valid",
               "target_uv", "patch_index", "patch_offset", "phase", "train_mask", "stage_ok", "cam_att_meas_rad", "imu_pitch_roll_rad",
               "cam_ang_vel", "T_world_cam", "image", "split", "template", "shake", "K_model"]


def from_export(path, streams=("fixed", "latest"), kick: bool = True) -> list[dict]:
    # filter in arrow and keep only the columns used here: the full table (1.3 M rows x 38 columns) as Python dicts
    # took 6 GB (2026-11-28 07:06 out-of-memory)
    import pyarrow.compute as pc

    t = pq.read_table(path, columns=EXPORT_COLS)
    m = pc.and_(pc.and_(pc.is_in(t["stream"], value_set=pa.array(list(streams))), t["train_mask"]), t["stage_ok"])
    rows = t.filter(m).to_pylist()
    root = Path(path).parent
    out = []
    for r in rows:
        if r["stream"] not in streams or not (r["train_mask"] and r["stage_ok"]):
            continue
        if not kick and r["skill_name"] == "approach_kick_left":
            continue
        r["image"] = str((root / r["image"]).resolve()) if not str(r["image"]).startswith("/") else r["image"]
        out.append(r)
    return out


class VLADataset(torch.utils.data.Dataset):
    """The fields __getitem__ needs are packed into numpy arrays: the loader processes never touch the per-sample dicts,
    so (with gc.freeze() in the parent before the workers fork, see train.py) they share the sample list instead of
    copying it page by page (~0.6 GB per worker for 300 k samples otherwise)."""

    def __init__(self, samples: list[dict], text_table: dict, augment: bool = False, att_key: str = "cam_att_meas_rad",
                 seed: int = 0, no_att: bool = False):
        self.text = text_table["emb"]
        self.augment, self.att_key, self.seed, self.no_att = augment, att_key, seed, no_att
        self.pp = Preprocess()
        self.valid = self.pp.valid_model_mask()
        self.aug = None
        self.epoch = 0
        n = self.n = len(samples)
        self.paths = np.array([r["image"] for r in samples], dtype=np.bytes_)
        self.skill = np.array([int(r["skill_id"]) for r in samples], np.int64)
        self.sub = np.array([int(r["subinstr_id"]) for r in samples], np.int64)
        self.pv = np.array([bool(r["point_valid"]) for r in samples], bool)
        self.uv = np.array([r["target_uv"] if r["point_valid"] else (np.nan, np.nan) for r in samples], np.float64).reshape(n, 2)
        self.K = np.array([r["K_model"] for r in samples], np.float64).reshape(n, 3, 3) if augment else None
        self.omega = np.array([r["cam_ang_vel"] for r in samples], np.float64).reshape(n, 3) if augment else None
        self.att = np.zeros((n, 2), np.float32) if no_att else np.array([r[att_key] for r in samples], np.float32).reshape(n, 2)

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        img = cv2.cvtColor(cv2.imread(self.paths[i].decode(), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        model_img = self.pp.upright_to_model(img)
        uv = (float(self.uv[i, 0]), float(self.uv[i, 1])) if self.pv[i] else None
        if self.augment:
            # duckrt.augment on the MODEL image (same pinhole model, K_model; the crop keeps the full width, so the
            # rolling-shutter columns are unchanged): ~5x cheaper than on the upright render (219 ms / sample there)
            from duckrt.augment import Augmenter

            if self.aug is None:
                self.aug = Augmenter()
            rng = np.random.default_rng([self.seed, self.epoch, i])
            res = self.aug(model_img, self.K[i], self.omega[i], rng)
            model_img = res.image
            if uv is not None:
                m2 = res.map_points(np.asarray(uv, float).reshape(1, 2))[0]
                uv = (float(m2[0]), float(m2[1]))
        f = vla_io.label_fields(int(self.skill[i]), uv, self.valid)
        return {"img": torch.from_numpy(np.ascontiguousarray(model_img)), "text": self.text[int(self.sub[i])],
                "att": torch.from_numpy(self.att[i].copy()), "skill_id": torch.tensor(f["skill_id"], dtype=torch.long),
                "point_valid": torch.tensor(f["point_valid"]), "patch_index": torch.tensor(f["patch_index"], dtype=torch.long),
                "patch_offset": torch.tensor(f["patch_offset"], dtype=torch.float32),
                "target_uv": torch.tensor(f["target_uv"], dtype=torch.float32)}


def balanced_weights(samples: list[dict]) -> torch.Tensor:
    """Sampling weights equalising the skill classes."""
    ids = np.array([int(r["skill_id"]) for r in samples])
    cnt = np.bincount(ids, minlength=8).astype(float)
    return torch.as_tensor(1.0 / cnt[ids], dtype=torch.double)
