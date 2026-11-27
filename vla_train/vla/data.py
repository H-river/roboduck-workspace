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


def from_export(path, streams=("fixed", "latest"), kick: bool = True) -> list[dict]:
    rows = pq.read_table(path).to_pylist()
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
    def __init__(self, samples: list[dict], text_table: dict, augment: bool = False, att_key: str = "cam_att_meas_rad",
                 seed: int = 0, no_att: bool = False):
        self.s, self.text = samples, text_table["emb"]
        self.augment, self.att_key, self.seed, self.no_att = augment, att_key, seed, no_att
        self.pp = Preprocess()
        self.valid = self.pp.valid_model_mask()
        self.aug = None
        self.epoch = 0

    def __len__(self):
        return len(self.s)

    def _labels(self, r, uv):
        f = vla_io.label_fields(int(r["skill_id"]), uv, self.valid)
        return f

    def __getitem__(self, i):
        r = self.s[i]
        img = cv2.cvtColor(cv2.imread(r["image"], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        uv = r["target_uv"] if r["point_valid"] else None
        if self.augment:
            from duckrt.augment import Augmenter

            if self.aug is None:
                self.aug = Augmenter()
            rng = np.random.default_rng([self.seed, self.epoch, i])
            K = np.asarray(r["K_render"], float)
            res = self.aug(img, K, np.asarray(r["cam_ang_vel"], float), rng)
            img = res.image
            if uv is not None:
                sc = r["render_w"] / self.pp.up_w
                up = self.pp.model_to_upright_px(np.asarray(uv, float))
                rp = (up + 0.5) * sc - 0.5
                rp2 = res.map_points(rp.reshape(1, 2))[0]
                up2 = (rp2 + 0.5) / sc - 0.5
                m2 = self.pp.upright_to_model_px(up2)
                uv = (float(m2[0]), float(m2[1]))
        f = self._labels(r, uv)
        model_img = self.pp.upright_to_model(img)
        att = np.zeros(2, np.float32) if self.no_att else np.asarray(r[self.att_key], np.float32)
        return {"img": torch.from_numpy(np.ascontiguousarray(model_img)), "text": self.text[int(r["subinstr_id"])],
                "att": torch.from_numpy(att), "skill_id": torch.tensor(f["skill_id"], dtype=torch.long),
                "point_valid": torch.tensor(f["point_valid"]), "patch_index": torch.tensor(f["patch_index"], dtype=torch.long),
                "patch_offset": torch.tensor(f["patch_offset"], dtype=torch.float32),
                "target_uv": torch.tensor(f["target_uv"], dtype=torch.float32)}


def balanced_weights(samples: list[dict]) -> torch.Tensor:
    """Sampling weights equalising the skill classes."""
    ids = np.array([int(r["skill_id"]) for r in samples])
    cnt = np.bincount(ids, minlength=8).astype(float)
    return torch.as_tensor(1.0 / cnt[ids], dtype=torch.double)
