"""Minimal reader for datasets written by duckrt.recorder.

    ds = Dataset("outputs/datasets/check")
    ds.index()                               # list of dicts (index.parquet)
    ep = ds.episode(ds.episode_ids()[0])     # or ds.episode(id, status="failed")
    ep.meta, len(ep), ep.column("t")         # numpy array per column
    ep.image_rows()                          # row indices that have a frame
    ep.upright_image(i), ep.model_image(i)   # RGB uint8; model image made with duckrt.preprocess NOW
    ep.K_model(i)                            # K of that model image (current crop, recorded camera K)
    ep.decision_column("staleness_s")        # decision stream (decisions.parquet, 2 Hz, frame_select)
    ep.frame_items()                         # frames of the default stream: fixed-interval rows, or the
                                             # selected decision frames when configs/frame_select.yaml enabled
    ep.frame_image(item), ep.frame_model_image(item)

The model image is not stored: it is derived from the upright JPEG with the CURRENT
configs/camera_real.yaml crop / size, so changing the crop needs no re-recording.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from duckrt.config import resolve
from duckrt.preprocess import Preprocess


class Episode:
    def __init__(self, path: Path, pp: Preprocess, stream: str = "fixed"):
        if stream not in ("fixed", "decision"):
            raise ValueError(f"stream {stream!r}: fixed / decision")
        self.stream = stream
        self.path = Path(path)
        self._dec = None
        self._dcols: dict[str, np.ndarray] = {}
        self.meta = json.loads((self.path / "meta.json").read_text())
        self.table = pq.read_table(self.path / "steps.parquet")
        self.pp = pp
        self._cols: dict[str, np.ndarray] = {}
        rec = (self.meta.get("camera") or {}).get("crop") or {}
        cur = {"r0": pp.r0, "size": pp.crop, "model_size": pp.model_size}
        self.crop_recorded = {k: rec.get(k) for k in cur}
        self.crop_mismatch = bool(rec) and self.crop_recorded != cur
        if self.crop_mismatch:
            warnings.warn(f"{self.path.name}: recorded with crop {self.crop_recorded}, reading with the current "
                          f"configs/camera_real.yaml crop {cur} (model images / K_model use the current one)", stacklevel=2)

    def __len__(self) -> int:
        return self.table.num_rows

    @property
    def columns(self) -> list[str]:
        return self.table.column_names

    def column(self, name: str) -> np.ndarray:
        """Numeric columns -> float array (None -> nan); fixed-size list columns -> (n, k) float
        array (rows with None -> nan); strings / variable lists -> object array."""
        if name not in self._cols:
            col = self.table.column(name)
            typ, vals = col.type, col.to_pylist()
            if pa.types.is_fixed_size_list(typ):
                k = typ.list_size
                arr = np.array([[np.nan] * k if v is None else v for v in vals], dtype=float).reshape(len(vals), k)
            elif pa.types.is_integer(typ) or pa.types.is_floating(typ) or pa.types.is_boolean(typ):
                arr = np.array([np.nan if v is None else v for v in vals], dtype=float)
            else:
                arr = np.array(vals, dtype=object)
            self._cols[name] = arr
        return self._cols[name]

    def row(self, i: int) -> dict:
        return self.table.slice(i, 1).to_pylist()[0]

    def image_rows(self) -> list[int]:
        files = self.table.column("image_file").to_pylist()
        return [i for i, f in enumerate(files) if f]

    def upright_image(self, i: int) -> np.ndarray | None:
        f = self.table.column("image_file")[i].as_py()
        if not f:
            return None
        bgr = cv2.imread(str(self.path / "frames" / f), cv2.IMREAD_COLOR)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def model_image(self, i: int) -> np.ndarray | None:
        img = self.upright_image(i)
        return None if img is None else self.pp.upright_to_model(img)

    def K_model(self, i: int | None = None) -> np.ndarray:
        """K of model_image(): the recorded upright render K (with its perturbation) through the
        current crop / resize."""
        c = self.meta["camera"]
        return self.pp.model_K_from_upright(np.asarray(c["K_upright_render"]), int(c["render_size"][0]))

    def T_world_cam(self, i: int) -> np.ndarray:
        return np.asarray(self.table.column("T_world_cam")[i].as_py()).reshape(4, 4)

    # -- decision stream (frame_select) ----------------------------------------------------------
    @property
    def decisions(self) -> pa.Table:
        if self._dec is None:
            p = self.path / "decisions.parquet"
            if not p.exists():
                raise FileNotFoundError(f"{self.path.name}: no decision stream (recorded before schema 2 step 4)")
            self._dec = pq.read_table(p)
        return self._dec

    def decision_column(self, name: str) -> np.ndarray:
        if name not in self._dcols:
            col = self.decisions.column(name)
            typ, vals = col.type, col.to_pylist()
            if pa.types.is_fixed_size_list(typ):
                arr = np.array(vals, dtype=float).reshape(len(vals), typ.list_size)
            elif pa.types.is_integer(typ) or pa.types.is_floating(typ):
                arr = np.array(vals, dtype=float)
            else:
                arr = np.array(vals, dtype=object)
            self._dcols[name] = arr
        return self._dcols[name]

    def decision_image(self, k: int, which: str = "sel") -> np.ndarray | None:
        f = self.decisions.column("image_file" if which == "sel" else "nosel_image_file")[k].as_py()
        if not f:
            return None
        return cv2.cvtColor(cv2.imread(str(self.path / "decision_frames" / f), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

    def frame_items(self) -> list[dict]:
        """Frames of this episode's stream: {image (relative path), t (exposure), T_world_cam, row, ...}."""
        if self.stream == "fixed":
            return [{"image": f"frames/{self.table.column('image_file')[i].as_py()}", "t": float(self.column("image_t")[i]),
                     "T_world_cam": self.T_world_cam(i), "row": i} for i in self.image_rows()]
        d = self.decisions
        return [{"image": f"decision_frames/{d.column('image_file')[k].as_py()}", "t": float(self.decision_column("t_exposure")[k]),
                 "t_decision": float(self.decision_column("t_decision")[k]), "staleness_s": float(self.decision_column("staleness_s")[k]),
                 "T_world_cam": self.decision_column("T_world_cam")[k].reshape(4, 4), "row": int(self.decision_column("row_step")[k]),
                 "decision": k} for k in range(d.num_rows)]

    def frame_image(self, item: dict) -> np.ndarray:
        return cv2.cvtColor(cv2.imread(str(self.path / item["image"]), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

    def frame_model_image(self, item: dict) -> np.ndarray:
        return self.pp.upright_to_model(self.frame_image(item))


class Dataset:
    def __init__(self, root: str | Path, camera_real: str | Path | None = None, stream: str | None = None):
        """stream: which frames frame_items() gives -- "fixed" (fixed-interval rows) or "decision"
        (frame_select's chosen frames); default from configs/frame_select.yaml enabled."""
        self.root = resolve(root)
        from duckrt.config import CONFIG_DIR, load_yaml

        self.pp = Preprocess(load_yaml(camera_real or CONFIG_DIR / "camera_real.yaml"))
        self.stream = stream or ("decision" if load_yaml(CONFIG_DIR / "frame_select.yaml").get("enabled") else "fixed")

    def index(self) -> list[dict]:
        p = self.root / "index.parquet"
        return pq.read_table(p).to_pylist() if p.exists() else []

    def episode_ids(self, status: str = "ok") -> list[str]:
        return [r["episode_id"] for r in self.index() if r["status"] == status]

    def episode(self, episode_id: str, status: str | None = None) -> Episode:
        for r in self.index():
            if r["episode_id"] == episode_id and (status is None or r["status"] == status):
                return Episode(self.root / r["path"], self.pp, self.stream)
        raise KeyError(episode_id)
