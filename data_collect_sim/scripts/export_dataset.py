"""Export an oracle dataset to per-split training tables.

    uv run python scripts/export_dataset.py --root outputs/datasets/vla_v1 [--out <root>/export] [--kick-ok auto|yes|no]

Writes <out>/samples_<split>.parquet (one row per labelled frame of every episode, ok and failed: image path relative to
<out>, stream, crop parameters, sub-instruction + vocabulary id, both attitudes [rad], camera angular velocity, every
contract field, phase / train_mask / stage_ok, episode / split / template / seed, shake multiplier, latency), contract.json
(the contract + its sha256), stats.json and README.md. Default training filter (README): stream in {fixed, latest},
train_mask and stage_ok (and approach_kick_left only if the kick gate passed: stats.json kick_gate_passed).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from duckrt import vla_io  # noqa: E402
from duckrt.config import CONFIG_DIR, load_yaml, resolve  # noqa: E402
from duckrt.preprocess import Preprocess  # noqa: E402

KEEP = ["episode_id", "step", "t", "stream", "k", "stage", "stage_kind", "subinstr_text", "subinstr_id", "skill_id", "skill_name",
        "point_valid", "target_uv", "patch_index", "patch_offset", "point_world", "reason", "target_area_px", "phase", "exec_phase",
        "train_mask", "stage_ok", "cam_att_meas_rad", "imu_pitch_roll_rad", "cam_ang_vel", "staleness_s", "T_world_cam"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out")
    ap.add_argument("--kick-ok", default="auto", help="auto: from the gate (kick stages ok / attempted >= gates.thresholds.kick)")
    a = ap.parse_args()
    root = resolve(a.root)
    out = Path(a.out) if a.out else root / "export"
    out.mkdir(parents=True, exist_ok=True)
    pp = Preprocess()
    cfg = load_yaml(CONFIG_DIR / "oracle.yaml")
    rows = {"train": [], "layout_holdout": [], "appearance_holdout": []}
    tables = {k: [] for k in rows}   # rows are moved into Arrow tables every CHUNK rows (Python dicts of a 3200-episode
    CHUNK = 20000                    # course dataset do not fit in 11 GB)

    def flush(split):
        if rows.get(split):
            tables.setdefault(split, []).append(pa.Table.from_pylist(rows[split]))
            rows[split] = []
    kick_n = kick_ok = 0
    stats = Counter()
    for mp in sorted(root.glob("*/meta.json")) + sorted(root.glob("failed/*/meta.json")):
        ep = mp.parent
        lp = ep / "labels.parquet"
        if not lp.exists():
            continue
        meta = json.loads(mp.read_text())
        o = meta.get("oracle", {})
        split = o.get("split") or meta["scene_extra"].get("split")
        tmpl = o.get("template") or meta["scene_extra"].get("template")
        for s in o.get("stages", []):
            if s["kind"] == "kick":
                kick_n += 1
                kick_ok += int(s["ok"])
        cam = meta["camera"]
        K = pp.model_K_from_upright(__import__("numpy").asarray(cam["K_upright_render"]), int(cam["render_size"][0])).tolist()
        rel = os.path.relpath(ep, out)
        for r in pq.read_table(lp, columns=KEEP + ["image_file"]).to_pylist():
            if not r["image_file"]:
                continue
            r2 = {k: r[k] for k in KEEP}
            r2["image"] = f"{rel}/{'frames' if r['stream'] == 'fixed' else 'decision_frames'}/{r['image_file']}"
            r2.update({"split": split, "template": tmpl, "seed": int(meta["scene_seed"]), "episode_ok": bool(meta["success"]),
                       "K_render": cam["K_upright_render"], "render_w": int(cam["render_size"][0]), "K_model": K,
                       "crop_r0": cam["crop"]["r0"], "shake": o.get("shake_multiplier"), "latency_s": o.get("latency_s")})
            rows.setdefault(split, []).append(r2)
            if len(rows[split]) >= CHUNK:
                flush(split)
            stats[f"{split}:frames"] += 1
            if r["train_mask"] and r["stage_ok"] and r["stream"] in ("fixed", "latest"):
                stats[f"{split}:train_default"] += 1
                stats[f"{split}:skill:{r['skill_name']}"] += 1
        stats[f"{split}:episodes"] += 1
    thr = cfg["gates"]["thresholds"]["kick"]
    kick_rate = kick_ok / max(kick_n, 1)
    kick_pass = (kick_rate >= thr) if a.kick_ok == "auto" else (a.kick_ok == "yes")
    for split in list(rows):
        flush(split)
        if tables.get(split):
            pq.write_table(pa.concat_tables(tables.pop(split), promote_options="permissive"), out / f"samples_{split}.parquet")
    ci = vla_io.contract_info()
    (out / "contract.json").write_text(json.dumps({**ci, "contract": vla_io.contract(), "skill_mask_kick": vla_io.skill_mask(kick_pass).tolist(),
                                                   "instruction_vocab": list(vla_io.instruction_vocab())}, indent=1))
    st = {"kick_stages": kick_n, "kick_ok": kick_ok, "kick_rate": kick_rate, "kick_gate": thr, "kick_gate_passed": bool(kick_pass),
          "counts": dict(stats), "contract": ci}
    (out / "stats.json").write_text(json.dumps(st, indent=1))
    (out / "README.md").write_text(f"""# Exported oracle dataset ({root.name})

One row per labelled frame (`samples_<split>.parquet`); `image` is relative to this directory (upright JPEG; the model image
is `duckrt.preprocess.Preprocess().upright_to_model(img)` with the crop in `crop_r0`).

Contract: `contract.json` (version {ci['version']}, sha256 {ci['sha256'][:12]}...). Every label field is the contract's:
`skill_id`, `point_valid`, `target_uv`, `patch_index`, `patch_offset`, `phase`, `train_mask`, plus `stage_ok` (the stage the
frame belongs to succeeded, truth).

**Default training filter**: `stream in {{"fixed", "latest"}} and train_mask and stage_ok`
{"" if kick_pass else "and `skill_name != 'approach_kick_left'` (the kick gate failed: its logit is masked, `contract.json skill_mask_kick`)"}.
Other streams: `sel_trunk_gyro`, `sel_camera_fk` (frames chosen by the two selection metrics).
Attitude inputs: `cam_att_meas_rad` (default) and `imu_pitch_roll_rad`.
Kick gate: {kick_ok}/{kick_n} = {kick_rate:.0%} vs {thr:.0%} -> {'passed' if kick_pass else 'FAILED'}.
""")
    print(json.dumps(st, indent=1)[:1500])


if __name__ == "__main__":
    main()
