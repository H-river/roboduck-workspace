"""Batch oracle collection (background, resumable).

    setsid nohup env -u PYTHONPATH uv run python scripts/collect.py --root outputs/datasets/vla_v1 \
        --holdout 100 --train-max 3000 --until 08:30 --workers 3 > outputs/overnight/collect.log 2>&1 &

Order: the two held-out splits first (layout_holdout seeds 1,000,000+, appearance_holdout 2,000,000+; `--holdout` episodes
each), then the train split (seeds 0+) up to --train-max episodes. Templates come from the seed (configs/randomize.yaml
weights). Every finished episode (ok or failed) is appended to <root>/collect_log.jsonl; seeds already there are skipped
(resume). Episodes run in worker processes that are replaced every --per-worker episodes (renderer memory grows).
Guards: a new episode starts only while MemAvailable >= --min-free-gb + --worker-gb and the dataset is below --disk-cap-gb
(default: 60 % of the free space at start); collection stops at --until (local time HH:MM), at --train-max, when the file
outputs/overnight/STOP_COLLECT exists, or when more than 40 % of the last 30 episodes failed (ALERT in the log; frames of
the stages that succeeded are usable anyway, but a failure burst means something broke).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import sys
import time
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from duckrt.config import ROOT, resolve  # noqa: E402
from record_oracle import load_cfg, run_job  # noqa: E402

SPLIT_START = {"layout_holdout": 1_000_000, "appearance_holdout": 2_000_000, "train": 0}


def mem_available_gb() -> float:
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1024 / 1024
    return 0.0


def dir_gb(p: Path) -> float:
    tot = 0
    for dp, _, fs in os.walk(p):
        for f in fs:
            try:
                tot += os.path.getsize(os.path.join(dp, f))
            except OSError:
                pass
    return tot / 1e9


def until_ts(s: str | None) -> float | None:
    if not s:
        return None
    h, m = (int(x) for x in s.split(":"))
    now = dt.datetime.now()
    t = now.replace(hour=h, minute=m, second=0, microsecond=0)
    if t < now - dt.timedelta(hours=1):
        t += dt.timedelta(days=1)
    return t.timestamp()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--holdout", type=int, default=100)
    ap.add_argument("--train-max", type=int, default=3000)
    ap.add_argument("--until", default=None)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--per-worker", type=int, default=2)
    ap.add_argument("--min-free-gb", type=float, default=2.0)
    ap.add_argument("--worker-gb", type=float, default=1.6)
    ap.add_argument("--disk-cap-gb", type=float, default=None)
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    root = resolve(a.root)
    root.mkdir(parents=True, exist_ok=True)
    cfg = load_cfg(a.set)
    ledger = root / "collect_log.jsonl"
    done = set()
    hist = deque(maxlen=30)
    counts = Counter()
    if ledger.exists():
        for line in ledger.read_text().splitlines():
            r = json.loads(line)
            done.add(r["seed"])
            counts[(r["split"], r["ok"])] += 1
    cap = a.disk_cap_gb if a.disk_cap_gb is not None else 0.6 * shutil.disk_usage(root).free / 1e9
    deadline = until_ts(a.until)
    stop_file = ROOT / "outputs" / "overnight" / "STOP_COLLECT"
    (root / "collect_config.json").write_text(json.dumps({"args": vars(a), "oracle_cfg": cfg, "disk_cap_gb": cap}, indent=1))

    def jobs():
        for split, n in (("layout_holdout", a.holdout), ("appearance_holdout", a.holdout), ("train", a.train_max)):
            k = sum(v for (s, _), v in counts.items() if s == split)
            seed = SPLIT_START[split]
            while k < n:
                if seed not in done:
                    k += 1
                    yield {"cfg": cfg, "seed": seed, "template": None, "root": str(root), "split": split}
                seed += 1

    gen = jobs()
    t0 = time.time()
    n_done = 0
    print(f"[collect] start {dt.datetime.now():%H:%M:%S}; resume: {len(done)} seeds done; disk cap {cap:.1f} GB; "
          f"deadline {a.until}", flush=True)
    pending = {}
    exhausted = False
    reason = "all jobs done"
    with ProcessPoolExecutor(max_workers=a.workers, max_tasks_per_child=a.per_worker) as pool:
        while True:
            stop = None
            if deadline and time.time() > deadline:
                stop = "deadline"
            elif stop_file.exists():
                stop = "STOP_COLLECT file"
            elif len(hist) == hist.maxlen and sum(1 for x in hist if not x) / len(hist) > 0.4:
                stop = "ALERT failure rate > 40 % over the last 30 episodes"
            if stop:
                reason = stop
                break
            while not exhausted and len(pending) < a.workers:
                if mem_available_gb() < a.min_free_gb + a.worker_gb:
                    break
                if n_done % 20 == 0 and dir_gb(root) > cap:
                    reason = "disk cap"
                    exhausted = True
                    break
                try:
                    j = next(gen)
                except StopIteration:
                    exhausted = True
                    break
                pending[pool.submit(run_job, j)] = j
            if not pending:
                if exhausted:
                    break
                time.sleep(5)
                continue
            fin, _ = wait(list(pending), timeout=30, return_when=FIRST_COMPLETED)
            for f in fin:
                j = pending.pop(f)
                e = f.result()
                n_done += 1
                ok = bool(e["ok"])
                hist.append(ok)
                counts[(j["split"], ok)] += 1
                rec = {"seed": j["seed"], "split": j["split"], "episode_id": e["episode_id"], "template": e.get("template"), "ok": ok,
                       "fail": e.get("fail"), "stages": [(s["kind"], s["reason"], round(s["t"], 1)) for s in e.get("stages", [])],
                       "duration_s": e.get("duration_s"), "path": e.get("path"), "finished": dt.datetime.now().isoformat(timespec="seconds")}
                if e.get("traceback"):
                    rec["traceback"] = e["traceback"][-2000:]
                with open(ledger, "a") as fh:
                    fh.write(json.dumps(rec) + "\n")
                if n_done % 10 == 0 or not ok:
                    el = time.time() - t0
                    print(f"[collect] {dt.datetime.now():%H:%M:%S} done {n_done} ({n_done / el * 3600:.0f}/h); "
                          f"{dict((f'{s}:{"ok" if o else "fail"}', v) for (s, o), v in sorted(counts.items()))}; "
                          f"last: {rec['episode_id']} {'ok' if ok else rec['fail']}; mem {mem_available_gb():.1f} GB", flush=True)
        if pending:
            print(f"[collect] stopping ({reason}); waiting for {len(pending)} running episodes", flush=True)
            for f in pending:
                e = f.result()
                j = pending[f]
                with open(ledger, "a") as fh:
                    fh.write(json.dumps({"seed": j["seed"], "split": j["split"], "episode_id": e["episode_id"], "template": e.get("template"),
                                         "ok": bool(e["ok"]), "fail": e.get("fail"),
                                         "stages": [(s["kind"], s["reason"], round(s["t"], 1)) for s in e.get("stages", [])],
                                         "path": e.get("path"), "finished": dt.datetime.now().isoformat(timespec="seconds")}) + "\n")
    print(f"[collect] END {dt.datetime.now():%H:%M:%S}: {reason}; {n_done} episodes this run; dataset {dir_gb(root):.2f} GB", flush=True)


if __name__ == "__main__":
    main()
