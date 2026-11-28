"""Batch oracle collection (background, resumable).

    setsid nohup env -u PYTHONPATH uv run python scripts/collect.py --root outputs/datasets/vla_v1 \
        --holdout 100 --train-max 3000 --until 08:30 --workers 3 > outputs/overnight/collect.log 2>&1 &

Order: the two held-out splits first (layout_holdout seeds 1,000,000+, appearance_holdout 2,000,000+; `--holdout` episodes
each), then the train split (seeds 0+) up to --train-max episodes. Templates come from the seed (configs/randomize.yaml
weights). Every finished episode (ok or failed) is appended to <root>/collect_log.jsonl; seeds already there are skipped
(resume). Episodes run in worker processes that are replaced every --per-worker episodes (renderer memory grows).
Guards: a new episode starts only while MemAvailable >= --min-free-gb + --worker-gb and the dataset is below --disk-cap-gb
(default: 60 % of the free space at start); collection stops at --until (local time HH:MM), at --train-max, when the file
outputs/overnight/STOP_COLLECT exists, or when more than 40 % of the last 60 STAGES failed (ALERT in the log; frames of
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
    ap.add_argument("--lost-after-s", type=float, default=1800.0, help="no result for this long with episodes running -> give them up")
    ap.add_argument("--templates", nargs="*", default=None, help="only seeds whose template (from configs/randomize.yaml weights) is one of these")
    a = ap.parse_args()
    root = resolve(a.root)
    root.mkdir(parents=True, exist_ok=True)
    cfg = load_cfg(a.set)
    ledger = root / "collect_log.jsonl"
    done = set()
    hist = deque(maxlen=60)          # outcomes of the last 60 stages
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

    from duckrt.scene.randomize import template_of

    def jobs():
        for split, n in (("layout_holdout", a.holdout), ("appearance_holdout", a.holdout), ("train", a.train_max)):
            k = sum(v for (s, _), v in counts.items() if s == split)
            seed = SPLIT_START[split]
            while k < n:
                if seed not in done and (a.templates is None or template_of(seed) in a.templates):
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
    import multiprocessing as mp
    import queue as _q

    done_q: _q.Queue = _q.Queue()

    def record(j, e):
        nonlocal n_done
        n_done += 1
        ok = bool(e["ok"])
        gen_fail = "SceneGenerationError" in str(e.get("fail") or "")
        if not gen_fail:            # a seed without a valid scene is skipped, not a failed episode (no failure alarm)
            # alarm on STAGE outcomes: whole-episode success depends on the number of stages (course: 4-5 stages, ~30 %
            # of the episodes fully ok at 80-90 % per stage); an episode without stages (exception) counts as one failure
            sts = e.get("stages") or []
            for st in sts or [{"ok": False}]:
                hist.append(bool(st.get("ok")))
        counts[(j["split"], ok)] += 1
        rec = {"seed": j["seed"], "split": j["split"], "episode_id": e["episode_id"], "template": e.get("template"), "ok": ok,
               "fail": e.get("fail"), "stages": [(s["kind"], s["reason"], round(s["t"], 1)) for s in e.get("stages", [])],
               "duration_s": e.get("duration_s"), "path": e.get("path"), "finished": dt.datetime.now().isoformat(timespec="seconds"),
               **({"skipped": "no valid scene"} if gen_fail else {})}
        if e.get("traceback"):
            rec["traceback"] = e["traceback"][-2000:]
        with open(ledger, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        if n_done % 10 == 0 or not ok:
            el = time.time() - t0
            cs = ", ".join(f"{s}:{'ok' if o else 'fail'} {v}" for (s, o), v in sorted(counts.items()))
            print(f"[collect] {dt.datetime.now():%H:%M:%S} done {n_done} ({n_done / el * 3600:.0f}/h); {cs}; "
                  f"last: {rec['episode_id']} {'ok' if ok else rec['fail']}; mem {mem_available_gb():.1f} GB", flush=True)

    # multiprocessing.Pool (spawn, maxtasksperchild): ProcessPoolExecutor(max_tasks_per_child=...) hung after replacing workers
    pool = mp.get_context("spawn").Pool(processes=a.workers, maxtasksperchild=a.per_worker)
    in_flight = 0
    lost = 0
    last_result = time.time()
    try:
        while True:
            stop = None
            if deadline and time.time() > deadline:
                stop = "deadline"
            elif stop_file.exists():
                stop = "STOP_COLLECT file"
            elif len(hist) == hist.maxlen and sum(1 for x in hist if not x) / len(hist) > 0.4:
                stop = f"ALERT stage failure rate > 40 % over the last {hist.maxlen} stages"
            if stop:
                reason = stop
                break
            while not exhausted and in_flight < a.workers:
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
                pool.apply_async(run_job, (j,), callback=lambda e, j=j: done_q.put((j, e)),
                                 error_callback=lambda err, j=j: done_q.put((j, {"episode_id": f"s{j['seed']}", "ok": False,
                                                                               "fail": f"pool error {err}", "stages": []})))
                in_flight += 1
            if in_flight == 0:
                if exhausted:
                    break
                time.sleep(5)
                continue
            try:
                j, e = done_q.get(timeout=30)
            except _q.Empty:
                # a worker killed from outside (OOM killer) loses its task: Pool never reports it. No result for
                # --lost-after-s while episodes are running -> give those up (the pool is terminated at the end)
                if time.time() - last_result > a.lost_after_s:
                    print(f"[collect] {dt.datetime.now():%H:%M:%S} no result for {a.lost_after_s:.0f} s: giving up {in_flight} "
                          f"running episodes (worker lost?)", flush=True)
                    lost += in_flight
                    in_flight = 0
                    last_result = time.time()
                continue
            in_flight = max(0, in_flight - 1)    # a given-up episode may still report later
            last_result = time.time()
            record(j, e)
        if in_flight:
            print(f"[collect] stopping ({reason}); waiting for {in_flight} running episodes", flush=True)
            while in_flight:
                try:
                    j, e = done_q.get(timeout=a.lost_after_s)
                except _q.Empty:
                    lost += in_flight
                    break
                in_flight -= 1
                record(j, e)
    finally:
        if lost:
            pool.terminate()          # lost tasks stay in the pool's cache: close() + join() would wait forever
        else:
            pool.close()
        pool.join()
    print(f"[collect] END {dt.datetime.now():%H:%M:%S}: {reason}; {n_done} episodes this run" + (f", {lost} lost" if lost else "")
          + f"; dataset {dir_gb(root):.2f} GB", flush=True)


if __name__ == "__main__":
    main()
