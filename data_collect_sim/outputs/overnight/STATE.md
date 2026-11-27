# Overnight STATE (read me first after a context compaction)

T0 = outputs/overnight/T0 (epoch s) = 2026-11-28 01:32 +08; deadline T0+10h = 11:32
Prompt: overnight task (phases A-F), branch feat/hd1910-vla-data in ~/Microduck-build-tutorial-main

## Current phase
A (inventory)

## Background processes
(none)

## Decisions
- D1 (A) OOM cause: 6 record_oracle workers x 1.4-2.0 GB RSS + firefox ~2 GB on a 14 GB / no-swap machine (journalctl -k -b -1, 01:09:31). Worker count from measured RSS.

## Next
- inventory, tests, XL330 baseline
- A done 01:50: 80 tests pass, XL330 baseline identical (outputs/overnight/xl330_A.*). Machine: 32 cores, 14 GB RAM no swap, RTX 4080 Laptop 12 GB, 228 GB disk free.
## Phase B plan
B1 contract vla_io (+3 tests) | B2 generator wait stage + gen_scenes --check | B3 rewrite ideal_vla/executor per prompt rules (turn_right search, no memory, kick ball point, pull-back lookahead, settle, latency, no vy, bias comp) | B4 labeler contract fields | B5 ramp/two flags/wait | B6 kick (60 min cap) | B7 scheduler scripts/collect.py
- B1 contract done (tests/test_vla_io.py 4 pass), commit e675839. B2 wait stage + gen_scenes 200/200 done.
- B3 rewritten: duckrt/ideal_vla.py (new rules), duckrt/executor.py (new), duckrt/oracle_episode.py (episode runner), scripts/record_oracle.py (small runs+gate report). single_flag 2/2.
- Memory: SimRuntime ~+750 MB (EGL) per process, +300 MB per extra scene in-process (leak) -> max_tasks_per_child=2, ~1.5 GB/worker.
- Disk: single_flag episode ~4 MB.
- 02:40 first 4-template run: many failures (falls two_flags stage 2, kick ball_not_detected, ramp search_timeout) -> debugging (B5/B6)
- NOTE: earlier timestamps in this file were guesses; real clock: 02:05 = T0+33 min.
- vla_train/ env OK (torch 2.15 cu132, RTX 4080); DINOv2-S + CLIP downloaded (HF); text table artifacts/text_table.pt (66 instr).
- vla_train tests 3 pass (shapes, 2.2M params, targets==vla_io). OVERFIT OK (200 samples, p95 0.94 px, skill 100%, 1500 steps 49 s). Model list items 1,2 done.
- B5/B6 fixes so far: LOS grids (half-width 0.08 for look-ahead, full clearance for the path end), ramp excluded from LOS grids, curbs (rails/walls) = events, kick faces the locked point before look-down, straight steps into the kick, view-divergence route filter (45 deg), kick approach cone 25 deg + stage-order permutations, scripts/collect.py written (untested).
- Known: detour vs narrow FOV conflict (rule "no target -> turn_right", no memory) -> generator filter (decision D2).
## 02:23 Phase C started early
- Background: gate run `record_oracle.py --seeds 30 --seed-offset 100` -> outputs/overnight/gateC/ (log outputs/overnight/gateC.log). 4 templates x 30.
- Commit 75cf1ca (all B code). Tests 84 pass.
- Latest small runs: flag ~70-90 %, ramp ~30 % (r6), kick ~60 %.
- NEXT: when gateC done -> report gates; speed/disk/RSS; decide counts; start collect.py (holdouts first).
- 02:3x gateC (pre-fix): flag 79, ramp 23, kick 48. Fixes: walkable-ground height (false falls under flag cloth!), standing kick (stop at x<=0.10, stand 0.6 s, kick, bias comp 8.8). After: flag 92-97 % PASS, kick 66 % PASS (g3). Ramp still ~23 % -> fixing (1 h cap from ~02:35 -> 03:35).
- Pool fix: ProcessPoolExecutor(max_tasks_per_child) hangs -> multiprocessing.Pool(spawn, maxtasksperchild) in record_oracle/collect/run_vla.
## 02:45 Phase D collection started (course excluded for now)
- BG: collect.py --root outputs/datasets/vla_v1 --holdout 100 --train-max 3000 --until 08:30 --workers 3 --templates single_flag two_flags flag_then_kick
  log outputs/overnight/collect_main.log ; ledger outputs/datasets/vla_v1/collect_log.jsonl ; stop: touch outputs/overnight/STOP_COLLECT
- commit 90e0070. Gates (r9/g3): flag 88-97 PASS, kick 58-66 (border), ramp 31 FAIL -> ramp fix window until ~03:35, then course added (separate collect run with --templates course) or dropped.
- 02:48 main collection STOPPED by its failure alert: workers re-import edited code (my executor edits) while the
  collector's cfg was old -> KeyError. Data moved to outputs/datasets/_vla_v1_aborted_0248 (discard). D11: collection
  runs from a frozen git worktree (../roboduck_collect) from now on.
- Ramp: r12 58 % (descent lock + full-turn confirm). Fix window until ~03:35, then freeze + collect all templates.
## 03:19 Phase D: FINAL collection started from the frozen worktree ~/roboduck_collect (commit a4c5ec9)
- BG: ~/roboduck_collect/data_collect_sim: collect.py --root <main>/outputs/datasets/vla_v1 --holdout 100 --train-max 3000 --until 08:30 --workers 4 --templates single_flag two_flags flag_then_kick
  log: outputs/overnight/collect_v1.log ; STOP file: ~/roboduck_collect/data_collect_sim/outputs/overnight/STOP_COLLECT
- Decision D12: ramp gate not passed (62-78 % over 4 batches, 1 h fix window used) -> course NOT collected (prompt rule).
  flag gate passed (91-97 % in non-course templates), kick borderline (58-69 %) -> decided at export from the full data.
- Determinism: same seeds twice -> steps/exec identical, labels identical up to NaN (scratchpad det1/det2).
- Model: v0_scratch training (vla_train/runs/v0_scratch, log outputs/overnight/train_v0.log)
- 03:22 kick blind (lock point + odometry only): 53 % stage ok, 15/30 goals (outputs/overnight/kick_blind).
- 03:24 closed loop v0_scratch (ONNX): single_flag layout_holdout 14/20 vs ideal 19/20; skill agreement 86.9 % (outputs/vla_eval/v0_scratch).
- Model list: 1 env/tests DONE, 2 overfit DONE, 3 first training (v0 scratch) DONE, 4 run_vla DONE, 5 audit DONE, 7 visualize.py DONE (test), 8 ONNX DONE (37 ms CPU). NEXT: 6 retrain on vla_v1 train data at ~800 / ~1600 / ~3000 episodes; 9 ablations.
