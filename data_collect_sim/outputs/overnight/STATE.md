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
- 03:48 collection 855 (655 train), 1750/h -> ~05:10 done. Frozen-code rates: flag ~95 %, kick ~70 % (gate passes), wait 100 %.
- 03:48 v1_n650 training (15 min) -> vla_train/runs/v1_n650, log outputs/overnight/train_v1_n650.log
- Written: vla_train/README.md, evaluate.py, ablate.py, smoke_read.py; data_collect_sim README phase-4 table, NOTES 第四阶段.
- PLAN: v1 eval+closed loop ~04:05; v2 at ~1300 train (~04:10); after collection END: audit, export, smoke_read, ablations (6x10 min),
  final training 35 min (8 loader workers), evaluate + run_vla (2 holdouts x 3 templates x 20 + ideal), viz 6 eps + failures, ONNX, report.
- 04:10 v1 closed loop (layout holdout, model): single 16/20, two 11/20, ftk 7/20; agreement 87.1 % (outputs/vla_eval/v1_n650).
- 04:17 v2_n1300 training (15 min) -> runs/v2_n1300.
- ORDER after collection END (~05:10): audit (vla_v1/audit) -> export (vla_v1/export) -> smoke_read -> FINAL training 35 min, 8 loader
  workers, --export samples_train.parquet, val = holdout exports -> evaluate.py (both holdouts, latest) -> ONNX -> run_vla both
  holdouts x 3 templates x 20 --ideal -> visualize 6 eps + failed closed-loop eps -> ablations (ablate.py 6 x 10 min) -> report.
- 04:33 v2: 0.26/0.76/12.8 px/p95 45/skill 0.920. 04:35 ablations started on ~1500 train eps (runs/ablations, log outputs/overnight/ablations.log; ~65 min).
- 05:45 ablations (10 min, slow loader) done: runs/ablations/ablations.md. no_aug got 13x the steps -> not comparable; att / stream variants within noise.
- 05:50 loader speedup committed (1559f93): motion blur per-column homography (bit-identical, test), packed dataset arrays + gc.freeze -> 6.3 steps/s with 12 workers (was ~1).
- 05:51 closed loop of ablation no_aug model (layout holdout 3 templates x 20) -> outputs/vla_eval/abl_no_aug.
- NEXT: collection END ~06:20 -> audit + export + smoke -> FINAL 35 min with 14 workers (aug on, export) -> eval/ONNX/closed loop; ablation round 2 (fast loader, equal time) + data-size curve.
- 06:10 collection END: 3200 episodes (100+100 holdout, 3000 train), 18.7 GB. flag 96.6 %, kick 69.3 % (gate passed), wait 100 %; episodes ok 2673.
- 06:11 export (vla_v1/export: train 447,854 default rows) + full audit A1-A6 all pass (1,431,212 labelled frames). smoke_read 3 x 2000: 0 problems.
- 05:54 INCIDENT: OOM killer took a run_vla worker (collection + 4 closed-loop + pytest); Pool hung (58/60). Killed; run_vla now waits with a timeout and reports lost episodes. Collection unaffected.
- train.py: LR cosine by elapsed time / max-steps (step-50 speed estimate wrong with prefetch); --max-episodes.
- 06:30 ablation round 2 (4000 steps each, fast loader, 8 variants incl. data 25/50 %) -> runs/ablations_eq (~90 min); closed loop no_aug rerun -> vla_eval/abl_no_aug_r2.
- NEXT ~08:00: FINAL 35 min (recipe per ablations; default aug on) -> eval/ONNX/closed loop both holdouts x 3 x 20 + ideal -> viz -> report.
- 06:35 closed loop no_aug (7827 steps) layout holdout: single 20/20, two 19/20, ftk 11/20 (flag 20/20, kick 11/20); agreement 92.3 %. -> steps matter most.
- 06:36 XL330 baseline D identical. Closed loop no_aug on appearance holdout started (vla_eval/abl_no_aug_app).
- phaseE.sh ready (outputs/overnight/phaseE.sh): final 35 min (14 workers, export) -> eval latest+fixed -> ONNX -> closed loop both holdouts x 3 x 20 + ideal (6 workers) -> viz.
- 06:50 closed loop no_aug appearance holdout: single 19/20, two 15/20, ftk 13/20; agreement 92.5 %.
- ablations_eq (4000 steps): base hit1 0.891 pix50 7.9 skill 0.954; att_imu 0.888 / 7.9 / 0.953. Closed loop of eq base (layout) started -> vla_eval/abl_eq_base.
- 07:01 closed loop eq base (aug, 4000 steps) layout: 20/20, 18/20, 11/20 (kick 11/19); agreement 90.8 %.
- Kick analysis: weak kicks = true ball x at trigger >= 0.115 m (foot short), oracle and model alike; model-driven runs have larger
  detection->trigger estimate error (p90 5-8 cm vs oracle 3.6 cm; single detection + odometry). Next step: re-detect at kick_stop.
- 07:06:21 SESSION DIED: memory test (from_export of the full train table, all columns -> 6.1 GB) on top of the ablation trainer (12 workers).
  Kernel OOM killed the test; systemd-oomd (user@1000 pressure 58 % > 50 %) killed gnome-session-monitor -> GNOME session ended ->
  terminal scope killed: Claude Code + ablation (setsid does not leave the cgroup). No reboot. Found 13:59.
  Lost: ablations_eq no_aug (2500/4000), sel_tg, sel_fk, data_25/50 not run; phase E + F never started.
- 14:04-15:38 phase E as user service roboduck-phaseE (MemoryMax 11G): final 12,114 steps; offline hit1 0.941, skill 0.973; closed loop model 98/120 vs ideal 100/120; viz; ablations_eq complete. Tests + XL330 F identical. DONE.
- 20:20 STOPPED SAFELY (user). No services / processes running. Course collection paused at 1214 ledger entries (resume command in
  OVERNIGHT_REPORT "Intermediate combined model"). v2_course_n1000: course 0/40 in closed loop - model walks back over the ramp
  during the completion turn (symmetric-view ambiguity); planned executor fix written in the report, not implemented.
- 23:18 executor ramp fix committed (33fd57a); course collection resumed (1214 -> 3200); roboduck-final waits for it, then phaseG.sh RUN=runs/v3_final.
- 23:13 power loss (battery), not OOM.
