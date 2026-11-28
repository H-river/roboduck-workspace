# Overnight report (2026-11-28, unattended; T0 01:32 +08)

## Summary (written 2026-11-28 afternoon; the night run was interrupted 07:06-14:04, see Phase D)

| deliverable | result | where |
|---|---|---|
| Dataset aligned with the format contract | **3200 episodes** (train 3000, layout holdout 100, appearance holdout 100), 1,431,212 labelled frames in 4 streams, 18.7 GB; templates single_flag / two_flags / flag_then_kick (course not collected, see below); export: 447,854 training rows under the default filter, contract v1 (sha256 3a591cd3...) | `data_collect_sim/outputs/datasets/vla_v1`, `.../export` |
| Oracle quality (truth gates) | flag 96.6 % (gate 85 %), kick 69.3 % (gate 60 %, so kick frames are trained), wait 100 %; episodes 2673 / 3200 | `collect_log.jsonl`, Phase D |
| Audit | A1-A6 all pass on all 3200 episodes (fields, contract consistency, reprojection, independent segmentation re-render, split separation, statistics); reading smoke test 0 problems | `vla_v1/audit/audit.md`, `export/smoke_read.json` |
| VLA model (agreed structure) | frozen DINOv2-S/14 + CLIP text table + FiLM + 2-layer fusion, 2.49 M trainable; 35 min / 12,114 steps; ONNX 98.5 MB, CPU 29 ms | `vla_train/runs/final` (not in git) |
| Offline, both holdouts | within 1 patch **0.941**, patch hit 0.514, pixel p50 / p95 5.9 / 23 px, ground error p50 **3.4 cm** at 0.5-1 m, skill accuracy **0.973** | `runs/final/eval_holdout.json` |
| Closed loop, 120 held-out scenes | model **98/120** vs ideal VLA 100/120; flag stages 95 % vs 97 %; kick stages 62 % vs 62 %; skill agreement 94.6 % | `outputs/vla_eval/final_*` |
| Ablations (4000 steps each) | attitude input (camera / IMU / none): no difference; augmentation costs 0.01 within-1-patch on clean sim frames (kept for the real camera); selected-frame streams +0.01 (on their own, sharper frames); 25 / 50 / 100 % of the train episodes: no difference at 4000 steps (compute-limited, not data-limited); training steps were the main lever (v1 878 steps 0.75 -> final 12,114 steps 0.94) | `vla_train/runs/ablations_eq/ablations.md` |

Not done / deviations:
- **course (ramp) not collected** (D12): the ramp crossing reached 62-78 % in four gate batches, below its 80 % gate, and
  the 1 h fix limit ran out; thresholds were not lowered. Weights of the other templates renormalised (40 / 30 / 30 %).
- The run was **interrupted 07:06-14:04** (systemd-oomd ended the desktop session after a memory test of mine; Phase D
  "Interruption"). Phase E / F ran 14:04-16:00 at the user's instruction, as a memory-capped user service.
- Kick is the weak stage for oracle and model alike (closed loop 62 %); blind kick (lock point + odometry, no look-down
  detection) 53 %. Main cause: one detection, then odometry; weak kicks = ball still >= 0.115 m away at the trigger.
- PLACEHOLDERS waiting for real-robot data: inference latency, odometry error model, camera calibration residuals, ball
  detection noise, ramp pitch thresholds, kick bias compensation, exposure / shake / augmentation ranges (NOTES 第四阶段).

Next steps (suggested): re-detect the ball at kick_stop before the kick; fix the ramp crossing (overshoot at the exit,
IMU false ups) and collect course; replace the privileged ball detector by a real one; measure the placeholders on the
robot; real-camera check of the model (`docs/real_camera_check.md`).

(Sections below were appended per phase during the night.)

## Phase A: inventory

### Out-of-memory of the previous session
- Kernel log of the previous boot (`journalctl -k -b -1`): 01:09:31 `Out of memory: Killed process 50758 (python3)`; the memory guard
  snapshot at 01:09:55 shows six `scripts/record_oracle.py` workers (a `--seeds 10 --workers 6` gate run) at **1.4-2.0 GB RSS each**
  (~10 GB together) after 9 s, Firefox ~2 GB, MemAvailable 214 MB, swap 488/488 MB. The machine then rebooted (boot 0 at 01:12).
  An earlier run with 10 workers died with `BrokenProcessPool` for the same reason.
- Consequence: the number of collection processes is set from the measured per-process RSS (phase C), workers restart
  after a few episodes, and the scheduler stops starting episodes when MemAvailable < 2 GB.

### Machine
32 cores, 14.8 GB RAM (no swap), RTX 4080 Laptop GPU 12 GB, 228 GB free disk at the start.

### Workspace at the start
Branch `feat/hd1910-vla-data` at 6befaeb with uncommitted oracle work-in-progress from the previous session (nav, visibility,
ideal VLA / executor prototypes, recorder hooks, ramp stage in the generator). 80 unit tests passed; XL330 quick accept
identical to `baseline_quick` (`outputs/overnight/xl330_A.*`). The prototypes did not follow this night's design (search
direction memory, celebrate, no contract, no latency, side steps in the kick) and were rewritten (phase B).

## Phase B: collection chain (01:50-02:23)

Built (commits e675839, 75cf1ca):
- **Format contract** `configs/vla_io.yaml` + `duckrt/vla_io.py` (the only encoder / decoder): patch_index / patch_offset
  (16 x 16 patches of 14 px), skill ids, point_valid, phase / train_mask, soft-label sigma 1 patch, classes with data
  (go_to, turn_right, stand, approach_kick_left), fixed sub-instruction vocabulary (66 texts), attitude inputs.
  Tests (`tests/test_vla_io.py`, `vla_train/tests/test_model.py`): random + boundary round trip < 1e-3 px; label -> encode ->
  decode -> model -> upright pixel -> ground < 5 mm; torch training targets == numpy reference (< 1e-6).
- **Scene generator**: ramps 0.6 m wide, walked along their axis (alignment point, entry, exit, out), stage "walk over the
  ramp" (6 texts); weights course 0.5 / flag_then_kick 0.2 / two_flags 0.15 / single_flag 0.15; ramp in every course;
  ~10 % of episodes get a 3-6 s "wait" stage (6 texts); whole-episode task text in the metadata. `gen_scenes --check` 200/200.
- **Ideal VLA** `duckrt/ideal_vla.py` (pure): visible set from the frame's segmentation render (`duckrt/visibility.py`),
  path from `duckrt/nav.py` (distance field per stage, any start position). Rules as specified; details in the decisions.
- **Executor** `duckrt/executor.py`: all state (settle, follow with IMU-yaw closed loop, fixed-direction turn, stand / wait timer,
  lock < 0.6 m + odometry, arrival confirmation, ramp pitch state, look-down kick with turn + straight steps, bias
  compensation 3.7 deg). Odometry placeholder (true motion + scale / yaw-bias / random-walk noise).
- **Episode runner** `duckrt/oracle_episode.py`: ideal VLA -> contract encode / decode -> per-episode inference delay
  (80-250 ms) -> executor (10 Hz) -> sim; command disturbance (heading pulls, pauses). Labels for every frame: fixed 5 Hz
  frames, the latest decision frame and the frames chosen by both selection metrics (`labels.parquet`, one table with a
  `stream` column), visible set per frame (`visible.parquet`), executor log (`exec.parquet`). Stage success is truth
  (gates in `configs/oracle.yaml`); frames of succeeded stages keep `stage_ok` when a later stage fails.
- **Recorder**: schema 3 (extra tables, hooks, both frame-selection metrics recorded in the decision stream, index file lock),
  target ball (not a distractor) in `ball_pos`; **sites are no longer drawn by the head camera** (flag-centre spheres and the
  goal-line box were visible in every earlier hd1910 frame, including the previous `sample` / `demo` data).
- `scripts/record_oracle.py` (small runs + per-stage gate report), `scripts/collect.py` (batch: holdouts first, resume,
  memory / disk guards, worker restarts, failure-rate alert), `scripts/audit_dataset.py`, `scripts/preview_episode.py`,
  `scripts/run_vla.py` (closed loop with an ONNX model), `duckrt/vla_policy.py`.
- **Model line** `vla_train/` (own uv env, torch 2.15 cu132): model as specified (2.2 M trainable parameters; DINOv2-S/14 and CLIP
  ViT-B/32 text tower from Hugging Face, frozen; text lookup table for the 66 sub-instructions), data loader with
  `duckrt.augment`, class-balanced sampling, `train.py`, offline metrics, ONNX export. Overfit test passed (200 samples:
  p95 pixel error 0.94 px, all skills right, 1500 steps / 49 s). ONNX export: 98.5 MB, max |diff| vs torch 3e-5, CPU
  single-frame latency 32 ms (p50).

### Decisions (phase B)
- **D2 Narrow view vs detours.** The model image is ~54 deg wide (21.6 left / 32.6 right of the optical axis). With
  "target not in the picture -> turn_right" and no executor memory, a route that must leave the target out of view cannot
  be followed (the robot alternates between seeing the target and turning a full circle). The generator now rejects routes
  whose look-ahead direction diverges from the target by more than 45 deg outside the 0.6 m lock zone
  (`randomize.yaml max_view_divergence_deg`; null disables) and tries other orders of the stages before resampling.
  This narrows the data distribution; course scenes need ~110 resampling attempts (~1.3 s / scene).
- **D3 Kick approach cone 25 deg.** With "ball visible -> point at the ball", the robot walks straight at the ball and the shot
  goes along that line; the kick stage therefore starts within 25 deg of "behind the ball" (seen from the goal).
- **D4 Look-ahead 0.70-0.80 m (prompt: 0.5-0.8), lock 0.6 m.** Regular look-ahead points must not be locked; with 0.65 m,
  projection / delay errors locked them at 0.5996 m.
- **D5 Pull-back down to 0.15 m + arrival confirmation.** A pulled-back point can be nearer than the lock distance; after
  reaching a locked point (flag, ramp) the executor reads the next VLA output and unlocks if a point >= 0.3 m is still given.
  Ramp completion additionally needs the climb seen by the IMU. (Executor logic, no extra label.)
- **D6 Straight-line checks.** Look-ahead points need a free straight line on the grid inflated by the robot half width
  (0.08 m); the path's end (walked blind after the lock) needs the full planning clearance. Ramps are free only along their
  axis lane for these checks (rails / sides blocked).
- **D7 Kick details.** Look-down detection is the privileged ball + 1 cm noise, and only if the ball is in the look-down
  picture (segmentation >= 30 px); after detection the robot turns so the ball is on the left-foot line (+3.7 deg bias
  compensation), straight steps for the last 16 cm (kicking out of a turn toppled it), y tolerance 3 cm (kick_test).
- **D8 Curbs.** Contact with the 4-5 cm ramp rails / arena walls is an event, not a failure; obstacles, goals and other flags'
  poles fail the stage. Touching the pole of the flag being walked to is an event.
- **D9 Search turn -0.8 rad/s command** (-0.67 rad/s measured; -0.6 gave -0.50) so a full search circle takes 9 s; stage
  timeout 150 s.
- **D10 Ramp pitch state** non-latched with hysteresis (enter: 0.8 s beyond -0.7 / +0.9 deg while walking straight; leave:
  0.4 s within 0.35 deg). Measured trunk pitch on 3 / 5 deg ramps is only -0.84 / -1.37 deg up, +1.35 / +1.54 down
  (the walk keeps the trunk level), close to flat-walking noise.
- **D11 Frozen code for collection.** The first batch collection (02:44-02:48) was stopped by its own failure-rate alert:
  worker processes are replaced every 2 episodes and re-imported the executor I was still editing, against the
  configuration the collector had loaded at its start (KeyError in 13 episodes). Those 109 episodes mix code versions and
  were discarded (`outputs/datasets/_vla_v1_aborted_0248`). Collection now runs from a frozen git worktree.

## Phase C: gates, speed, decisions (02:23-03:19)

Gate runs (truth, `configs/oracle.yaml gates`; reports under `outputs/overnight/gate*/report.md` and the scratch runs listed in
STATE.md). Rates per stage kind:

| run | flag (gate 85 %) | cross_ramp (80 %) | kick (60 %) | wait |
|---|---|---|---|---|
| gateC, 30 per template, before fixes | 79 % (fall 13, false_arrival 12) | 23 % | 48 % | 13/13 |
| after "walkable ground" + standing kick (g3, 30 flag_then_kick) | 97 % | - | 66 % | 6/6 |
| course after the ramp fixes (r13, 24) | 91 % | 78 % | 65 % | 2/2 |
| course gate (gateC_course, 30 new seeds) | 83 % | 67 % | 69 % | 3/3 |
| course with a wider ramp side clearance (gateC_course2, 30; change reverted) | 65 % | 62 % | 56 % | 1/1 |

Findings that changed the code:
- **13 of the 13 flag "falls" were false**: `SimBackend.ground_height` takes any group-0 geom, so under a flag's cloth / pole
  the "ground" was ~0.2 m high and the trunk counted as fallen. The episode runner now uses the height of WALKABLE geoms
  only (floor, mats, zones, ramp surfaces), for the fall check and for the label points' height.
- Kicks out of a walk / a turn toppled the robot (5 / 29): the robot now stops when the ball estimate reaches x <= 0.10,
  stands 0.6 s and kicks from standing (kick_test: 0 falls from standing); bias compensation 8.8 deg (standing kicks).
- Ramp: the robot physically crossed in most failed stages; the executor could not tell. The final logic: lock only a
  STATIONARY point (the same world point in two consecutive outputs while walking; look-ahead points move with the robot),
  not while climbing; completion = lock arrival + a full-turn confirmation with no further point + the IMU climb seen
  (seen in 29 / 29 real crossings; the descent only in 11 / 29). Plus the asymmetric view filter (18 / 28 deg).

**Decision D12 (prompt rule): course is not collected.** The ramp stage stayed at 62-78 % over four batches after the 1-hour
fix window (02:30-03:30). The final dataset has single_flag, two_flags and flag_then_kick (weights 0.15 / 0.15 / 0.2 ->
30 / 30 / 40 %). No ramp sub-instruction has data. Flag success outside course: 91-97 %; kick 58-69 % (decided on the full
data at export).

Other checks:
- Determinism: the same seeds recorded twice give identical steps / executor logs and identical labels (up to NaN == NaN).
- Label audit on a 20-episode batch (`scripts/audit_dataset.py`): A1-A6 pass; the independent re-render (scene rebuilt from
  the seed, world camera at the frame's T_world_cam / K) puts 54 / 56 label points on walkable ground and 2 on the ball
  (ball points), 0 elsewhere. Mosaic: label points sit on the floor in front of the flags / on the ball.
- Speed: ~400 episodes / h per worker process (sim ~7-10x real time incl. rendering + labelling); 4 workers ~1500-1600 / h.
  Disk ~6 MB per episode (non-course). RSS ~1.0-1.5 GB per worker (+~300 MB per scene in a process: workers restart
  every 2 episodes). 14.8 GB RAM: 4 collection workers + a training run fit with the 2 GB guard.
- Collection target: 100 + 100 held-out episodes first, then up to 3000 train episodes or 08:30.

## Phase D: batch collection + model line (03:19-)

Collection: `scripts/collect.py` from the frozen worktree `~/roboduck_collect` (commit a4c5ec9), 4 workers, templates
single_flag / two_flags / flag_then_kick, held-out splits first (100 + 100), then train. ~1500-1750 episodes / h
(less while a training run shares the CPU). Frozen-code stage rates on the first 1100 episodes: flag ~95 %, kick ~70 %,
wait 100 %.

Model line (vla_train):
| run | data | training | held-out latest frames: patch hit / within 1 patch / pixel p50 / p95 / skill acc | closed loop |
|---|---|---|---|---|
| v0_scratch | gate / test runs (mixed code versions) | 12 min, 717 steps | 0.22 / 0.65 / 17.1 / 77 / 0.898 (3000 frames) | single_flag layout holdout 14/20 (ideal 19/20), skill agreement 86.9 % |
| v1_n650 | vla_v1 train, 655 episodes (100 k frames) | 15 min, 878 steps | 0.25 / 0.75 / 13.1 / 54 / 0.918 (4000 frames) | layout holdout, model driving: single_flag 16/20, two_flags 11/20 (flag stages 26/35), flag_then_kick 7/20 (flag 13/20, kick 7/13); failures mostly false arrivals (11) and search timeouts (7); skill agreement 87.1 % (4388 decisions) |
| v2_n1300 | vla_v1 train, ~1300 episodes (197 k frames) | 15 min, 910 steps | 0.26 / 0.76 / 12.8 / 45 / 0.920 (4000 frames) | - |

Training is limited by the data loader (augmentation ~34 ms / sample on the CPU, 2 loader processes while the
collection runs): ~1 step / s at batch 64.

v1 closed-loop failure analysis (`outputs/vla_eval/v1_n650`, 4388 driving decisions): the largest confusion is "ideal says
turn_right (target / path not in the picture), model says go_to with a point" (427, 10 %); 8 of the 11 false arrivals ended
1.0-2.3 m from the flag, i.e. the executor locked such a hallucinated point and declared arrival; 3 ended on the mat's edge
(0.20-0.21 m from the centre). Point error vs the ideal point: p50 17.5 px in the lower image (near points), 12.2 px above.

### Phase D result: collection finished 06:10

- `outputs/datasets/vla_v1`: **3200 episodes** (layout holdout 100, appearance holdout 100, train 3000), 18.7 GB,
  1,431,212 labelled frames (all four streams). Templates in train: flag_then_kick 1198 / two_flags 911 / single_flag 891
  (the prompt's weights with course removed, renormalised: 40 / 30 / 30 %).
- Truth stage rates (frozen code, all 3200 episodes): **flag 96.6 %** (4154 stages; search timeout 73, false arrival 46,
  obstacle contact 22) -> gate 85 % passed; **kick 69.3 %** (1258; wrong direction 232, weak 86, misaligned 30, obstacle 25)
  -> gate 60 % passed, so kick frames are in the training filter (per the prompt's rule they would have been excluded
  otherwise); wait 100 % (343). Whole episodes ok 2673 / 3200.
- Full audit (`vla_v1/audit/audit.md`): A1-A6 all pass on all 3200 episodes.
- Export (`vla_v1/export`): `samples_train.parquet` 447,854 rows under the default filter (stream fixed or latest,
  train_mask, stage_ok); holdouts 15,431 / 15,813; `contract.json` (v1, sha256 3a591cd3...), `stats.json`
  (kick_gate_passed true). Reading smoke test (`vla_train/smoke_read.py`, 2000 per split, augmentation on for train):
  0 problems.
- **Incident 05:54**: the OOM killer killed a closed-loop worker (collection 4 workers + closed loop 4 workers + the
  test suite at once). The collection was not affected (its ledger has all 3200), but `multiprocessing.Pool` waited
  forever for the lost task (58/60 episodes). `run_vla.py` now waits for each result with a timeout and lists lost
  episodes in its report.

Training speed: the loader was the bottleneck (~1 step/s at batch 64). Profiling: 39 ms / sample, of which ~30 ms in
the motion-blur warp maps (per-pixel Rodrigues in float64 for each of 9-19 exposure samples).
`duckrt.augment.motion` now computes one homography per column (K R(t) K^-1); output bit-identical to the old version
(kept as `motion_reference`, new test), 3x faster. `VLADataset` keeps its fields in numpy arrays and `train.py`
calls `gc.freeze()` before the loader forks, so 12 workers share the 450 k sample dicts (4.2 GB total). Result:
**~6.3 steps/s with 12 workers** (was ~1).

Ablation round 1 (`vla_train/runs/ablations/ablations.md`, 10 min each, slow loader, ~600 steps): attitude input
(camera / IMU / none) and frame stream (latest / sel_trunk_gyro / sel_camera_fk) all within noise of each other
(within-1-patch 0.667-0.689); no_aug got 7827 steps in the same 10 min (no augmentation cost), so it is not comparable.
Round 2 repeats them at equal steps (4000) with the fast loader.

### Model line after the collection (06:23-07:06)

Ablation round 2 (`vla_train/runs/ablations_eq`, 4000 steps each, fast loader, same evaluation on both holdouts, latest
frames, 6000 samples) - finished before the interruption:

| variant | patch hit | within 1 patch | pixel p50 / p95 | skill acc |
|---|---|---|---|---|
| base (camera attitude, fixed + latest, augmentation) | 0.404 | 0.891 | 7.9 / 31.5 | 0.954 |
| att_imu (IMU pitch / roll as attitude input) | 0.407 | 0.888 | 7.9 / 31.7 | 0.953 |
| att_none (no attitude input) | 0.405 | 0.889 | 7.9 / 31.8 | 0.954 |

Closed loop, layout holdout, 20 scenes per template (model drives, same executor):

| model | single_flag | two_flags | flag_then_kick (flag / kick stages) | skill agreement with ideal |
|---|---|---|---|---|
| v1_n650 (aug, 878 steps) | 16/20 | 11/20 | 7/20 (13/20, 7/13) | 87.1 % |
| ablation no_aug (7827 steps, no augmentation) | 20/20 | 19/20 | 11/20 (20/20, 11/20) | 92.3 % |
| ablation_eq base (aug, 4000 steps) | 20/20 | 18/20 | 11/20 (19/20, 11/19) | 90.8 % |

no_aug on the appearance holdout: 19/20, 15/20, 13/20 (flag 18/20, kick 13/18); agreement 92.5 %.
Training steps were the main lever (v1 -> 4000 steps); augmentation costs little at equal steps (offline 0.891 vs
no_aug's 0.910 at twice the steps), so the final model keeps it (needed for the real camera).

Kick failures in model-driven runs: weak kicks happen when the true ball is >= 0.115 m ahead at the trigger (foot
short) - the same mechanism as the oracle's weak kicks; the executor detects the ball once after the look-down and walks
the rest on odometry, and in model-driven runs the robot stops farther away (estimate error at the trigger p90 5-8 cm vs
3.6 cm for the oracle). Fix to try next: detect again at kick_stop before triggering.

### Interruption 07:06 - 14:04

At 07:06:21 a memory measurement I started (`from_export` of the whole train table: all 1.3 M rows x 38 columns as
Python dicts, 6.1 GB) ran next to the ablation trainer (main + 12 loader workers). The kernel OOM killer killed the
measurement, and **systemd-oomd** (memory pressure of user@1000.service 58 % > 50 %) killed `gnome-session-monitor`,
which ended the GNOME session: the terminal and everything in its cgroup died - Claude Code and the ablation run
(`setsid nohup` does not leave the cgroup). No reboot; found at 13:59. Lost: ablation no_aug (2500 / 4000 steps), four
ablations not started, phases E and F not started; the 11:32 deadline passed. The data, exports, audit, closed-loop
results and commits up to 7c02f4c were intact.

Fixes: `from_export` filters in arrow and keeps only the needed columns (peak 3.9 GB, same 447,854 rows); long jobs run
as a transient user service with a memory cap (`systemd-run --user --unit=roboduck-phaseE -p MemoryMax=11G
outputs/overnight/phaseE.sh`), outside the terminal's cgroup. Phase E restarted 14:04 (the user said to continue).

## Phase E: final model (14:04-14:50)

`outputs/overnight/phaseE.sh` as the user service `roboduck-phaseE` (MemoryMax 11G).

**Training** (`vla_train/runs/final`): `train.py --export vla_v1/export/samples_train.parquet` (447,854 rows: streams fixed
+ latest, train_mask, stage_ok; kick frames included because the kick gate passed), 35 min, batch 64, 14 loader workers,
augmentation on, camera attitude input, AdamW 3e-4 with time-based cosine: **12,114 steps**. Frozen DINOv2-S/14 +
CLIP ViT-B/32 text table, 2.49 M trainable parameters (structure as agreed).

**Offline, both holdouts** (`runs/final/eval_holdout.json`, all 8928 latest-stream frames under the default filter;
`eval_holdout_fixed.json`: 12,000 fixed-stream frames, same numbers within 0.01):

| metric | value |
|---|---|
| patch hit / within 1 patch (3531 frames with a point) | 0.514 / 0.941 |
| pixel error p50 / p95 (model image, 224 px) | 5.9 / 23.1 px |
| ground error of the point, p50 / p95, by camera distance | <0.5 m 3.1 / 28 cm; 0.5-1 m **3.4 / 9.5 cm** (3041); 1-2 m 2.3 / 17 cm |
| skill accuracy | 0.973 |
| per skill precision / recall | go_to 0.95 / 0.98; turn_right 0.99 / 0.97; stand 1.00 / 1.00; approach_kick_left 0.95 / 0.97 |
| largest confusion | true turn_right -> go_to 144 / 5224 (2.8 %; v1: 10 %) |
| layout / appearance holdout | within 1 patch 0.952 / 0.931, skill 0.974 / 0.971 |
| shake multiplier 0.5-1 / 1-1.5 / 1.5-2 | within 1 patch 0.949 / 0.931 / 0.944 |
| template single_flag / two_flags / flag_then_kick | within 1 patch 0.949 / 0.933 / 0.945 |

**ONNX** (`runs/final/vla.onnx` + `text_table.npz`): 98.5 MB, max difference to torch 2.9e-5, CPU latency p50 28.9 ms /
p95 29.6 ms (this machine).

**Closed loop** (`outputs/vla_eval/final_{layout,appearance}_holdout/report.md`): the ONNX model replaces the ideal VLA,
same executor, same scenes, 20 per template; "ideal" = the ideal VLA on the same scenes (fresh run, its own random
latency / disturbances).

| split | template | model | ideal | model failures |
|---|---|---|---|---|
| layout | single_flag | 19/20 | 19/20 | search timeout 1 |
| layout | two_flags | 20/20 | 19/20 | - |
| layout | flag_then_kick | 13/20 (flag 18/20, kick 13/18) | 11/20 (flag 20/20, kick 11/20) | kick weak 5, false arrival 1, search timeout 1 |
| appearance | single_flag | 20/20 | 20/20 | - |
| appearance | two_flags | 16/20 (flag 33/37) | 18/20 (flag 38/40) | search timeout 2, obstacle contact 2 |
| appearance | flag_then_kick | 10/20 (flag 19/20, kick 10/19) | 13/20 (flag 19/20, kick 13/19) | kick direction 6, kick weak 2, search timeout 1, obstacle 1 |
| **all** | | **98/120 (82 %)** | **100/120 (83 %)** | |

Skill agreement with the ideal VLA on the driving frames: 94.5 % (layout, 4303 decisions), 94.7 % (appearance, 4788).
Flag stages: model 149/157 (95 %) vs ideal 154/159 (97 %). Kick stages: model 23/37 (62 %) vs ideal 24/39 (62 %): the kick
(executor + kick policy) limits flag_then_kick for both.

**Visualisation** (`vla_train/runs/final/viz/*.mp4`, 6 held-out episodes, 2 per template; `viz_closed_loop_failures/`,
4 failed closed-loop episodes): model image | softmax heat map over the 16 x 16 patches, model point (red cross), label
point (green circle), predicted / true skill, p_point, phase, sub-instruction. Skill agreement per video 0.86-0.99.

## Phase F: ablations and wrap-up (14:50-15:40)

Equal-step ablations (`vla_train/runs/ablations_eq/ablations.md`; 4000 steps, batch 64, each evaluated on 6000 held-out
frames of its evaluation stream; one seed each, so differences below ~0.01 are noise):

| variant | patch hit | within 1 patch | pixel p50 / p95 | skill acc | within 1 patch by shake 0.5-1 / 1-1.5 / 1.5-2 |
|---|---|---|---|---|---|
| base (camera attitude, fixed + latest, augmentation, all 3000 episodes) | 0.404 | 0.891 | 7.9 / 31.5 | 0.954 | 0.91 / 0.87 / 0.89 |
| att_imu | 0.407 | 0.888 | 7.9 / 31.7 | 0.953 | 0.90 / 0.87 / 0.89 |
| att_none | 0.405 | 0.889 | 7.9 / 31.8 | 0.954 | 0.91 / 0.87 / 0.89 |
| no_aug | 0.425 | 0.901 | 7.8 / 29.5 | 0.962 | 0.92 / 0.89 / 0.89 |
| stream_sel_tg (train + eval on trunk-gyro-selected frames) | 0.403 | 0.904 | 8.2 / 27.0 | 0.964 | 0.92 / 0.90 / 0.90 |
| stream_sel_fk (train + eval on camera-FK-selected frames) | 0.421 | 0.902 | 7.8 / 30.0 | 0.957 | 0.92 / 0.89 / 0.90 |
| data_25pct (first 750 train episodes) | 0.397 | 0.897 | 8.1 / 28.9 | 0.957 | 0.91 / 0.88 / 0.90 |
| data_50pct (first 1500) | 0.385 | 0.892 | 8.3 / 30.1 | 0.957 | 0.92 / 0.87 / 0.89 |

Reading:
- The attitude input adds nothing measurable in sim (the image already shows the horizon); it stays because the real
  camera's mount differs per robot (placeholder residuals).
- Augmentation costs ~0.01 on clean sim frames; it is there for the real camera (blur, rolling shutter, compression), so
  the final model keeps it. Shake bins differ by at most 0.04 in every variant.
- Frame selection: models trained and evaluated on selected (sharper) frames score ~0.01 higher; the default stays the
  latest frame (Mo's decision), the selection metrics remain recorded.
- Data size: at 4000 steps (256 k samples seen) 750 episodes are as good as 3000. Steps, not data, limited the night's
  models (metrics vs steps: 878 steps 0.75, 4000 steps 0.89, 12,114 steps 0.94 within 1 patch).

Wrap-up checks (15:00): data_collect_sim tests 85 passed, vla_train tests 3 passed; XL330 quick accept identical to
`baseline_quick` after phases A, C, D and F (`outputs/overnight/xl330_*`). Commits local only, not pushed; dataset and
weights are not in git (`outputs/` and `vla_train/runs`, `artifacts` ignored).

## Afternoon 2026-11-28 (user: continue with the next steps)

### Kick re-check before the trigger: tried, OFF by default

`executor.kick.recheck`: standing at the stop, look down again (head_cmd), detect, kick only on a fresh in-window
detection; otherwise back off to 0.30 m and approach again; a second miss returns the stage to the VLA. A/B on the same
60 flag_then_kick seeds (7000-7059, `outputs/kick_recheck`):

| arm | kick stage ok | weak | misaligned | direction |
|---|---|---|---|---|
| off (stop_x 0.10, as collected) | 38/59 (64 %) | 4 | 1 | 13 |
| on, first version (turn / step in from 0.1-0.2 m) | 32/59 (54 %) | 6 | 6 | 12 |
| on, back off to 0.30 m and re-approach | 36/59 (61 %) | 6 | 3 | 11 |
| off, stop_x 0.085 | 31/59 (53 %) | 9 | 6 | 10 |
| on, stop_x 0.085, second miss -> VLA | 21/59 (36 %) | 8 | 4 | 11 (+ obstacle 11) |

The re-detection is accurate (estimate vs truth at the trigger ~1 cm), but the weak kicks come from the walk-in pushing
the ball (the re-check finds it at 0.18-0.40 m after the walk); backing off / re-approaching pushes it more, and stopping
closer is worse. Kept in the code, `recheck: false`. The kick's real limits: the walk-in touches the ball, and the shot
direction (approach within 25 deg of the shot line + kick spread vs the 30 deg gate). Both need the executor to see the
goal or a slower final approach - not done.

### Ramp crossing fixed (course gate passes)

All failed ramp stages of the night's course gates (18 of 51) had the robot standing beside one end of the ramp, |lateral|
0.3-0.7 m, never crossed: heading for the alignment point the ramp is under / behind the camera ("target not visible"),
facing the ramp the path is off-screen -> no output for a full turn -> search timeout. The scene generator's view filter
exempted every route point within 0.6 m of any ramp corner, i.e. exactly there. Now (`randomize.yaml view_ramp_*`) the ramp
counts as seen only through outline / axis points >= 0.45 m away (nearest visible ground standing), and only the 0.3 m
around the alignment point are exempt. `max_attempts` 1000 -> 3000 (10 % of course seeds needed more; seeds that
succeeded before give the same scene). Course gates, 40 new seeds each (`outputs/ramp_fix/gate1`, `gate2`):

| gate | cross_ramp (80 %) | flag (85 %) | kick (60 %) |
|---|---|---|---|
| night gateC_course / course2 | 67 % / 62 % | 83 % / 65 % | 69 % / 56 % |
| gate1 (re-check still on) | **27/30 (90 %)** | 39/47 (83 %) | 11/25 (44 %) |
| gate2 (re-check off) | **33/37 (89 %)** | 46/52 (88 %) | 12/30 (40 %) |

Kick in course stays below its gate (obstacle contacts with other flags' poles / the goal frame in the denser layouts,
weak / direction as above): per Mo's rule course is collected and its kick frames are not trained (its export's
`kick_gate_passed` false; `train.py` applies each export's own gate).

### Second fix: line-of-sight checks ignore the robot's own footprint

The first course collection (16:15-16:35, 122 held-out episodes, set aside as `outputs/datasets/_course_try1_old_code`) had
cross_ramp 90 %, but the stage AFTER the crossing failed often: flag after cross_ramp 73 % (false arrival 10, search
timeout 9) vs 87 % otherwise. Rebuilding one case offline (`layout_holdout_s1000035`): the robot stood beside the ramp
end, the target flag in view (~500 px), the path free in the nav grid, but every look-ahead point failed the straight-line
check - the ramp side band's corner lay 0.07-0.15 m from the robot, i.e. under its own body. `nav.Grid.line_free` now
ignores blocked cells within `ideal_vla.los_start_skip_m` = 0.16 m of the robot. Same seeds, before -> after
(`outputs/ramp_fix/base_*` vs `gate3_*`):

| template (40 seeds) | before | after |
|---|---|---|
| course | cross_ramp 81 %, flag 82 %, kick 44 % | **cross_ramp 92 %, flag 85 %, kick 63 %** (all gates pass) |
| two_flags | flag 92 % | flag 95 % |
| flag_then_kick | flag 98 %, kick 79 % | identical (the change does not touch these scenes) |

Tried and reverted: a stricter "stationary point" lock test (1.2 s window, point shift <= 0.4 x robot travel). It cut
course false arrivals 5 -> 2 but let the path end / the ball leave the picture before the lock (flag_then_kick flag 98 ->
88 %, kick 79 -> 66 %; `outputs/ramp_fix/gate3stat_*`).

### Course collection (running, restarted 16:55 with the fixed code)

`collect.py --root outputs/datasets/vla_v1_course --holdout 100 --train-max 3000 --workers 4 --templates course`, from the
frozen worktree `~/roboduck_collect` at 520e4b1, as user service `roboduck-course` (MemoryMax 10G); stop with
`systemctl --user stop roboduck-course` (resumable). ~450-530 episodes / h,
~17 MB each; about 30 % of course episodes are ok end to end (4-5 stages), so the failure alarm now counts the last 60
STAGE outcomes. Seeds without a valid scene are skipped; lost workers no longer hang the run.

Zero-shot baseline: the final model (no ramp data) on 20 course layout-holdout scenes: cross_ramp 0/19, 0/20 episodes;
the ideal VLA on the same scenes 18/19 crossings, 8/20 episodes (`outputs/vla_eval/final_course_layout`).

### Intermediate combined model and where the work stopped (20:20, user: stop safely)

**Course data**: `outputs/datasets/vla_v1_course`, collection PAUSED at 1214 ledger entries (holdouts 100 + 100 done, train
~1014); stage rates so far: cross_ramp 91.7 %, flag 85.1 %, kick 56 % (below its gate -> course kick frames excluded from
training). Resume (same command, the ledger skips finished seeds):

    M=~/Microduck-build-tutorial-main/data_collect_sim
    systemd-run --user --unit=roboduck-course -p MemoryMax=10G --working-directory=$HOME/roboduck_collect/data_collect_sim \
      --setenv=HOME=$HOME --setenv=MUJOCO_GL=egl bash -c "exec $M/.venv/bin/python scripts/collect.py \
      --root $M/outputs/datasets/vla_v1_course --holdout 100 --train-max 3000 --workers 4 --worker-gb 2.0 --min-free-gb 2.5 \
      --templates course >> $M/outputs/course_collect.log 2>&1"

(the frozen worktree `~/roboduck_collect` is at 520e4b1; move it to the commit you want first.)

**Model `vla_train/runs/v2_course_n1000`** (vla_v1 + 1000 course train episodes, 798 k samples, 35 min, 13,608 steps;
`outputs/phaseG.sh`, log `outputs/phaseG_n1000.log`): offline on all four holdouts within 1 patch 0.881, skill 0.938 (course
frames 0.860 / 0.926; single / two / ftk 0.95 / 0.93 / 0.94). Closed loop: other templates fine (layout holdout single 20/20,
two 18/20, ftk 9/20 - kick), but **course 0/40, cross_ramp 0/32** (ideal on the same scenes 33/36).

**Diagnosis**: the robot does cross (true progress past the exit, IMU climb and descent seen), then the ramp stage's
completion asks the VLA: lock the exit point, turn a full circle, done if no further point. Turning, the ramp comes into view
BEHIND the robot; the ideal VLA knows it has crossed (privileged path) and says turn_right, but the image is the same as
looking at the ramp before the crossing (the ramp is symmetric) and the model says go_to the ramp (ideal turn_right ->
model go_to: 60-106 decisions per episode) -> the confirmation is released and the robot walks back over the ramp until the
150 s stage timeout. A memoryless VLA cannot resolve this; the stateful executor must.

**Planned fix (not implemented)**: in the executor, remember the odometry position where the IMU saw the climb; after the
robot is >= 1.2 m from it, ignore VLA points pointing back towards it (+-60 deg), also during the confirmation turn; and
complete the stage when the robot is >= 1.9 m (straight-line odometry) from the climb point, flat, and the VLA has nothing
to follow (search turn). Checked offline on 300 oracle crossings: IMU-only completion is NOT safe (false climbs before the
ramp in ~5-10 %, descent seen in only 147 / 300, ~8 % would complete on the ramp), hence the "nothing to follow" condition
and keeping lock + confirmation as the main path. Then: closed loop of v2_course_n1000 on the 20 + 20 course holdouts with
the fix, course + ftk + two_flags oracle gates (regression), resume the collection, final combined training.

### Night 2 (22:30-): ramp completion fixed in the executor, collection resumed

Implemented the planned fix (commit 33fd57a, `executor.ramp.back_filter_m / back_cone_deg / crossed_m /
crossed_flat_walk_m`): the executor remembers where the IMU saw the climb; >= 1.2 m from it, VLA points within 60 deg of the
direction back there are ignored (also during the completion turn); when the VLA has nothing to follow, the stage is done if
the robot is flat, >= 1.9 m from the climb and has walked >= 0.3 m straight on flat ground since the ramp (without the last
condition the oracle completed 2 / 36 crossings early: a false climb before the ramp + turning on the descent, which reads
flat when facing across the slope).

| check (same seeds) | before | after |
|---|---|---|
| v2_course_n1000 closed loop, course layout holdout | cross_ramp 0/19, episodes 0/20 | cross_ramp 12/19 and 10/19 (two runs), episodes 4/20 |
| v2_course_n1000, course appearance holdout | cross_ramp 0/13, episodes 0/20 | 7/14, 4/20 (first version; the rerun was cut by a power loss) |
| skill agreement with the ideal (course) | 74-75 % | 85-89 % |
| oracle course gate (40 seeds) | cross_ramp 92 %, flag 85 %, kick 63 % | 89 %, 85 %, 66 % |
| oracle flag_then_kick / two_flags | 98 % + 79 % / 95 % | identical |

Remaining model failures on course are mostly search timeouts (target not found after a stage change) and a few falls.

Power: the machine went down at 23:13:53 with no shutdown sequence and no OOM / kernel error; the battery was at 36 % and
charging afterwards - most likely the battery ran out (adapter unplugged, or full CPU + GPU load drawing more than it
supplies). Long runs need the adapter connected.

Collection resumed 23:18 from 1214 episodes with 33fd57a (episodes before it were collected with the previous executor;
the ideal VLA never points back over the ramp, so its trajectories differ only in rare completions). A follow-up service
runs `outputs/phaseG.sh` with RUN=runs/v3_final when the collection ends (export, 35 min combined training, evaluation,
ONNX, closed loop on both course holdouts + the other templates).

### Night 2, continued (02:59-): course data complete, final combined model, executor walk-out

**Course collection finished 02:59**: `outputs/datasets/vla_v1_course`, 3200 ledger entries (train 2999 exported + layout
holdout 100 + appearance holdout 100), 3.6 M labelled frames, 54 GB; 1.10 M training rows under the default filter. Kick
gate 1305 / 2381 = 54.8 % < 60 % -> course kick frames are not trained (`export/stats.json kick_gate_passed false`; the
kick is taught by vla_v1, whose kick gate passed).

**Export OOM (03:01)**: the follow-up service died in the course export at its 11 GB cap (the exporter kept one Python dict
per frame: 3.6 M dicts). `scripts/export_dataset.py` now moves rows into Arrow tables every 20 k rows (peak < 3 GB, 50 s);
restarted 03:03. `scripts/audit_dataset.py` likewise keeps a bounded uniform reservoir of label points instead of all.

**`vla_train/runs/v3_final`** (vla_v1 + all course train episodes, 1,493,560 samples, 35 min, ~15.7 k steps; log
`outputs/phaseG_final.log`):

| | v2_course_n1000 (1000 course eps) | v3_final (2999 course eps) |
|---|---|---|
| offline, all four holdouts (16 k): within 1 patch / patch hit / skill acc | 0.881 / - / 0.938 | 0.879 / 0.435 / 0.939 |
| closed loop course layout holdout (executor 33fd57a): episodes, cross_ramp | 4/20, 10/19 | 3/20, 10/19 |
| closed loop course appearance holdout | 4/20, 7/14 | 1/20, 5/15 |
| layout holdout single / two / flag_then_kick (episodes) | 20 / 18 / 9 of 20 | 20 / 18 / 13 of 20 |

Three times the course data did not move the offline numbers at 35 min (compute-limited, as the ablations said).

**Model course failures (v2 + v3, 40 + 40 episodes)**: half are `cross_ramp: search_timeout` AFTER a crossing that the
truth gate accepts (`max_u > L - 0.05`): the model stops 0.1-0.3 m past the exit (nothing visible to follow), search-turns in
place, and the executor's odometry completion never fires - it needs 0.3 m of straight flat walking, and the ramp state was
only updated while walking, so a turn started at the foot of the descent kept "on the ramp" latched. Others: no ramp found
(robot beside the ramp foot), falls when the next stage's points lead along the ramp's side edge (|lateral| 0.3-0.39 m on a
0.6 m ramp), obstacle contacts.

**Executor walk-out** (experiment worktree `~/roboduck_exp`, `executor.ramp.walk_out*`): after a fruitless search turn in
`cross_ramp`, off the ramp and >= 1.3 m from the climb, face away from the climb point and walk straight until the crossing
condition holds; the ramp state is also updated while turning.
- v1 (at once, distance from the commanded speed, <= 0.6 m): v3_final course 4/40 -> **10/40** episodes, cross_ramp 15/34 ->
  22/34 (layout 4/20, 11/19; appearance 6/20, 11/15); oracle course gate still passes (cross_ramp 31/36 = 86 % vs 32/36,
  flag 86 %, kick 62 %), but 3 oracle crossings that completed by lock + confirmation before now timed out: the walk-out
  started before the oracle had searched, and at vx 0.15 the robot moves ~0.07 m/s, so the 0.6 m "walked" were 0.3 m and it
  stopped ~1.8 m from the climb (< crossed_m 1.9).
- v2 (kept, commit 075f2ec): starts after 5 s of search, distance from odometry, walks until crossed (<= 0.8 m).
  v3_final course: cross_ramp **24/34** (v1 22/34, without 15/34), episodes 6/40 (layout 3/20, appearance 3/20; the
  episode count is dominated by the later stages: kick 6/17, falls 7); oracle course gate on the same 40 seeds as before:
  cross_ramp 32/36 = 89 % (before 89 %), flag 87 %, kick 63 %, 19/40 episodes (before 19/40) - no regression.
  Remaining course failures of the model: falls at the ramp's side edges or on the slope during in-place turns (7 / 40;
  the executor has no ramp memory outside the cross_ramp stage - not attempted this late), search timeouts, obstacle
  contacts, kicks.

**`vla_train/runs/v4_ft`**: v3_final continued for 60 min (`--init runs/v3_final/model.pt --lr 1.5e-4`, 25,242 steps;
`outputs/phaseH.sh`, log `outputs/phaseH.log`). Offline, all four holdouts (16 k): within 1 patch **0.899** (v3 0.879),
patch hit 0.486 (0.435), pixel p50 / p95 5.96 / 35.9 (7.03 / 40.1), skill 0.946 (0.939). CPU ONNX 34.5 ms (machine busy).

**Walk-out v3 (kept, commit 0a81647)**: v2 counted the odometry PATH while walking out, which the sideways gait sway
roughly doubles: v4_ft robots stopped 1.70-1.87 m from the climb (< crossed_m 1.9) and timed out. Now the straight-line
odometry displacement from the walk-out start (<= 0.8 m). v4_ft course: cross_ramp 18/35 -> **27/36**; oracle course gate
(same 40 seeds): cross_ramp 33/36 = **92 %**, flag 85 %, kick 63 %, 19/40 episodes (no regression).

**Acceptance evaluation (final executor, all four templates, first 20 seeds of both holdouts = 160 scenes)**,
`outputs/final_eval.sh`, `outputs/vla_eval/accept_{v3_final,v4_ft}_{layout,appearance}_holdout` (the ideal VLA ran in the
v4_ft directories; its episodes do not depend on the model), table: `scripts/vla_eval_table.py`:

| | single_flag | two_flags | flag_then_kick | course | all |
|---|---|---|---|---|---|
| v3_final | 40/40 | 36/40 | 26/40 | 5/40 | **107/160** |
| v4_ft | 39/40 | 35/40 | 22/40 | 6/40 | 102/160 |
| ideal VLA | 39/40 | 36/40 | 24/40 | 16/40 | 115/160 |

Course stages, v3_final / ideal: flag 71 % / 74 %, cross_ramp 76 % / 94 %, kick 28 % / 67 %. Non-course templates: model
102/120 vs ideal 99/120. Repeated runs of the same seeds mostly reproduce (v4_ft's non-course results were identical under
two executors; v3_final's two_flags appearance gave 19 then 18).

**Release: `vla_train/runs/release -> v3_final`** (better in closed loop; v4_ft is better offline: 0.899 vs 0.879 within
1 patch). The first attempt to run v3_final after v4_ft in one unit was OOM-killed at its 10 GB cap when the second pool
started while the first was still shutting down; rerun alone with 11 GB.

**Course dataset audit** (`vla_v1_course/audit`): first run OOM at 3 GB (the A5 re-render of 200 frames: one simulator per
sampled episode); with 80 re-rendered frames (`audit_reseg80/`): A1, A3, A4, A6 pass; A2 1 frame of 3.6 M (target_uv
float32-rounded onto a patch boundary, v = 195.5: stored row 13 offset 0.9999998 vs re-encoded row 14 offset 0 - the same
pixel within 3e-6 px); A5 2 / 76 "other" (a ramp rail, the goal's back: label pixels at object edges, where the audit's
re-render camera, which ignores roll, can miss by a pixel) > its 2 % limit; vla_v1 had 2 / 196. Re-run with 200 frames at
5 GB (`audit/`): A2 the same 1 frame; A5 5 / 192 "other" (2.6 % > 2 %) - 4 ramp rails + the goal back, all near the
image edge; 4 of them have a camera roll of 5-17 deg, which the audit's roll-free re-render camera displaces by 8-30 px
there (an audit limitation), the fifth (roll 0.15 deg) is a genuine 1-px edge case next to a rail. Recording-time labels
pass the ideal VLA's own segmentation check. Threshold and logic unchanged: A5 reported as FAILED; suggested fix: render
A5 with the full camera orientation.

**Acceptance package**: `ACCEPTANCE.md` (Chinese), one-command demo `scripts/vla_demo.py` (closed loop + videos: head
camera | model heat map with model / ideal point | top view), `outputs/vla_demo/v3_final*`.
