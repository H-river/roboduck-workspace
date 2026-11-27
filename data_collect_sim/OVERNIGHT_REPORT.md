# Overnight report (2026-11-28, unattended; T0 01:32 +08)

(Summary table at the top is filled in at the end; sections below are appended per phase.)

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
