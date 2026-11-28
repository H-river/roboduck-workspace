# course, walk-out

- 40 episodes, 19 fully ok; wall 205 s; sim 3719 s
- kick detection: privileged_noisy; drive frame: nosel; disturbance on; contract v1

## Per stage (truth; configs/oracle.yaml gates)

| stage | attempted | ok | rate | gate | pass | median time s | failures |
|---|---|---|---|---|---|---|---|
| cross_ramp | 36 | 33 | 92% | 80% | ✔ | 45.5 | forbidden_zone 1, obstacle_contact 2 |
| flag | 47 | 40 | 85% | 85% | ✔ | 21.1 | false_arrival 3, search_timeout 2, obstacle_contact 2 |
| kick | 30 | 19 | 63% | 60% | ✔ | 27.0 | kick_weak 2, kick_direction 3, kick_misaligned 2, obstacle_contact 3, search_timeout 1 |
| wait | 2 | 2 | 100% | - | - | 5.3 | - |

Goals (report only): 18 / 30 kick stages; ball peak speed / direction error of the kicked ones: 1.15 m/s 11°, 1.35 m/s 21°, 1.36 m/s 10°, 1.36 m/s 18°, 0.20 m/s 29°, 1.05 m/s 1°, 1.22 m/s 3°, 1.05 m/s 10°, 1.32 m/s 0°, 1.36 m/s 36°, 1.30 m/s 4°, 1.37 m/s 19°, 0.90 m/s 10°, 1.47 m/s 42°, 1.43 m/s 19°, 1.37 m/s 21°, 1.35 m/s 17°, 1.10 m/s 22°, 1.32 m/s 28°, 1.40 m/s 12°, 1.40 m/s 12°, 0.15 m/s 5°, 0.81 m/s 38°, 1.09 m/s 19°

Search (executor 'turn' segments): 236 segments, found the target in 218; duration median 5.5 s, p90 9.5 s, max 30.0 s; direction changes within a segment 0; net-turn reversals (1 s mean yaw rate) 60

## Episodes

| episode | ok | stages | events |
|---|---|---|---|
| train_s0008081_course | ✘ false_arrival | flag false_arrival 21.5s | curb_touch 1 |
| train_s0008084_course | ✘ forbidden_zone | cross_ramp forbidden_zone 36.9s | forbidden_zone 1 |
| train_s0008083_course | ✔ | cross_ramp ok 32.0s; flag ok 21.9s; kick ok 20.9s | kick_trigger 1 |
| train_s0008080_course | ✔ | flag ok 20.7s; cross_ramp ok 54.8s; flag ok 11.5s; kick ok 24.1s | curb_touch 2, kick_trigger 1 |
| train_s0008082_course | ✘ search_timeout | cross_ramp ok 38.1s; flag ok 31.2s; flag search_timeout 73.6s | curb_touch 2 |
| train_s0008085_course | ✔ | flag ok 44.1s; cross_ramp ok 58.8s; kick ok 34.3s | curb_touch 1, kick_trigger 1 |
| train_s0008086_course | ✔ | flag ok 22.6s; cross_ramp ok 43.7s; kick ok 36.4s | curb_touch 1, kick_trigger 1 |
| train_s0008089_course | ✘ kick_weak | cross_ramp ok 45.5s; flag ok 18.7s; kick kick_weak 17.0s | ball_touch 1, kick_trigger 1 |
| train_s0008090_course | ✔ | cross_ramp ok 38.1s; flag ok 21.7s; kick ok 21.8s | kick_trigger 1 |
| train_s0008088_course | ✔ | flag ok 19.0s; cross_ramp ok 57.4s; kick ok 27.0s | kick_trigger 1 |
| train_s0008087_course | ✘ search_timeout | flag search_timeout 89.0s | curb_touch 2 |
| train_s0008091_course | ✔ | flag ok 37.4s; cross_ramp ok 54.5s; kick ok 27.3s | pole_touch_target_flag 1, kick_trigger 1 |
| train_s0008093_course | ✘ obstacle_contact | flag ok 11.4s; cross_ramp obstacle_contact 10.8s | obstacle_contact 1 |
| train_s0008092_course | ✔ | flag ok 14.8s; cross_ramp ok 37.5s; flag ok 39.0s; kick ok 23.3s | kick_trigger 1 |
| train_s0008098_course | ✘ obstacle_contact | flag obstacle_contact 24.2s | obstacle_contact 1 |
| train_s0008095_course | ✘ kick_direction | flag ok 24.2s; cross_ramp ok 51.8s; flag ok 17.8s; kick kick_direction 38.7s | kick_trigger 1 |
| train_s0008097_course | ✔ | flag ok 24.2s; cross_ramp ok 50.8s; kick ok 47.8s | pole_touch_target_flag 1, curb_touch 1, kick_trigger 1 |
| train_s0008096_course | ✘ kick_misaligned | cross_ramp ok 65.8s; flag ok 43.4s; kick kick_misaligned 23.2s | curb_touch 1 |
| train_s0008094_course | ✔ | cross_ramp ok 48.8s; flag ok 25.3s; flag ok 17.5s; wait ok 6.2s; kick ok 44.6s | curb_touch 1, pole_touch_target_flag 1, kick_trigger 1 |
| train_s0008099_course | ✘ obstacle_contact | flag obstacle_contact 19.7s | obstacle_contact 1 |
| train_s0008104_course | ✔ | cross_ramp ok 37.6s; flag ok 10.6s; kick ok 23.1s | kick_trigger 1 |
| train_s0008100_course | ✘ kick_direction | flag ok 14.0s; cross_ramp ok 59.7s; kick kick_direction 35.4s | kick_trigger 1 |
| train_s0008103_course | ✔ | wait ok 4.4s; flag ok 12.2s; cross_ramp ok 52.9s; kick ok 23.3s | curb_touch 1, kick_trigger 1 |
| train_s0008106_course | ✘ false_arrival | cross_ramp ok 33.1s; flag false_arrival 11.9s | - |
| train_s0008102_course | ✔ | flag ok 37.3s; cross_ramp ok 50.8s; flag ok 52.9s; kick ok 37.9s | curb_touch 2, pole_touch_target_flag 1, kick_trigger 1 |
| train_s0008105_course | ✔ | cross_ramp ok 45.3s; flag ok 17.1s; flag ok 20.8s; kick ok 29.6s | kick_trigger 1 |
| train_s0008107_course | ✔ | cross_ramp ok 43.1s; flag ok 26.2s; kick ok 28.6s | curb_touch 1, kick_trigger 1 |
| train_s0008101_course | ✔ | cross_ramp ok 50.9s; flag ok 21.5s; kick ok 32.1s | kick_trigger 1 |
| train_s0008108_course | ✘ obstacle_contact | flag ok 12.2s; flag ok 25.5s; cross_ramp ok 36.9s; kick obstacle_contact 15.1s | ball_touch 1, obstacle_contact 1 |
| train_s0008109_course | ✘ kick_misaligned | flag ok 28.9s; cross_ramp ok 38.6s; kick kick_misaligned 18.1s | - |
| train_s0008110_course | ✔ | cross_ramp ok 60.3s; flag ok 23.5s; kick ok 23.0s | kick_trigger 1 |
| train_s0008111_course | ✘ false_arrival | cross_ramp ok 39.3s; flag false_arrival 12.3s | - |
| train_s0008112_course | ✘ search_timeout | flag ok 18.5s; cross_ramp ok 44.9s; kick search_timeout 82.4s | curb_touch 2 |
| train_s0008113_course | ✘ obstacle_contact | flag ok 36.5s; cross_ramp ok 58.7s; kick obstacle_contact 12.9s | ball_touch 1, obstacle_contact 1 |
| train_s0008114_course | ✘ obstacle_contact | flag ok 24.8s; cross_ramp ok 41.1s; kick obstacle_contact 10.7s | obstacle_contact 1 |
| train_s0008115_course | ✔ | cross_ramp ok 43.1s; flag ok 13.1s; kick ok 25.0s | kick_trigger 1 |
| train_s0008116_course | ✘ kick_weak | cross_ramp ok 48.9s; flag ok 19.2s; kick kick_weak 18.8s | ball_touch 1, kick_trigger 1 |
| train_s0008119_course | ✘ obstacle_contact | flag ok 11.6s; cross_ramp obstacle_contact 44.6s | curb_touch 1, obstacle_contact 1 |
| train_s0008118_course | ✘ kick_direction | flag ok 20.1s; cross_ramp ok 40.9s; kick kick_direction 19.1s | kick_trigger 1 |
| train_s0008117_course | ✔ | flag ok 11.3s; cross_ramp ok 74.4s; kick ok 18.7s | kick_trigger 1 |

## Labels

- labelled frames 40902, train (phase vla and stage ok) 21462, of which point_valid 10775
- train frames by skill: turn_right 10588, go_to 9416, approach_kick_left 1359, stand 99
