# Closed-loop VLA evaluation (layout_holdout, single_flag, two_flags, flag_then_kick, course, 20 scenes each)

- model: `/home/jiamo/Microduck-build-tutorial-main/data_collect_sim/../vla_train/runs/v3_final/vla.onnx`; wall 347 s

- **model**, single_flag: episodes ok 20/20; flag 20/20; wait 1/1; failures {}
- **model**, two_flags: episodes ok 18/20; flag 37/39; wait 2/2; failures {'false_arrival': 1, 'search_timeout': 1}
- **model**, flag_then_kick: episodes ok 12/20; flag 20/20; kick 12/20; wait 2/2; failures {'kick_direction': 3, 'kick_weak': 4, 'kick_misaligned': 1}
- **model**, course: episodes ok 2/20; flag 20/24; cross_ramp 13/19; kick 2/10; wait 1/1; failures {'search_timeout': 5, 'obstacle_contact': 2, 'false_arrival': 1, 'kick_weak': 1, 'timeout': 2, 'kick_direction': 4, 'fall': 3}

Skill agreement with the ideal VLA on the driving frames: 88.2% (8688 decisions)
