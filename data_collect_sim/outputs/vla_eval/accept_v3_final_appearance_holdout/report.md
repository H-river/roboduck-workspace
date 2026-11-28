# Closed-loop VLA evaluation (appearance_holdout, single_flag, two_flags, flag_then_kick, course, 20 scenes each)

- model: `/home/jiamo/Microduck-build-tutorial-main/data_collect_sim/../vla_train/runs/v3_final/vla.onnx`; wall 361 s

- **model**, single_flag: episodes ok 20/20; flag 20/20; wait 2/2; failures {}
- **model**, two_flags: episodes ok 18/20; flag 37/39; wait 3/3; failures {'search_timeout': 2}
- **model**, flag_then_kick: episodes ok 14/20; flag 18/20; kick 14/18; wait 1/1; failures {'kick_direction': 2, 'kick_weak': 2, 'search_timeout': 2}
- **model**, course: episodes ok 3/20; flag 14/24; cross_ramp 13/15; kick 3/8; failures {'forbidden_zone': 2, 'obstacle_contact': 2, 'kick_direction': 3, 'fall': 3, 'search_timeout': 5, 'false_arrival': 1, 'kick_weak': 1}

Skill agreement with the ideal VLA on the driving frames: 91.2% (8895 decisions)
