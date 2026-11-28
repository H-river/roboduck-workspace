# Closed-loop VLA evaluation (appearance_holdout, single_flag, two_flags, flag_then_kick, course, 20 scenes each)

- model: `/home/jiamo/Microduck-build-tutorial-main/data_collect_sim/../vla_train/runs/v4_ft/vla.onnx`; wall 513 s

- **model**, single_flag: episodes ok 19/20; flag 19/20; wait 2/2; failures {'search_timeout': 1}
- **ideal**, single_flag: episodes ok 20/20; flag 20/20; wait 2/2; failures {}
- **model**, two_flags: episodes ok 17/20; flag 35/38; wait 3/3; failures {'search_timeout': 2, 'obstacle_contact': 1}
- **ideal**, two_flags: episodes ok 17/20; flag 37/40; wait 3/3; failures {'false_arrival': 1, 'search_timeout': 1, 'obstacle_contact': 1}
- **model**, flag_then_kick: episodes ok 9/20; flag 16/20; kick 9/16; wait 1/1; failures {'kick_direction': 3, 'false_arrival': 1, 'obstacle_contact': 2, 'kick_weak': 1, 'search_timeout': 4}
- **ideal**, flag_then_kick: episodes ok 13/20; flag 19/20; kick 13/19; wait 1/1; failures {'kick_direction': 3, 'false_arrival': 1, 'kick_weak': 3}
- **model**, course: episodes ok 2/20; cross_ramp 11/15; flag 16/25; kick 2/7; failures {'kick_direction': 2, 'forbidden_zone': 1, 'search_timeout': 7, 'fall': 1, 'obstacle_contact': 5, 'kick_weak': 1, 'timeout': 1}
- **ideal**, course: episodes ok 10/20; cross_ramp 16/17; flag 20/27; kick 10/12; failures {'search_timeout': 5, 'obstacle_contact': 2, 'kick_direction': 1, 'false_arrival': 2}

Skill agreement with the ideal VLA on the driving frames: 91.9% (8914 decisions)
