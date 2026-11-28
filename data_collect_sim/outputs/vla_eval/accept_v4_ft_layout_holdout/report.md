# Closed-loop VLA evaluation (layout_holdout, single_flag, two_flags, flag_then_kick, course, 20 scenes each)

- model: `/home/jiamo/Microduck-build-tutorial-main/data_collect_sim/../vla_train/runs/v4_ft/vla.onnx`; wall 507 s

- **model**, single_flag: episodes ok 20/20; flag 20/20; wait 1/1; failures {}
- **ideal**, single_flag: episodes ok 19/20; flag 19/20; wait 1/1; failures {'false_arrival': 1}
- **model**, two_flags: episodes ok 18/20; flag 37/39; wait 2/2; failures {'false_arrival': 1, 'search_timeout': 1}
- **ideal**, two_flags: episodes ok 19/20; flag 38/39; wait 2/2; failures {'false_arrival': 1}
- **model**, flag_then_kick: episodes ok 13/20; flag 20/20; kick 13/20; wait 2/2; failures {'kick_weak': 5, 'kick_misaligned': 1, 'search_timeout': 1}
- **ideal**, flag_then_kick: episodes ok 11/20; flag 20/20; kick 11/20; wait 2/2; failures {'kick_direction': 2, 'kick_weak': 5, 'obstacle_contact': 1, 'kick_misaligned': 1}
- **model**, course: episodes ok 4/20; flag 19/23; cross_ramp 16/20; kick 4/12; wait 1/1; failures {'obstacle_contact': 3, 'search_timeout': 9, 'false_arrival': 1, 'kick_misaligned': 1, 'fall': 1, 'kick_direction': 1}
- **ideal**, course: episodes ok 6/20; flag 19/26; cross_ramp 18/19; kick 6/12; wait 1/1; failures {'obstacle_contact': 4, 'search_timeout': 4, 'false_arrival': 3, 'kick_weak': 3}

Skill agreement with the ideal VLA on the driving frames: 92.5% (8435 decisions)
