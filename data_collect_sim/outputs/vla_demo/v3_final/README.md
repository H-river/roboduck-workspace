# VLA closed-loop demo (layout_holdout)

- model: `/home/jiamo/Microduck-build-tutorial-main/vla_train/runs/v3_final/vla.onnx`
- command: `scripts/vla_demo.py`

| episode | result | stages | video |
|---|---|---|---|
| single_flag_s1000000 | OK | flag ok | `videos/single_flag_s1000000_OK.mp4` (37 decisions, heat map reproduces the logged skill on 37/37) |
| single_flag_s1000001 | OK | flag ok | `videos/single_flag_s1000001_OK.mp4` (33 decisions, heat map reproduces the logged skill on 33/33) |
| two_flags_s1000000 | OK | flag ok; flag ok | `videos/two_flags_s1000000_OK.mp4` (71 decisions, heat map reproduces the logged skill on 71/71) |
| two_flags_s1000001 | OK | flag ok; flag ok | `videos/two_flags_s1000001_OK.mp4` (81 decisions, heat map reproduces the logged skill on 81/81) |
| flag_then_kick_s1000000 | FAIL kick_direction | flag ok; kick FAIL | `videos/flag_then_kick_s1000000_FAIL.mp4` (82 decisions, heat map reproduces the logged skill on 82/82) |
| flag_then_kick_s1000001 | OK | flag ok; kick ok | `videos/flag_then_kick_s1000001_OK.mp4` (77 decisions, heat map reproduces the logged skill on 77/77) |
| course_s1000000 | FAIL search_timeout | flag ok; cross_ramp FAIL | `videos/course_s1000000_FAIL.mp4` (164 decisions, heat map reproduces the logged skill on 164/164) |
| course_s1000001 | FAIL search_timeout | cross_ramp FAIL | `videos/course_s1000001_FAIL.mp4` (112 decisions, heat map reproduces the logged skill on 112/112) |
