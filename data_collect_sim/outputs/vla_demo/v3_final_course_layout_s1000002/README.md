# VLA closed-loop demo (layout_holdout)

- model: `/home/jiamo/Microduck-build-tutorial-main/vla_train/runs/v3_final/vla.onnx`
- command: `scripts/vla_demo.py --templates course --seed-offset 2 --n 1 --out outputs/vla_demo/v3_final_course_layout_s1000002`

| episode | result | stages | video |
|---|---|---|---|
| course_s1000002 | OK | flag ok; cross_ramp ok; flag ok; kick ok | `videos/course_s1000002_OK.mp4` (351 decisions, heat map reproduces the logged skill on 351/351) |
