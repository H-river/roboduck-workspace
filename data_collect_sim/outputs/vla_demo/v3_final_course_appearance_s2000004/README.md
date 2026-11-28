# VLA closed-loop demo (appearance_holdout)

- model: `/home/jiamo/Microduck-build-tutorial-main/vla_train/runs/v3_final/vla.onnx`
- command: `scripts/vla_demo.py --templates course --split appearance_holdout --seed-offset 4 --n 1 --out outputs/vla_demo/v3_final_course_appearance_s2000004`

| episode | result | stages | video |
|---|---|---|---|
| course_s2000004 | OK | flag ok; cross_ramp ok; kick ok | `videos/course_s2000004_OK.mp4` (313 decisions, heat map reproduces the logged skill on 313/313) |
