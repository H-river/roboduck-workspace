# VLA overview page

`index.html`: one page with data examples, the training pipeline, the model structure and the closed-loop results of the
released ONNX (v3_final), with 12 videos. Open it in a browser after cloning (fonts come from Google Fonts; without a
network the page falls back to system fonts).

| media | source |
|---|---|
| `v/data_*.mp4`, `img/still_*.jpg`, `img/augment.jpg` | `make_data_examples.py` on two training episodes (model image with the label + top view) |
| `v/single_flag_*`, `v/two_flags_*`, `v/flag_then_kick_*`, `v/course_s100000[01]_*` | `scripts/vla_demo.py` default run (`outputs/vla_demo/v3_final/`), not selected |
| `v/course_s1000002_OK.mp4`, `v/course_s2000004_OK.mp4` | `outputs/demo_run.sh` extras: two course scenes the model completed (picked; course rate is 5/40) |
| `img/poster_*.jpg` | first-view frames of the videos (ffmpeg) |

Numbers on the page come from `../../ACCEPTANCE.md`, `vla_train/runs/v3_final/{eval_holdout,metrics_val,onnx_export}.json`,
`log.jsonl` (loss curves, inlined) and the dataset `export/stats.json` files.
