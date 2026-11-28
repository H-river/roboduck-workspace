#!/usr/bin/env bash
# Combined model (non-course vla_v1 + course vla_v1_course): export the course data collected so far, train 35 min,
# evaluate offline (both datasets' holdouts), ONNX, closed loop on course holdouts (model + ideal) and the other templates.
# Run with the course collection PAUSED (memory): systemd-run --user --unit=roboduck-phaseG -p MemoryMax=11G ... phaseG.sh
set -euo pipefail
WS=$HOME/Microduck-build-tutorial-main
D1=$WS/data_collect_sim/outputs/datasets/vla_v1
D2=$WS/data_collect_sim/outputs/datasets/vla_v1_course
RUN=${RUN:-runs/v2_course}
cd $WS/data_collect_sim
echo "[G] $(date +%T) export course"
env -u PYTHONPATH uv run python scripts/export_dataset.py --root $D2
cd $WS/vla_train
echo "[G] $(date +%T) training $RUN"
env -u PYTHONPATH uv run python train.py --export $D1/export/samples_train.parquet $D2/export/samples_train.parquet \
    --val-export $D1/export/samples_layout_holdout.parquet $D1/export/samples_appearance_holdout.parquet \
                 $D2/export/samples_layout_holdout.parquet $D2/export/samples_appearance_holdout.parquet \
    --minutes 35 --batch 64 --workers 14 --eval-every 5000 --out $RUN
echo "[G] $(date +%T) offline evaluation"
env -u PYTHONPATH uv run python evaluate.py --ckpt $RUN/model.pt --data $D1 $D2 --max-n 16000 --out $RUN/eval_holdout.json
env -u PYTHONPATH uv run python export_onnx.py --ckpt $RUN/model.pt --bench
cd $WS/data_collect_sim
for SPLIT in layout_holdout appearance_holdout; do
  echo "[G] $(date +%T) closed loop course $SPLIT"
  env -u PYTHONPATH uv run python scripts/run_vla.py --onnx $WS/vla_train/$RUN/vla.onnx --split $SPLIT --templates course \
      --n 20 --root outputs/vla_eval/${RUN##*/}_course_$SPLIT --workers 6 --ideal
done
echo "[G] $(date +%T) closed loop other templates (layout holdout, model only; ideal: outputs/vla_eval/final_layout_holdout)"
env -u PYTHONPATH uv run python scripts/run_vla.py --onnx $WS/vla_train/$RUN/vla.onnx --split layout_holdout \
    --templates single_flag two_flags flag_then_kick --n 20 --root outputs/vla_eval/${RUN##*/}_layout_holdout --workers 6
echo "[G] $(date +%T) DONE"
