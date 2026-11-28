#!/usr/bin/env bash
# Continue training v3_final (35 min) for MIN more minutes at a lower peak LR -> runs/v4_ft; offline evaluation, ONNX.
#   systemd-run --user --unit=roboduck-ft -p MemoryMax=11G ... phaseH.sh   (closed loop afterwards, separately)
set -euo pipefail
WS=$HOME/Microduck-build-tutorial-main
D1=$WS/data_collect_sim/outputs/datasets/vla_v1
D2=$WS/data_collect_sim/outputs/datasets/vla_v1_course
RUN=${RUN:-runs/v4_ft}
MIN=${MIN:-70}
cd $WS/vla_train
echo "[H] $(date +%T) fine-tuning runs/v3_final -> $RUN, $MIN min"
env -u PYTHONPATH uv run python train.py --export $D1/export/samples_train.parquet $D2/export/samples_train.parquet \
    --val-export $D1/export/samples_layout_holdout.parquet $D1/export/samples_appearance_holdout.parquet \
                 $D2/export/samples_layout_holdout.parquet $D2/export/samples_appearance_holdout.parquet \
    --minutes $MIN --batch 64 --workers 14 --eval-every 5000 --lr 1.5e-4 --init runs/v3_final/model.pt --seed 1 --out $RUN
echo "[H] $(date +%T) offline evaluation"
env -u PYTHONPATH uv run python evaluate.py --ckpt $RUN/model.pt --data $D1 $D2 --max-n 16000 --out $RUN/eval_holdout.json
env -u PYTHONPATH uv run python export_onnx.py --ckpt $RUN/model.pt --bench
echo "[H] $(date +%T) DONE"
