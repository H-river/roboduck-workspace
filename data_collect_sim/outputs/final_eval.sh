#!/usr/bin/env bash
# Acceptance evaluation: model RUN (+ the ideal VLA unless IDEAL=0) on all four templates, both held-out splits, 20 scenes
# each, with the current executor.  RUN=v3_final [TAG=...] systemd-run --user --unit=roboduck-eval -p MemoryMax=11G ... final_eval.sh
set -uo pipefail
RUN=${RUN:-v3_final}
TAG=${TAG:-$RUN}
M=$HOME/Microduck-build-tutorial-main/data_collect_sim
cd $M
export MUJOCO_GL=egl
for SPLIT in layout_holdout appearance_holdout; do
  echo "[F] $(date +%T) $RUN $SPLIT"
  env -u PYTHONPATH .venv/bin/python scripts/run_vla.py --onnx $M/../vla_train/runs/$RUN/vla.onnx --split $SPLIT \
      --templates single_flag two_flags flag_then_kick course --n 20 --root outputs/vla_eval/accept_${TAG}_$SPLIT --workers 6 \
      $([ "${IDEAL:-1}" = 1 ] && echo --ideal) > outputs/vla_eval/accept_${TAG}_$SPLIT.log 2>&1
  grep -E "^- \*\*|agreement" outputs/vla_eval/accept_${TAG}_$SPLIT/report.md
done
echo "[F] $(date +%T) DONE"
