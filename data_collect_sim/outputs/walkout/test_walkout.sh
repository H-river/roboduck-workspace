#!/usr/bin/env bash
# Executor walk-out (v2: after 5 s of search, odometry distance, until crossed) after the ramp crossing (experiment worktree ~/roboduck_exp): model closed loop on the course holdouts
# (same seeds as phaseG's ${RUN}_course_* runs, which used the executor without walk-out) + oracle course gate (seeds as
# ramp_fix/back2_course: cross_ramp 89 %, flag 85 %, kick 66 %).
#   RUN=v3_final systemd-run --user --unit=roboduck-walkout -p MemoryMax=11G ... test_walkout.sh
set -uo pipefail
RUN=${RUN:-v3_final}
M=/home/jiamo/Microduck-build-tutorial-main/data_collect_sim
cd $HOME/roboduck_exp/data_collect_sim
export MUJOCO_GL=egl
P="env -u PYTHONPATH $M/.venv/bin/python"
O=/home/jiamo/Microduck-build-tutorial-main/vla_train/runs/$RUN/vla.onnx
for SPLIT in layout_holdout appearance_holdout; do
  echo "[W] $(date +%T) model $RUN walk-out course $SPLIT"
  $P scripts/run_vla.py --onnx $O --split $SPLIT --templates course --n 20 --root $M/outputs/vla_eval/${RUN}_walkout_course_$SPLIT \
      --workers 6 > $M/outputs/walkout/${RUN}_$SPLIT.log 2>&1
  grep -E "^- \*\*|agreement" $M/outputs/vla_eval/${RUN}_walkout_course_$SPLIT/report.md
done
if [ "${ORACLE:-1}" = 1 ]; then
  echo "[W] $(date +%T) oracle course gate"
  $P scripts/record_oracle.py --templates course --seeds 40 --seed-offset 8080 --workers 5 --root $M/outputs/walkout/oracle_course \
      --title "course, walk-out" > $M/outputs/walkout/oracle_course.log 2>&1
  tail -15 $M/outputs/walkout/oracle_course.log | grep -v -i "warn\|egl"
fi
echo "[W] $(date +%T) DONE"
