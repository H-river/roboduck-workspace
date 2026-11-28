#!/usr/bin/env bash
# Acceptance demo: the documented one-command run (8 episodes, all templates), then course scenes where the release
# succeeded in the acceptance evaluation (layout s1000002, appearance s2000004), to show a complete course as well.
set -uo pipefail
cd $HOME/Microduck-build-tutorial-main/data_collect_sim
export MUJOCO_GL=egl
echo "[D] $(date +%T) one-command demo"
env -u PYTHONPATH uv run python scripts/vla_demo.py
echo "[D] $(date +%T) course extras"
env -u PYTHONPATH uv run python scripts/vla_demo.py --templates course --seed-offset 2 --n 1 --out outputs/vla_demo/v3_final_course_layout_s1000002
env -u PYTHONPATH uv run python scripts/vla_demo.py --templates course --split appearance_holdout --seed-offset 4 --n 1 --out outputs/vla_demo/v3_final_course_appearance_s2000004
echo "[D] $(date +%T) DONE"
