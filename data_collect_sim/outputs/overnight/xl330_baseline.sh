#!/bin/bash
# XL330 baseline check: quick accept must equal outputs/acceptance/baseline_quick/report.md except the name/time line.
cd "$(dirname "$0")/../.."
tag=${1:-check}
out=outputs/overnight/xl330_$tag
env -u PYTHONPATH uv run python scripts/accept.py --walk walk_flat --stand walk_flat_2600 --kick kick --quick --out $out --workers 2 > $out.log 2>&1
diff <(grep -v -E '名称|时间' outputs/acceptance/baseline_quick/report.md) <(grep -v -E '名称|时间' $out/report.md) > $out.diff
if [ -s $out.diff ]; then echo "XL330 BASELINE DIFFERS ($out.diff)"; else echo "XL330 baseline identical"; fi
