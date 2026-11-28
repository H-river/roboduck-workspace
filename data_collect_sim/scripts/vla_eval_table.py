"""Model vs ideal-VLA table from closed-loop evaluations (scripts/run_vla.py report.json files).

    uv run python scripts/vla_eval_table.py outputs/vla_eval/accept_v4_ft_layout_holdout outputs/vla_eval/accept_v4_ft_appearance_holdout
        [--model-only <other run roots ...> --label v3_final] [--ideal-from <runs with the ideal on the same seeds>]
Prints a markdown table per template: episodes ok and per-stage success, model / ideal, both splits pooled and per split.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

ORDER = ["single_flag", "two_flags", "flag_then_kick", "course"]
STAGES = ["flag", "cross_ramp", "kick", "wait"]


def load(roots):
    """-> {(who, template, split): [episode dicts]}"""
    out = defaultdict(list)
    for r in roots:
        rep = json.loads((Path(r) / "report.json").read_text())
        split = "layout" if "layout" in str(r) else ("appearance" if "appearance" in str(r) else "?")
        for e in rep["episodes"]:
            who, rest = e["episode_id"].split("_", 1)
            tmpl = rest.rsplit("_s", 1)[0]
            out[(who, tmpl, split)].append(e)
    return out


def rate(eps, kind=None):
    if kind is None:
        n, k = len(eps), sum(bool(e["ok"]) for e in eps)
    else:
        st = [s for e in eps for s in e["stages"] if s["kind"] == kind]
        n, k = len(st), sum(bool(s["ok"]) for s in st)
    return (k, n)


def fmt(kn):
    k, n = kn
    return "-" if n == 0 else f"{k}/{n} ({k / n:.0%})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--model-only", nargs="*", default=[], help="extra runs (model only) shown as another column")
    ap.add_argument("--label", default="other")
    ap.add_argument("--ideal-from", nargs="*", default=[], help="take the ideal-VLA episodes from these runs (same seeds and "
                    "executor: the ideal's episodes do not depend on the model) instead of the roots")
    a = ap.parse_args()
    d = load(a.roots)
    if a.ideal_from:
        d = {k: v for k, v in d.items() if k[0] != "ideal"}
        d.update({k: v for k, v in load(a.ideal_from).items() if k[0] == "ideal"})
    o = load(a.model_only) if a.model_only else {}
    splits = [s for s in ("layout", "appearance") if any(k[2] == s for k in d)]
    head = "| template | split | model episodes | ideal episodes |" + (f" {a.label} episodes |" if o else "") + " stages: model / ideal" + (f" / {a.label}" if o else "") + " |"
    L = [head, "|" + "---|" * (head.count("|") - 1)]
    tot = defaultdict(lambda: [0, 0])
    for t in ORDER:
        for sp in splits + ["both"]:
            sel = splits if sp == "both" else [sp]
            m = [e for s in sel for e in d.get(("model", t, s), [])]
            i = [e for s in sel for e in d.get(("ideal", t, s), [])]
            x = [e for s in sel for e in o.get(("model", t, s), [])]
            if not m and not i:
                continue
            if sp != "both":
                for who, eps in (("model", m), ("ideal", i), ("other", x)):
                    k, n = rate(eps)
                    tot[who][0] += k
                    tot[who][1] += n
            stg = "; ".join(f"{k} {fmt(rate(m, k))} / {fmt(rate(i, k))}" + (f" / {fmt(rate(x, k))}" if o else "")
                            for k in STAGES if rate(m, k)[1] or rate(i, k)[1])
            row = f"| {t} | {sp} | {fmt(rate(m))} | {fmt(rate(i))} |" + (f" {fmt(rate(x))} |" if o else "") + f" {stg} |"
            L.append(row)
    L.append(f"| **all** | both | **{fmt(tot['model'])}** | **{fmt(tot['ideal'])}** |" + (f" **{fmt(tot['other'])}** |" if o else "") + " |")
    print("\n".join(L))


if __name__ == "__main__":
    main()
