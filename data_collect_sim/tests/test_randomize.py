"""duckrt.scene.randomize: determinism, splits, schema, colour classes, reachability."""

from __future__ import annotations

import json

import numpy as np
import pytest

from duckrt.scene.randomize import TEMPLATES, generate, jitter_color, load_cfg, split_of
from duckrt.scene.modules import load_palette


@pytest.mark.parametrize("template", TEMPLATES)
def test_deterministic_and_valid(template):
    a, b = generate(11, template), generate(11, template)
    assert json.dumps(a.meta(), sort_keys=True) == json.dumps(b.meta(), sort_keys=True)
    lay = a.layout
    assert set(lay) >= {"name", "arena", "arena_params", "robot_start", "modules"}
    assert all(set(m) >= {"id", "module", "pos", "yaw_deg"} for m in lay["modules"])
    assert len(a.reachability["paths"]) == len(a.stages) >= 1
    assert all(len(st["text"]) > 5 for st in a.stages)
    occ = np.array([[c == "1" for c in row] for row in a.reachability["occupancy_rows"]])
    assert occ.shape == tuple(a.reachability["shape"])


def test_different_seeds_differ():
    assert json.dumps(generate(1).layout, sort_keys=True) != json.dumps(generate(2).layout, sort_keys=True)


def test_splits():
    cfg = load_cfg()
    assert split_of(5, cfg) == "train"
    assert split_of(1_000_005, cfg) == "layout_holdout"
    s = generate(2_000_005, "single_flag")
    assert s.split == "appearance_holdout"
    hold = cfg["appearance"]["floor"]["checker_m"]["holdout"]
    assert s.layout["arena_params"]["checker_m"] in hold


def test_color_jitter_keeps_class():
    cfg, pal = load_cfg(), load_palette()
    classes = {c: pal[c] for c in cfg["appearance"]["color_classes"]}
    rng = np.random.default_rng(0)
    for c in ("red", "blue", "green", "yellow", "purple"):
        for _ in range(50):
            out = jitter_color(np.asarray(pal[c][:3]), rng, cfg["appearance"]["module_jitter"], classes, c)
            nearest = min(classes, key=lambda k: np.linalg.norm(np.asarray(classes[k][:3]) - np.asarray(out[:3])))
            assert nearest == c
