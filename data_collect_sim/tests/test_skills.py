"""configs/skills.yaml loads, validates, and keeps its frozen prefix."""

from __future__ import annotations

import copy

import pytest

from duckrt.config import ROOT
from duckrt.skills import FROZEN, SkillTableError, _skill, load_skills, validate, validate_structure

HD = (ROOT.parent / "third_party" / "Microduck-kissqy").exists()


def test_structure():
    t = load_skills(check_robot=False)
    assert t.names[:8] == list(FROZEN) and [s.id for s in t.skills] == list(range(8))
    assert t.robot == "hd1910"


@pytest.mark.skipif(not HD, reason="third_party/ not fetched")
def test_loads_hd1910_kick_right_unavailable():
    t = load_skills(robot="hd1910")
    assert t.by_name("approach_kick_left").available
    s = t.by_name("approach_kick_right")
    assert not s.available and "kick_right" in s.unavailable_reason
    assert t.by_name("go_to").needs_target and not t.by_name("stand").needs_target


def test_frozen_prefix_enforced():
    t = load_skills(check_robot=False)
    bad = copy.deepcopy(t)
    bad.skills[1], bad.skills[2] = bad.skills[2], bad.skills[1]
    bad.skills[1].id, bad.skills[2].id = 1, 2
    with pytest.raises(SkillTableError, match="frozen"):
        validate_structure(bad)
    bad = copy.deepcopy(t)
    bad.skills.append(_skill({"id": 9, "name": "jump", "needs_target": False, "mode": "STAND", "policy_roles": ["stand"]}))
    with pytest.raises(SkillTableError, match="ids"):
        validate_structure(bad)


@pytest.mark.skipif(not HD, reason="third_party/ not fetched")
def test_ranges_enforced():
    t = load_skills()
    bad = copy.deepcopy(t)
    bad.skills[1].params["cmd"] = [0.0, 0.0, 5.0]
    with pytest.raises(SkillTableError, match="outside"):
        validate(bad)
    bad = copy.deepcopy(t)
    bad.skills[1].params["cmd"] = [0.0, 0.0, 0.3]      # inside the turn-in-place dead zone
    with pytest.raises(SkillTableError, match="trained minimum"):
        validate(bad)


MAINLINE = ("go_to", "turn_left", "turn_right", "stand", "celebrate")


def test_mainline_skills_have_no_head_command():
    """Decision 2026-11-27: the camera is left to the policy; mainline skills never move the head."""
    t = load_skills(check_robot=False)
    for name in MAINLINE:
        p = t.by_name(name).params
        assert not any("head" in k for k in p), (name, p)


@pytest.mark.skipif(not HD, reason="third_party/ not fetched")
def test_mainline_skills_run_with_neutral_head_command():
    """Executing each mainline skill's mode / command keeps the walk's head_command slots at 0."""
    import numpy as np

    from duckrt.config import load_sim_cfg
    from duckrt.runtime import SimRuntime

    t = load_skills()
    rt = SimRuntime(load_sim_cfg(robot="hd1910"), seed=0)
    for name in MAINLINE:
        s = t.by_name(name)
        cmd = s.params.get("cmd", (0.15, 0.0, 0.0))
        rt.reset(0)
        for k in range(25):
            if k % 5 == 0:
                rt.send(s.mode, cmd)
            rt.tick()
            obs = rt.switcher.active.last_obs
            assert np.all(obs[51:55] == 0.0) and np.all(obs[55:61] == 0.0), name
    rt.backend.close()
