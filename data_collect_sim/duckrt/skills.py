"""VLA skill table (configs/skills.yaml): load + validate.

Frozen contract: ids 0..7 with these names, in this order (decided 2026-11-27); a new skill may
only be appended. validate() also checks every skill's runtime mode, that its policy roles exist
in the robot config (a missing role makes the skill `available: false` on that robot, e.g.
approach_kick_right on hd1910: no kick_right weights), and that velocity parameters lie inside the
walk card's command range.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from duckrt.config import CONFIG_DIR, load_sim_cfg, load_yaml
from duckrt.messages import Mode

FROZEN = ("go_to", "turn_left", "turn_right", "stand", "approach_kick_left", "approach_kick_right", "celebrate", "reserved")


class SkillTableError(ValueError):
    pass


@dataclass
class Skill:
    id: int
    name: str
    needs_target: bool | None
    mode: Mode | None
    then_mode: Mode | None
    policy_roles: list[str]
    params: dict
    execution: str = ""
    target: str = ""
    available: bool = True
    unavailable_reason: str | None = None


@dataclass
class SkillTable:
    schema_version: int
    skills: list[Skill]
    robot: str = "hd1910"
    target_point: dict = field(default_factory=dict)

    def by_id(self, i: int) -> Skill:
        return self.skills[i]

    def by_name(self, name: str) -> Skill:
        for s in self.skills:
            if s.name == name:
                return s
        raise KeyError(name)

    @property
    def names(self) -> list[str]:
        return [s.name for s in self.skills]


def load_skills(path=CONFIG_DIR / "skills.yaml", robot: str | None = None, check_robot: bool = True) -> SkillTable:
    """robot: validate against this robot config (default: the table's `robot`)."""
    d = load_yaml(path)
    table = SkillTable(schema_version=int(d["schema_version"]), robot=str(d.get("robot", "hd1910")),
                       target_point=dict(d.get("target_point") or {}), skills=[_skill(s) for s in d["skills"]])
    validate_structure(table)
    if check_robot:
        validate(table, robot)
    return table


def _mode(v):
    return None if v is None else Mode(v)


def _skill(s: dict) -> Skill:
    try:
        return Skill(id=int(s["id"]), name=str(s["name"]), needs_target=s.get("needs_target"), mode=_mode(s.get("mode")),
                     then_mode=_mode(s.get("then_mode")), policy_roles=list(s.get("policy_roles") or []),
                     params=dict(s.get("params") or {}), execution=str(s.get("execution", "")), target=str(s.get("target", "")))
    except (KeyError, ValueError) as e:
        raise SkillTableError(f"skill {s.get('id')}/{s.get('name')}: {e}") from e


def validate_structure(table: SkillTable) -> None:
    """Robot-independent checks: ids, frozen prefix, names, modes / roles / targets present."""
    problems = []
    ids = [s.id for s in table.skills]
    if ids != list(range(len(ids))):
        problems.append(f"ids must be 0..{len(ids) - 1} in order, got {ids}")
    if table.names[:len(FROZEN)] != list(FROZEN):
        problems.append(f"frozen prefix changed: {table.names[:len(FROZEN)]} != {list(FROZEN)} (append only)")
    if len(set(table.names)) != len(table.names):
        problems.append("duplicate skill names")
    for s in table.skills:
        if s.name == "reserved":
            if s.mode is not None or s.policy_roles:
                problems.append("reserved must have no mode / roles")
            continue
        if s.mode is None:
            problems.append(f"{s.name}: no runtime mode")
        if s.needs_target not in (True, False):
            problems.append(f"{s.name}: needs_target must be true / false")
        if s.needs_target and not s.target:
            problems.append(f"{s.name}: needs_target but no target description")
        if not s.policy_roles:
            problems.append(f"{s.name}: no policy roles")
        if s.then_mode == Mode.KICK and not any(r.startswith("kick") for r in s.policy_roles):
            problems.append(f"{s.name}: KICK without a kick role")
        if "kick_foot" in s.params and f"kick_{s.params['kick_foot']}" not in s.policy_roles:
            problems.append(f"{s.name}: kick_foot {s.params['kick_foot']} does not match its roles")
    if problems:
        raise SkillTableError("configs/skills.yaml: " + "; ".join(problems))


def validate(table: SkillTable, robot: str | None = None) -> None:
    """Robot checks: roles present (else available = false), parameters inside the walk card."""
    validate_structure(table)
    problems = []
    cfg = load_sim_cfg(robot=robot or table.robot)
    roles = {r for r, c in cfg["runtime"]["policies"].items() if c}
    from duckrt.policy_card import load_card

    walk = load_card(cfg["runtime"]["policies"]["walk_flat"])
    rng, rules = walk.command_range, walk.command_rules
    for s in table.skills:
        if s.name == "reserved":
            s.available = False
            s.unavailable_reason = "reserved"
            continue
        missing = [r for r in s.policy_roles if r not in roles]
        if missing:
            s.available = False
            s.unavailable_reason = f"robot {cfg['robot_name']} has no policy for role(s) {missing}"
        cmd = s.params.get("cmd")
        if cmd is not None:
            if len(cmd) != 3:
                problems.append(f"{s.name}: cmd must be (vx, vy, wz)")
            else:
                lo, hi = rng["wz"]
                if abs(cmd[0]) < 1e-9 and abs(cmd[1]) < 1e-9 and "turn_in_place_wz_max" in rules:
                    lo, hi = -rules["turn_in_place_wz_max"], rules["turn_in_place_wz_max"]
                    if abs(cmd[2]) > 1e-9 and abs(cmd[2]) < rules.get("turn_in_place_wz_min", 0.0) - 1e-9:
                        problems.append(f"{s.name}: turn-in-place |wz| {abs(cmd[2])} below the trained minimum "
                                        f"{rules['turn_in_place_wz_min']}")
                for v, (a, b), ax in zip(cmd, (rng["vx"], rng["vy"], (lo, hi)), "xyz"):
                    if not a - 1e-9 <= v <= b + 1e-9:
                        problems.append(f"{s.name}: cmd {ax} = {v} outside the walk card range [{a}, {b}]")
        if "vx_range" in s.params:
            a, b = s.params["vx_range"]
            if not (rng["vx"][0] <= a <= b <= rng["vx"][1]):
                problems.append(f"{s.name}: vx_range {s.params['vx_range']} outside {rng['vx']}")
    if problems:
        raise SkillTableError("configs/skills.yaml: " + "; ".join(problems))
