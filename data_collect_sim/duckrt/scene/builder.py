"""Assemble the simulation model with MjSpec. Upstream XML files are only read.

build_world() = robot (robot_allcollisions.xml + walk joint ranges + training foot contact
+ BAM motors) + environment (plain floor, or a layout of modules) + cameras.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

import mujoco
import numpy as np
import yaml

from duckrt.actuation import BamActuator
from duckrt.config import resolve

_INTEGRATORS = {
    "euler": mujoco.mjtIntegrator.mjINT_EULER,
    "implicit": mujoco.mjtIntegrator.mjINT_IMPLICIT,
    "implicitfast": mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
    "rk4": mujoco.mjtIntegrator.mjINT_RK4,
}
_CONES = {"pyramidal": mujoco.mjtCone.mjCONE_PYRAMIDAL, "elliptic": mujoco.mjtCone.mjCONE_ELLIPTIC}
_SOLVERS = {"newton": mujoco.mjtSolver.mjSOL_NEWTON, "cg": mujoco.mjtSolver.mjSOL_CG, "pgs": mujoco.mjtSolver.mjSOL_PGS}


@dataclass
class RobotStart:
    pos: np.ndarray            # trunk position (x, y, z) in world
    yaw: float                 # heading [rad]
    joint_pos: dict[str, float]


@dataclass
class BuiltWorld:
    spec: mujoco.MjSpec
    model: mujoco.MjModel
    robot_start: RobotStart
    modules: list[Any] = field(default_factory=list)   # filled by the layout code (step 3)
    layout: dict[str, Any] | None = None


def read_keyframe(sim_cfg: dict, name: str | None = None) -> tuple[float, dict[str, float]]:
    """Trunk z and joint angles of a keyframe from the upstream scene file, by joint name."""
    rc = sim_cfg["robot"]
    m = mujoco.MjModel.from_xml_path(str(resolve(rc["keyframes_from"])))
    k = m.key(name or rc["init_keyframe"])
    qpos = m.key_qpos[k.id]
    joints = {}
    for j in range(m.njnt):
        if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE:
            joints[m.joint(j).name] = float(qpos[m.jnt_qposadr[j]])
    return float(qpos[2]), joints


def make_robot_spec(sim_cfg: dict, actuator: BamActuator) -> mujoco.MjSpec:
    rc, pc = sim_cfg["robot"], sim_cfg["physics"]
    spec = mujoco.MjSpec.from_file(str(resolve(rc["mjcf"])))

    if rc.get("joint_ranges_from"):
        ref = mujoco.MjModel.from_xml_path(str(resolve(rc["joint_ranges_from"])))
        for j in spec.joints:
            if j.type == mujoco.mjtJoint.mjJNT_HINGE:
                j.range = ref.jnt_range[ref.joint(j.name).id].copy()

    if rc.get("servo_collision_names"):
        sc = rc["servo_collision_names"]
        name_servo_collision_geoms(spec, sc["mesh"], sc["suffix"])
    if rc.get("collision_cfg"):
        apply_collision_cfg(spec, rc["collision_cfg"])
    else:
        fc = rc["foot_contact"]
        for g in spec.geoms:
            if g.name in rc["foot_geoms"]:
                g.condim = int(fc["condim"])
                g.priority = int(fc["priority"])
                g.friction[0] = float(fc["friction_slide"])
    if rc.get("body_inertials_from_contract"):
        apply_body_inertials(spec, contract_bodies(rc["body_inertials_from_contract"]))

    set_physics_options(spec.option, pc)

    actuator.edit_spec(spec)
    return spec


def name_servo_collision_geoms(spec: mujoco.MjSpec, mesh: str, suffix: str) -> int:
    """Name every colliding geom that uses the servo housing mesh `<body>_<k><suffix>`
    (third_party/microduck_rl/src/mjlab_microduck/robot/microduck_constants.py:62-85)."""
    counts: dict[str, int] = {}
    for g in spec.geoms:
        if g.meshname != mesh or (g.contype == 0 and g.conaffinity == 0):
            continue
        body = g.parent.name
        k = counts.get(body, 0)
        counts[body] = k + 1
        g.name = f"{body}_{k}{suffix}"
    return sum(counts.values())


def _first_match(patterns, name: str, default):
    if not isinstance(patterns, dict):
        return default if patterns is None else patterns
    for pat, val in patterns.items():
        if re.match(pat, name):
            return val
    return default


def apply_collision_cfg(spec: mujoco.MjSpec, cc: dict) -> None:
    """mjlab CollisionCfg.edit_spec semantics (mjlab/utils/spec_config.py:262-300): geoms whose
    name matches `geom_names_expr` get contype / conaffinity / condim / priority / friction
    (dict values: first matching pattern wins); with disable_other_geoms, NAMED geoms that do
    not match are disabled (unnamed geoms are left alone, as in mjlab)."""
    exprs = [re.compile(e) for e in cc["geom_names_expr"]]
    for g in spec.geoms:
        if not g.name:
            continue
        if any(e.match(g.name) for e in exprs):
            g.contype = int(cc.get("contype", 1))
            g.conaffinity = int(cc.get("conaffinity", 1))
            g.condim = int(_first_match(cc.get("condim"), g.name, 3))
            g.priority = int(_first_match(cc.get("priority"), g.name, 0))
            fr = _first_match(cc.get("friction"), g.name, None)
            if fr is not None:
                for i, v in enumerate(fr):
                    g.friction[i] = float(v)
        elif cc.get("disable_other_geoms", True):
            g.contype = 0
            g.conaffinity = 0
    for sel in cc.get("extra_disabled_geoms") or []:
        hits = [g for g in spec.geoms if not g.name and g.parent.name == sel["body"] and g.meshname == sel["mesh"]
                and (g.contype or g.conaffinity)]
        if len(hits) != 1:
            raise ValueError(f"extra_disabled_geoms {sel}: {len(hits)} matching colliding geoms, expected 1")
        hits[0].contype = 0
        hits[0].conaffinity = 0


def apply_body_inertials(spec: mujoco.MjSpec, bodies: list[dict]) -> None:
    """Per-body mass / CoM / principal inertia (the vendor's HD1910 mass recipe, read from a
    deployment contract's model.bodies)."""
    for b in bodies:
        sb = spec.body(b["name"])
        if sb is None:
            raise ValueError(f"body {b['name']!r} not in the robot model")
        sb.explicitinertial = True
        sb.mass = float(b["mass_kg"])
        sb.ipos = np.asarray(b["ipos"], dtype=np.float64)
        sb.iquat = np.asarray(b["iquat"], dtype=np.float64)
        sb.inertia = np.asarray(b["inertia"], dtype=np.float64)
        sb.fullinertia = np.full(6, np.nan)


def contract_bodies(path: str) -> list[dict]:
    with open(resolve(path)) as f:
        return json.load(f)["model"]["bodies"]


def set_physics_options(o, pc: dict) -> None:
    o.timestep = float(pc["timestep"])
    o.integrator = _INTEGRATORS[pc["integrator"]]
    o.cone = _CONES[pc["cone"]]
    o.solver = _SOLVERS[pc["solver"]]
    o.iterations = int(pc["iterations"])
    o.ls_iterations = int(pc["ls_iterations"])
    o.ccd_iterations = int(pc["ccd_iterations"])
    o.tolerance = float(pc["tolerance"])
    o.ls_tolerance = float(pc["ls_tolerance"])
    o.impratio = float(pc["impratio"])
    o.gravity = np.asarray(pc["gravity"], dtype=np.float64)


def add_sky_and_light(spec: mujoco.MjSpec, appearance: dict | None = None) -> None:
    """appearance (optional, scene randomisation): {headlight_diffuse, headlight_ambient: float,
    light_dir: [x, y, z], light_diffuse: float, sky_rgb1, sky_rgb2: [r, g, b]}; missing keys keep
    the defaults below."""
    a = appearance or {}
    hd, ha = a.get("headlight_diffuse", 0.4), a.get("headlight_ambient", 0.25)
    spec.visual.headlight.diffuse = [hd, hd, hd]
    spec.visual.headlight.ambient = [ha, ha, ha]
    spec.visual.headlight.specular = [0.0, 0.0, 0.0]
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 960
    spec.add_texture(name="skybox", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=a.get("sky_rgb1", [0.3, 0.5, 0.7]), rgb2=a.get("sky_rgb2", [0.0, 0.0, 0.0]), width=512, height=3072)
    light = spec.worldbody.add_light()
    light.pos = [0.0, 0.0, 3.5]
    light.dir = a.get("light_dir", [0.0, 0.0, -1.0])
    light.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    ld = a.get("light_diffuse", 0.55)
    light.diffuse = [ld, ld, ld]


def add_plain_floor(spec: mujoco.MjSpec) -> None:
    spec.add_texture(name="groundplane", type=mujoco.mjtTexture.mjTEXTURE_2D,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER, mark=mujoco.mjtMark.mjMARK_EDGE,
                     rgb1=[0.2, 0.3, 0.4], rgb2=[0.1, 0.2, 0.3], markrgb=[0.8, 0.8, 0.8],
                     width=300, height=300)
    mat = spec.add_material(name="groundplane", texuniform=True, texrepeat=[5, 5], reflectance=0.2)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "groundplane"
    g = spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05],
                                material="groundplane")
    g.contype, g.conaffinity, g.condim = 1, 1, 3


def build_world(
    sim_cfg: dict,
    actuator: BamActuator,
    layout: dict | None = None,
    camera_cfg: dict | None = None,
    extra_spec_fn=None,
    appearance: dict | None = None,
) -> BuiltWorld:
    """extra_spec_fn(spec) may add test-only geoms (e.g. projection markers) before compile.
    appearance: optional lighting / sky overrides (add_sky_and_light), default = unchanged."""
    spec = make_robot_spec(sim_cfg, actuator)
    add_sky_and_light(spec, appearance)
    trunk_z, joints = read_keyframe(sim_cfg)
    start = RobotStart(pos=np.array([0.0, 0.0, trunk_z]), yaw=0.0, joint_pos=joints)
    modules: list[Any] = []
    if layout is None:
        add_plain_floor(spec)
    else:
        modules, start = apply_layout(spec, layout, start)
    if camera_cfg is not None:
        from duckrt.camera import add_cameras  # step 2

        add_cameras(spec, camera_cfg, layout)
    if extra_spec_fn is not None:
        extra_spec_fn(spec)
    model = spec.compile()
    return BuiltWorld(spec=spec, model=model, robot_start=start, modules=modules, layout=layout)


# -- layouts --------------------------------------------------------------------------------
ROBOT_START_RADIUS_M = 0.12   # keep-out circle around the robot start for the overlap check


class LayoutError(ValueError):
    pass


def load_layout(name_or_path: str, overrides: dict[str, dict] | None = None) -> dict:
    """Read assets/layouts/<name>.yaml; overrides = {instance_id: {param: value}}."""
    from duckrt.scene.modules import LAYOUT_DIR

    p = resolve(name_or_path) if str(name_or_path).endswith(".yaml") else LAYOUT_DIR / f"{name_or_path}.yaml"
    with open(p) as f:
        layout = yaml.safe_load(f)
    layout["_file"] = str(p)
    for inst_id, params in (overrides or {}).items():
        hits = [m for m in layout["modules"] if m["id"] == inst_id]
        if not hits:
            raise LayoutError(f"override for unknown module id {inst_id!r}")
        hits[0].setdefault("params", {}).update(params)
    return layout


def parse_overrides(items: list[str] | None) -> dict[str, dict]:
    """['ramp.angle_deg=5', ...] -> {'ramp': {'angle_deg': 5.0}}."""
    out: dict[str, dict] = {}
    for it in items or []:
        key, val = it.split("=", 1)
        inst, param = key.split(".", 1)
        out.setdefault(inst, {})[param] = yaml.safe_load(val)
    return out


def _cell_xy(cell, grid: float, arena_size) -> np.ndarray:
    W, H = arena_size
    return np.array([-W / 2 + (cell[0] + 0.5) * grid, -H / 2 + (cell[1] + 0.5) * grid])


def apply_layout(spec: mujoco.MjSpec, layout: dict, start: RobotStart):
    from duckrt.scene.modules import (ModuleInstance, build_module, circle_rect_overlap, load_module_defs,
                                      load_palette, rects_overlap, validate_params)

    defs, palette = load_module_defs(), load_palette()
    grid = float(layout.get("grid_m", 0.6))

    def make(entry: dict, default_id: str) -> ModuleInstance:
        name = entry["module"]
        if name not in defs:
            raise LayoutError(f"{layout['name']}: unknown module definition {name!r}")
        d = defs[name]
        raw = {k: v for k, v in d.items() if k not in ("type", "_file")}
        raw.update(entry.get("params") or {})
        inst_id = entry.get("id", default_id)
        params = validate_params(d["type"], raw, f"{layout['name']}/{inst_id} ({name})")
        return ModuleInstance(id=inst_id, type=d["type"], definition=name, params=params,
                              pos=np.zeros(2), yaw=np.radians(float(entry.get("yaw_deg", 0.0))))

    # optional arena_params (generated layouts: size, floor / wall colours, checker, texture)
    arena = make({"module": layout["arena"], "id": "arena", "params": layout.get("arena_params")}, "arena")
    if arena.type != "arena":
        raise LayoutError("layout.arena must refer to a module of type arena")
    W, H = arena.params["size_m"]
    layout["_arena_size"], layout["_arena_centre"] = [W, H], [0.0, 0.0]

    def place(entry: dict) -> np.ndarray:
        if ("cell" in entry) == ("pos" in entry):
            raise LayoutError(f"{layout['name']}: give exactly one of cell / pos for {entry}")
        if "cell" in entry:
            return _cell_xy(entry["cell"], grid, (W, H)) + np.asarray(entry.get("offset_m", [0.0, 0.0]), float)
        return np.asarray(entry["pos"], float)

    instances = [arena]
    ids = {"arena"}
    for k, entry in enumerate(layout.get("modules") or []):
        inst = make(entry, f"m{k}")
        if inst.id in ids:
            raise LayoutError(f"{layout['name']}: duplicate module id {inst.id!r}")
        ids.add(inst.id)
        inst.pos = place(entry)
        instances.append(inst)

    rs = layout["robot_start"]
    start_xy = place(rs)
    start = RobotStart(pos=np.array([start_xy[0], start_xy[1], start.pos[2]]), yaw=float(np.radians(rs.get("yaw_deg", 0.0))),
                       joint_pos=start.joint_pos)

    # checks: inside the arena, no overlaps, robot start clear
    inner = np.array([[-W / 2, -H / 2], [W / 2, -H / 2], [W / 2, H / 2], [-W / 2, H / 2]])
    problems = []
    fps = {m.id: m.footprint() for m in instances if m.type != "arena"}
    for i, a in fps.items():
        if (a.min(0) < inner[0] - 1e-9).any() or (a.max(0) > inner[2] + 1e-9).any():
            problems.append(f"{i} sticks out of the arena")
        if i not in rs.get("on_modules", []) and circle_rect_overlap(start_xy, ROBOT_START_RADIUS_M, a):
            problems.append(f"{i} overlaps the robot start")
    keys = list(fps)
    for x in range(len(keys)):
        for y in range(x + 1, len(keys)):
            if rects_overlap(fps[keys[x]], fps[keys[y]], margin=1e-6):
                problems.append(f"{keys[x]} overlaps {keys[y]}")
    if not (abs(start_xy[0]) < W / 2 - ROBOT_START_RADIUS_M and abs(start_xy[1]) < H / 2 - ROBOT_START_RADIUS_M):
        problems.append("robot start too close to the arena wall")
    if problems:
        raise LayoutError(f"{layout['name']}: " + "; ".join(problems))

    for inst in instances:
        build_module(spec, inst, palette, np.zeros(2))
    return instances, start
