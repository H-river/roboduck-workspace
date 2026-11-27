"""Procedural scenes: seed + task template -> layout dict (same schema as assets/layouts/*.yaml)
plus appearance, camera perturbation, task stages / sub-instructions and a reachability map.

    scene = generate(seed=123)                  # template drawn from the seed
    scene = generate(seed=123, template="course")
    rt = SimRuntime(cfg, layout=scene.layout, appearance=scene.appearance, camera_cfg=...)
    rt.camera.set_perturbation(scene.camera_perturbation)
    meta = scene.meta()                          # everything sampled (json-able) -> episode meta.json

Determinism: three independent RNG streams per seed (layout [seed, 0], appearance [seed, 1],
camera / sub-instructions [seed, 2]); the same seed always gives the same scene. Every range is in
configs/randomize.yaml. Geometry is validated with the builder's own checks (apply_layout on an
empty MjSpec, LayoutError -> resample) plus: a free channel of `channel_m` between modules, wall
clearance, ball wall distance, goals against a wall with the mouth facing the arena, and
reachability (obstacles / zones / goals / ramps / flag poles / balls / walls inflated by the
robot radius, A* on a grid from the start to every target in order). Ramps are treated as
blocked for planning (a path around them must exist).
"""

from __future__ import annotations

import colorsys
import copy
import heapq
import math
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

from duckrt.config import CONFIG_DIR, ROOT, load_yaml
from duckrt.scene.builder import LayoutError, RobotStart, apply_layout
from duckrt.scene.modules import ModuleInstance, ModuleError, load_module_defs, load_palette, validate_params

TEMPLATES = ("single_flag", "two_flags", "flag_then_kick", "course")


@dataclass
class Scene:
    seed: int
    split: str
    template: str
    layout: dict
    appearance: dict
    camera_perturbation: dict
    stages: list[dict]
    reachability: dict
    samples: dict = field(default_factory=dict)
    attempts: int = 1

    def meta(self) -> dict:
        lay = {k: v for k, v in self.layout.items() if not k.startswith("_")}
        return _jsonable({"seed": self.seed, "split": self.split, "template": self.template, "layout": lay,
                          "appearance": self.appearance, "camera_perturbation": self.camera_perturbation,
                          "stages": self.stages, "reachability": self.reachability, "samples": self.samples,
                          "attempts": self.attempts})


class SceneGenerationError(RuntimeError):
    pass


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    return x


def load_cfg() -> dict:
    return load_yaml(CONFIG_DIR / "randomize.yaml")


def split_of(seed: int, cfg: dict) -> str:
    for name, (a, b) in cfg["splits"].items():
        if a <= seed < b:
            return name
    raise ValueError(f"seed {seed} is in no split of configs/randomize.yaml")


# -- geometry helpers ------------------------------------------------------------------------------
def _instance(defs, palette, inst_id, name, pos, yaw, params=None) -> ModuleInstance:
    d = defs[name]
    raw = {k: v for k, v in d.items() if k not in ("type", "_file")}
    raw.update(params or {})
    p = validate_params(d["type"], raw, f"generated/{inst_id} ({name})")
    return ModuleInstance(id=inst_id, type=d["type"], definition=name, params=p, pos=np.asarray(pos, float), yaw=float(yaw))


def _rect_dist(pt, fp) -> float:
    """Distance from a 2-D point to an oriented rectangle given by its 4 corners (0 inside)."""
    o, a, b = fp[0], fp[1] - fp[0], fp[3] - fp[0]
    la, lb = np.linalg.norm(a), np.linalg.norm(b)
    d = np.asarray(pt, float) - o
    u, v = d @ a / la, d @ b / lb
    du = max(0.0, -u, u - la)
    dv = max(0.0, -v, v - lb)
    return math.hypot(du, dv)


def _rect_rect_dist(fa, fb) -> float:
    """Separation of two convex quads (0 when they overlap): min corner-to-rect distance, or 0 by SAT."""
    from duckrt.scene.modules import rects_overlap

    if rects_overlap(fa, fb, margin=0.0):
        return 0.0
    return min(min(_rect_dist(p, fb) for p in fa), min(_rect_dist(p, fa) for p in fb))


# -- reachability ----------------------------------------------------------------------------------
def occupancy(W, H, modules, balls, rcfg, robot_r) -> tuple[np.ndarray, float, np.ndarray]:
    res = float(rcfg["resolution_m"])
    nx, ny = int(math.ceil(W / res)), int(math.ceil(H / res))
    xs = -W / 2 + (np.arange(nx) + 0.5) * res
    ys = -H / 2 + (np.arange(ny) + 0.5) * res
    X, Y = np.meshgrid(xs, ys)
    occ = (np.abs(X) > W / 2 - robot_r) | (np.abs(Y) > H / 2 - robot_r)
    for m in modules:
        if m.type in ("obstacle", "forbidden_zone", "goal", "ramp"):
            fp = m.footprint()
            pad = robot_r
            # coarse bounding box then exact distance
            lo, hi = fp.min(0) - pad, fp.max(0) + pad
            sel = (X >= lo[0]) & (X <= hi[0]) & (Y >= lo[1]) & (Y <= hi[1])
            for j, i in zip(*np.nonzero(sel)):
                if _rect_dist((X[j, i], Y[j, i]), fp) <= pad:
                    occ[j, i] = True
        elif m.type == "flag":
            ox, oy = m.params["pole_offset_m"]
            c, s = math.cos(m.yaw), math.sin(m.yaw)
            px, py = m.pos[0] + c * ox - s * oy, m.pos[1] + s * ox + c * oy
            occ |= np.hypot(X - px, Y - py) <= rcfg["pole_radius_m"] + robot_r
    for bpos, br in balls:
        occ |= np.hypot(X - bpos[0], Y - bpos[1]) <= br + robot_r
    return occ, res, np.array([-W / 2, -H / 2])


def astar(occ: np.ndarray, start, goal) -> list[tuple[int, int]] | None:
    ny, nx = occ.shape
    if occ[start[1], start[0]] or occ[goal[1], goal[0]]:
        return None
    nb = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0), (1, 1, 1.4142), (1, -1, 1.4142), (-1, 1, 1.4142), (-1, -1, 1.4142)]
    g = {start: 0.0}
    came = {}
    h = lambda c: math.hypot(c[0] - goal[0], c[1] - goal[1])  # noqa: E731
    pq = [(h(start), 0, start)]
    k = 0
    while pq:
        _, _, cur = heapq.heappop(pq)
        if cur == goal:
            path = [cur]
            while cur in came:
                cur = came[cur]
                path.append(cur)
            return path[::-1]
        for dx, dy, w in nb:
            nxt = (cur[0] + dx, cur[1] + dy)
            if not (0 <= nxt[0] < nx and 0 <= nxt[1] < ny) or occ[nxt[1], nxt[0]]:
                continue
            if dx and dy and (occ[cur[1], nxt[0]] or occ[nxt[1], cur[0]]):
                continue  # no corner cutting
            ng = g[cur] + w
            if ng < g.get(nxt, 1e18):
                g[nxt], came[nxt] = ng, cur
                k += 1
                heapq.heappush(pq, (ng + h(nxt), k, nxt))
    return None


# -- appearance ------------------------------------------------------------------------------------
def _nearest_class(rgb, classes: dict) -> str:
    return min(classes, key=lambda k: float(np.linalg.norm(np.asarray(classes[k][:3]) - rgb)))


def jitter_color(rgb, rng, j: dict, classes: dict, cls: str | None) -> list[float]:
    for _ in range(20):
        h, s, v = colorsys.rgb_to_hsv(*rgb[:3])
        h = (h + rng.uniform(-j["hue"], j["hue"])) % 1.0
        s = float(np.clip(s + rng.uniform(-j["sat"], j["sat"]), 0, 1))
        v = float(np.clip(v + rng.uniform(-j["val"], j["val"]), 0, 1))
        out = list(colorsys.hsv_to_rgb(h, s, v))
        if cls is None or _nearest_class(np.asarray(out), classes) == cls:
            return [round(c, 4) for c in out] + [1.0]
    return list(rgb[:3]) + [1.0]


def sample_appearance(rng, cfg: dict, split: str, modules: list[dict], palette: dict, defs: dict) -> tuple[dict, dict, dict]:
    """-> (build_world appearance, arena colour params, {module id: rgba}) ."""
    a = cfg["appearance"]
    part = "holdout" if split == "appearance_holdout" else "train"
    lt = a["light"]
    az, el = math.radians(rng.uniform(*lt["azimuth_deg"])), math.radians(rng.uniform(*lt["elevation_deg"]))
    look = {"light_dir": [-math.cos(el) * math.cos(az), -math.cos(el) * math.sin(az), -math.sin(el)],
            "light_diffuse": float(rng.uniform(*lt["diffuse"])), "headlight_ambient": float(rng.uniform(*lt["ambient"])),
            "headlight_diffuse": float(rng.uniform(*lt["headlight_diffuse"]))}
    sky = a["sky"]["palettes"][part][int(rng.integers(len(a["sky"]["palettes"][part])))]
    look["sky_rgb1"], look["sky_rgb2"] = list(sky[0]), list(sky[1])
    fl = a["floor"]
    base, alt = fl["palettes"][part][int(rng.integers(len(fl["palettes"][part])))]
    dv = float(rng.uniform(-fl["value_jitter"], fl["value_jitter"]))
    arena = {"floor_color": [float(np.clip(c + dv, 0, 1)) for c in base] + [1.0],
             "floor_color_alt": [float(np.clip(c + dv, 0, 1)) for c in alt] + [1.0],
             "checker_m": float(fl["checker_m"][part][int(rng.integers(len(fl["checker_m"][part])))]),
             "wall_color": list(a["wall"]["palettes"][part][int(rng.integers(len(a["wall"]["palettes"][part])))]) + [1.0]}
    tex_dir = ROOT / a["textures_dir"]
    textures = sorted(p for p in tex_dir.glob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    if textures:
        # train / holdout textures: alternate files (deterministic split by sorted index)
        pool = [t for i, t in enumerate(textures) if (i % 4 == 3) == (part == "holdout")]
        if pool and rng.uniform() < fl["texture_probability"]:
            arena["texture"] = str(pool[int(rng.integers(len(pool)))].relative_to(ROOT))
    classes = {c: palette[c] for c in a["color_classes"]}
    colors = {}
    for m in modules:
        d = defs[m["module"]]
        base_c = (m.get("params") or {}).get("color", d.get("color"))
        if base_c is None:
            from duckrt.scene.modules import SCHEMA
            sch = SCHEMA[d["type"]].get("color")
            base_c = sch.default if sch is not None else None
        if base_c is None:
            continue
        rgb = np.asarray(palette[base_c][:3] if isinstance(base_c, str) else base_c[:3], float)
        cls = base_c if isinstance(base_c, str) and base_c in classes else None
        colors[m["id"]] = jitter_color(rgb, rng, a["module_jitter"], classes, cls)
    return look, arena, colors


# -- the generator ------------------------------------------------------------------------------------
class _Builder:
    def __init__(self, rng, cfg, defs, palette, W, H):
        self.rng, self.cfg, self.defs, self.palette, self.W, self.H = rng, cfg, defs, palette, W, H
        self.entries: list[dict] = []
        self.insts: list[ModuleInstance] = []

    def _free(self, inst: ModuleInstance, wall_ok: bool = False) -> bool:
        fp = inst.footprint()
        if fp is None:
            return True
        cl = 0.0 if wall_ok else self.cfg["wall_clearance_m"]
        if (np.abs(fp[:, 0]) > self.W / 2 - cl).any() or (np.abs(fp[:, 1]) > self.H / 2 - cl).any():
            return False
        ch = self.cfg["channel_m"]
        for o in self.insts:
            if _rect_rect_dist(fp, o.footprint()) < ch:
                return False
        return True

    def add(self, inst_id, name, pos, yaw, params=None, wall_ok=False) -> ModuleInstance | None:
        inst = _instance(self.defs, self.palette, inst_id, name, pos, yaw, params)
        if not self._free(inst, wall_ok):
            return None
        self.insts.append(inst)
        e = {"id": inst_id, "module": name, "pos": [round(float(pos[0]), 4), round(float(pos[1]), 4)],
             "yaw_deg": round(math.degrees(yaw), 3)}
        if params:
            e["params"] = params
        self.entries.append(e)
        return inst

    def random_place(self, inst_id, name, tries=30, params=None, min_from=None) -> ModuleInstance | None:
        for _ in range(tries):
            pos = [self.rng.uniform(-self.W / 2, self.W / 2), self.rng.uniform(-self.H / 2, self.H / 2)]
            if min_from is not None and math.dist(pos, min_from[0]) < min_from[1]:
                continue
            inst = self.add(inst_id, name, pos, self.rng.uniform(-math.pi, math.pi), params)
            if inst is not None:
                return inst
        return None

    def goal_and_ball(self, ball_id="ball"):
        gc, bc = self.cfg["goal"], self.cfg["ball"]
        gdef = self.defs[gc["module"]]
        depth = gdef.get("depth_m", 0.20)
        post = gdef.get("post_size_m", 0.025)
        for _ in range(30):
            wall = int(self.rng.integers(4))                  # 0 +x, 1 -x, 2 +y, 3 -y
            gap = self.rng.uniform(*gc["back_gap_m"])
            back = depth + post / 2 + gap
            if wall in (0, 1):
                along = self.rng.uniform(-self.H / 2 + 0.5, self.H / 2 - 0.5)
                pos = [(self.W / 2 - back) * (1 if wall == 0 else -1), along]
                yaw = 0.0 if wall == 0 else math.pi
            else:
                along = self.rng.uniform(-self.W / 2 + 0.5, self.W / 2 - 0.5)
                pos = [along, (self.H / 2 - back) * (1 if wall == 2 else -1)]
                yaw = math.pi / 2 if wall == 2 else -math.pi / 2
            goal = self.add("goal", gc["module"], pos, yaw, wall_ok=True)
            if goal is None:
                continue
            d, lat = self.rng.uniform(*bc["in_front_of_goal_m"]), self.rng.uniform(*bc["lateral_m"])
            c, s = math.cos(yaw), math.sin(yaw)
            bp = [pos[0] - c * d - s * lat, pos[1] - s * d + c * lat]
            if min(self.W / 2 - abs(bp[0]), self.H / 2 - abs(bp[1])) < bc["min_wall_m"]:
                self.insts.pop()
                self.entries.pop()
                continue
            ball = self.add(ball_id, "ball_kick", bp, 0.0)
            if ball is None:
                self.insts.pop()
                self.entries.pop()
                continue
            return goal, ball
        return None


def _attempt(rng, cfg, defs, palette, template) -> dict | None:
    W, H = cfg["arena"]["sizes_m"][int(rng.integers(len(cfg["arena"]["sizes_m"])))]
    b = _Builder(rng, cfg, defs, palette, W, H)
    rc = cfg["robot"]
    m = rc["start_margin_m"]
    start = np.array([rng.uniform(-W / 2 + m, W / 2 - m), rng.uniform(-H / 2 + m, H / 2 - m)])
    start_yaw = float(rng.uniform(-math.pi, math.pi))
    colors = sorted(cfg["flag"]["modules"])
    rng.shuffle(colors)
    stages: list[dict] = []
    keep = (start, rc["radius_m"] + cfg["channel_m"] / 2 + 0.25)
    mfd = cfg["flag"]["min_dist_from_start_m"]
    n_target_flags = {"single_flag": 1, "two_flags": 2, "flag_then_kick": 1, "course": int(rng.integers(1, 3))}[template]
    # order: big things first
    if template == "course":
        if cfg["ramp"]["enabled"] and rng.uniform() < cfg["ramp"]["probability"]:
            ang = round(float(rng.uniform(*cfg["ramp"]["angle_deg"])), 2)
            if b.random_place("ramp", cfg["ramp"]["module"], params={"angle_deg": ang}, min_from=keep) is None:
                return None
        for k in range(int(rng.integers(cfg["zones"]["count"][0], cfg["zones"]["count"][1] + 1))):
            zm = cfg["zones"]["modules"][int(rng.integers(len(cfg["zones"]["modules"])))]
            if b.random_place(f"zone_{k}", zm, min_from=keep) is None:
                return None
        for k in range(int(rng.integers(cfg["obstacles"]["count"][0], cfg["obstacles"]["count"][1] + 1))):
            om = cfg["obstacles"]["modules"][int(rng.integers(len(cfg["obstacles"]["modules"])))]
            if b.random_place(f"obstacle_{k}", om, min_from=keep) is None:
                return None
    kick = template in ("flag_then_kick", "course")
    gb = None
    if kick:
        gb = b.goal_and_ball()
        if gb is None:
            return None
    targets = []
    for k in range(n_target_flags):
        col = colors[k]
        inst = b.random_place(f"flag_{col}", cfg["flag"]["modules"][col], min_from=(start, mfd))
        if inst is None:
            return None
        targets.append(inst)
        stages.append({"skill": "go_to", "target": inst.id, "color": col})
    # distractors
    dc = cfg["distractors"]
    if template != "two_flags" and rng.uniform() < dc["flag_probability"]:
        for col in colors[n_target_flags:n_target_flags + int(rng.integers(dc["flag_count"][0], dc["flag_count"][1] + 1))]:
            if b.random_place(f"flag_{col}", cfg["flag"]["modules"][col], min_from=keep) is None:
                return None
    second_ball = None
    if kick and rng.uniform() < dc["ball_probability"]:
        bcol = dc["ball_colors"][int(rng.integers(len(dc["ball_colors"])))]
        second_ball = b.random_place("ball_2", "ball_kick", params={"color": bcol}, min_from=keep)
        if second_ball is None:
            return None
    if kick:
        goal, ball = gb
        stages.append({"skill": "approach_kick_left", "target": ball.id, "goal": goal.id,
                       "ball_color": "ball", "second_ball": None if second_ball is None else second_ball.params["color"]})
    # start must be clear of every module (robot radius + half a channel)
    for inst in b.insts:
        if _rect_dist(start, inst.footprint()) < rc["radius_m"] + cfg["channel_m"] / 2:
            return None
    layout = {"name": f"gen_{template}", "grid_m": 0.6, "arena": "arena_default",
              "arena_params": {"size_m": [W, H], "wall_height_m": cfg["arena"]["wall_height_m"]},
              "robot_start": {"pos": [round(float(start[0]), 4), round(float(start[1]), 4)],
                              "yaw_deg": round(math.degrees(start_yaw), 3)},
              "modules": b.entries}
    return {"layout": layout, "insts": b.insts, "stages": stages, "start": start, "start_yaw": start_yaw, "W": W, "H": H}


def _reachability(a: dict, cfg: dict) -> dict | None:
    rc = cfg["reachability"]
    W, H = a["W"], a["H"]
    balls = [(i.pos, i.params["radius_m"]) for i in a["insts"] if i.type == "ball"]
    occ, res, origin = occupancy(W, H, a["insts"], balls, rc, cfg["robot"]["radius_m"])

    def cell(p):
        return (int(np.clip((p[0] - origin[0]) / res, 0, occ.shape[1] - 1)), int(np.clip((p[1] - origin[1]) / res, 0, occ.shape[0] - 1)))

    def world(c):
        return [round(float(origin[0] + (c[0] + 0.5) * res), 3), round(float(origin[1] + (c[1] + 0.5) * res), 3)]

    byid = {i.id: i for i in a["insts"]}
    cur = cell(a["start"])
    paths, goals = [], []
    for st in a["stages"]:
        inst = byid[st["target"]]
        if st["skill"] == "go_to":
            gpt = inst.pos
        else:
            goal = byid[st["goal"]]
            gc = goal.pos
            d = np.asarray(gc) - inst.pos
            d /= np.linalg.norm(d)
            gpt = inst.pos - d * rc["pre_kick_back_m"]
        g = cell(gpt)
        p = astar(occ, cur, g)
        if p is None:
            return None
        paths.append([world(c) for c in p])
        goals.append([round(float(gpt[0]), 3), round(float(gpt[1]), 3)])
        cur = g
    return {"resolution_m": res, "origin": origin.tolist(), "shape": list(occ.shape), "robot_radius_m": cfg["robot"]["radius_m"],
            "occupancy_rows": ["".join("1" if v else "0" for v in row) for row in occ],
            "stage_goals": goals, "paths": paths,
            "note": "row j = y index (south -> north), column i = x index; ramps treated as blocked"}


def _subinstructions(rng, cfg, stages) -> list[dict]:
    sc = cfg["subinstructions"]
    out = []
    for k, st in enumerate(stages):
        if st["skill"] == "go_to":
            key = "go_to_flag"
            fmt = {"color": st["color"]}
        else:
            key = "kick_ball_colored" if st.get("second_ball") else "kick_ball"
            fmt = {"ball_color": sc["ball_color_names"][st["ball_color"]]}
        idx = int(rng.integers(len(sc[key])))
        out.append({**st, "stage": k, "subinstr_id": k, "template_key": key, "template_index": idx,
                    "text": sc[key][idx].format(**fmt)})
    return out


def generate(seed: int, template: str | None = None, cfg: dict | None = None) -> Scene:
    cfg = cfg or load_cfg()
    split = split_of(int(seed), cfg)
    lrng = np.random.default_rng([int(seed), 0])
    arng = np.random.default_rng([int(seed), 1])
    crng = np.random.default_rng([int(seed), 2])
    if template is None:
        names = list(cfg["templates"]["weights"])
        w = np.array([cfg["templates"]["weights"][n] for n in names], float)
        template = names[int(lrng.choice(len(names), p=w / w.sum()))]
    if template not in TEMPLATES:
        raise ValueError(f"template {template!r} not in {TEMPLATES}")
    defs, palette = load_module_defs(), load_palette()
    reasons: dict[str, int] = {}
    for attempt in range(1, int(cfg["max_attempts"]) + 1):
        try:
            a = _attempt(lrng, cfg, defs, palette, template)
        except (LayoutError, ModuleError) as e:
            reasons[type(e).__name__] = reasons.get(type(e).__name__, 0) + 1
            continue
        if a is None:
            reasons["placement"] = reasons.get("placement", 0) + 1
            continue
        try:   # the builder's own validation (inside the arena, no overlaps, start clear)
            lay = copy.deepcopy(a["layout"])
            apply_layout(mujoco.MjSpec(), lay, RobotStart(pos=np.zeros(3), yaw=0.0, joint_pos={}))
        except (LayoutError, ModuleError):
            reasons["LayoutError"] = reasons.get("LayoutError", 0) + 1
            continue
        reach = _reachability(a, cfg)
        if reach is None:
            reasons["unreachable"] = reasons.get("unreachable", 0) + 1
            continue
        break
    else:
        raise SceneGenerationError(f"seed {seed} ({template}): no valid scene in {cfg['max_attempts']} attempts {reasons}")
    layout = a["layout"]
    look, arena_cols, colors = sample_appearance(arng, cfg, split, layout["modules"], palette, defs)
    layout["arena_params"].update(arena_cols)
    for e in layout["modules"]:
        if e["id"] in colors:
            e.setdefault("params", {})["color"] = colors[e["id"]]
    cp = cfg["camera_perturbation"]
    cam = {k: float(crng.uniform(*cp[k])) for k in ("pitch_deg", "roll_deg", "yaw_deg", "height_m", "focal_scale")}
    cam["principal_px"] = [float(crng.uniform(*cp["principal_px"])), float(crng.uniform(*cp["principal_px"]))]
    stages = _subinstructions(crng, cfg, a["stages"])
    samples = {"arena_size_m": [a["W"], a["H"]], "start": [float(a["start"][0]), float(a["start"][1])],
               "start_yaw_rad": a["start_yaw"], "module_colors": colors, "arena_colors": arena_cols,
               "rejections": reasons}
    return Scene(seed=int(seed), split=split, template=template, layout=layout, appearance=look, camera_perturbation=cam,
                 stages=stages, reachability=reach, samples=samples, attempts=attempt)
