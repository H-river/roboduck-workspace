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
robot radius, A* on a grid from the start to every target in order).

Ramps (2026-11-28): a ramp in the scene must be walked over, as its own stage ("walk over the ramp",
skill go_to, `kind: cross_ramp`) inserted at a random position before the kick stage. For the A* the
ramp stays blocked (its side rails are walls); the stage path is A* to an alignment point before one
end on the ramp axis, then straight along the axis to a point past the other end (configs/randomize.yaml
ramp.cross). The kick stage likewise ends with a straight piece on the shot line (alignment point ->
pre-kick stand point). Each stage carries a `plan`: `astar_goal_xy` (end of the A* part), `tail` (the
straight points after it, possibly empty) and kind-specific points (flag centre; ramp entry / exit;
ball, goal, shot direction). The scene also has a whole-episode `task_text` (meta only; the VLA is
conditioned on the per-stage sub-instructions).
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
    task_text: str = ""

    def meta(self) -> dict:
        lay = {k: v for k, v in self.layout.items() if not k.startswith("_")}
        return _jsonable({"seed": self.seed, "split": self.split, "template": self.template, "layout": lay,
                          "appearance": self.appearance, "camera_perturbation": self.camera_perturbation,
                          "stages": self.stages, "reachability": self.reachability, "samples": self.samples,
                          "attempts": self.attempts, "task_text": self.task_text})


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
def occupancy(W, H, modules, balls, rcfg, robot_r, exclude=()) -> tuple[np.ndarray, float, np.ndarray]:
    """Grid of cells the robot centre cannot occupy (module footprints / poles / balls / walls
    inflated by robot_r). `exclude`: module ids left out (e.g. the ramp, to test its approach)."""
    res = float(rcfg["resolution_m"])
    nx, ny = int(math.ceil(W / res)), int(math.ceil(H / res))
    xs = -W / 2 + (np.arange(nx) + 0.5) * res
    ys = -H / 2 + (np.arange(ny) + 0.5) * res
    X, Y = np.meshgrid(xs, ys)
    occ = (np.abs(X) > W / 2 - robot_r) | (np.abs(Y) > H / 2 - robot_r)
    for m in modules:
        if m.id in exclude:
            continue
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
            occ |= np.hypot(X - px, Y - py) <= rcfg["pole_radius_m"] + rcfg.get("pole_margin_m", 0.0) + robot_r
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
        self.keepouts: list[np.ndarray] = []     # thin rectangles (robot centre lines) other modules keep clear of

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
        if self.keepouts:
            kc = self.cfg["robot"]["radius_m"] + self.cfg["ramp"]["cross"]["corridor_clearance_m"]
            if any(_rect_rect_dist(fp, k) < kc for k in self.keepouts):
                return False
        return True

    def place_ramp(self, name, params, entry: str, tries=60) -> ModuleInstance | None:
        """A ramp whose straight approach (align_m before the entry end) and exit (exit_m past the other
        end) lie inside the arena; both lines become keep-outs for the modules placed after it."""
        cc = self.cfg["ramp"]["cross"]
        d = self.defs[name]
        p = validate_params(d["type"], {**{k: v for k, v in d.items() if k not in ("type", "_file")}, **params}, "ramp")
        L = p["slope_length_m"] * (2 if p["down_slope"] else 1) + p["top_length_m"]
        back = front = max(cc["align_m"], cc["exit_m"])           # either end may become the entry
        m = cc["wall_margin_m"]
        for _ in range(tries):
            yaw = float(self.rng.uniform(-math.pi, math.pi))
            a = np.array([math.cos(yaw), math.sin(yaw)])
            ext = np.array([-back * a, (L + front) * a])          # segment ends relative to the foot
            lo = np.array([-self.W / 2 + m, -self.H / 2 + m]) - ext.min(0)
            hi = np.array([self.W / 2 - m, self.H / 2 - m]) - ext.max(0)
            if (lo > hi).any():
                continue
            pos = self.rng.uniform(lo, hi)
            inst = self.add("ramp", name, pos, yaw, params)
            if inst is None:
                continue
            for q0, q1 in ((pos - back * a, pos), (pos + L * a, pos + (L + front) * a)):
                n = np.array([-a[1], a[0]]) * 0.01
                self.keepouts.append(np.array([q0 - n, q1 - n, q1 + n, q0 + n]))
            return inst
        return None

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
    sizes = cfg["arena"].get("course_sizes_m", cfg["arena"]["sizes_m"]) if template == "course" else cfg["arena"]["sizes_m"]
    W, H = sizes[int(rng.integers(len(sizes)))]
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
    ramp = None
    if template == "course":
        if cfg["ramp"]["enabled"] and rng.uniform() < cfg["ramp"]["probability"]:
            ang = round(float(rng.uniform(*cfg["ramp"]["angle_deg"])), 2)
            entry = "foot" if rng.uniform() < 0.5 else "far"
            ramp = b.place_ramp(cfg["ramp"]["module"], {"angle_deg": ang, "width_m": float(cfg["ramp"]["width_m"])}, entry)
            if ramp is None or math.dist(ramp.pos[:2], keep[0]) < keep[1] or _rect_dist(keep[0], ramp.footprint()) < keep[1]:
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
        stages.append({"skill": "go_to", "kind": "flag", "target": inst.id, "color": col})
    if ramp is not None:   # the ramp must be walked over: one stage, anywhere before the kick
        stages.insert(int(rng.integers(len(stages) + 1)), {"skill": "go_to", "kind": "cross_ramp", "target": ramp.id, "entry_end": entry})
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
        stages.append({"skill": "approach_kick_left", "kind": "kick", "target": ball.id, "goal": goal.id,
                       "ball_color": "ball", "second_ball": None if second_ball is None else second_ball.params["color"]})
    wc = cfg.get("wait") or {}
    if wc and rng.uniform() < wc.get("probability", 0.0):   # "wait in place" stage (skill stand), anywhere
        stages.insert(int(rng.integers(len(stages) + 1)),
                      {"skill": "stand", "kind": "wait", "target": None, "duration_s": round(float(rng.uniform(*wc["duration_s"])), 2)})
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


def ramp_ends(inst) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(foot centre, far-end centre, unit axis foot -> far) of a ramp module (world xy)."""
    a = np.array([math.cos(inst.yaw), math.sin(inst.yaw)])
    L = float(inst.params.get("total_length_m") or (inst.params["slope_length_m"] * (2 if inst.params["down_slope"] else 1)
                                                     + inst.params["top_length_m"]))
    foot = np.asarray(inst.pos[:2], float)
    return foot, foot + L * a, a


def ramp_view_points(inst, step: float = 0.1) -> list:
    """Points of a ramp that the camera can see: its outline and axis, every `step` m (world xy)."""
    fp = np.asarray(inst.footprint(), float)
    pts = [np.asarray(inst.pos[:2], float)]
    for a, b in zip(fp, np.roll(fp, -1, axis=0)):
        n = max(1, int(np.linalg.norm(b - a) / step))
        pts += [a + (b - a) * t for t in np.linspace(0, 1, n, endpoint=False)]
    foot, far, _ = ramp_ends(inst)
    n = max(1, int(np.linalg.norm(far - foot) / step))
    pts += [foot + (far - foot) * t for t in np.linspace(0, 1, n + 1)]
    return pts


def ramp_crossing(inst, entry: str, cross_cfg: dict) -> dict:
    """Planning points for crossing `inst` entering at `entry` ('foot' or 'far')."""
    foot, far, a = ramp_ends(inst)
    e0, e1, d = (foot, far, a) if entry == "foot" else (far, foot, -a)
    al, out = e0 - cross_cfg["align_m"] * d, e1 + cross_cfg["exit_m"] * d
    return {"entry_end": entry, "astar_goal_xy": al.tolist(), "tail": [e0.tolist(), e1.tolist(), out.tolist()],
            "align_xy": al.tolist(), "entry_xy": e0.tolist(), "exit_xy": e1.tolist(), "out_xy": out.tolist(),
            "heading_rad": float(math.atan2(d[1], d[0]))}


def pre_kick(ball_xy, goal_xy, rc: dict) -> dict:
    """Kick planning points: the stand point (root `pre_kick_back_m` behind the ball on the shot line
    ball -> goal centre, `pre_kick_lateral_m` to the right of it, so the ball is in front of the left
    foot) and an alignment point `kick_align_m` further back on the same line (end of the A* part)."""
    ball_xy, goal_xy = np.asarray(ball_xy, float)[:2], np.asarray(goal_xy, float)[:2]
    u = goal_xy - ball_xy
    u /= np.linalg.norm(u)
    n = np.array([-u[1], u[0]])
    p = ball_xy - rc["pre_kick_back_m"] * u - rc["pre_kick_lateral_m"] * n
    al = p - rc["kick_align_m"] * u
    return {"astar_goal_xy": al.tolist(), "tail": [p.tolist()], "align_xy": al.tolist(), "pre_kick_xy": p.tolist(),
            "ball_xy": ball_xy.tolist(), "goal_xy": goal_xy.tolist(), "shot_dir_rad": float(math.atan2(u[1], u[0]))}


def _next_goal(a: dict, si: int, byid: dict, rc: dict, cfg: dict):
    """Where the stage after si heads first (flag centre / kick or ramp alignment point), or None."""
    nxts = [s for s in a["stages"][si + 1:] if s.get("kind") != "wait"]
    if not nxts:
        return None
    nx = nxts[0]
    inst = byid[nx["target"]]
    if nx.get("kind") == "kick":
        return np.asarray(pre_kick(inst.pos, byid[nx["goal"]].pos, rc)["align_xy"])
    if nx.get("kind") == "cross_ramp":
        return np.asarray(ramp_crossing(inst, nx["entry_end"], cfg["ramp"]["cross"])["align_xy"])
    return np.asarray(inst.pos[:2], float)


def _flag_stand_point(inst, a, si, byid, rc, cfg, occ, origin, res) -> np.ndarray:
    """Stand point on a flag mat: flag_stand_offset_m from the centre, >= flag_pole_clear_m from the pole. Before
    another stage: the candidate (8 directions) facing that stage's first goal with a free straight line of
    flag_leave_free_m towards it; else (or last stage): straight away from the pole."""
    c0 = np.asarray(inst.pos[:2], float)
    ox, oy = inst.params["pole_offset_m"]
    pole = c0 + np.array([math.cos(inst.yaw) * ox - math.sin(inst.yaw) * oy, math.sin(inst.yaw) * ox + math.cos(inst.yaw) * oy])
    d = rc.get("flag_stand_offset_m", 0.0)
    away = c0 + d * (c0 - pole) / max(np.linalg.norm(c0 - pole), 1e-9)
    nxt = _next_goal(a, si, byid, rc, cfg)
    if nxt is None or d <= 0:
        return away
    best, score = away, -math.inf
    for k in range(8):
        q = c0 + d * np.array([math.cos(k * math.pi / 4), math.sin(k * math.pi / 4)])
        if np.linalg.norm(q - pole) < rc.get("flag_pole_clear_m", 0.25):
            continue
        u = (nxt - q) / max(np.linalg.norm(nxt - q), 1e-9)
        if not _segment_free(occ, origin, res, q, q + rc.get("flag_leave_free_m", 0.6) * u):
            continue
        sc = float((q - c0) @ u)            # on the side of the mat facing the next goal
        if sc > score:
            best, score = q, sc
    return best


def block_ramp_sides(occ: np.ndarray, origin, res: float, ramps, robot_r: float, lane_margin: float | None = None) -> np.ndarray:
    """Mark the sides of each ramp (rails + robot_r, also past both ends' corners) as occupied, leaving the lane along its
    axis free (|lateral| <= inner half width - lane_margin, default robot_r) and its two ends open: for straight-line
    checks along / onto a ramp."""
    occ = occ.copy()
    ny, nx = occ.shape
    X = origin[0] + (np.arange(nx) + 0.5) * res
    Y = origin[1] + (np.arange(ny) + 0.5) * res
    XX, YY = np.meshgrid(X, Y)
    for r in ramps:
        p = r.params
        L = float(p.get("total_length_m") or (p["slope_length_m"] * (2 if p["down_slope"] else 1) + p["top_length_m"]))
        c, s = math.cos(r.yaw), math.sin(r.yaw)
        dx, dy = XX - r.pos[0], YY - r.pos[1]
        u, lat = c * dx + s * dy, -s * dx + c * dy
        outer = p["width_m"] / 2 + p["rail_thickness_m"] + robot_r
        lane = p["width_m"] / 2 - (robot_r if lane_margin is None else lane_margin)
        occ |= (u >= -robot_r) & (u <= L + robot_r) & (np.abs(lat) <= outer) & (np.abs(lat) > lane)
    return occ


def _string_pull(pts, occ, origin, res):
    out = [np.asarray(pts[0], float)]
    i = 0
    while i < len(pts) - 1:
        j = len(pts) - 1
        while j > i + 1 and not _segment_free(occ, origin, res, out[-1], pts[j]):
            j -= 1
        out.append(np.asarray(pts[j], float))
        i = j
    return out


def _route_divergence(route, targets, lookahead_m: float, lock_m: float, skip_from: int | None = None,
                      left_max: float = 180.0, right_max: float = 180.0, near_m: float = 0.0, exempt=None) -> float:
    """Largest violation of the view limits along `route` (polyline): at each route point farther than lock_m from
    every target, the signed angle of the nearest-in-angle target relative to the look-ahead direction (+ = target to
    the LEFT) divided by left_max (target left) or right_max (target right); > 1 = the target leaves the camera view
    when the robot heads for the look-ahead. Points from segment index skip_from on are ignored. near_m: target points
    nearer than this to the route point do not count (below the picture; none left = not in view). exempt: [(xy, r)]:
    route points within r of xy are not checked (instead of lock_m around the targets)."""
    pts = [np.asarray(p, float) for p in route]
    seg = [(a, b) for a, b in zip(pts[:-1], pts[1:]) if np.linalg.norm(b - a) > 1e-9]
    if not seg:
        return 0.0
    samples = []
    for k, (a, b) in enumerate(seg):
        if skip_from is not None and k >= skip_from:
            break
        n = max(1, int(np.linalg.norm(b - a) / 0.1))
        samples += [a + (b - a) * t for t in np.linspace(0, 1, n, endpoint=False)]
    dense = np.concatenate([np.linspace(a, b, max(2, int(np.linalg.norm(b - a) / 0.05))) for a, b in seg])
    worst = 0.0
    T = np.asarray(targets, float)
    for p in samples:
        if exempt is not None:
            if any(np.linalg.norm(p - np.asarray(xy, float)) < r for xy, r in exempt):
                continue
        elif np.min(np.linalg.norm(T - p, axis=1)) < lock_m:
            continue
        d = np.linalg.norm(dense - p, axis=1)
        ahead = np.nonzero(d >= lookahead_m)[0]
        idx = np.nonzero(np.linalg.norm(dense - p, axis=1) < 1e-6)[0]
        start = idx[0] if len(idx) else 0
        ahead = ahead[ahead > start]
        q = dense[ahead[0]] if len(ahead) else dense[-1]
        u = q - p
        V = [v for v in (T - p) if np.linalg.norm(v) >= near_m]
        if not V:
            worst = max(worst, 10.0)             # every target point is under the camera: not in view at all
            continue
        angs = [math.degrees(math.atan2(u[0] * v[1] - u[1] * v[0], u @ v)) for v in V]
        ang = min(angs, key=abs)
        worst = max(worst, ang / left_max if ang >= 0 else -ang / right_max)
    return worst


def _segment_free(occ, origin, res, p0, p1) -> bool:
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    n = max(2, int(math.ceil(np.linalg.norm(p1 - p0) / (res / 2))) + 1)
    for t in np.linspace(0.0, 1.0, n):
        q = p0 + t * (p1 - p0)
        i, j = int((q[0] - origin[0]) / res), int((q[1] - origin[1]) / res)
        if not (0 <= j < occ.shape[0] and 0 <= i < occ.shape[1]) or occ[j, i]:
            return False
    return True


def _reachability(a: dict, cfg: dict) -> dict | None:
    rc = cfg["reachability"]
    W, H = a["W"], a["H"]
    balls = [(i.pos, i.params["radius_m"]) for i in a["insts"] if i.type == "ball"]
    occ, res, origin = occupancy(W, H, a["insts"], balls, rc, cfg["robot"]["radius_m"])
    ramp_ids = [i.id for i in a["insts"] if i.type == "ramp"]
    occ_noramp = occupancy(W, H, a["insts"], balls, rc, cfg["robot"]["radius_m"], exclude=ramp_ids)[0] if ramp_ids else occ

    def cell(p):
        return (int(np.clip((p[0] - origin[0]) / res, 0, occ.shape[1] - 1)), int(np.clip((p[1] - origin[1]) / res, 0, occ.shape[0] - 1)))

    def world(c):
        return [round(float(origin[0] + (c[0] + 0.5) * res), 3), round(float(origin[1] + (c[1] + 0.5) * res), 3)]

    byid = {i.id: i for i in a["insts"]}
    cur_xy = np.asarray(a["start"], float)
    cur = cell(cur_xy)
    paths, goals, plans = [], [], []
    for si, st in enumerate(a["stages"]):
        kind = st.get("kind", "flag" if st["skill"] == "go_to" else "kick")
        if kind == "wait":           # stand where the previous stage ended
            pl = {"astar_goal_xy": [float(cur_xy[0]), float(cur_xy[1])], "tail": [], "duration_s": st["duration_s"]}
            paths.append([[round(float(cur_xy[0]), 3), round(float(cur_xy[1]), 3)]])
            goals.append([round(float(cur_xy[0]), 3), round(float(cur_xy[1]), 3)])
            plans.append(pl)
            continue
        inst = byid[st["target"]]
        if kind == "cross_ramp":
            foot, far, _ = ramp_ends(inst)
            ends = sorted(("foot", "far"), key=lambda e: float(np.linalg.norm((foot if e == "foot" else far) - cur_xy)))
            p = None
            for entry in ends:                                     # the nearer end first
                pl = ramp_crossing(inst, entry, cfg["ramp"]["cross"])
                if not (_segment_free(occ_noramp, origin, res, pl["align_xy"], pl["entry_xy"])
                        and _segment_free(occ_noramp, origin, res, pl["exit_xy"], pl["out_xy"])):
                    continue
                if occ[cell(pl["out_xy"])[1], cell(pl["out_xy"])[0]]:
                    continue
                p = astar(occ, cur, cell(pl["align_xy"]))
                if p is not None:
                    st["entry_end"] = entry
                    break
        elif kind == "flag":
            stand = _flag_stand_point(inst, a, si, byid, rc, cfg, occ, origin, res)
            pl = {"astar_goal_xy": stand.tolist(), "tail": [], "goal_xy": stand.tolist(), "flag_xy": [float(v) for v in inst.pos[:2]]}
            p = astar(occ, cur, cell(pl["astar_goal_xy"]))
        else:
            pl = pre_kick(inst.pos, byid[st["goal"]].pos, rc)
            if not _segment_free(occ, origin, res, pl["align_xy"], pl["pre_kick_xy"]):
                return None
            amax = rc.get("kick_approach_max_deg")
            if amax is not None:        # start the kick stage from behind the ball (see configs/randomize.yaml)
                back = -np.array([math.cos(pl["shot_dir_rad"]), math.sin(pl["shot_dir_rad"])])
                v = cur_xy - np.asarray(inst.pos[:2], float)
                if v @ back < math.cos(math.radians(amax)) * np.linalg.norm(v):
                    return None
            p = astar(occ, cur, cell(pl["astar_goal_xy"]))
        if p is None:
            return None
        end = pl["tail"][-1] if pl["tail"] else pl["astar_goal_xy"]
        vd = rc.get("max_view_divergence_deg")
        if vd is not None:      # the target must stay within reach of the narrow camera view along the route
            route = _string_pull([world(c) for c in p], occ, origin, res) + [np.asarray(q, float) for q in pl["tail"]]
            if kind == "flag":
                tg = [inst.pos[:2]]
            elif kind == "kick":
                tg = [inst.pos[:2]]
            else:
                tg = ramp_view_points(inst, rc.get("view_ramp_step_m", 0.1))
            n_astar = len(route) - len(pl["tail"]) - 1
            ramp_kw = {}
            if kind == "cross_ramp" and rc.get("view_ramp_near_m") is not None:
                # the ramp must be in the picture all the way to the alignment point (no lock before the crossing): only
                # ramp points at least view_ramp_near_m away count, and only the alignment point's surroundings are exempt
                ramp_kw = {"near_m": rc["view_ramp_near_m"], "exempt": [(pl["align_xy"], rc["view_ramp_align_exempt_m"])]}
            div = _route_divergence(route, tg, rc["view_lookahead_m"], rc["view_lock_m"], skip_from=n_astar if kind == "cross_ramp" else None,
                                    left_max=rc["view_left_max_deg"], right_max=rc["view_right_max_deg"], **ramp_kw)
            pl["view_divergence_ratio"] = round(div, 2)
            if div > 1.0:
                return None
        paths.append([world(c) for c in p] + [[round(v, 3) for v in q] for q in pl["tail"]])
        goals.append([round(float(end[0]), 3), round(float(end[1]), 3)])
        plans.append(pl)
        cur_xy = np.asarray(end, float)
        cur = cell(cur_xy)
    return {"resolution_m": res, "origin": origin.tolist(), "shape": list(occ.shape), "robot_radius_m": cfg["robot"]["radius_m"],
            "occupancy_rows": ["".join("1" if v else "0" for v in row) for row in occ],
            "stage_goals": goals, "paths": paths, "stage_plans": plans,
            "note": "row j = y index (south -> north), column i = x index; ramps blocked for the A*, crossed along their axis "
                    "(cross_ramp stage: A* path to the approach point + entry, exit, out points)"}


def _subinstructions(rng, cfg, stages) -> list[dict]:
    sc = cfg["subinstructions"]
    out = []
    for k, st in enumerate(stages):
        if st.get("kind") == "wait":
            key, fmt = "wait", {}
        elif st.get("kind") == "cross_ramp":
            key, fmt = "cross_ramp", {}
        elif st["skill"] == "go_to":
            key = "go_to_flag"
            fmt = {"color": st["color"]}
        else:
            key = "kick_ball_colored" if st.get("second_ball") else "kick_ball"
            fmt = {"ball_color": sc["ball_color_names"][st["ball_color"]]}
        idx = int(rng.integers(len(sc[key])))
        out.append({**st, "stage": k, "subinstr_id": k, "template_key": key, "template_index": idx,
                    "text": sc[key][idx].format(**fmt)})
    return out


def template_of(seed: int, cfg: dict | None = None) -> str:
    """The template generate(seed) would draw (same first draw of the layout RNG), without generating the scene."""
    cfg = cfg or load_cfg()
    lrng = np.random.default_rng([int(seed), 0])
    names = list(cfg["templates"]["weights"])
    w = np.array([cfg["templates"]["weights"][n] for n in names], float)
    return names[int(lrng.choice(len(names), p=w / w.sum()))]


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
        if reach is None and len(a["stages"]) > 2:
            # try other orders of the stages before the kick (wait stages keep their slot): the kick's approach
            # cone / the view-divergence filter depend on where the previous stage ends
            import itertools

            movable = [i for i, st in enumerate(a["stages"]) if st.get("kind") in ("flag", "cross_ramp")]
            base = list(a["stages"])
            for perm in itertools.islice(itertools.permutations(movable), 1, 24):
                st2 = list(base)
                for dst, src in zip(movable, perm):
                    st2[dst] = base[src]
                a2 = dict(a, stages=[dict(x) for x in st2])
                reach = _reachability(a2, cfg)
                if reach is not None:
                    a = a2
                    break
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
    for st, pl in zip(stages, reach["stage_plans"]):
        st["plan"] = pl
    task_text = cfg["subinstructions"].get("task_joiner", ", then ").join(st["text"] for st in stages)
    samples = {"arena_size_m": [a["W"], a["H"]], "start": [float(a["start"][0]), float(a["start"][1])],
               "start_yaw_rad": a["start_yaw"], "module_colors": colors, "arena_colors": arena_cols,
               "rejections": reasons}
    return Scene(seed=int(seed), split=split, template=template, layout=layout, appearance=look, camera_perturbation=cam,
                 stages=stages, reachability=reach, samples=samples, attempts=attempt, task_text=task_text)
