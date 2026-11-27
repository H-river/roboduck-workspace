"""Ideal VLA: the label function of the oracle data (pure; no timers, no history, no state across frames).

    out = ideal_vla(inp, nav, ground_z, cfg)       # -> VlaOutput(skill_id, uv, point_world, reason)

Inputs (VlaInput), all about ONE frame:
  * what the model image shows: the visible set (duckrt.visibility: per object area_px, ...) and the
    walkable-ground mask, both from the frame's segmentation render;
  * the current sub-instruction (stage kind / skill / target module ids);
  * the path: duckrt.nav.StageNav (a pure function of the robot position at the frame's exposure) and
    the frame's camera pose / K (to project path points into the model image).
Rules (configs/oracle.yaml ideal_vla):
  1. the stage's target object is not visible (area < min_target_px)           -> (search_skill, no point)
     [cross_ramp: a robot already on the ramp's straight tail counts as "target in view"]
  2. else the label point is the path LOOK-AHEAD that projects onto visible walkable ground of the model
     image: while the rest of the path is longer than lookahead_m[1], the farthest-along path point whose
     STRAIGHT-LINE distance from the robot is within lookahead_m (arc length <= lookahead_max_arc_m); once
     the rest of the path is that short, the path's end. So a label point nearer than lookahead_m[0] is
     always the path's end (what the executor locks on). Fallback when no path point qualifies: the
     direction of the path's first corner, extended to lookahead_m[0] from the robot (so a non-end point is
     never nearer than lookahead_m[0] > executor.lock_m).                      -> (stage skill, point)
     Every look-ahead candidate except the path's end needs a straight line from the robot that stays
     free on the occupancy grid inflated by the robot radius (no cutting corners round poles / obstacles).
     Kick stage: approach_kick_left when the robot is on the straight shot-line tail (alignment point ->
     stand point) or the point is the path's end (the stand point), go_to (routing) otherwise.
  3. target visible but no such point (the path leaves the picture)            -> (turn_left / turn_right
     towards the path: the side of the first path point at lookahead_m[0] (or the path's end) relative
     to the camera heading; deterministic from the inputs, unlike search)
The search label is a fixed convention (search_skill, default turn_left); WHICH way to turn is the
executor's business (duckrt.executor: last side the point was seen, then a fixed default).
Arrival is never a label (celebrate keeps its id but is not emitted): the executor decides it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from duckrt.camera import ground_to_pixel
from duckrt.nav import StageNav, polyline_length, polyline_point


@dataclass(frozen=True)
class VlaInput:
    stage_kind: str                 # flag / cross_ramp / kick
    subinstr_text: str
    target_ids: tuple[str, ...]     # module ids that are "the target" of this sub-instruction
    visible: dict                   # duckrt.visibility.VisibilityModel.visible_set(...) of this frame
    ground_mask: np.ndarray         # (224, 224) bool, walkable ground in the valid model image
    T_world_cam: np.ndarray         # this frame's camera pose (true)
    K_model: np.ndarray             # this frame's model-image K (true)
    robot_xy: np.ndarray            # trunk position at the frame's exposure (path start)


@dataclass(frozen=True)
class VlaOutput:
    skill_id: int
    skill: str
    uv: tuple[float, float] | None          # model-image pixel of the point (None: no point)
    point_world: tuple[float, float, float] | None
    reason: str                             # ok / target_not_visible / path_offscreen / no_path
    path_s: float | None = None             # arc length of the point along the path
    path_len: float | None = None


def _ground_ok(mask: np.ndarray, uv, half: int) -> bool:
    n = mask.shape[0]
    u, v = int(round(uv[0])), int(round(uv[1]))
    if not (0 <= u < n and 0 <= v < n):
        return False
    win = mask[max(0, v - half):v + half + 1, max(0, u - half):u + half + 1]
    return bool(mask[v, u]) and win.mean() > 0.5


def ideal_vla(inp: VlaInput, nav: StageNav, ground_z: Callable[[float, float], float], cfg: dict,
              skill_ids: dict[str, int]) -> VlaOutput:
    c = cfg["ideal_vla"]
    search = c["search_skill"]
    stage_skill = c["stage_skill"][inp.stage_kind]
    kick_route = inp.stage_kind == "kick" and not nav.on_tail(inp.robot_xy, c.get("kick_corridor_m"))

    def out(skill, uv=None, p=None, reason="ok", s=None, L=None):
        return VlaOutput(skill_ids[skill], skill, None if uv is None else (float(uv[0]), float(uv[1])),
                         None if p is None else tuple(float(x) for x in p), reason, s, L)

    seen = any(inp.visible.get(t, {}).get("area_px", 0) >= c["min_target_px"] for t in inp.target_ids)
    if not seen and inp.stage_kind == "cross_ramp" and nav.on_tail(inp.robot_xy):
        seen = True                                    # on the ramp: the ramp is under / behind the camera
    if not seen:
        return out(search, reason="target_not_visible")
    poly = nav.path_from(inp.robot_xy)
    if poly is None:
        return out(search, reason="no_path")
    L = polyline_length(poly)
    s_lo, s_hi = (float(v) for v in c["lookahead_m"])
    step = float(c["lookahead_step_m"])
    r0 = np.asarray(inp.robot_xy, float)
    ss = np.arange(min(L, float(c["lookahead_max_arc_m"])), 0.0, -step)
    pts = [(polyline_point(poly, L), L, "ok")] if L <= s_hi else []           # the end, once it is this near
    pts += [(q, float(s), "ok") for s in ss for q in [polyline_point(poly, float(s))] if s_lo <= np.linalg.norm(q - r0) <= s_hi]
    corner = next((q for q in poly[1:] if np.linalg.norm(q - r0) >= float(c["corner_min_m"])), None) if L > s_hi else None
    if corner is not None:          # fallback (far from the end only): towards the first corner, at lookahead_m[0]
        d = corner - r0
        pts.append((r0 + d / np.linalg.norm(d) * s_lo, None, "corner_extended"))
    grid = nav.los_grid
    start = r0 if not grid.blocked(grid.cell(r0)) else None
    n = inp.ground_mask.shape[0]
    for xy, s, why in pts:
        is_end = s is not None and s >= L - 1e-9
        skill = c.get("kick_route_skill", "go_to") if (kick_route and not is_end) else stage_skill
        if why == "ok" and not is_end and start is not None and not grid.line_free(start, xy):
            continue                    # the path's end only needs to be visible (it is what the executor locks on)
        p = np.array([xy[0], xy[1], ground_z(float(xy[0]), float(xy[1]))])
        uv = ground_to_pixel(p, inp.K_model, inp.T_world_cam, n, n)
        if uv is not None and _ground_ok(inp.ground_mask, uv, int(c["ground_check_px"])):
            return out(skill, uv, p, why, None if s is None else float(s), L)
    # 3. turn towards the path
    tgt = next((polyline_point(poly, float(s)) for s in np.arange(0.0, L + 1e-9, step)
                if np.linalg.norm(polyline_point(poly, float(s)) - r0) >= s_lo), poly[-1])
    fwd = inp.T_world_cam[:3, 2]
    side = (fwd[0] * (tgt[1] - r0[1]) - fwd[1] * (tgt[0] - r0[0]))        # z of fwd x (tgt - robot): > 0 left
    return out("turn_left" if side >= 0 else "turn_right", reason="path_offscreen", L=L)
