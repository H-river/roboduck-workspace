"""Ideal VLA: the label function of the oracle data (pure; no timers, no history, no state across frames).

    out = ideal_vla(inp, nav, ground_z, cfg, skill_ids)    # -> VlaOutput(skill_id, uv, point_world, reason)

Inputs (VlaInput), all about ONE frame: what the model image shows (visible set + walkable-ground mask from the
frame's segmentation render, and where the visible target touches the ground), the current sub-instruction (stage
kind / target ids) and the path (duckrt.nav.StageNav from the robot position at the frame's exposure) with the
frame's camera pose / K to project path points.

Rules (2026-11-28 overnight prompt, configs/oracle.yaml ideal_vla):
  wait stage                                              -> stand, no point
  flag / cross_ramp: target visible (>= min_target_px; on the ramp's straight tail counts as visible)
                                                          -> go_to + path LOOK-AHEAD point
  kick: ball visible and its ground contact point inside the valid model image
                                                          -> approach_kick_left + the ball's contact point
        else a visible path look-ahead point (ball out of view, goal / path in view)
                                                          -> approach_kick_left + look-ahead point
  target not in the picture (or no look-ahead point can be shown)
                                                          -> turn_right, no point (fixed convention, search_skill)
Look-ahead: the path's end when the rest of the path is <= lookahead_m[1]; else the farthest-along point whose
straight-line distance from the robot is in lookahead_m. If that point is not on walkable ground visible in the
valid model image (or, except for the end, has no free straight line from the robot), it is pulled back ALONG THE
PATH towards the robot to the nearest visible point (down to pullback_min_m); none -> search.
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
    valid_mask: np.ndarray | None = None    # (224, 224) valid model-image region
    target_xy: tuple | None = None  # ground contact point of the target object (used when it is visible: the ball)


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


def lookahead(inp: VlaInput, nav: StageNav, ground_z, c: dict):
    """(point_world (3,), uv, arc length, path length) of the label point, or (None, None, None, L)."""
    poly = nav.path_from(inp.robot_xy)
    if poly is None:
        return None, None, None, None
    L = polyline_length(poly)
    s_lo, s_hi = (float(v) for v in c["lookahead_m"])
    step = float(c["lookahead_step_m"])
    r0 = np.asarray(inp.robot_xy, float)
    if L <= s_hi:
        s_star = L
    else:
        ss = np.arange(min(L, float(c["lookahead_max_arc_m"])), 0.0, -step)
        s_star = next((float(s) for s in ss if np.linalg.norm(polyline_point(poly, float(s)) - r0) <= s_hi), float(ss[-1]))
    grid = nav.los_grid
    start = r0 if not grid.blocked(grid.cell(r0)) else None
    eg = nav.end_grid
    skip = float(c.get("los_start_skip_m", 0.0))
    end_ok = eg.line_free(r0, poly[-1], skip) if not eg.blocked(eg.cell(r0)) else True
    n = inp.ground_mask.shape[0]
    for s in np.arange(s_star, 0.0, -step):      # pull back along the path
        xy = polyline_point(poly, float(s))
        pmin = c.get("pullback_min_by_stage", {}).get(inp.stage_kind, c["pullback_min_m"])
        if s < L - 1e-9 and np.linalg.norm(xy - r0) < float(pmin):
            break      # a point nearer than this would be taken for the path's end (locked): give up -> turn_right
        if s >= L - 1e-9:
            # the path's end is what the executor locks on and then walks to blind: it needs the full planning
            # clearance (robot radius + pole margin) on the straight line, not just the robot's half width
            if not end_ok:
                continue
        elif start is not None and not grid.line_free(start, xy, skip):
            continue
        p = np.array([xy[0], xy[1], ground_z(float(xy[0]), float(xy[1]))])
        uv = ground_to_pixel(p, inp.K_model, inp.T_world_cam, n, n)
        if uv is not None and _ground_ok(inp.ground_mask, uv, int(c["ground_check_px"])):
            return p, uv, float(s), L
    return None, None, None, L


def ideal_vla(inp: VlaInput, nav: StageNav, ground_z: Callable[[float, float], float], cfg: dict,
              skill_ids: dict[str, int]) -> VlaOutput:
    c = cfg["ideal_vla"]
    search = c["search_skill"]

    def out(skill, uv=None, p=None, reason="ok", s=None, L=None):
        return VlaOutput(skill_ids[skill], skill, None if uv is None else (float(uv[0]), float(uv[1])),
                         None if p is None else tuple(float(x) for x in p), reason, s, L)

    if inp.stage_kind == "wait":
        return out("stand", reason="wait")
    seen = any(inp.visible.get(t, {}).get("area_px", 0) >= c["min_target_px"] for t in inp.target_ids)
    n = inp.ground_mask.shape[0]
    if inp.stage_kind == "kick":
        if seen and inp.target_xy is not None:      # the ball's ground contact point, when it is in the valid image
            p = np.array([inp.target_xy[0], inp.target_xy[1], 0.0])
            uv = ground_to_pixel(p, inp.K_model, inp.T_world_cam, n, n)
            if uv is not None and inp.valid_mask[int(round(uv[1])), int(round(uv[0]))]:
                return out("approach_kick_left", uv, p, "ball")
        p, uv, s, L = lookahead(inp, nav, ground_z, c)
        if p is not None:
            return out("approach_kick_left", uv, p, "path", s, L)
        return out(search, reason="path_offscreen" if seen else "target_not_visible", L=L)
    if not seen and inp.stage_kind == "cross_ramp" and nav.on_tail(inp.robot_xy):
        seen = True                                    # on the ramp: the ramp is under / behind the camera
    if not seen:
        return out(search, reason="target_not_visible")
    p, uv, s, L = lookahead(inp, nav, ground_z, c)
    if p is None:
        return out(search, reason="path_offscreen" if L is not None else "no_path", L=L)
    return out(c["stage_skill"][inp.stage_kind], uv, p, "ok", s, L)
