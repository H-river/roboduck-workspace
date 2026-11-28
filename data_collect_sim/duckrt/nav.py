"""Stage navigation for the ideal VLA (pure geometry; no simulator, no state across calls).

A stage's plan (duckrt/scene/randomize.py, `stage["plan"]`) is an A* part ending at `astar_goal_xy`
followed by a straight `tail` (ramp: entry -> exit -> out; kick: pre-kick stand point; flag: none).
StageNav keeps the A* part as a distance field from `astar_goal_xy` over the scene's occupancy grid,
so the path from ANY robot position is a pure function of that position:

    nav = StageNav(Grid.from_reachability(scene.reachability), stage["plan"])
    poly = nav.path_from(xy)          # (N, 2) world polyline, starts at xy, ends at the stage's last point

If xy is already on the tail (within `corridor_m` of it, past its start), the path is the rest of the
tail; otherwise it is: steepest descent of the distance field from xy's cell, shortened by
line-of-sight (string pulling on the grid), then astar_goal_xy, then the tail.
"""

from __future__ import annotations

import heapq
import math

import numpy as np

SQ2 = math.sqrt(2.0)
_NB = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0), (1, 1, SQ2), (1, -1, SQ2), (-1, 1, SQ2), (-1, -1, SQ2)]


class Grid:
    def __init__(self, occ: np.ndarray, res: float, origin):
        self.occ = np.asarray(occ, bool)
        self.res = float(res)
        self.origin = np.asarray(origin, float)
        self.ny, self.nx = self.occ.shape

    @classmethod
    def from_reachability(cls, reach: dict) -> "Grid":
        occ = np.array([[c == "1" for c in row] for row in reach["occupancy_rows"]], bool)
        return cls(occ, reach["resolution_m"], reach["origin"])

    def cell(self, xy) -> tuple[int, int]:
        i = int(np.clip((xy[0] - self.origin[0]) / self.res, 0, self.nx - 1))
        j = int(np.clip((xy[1] - self.origin[1]) / self.res, 0, self.ny - 1))
        return i, j

    def world(self, c) -> np.ndarray:
        return self.origin + (np.asarray(c, float) + 0.5) * self.res

    def blocked(self, c) -> bool:
        return bool(self.occ[c[1], c[0]])

    def line_free(self, p0, p1, skip_m: float = 0.0) -> bool:
        """No blocked cell on the straight line p0 -> p1, ignoring the first skip_m from p0 (the robot standing in an
        inflated margin: its own body is already there)."""
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        L = float(np.linalg.norm(p1 - p0))
        n = max(2, int(math.ceil(L / (self.res / 2))) + 1)
        for t in np.linspace(0.0, 1.0, n):
            if t * L < skip_m:
                continue
            if self.blocked(self.cell(p0 + t * (p1 - p0))):
                return False
        return True


def distance_field(grid: Grid, goal) -> np.ndarray:
    """Dijkstra path length [cells] from every free cell to `goal` (8-neighbour, no corner cutting);
    inf where unreachable. The goal cell itself counts as free."""
    df = np.full((grid.ny, grid.nx), np.inf)
    gi, gj = goal
    df[gj, gi] = 0.0
    pq = [(0.0, gi, gj)]
    occ = grid.occ
    while pq:
        d, i, j = heapq.heappop(pq)
        if d > df[j, i]:
            continue
        for di, dj, w in _NB:
            a, b = i + di, j + dj
            if not (0 <= a < grid.nx and 0 <= b < grid.ny) or occ[b, a]:
                continue
            if di and dj and (occ[j, a] or occ[b, i]):
                continue
            nd = d + w
            if nd < df[b, a]:
                df[b, a] = nd
                heapq.heappush(pq, (nd, a, b))
    return df


def polyline_length(poly: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(poly, axis=0), axis=1).sum()) if len(poly) > 1 else 0.0


def polyline_point(poly: np.ndarray, s: float) -> np.ndarray:
    """Point at arc length s (clamped to the ends)."""
    if s <= 0 or len(poly) == 1:
        return poly[0].copy()
    for a, b in zip(poly[:-1], poly[1:]):
        L = float(np.linalg.norm(b - a))
        if s <= L:
            return a + (b - a) * (s / L if L > 0 else 0.0)
        s -= L
    return poly[-1].copy()


def _project_on_polyline(poly: np.ndarray, xy) -> tuple[int, float, float]:
    """(segment index, fraction along it, lateral distance) of the closest point of poly to xy."""
    best = (0, 0.0, math.inf)
    p = np.asarray(xy, float)
    for k, (a, b) in enumerate(zip(poly[:-1], poly[1:])):
        d = b - a
        L2 = float(d @ d)
        t = 0.0 if L2 == 0 else float(np.clip((p - a) @ d / L2, 0.0, 1.0))
        dist = float(np.linalg.norm(p - (a + t * d)))
        if dist < best[2]:
            best = (k, t, dist)
    return best


class StageNav:
    def __init__(self, grid: Grid, plan: dict, corridor_m: float = 0.15, max_start_search_m: float = 0.6,
                 los_grid: Grid | None = None, end_grid: Grid | None = None):
        """los_grid: grid for straight-line checks (default: the planning grid); the planning grid has extra
        clearance (pole margin) the robot does not need on a straight line."""
        self.grid = grid
        self.los_grid = los_grid or grid
        self.end_grid = end_grid or grid      # straight line to the path's end (full planning clearance)
        self.goal = np.asarray(plan["astar_goal_xy"], float)
        self.tail = [np.asarray(p, float) for p in plan.get("tail") or []]
        self.end = self.tail[-1] if self.tail else self.goal
        self.corridor_m = float(corridor_m)
        self.df = distance_field(grid, grid.cell(self.goal))
        self._tail_poly = np.array([self.goal, *self.tail]) if self.tail else None
        self.max_start = int(math.ceil(max_start_search_m / grid.res))

    def on_tail(self, xy, corridor_m: float | None = None) -> bool:
        """xy is within corridor_m (default the nav's) of the straight tail (alignment point -> ... -> end),
        past its start."""
        if self._tail_poly is None:
            return False
        k, t, lat = _project_on_polyline(self._tail_poly, xy)
        return lat <= (self.corridor_m if corridor_m is None else corridor_m) and (k > 0 or t > 0.0)

    def _start_cell(self, xy):
        c = self.grid.cell(xy)
        if np.isfinite(self.df[c[1], c[0]]):
            return c
        best, bd = None, math.inf      # nearest reachable cell (robot standing inside an inflated margin)
        for r in range(1, self.max_start + 1):
            for di in range(-r, r + 1):
                for dj in (-r, r) if abs(di) != r else range(-r, r + 1):
                    a, b = c[0] + di, c[1] + dj
                    if 0 <= a < self.grid.nx and 0 <= b < self.grid.ny and np.isfinite(self.df[b, a]):
                        d = math.hypot(di, dj)
                        if d < bd:
                            best, bd = (a, b), d
            if best is not None:
                return best
        return None

    def path_from(self, xy) -> np.ndarray | None:
        """World polyline from xy to the stage's end, or None if no path (xy enclosed)."""
        xy = np.asarray(xy, float)[:2]
        if self.on_tail(xy):
            k, t, _ = _project_on_polyline(self._tail_poly, xy)
            return np.array([xy, *self._tail_poly[k + 1:]])
        c = self._start_cell(xy)
        if c is None:
            return None
        cells = [c]
        df = self.df
        while df[c[1], c[0]] > 0:
            nxt = min(((c[0] + di, c[1] + dj) for di, dj, _ in _NB
                       if 0 <= c[0] + di < self.grid.nx and 0 <= c[1] + dj < self.grid.ny),
                      key=lambda q: df[q[1], q[0]])
            if not df[nxt[1], nxt[0]] < df[c[1], c[0]]:
                break
            c = nxt
            cells.append(c)
        pts = [self.grid.world(q) for q in cells[1:-1]] + [self.goal]
        # string pulling from the first free cell (xy itself may be inside an inflated margin)
        anchor = self.grid.world(cells[0]) if self.grid.blocked(self.grid.cell(xy)) else xy
        out = [xy] if anchor is not xy else []
        cur, i = anchor, 0
        out.append(cur)
        while i < len(pts):
            j = len(pts) - 1
            while j > i and not self.grid.line_free(cur, pts[j]):
                j -= 1
            cur = pts[j]
            out.append(cur)
            i = j + 1
        poly = [out[0]]
        for p in out[1:]:
            if np.linalg.norm(p - poly[-1]) > 1e-6:
                poly.append(p)
        return np.array(poly + self.tail)
