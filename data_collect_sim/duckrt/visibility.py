"""What is visible in a model (VLA) image, from a segmentation render (simulation side).

    vis = VisibilityModel(rt)                       # per scene (geom -> module maps, sample points)
    seg_m = vis.model_seg(seg_upright_render)       # (224, 224) geom ids of the model image (-1 none)
    objs = vis.visible_set(seg_m, T_world_cam, K_model, rt.backend.module_states())
    gmask = vis.ground_mask(seg_m)                  # (224, 224) bool: valid pixel showing walkable ground

Per object (every module except the arena): area_px / bbox_uv (model-image pixels of its geoms),
in_image, and occlusion from surface samples: the samples facing the camera that project inside the
valid model image are "in view"; a sample is "seen" when the segmentation at its pixel (3 x 3) is one
of the object's geoms. occluded_frac = 1 - seen / in_view (NaN when nothing is in view);
in_view_frac = in_view / facing samples. The model image is the shared crop / resize
(duckrt.preprocess) of the upright render, so the model -> render pixel map is the same for every
camera perturbation.
"""

from __future__ import annotations

import math

import numpy as np

from duckrt.camera import ground_to_pixel

GROUND_SUFFIXES = ("_mat", "_zone", "_up", "_top", "_down")      # walkable module surfaces (ramp rails excluded)


def _fib_sphere(n: int) -> np.ndarray:
    k = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * k / n)
    th = math.pi * (1 + 5 ** 0.5) * k
    return np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], axis=1)


def _grid(a, b, n, m):
    u, v = np.meshgrid(np.linspace(0.1, 0.9, n), np.linspace(0.1, 0.9, m))
    return np.stack([u.ravel(), v.ravel()], 1) * (np.asarray(b) - np.asarray(a)) + np.asarray(a)


class VisibilityModel:
    def __init__(self, rt):
        cam, b = rt.camera, rt.backend
        if not cam.real:
            raise RuntimeError("VisibilityModel needs the real-camera model")
        self.rt, self.pp = rt, cam.pp
        m = b.model
        n = self.pp.model_size
        v, u = np.mgrid[0:n, 0:n].astype(float)
        up = self.pp.model_to_upright_px(np.stack([u, v], -1))                    # full-res upright px
        sc = cam.width / self.pp.up_w
        rr = (up + 0.5) * sc - 0.5
        self.map_u = np.clip(np.round(rr[..., 0]).astype(int), 0, cam.width - 1)
        self.map_v = np.clip(np.round(rr[..., 1]).astype(int), 0, cam.height - 1)
        self.valid = self.pp.valid_model_mask()
        self.modules = [inst for inst in b.world.modules if inst.type != "arena"]
        names = [m.geom(i).name for i in range(m.ngeom)]
        self.geoms: dict[str, np.ndarray] = {}
        for inst in self.modules:      # the builder's exact geom list (a name prefix would make "ball" match "ball_2")
            self.geoms[inst.id] = np.array([m.geom(g).id for g in inst.geoms], int)
        ground = [i for i, nm in enumerate(names) if nm == "floor"]
        for inst in b.world.modules:
            if inst.type in ("flag", "forbidden_zone", "ramp"):
                ground += [m.geom(g).id for g in inst.geoms if g.endswith(GROUND_SUFFIXES)]
        self.ground_ids = np.array(sorted(set(ground)), int)
        self.type_of = {inst.id: inst.type for inst in self.modules}

    # -- images ------------------------------------------------------------------------------------
    def model_seg(self, seg_render: np.ndarray) -> np.ndarray:
        return seg_render[self.map_v, self.map_u]

    def ground_mask(self, seg_m: np.ndarray) -> np.ndarray:
        return np.isin(seg_m, self.ground_ids) & self.valid

    # -- per-object samples (world) --------------------------------------------------------------
    def _samples(self, st: dict) -> tuple[np.ndarray, np.ndarray | None]:
        """(points (N, 3), outward normals (N, 3) or None = always facing up / thin)."""
        t, p = st["type"], st["params"]
        c, s = math.cos(st["yaw"]), math.sin(st["yaw"])
        R = np.array([[c, -s], [s, c]])
        o = np.asarray(st["pos"], float)

        def w(xy, z):
            xy = np.atleast_2d(xy) @ R.T + o[:2]
            return np.column_stack([xy, np.broadcast_to(z, len(xy))])

        if t == "flag":
            hx, hy = p["mat_size_m"][0] / 2, p["mat_size_m"][1] / 2
            mat = w(_grid((-hx, -hy), (hx, hy), 5, 5), 0.002)
            ox, oy = p["pole_offset_m"]
            pole = w(np.array([[ox, oy]] * 6), 0.0) + np.column_stack([np.zeros((6, 2)), np.linspace(0.03, p["pole_height_m"] - 0.02, 6)])
            return np.vstack([mat, pole]), None
        if t == "forbidden_zone":
            hx, hy = p["size_m"][0] / 2, p["size_m"][1] / 2
            return w(_grid((-hx, -hy), (hx, hy), 4, 4), 0.002), None
        if t == "ball":
            r = p["radius_m"]
            nrm = _fib_sphere(40)
            return o + r * nrm, nrm
        if t == "obstacle":
            hx, hy, hz = p["size_m"][0] / 2, p["size_m"][1] / 2, p["size_m"][2]
            pts, nrm = [], []
            top = w(_grid((-hx, -hy), (hx, hy), 3, 3), hz)
            pts.append(top)
            nrm.append(np.tile([0, 0, 1.0], (len(top), 1)))
            for (ax, sgn) in ((0, 1), (0, -1), (1, 1), (1, -1)):
                g = _grid((-1, 0), (1, 1), 3, 3)
                loc = np.zeros((len(g), 2))
                if ax == 0:
                    loc[:, 0], loc[:, 1] = sgn * hx, g[:, 0] * hy
                else:
                    loc[:, 1], loc[:, 0] = sgn * hy, g[:, 0] * hx
                q = w(loc, 0.0)
                q[:, 2] = g[:, 1] * hz
                pts.append(q)
                n2 = np.zeros(2)
                n2[ax] = sgn
                nn = R @ n2
                nrm.append(np.tile([nn[0], nn[1], 0.0], (len(g), 1)))
            return np.vstack(pts), np.vstack(nrm)
        if t == "ramp":
            L, T, wd, h = p["slope_length_m"], p["top_length_m"], p["width_m"], p.get("height_m", 0.0)
            total = p.get("total_length_m", L * 2 + T)
            g = _grid((0.0, -wd / 2), (total, wd / 2), 8, 3)
            x = g[:, 0]
            z = np.where(x < L, x / L * h, np.where(x < L + T, h, np.maximum(0.0, h * (1 - (x - L - T) / L)))) + 0.003
            return np.column_stack([w(g, 0.0)[:, :2], z]), None
        if t == "goal":
            W, Hh, D, ps = p["width_m"], p["height_m"], p["depth_m"], p["post_size_m"]
            zs = np.linspace(0.02, Hh - 0.02, 5)
            posts = []
            for sgn in (1, -1):
                base = w(np.array([[0.0, sgn * (W / 2 + ps / 2)]]), 0.0)[0]
                posts.append(np.column_stack([np.repeat(base[None, :2], len(zs), 0), zs]))
            bar = w(np.column_stack([np.zeros(6), np.linspace(-W / 2, W / 2, 6)]), Hh + ps / 2)
            back = w(np.column_stack([np.full(12, D - 0.005), np.tile(np.linspace(-W / 2 + 0.03, W / 2 - 0.03, 4), 3)]), 0.0)
            back[:, 2] = np.repeat(np.linspace(0.03, Hh - 0.03, 3), 4)
            return np.vstack([*posts, bar, back]), None
        return np.zeros((0, 3)), None

    def visible_set(self, seg_m: np.ndarray, T_world_cam: np.ndarray, K_model: np.ndarray, states: list[dict]) -> dict:
        n = self.pp.model_size
        cam_pos = T_world_cam[:3, 3]
        out = {}
        for st in states:
            mid = st["id"]
            if mid not in self.geoms:
                continue
            gids = self.geoms[mid]
            mask = np.isin(seg_m, gids)
            area = int(mask.sum())
            bbox = None
            if area:
                vv, uu = np.nonzero(mask)
                bbox = [int(uu.min()), int(vv.min()), int(uu.max()), int(vv.max())]
            pts, nrm = self._samples(st)
            facing = np.ones(len(pts), bool) if nrm is None else ((cam_pos - pts) * nrm).sum(1) > 0
            in_view = seen = 0
            for pnt in pts[facing]:
                uv = ground_to_pixel(pnt, K_model, T_world_cam, n, n)
                if uv is None:
                    continue
                u, v = int(round(uv[0])), int(round(uv[1]))
                if not self.valid[v, u]:
                    continue
                in_view += 1
                if np.isin(seg_m[max(0, v - 1):v + 2, max(0, u - 1):u + 2], gids).any():
                    seen += 1
            nf = int(facing.sum())
            out[mid] = {"type": st["type"], "area_px": area, "bbox_uv": bbox, "in_image": bool(area > 0 or in_view > 0),
                        "n_facing": nf, "n_in_view": in_view, "n_seen": seen,
                        "in_view_frac": (in_view / nf) if nf else math.nan,
                        "occluded_frac": (1.0 - seen / in_view) if in_view else math.nan}
        return out
