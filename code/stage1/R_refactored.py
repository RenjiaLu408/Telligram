# -*- coding: utf-8 -*-
"""R_refactored.py

Diffvg-heavy rendering façade for TRAINING.

Train-side should import this module (diffvg/shapely/PIL path).
Topo-side should import util_refactored.py directly (NO diffvg dependency).

Public API is aligned to what your training script previously used from
test_render_camel_skeleton as R.

NOTE: This module imports `skeleton_char_deform_weld.py` for model types/utilities.
"""

from __future__ import annotations
from typing import Tuple

import numpy as np
import torch
import pydiffvg as dvg

from skeleton_char_deform_weld_zero import SkeletonCharDeform, glyph_xy_to_canvas_xy
import util_refactored as U


def init_diffvg_cpu():
    dvg.set_use_gpu(False)


# Re-export light ops (single source of truth)
soft_union_disks_alpha = U.soft_union_disks_alpha
sample_joint_strokes_no_cone_to_zero = U.sample_joint_strokes_no_cone_to_zero
sample_joint_edges_no_cone_to_zero = U.sample_joint_edges_no_cone_to_zero
build_alpha_from_PRS = U.build_alpha_from_PRS
stroke_endpoints_idx = U.stroke_endpoints_idx
graph_endpoints_idx = U.graph_endpoints_idx
build_two_bridges_soft_adjacent_only = U.build_two_bridges_soft_adjacent_only
build_bridges_soft_adjacent_only = U.build_bridges_soft_adjacent_only
collect_outlineplus_bridge_debug = U.collect_outlineplus_bridge_debug



def sample_joint_strokes_canvas(
    P_xy: torch.Tensor,          # (Nj,2) pixel coords in canvas domain
    R_px: torch.Tensor,          # (Nj,)  radii in pixels in canvas domain
    S: torch.Tensor,             # (Ns,2) [s,e) strokes
    *,
    samples_per_seg: int = 8,
    radius_boost: float = 1.0,
    disable_eps: float = 1e-4,
    include_disks: bool = True,
    include_segments: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Back-compat wrapper used by your training / tidy / topo scripts.

    Historically this lived in test_render_camel_skeleton.py.
    We keep the name stable, but the implementation is now the single
    source-of-truth sampler in util_refactored, with the "no cone into
    zero-radius" policy.
    """
    return U.sample_joint_strokes_no_cone_to_zero(
        P_xy,
        R_px,
        S,
        samples_per_seg=int(samples_per_seg),
        radius_boost=float(radius_boost),
        disable_eps=float(disable_eps),
        include_disks=bool(include_disks),
        include_segments=bool(include_segments),
    )


def sample_joint_edges_canvas(
    P_xy: torch.Tensor,          # (Nj,2) pixel coords in canvas domain
    R_px: torch.Tensor,          # (Nj,)  radii in pixels in canvas domain
    edges: torch.Tensor,         # (E,2) undirected edges
    *,
    samples_per_seg: int = 8,
    radius_boost: float = 1.0,
    disable_eps: float = 1e-4,
    include_disks: bool = True,
    include_segments: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Graph-edge sampler (no cone into zero-radius)."""
    return U.sample_joint_edges_no_cone_to_zero(
        P_xy,
        R_px,
        edges,
        samples_per_seg=int(samples_per_seg),
        radius_boost=float(radius_boost),
        disable_eps=float(disable_eps),
        include_disks=bool(include_disks),
        include_segments=bool(include_segments),
    )
def _subsample_idx(n: int, max_pts: int, device) -> torch.Tensor:
    if max_pts is None or max_pts <= 0 or n <= max_pts:
        return torch.arange(n, device=device, dtype=torch.long)
    t = torch.linspace(0, n, steps=max_pts, device=device, dtype=torch.float32)[:-1]
    idx = torch.clamp(t.floor().to(torch.long), 0, n - 1)
    return idx


def _render_alpha_from_polygons_cpu(polys_any, W, H, *, spp=1, seed=0, even_odd_rule=False):
    if not polys_any:
        return torch.zeros(1, 1, H, W, dtype=torch.float32, device="cpu")

    black = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float32, device="cpu")
    render = dvg.RenderFunction.apply

    shapes = []
    for pts_any in polys_any:
        pts = pts_any.to(device="cpu", dtype=torch.float32).contiguous()
        pts = torch.nan_to_num(pts, nan=0.0, posinf=0.0, neginf=0.0)
        pts = torch.clamp(pts, -1e4, 1e4)
        if pts.shape[0] >= 3:
            shapes.append(dvg.Polygon(points=pts, is_closed=True))

    if not shapes:
        return torch.zeros(1, 1, H, W, dtype=torch.float32, device="cpu")

    shape_ids = torch.arange(len(shapes), dtype=torch.int32, device="cpu")
    groups = [
        dvg.ShapeGroup(
            shape_ids=shape_ids,
            fill_color=black,
            stroke_color=None,
            use_even_odd_rule=bool(even_odd_rule),
        )
    ]

    scene_args = dvg.RenderFunction.serialize_scene(W, H, shapes, groups)
    img = render(W, H, spp, spp, seed, None, *scene_args).clamp(0.0, 1.0)
    a = img[..., 3].unsqueeze(0).unsqueeze(0)
    return a


def compute_canvas_normalize_from_points(points_xy: torch.Tensor, W: int, H: int, margin: float):
    if points_xy.numel() == 0:
        device = points_xy.device
        return (
            torch.tensor([(W - 1) * 0.5, (H - 1) * 0.5], device=device),
            1.0,
            torch.tensor([(W - 1) * 0.5, (H - 1) * 0.5], device=device),
        )

    min_xy = points_xy.min(dim=0).values
    max_xy = points_xy.max(dim=0).values
    size = (max_xy - min_xy).clamp(min=1e-6)
    src_center = 0.5 * (min_xy + max_xy)
    dst_center = points_xy.new_tensor([(W - 1) * 0.5, (H - 1) * 0.5])

    avail_w = max(1.0, float(W) - 2.0 * float(margin))
    avail_h = max(1.0, float(H) - 2.0 * float(margin))
    s = float(min(avail_w / float(size[0].item()), avail_h / float(size[1].item())))

    return src_center, s, dst_center


def apply_canvas_normalize(points_xy: torch.Tensor, src_center: torch.Tensor, s: float, dst_center: torch.Tensor):
    return (points_xy - src_center) * s + dst_center


def _get_joint_r_pix_tensor(m: SkeletonCharDeform) -> torch.Tensor:
    jr = getattr(m, "joint_r_pix", None)
    return jr() if callable(jr) else jr


def joints_canvas_and_radii(m: SkeletonCharDeform, W: int, H: int, device: torch.device):
    P_g = m.joint_xy.to(device=device, dtype=torch.float32)
    if hasattr(m, "_apply_affine_glyph"):
        P_g = m._apply_affine_glyph(P_g)
    P_c = glyph_xy_to_canvas_xy(P_g, m.bbox, m.s_box, W, H, flip_y=bool(getattr(m, "flip_y", True)))

    R_pix = _get_joint_r_pix_tensor(m).to(device=device, dtype=torch.float32).view(-1)
    mask_res_src = int(getattr(m, "mask_res_src", W))
    R_c = R_pix * (float(W) / float(mask_res_src))
    return P_c, R_c


def render_outline_or_both_word_rgba(
    models,
    W: int,
    H: int,
    device: torch.device,
    *,
    mode: str,
    spp: int,
    seed: int,
    max_poly_pts: int,
    normalize_word: bool,
    margin: float,
    fixed_norm: Tuple[torch.Tensor, float, torch.Tensor] | None = None,
):
    assert mode in ("outline", "both")

    poly_groups = []
    flat_pts = []

    for m in models:
        out_xy, in_xy = m.outline_inline_canvas()
        polys = []

        for (s0, e0) in m.outline_strokes.tolist():
            s0 = int(s0); e0 = int(e0)
            if e0 - s0 < 3:
                continue
            pts = out_xy[s0:e0]
            idx = _subsample_idx(int(pts.shape[0]), int(max_poly_pts), device=pts.device)
            p = pts[idx]
            polys.append(p)
            flat_pts.append(p.reshape(-1, 2))

        if mode == "both":
            for (s1, e1) in m.inline_strokes.tolist():
                s1 = int(s1); e1 = int(e1)
                if e1 - s1 < 3:
                    continue
                pts = in_xy[s1:e1]
                idx = _subsample_idx(int(pts.shape[0]), int(max_poly_pts), device=pts.device)
                p = pts[idx]
                polys.append(p)
                flat_pts.append(p.reshape(-1, 2))

        poly_groups.append(polys)

    if flat_pts:
        all_pts = torch.cat(flat_pts, dim=0)
    else:
        all_pts = torch.zeros((0, 2), device=device, dtype=torch.float32)

    if fixed_norm is not None:
        src_center, sN, dst_center = fixed_norm
        src_center = src_center.to(device=device, dtype=torch.float32).view(2)
        dst_center = dst_center.to(device=device, dtype=torch.float32).view(2)
        sN = float(sN)
        poly_groups_norm = []
        for polys in poly_groups:
            poly_groups_norm.append([apply_canvas_normalize(p, src_center, sN, dst_center) for p in polys])
        poly_groups = poly_groups_norm
    elif normalize_word and all_pts.numel() > 0:
        src_center, sN, dst_center = compute_canvas_normalize_from_points(all_pts, W, H, margin=float(margin))
        poly_groups_norm = []
        for polys in poly_groups:
            poly_groups_norm.append([apply_canvas_normalize(p, src_center, sN, dst_center) for p in polys])
        poly_groups = poly_groups_norm
    else:
        src_center = all_pts.new_tensor([(W - 1) * 0.5, (H - 1) * 0.5])
        dst_center = src_center.clone()
        sN = 1.0

    outs_cpu = []
    for polys in poly_groups:
        outs_cpu.append(_render_alpha_from_polygons_cpu(polys, W=W, H=H, spp=spp, seed=seed))
    a_cpu_all = torch.cat(outs_cpu, dim=0).clamp(0.0, 1.0)
    a_chars = a_cpu_all.to(device=device)

    a_union = 1.0 - torch.prod(1.0 - a_chars.clamp(0, 1), dim=0)
    rgb = torch.zeros(H, W, 3, dtype=torch.float32, device=device)
    rgba = torch.cat([rgb, a_union.permute(1, 2, 0)], dim=-1).clamp(0.0, 1.0)

    return rgba, (src_center, float(sN), dst_center)


@torch.no_grad()
def render_both_fixed_word_rgba(
    models,
    W: int,
    H: int,
    device,
    *,
    spp: int = 1,
    seed: int = 0,
    max_poly_pts: int = 0,
    normalize_word: bool = True,
    margin: float = 10.0,
    ss: int = 4,
    simplify_tol: float = 0.0,
    close_px: int = 0,
):
    from PIL import Image, ImageDraw

    from shapely.geometry import Polygon, MultiPolygon, GeometryCollection, box
    from shapely.ops import unary_union
    try:
        from shapely.validation import make_valid as _make_valid
    except Exception:
        _make_valid = None

    def _subsample_np(xy: np.ndarray, max_pts_: int) -> np.ndarray:
        if max_pts_ is None or max_pts_ <= 0 or xy.shape[0] <= max_pts_:
            return xy
        idx = np.linspace(0, xy.shape[0] - 1, num=max_pts_, dtype=np.int64)
        return xy[idx]

    def _clean_ring_np(xy: np.ndarray):
        if xy is None or xy.size == 0:
            return None
        xy = xy[np.isfinite(xy).all(axis=1)]
        if xy.shape[0] < 3:
            return None
        keep = [0]
        for i in range(1, xy.shape[0]):
            if np.max(np.abs(xy[i] - xy[keep[-1]])) > 1e-6:
                keep.append(i)
        xy = xy[np.array(keep, dtype=np.int64)]
        if xy.shape[0] < 3:
            return None
        if np.max(np.abs(xy[0] - xy[-1])) > 1e-6:
            xy = np.vstack([xy, xy[0]])
        if xy.shape[0] < 4:
            return None
        return xy

    def _fix_geom(g):
        if g is None:
            return None
        try:
            if _make_valid is not None:
                g = _make_valid(g)
        except Exception:
            pass
        try:
            g = g.buffer(0)
        except Exception:
            pass
        return g

    def _rasterize_geom_alpha(g_word, W_: int, H_: int, ss_: int) -> np.ndarray:
        HH = int(H_) * int(ss_)
        WW = int(W_) * int(ss_)
        img = Image.new("L", (WW, HH), 0)
        draw = ImageDraw.Draw(img)

        def _draw_poly(poly: Polygon, fill: int):
            ext = np.asarray(poly.exterior.coords, np.float32)
            ext = np.round(ext * float(ss_)).astype(np.int32)
            draw.polygon([tuple(p) for p in ext], fill=fill)
            for hole in poly.interiors:
                h = np.asarray(hole.coords, np.float32)
                h = np.round(h * float(ss_)).astype(np.int32)
                draw.polygon([tuple(p) for p in h], fill=0)

        if g_word is None or g_word.is_empty:
            return np.zeros((H_, W_), np.float32)

        if isinstance(g_word, Polygon):
            _draw_poly(g_word, 255)
        elif isinstance(g_word, MultiPolygon):
            for poly in g_word.geoms:
                _draw_poly(poly, 255)
        elif isinstance(g_word, GeometryCollection):
            for geom in g_word.geoms:
                if isinstance(geom, Polygon):
                    _draw_poly(geom, 255)
                elif isinstance(geom, MultiPolygon):
                    for poly in geom.geoms:
                        _draw_poly(poly, 255)

        a = np.asarray(img, np.float32) / 255.0
        if ss_ > 1:
            a = a.reshape(H_, ss_, W_, ss_).mean(axis=(1, 3))
        return a

    rings_outer = []
    rings_holes = []
    all_pts = []

    for m in models:
        out_xy, in_xy = m.outline_inline_canvas()

        for (s0, e0) in m.outline_strokes.tolist():
            s0 = int(s0); e0 = int(e0)
            if e0 - s0 < 3:
                continue
            pts = out_xy[s0:e0].detach().cpu().numpy().astype(np.float32)
            pts = _subsample_np(pts, int(max_poly_pts))
            pts = _clean_ring_np(pts)
            if pts is None:
                continue
            rings_outer.append(pts)
            all_pts.append(pts[:, :2])

        for (s1, e1) in m.inline_strokes.tolist():
            s1 = int(s1); e1 = int(e1)
            if e1 - s1 < 3:
                continue
            pts = in_xy[s1:e1].detach().cpu().numpy().astype(np.float32)
            pts = _subsample_np(pts, int(max_poly_pts))
            pts = _clean_ring_np(pts)
            if pts is None:
                continue
            rings_holes.append(pts)
            all_pts.append(pts[:, :2])

    if all_pts:
        all_pts_np = np.concatenate(all_pts, axis=0)
        all_pts_t = torch.from_numpy(all_pts_np).to(device=device, dtype=torch.float32)
    else:
        all_pts_t = torch.zeros((0, 2), device=device, dtype=torch.float32)

    if bool(normalize_word) and all_pts_t.numel() > 0:
        src_center, sN, dst_center = compute_canvas_normalize_from_points(all_pts_t, int(W), int(H), margin=float(margin))
        src_center_np = src_center.detach().cpu().numpy().astype(np.float32)
        dst_center_np = dst_center.detach().cpu().numpy().astype(np.float32)

        def _norm_ring(ring: np.ndarray) -> np.ndarray:
            xy = ring[:, :2]
            xy = (xy - src_center_np[None, :]) * float(sN) + dst_center_np[None, :]
            ring2 = ring.copy()
            ring2[:, :2] = xy
            return ring2

        rings_outer = [_norm_ring(r) for r in rings_outer]
        rings_holes = [_norm_ring(r) for r in rings_holes]
    else:
        src_center = all_pts_t.new_tensor([(W - 1) * 0.5, (H - 1) * 0.5])
        dst_center = src_center.clone()
        sN = 1.0

    outers = []
    for r in rings_outer:
        try:
            p = Polygon(r[:, :2])
            if simplify_tol and simplify_tol > 0:
                p = p.simplify(float(simplify_tol))
            p = _fix_geom(p)
            if p is not None and (not p.is_empty):
                outers.append(p)
        except Exception:
            pass

    holes = []
    for r in rings_holes:
        try:
            p = Polygon(r[:, :2])
            if simplify_tol and simplify_tol > 0:
                p = p.simplify(float(simplify_tol))
            p = _fix_geom(p)
            if p is not None and (not p.is_empty):
                holes.append(p)
        except Exception:
            pass

    g_outer = unary_union(outers) if outers else None
    g_hole = unary_union(holes) if holes else None

    g_word = g_outer
    try:
        if g_word is not None and g_hole is not None and (not g_hole.is_empty):
            g_word = g_word.difference(g_hole)
        g_word = _fix_geom(g_word) if g_word is not None else None
    except Exception:
        pass

    try:
        g_word = g_word.intersection(box(0, 0, W - 1, H - 1)) if g_word is not None else None
        g_word = _fix_geom(g_word) if g_word is not None else None
    except Exception:
        pass

    alpha = _rasterize_geom_alpha(g_word, W_=int(W), H_=int(H), ss_=int(ss))
    a = torch.from_numpy(alpha).to(device=device, dtype=torch.float32).view(int(H), int(W), 1).clamp(0.0, 1.0)
    rgb = torch.zeros(int(H), int(W), 3, device=device, dtype=torch.float32)
    rgba = torch.cat([rgb, a], dim=-1).clamp(0.0, 1.0)
    return rgba, (src_center, float(sN), dst_center)
