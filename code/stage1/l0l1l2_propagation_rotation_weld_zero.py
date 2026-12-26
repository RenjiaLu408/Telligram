# -*- coding: utf-8 -*-
"""
l0l1l2_propagation_rotation.py

把 joint_xy 的梯度视为“节点力场”，做 L0/L1/L2 分解，并覆写参数 grads：

  - L0 -> translate/log_scale/theta
  - L1 -> log_scale_xy
  - L2 -> joint_xy (graph smooth)
  - optional residual -> joint_xy

新增：更直观的总开关（同一套开关同时支持 decompose_L0_L1_L2 / override_grads_L0L1L2）
  use_L0/use_L1/use_L2/use_res: Optional[bool]
    - None: 沿用旧参数（apply_L0/apply_L1/apply_L2/use_residual/enable_L1_proj）
    - True/False: 直接覆盖对应层

注意：
  - L1 必须“真的打开”：enable_L1_proj=True 且 apply_L1=True（用 use_L1=True 可以一键处理）
  - joint_xy 的更新由 (L2 + residual_weight*res) 自由拼装（res 可在 L2 关闭时直接等于 R2）

新增：避免“一步跨出去”的 theta 上限吸收
  - 参数：theta_max_abs（弧度，<=0 表示关闭）
  - 参数：theta_lr（默认 1.0；用于把 a0[3] 映射到“单步的实际 theta 增量”）

新增（本次给你解决 global_L0=True 但想保留 per-glyph scale 的需求）：
  - override_grads_L0L1L2 新增参数 global_L0_mode:
      "all"        : tx/ty/log_scale/theta 全共享（原 global_L0=True 的语义）
      "trans"      : 只共享 tx/ty；log_scale/theta 每 glyph 独立（推荐你用这个）
      "trans_theta": 共享 tx/ty/theta；log_scale 每 glyph 独立

  你想“global_L0=True 但每字母能单独 scale”，就用：
      global_L0=True, global_L0_mode="trans"
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional, Callable

import torch
import calli_node_policy as NP
from skeleton_char_deform_weld_zero import glyph_xy_to_canvas_xy

try:
    from topo_constraint_projection import (
        ProjectionCfg as VSDConstraintProjectionCfg,
        project_displacement_with_constraints as project_displacement_with_constraints,
    )
    _HAS_VSD_CONSTRAINT_PROJ = True
except Exception as _e:
    print("[warn] l0l1l2 VSD constraint projection unavailable:", repr(_e))
    VSDConstraintProjectionCfg = None  # type: ignore[assignment]
    project_displacement_with_constraints = None
    _HAS_VSD_CONSTRAINT_PROJ = False

# ---------------- basics ----------------
def _as_float32(x: torch.Tensor) -> torch.Tensor:
    return x.to(dtype=torch.float32)


def _safe_inverse_2x2(M: torch.Tensor, eps: float = 1e-10) -> torch.Tensor:
    # (2,2)
    det = M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]
    if float(abs(det).item()) < eps:
        M = M + eps * torch.eye(2, device=M.device, dtype=M.dtype)
    return torch.inverse(M)


def _unique_undirected_edges(e: torch.Tensor) -> torch.Tensor:
    """
    e: (E,2) long, undirected.
    normalize to i<j and unique.
    """
    if e is None or e.numel() == 0:
        dev = e.device if isinstance(e, torch.Tensor) else "cpu"
        return torch.zeros((0, 2), dtype=torch.long, device=dev)
    e = e.reshape(-1, 2).to(torch.long)
    i = torch.minimum(e[:, 0], e[:, 1])
    j = torch.maximum(e[:, 0], e[:, 1])
    e2 = torch.stack([i, j], dim=1)
    e2 = torch.unique(e2, dim=0)
    e2 = e2[e2[:, 0] != e2[:, 1]]
    return e2


def _enabled_mask_from_model(m, Nj: int, device: torch.device) -> torch.Tensor:
    """BoolTensor[Nj] where True means joint is enabled.

    Priority:
      1) model.joint_enabled_mask() if present
      2) model.joint_active (buffer)
      3) derive from joint_r_pix (> eps) via calli_node_policy

    This is used to:
      - filter L2 edges / weld pairs / pseudo edges
      - mask grads/deltas so r==0 joints stay truly inactive
    """
    try:
        if hasattr(m, 'joint_enabled_mask') and callable(getattr(m, 'joint_enabled_mask')):
            en = m.joint_enabled_mask()
            if isinstance(en, torch.Tensor) and int(en.numel()) == int(Nj):
                return en.to(device=device, dtype=torch.bool).view(-1)
    except Exception:
        print("[l0l1l2 assert]: NP WRONG!")

    try:
        en = getattr(m, 'joint_active', None)
        if isinstance(en, torch.Tensor) and int(en.numel()) == int(Nj):
            return en.to(device=device, dtype=torch.bool).view(-1)
    except Exception:
        print("[l0l1l2 assert]: NP WRONG!")

    # fallback: infer from radius
    eps = float(getattr(m, 'zero_radius_eps', 1e-4))
    r = NP.get_joint_r_pix(m).to(device=device)
    return NP.enabled_mask_from_radii(r, zero_radius_eps=eps).to(device=device, dtype=torch.bool).view(-1)


def _pick_source_idx_from_disp(
    d_canvas: torch.Tensor,
    *,
    topk: int,
    min_disp_px: float,
) -> Optional[torch.Tensor]:
    if d_canvas.ndim != 2 or int(d_canvas.shape[0]) <= 0:
        return None
    mag = torch.linalg.norm(d_canvas, dim=1)
    idx = torch.where(mag >= float(min_disp_px))[0]
    if idx.numel() == 0:
        return None
    k = int(topk)
    if k > 0 and idx.numel() > k:
        vals = mag[idx]
        _, ord_ = torch.topk(vals, k=k, largest=True, sorted=False)
        idx = idx[ord_]
    return idx.to(dtype=torch.long)



def _post_delta_to_canvas_delta(
    d_post: torch.Tensor,
    *,
    s_box: float,
    W: int,
    H: int,
    flip_y: bool,
) -> torch.Tensor:
    sx = float(W) / max(1e-8, float(s_box))
    sy = float(H) / max(1e-8, float(s_box))
    d = d_post.to(torch.float32).clone()
    d[:, 0] = d[:, 0] * sx
    d[:, 1] = d[:, 1] * sy
    if bool(flip_y):
        d[:, 1] = -d[:, 1]
    return d


def _canvas_delta_to_post_delta(
    d_canvas: torch.Tensor,
    *,
    s_box: float,
    W: int,
    H: int,
    flip_y: bool,
) -> torch.Tensor:
    sx = float(s_box) / max(1e-8, float(W))
    sy = float(s_box) / max(1e-8, float(H))
    d = d_canvas.to(torch.float32).clone()
    if bool(flip_y):
        d[:, 1] = -d[:, 1]
    d[:, 0] = d[:, 0] * sx
    d[:, 1] = d[:, 1] * sy
    return d


def _polygon_area_abs(poly_xy: torch.Tensor) -> torch.Tensor:
    if poly_xy.ndim != 2 or poly_xy.shape[0] < 3:
        return torch.zeros((), device=poly_xy.device, dtype=torch.float32)
    x = poly_xy[:, 0]
    y = poly_xy[:, 1]
    area2 = torch.sum(x * torch.roll(y, shifts=-1, dims=0) - y * torch.roll(x, shifts=-1, dims=0))
    return 0.5 * torch.abs(area2.to(torch.float32))


def _reconstruct_inline_post_points(m, joint_xy_pre: torch.Tensor) -> torch.Tensor:
    """Reconstruct inline contour points in post-affine glyph space from joint_xy_pre."""
    if not hasattr(m, "inline_bind_joint_idx"):
        return joint_xy_pre.new_zeros((0, 2), dtype=torch.float32)
    idx = getattr(m, "inline_bind_joint_idx")
    if (not isinstance(idx, torch.Tensor)) or idx.numel() == 0:
        return joint_xy_pre.new_zeros((0, 2), dtype=torch.float32)

    dev = joint_xy_pre.device
    idx = idx.to(device=dev, dtype=torch.long).reshape(-1, 2)
    t = getattr(m, "inline_bind_joint_t", None)
    d = getattr(m, "inline_bind_dir", None)
    a = getattr(m, "inline_bind_alpha", None)
    if (not isinstance(t, torch.Tensor)) or (not isinstance(d, torch.Tensor)) or (not isinstance(a, torch.Tensor)):
        return joint_xy_pre.new_zeros((0, 2), dtype=torch.float32)
    t = t.to(device=dev, dtype=torch.float32).view(-1)
    d = d.to(device=dev, dtype=torch.float32).reshape(-1, 2)
    a = a.to(device=dev, dtype=torch.float32).view(-1)

    K = int(idx.shape[0])
    if int(t.numel()) != K or int(a.numel()) != K or int(d.shape[0]) != K:
        return joint_xy_pre.new_zeros((0, 2), dtype=torch.float32)

    j0 = idx[:, 0].long()
    j1 = idx[:, 1].long()
    Nj = int(joint_xy_pre.shape[0])
    valid = (j0 >= 0) & (j0 < Nj) & (j1 >= 0) & (j1 < Nj)
    if not bool(valid.all().item()):
        j0 = j0[valid]
        j1 = j1[valid]
        t = t[valid]
        d = d[valid]
        a = a[valid]
        if j0.numel() == 0:
            return joint_xy_pre.new_zeros((0, 2), dtype=torch.float32)

    t2 = t[:, None]
    C = (1.0 - t2) * joint_xy_pre[j0] + t2 * joint_xy_pre[j1]

    # Inline binding uses radius term in glyph units.
    r_pix = NP.get_joint_r_pix(m).to(device=dev, dtype=torch.float32).view(-1)
    mask_res = float(getattr(m, "mask_res", getattr(m, "mask_res_src", 1.0)))
    r_glyph = r_pix * (float(getattr(m, "s_box", 1.0)) / max(1e-8, mask_res))
    R = (1.0 - t) * r_glyph[j0] + t * r_glyph[j1]

    if hasattr(m, "joint_active") and isinstance(m.joint_active, torch.Tensor) and int(m.joint_active.numel()) == Nj:
        en = m.joint_active.to(device=dev, dtype=torch.bool).view(-1)
    else:
        en = (r_pix > 1e-4)
    a0 = en[j0]
    a1 = en[j1]
    m01 = a0 & (~a1)
    m10 = (~a0) & a1
    m00 = (~a0) & (~a1)
    if bool(m01.any().item()):
        C = torch.where(m01[:, None], joint_xy_pre[j0], C)
        R = torch.where(m01, r_glyph[j0], R)
    if bool(m10.any().item()):
        C = torch.where(m10[:, None], joint_xy_pre[j1], C)
        R = torch.where(m10, r_glyph[j1], R)
    if bool(m00.any().item()):
        R = torch.where(m00, torch.zeros_like(R), R)

    P_pre = C + (a * R)[:, None] * d
    if hasattr(m, "_apply_affine_glyph"):
        P_post = m._apply_affine_glyph(P_pre)
    else:
        P_post = P_pre
    return P_post.to(dtype=torch.float32)


def _hole_sentinel_joint_correction_canvas(
    *,
    m,
    P_post_cur: torch.Tensor,
    d_raw_canvas: torch.Tensor,
    canvas_W: int,
    canvas_H: int,
    hole_area_ratio: float,
    hole_h_ratio: float,
    hole_w_ratio: float,
    hole_area_w: float,
    hole_h_w: float,
    hole_w_w: float,
    hole_max_pt_step_px: float,
    hole_joint_max_step_px: float,
    hole_joint_max_frac_raw: float,
    hole_joint_min_step_px: float = 0.0,
    hole_joint_frac_raw_floor_px: float = 0.0,
    hole_closed_rel_thresh: float = 0.2,
    hole_min_ref_area_px2: float = 8.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Build per-joint correction in canvas px to protect hole shape from collapsing/elongating.
    Uses inline contour loops as hole sentinels.
    """
    Nj = int(P_post_cur.shape[0])
    dev = P_post_cur.device
    out = torch.zeros_like(d_raw_canvas, dtype=torch.float32)
    dbg = {
        "loops_total": 0.0,
        "loops_closed": 0.0,
        "loops_active": 0.0,
        "delta_norm_mean_px": 0.0,
        "raw_norm_mean_px": 0.0,
        "cap_mean_px": 0.0,
        "cap_floor_hits": 0.0,
        "cap_floor_hit_ratio": 0.0,
    }
    if Nj <= 0:
        return out, dbg
    if not (hasattr(m, "inline_strokes") and isinstance(m.inline_strokes, torch.Tensor) and m.inline_strokes.numel() > 0):
        return out, dbg
    if not hasattr(m, "joint_xy_init") or (not isinstance(m.joint_xy_init, torch.Tensor)):
        return out, dbg

    P_in_post_cur = _reconstruct_inline_post_points(m, m.joint_xy.detach().to(device=dev, dtype=torch.float32))
    P_in_post_init = _reconstruct_inline_post_points(m, m.joint_xy_init.to(device=dev, dtype=torch.float32))
    if P_in_post_cur.numel() == 0 or tuple(P_in_post_cur.shape) != tuple(P_in_post_init.shape):
        return out, dbg

    bbox_t = m.bbox.detach().to(device=dev, dtype=torch.float32)
    P_in_canvas_cur = glyph_xy_to_canvas_xy(P_in_post_cur, bbox_t, float(m.s_box), int(canvas_W), int(canvas_H), flip_y=bool(getattr(m, "flip_y", True)))
    P_in_canvas_init = glyph_xy_to_canvas_xy(P_in_post_init, bbox_t, float(m.s_box), int(canvas_W), int(canvas_H), flip_y=bool(getattr(m, "flip_y", True)))

    idx_all = m.inline_bind_joint_idx.to(device=dev, dtype=torch.long).reshape(-1, 2)
    t_all = m.inline_bind_joint_t.to(device=dev, dtype=torch.float32).view(-1)
    if int(idx_all.shape[0]) != int(P_in_canvas_cur.shape[0]) or int(t_all.numel()) != int(idx_all.shape[0]):
        return out, dbg

    delta_j = torch.zeros((Nj, 2), device=dev, dtype=torch.float32)
    wacc_j = torch.zeros((Nj,), device=dev, dtype=torch.float32)
    S = m.inline_strokes.to(device=dev, dtype=torch.long).reshape(-1, 2)

    for se in S.tolist():
        s = int(se[0]); e = int(se[1])
        s = max(0, min(int(P_in_canvas_cur.shape[0]) - 1, s))
        e = max(0, min(int(P_in_canvas_cur.shape[0]), e))
        n = int(e - s)
        if n < 3:
            continue
        dbg["loops_total"] += 1.0

        idx = torch.arange(s, e, device=dev, dtype=torch.long)
        pc = P_in_canvas_cur[idx]
        p0 = P_in_canvas_init[idx]

        bb_min = torch.min(pc, dim=0).values
        bb_max = torch.max(pc, dim=0).values
        diag = float(torch.linalg.norm(bb_max - bb_min).item())
        if diag <= 1e-6:
            continue
        closed = float(torch.linalg.norm(pc[0] - pc[-1]).item()) <= float(hole_closed_rel_thresh) * diag
        if not closed:
            continue
        dbg["loops_closed"] += 1.0

        area = float(_polygon_area_abs(pc).item())
        area0 = float(_polygon_area_abs(p0).item())
        if area0 < float(hole_min_ref_area_px2):
            continue
        h = float((bb_max[1] - bb_min[1]).item())
        w = float((bb_max[0] - bb_min[0]).item())
        bb0_min = torch.min(p0, dim=0).values
        bb0_max = torch.max(p0, dim=0).values
        h0 = float((bb0_max[1] - bb0_min[1]).item())
        w0 = float((bb0_max[0] - bb0_min[0]).item())
        if h0 <= 1e-6 or w0 <= 1e-6:
            continue

        minA = float(hole_area_ratio) * area0
        minH = float(hole_h_ratio) * h0
        minW = float(hole_w_ratio) * w0
        da = max(0.0, minA - area)
        dh = max(0.0, minH - h)
        dw = max(0.0, minW - w)
        if (da <= 0.0) and (dh <= 0.0) and (dw <= 0.0):
            continue
        dbg["loops_active"] += 1.0

        c = pc.mean(dim=0, keepdim=True)
        v = pc - c
        vnorm = torch.linalg.norm(v, dim=1, keepdim=True).clamp_min(1e-6)
        vr = v / vnorm
        dpt = torch.zeros_like(pc, dtype=torch.float32)
        if da > 0.0 and float(hole_area_w) > 0.0:
            dpt = dpt + float(hole_area_w) * (da / max(minA, 1e-6)) * vr
        if dh > 0.0 and float(hole_h_w) > 0.0:
            sy = torch.sign(pc[:, 1:2] - c[:, 1:2])
            dpt[:, 1:2] = dpt[:, 1:2] + float(hole_h_w) * (dh / max(minH, 1e-6)) * sy
        if dw > 0.0 and float(hole_w_w) > 0.0:
            sx = torch.sign(pc[:, 0:1] - c[:, 0:1])
            dpt[:, 0:1] = dpt[:, 0:1] + float(hole_w_w) * (dw / max(minW, 1e-6)) * sx

        if float(hole_max_pt_step_px) > 0.0:
            mag = torch.linalg.norm(dpt, dim=1).clamp_min(1e-8)
            sc = torch.minimum(torch.ones_like(mag), torch.full_like(mag, float(hole_max_pt_step_px)) / mag)
            dpt = dpt * sc[:, None]

        ii = idx_all[idx]
        tt = t_all[idx]
        j0 = ii[:, 0].long()
        j1 = ii[:, 1].long()
        w0p = (1.0 - tt).clamp(0.0, 1.0)
        w1p = tt.clamp(0.0, 1.0)
        delta_j.index_add_(0, j0, w0p[:, None] * dpt)
        delta_j.index_add_(0, j1, w1p[:, None] * dpt)
        wacc_j.index_add_(0, j0, w0p)
        wacc_j.index_add_(0, j1, w1p)

    msk = (wacc_j > 0.0)
    if bool(msk.any().item()):
        delta_j[msk] = delta_j[msk] / wacc_j[msk, None].clamp_min(1e-6)

    raw_mag = torch.linalg.norm(d_raw_canvas, dim=1)
    dbg["raw_norm_mean_px"] = float(raw_mag.mean().item())

    has_upper = False
    cap = torch.zeros((Nj,), device=dev, dtype=torch.float32)
    if float(hole_joint_max_step_px) > 0.0:
        cap = torch.full_like(raw_mag, float(hole_joint_max_step_px))
        has_upper = True
    if float(hole_joint_max_frac_raw) > 0.0:
        raw_ref = raw_mag
        if float(hole_joint_frac_raw_floor_px) > 0.0:
            raw_ref = raw_ref.clamp_min(float(hole_joint_frac_raw_floor_px))
        frac_cap = float(hole_joint_max_frac_raw) * raw_ref
        cap = frac_cap if (not has_upper) else torch.minimum(cap, frac_cap)
        has_upper = True

    if has_upper:
        mag = torch.linalg.norm(delta_j, dim=1).clamp_min(1e-8)
        floor_hits = torch.zeros((Nj,), device=dev, dtype=torch.bool)
        if float(hole_joint_min_step_px) > 0.0:
            floor_val = torch.full_like(cap, float(hole_joint_min_step_px))
            floor_hits = (cap < floor_val)
            cap = torch.maximum(cap, floor_val)
            if float(hole_joint_max_step_px) > 0.0:
                cap = torch.minimum(cap, torch.full_like(cap, float(hole_joint_max_step_px)))
        dbg["cap_mean_px"] = float(cap.mean().item())
        dbg["cap_floor_hits"] = float(floor_hits.to(dtype=torch.float32).sum().item())
        dbg["cap_floor_hit_ratio"] = float(floor_hits.to(dtype=torch.float32).mean().item())
        sc = torch.minimum(torch.ones_like(mag), cap / mag)
        delta_j = delta_j * sc[:, None]

    dbg["delta_norm_mean_px"] = float(torch.linalg.norm(delta_j, dim=1).mean().item())
    out = delta_j
    return out, dbg

# ---------------- switches ----------------
def _normalize_layer_switches(
    *,
    use_L0: Optional[bool],
    use_L1: Optional[bool],
    use_L2: Optional[bool],
    use_res: Optional[bool],
    apply_L0: bool,
    apply_L1: bool,
    apply_L2: bool,
    enable_L1_proj: bool,
    use_residual: bool,
) -> Tuple[bool, bool, bool, bool, bool]:
    """
    让 use_L* 作为更直观的总开关（不破坏老参数语义）：
      - use_L0 覆盖 apply_L0
      - use_L1 覆盖 enable_L1_proj + apply_L1（= “真的打开 L1”）
      - use_L2 覆盖 apply_L2
      - use_res 覆盖 use_residual
    """
    if use_L0 is not None:
        apply_L0 = bool(use_L0)

    if use_L1 is not None:
        enable_L1_proj = bool(use_L1)
        apply_L1 = bool(use_L1)

    if use_L2 is not None:
        apply_L2 = bool(use_L2)

    if use_res is not None:
        use_residual = bool(use_res)

    return apply_L0, enable_L1_proj, apply_L1, apply_L2, use_residual


# ---------------- theta cap helpers ----------------
def _theta_step_project_to_bounds(
    theta_cur: float,
    dtheta_raw: float,
    *,
    theta_max_abs: float,
    theta_lr: float = 1.0,
) -> Tuple[float, float, bool]:
    """
    把“本步旋转”裁到不越界（允许命中边界）：
      theta_next = clamp(theta_cur + theta_lr*dtheta_raw, [-max, +max])
      dtheta_eff = (theta_next - theta_cur) / theta_lr

    返回：dtheta_eff, theta_next, clipped?
    """
    if theta_max_abs <= 0.0:
        lr0 = float(theta_lr) if float(theta_lr) != 0.0 else 1.0
        theta_next = theta_cur + lr0 * dtheta_raw
        return float(dtheta_raw), float(theta_next), False

    lr = float(theta_lr)
    if lr == 0.0:
        lr = 1.0

    theta_prop = theta_cur + lr * dtheta_raw
    theta_next = max(min(theta_prop, +theta_max_abs), -theta_max_abs)
    dtheta_eff = (theta_next - theta_cur) / lr
    clipped = abs(theta_next - theta_prop) > 1e-12
    return float(dtheta_eff), float(theta_next), bool(clipped)


def _theta_step_project_to_bounds_shared(
    theta_cur_list: List[float],
    dtheta_raw: float,
    *,
    theta_max_abs: float,
    theta_lr: float = 1.0,
) -> Tuple[float, List[float], bool]:
    """
    shared-theta 版本：给定多个 glyph 的当前 theta，求一个“所有 glyph 都不越界”的共享 dtheta_eff。

    约束：对每个 i，
      -theta_max_abs <= theta_cur[i] + lr * dtheta_eff <= +theta_max_abs

    等价于 dtheta_eff 落在每个 i 的区间交集里；然后把 dtheta_raw clamp 到交集。
    """
    if theta_max_abs <= 0.0:
        lr0 = float(theta_lr) if float(theta_lr) != 0.0 else 1.0
        theta_next = [float(t + lr0 * dtheta_raw) for t in theta_cur_list]
        return float(dtheta_raw), theta_next, False

    lr = float(theta_lr)
    if lr == 0.0:
        lr = 1.0

    # each glyph gives a feasible interval for dtheta
    lo = -1e30
    hi = +1e30
    for t in theta_cur_list:
        t = float(t)
        a = (-float(theta_max_abs) - t) / lr
        b = (+float(theta_max_abs) - t) / lr
        lo_i = min(a, b)
        hi_i = max(a, b)
        lo = max(lo, lo_i)
        hi = min(hi, hi_i)

    # if intersection is empty (shouldn't happen numerically), fall back to per-glyph clamp by taking nearest bound
    if lo > hi:
        # choose the nearest feasible point
        dtheta_eff = lo if dtheta_raw < lo else hi
    else:
        dtheta_eff = min(max(float(dtheta_raw), lo), hi)

    clipped = abs(dtheta_eff - float(dtheta_raw)) > 1e-12
    theta_next = [max(min(float(t) + lr * dtheta_eff, float(theta_max_abs)), -float(theta_max_abs)) for t in theta_cur_list]
    return float(dtheta_eff), theta_next, bool(clipped)


def _refit_L0_txs_under_fixed_theta(
    G_post: torch.Tensor,
    pack,
    *,
    dtheta_eff: float,
    ridge: float,
    solve_cpu: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    固定 theta 分量（dtheta_eff），只拟合 tx/ty/log_scale：
      min_{tx,ty,s} || (tx B_tx + ty B_ty + s B_scale + dtheta_eff B_theta) - G_post ||^2
    等价于：
      min_{tx,ty,s} || (tx B_tx + ty B_ty + s B_scale) - (G_post - dtheta_eff B_theta) ||^2

    返回：
      G_L0_new: (N,2)
      a0_new: (4,) [tx,ty,log_scale,theta]
    """
    if G_post.numel() == 0:
        dev = G_post.device
        return torch.zeros_like(G_post), torch.zeros((4,), device=dev, dtype=torch.float32)

    G_no_theta = G_post - float(dtheta_eff) * pack.B_theta
    G_txs, a3 = _project_ls(
        G_no_theta,
        [pack.B_tx, pack.B_ty, pack.B_scale],
        ridge=float(ridge),
        solve_cpu=bool(solve_cpu),
    )
    tx, ty, dlog = a3[0], a3[1], a3[2]
    dev = G_post.device
    dth = torch.tensor(float(dtheta_eff), device=dev, dtype=torch.float32)
    G_L0_new = tx * pack.B_tx + ty * pack.B_ty + dlog * pack.B_scale + dth * pack.B_theta
    a0_new = torch.stack([tx, ty, dlog, dth])
    return G_L0_new, a0_new


def _fit_scale_only_1d(
    target: torch.Tensor,
    B_scale: torch.Tensor,
    *,
    ridge: float = 1e-6,
    solve_cpu: bool = True,
) -> torch.Tensor:
    """
    1D ridge LS:  min_s || s*B_scale - target ||^2 + ridge*s^2
    return s (scalar tensor on same device)
    """
    dev = target.device
    if target.numel() == 0:
        return torch.zeros((), device=dev, dtype=torch.float32)

    if solve_cpu:
        t = target.reshape(-1).detach().cpu().double()
        b = B_scale.reshape(-1).detach().cpu().double()
        num = (b @ t)
        den = (b @ b) + float(ridge)
        s = (num / den) if float(den) != 0.0 else 0.0
        return torch.tensor(float(s), device=dev, dtype=torch.float32)

    t = target.reshape(-1)
    b = B_scale.reshape(-1)
    num = (b * t).sum()
    den = (b * b).sum() + float(ridge)
    return (num / den).to(dtype=torch.float32)


def _refit_shared_trans_and_per_glyph_scale_under_fixed_theta(
    G_posts: List[torch.Tensor],
    packs: List,
    *,
    dtheta_eff_shared: float,
    ridge: float,
    solve_cpu: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]:
    """
    固定共享 theta = dtheta_eff_shared，拟合：
      - 共享 tx, ty
      - 每 glyph 独立 dlog_i

    目标：min || tx B_tx + ty B_ty + dlog_i B_scale + dtheta B_theta - G_post ||^2

    返回：
      tx, ty (scalar tensors on device)
      dlogs: List[scalar tensor] per glyph
    """
    assert len(G_posts) == len(packs)
    dev = G_posts[0].device

    # Build big A (rows = sum 2Ni, cols = 2 + G)
    rows = 0
    Ns = []
    for G in G_posts:
        Ni = int(G.shape[0])
        Ns.append(Ni)
        rows += 2 * Ni
    Gnum = len(G_posts)
    cols = 2 + Gnum

    if rows == 0:
        tx = torch.zeros((), device=dev, dtype=torch.float32)
        ty = torch.zeros((), device=dev, dtype=torch.float32)
        dlogs = [torch.zeros((), device=dev, dtype=torch.float32) for _ in range(Gnum)]
        return tx, ty, dlogs

    if solve_cpu:
        A = torch.zeros((rows, cols), dtype=torch.double, device="cpu")
        y = torch.zeros((rows, 1), dtype=torch.double, device="cpu")
    else:
        A = torch.zeros((rows, cols), dtype=torch.float32, device=dev)
        y = torch.zeros((rows, 1), dtype=torch.float32, device=dev)

    r0 = 0
    for gi, (G_post, pack, Ni) in enumerate(zip(G_posts, packs, Ns)):
        if Ni == 0:
            continue

        # y_block = vec(G_post - dtheta*B_theta)
        Y_i = (G_post - float(dtheta_eff_shared) * pack.B_theta).reshape(-1, 1)
        Btx = pack.B_tx.reshape(-1, 1)
        Bty = pack.B_ty.reshape(-1, 1)
        Bs = pack.B_scale.reshape(-1, 1)

        if solve_cpu:
            Y_i = Y_i.detach().cpu().double()
            Btx = Btx.detach().cpu().double()
            Bty = Bty.detach().cpu().double()
            Bs = Bs.detach().cpu().double()
        else:
            Y_i = Y_i.to(dtype=torch.float32)
            Btx = Btx.to(dtype=torch.float32)
            Bty = Bty.to(dtype=torch.float32)
            Bs = Bs.to(dtype=torch.float32)

        rr = 2 * Ni
        A[r0:r0 + rr, 0:1] = Btx
        A[r0:r0 + rr, 1:2] = Bty
        A[r0:r0 + rr, 2 + gi: 3 + gi] = Bs
        y[r0:r0 + rr, :] = Y_i
        r0 += rr

    # ridge
    if solve_cpu:
        ATA = A.T @ A + float(ridge) * torch.eye(cols, dtype=torch.double, device="cpu")
        ATy = A.T @ y
        sol = torch.linalg.solve(ATA, ATy).reshape(-1)  # (cols,)
        tx = torch.tensor(float(sol[0].item()), device=dev, dtype=torch.float32)
        ty = torch.tensor(float(sol[1].item()), device=dev, dtype=torch.float32)
        dlogs = [torch.tensor(float(sol[2 + i].item()), device=dev, dtype=torch.float32) for i in range(Gnum)]
        return tx, ty, dlogs

    ATA = A.T @ A + float(ridge) * torch.eye(cols, dtype=torch.float32, device=dev)
    ATy = A.T @ y
    sol = torch.linalg.solve(ATA, ATy).reshape(-1)
    tx = sol[0].to(dtype=torch.float32)
    ty = sol[1].to(dtype=torch.float32)
    dlogs = [sol[2 + i].to(dtype=torch.float32) for i in range(Gnum)]
    return tx, ty, dlogs


# ---------------- affine jacobian ----------------
def affine_J_from_model(m) -> torch.Tensor:
    """
    _apply_affine_glyph 中的线性部分： Pc0 -> Q (axis scale) -> rotate
    row-vector 约定： X = (Pc0 @ diag(S)) @ R
    所以 delta_post = delta_pre @ J, where J = diag(S) @ R
    """
    device = m.joint_xy.device
    log_scale = _as_float32(m.log_scale.detach()).view(1)      # (1,)
    log_sxy = _as_float32(m.log_scale_xy.detach()).view(1, 2)  # (1,2)
    th = _as_float32(m.theta.detach()).view(1)                 # (1,)

    scalar = torch.exp(log_scale)                               # (1,)
    sxy = torch.exp(log_sxy)                                    # (1,2)
    S = (scalar.view(1, 1) * sxy).view(2)                       # (2,)

    cos_t = torch.cos(th)[0]
    sin_t = torch.sin(th)[0]
    R = torch.stack(
        [
            torch.stack([cos_t, -sin_t]),
            torch.stack([sin_t, cos_t]),
        ],
        dim=0,
    ).to(device=device, dtype=torch.float32)  # (2,2)

    J = torch.diag(S) @ R  # (2,2)
    return J


# ---------------- basis building ----------------
@dataclass
class BasisPack:
    B_tx: torch.Tensor      # (N,2)
    B_ty: torch.Tensor      # (N,2)
    B_scale: torch.Tensor   # (N,2)  dP/dlog_scale
    B_theta: torch.Tensor   # (N,2)  dP/dtheta
    B_sx: torch.Tensor      # (N,2)  dP/dlog_sx
    B_sy: torch.Tensor      # (N,2)  dP/dlog_sy

    P_pre: torch.Tensor     # (N,2)
    P_post: torch.Tensor    # (N,2)
    Q: torch.Tensor         # (N,2)
    X: torch.Tensor         # (N,2)


@torch.no_grad()
def build_bases_post_affine(m) -> BasisPack:
    """
    在 post-affine glyph space 上构造 bases，跟你 _apply_affine_glyph 线性化一致。
    """
    device = m.joint_xy.device
    P_pre = _as_float32(m.joint_xy.detach())          # (N,2)
    center = _as_float32(m.center.detach()).view(1, 2)
    Pc0 = P_pre - center

    scalar = torch.exp(_as_float32(m.log_scale.detach())).view(1, 1)
    sxy = torch.exp(_as_float32(m.log_scale_xy.detach())).view(1, 2)
    S = scalar * sxy
    Q = Pc0 * S  # (N,2)

    th = _as_float32(m.theta.detach()).view(1)
    cos_t = torch.cos(th)[0]
    sin_t = torch.sin(th)[0]
    R = torch.stack(
        [
            torch.stack([cos_t, -sin_t]),
            torch.stack([sin_t, cos_t]),
        ],
        dim=0,
    ).to(device=device, dtype=torch.float32)  # (2,2)

    X = Q @ R  # (N,2)

    # P_post (包含 translate)
    P_post = _as_float32(m._apply_affine_glyph(P_pre).detach())

    N = int(P_pre.shape[0])
    ones = torch.ones((N, 1), device=device, dtype=torch.float32)
    zeros = torch.zeros((N, 1), device=device, dtype=torch.float32)
    B_tx = torch.cat([ones, zeros], dim=1)
    B_ty = torch.cat([zeros, ones], dim=1)

    B_scale = X.clone()

    # dR/dtheta = [[-s,-c],[c,-s]]
    dR = torch.stack(
        [
            torch.stack([-sin_t, -cos_t]),
            torch.stack([cos_t, -sin_t]),
        ],
        dim=0,
    ).to(device=device, dtype=torch.float32)
    B_theta = Q @ dR

    # anisotropic
    Qx = torch.stack([Q[:, 0], torch.zeros_like(Q[:, 0])], dim=1)
    Qy = torch.stack([torch.zeros_like(Q[:, 1]), Q[:, 1]], dim=1)
    B_sx = Qx @ R
    B_sy = Qy @ R

    return BasisPack(
        B_tx=B_tx,
        B_ty=B_ty,
        B_scale=B_scale,
        B_theta=B_theta,
        B_sx=B_sx,
        B_sy=B_sy,
        P_pre=P_pre,
        P_post=P_post,
        Q=Q,
        X=X,
    )


# ---------------- projection + smooth solve ----------------
def _project_ls(
    G: torch.Tensor,
    bases: List[torch.Tensor],
    *,
    ridge: float = 1e-6,
    solve_cpu: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    min_a ||A a - g||^2 + ridge||a||^2
    G: (N,2)
    return G_proj: (N,2), a: (m,)
    """
    assert G.ndim == 2 and G.shape[1] == 2
    N = int(G.shape[0])
    m = int(len(bases))
    if N == 0 or m == 0:
        return G.new_zeros((N, 2)), G.new_zeros((m,))

    A = torch.stack([b.reshape(-1) for b in bases], dim=1)  # (2N,m)
    g = G.reshape(-1, 1)  # (2N,1)
    dev = G.device

    if solve_cpu:
        A_ = A.detach().cpu().double()
        g_ = g.detach().cpu().double()
        ATA = A_.T @ A_ + float(ridge) * torch.eye(m, dtype=torch.double)
        ATg = A_.T @ g_
        a_ = torch.linalg.solve(ATA, ATg).reshape(-1)
        proj_ = (A_ @ a_.reshape(m, 1)).reshape(N, 2)
        return proj_.to(dev, torch.float32), a_.to(dev, torch.float32)

    ATA = A.T @ A + float(ridge) * torch.eye(m, device=dev, dtype=torch.float32)
    ATg = A.T @ g
    a = torch.linalg.solve(ATA, ATg).reshape(-1)
    proj = (A @ a.reshape(m, 1)).reshape(N, 2)
    return proj, a


def solve_smooth_graph(
    R: torch.Tensor,
    edges: torch.Tensor,
    *,
    lam: float,
    eps_diag: float = 1e-6,
    solve_cpu: bool = True,
) -> torch.Tensor:
    """
    X = argmin ||X-R||^2 + lam * sum_e ||Xi-Xj||^2
    => (I + lam L)X = R
    """
    assert R.ndim == 2 and R.shape[1] == 2
    N = int(R.shape[0])
    if N == 0 or lam <= 0.0 or edges is None or edges.numel() == 0:
        return R

    dev = R.device
    e = _unique_undirected_edges(edges).to(torch.long)
    if e.numel() == 0:
        return R
    i = e[:, 0]
    j = e[:, 1]

    # degree
    deg = torch.zeros((N,), device=dev, dtype=torch.float32)
    one = torch.ones_like(i, dtype=torch.float32)
    deg.index_add_(0, i, one)
    deg.index_add_(0, j, one)

    A = torch.eye(N, device=dev, dtype=torch.float32)
    diag_idx = torch.arange(N, device=dev)
    A[diag_idx, diag_idx] = 1.0 + float(lam) * deg + float(eps_diag)
    A[i, j] = A[i, j] - float(lam)
    A[j, i] = A[j, i] - float(lam)

    if solve_cpu:
        A_ = A.detach().cpu().double()
        R_ = R.detach().cpu().double()
        X0 = torch.linalg.solve(A_, R_[:, 0:1]).reshape(N, 1)
        X1 = torch.linalg.solve(A_, R_[:, 1:2]).reshape(N, 1)
        return torch.cat([X0, X1], dim=1).to(dev, torch.float32)

    X0 = torch.linalg.solve(A, R[:, 0:1]).reshape(N, 1)
    X1 = torch.linalg.solve(A, R[:, 1:2]).reshape(N, 1)
    return torch.cat([X0, X1], dim=1)
@torch.no_grad()
def solve_smooth_graph_weighted_1d(
    r: torch.Tensor,
    edges: torch.Tensor,
    w: torch.Tensor,
    *,
    lam: float,
    eps_diag: float = 1e-6,
    solve_cpu: bool = True,
) -> torch.Tensor:
    """
    1D weighted smooth:
      x = argmin ||x-r||^2 + lam * sum_k w_k * (x[i_k]-x[j_k])^2

    Supports multi-edges + continuous weights (accumulate).
    """
    assert r.ndim == 1
    N = int(r.numel())
    if N == 0 or float(lam) <= 0.0 or edges is None or edges.numel() == 0:
        return r

    dev = r.device
    e = edges.reshape(-1, 2).to(device=dev, dtype=torch.long)
    w = w.reshape(-1).to(device=dev, dtype=torch.float32)

    i = e[:, 0]
    j = e[:, 1]
    ok = (i != j) & (w > 0)
    i = i[ok]
    j = j[ok]
    w = w[ok]
    if i.numel() == 0:
        return r

    deg = torch.zeros((N,), device=dev, dtype=torch.float32)
    deg.index_add_(0, i, w)
    deg.index_add_(0, j, w)

    A = torch.eye(N, device=dev, dtype=torch.float32)
    diag = torch.arange(N, device=dev)
    A[diag, diag] = 1.0 + float(lam) * deg + float(eps_diag)
    A.index_put_((i, j), A[i, j] - float(lam) * w, accumulate=True)
    A.index_put_((j, i), A[j, i] - float(lam) * w, accumulate=True)

    if solve_cpu:
        A_ = A.detach().cpu().double()
        b_ = r.detach().cpu().double().reshape(N, 1)
        x_ = torch.linalg.solve(A_, b_).reshape(N)
        return x_.to(dev, torch.float32)

    x = torch.linalg.solve(A, r.reshape(N, 1)).reshape(N)
    return x

@torch.no_grad()
def _get_l2_edges_from_model(
    m,
    *,
    edges_mode: str,
    use_npz_weld_pairs: bool = True,
    use_pseudo_edges: bool = True,
) -> torch.Tensor:
    """
    统一从 SkeletonCharDeform 拿 L2 edges，并可选合入 stage3 保存的 weld_pairs / pseudo_edges。
    - edges_mode: "skel" | "bind" | "strokes" | "graph" | "all"
    """
    edges_mode = str(edges_mode)
    if edges_mode == "strokes" and int(getattr(m, "graph_version", 1)) >= 2:
        edges_mode = "graph"
    use_skel = (edges_mode in ("skel", "all"))
    use_bind = (edges_mode in ("bind", "all"))
    use_stk  = (edges_mode in ("strokes", "all"))
    use_graph = (edges_mode in ("graph", "all"))

    if int(getattr(m, "graph_version", 1)) >= 2:
        use_npz_weld_pairs = False

    # 新版 SkeletonCharDeform.l2_edges 有 use_npz_weld_pairs / use_pseudo_edges
    try:
        e = m.l2_edges(
            use_skel_joint_idx=bool(use_skel),
            use_bind_joint_idx=bool(use_bind),
            use_joint_strokes=bool(use_stk),
            use_graph_edges=bool(use_graph),
            use_npz_weld_pairs=bool(use_npz_weld_pairs),
            use_pseudo_edges=bool(use_pseudo_edges),
        )
    except TypeError:
        # 兼容旧版：没有这俩参数
        e = m.l2_edges(
            use_skel_joint_idx=bool(use_skel),
            use_bind_joint_idx=bool(use_bind),
            use_joint_strokes=bool(use_stk),
        )
    return e.to(dtype=torch.long)

# ---------------- edges: weld augmentation ----------------
@torch.no_grad()
def _degree_and_components(N: int, edges: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    return:
      deg: (N,) int64
      comp: (N,) int64 component id (0..C-1)
    """
    dev = edges.device
    deg = torch.zeros((N,), device=dev, dtype=torch.long)
    comp = torch.full((N,), -1, device=dev, dtype=torch.long)

    e = _unique_undirected_edges(edges)
    if e.numel() == 0:
        comp[:] = torch.arange(N, device=dev, dtype=torch.long)
        return deg, comp

    deg.index_add_(0, e[:, 0], torch.ones_like(e[:, 0]))
    deg.index_add_(0, e[:, 1], torch.ones_like(e[:, 1]))

    # BFS components (N small)
    adj = [[] for _ in range(N)]
    ee = e.detach().cpu().tolist()
    for a, b in ee:
        adj[a].append(b)
        adj[b].append(a)

    cid = 0
    for s in range(N):
        if int(comp[s].item()) >= 0:
            continue
        stack = [s]
        comp[s] = cid
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if int(comp[v].item()) < 0:
                    comp[v] = cid
                    stack.append(v)
        cid += 1
    return deg, comp


@torch.no_grad()
def weld_edges_by_eps(
    edges_base: torch.Tensor,
    P_canvas: torch.Tensor,
    *,
    weld_eps_px: float = 2.5,
    endpoints_only: bool = True,
    only_across_components: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    返回：
      edges_base_u
      edges_added_u
      edges_aug_u = union(base, added)
    """
    dev = P_canvas.device
    e0 = _unique_undirected_edges(edges_base).to(device=dev)
    N = int(P_canvas.shape[0])
    if N == 0 or e0.numel() == 0 or weld_eps_px <= 0:
        empty = torch.zeros((0, 2), device=dev, dtype=torch.long)
        return e0, empty, e0

    deg, comp = _degree_and_components(N, e0)

    if endpoints_only:
        nodes = torch.nonzero(deg <= 1, as_tuple=False).view(-1)
    else:
        nodes = torch.arange(N, device=dev, dtype=torch.long)

    if nodes.numel() <= 1:
        empty = torch.zeros((0, 2), device=dev, dtype=torch.long)
        return e0, empty, e0

    pts = P_canvas[nodes]  # (M,2)
    M = int(nodes.numel())
    added = []
    eps2 = float(weld_eps_px) * float(weld_eps_px)

    for a in range(M):
        ia = int(nodes[a].item())
        xa = pts[a]
        for b in range(a + 1, M):
            ib = int(nodes[b].item())
            if only_across_components and int(comp[ia].item()) == int(comp[ib].item()):
                continue
            d2 = float(((xa - pts[b]) ** 2).sum().item())
            if d2 <= eps2:
                i = min(ia, ib)
                j = max(ia, ib)
                added.append([i, j])

    if len(added) == 0:
        empty = torch.zeros((0, 2), device=dev, dtype=torch.long)
        return e0, empty, e0

    e_add = torch.tensor(added, device=dev, dtype=torch.long)
    e_add = _unique_undirected_edges(e_add)
    e_aug = _unique_undirected_edges(torch.cat([e0, e_add], dim=0))
    return e0, e_add, e_aug


# ---------------- main decompose ----------------
@torch.no_grad()
def decompose_L0_L1_L2(
    m,
    G_post: torch.Tensor,
    *,
    # layer switches (new)
    use_L0: Optional[bool] = None,
    use_L1: Optional[bool] = None,
    use_L2: Optional[bool] = None,
    use_res: Optional[bool] = None,
    # legacy switches (kept for backward compat)
    apply_L0: bool = True,
    apply_L1: bool = True,
    apply_L2: bool = True,
    use_residual: bool = False,
    residual_weight: float = 1.0,
    # solvers
    lam_smooth: float = 0.1,
    ridge: float = 1e-6,
    solve_cpu: bool = True,
    # edges
    edges_mode: str = "strokes",  # skel/bind/strokes/graph/all
    weld_eps_px: float = 0.0,
    weld_endpoints_only: bool = True,
    weld_only_across_components: bool = True,
    canvas_W: int = 256,
    canvas_H: int = 256,
    # theta cap
    theta_max_abs: float = 0.0,
    theta_lr: float = 1.0,
        # stage3 saved edges (new)
    use_npz_weld_pairs: bool = True,
    use_pseudo_edges: bool = True,

) -> Dict[str, torch.Tensor]:
    """
    输入：
      G_post: (N,2) “位移/力场”，在 post-affine glyph space
    输出（全量仍保留，但可通过开关置零）：
      G_L0,G_L1,G_L2,G_res, coeffs_L0(4), coeffs_L1(2),
      edges_base, edges_added, edges_aug, edges(alias)
    另外新增：
      G_joint_used: (N,2) 由 (L2 + residual_weight*res) 自由拼装得到（按 use_L2/use_res）

    theta cap 语义：
      认为本步 theta 更新大致是 theta <- theta + theta_lr * a0[3]
      因此会把 a0[3] 裁成刚好不越界。
    """
    apply_L0, enable_L1_proj, apply_L1, apply_L2, use_residual = _normalize_layer_switches(
        use_L0=use_L0,
        use_L1=use_L1,
        use_L2=use_L2,
        use_res=use_res,
        apply_L0=apply_L0,
        apply_L1=apply_L1,
        apply_L2=apply_L2,
        enable_L1_proj=apply_L1,
        use_residual=use_residual,
    )
    enable_L1_proj = apply_L1

    pack = build_bases_post_affine(m)

    # L0
    theta_cur = float(m.theta.detach().view(-1)[0].item()) if hasattr(m, "theta") else 0.0
    dtheta_raw = 0.0
    dtheta_eff = 0.0
    theta_next = theta_cur
    theta_clipped = False

    if apply_L0:
        bases_L0 = [pack.B_tx, pack.B_ty, pack.B_scale, pack.B_theta]
        G_L0_raw, a0_raw = _project_ls(G_post, bases_L0, ridge=float(ridge), solve_cpu=solve_cpu)

        dtheta_raw = float(a0_raw[3].item())
        dtheta_eff, theta_next, theta_clipped = _theta_step_project_to_bounds(
            theta_cur,
            dtheta_raw,
            theta_max_abs=float(theta_max_abs),
            theta_lr=float(theta_lr),
        )

        if float(theta_max_abs) > 0.0 and (theta_clipped or abs(dtheta_eff - dtheta_raw) > 0.0):
            G_L0, a0 = _refit_L0_txs_under_fixed_theta(
                G_post,
                pack,
                dtheta_eff=float(dtheta_eff),
                ridge=float(ridge),
                solve_cpu=bool(solve_cpu),
            )
        else:
            G_L0, a0 = G_L0_raw, a0_raw

        R1 = G_post - G_L0
    else:
        G_L0 = torch.zeros_like(G_post)
        a0 = G_post.new_zeros((4,))
        R1 = G_post

    # L1
    if enable_L1_proj and apply_L1:
        bases_L1 = [pack.B_sx, pack.B_sy]
        G_L1, a1 = _project_ls(R1, bases_L1, ridge=float(ridge), solve_cpu=solve_cpu)
        R2 = R1 - G_L1
    else:
        G_L1 = torch.zeros_like(G_post)
        a1 = G_post.new_zeros((2,))
        R2 = R1

    # edges
    edges_base = _get_l2_edges_from_model(
        m,
        edges_mode=str(edges_mode),
        use_npz_weld_pairs=bool(use_npz_weld_pairs),
        use_pseudo_edges=bool(use_pseudo_edges),
    ).to(device=G_post.device)

    # Drop edges touching DISABLED joints (radius==0 policy)
    try:
        enabled = _enabled_mask_from_model(m, Nj=int(G_post.shape[0]), device=G_post.device)
        edges_base = NP.filter_edges_by_enabled(edges_base, enabled)
    except Exception:
        print("[l0l1l2 assert]: NP WRONG!")

    if int(getattr(m, "graph_version", 1)) >= 2:
        weld_eps_px = 0.0

    if weld_eps_px > 0.0:
        P_c = m.joints_canvas(W=int(canvas_W), H=int(canvas_H)).detach()
        edges_base_u, edges_added, edges_aug = weld_edges_by_eps(
            edges_base,
            P_c,
            weld_eps_px=float(weld_eps_px),
            endpoints_only=bool(weld_endpoints_only),
            only_across_components=bool(weld_only_across_components),
        )
    else:
        edges_base_u = _unique_undirected_edges(edges_base)
        edges_added = torch.zeros((0, 2), device=G_post.device, dtype=torch.long)
        edges_aug = edges_base_u

    # L2 + residual
    if apply_L2:
        G_L2 = solve_smooth_graph(R2, edges_aug, lam=float(lam_smooth), solve_cpu=solve_cpu)
        G_res = R2 - G_L2
    else:
        G_L2 = torch.zeros_like(R2)
        G_res = R2

    # joint assembled
    G_joint_used = torch.zeros_like(R2)
    if apply_L2:
        G_joint_used = G_joint_used + G_L2
    if use_residual and float(residual_weight) != 0.0:
        G_joint_used = G_joint_used + float(residual_weight) * G_res

    dev = G_post.device
    return {
        "G_total": G_post,
        "G_L0": G_L0,
        "G_L1": G_L1,
        "G_L2": G_L2,
        "G_res": G_res,
        "G_joint_used": G_joint_used,
        "coeffs_L0": a0,
        "coeffs_L1": a1,
        "edges_base": edges_base_u,
        "edges_added": edges_added,
        "edges_aug": edges_aug,
        "edges": edges_aug,
        "P_post": pack.P_post,
        "P_pre": pack.P_pre,
        # debug
        "theta_cur": torch.tensor([theta_cur], device=dev, dtype=torch.float32),
        "theta_next": torch.tensor([theta_next], device=dev, dtype=torch.float32),
        "dtheta_raw": torch.tensor([dtheta_raw], device=dev, dtype=torch.float32),
        "dtheta_eff": torch.tensor([dtheta_eff], device=dev, dtype=torch.float32),
        "theta_clipped": torch.tensor([1.0 if theta_clipped else 0.0], device=dev, dtype=torch.float32),
    }


def _project_ls_stacked(
    G_list: List[torch.Tensor],
    bases_list: List[List[torch.Tensor]],
    *,
    ridge: float = 1e-6,
    solve_cpu: bool = True,
) -> Tuple[List[torch.Tensor], torch.Tensor]:
    """
    对多个 glyph 的 G 同时做一个共享系数的投影：
      min_a || A a - g ||^2 + ridge||a||^2
    返回：
      G_proj_list: 每个 glyph 的投影 (Ni,2)
      a: 共享系数 (m,)
    """
    assert len(G_list) == len(bases_list)
    if len(G_list) == 0:
        return [], torch.zeros((0,), dtype=torch.float32)

    dev = G_list[0].device
    m = len(bases_list[0])
    if m == 0:
        return [g.new_zeros(g.shape) for g in G_list], torch.zeros((0,), device=dev, dtype=torch.float32)

    A_blocks = []
    g_blocks = []
    for G, bases in zip(G_list, bases_list):
        assert len(bases) == m
        N = int(G.shape[0])
        if N == 0:
            continue
        A_i = torch.stack([b.reshape(-1) for b in bases], dim=1)  # (2N,m)
        g_i = G.reshape(-1, 1)  # (2N,1)
        A_blocks.append(A_i)
        g_blocks.append(g_i)

    if len(A_blocks) == 0:
        return [g.new_zeros(g.shape) for g in G_list], torch.zeros((m,), device=dev, dtype=torch.float32)

    A = torch.cat(A_blocks, dim=0)
    g = torch.cat(g_blocks, dim=0)

    if solve_cpu:
        A_ = A.detach().cpu().double()
        g_ = g.detach().cpu().double()
        ATA = A_.T @ A_ + float(ridge) * torch.eye(m, dtype=torch.double)
        ATg = A_.T @ g_
        a_ = torch.linalg.solve(ATA, ATg).reshape(-1)
        a = a_.to(dev, torch.float32)
    else:
        ATA = A.T @ A + float(ridge) * torch.eye(m, device=dev, dtype=torch.float32)
        ATg = A.T @ g
        a = torch.linalg.solve(ATA, ATg).reshape(-1)

    # 投影回每个 glyph
    G_proj_list: List[torch.Tensor] = []
    for G, bases in zip(G_list, bases_list):
        N = int(G.shape[0])
        if N == 0:
            G_proj_list.append(G.new_zeros((0, 2)))
            continue
        proj = torch.zeros_like(G)
        for k in range(m):
            proj = proj + a[k] * bases[k]
        G_proj_list.append(proj)
    return G_proj_list, a


@torch.no_grad()
def override_grads_L0L1L2(
    models: List,
    *,
    lam_smooth: float = 0.1,
    ridge: float = 1e-6,
    edges_mode: str = "strokes",  # skel/bind/strokes/graph/all
    solve_cpu: bool = True,

    # kept for API compatibility; not used by this no-eps version
    canvas_W: int = 256,
    canvas_H: int = 256,

    # ---- stage3 npz edges ----
    weld_strength: float = 4.0,          # weight for weld edges (>=0)
    use_npz_weld_pairs: bool = True,
    use_pseudo_edges: bool = True,

    # legacy switches
    apply_L0: bool = True,
    apply_L1: bool = False,
    apply_L2: bool = True,
    enable_L1_proj: bool = False,
    use_residual: bool = False,
    residual_weight: float = 1.0,

    # new simple global switches
    use_L0: Optional[bool] = None,
    use_L1: Optional[bool] = None,
    use_L2: Optional[bool] = None,
    use_res: Optional[bool] = None,

    # shared affine solve
    global_L0: bool = False,
    global_L0_mode: str = "all",  # "all" | "trans" | "trans_theta"
    global_L1: bool = False,

    # L1 safety
    l1_gain: float = 1.0,
    clamp_a1: float = 0.0,
    # ---------------- radius (treat as "res layer") ----------------
    use_radius: bool = False,
    radius_mode: str = "res",            # "res" | "mix" | "raw"
    lam_r_smooth: float = 0.5,           # smooth strength for radius low-freq
    radius_res_weight: float = 0.2,      # weight for r_res
    radius_smooth_weight: float = 0.0,   # weight for r_smooth (only used in "mix")
    clamp_dr: float = 0.5,               # clamp per-step delta in radius space (px)
    radius_remove_mean: bool = True,     # remove global mean (avoid global thick/thin shortcut)
    radius_attr_candidates: Tuple[str, ...] = (
        "joint_r_pix",
        "joint_r",
        "joint_r_canvas",
        "log_joint_r_pix",
        "log_joint_r",
        "log_joint_r_canvas",
    ),
    radius_eps: float = 1e-6,            # for log-param conversion

    # theta cap
    theta_max_abs: float = 0.0,
    theta_lr: float = 1.0,

    # ---------------- VSD geometric hard projection at R2 stage ----------------
    # Applied after R2 is formed (and after optional extra-force R2 injection), before L2 smoothing.
    vsd_constraint_proj_enable: bool = False,
    vsd_constraint_proj_source_topk: int = 4,
    vsd_constraint_proj_source_min_disp_px: float = 0.25,
    vsd_constraint_proj_smooth_lam: float = 0.15,
    vsd_constraint_proj_smooth_iters: int = 1,
    vsd_constraint_proj_no_inward_tau_px: float = 0.0,
    vsd_constraint_proj_capacity_px: float = 1.5,
    vsd_constraint_proj_min_edge_ratio: float = 0.80,
    vsd_constraint_proj_edge_guard_iters: int = 1,
    vsd_constraint_proj_preserve_mean: bool = True,
    vsd_constraint_proj_restore_enable: bool = False,
    vsd_constraint_proj_restore_w: float = 0.08,
    vsd_constraint_proj_restore_start_px: float = 2.0,
    vsd_constraint_proj_restore_band_px: float = 4.0,
    vsd_constraint_proj_restore_max_step_px: float = 0.25,
    vsd_constraint_proj_restore_max_frac: float = 0.35,
    vsd_constraint_proj_hole_enable: bool = False,
    vsd_constraint_proj_hole_area_ratio: float = 0.60,
    vsd_constraint_proj_hole_h_ratio: float = 0.55,
    vsd_constraint_proj_hole_w_ratio: float = 0.55,
    vsd_constraint_proj_hole_area_w: float = 0.50,
    vsd_constraint_proj_hole_h_w: float = 0.35,
    vsd_constraint_proj_hole_w_w: float = 0.35,
    vsd_constraint_proj_hole_max_pt_step_px: float = 0.40,
    vsd_constraint_proj_hole_joint_max_step_px: float = 0.35,
    vsd_constraint_proj_hole_joint_max_frac_raw: float = 0.35,
    vsd_constraint_proj_hole_joint_min_step_px: float = 0.0,
    vsd_constraint_proj_hole_joint_frac_raw_floor_px: float = 0.0,


    # ---------------- extra (e.g. collision / barrier) force injection ----------------
    # NOTE: These hooks inject *forces* in the same convention as G_post/G_r (i.e. G = -grad).
    #
    # extra_force_post_fn:
    #   Signature: fn(act_models) -> List[Tensor(Nj,2)] or None
    #   Returned tensors must be in POST-AFFINE space (same as G_post) and aligned with each model's Nj.
    #   This is intended for differentiable collision/barrier forces.
    #
    # extra_force_post_inject:
    #   "G_post" : add force before L0/L1/L2 decomposition (can affect affine solve)
    #   "R2"     : add force after removing L0/L1 (recommended default)
    #   "G_res"  : add force only into residual channel (strong local effect)
    #
    # extra_force_post_remove_L0_like:
    #   When injecting at R2/G_res, optionally remove L0-like components (tx/ty/theta) from the injected force
    #   to avoid it being realized as a global drift.
    extra_force_post_fn: Optional[Callable[[List], Optional[List[torch.Tensor]]]] = None,
    extra_force_post_weight: float = 1.0,
    extra_force_post_inject: str = "R2",
    extra_force_post_remove_L0_like: bool = True,

    # extra_force_radius_fn:
    #   Signature: fn(act_models) -> List[Tensor(Nj,)] or None
    #   Returned tensors must be in the same convention as G_r (i.e. -grad in radius space).
    #   Typical use: contact-driven radius thinning at collision areas.
    extra_force_radius_fn: Optional[Callable[[List], Optional[List[torch.Tensor]]]] = None,
    extra_force_radius_weight: float = 1.0,
) -> List[Dict]:
    logs: List[Dict] = []

    # ---------------- helpers ----------------
    def _sanitize_edges_no_unique(edges: torch.Tensor, Nj: int, device: torch.device) -> torch.Tensor:
        """
        Like SkeletonCharDeform._sanitize_edges but DOES NOT unique.
        - drop invalid / self-loop
        - undirected canonical (min,max)
        - keep multiplicity
        """
        if edges is None or edges.numel() == 0:
            return torch.zeros((0, 2), dtype=torch.long, device=device)

        e = edges.reshape(-1, 2).to(device=device, dtype=torch.long)
        a = e[:, 0]
        b = e[:, 1]
        valid = (a >= 0) & (b >= 0) & (a < Nj) & (b < Nj) & (a != b)
        e = e[valid]
        if e.numel() == 0:
            return torch.zeros((0, 2), dtype=torch.long, device=device)

        a = torch.minimum(e[:, 0], e[:, 1])
        b = torch.maximum(e[:, 0], e[:, 1])
        return torch.stack([a, b], dim=-1)

    def solve_smooth_graph_weighted(
        R: torch.Tensor,
        edges: torch.Tensor,
        w: torch.Tensor,
        *,
        lam: float,
        eps_diag: float = 1e-6,
        solve_cpu: bool = True,
    ) -> torch.Tensor:
        """
        X = argmin ||X-R||^2 + lam * sum_k w_k * ||X[i_k]-X[j_k]||^2
        Dense solve. Supports multi-edges + continuous weights.
        """
        assert R.ndim == 2 and R.shape[1] == 2

        # NOTE: radius smooth uses solve_smooth_graph_weighted_1d (module-level),
        #       so we keep this 2D variant here untouched.

        N = int(R.shape[0])
        if N == 0 or float(lam) <= 0.0 or edges is None or edges.numel() == 0:
            return R

        dev = R.device
        e = edges.reshape(-1, 2).to(device=dev, dtype=torch.long)
        w = w.reshape(-1).to(device=dev, dtype=torch.float32)

        # drop bad / self-loop / non-positive weight
        i = e[:, 0]
        j = e[:, 1]
        ok = (i != j) & (w > 0)
        i = i[ok]; j = j[ok]; w = w[ok]
        if i.numel() == 0:
            return R

        deg = torch.zeros((N,), device=dev, dtype=torch.float32)
        deg.index_add_(0, i, w)
        deg.index_add_(0, j, w)

        A = torch.eye(N, device=dev, dtype=torch.float32)
        diag = torch.arange(N, device=dev)
        A[diag, diag] = 1.0 + float(lam) * deg + float(eps_diag)

        # off-diagonal (accumulate supports duplicates)
        A.index_put_((i, j), A[i, j] - float(lam) * w, accumulate=True)
        A.index_put_((j, i), A[j, i] - float(lam) * w, accumulate=True)

        if solve_cpu:
            A_ = A.detach().cpu().double()
            R_ = R.detach().cpu().double()
            X0 = torch.linalg.solve(A_, R_[:, 0:1]).reshape(N, 1)
            X1 = torch.linalg.solve(A_, R_[:, 1:2]).reshape(N, 1)
            return torch.cat([X0, X1], dim=1).to(dev, torch.float32)

        X0 = torch.linalg.solve(A, R[:, 0:1]).reshape(N, 1)
        X1 = torch.linalg.solve(A, R[:, 1:2]).reshape(N, 1)
        return torch.cat([X0, X1], dim=1)

    # ---------------- normalize switches ----------------
    apply_L0, enable_L1_proj, apply_L1, apply_L2, use_residual = _normalize_layer_switches(
        use_L0=use_L0,
        use_L1=use_L1,
        use_L2=use_L2,
        use_res=use_res,
        apply_L0=apply_L0,
        apply_L1=apply_L1,
        apply_L2=apply_L2,
        enable_L1_proj=enable_L1_proj,
        use_residual=use_residual,
    )

    # ---------------- gather per-model G_post + packs ----------------
    G_posts: List[torch.Tensor] = []
    invJs: List[torch.Tensor] = []
    packs: List[BasisPack] = []
    act_models: List = []

    for m in models:
        if (not hasattr(m, "joint_xy")) or (m.joint_xy.grad is None):
            continue

        grad_pre = _as_float32(m.joint_xy.grad.detach())  # (N,2)
        J = affine_J_from_model(m)
        invJ = _safe_inverse_2x2(J)
        grad_post = grad_pre @ invJ.T
        G_post = -grad_post

        pack = build_bases_post_affine(m)

        act_models.append(m)
        G_posts.append(G_post)
        invJs.append(invJ)
        packs.append(pack)

    if len(act_models) == 0:
        return logs

    # ---------------- optional extra forces (e.g. collision/barrier) ----------------
    extra_post_list: Optional[List[torch.Tensor]] = None
    if extra_force_post_fn is not None:
        try:
            extra_post_list = extra_force_post_fn(act_models)
        except Exception as e:
            print(f"[l0l1l2] extra_force_post_fn failed: {e}")
            extra_post_list = None

    # Normalize/validate extra post forces; fall back to zeros on mismatch.
    if extra_post_list is not None:
        if (not isinstance(extra_post_list, list)) or (len(extra_post_list) != len(act_models)):
            print("[l0l1l2] extra_force_post_fn: expected list[len(act_models)]")
            extra_post_list = None
        else:
            normed: List[torch.Tensor] = []
            ok_all = True
            for m, G_post, F in zip(act_models, G_posts, extra_post_list):
                if not isinstance(F, torch.Tensor):
                    ok_all = False
                    break
                F = _as_float32(F).to(device=G_post.device)
                if F.shape != G_post.shape:
                    ok_all = False
                    break
                normed.append(F)
            if not ok_all:
                print("[l0l1l2] extra_force_post_fn: shape/device mismatch; ignored")
                extra_post_list = None
            else:
                extra_post_list = normed

    extra_radius_list: Optional[List[torch.Tensor]] = None
    if extra_force_radius_fn is not None:
        try:
            extra_radius_list = extra_force_radius_fn(act_models)
        except Exception as e:
            print(f"[l0l1l2] extra_force_radius_fn failed: {e}")
            extra_radius_list = None

    if extra_radius_list is not None:
        if (not isinstance(extra_radius_list, list)) or (len(extra_radius_list) != len(act_models)):
            print("[l0l1l2] extra_force_radius_fn: expected list[len(act_models)]")
            extra_radius_list = None
        else:
            normed_r: List[torch.Tensor] = []
            ok_all = True
            for G_post, Fr in zip(G_posts, extra_radius_list):
                if not isinstance(Fr, torch.Tensor):
                    ok_all = False
                    break
                Fr = _as_float32(Fr).to(device=G_post.device).view(-1)
                if int(Fr.numel()) != int(G_post.shape[0]):
                    ok_all = False
                    break
                normed_r.append(Fr)
            if not ok_all:
                print("[l0l1l2] extra_force_radius_fn: shape/device mismatch; ignored")
                extra_radius_list = None
            else:
                extra_radius_list = normed_r

    # If asked, inject extra post force before L0/L1/L2 decomposition.
    inject_mode0 = str(extra_force_post_inject).lower().strip()
    if inject_mode0 not in ("g_post", "r2", "g_res"):
        inject_mode0 = "r2"
    if (extra_post_list is not None) and (inject_mode0 == "g_post") and (float(extra_force_post_weight) != 0.0):
        wF = float(extra_force_post_weight)
        G_posts = [G + wF * F for (G, F) in zip(G_posts, extra_post_list)]

    geom_proj_enabled_runtime = bool(vsd_constraint_proj_enable)
    if geom_proj_enabled_runtime and ((not _HAS_VSD_CONSTRAINT_PROJ) or (project_displacement_with_constraints is None) or (VSDConstraintProjectionCfg is None)):
        if not hasattr(override_grads_L0L1L2, "_warned_vsd_proj_missing"):
            print("[l0l1l2] vsd_constraint_proj requested but topo_constraint_projection is unavailable; disabled.")
            setattr(override_grads_L0L1L2, "_warned_vsd_proj_missing", True)
        geom_proj_enabled_runtime = False
    geom_proj_cfg = None
    if geom_proj_enabled_runtime:
        geom_proj_cfg = VSDConstraintProjectionCfg(
            smooth_lam=float(vsd_constraint_proj_smooth_lam),
            smooth_iters=int(vsd_constraint_proj_smooth_iters),
            no_inward_tau=float(vsd_constraint_proj_no_inward_tau_px),
            capacity_px=float(vsd_constraint_proj_capacity_px),
            min_edge_ratio=float(vsd_constraint_proj_min_edge_ratio),
            edge_guard_iters=int(vsd_constraint_proj_edge_guard_iters),
            preserve_mean=bool(vsd_constraint_proj_preserve_mean),
        )
    # ---------------- L0 (你的原逻辑，保持不动) ----------------
    theta_curs = [float(m.theta.detach().view(-1)[0].item()) if hasattr(m, "theta") else 0.0 for m in act_models]
    mode = str(global_L0_mode).lower().strip()
    if not global_L0:
        mode = "none"
    if mode not in ("none", "all", "trans", "trans_theta"):
        mode = "all" if global_L0 else "none"

    G_L0_list: List[torch.Tensor] = []
    a0_list: List[torch.Tensor] = []
    theta_dbg: List[Tuple[float, float, float, float, bool]] = []

    if apply_L0:
        dev0 = G_posts[0].device

        if mode == "none":
            for m, G_post, pack in zip(act_models, G_posts, packs):
                bases = [pack.B_tx, pack.B_ty, pack.B_scale, pack.B_theta]
                G_L0_raw, a0_raw = _project_ls(G_post, bases, ridge=float(ridge), solve_cpu=bool(solve_cpu))

                theta_cur = float(m.theta.detach().view(-1)[0].item()) if hasattr(m, "theta") else 0.0
                dtheta_raw = float(a0_raw[3].item())
                dtheta_eff, theta_next, clipped = _theta_step_project_to_bounds(
                    theta_cur, dtheta_raw, theta_max_abs=float(theta_max_abs), theta_lr=float(theta_lr)
                )

                if float(theta_max_abs) > 0.0 and (clipped or abs(dtheta_eff - dtheta_raw) > 0.0):
                    G_L0_new, a0_new = _refit_L0_txs_under_fixed_theta(
                        G_post, pack, dtheta_eff=float(dtheta_eff), ridge=float(ridge), solve_cpu=bool(solve_cpu)
                    )
                else:
                    G_L0_new, a0_new = G_L0_raw, a0_raw

                G_L0_list.append(G_L0_new)
                a0_list.append(a0_new.to(dtype=torch.float32))
                theta_dbg.append((theta_cur, dtheta_raw, dtheta_eff, theta_next, clipped))

        elif mode == "all":
            bases_L0_list = [[p.B_tx, p.B_ty, p.B_scale, p.B_theta] for p in packs]
            G_L0_raw_list, a0_shared_raw = _project_ls_stacked(G_posts, bases_L0_list, ridge=float(ridge), solve_cpu=bool(solve_cpu))

            dtheta_raw = float(a0_shared_raw[3].item())
            if float(theta_max_abs) > 0.0:
                dtheta_eff, theta_nexts, clipped = _theta_step_project_to_bounds_shared(
                    theta_curs, dtheta_raw, theta_max_abs=float(theta_max_abs), theta_lr=float(theta_lr)
                )
                if clipped or abs(dtheta_eff - dtheta_raw) > 0.0:
                    G_no_theta_list = [G - float(dtheta_eff) * p.B_theta for (G, p) in zip(G_posts, packs)]
                    G_txs_list, a3 = _project_ls_stacked(
                        G_no_theta_list, [[p.B_tx, p.B_ty, p.B_scale] for p in packs], ridge=float(ridge), solve_cpu=bool(solve_cpu)
                    )
                    tx, ty, dlog = float(a3[0].item()), float(a3[1].item()), float(a3[2].item())
                    for (G_txs, p, th_cur, th_next) in zip(G_txs_list, packs, theta_curs, theta_nexts):
                        dth = torch.tensor(float(dtheta_eff), device=dev0, dtype=torch.float32)
                        G_L0 = G_txs + dth * p.B_theta
                        a0 = torch.tensor([tx, ty, dlog, float(dtheta_eff)], device=dev0, dtype=torch.float32)
                        G_L0_list.append(G_L0)
                        a0_list.append(a0)
                        theta_dbg.append((float(th_cur), float(dtheta_raw), float(dtheta_eff), float(th_next), True))
                else:
                    for th_cur, G_L0 in zip(theta_curs, G_L0_raw_list):
                        th_next = float(th_cur) + (float(theta_lr) if float(theta_lr) != 0.0 else 1.0) * float(dtheta_raw)
                        G_L0_list.append(G_L0)
                        a0_list.append(a0_shared_raw.to(device=dev0, dtype=torch.float32))
                        theta_dbg.append((float(th_cur), float(dtheta_raw), float(dtheta_raw), float(th_next), False))
            else:
                for th_cur, G_L0 in zip(theta_curs, G_L0_raw_list):
                    th_next = float(th_cur) + (float(theta_lr) if float(theta_lr) != 0.0 else 1.0) * float(dtheta_raw)
                    G_L0_list.append(G_L0)
                    a0_list.append(a0_shared_raw.to(device=dev0, dtype=torch.float32))
                    theta_dbg.append((float(th_cur), float(dtheta_raw), float(dtheta_raw), float(th_next), False))

        elif mode == "trans":
            G_trans_list, aT = _project_ls_stacked(G_posts, [[p.B_tx, p.B_ty] for p in packs], ridge=float(ridge), solve_cpu=bool(solve_cpu))
            tx_shared = aT[0].to(dtype=torch.float32)
            ty_shared = aT[1].to(dtype=torch.float32)

            for m, G_post, pack, G_trans in zip(act_models, G_posts, packs, G_trans_list):
                Rr = G_post - G_trans
                G_rem, a_rem = _project_ls(Rr, [pack.B_scale, pack.B_theta], ridge=float(ridge), solve_cpu=bool(solve_cpu))
                dlog = float(a_rem[0].item())
                dtheta_raw = float(a_rem[1].item())

                theta_cur = float(m.theta.detach().view(-1)[0].item()) if hasattr(m, "theta") else 0.0
                dtheta_eff, theta_next, clipped = _theta_step_project_to_bounds(
                    theta_cur, dtheta_raw, theta_max_abs=float(theta_max_abs), theta_lr=float(theta_lr)
                )

                if float(theta_max_abs) > 0.0 and (clipped or abs(dtheta_eff - dtheta_raw) > 0.0):
                    target = G_post - tx_shared * pack.B_tx - ty_shared * pack.B_ty - float(dtheta_eff) * pack.B_theta
                    dlog_t = _fit_scale_only_1d(target, pack.B_scale, ridge=float(ridge), solve_cpu=bool(solve_cpu))
                    dlog = float(dlog_t.item())
                    G_L0 = tx_shared * pack.B_tx + ty_shared * pack.B_ty + float(dlog) * pack.B_scale + float(dtheta_eff) * pack.B_theta
                else:
                    G_L0 = G_trans + G_rem

                a0 = torch.tensor([float(tx_shared.item()), float(ty_shared.item()), float(dlog), float(dtheta_eff)],
                                  device=G_post.device, dtype=torch.float32)
                G_L0_list.append(G_L0)
                a0_list.append(a0)
                theta_dbg.append((theta_cur, float(dtheta_raw), float(dtheta_eff), float(theta_next), bool(clipped)))

        elif mode == "trans_theta":
            G_shared_list, a_sh = _project_ls_stacked(G_posts, [[p.B_tx, p.B_ty, p.B_theta] for p in packs], ridge=float(ridge), solve_cpu=bool(solve_cpu))
            tx_shared = a_sh[0].to(dtype=torch.float32)
            ty_shared = a_sh[1].to(dtype=torch.float32)
            dtheta_raw = float(a_sh[2].item())

            if float(theta_max_abs) > 0.0:
                dtheta_eff, theta_nexts, clipped = _theta_step_project_to_bounds_shared(
                    theta_curs, dtheta_raw, theta_max_abs=float(theta_max_abs), theta_lr=float(theta_lr)
                )
            else:
                dtheta_eff = float(dtheta_raw)
                theta_nexts = [float(t + (float(theta_lr) if float(theta_lr) != 0.0 else 1.0) * dtheta_eff) for t in theta_curs]
                clipped = False

            if float(theta_max_abs) > 0.0 and (clipped or abs(dtheta_eff - dtheta_raw) > 0.0):
                tx_fit, ty_fit, dlogs = _refit_shared_trans_and_per_glyph_scale_under_fixed_theta(
                    G_posts, packs, dtheta_eff_shared=float(dtheta_eff), ridge=float(ridge), solve_cpu=bool(solve_cpu)
                )
                tx_shared = tx_fit
                ty_shared = ty_fit
            else:
                dlogs = []
                for G_post, pack in zip(G_posts, packs):
                    target = G_post - tx_shared * pack.B_tx - ty_shared * pack.B_ty - float(dtheta_eff) * pack.B_theta
                    dlog = _fit_scale_only_1d(target, pack.B_scale, ridge=float(ridge), solve_cpu=bool(solve_cpu))
                    dlogs.append(dlog)

            dev0 = G_posts[0].device
            for (G_post, pack, dlog_t, th_cur, th_next) in zip(G_posts, packs, dlogs, theta_curs, theta_nexts):
                dlog = float(dlog_t.item())
                G_L0 = tx_shared * pack.B_tx + ty_shared * pack.B_ty + float(dlog) * pack.B_scale + float(dtheta_eff) * pack.B_theta
                a0 = torch.tensor([float(tx_shared.item()), float(ty_shared.item()), float(dlog), float(dtheta_eff)],
                                  device=dev0, dtype=torch.float32)
                G_L0_list.append(G_L0)
                a0_list.append(a0)
                theta_dbg.append((float(th_cur), float(dtheta_raw), float(dtheta_eff), float(th_next), bool(clipped)))
        else:
            raise RuntimeError(f"Unknown global_L0_mode: {mode}")
    else:
        G_L0_list = [g.new_zeros(g.shape) for g in G_posts]
        a0_list = [g.new_zeros((4,)) for g in G_posts]
        theta_dbg = [(float(theta_curs[i]), 0.0, 0.0, float(theta_curs[i]), False) for i in range(len(act_models))]

    R1_list = [G - GL0 for (G, GL0) in zip(G_posts, G_L0_list)]

    # ---------------- L1 ----------------
    if enable_L1_proj:
        bases_L1_list = [[p.B_sx, p.B_sy] for p in packs]
        if global_L1:
            G_L1_list, a1_shared = _project_ls_stacked(R1_list, bases_L1_list, ridge=float(ridge), solve_cpu=bool(solve_cpu))
            a1_list = [a1_shared for _ in act_models]
        else:
            G_L1_list, a1_list = [], []
            for R1, bases in zip(R1_list, bases_L1_list):
                G_L1, a1 = _project_ls(R1, bases, ridge=float(ridge), solve_cpu=bool(solve_cpu))
                G_L1_list.append(G_L1)
                a1_list.append(a1)
    else:
        G_L1_list = [r.new_zeros(r.shape) for r in R1_list]
        a1_list = [r.new_zeros((2,)) for r in R1_list]

    R2_list = [R1 - GL1 for (R1, GL1) in zip(R1_list, G_L1_list)]

    # ---------------- per-glyph L2 + override grads ----------------
    for mi, (m, pack, invJ, G_post, G_L0, G_L1, R2, a0, a1, tdbg) in enumerate(
        zip(act_models, packs, invJs, G_posts, G_L0_list, G_L1_list, R2_list, a0_list, a1_list, theta_dbg)
    ):
        dev = G_post.device
        Nj = int(G_post.shape[0])
        # Enabled joints mask (radius==0 policy)
        enabled = _enabled_mask_from_model(m, Nj=Nj, device=dev)

        # 1) base edges from l2_edges (unique is OK here)
        edges_base = _get_l2_edges_from_model(
            m,
            edges_mode=str(edges_mode),
            use_npz_weld_pairs=False,
            use_pseudo_edges=False,
        ).to(device=dev, dtype=torch.long)
        # Drop edges touching disabled joints
        edges_base = NP.filter_edges_by_enabled(edges_base, enabled)        
        w_base = torch.ones((edges_base.shape[0],), device=dev, dtype=torch.float32)

        # 2) extras from buffers (NO unique; keep multiplicity if any)
        edges_list = [edges_base]
        w_list = [w_base]

        if bool(use_pseudo_edges) and hasattr(m, "pseudo_edges"):
            pe_raw = getattr(m, "pseudo_edges")
            pe = _sanitize_edges_no_unique(pe_raw, Nj, device=dev)
            try:
                pe = NP.filter_edges_by_enabled(pe, enabled)
            except Exception:
                print("[l0l1l2 assert]: NP WRONG!")            
            if pe.numel() > 0:
                edges_list.append(pe)
                w_list.append(torch.ones((pe.shape[0],), device=dev, dtype=torch.float32))

        use_weld = bool(use_npz_weld_pairs) and int(getattr(m, "graph_version", 1)) < 2
        if use_weld and hasattr(m, "weld_pairs"):
            wp_raw = getattr(m, "weld_pairs")
            wp = _sanitize_edges_no_unique(wp_raw, Nj, device=dev)
            try:
                wp = NP.filter_edges_by_enabled(wp, enabled)
            except Exception:
                print("[l0l1l2 assert]: NP WRONG!")
            if wp.numel() > 0 and float(weld_strength) > 0.0:
                edges_list.append(wp)
                w_list.append(torch.full((wp.shape[0],), float(weld_strength), device=dev, dtype=torch.float32))

        edges_aug = torch.cat(edges_list, dim=0) if len(edges_list) > 1 else edges_base
        w_aug = torch.cat(w_list, dim=0) if len(w_list) > 1 else w_base
        geom_proj_dbg = {
            "enabled": bool(geom_proj_enabled_runtime),
            "applied": False,
            "nodes": float(Nj),
            "n_edges": 0.0,
            "source_nodes": 0.0,
            "anti_fix_count": 0.0,
            "edge_fix_count": 0.0,
            "raw_norm_mean_px": 0.0,
            "proj_norm_mean_px": 0.0,
            "corr_norm_mean_px": 0.0,
            "mean_shift_norm": 0.0,
            "restore_norm_mean_px": 0.0,
            "restore_gate_mean": 0.0,
            "hole_loops_total": 0.0,
            "hole_loops_closed": 0.0,
            "hole_loops_active": 0.0,
            "hole_corr_norm_mean_px": 0.0,
            "hole_raw_norm_mean_px": 0.0,
            "hole_cap_mean_px": 0.0,
            "hole_cap_floor_hits": 0.0,
            "hole_cap_floor_hit_ratio": 0.0,
            "error": "",
        }

        # Optional: inject extra post-affine force at the R2 stage (recommended for collision/barrier).
        if (extra_post_list is not None) and (inject_mode0 == "r2") and (float(extra_force_post_weight) != 0.0):
            F = extra_post_list[mi]
            if bool(extra_force_post_remove_L0_like):
                try:
                    bases_rmF = [pack.B_tx, pack.B_ty, pack.B_theta]
                    F_aff, _ = _project_ls(F, bases_rmF, ridge=float(ridge), solve_cpu=bool(solve_cpu))
                    F = F - F_aff
                except Exception:
                    pass
            R2 = R2 + float(extra_force_post_weight) * F

        # Geometric hard projection (gradient-transfer style) inside decomposition.
        # We project R2 in canvas-px space and REPLACE R2 with projected field.
        if geom_proj_enabled_runtime and (geom_proj_cfg is not None):
            try:
                P_post = pack.P_post.to(device=dev, dtype=torch.float32)
                P_canvas = glyph_xy_to_canvas_xy(
                    P_post,
                    m.bbox.detach().to(device=dev, dtype=torch.float32),
                    float(m.s_box),
                    int(canvas_W),
                    int(canvas_H),
                    flip_y=bool(getattr(m, "flip_y", True)),
                )
                d_raw_canvas = _post_delta_to_canvas_delta(
                    R2,
                    s_box=float(m.s_box),
                    W=int(canvas_W),
                    H=int(canvas_H),
                    flip_y=bool(getattr(m, "flip_y", True)),
                )
                src_idx = _pick_source_idx_from_disp(
                    d_raw_canvas,
                    topk=int(vsd_constraint_proj_source_topk),
                    min_disp_px=float(vsd_constraint_proj_source_min_disp_px),
                )
                S = getattr(m, "joint_strokes", None)
                if not (isinstance(S, torch.Tensor) and S.numel() > 0):
                    S = None
                else:
                    S = S.to(device=dev, dtype=torch.long)

                d_proj_canvas, pdbg = project_displacement_with_constraints(
                    P=P_canvas,
                    d_raw=d_raw_canvas,
                    E=edges_aug,
                    S=S,
                    source_idx=src_idx,
                    cfg=geom_proj_cfg,
                )

                # Optional weak restoration toward init shape (mesh-like recovery component).
                if bool(vsd_constraint_proj_restore_enable) and hasattr(m, "joint_xy_init") and isinstance(m.joint_xy_init, torch.Tensor):
                    P_init_pre = m.joint_xy_init.to(device=dev, dtype=torch.float32)
                    if tuple(P_init_pre.shape) == tuple(P_post.shape):
                        if hasattr(m, "_apply_affine_glyph"):
                            P_init_post = m._apply_affine_glyph(P_init_pre)
                        else:
                            P_init_post = P_init_pre
                        P_init_canvas = glyph_xy_to_canvas_xy(
                            P_init_post,
                            m.bbox.detach().to(device=dev, dtype=torch.float32),
                            float(m.s_box),
                            int(canvas_W),
                            int(canvas_H),
                            flip_y=bool(getattr(m, "flip_y", True)),
                        )
                        err = (P_init_canvas - P_canvas)
                        err_mag = torch.linalg.norm(err, dim=1)
                        start_px = float(max(0.0, float(vsd_constraint_proj_restore_start_px)))
                        band_px = float(max(1e-6, float(vsd_constraint_proj_restore_band_px)))
                        gate = ((err_mag - start_px) / band_px).clamp(0.0, 1.0)

                        d_restore = float(vsd_constraint_proj_restore_w) * gate.unsqueeze(1) * err
                        restore_mag = torch.linalg.norm(d_restore, dim=1).clamp_min(1e-8)
                        cap = torch.full_like(restore_mag, 1e9)
                        if float(vsd_constraint_proj_restore_max_step_px) > 0.0:
                            cap = torch.minimum(cap, torch.full_like(restore_mag, float(vsd_constraint_proj_restore_max_step_px)))
                        if float(vsd_constraint_proj_restore_max_frac) > 0.0:
                            raw_mag = torch.linalg.norm(d_raw_canvas, dim=1)
                            cap = torch.minimum(cap, float(vsd_constraint_proj_restore_max_frac) * raw_mag)
                        scale = torch.minimum(torch.ones_like(restore_mag), cap / restore_mag)
                        d_restore = d_restore * scale.unsqueeze(1)
                        d_proj_canvas = d_proj_canvas + d_restore
                        geom_proj_dbg["restore_norm_mean_px"] = float(torch.linalg.norm(d_restore, dim=1).mean().item())
                        geom_proj_dbg["restore_gate_mean"] = float(gate.mean().item())

                # Optional hole-sentinel correction (protect counters from degenerating into odd rings).
                if bool(vsd_constraint_proj_hole_enable):
                    d_hole, hdbg = _hole_sentinel_joint_correction_canvas(
                        m=m,
                        P_post_cur=P_post,
                        d_raw_canvas=d_raw_canvas,
                        canvas_W=int(canvas_W),
                        canvas_H=int(canvas_H),
                        hole_area_ratio=float(vsd_constraint_proj_hole_area_ratio),
                        hole_h_ratio=float(vsd_constraint_proj_hole_h_ratio),
                        hole_w_ratio=float(vsd_constraint_proj_hole_w_ratio),
                        hole_area_w=float(vsd_constraint_proj_hole_area_w),
                        hole_h_w=float(vsd_constraint_proj_hole_h_w),
                        hole_w_w=float(vsd_constraint_proj_hole_w_w),
                        hole_max_pt_step_px=float(vsd_constraint_proj_hole_max_pt_step_px),
                        hole_joint_max_step_px=float(vsd_constraint_proj_hole_joint_max_step_px),
                        hole_joint_max_frac_raw=float(vsd_constraint_proj_hole_joint_max_frac_raw),
                        hole_joint_min_step_px=float(vsd_constraint_proj_hole_joint_min_step_px),
                        hole_joint_frac_raw_floor_px=float(vsd_constraint_proj_hole_joint_frac_raw_floor_px),
                    )
                    d_proj_canvas = d_proj_canvas + d_hole
                    geom_proj_dbg["hole_loops_total"] = float(hdbg.get("loops_total", 0.0))
                    geom_proj_dbg["hole_loops_closed"] = float(hdbg.get("loops_closed", 0.0))
                    geom_proj_dbg["hole_loops_active"] = float(hdbg.get("loops_active", 0.0))
                    geom_proj_dbg["hole_corr_norm_mean_px"] = float(hdbg.get("delta_norm_mean_px", 0.0))
                    geom_proj_dbg["hole_raw_norm_mean_px"] = float(hdbg.get("raw_norm_mean_px", 0.0))
                    geom_proj_dbg["hole_cap_mean_px"] = float(hdbg.get("cap_mean_px", 0.0))
                    geom_proj_dbg["hole_cap_floor_hits"] = float(hdbg.get("cap_floor_hits", 0.0))
                    geom_proj_dbg["hole_cap_floor_hit_ratio"] = float(hdbg.get("cap_floor_hit_ratio", 0.0))


                R2 = _canvas_delta_to_post_delta(
                    d_proj_canvas,
                    s_box=float(m.s_box),
                    W=int(canvas_W),
                    H=int(canvas_H),
                    flip_y=bool(getattr(m, "flip_y", True)),
                ).to(device=dev, dtype=R2.dtype)

                geom_proj_dbg["applied"] = True
                geom_proj_dbg["n_edges"] = float(pdbg.get("n_edges", 0.0))
                geom_proj_dbg["source_nodes"] = float(0.0 if src_idx is None else int(src_idx.numel()))
                geom_proj_dbg["anti_fix_count"] = float(pdbg.get("anti_fix_count", 0.0))
                geom_proj_dbg["edge_fix_count"] = float(pdbg.get("edge_fix_count", 0.0))
                geom_proj_dbg["raw_norm_mean_px"] = float(torch.linalg.norm(d_raw_canvas, dim=1).mean().item())
                geom_proj_dbg["proj_norm_mean_px"] = float(torch.linalg.norm(d_proj_canvas, dim=1).mean().item())
                geom_proj_dbg["mean_shift_norm"] = float(pdbg.get("mean_shift_norm", 0.0))
                geom_proj_dbg["corr_norm_mean_px"] = float(torch.linalg.norm(d_proj_canvas - d_raw_canvas, dim=1).mean().item())
            except Exception as _e:
                geom_proj_dbg["error"] = f"{type(_e).__name__}: {_e}"
        # 3) L2 + residual
        if apply_L2:
            G_L2 = solve_smooth_graph_weighted(R2, edges_aug, w_aug, lam=float(lam_smooth), solve_cpu=bool(solve_cpu))
            
            # G_res = R2 - G_L2
            if apply_L2:
                # remove L0-like components from L2 to avoid cycling
                # (recommended: trans + theta; optionally scale too)
                bases_rm = [pack.B_tx, pack.B_ty, pack.B_theta]  # + pack.B_scale if needed
                G_aff, _ = _project_ls(G_L2, bases_rm, ridge=float(ridge), solve_cpu=bool(solve_cpu))
                G_L2 = G_L2 - G_aff
                G_res = R2 - G_L2
        else:
            G_L2 = torch.zeros_like(R2)
            G_res = R2

        # Optional: inject extra post-affine force only into residual channel (strong local effect).
        if (extra_post_list is not None) and (inject_mode0 == "g_res") and (float(extra_force_post_weight) != 0.0):
            F = extra_post_list[mi]
            if bool(extra_force_post_remove_L0_like):
                try:
                    bases_rmF = [pack.B_tx, pack.B_ty, pack.B_theta]
                    F_aff, _ = _project_ls(F, bases_rmF, ridge=float(ridge), solve_cpu=bool(solve_cpu))
                    F = F - F_aff
                except Exception:
                    pass
            G_res = G_res + float(extra_force_post_weight) * F

        d_post = torch.zeros_like(R2)
        if apply_L2:
            d_post = d_post + G_L2
        if use_residual and float(residual_weight) != 0.0:
            d_post = d_post + float(residual_weight) * G_res

        d_pre = d_post @ invJ
        m.joint_xy.grad = (-d_pre).to(dtype=torch.float32)
 
        # ensure disabled joints get zero grad
        try:
            NP.mask_grads_inplace(m.joint_xy, enabled)
        except Exception:
            print("[l0l1l2 assert]: NP WRONG!")

        # write L0 grads
        if hasattr(m, "translate") and (m.translate is not None):
            if m.translate.grad is None:
                m.translate.grad = torch.zeros_like(m.translate.data)
            if apply_L0:
                m.translate.grad[:] = torch.tensor([[-a0[0].item(), -a0[1].item()]], device=m.translate.device, dtype=torch.float32)
            else:
                m.translate.grad.zero_()

        if hasattr(m, "log_scale") and (m.log_scale is not None):
            if m.log_scale.grad is None:
                m.log_scale.grad = torch.zeros_like(m.log_scale.data)
            m.log_scale.grad[:] = (-a0[2].view_as(m.log_scale.data)) if apply_L0 else torch.zeros_like(m.log_scale.data)

        if hasattr(m, "theta") and (m.theta is not None):
            if m.theta.grad is None:
                m.theta.grad = torch.zeros_like(m.theta.data)
            m.theta.grad[:] = (-a0[3].view_as(m.theta.data)) if apply_L0 else torch.zeros_like(m.theta.data)

        # write L1 grads (safe)
        if hasattr(m, "log_scale_xy") and (m.log_scale_xy is not None):
            if m.log_scale_xy.grad is None:
                m.log_scale_xy.grad = torch.zeros_like(m.log_scale_xy.data)
            if apply_L1 and enable_L1_proj:
                aa = a1.clone()
                if float(clamp_a1) > 0:
                    aa = torch.clamp(aa, -float(clamp_a1), float(clamp_a1))
                aa = float(l1_gain) * aa
                m.log_scale_xy.grad[:] = torch.tensor([[-aa[0].item(), -aa[1].item()]], device=m.log_scale_xy.device, dtype=torch.float32)
            else:
                m.log_scale_xy.grad.zero_()

        # ---------------- radius override (treat as "res layer") ----------------
        radius_dbg = {
            "enabled": bool(use_radius),
            "attr": "",
            "mode": str(radius_mode),
            "lam_r_smooth": float(lam_r_smooth),
            "radius_res_weight": float(radius_res_weight),
            "radius_smooth_weight": float(radius_smooth_weight),
            "clamp_dr": float(clamp_dr),
            "remove_mean": bool(radius_remove_mean),
            "is_log_param": False,
            "used": False,
            "norm_G_r": 0.0,
            "norm_r_smooth": 0.0,
            "norm_r_res": 0.0,
            "norm_d_r": 0.0,
        }

        if bool(use_radius):
            r_name = None
            r_param = None
            for nm in radius_attr_candidates:
                if hasattr(m, nm):
                    v = getattr(m, nm)
                    if v is not None:
                        r_name = nm
                        r_param = v
                        break

            if (r_param is not None) and (getattr(r_param, "grad", None) is not None):
                grad_r = _as_float32(r_param.grad.detach()).view(-1)  # (Nj,)
                if grad_r.numel() == Nj:
                    G_r = -grad_r

                    # Optional: inject extra radius force (e.g. contact-driven thinning).
                    if (extra_radius_list is not None) and (float(extra_force_radius_weight) != 0.0):
                        try:
                            Fr = extra_radius_list[mi].to(device=G_r.device, dtype=G_r.dtype).view(-1)
                            if int(Fr.numel()) == int(G_r.numel()):
                                G_r = G_r + float(extra_force_radius_weight) * Fr
                        except Exception:
                            pass
                    if bool(radius_remove_mean) and G_r.numel() > 0:
                        G_r = G_r - G_r.mean()

                    mode_r = str(radius_mode).lower().strip()
                    if mode_r not in ("raw", "res", "mix"):
                        mode_r = "res"

                    if mode_r == "raw":
                        d_r = G_r
                        r_smooth = torch.zeros_like(G_r)
                        r_res = torch.zeros_like(G_r)
                    else:
                        r_smooth = solve_smooth_graph_weighted_1d(
                            G_r,
                            edges_aug,
                            w_aug,
                            lam=float(lam_r_smooth),
                            solve_cpu=bool(solve_cpu),
                        )
                        r_res = G_r - r_smooth
                        if mode_r == "res":
                            d_r = float(radius_res_weight) * r_res
                        else:  # mix
                            d_r = float(radius_smooth_weight) * r_smooth + float(radius_res_weight) * r_res

                    if float(clamp_dr) > 0.0:
                        d_r = torch.clamp(d_r, -float(clamp_dr), float(clamp_dr))

                    is_log = bool(r_name is not None and str(r_name).startswith("log_"))
                    radius_dbg["attr"] = str(r_name) if r_name is not None else ""
                    radius_dbg["is_log_param"] = bool(is_log)
                    radius_dbg["used"] = True
                    radius_dbg["norm_G_r"] = float(torch.sqrt((G_r ** 2).sum()).item())
                    radius_dbg["norm_r_smooth"] = float(torch.sqrt((r_smooth ** 2).sum()).item())
                    radius_dbg["norm_r_res"] = float(torch.sqrt((r_res ** 2).sum()).item())
                    radius_dbg["norm_d_r"] = float(torch.sqrt((d_r ** 2).sum()).item())

                    if is_log:
                        # convert delta-r to delta-log_r: dlog = dr / (r + eps)
                        # (works if underlying radius = exp(log_r))
                        r_cur = torch.exp(_as_float32(r_param.detach()).view(-1))
                        dlog = d_r / (r_cur + float(radius_eps))
                        r_param.grad = (-dlog).view_as(r_param.data).to(dtype=torch.float32)
                    else:
                        r_param.grad = (-d_r).view_as(r_param.data).to(dtype=torch.float32)
            

                    # ensure disabled joints get zero grad on radius
                    try:
                        NP.mask_grads_inplace(r_param, enabled)
                    except Exception:
                        print("[l0l1l2 assert]: NP WRONG!")
        theta_cur, dtheta_raw, dtheta_eff, theta_next, clipped = tdbg

        # logging (unique counts are for观察，不影响求解)
        # logging (unique counts are for观察，不影响求解)
        edges_aug_u = _unique_undirected_edges(edges_aug)
        edges_base_u = _unique_undirected_edges(edges_base)

        # --- counts for backward compatibility ---
        n_base = int(edges_base.shape[0])                 # base edges count (already unique)
        n_aug_total = int(edges_aug.shape[0])             # total edges passed to solver (may include multi-edges)
        n_added = int(n_aug_total - n_base)               # extra edges from pseudo+weld (total multiplicity)
        n_aug_unique = int(edges_aug_u.shape[0])          # unique undirected count

        logs.append(
            {
                "i": mi,
                "Nj": int(Nj),

                # ✅ old keys (your training script expects these)
                "edges_base": n_base,
                "edges_aug": n_aug_total,
                "edges_added": n_added,

                # ✅ keep newer/debug keys too
                "edges_base_unique": int(edges_base_u.shape[0]),
                "edges_aug_total": n_aug_total,
                "edges_aug_unique": n_aug_unique,

                "a0": a0.detach(),
                "a1": a1.detach(),
                "theta_cap": {
                    "theta_cur": float(theta_cur),
                    "dtheta_raw": float(dtheta_raw),
                    "dtheta_eff": float(dtheta_eff),
                    "theta_next": float(theta_next),
                    "theta_max_abs": float(theta_max_abs),
                    "theta_lr": float(theta_lr),
                    "clipped": bool(clipped),
                },
                "flags": {
                    "apply_L0": bool(apply_L0),
                    "enable_L1_proj": bool(enable_L1_proj),
                    "apply_L1": bool(apply_L1),
                    "apply_L2": bool(apply_L2),
                    "use_residual": bool(use_residual),
                    "residual_weight": float(residual_weight),
                    "global_L0": bool(global_L0),
                    "global_L0_mode": str(global_L0_mode),
                    "use_npz_weld_pairs": bool(use_npz_weld_pairs),
                    "use_pseudo_edges": bool(use_pseudo_edges),
                    "weld_strength": float(weld_strength),
                    "use_radius": bool(use_radius),
                    "vsd_constraint_proj_enable": bool(geom_proj_enabled_runtime),
                    "vsd_constraint_proj_restore_enable": bool(vsd_constraint_proj_restore_enable),
                    "vsd_constraint_proj_hole_enable": bool(vsd_constraint_proj_hole_enable),
                },
                "norm_G": float(torch.sqrt((G_post ** 2).sum()).item()),
                "norm_L0": float(torch.sqrt((G_L0 ** 2).sum()).item()),
                "norm_L1": float(torch.sqrt((G_L1 ** 2).sum()).item()),
                "norm_L2": float(torch.sqrt((G_L2 ** 2).sum()).item()),
                "norm_res": float(torch.sqrt((G_res ** 2).sum()).item()),
                "radius": radius_dbg,
                "geom_proj": geom_proj_dbg,
            }
        )


    return logs
