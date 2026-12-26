from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch

from l0l1l2_propagation_rotation_weld_zero import (
    _project_ls,
    _project_ls_stacked,
    _safe_inverse_2x2,
    _theta_step_project_to_bounds_shared,
    affine_J_from_model,
    build_bases_post_affine,
)


SNAPSHOT_FIELDS: Tuple[str, ...] = (
    "joint_xy",
    "translate",
    "log_scale",
    "theta",
    "log_scale_xy",
    "joint_r_log",
)


@dataclass
class WindowedHistGradientRelayoutConfig:
    enable: bool = False
    window: int = 200
    reduce: str = "sum"
    apply_scale: float = 1.0
    weight_jointxy: float = 1.0
    weight_translate: float = 1.0
    weight_l0_affine: float = 1.0
    weight_l1_affine: float = 1.0
    reset_optimizer_state: bool = True
    log_jsonl_path: str = ""
    ridge: float = 1e-6
    theta_max_abs: float = 0.0
    theta_lr: float = 1.0
    grad_mul_jointxy: float = 1.0
    grad_mul_translate: float = 1.0
    grad_mul_affine: float = 1.0
    lr_joint_xy: float = 0.8
    lr_translate: float = 0.05
    lr_affine: float = 0.002
    gap_px: float = 1.0
    sep_iters: int = 4
    bbox_padding_px: float = 0.0


def _snapshot_models(models: List[object]) -> List[Dict[str, torch.Tensor]]:
    out: List[Dict[str, torch.Tensor]] = []
    for m in models:
        row: Dict[str, torch.Tensor] = {}
        for name in SNAPSHOT_FIELDS:
            p = getattr(m, name, None)
            if isinstance(p, torch.Tensor):
                row[name] = p.detach().clone()
        out.append(row)
    return out


def _restore_models(models: List[object], snapshot: List[Dict[str, torch.Tensor]]) -> None:
    with torch.no_grad():
        for m, row in zip(models, snapshot):
            for name, val in row.items():
                p = getattr(m, name, None)
                if isinstance(p, torch.Tensor) and tuple(p.shape) == tuple(val.shape):
                    p.data.copy_(val.to(device=p.device, dtype=p.dtype))


def _write_jsonl(fp: str, payload: Dict[str, Any]) -> None:
    if not fp:
        return
    try:
        os.makedirs(os.path.dirname(fp), exist_ok=True)
        with open(fp, "a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
    except Exception:
        pass


def _stroke_neighbors(m) -> List[List[int]]:
    Nj = int(getattr(m, "joint_xy").shape[0])
    nbrs: List[List[int]] = [[] for _ in range(Nj)]
    S = getattr(m, "joint_strokes", None)
    if not isinstance(S, torch.Tensor) or S.numel() == 0:
        return nbrs
    arr = S.detach().cpu().long().tolist()
    for row in arr:
        prev = None
        for j in row:
            j = int(j)
            if j < 0:
                prev = None
                continue
            if prev is not None and prev != j:
                if j not in nbrs[prev]:
                    nbrs[prev].append(j)
                if prev not in nbrs[j]:
                    nbrs[j].append(prev)
            prev = j
    return nbrs


def _estimate_normals_post(m, P_post: torch.Tensor) -> torch.Tensor:
    Nj = int(P_post.shape[0])
    dev = P_post.device
    nbrs = _stroke_neighbors(m)
    N = torch.zeros((Nj, 2), device=dev, dtype=torch.float32)
    for i in range(Nj):
        vs: List[torch.Tensor] = []
        for j in nbrs[i]:
            d = P_post[j] - P_post[i]
            n = torch.linalg.norm(d)
            if float(n.item()) > 1e-8:
                vs.append(d / n)
        if len(vs) == 0:
            t = torch.tensor([1.0, 0.0], device=dev, dtype=torch.float32)
        else:
            t = torch.stack(vs, dim=0).mean(dim=0)
            nt = torch.linalg.norm(t)
            if float(nt.item()) <= 1e-8:
                t = torch.tensor([1.0, 0.0], device=dev, dtype=torch.float32)
            else:
                t = t / nt
        N[i, 0] = -t[1]
        N[i, 1] = t[0]
    return N


def _bbox_with_radius_canvas(m, *, W: int, H: int, rlog_min: float = -0.3, rlog_max: float = 0.3) -> Tuple[float, float, float, float]:
    P = m.joints_canvas(W=W, H=H).detach().to(torch.float32)
    R = m.joint_r_canvas(W=W, rlog_min=rlog_min, rlog_max=rlog_max).detach().to(torch.float32).view(-1)
    if P.numel() == 0:
        return 0.0, 0.0, 0.0, 0.0
    minx = float((P[:, 0] - R).min().item())
    maxx = float((P[:, 0] + R).max().item())
    miny = float((P[:, 1] - R).min().item())
    maxy = float((P[:, 1] + R).max().item())
    return minx, miny, maxx, maxy


def _glyph_capsule_segments_canvas(
    m,
    *,
    W: int,
    H: int,
    rlog_min: float = -0.3,
    rlog_max: float = 0.3,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    P = m.joints_canvas(W=W, H=H).detach().to(torch.float32)
    R = m.joint_r_canvas(W=W, rlog_min=rlog_min, rlog_max=rlog_max).detach().to(torch.float32).view(-1)
    if P.numel() == 0:
        z2 = torch.zeros((0, 2), dtype=torch.float32)
        z1 = torch.zeros((0,), dtype=torch.float32)
        return z2, z2, z1

    seg_i: List[int] = []
    seg_j: List[int] = []
    seen: set[Tuple[int, int]] = set()
    S = getattr(m, "joint_strokes", None)
    if isinstance(S, torch.Tensor) and S.numel() > 0:
        for row in S.detach().cpu().long().tolist():
            prev = None
            for j in row:
                j = int(j)
                if j < 0:
                    prev = None
                    continue
                if prev is not None and prev != j:
                    a, b = (prev, j) if prev < j else (j, prev)
                    if (a, b) not in seen:
                        seen.add((a, b))
                        seg_i.append(prev)
                        seg_j.append(j)
                prev = j
    if len(seg_i) == 0:
        P0 = P
        P1 = P
        Rm = R
    else:
        idx0 = torch.as_tensor(seg_i, dtype=torch.long)
        idx1 = torch.as_tensor(seg_j, dtype=torch.long)
        P0 = P[idx0]
        P1 = P[idx1]
        Rm = 0.5 * (R[idx0] + R[idx1])
    return P0, P1, Rm


def _segment_segment_closest_points(
    P0: torch.Tensor,
    P1: torch.Tensor,
    Q0: torch.Tensor,
    Q1: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    u = P1 - P0
    v = Q1 - Q0
    w0 = P0 - Q0
    a = (u * u).sum(dim=-1)
    b = (u * v).sum(dim=-1)
    c = (v * v).sum(dim=-1)
    d = (u * w0).sum(dim=-1)
    e = (v * w0).sum(dim=-1)
    D = a * c - b * b
    eps = torch.full_like(D, 1e-8)

    sN = torch.where(D > eps, b * e - c * d, torch.zeros_like(D))
    tN = torch.where(D > eps, a * e - b * d, e)
    sD = torch.where(D > eps, D, torch.ones_like(D))
    tD = torch.where(D > eps, D, torch.where(c > eps, c, torch.ones_like(c)))

    neg_s = sN < 0
    sN = torch.where(neg_s, torch.zeros_like(sN), sN)
    tN = torch.where(neg_s, e, tN)
    tD = torch.where(neg_s, torch.where(c > eps, c, torch.ones_like(c)), tD)

    gt_s = sN > sD
    sN = torch.where(gt_s, sD, sN)
    tN = torch.where(gt_s, e + b, tN)
    tD = torch.where(gt_s, torch.where(c > eps, c, torch.ones_like(c)), tD)

    neg_t = tN < 0
    sN = torch.where(neg_t & (-d < 0), torch.zeros_like(sN), sN)
    sN = torch.where(neg_t & (-d > a), sD, sN)
    sN = torch.where(neg_t & ((-d >= 0) & (-d <= a)), -d, sN)
    sD = torch.where(neg_t & ((-d >= 0) & (-d <= a)), torch.where(a > eps, a, torch.ones_like(a)), sD)
    tN = torch.where(neg_t, torch.zeros_like(tN), tN)

    gt_t = tN > tD
    cond_mid = (b - d >= 0) & (b - d <= a)
    sN = torch.where(gt_t & (b - d < 0), torch.zeros_like(sN), sN)
    sN = torch.where(gt_t & (b - d > a), sD, sN)
    sN = torch.where(gt_t & cond_mid, b - d, sN)
    sD = torch.where(gt_t & cond_mid, torch.where(a > eps, a, torch.ones_like(a)), sD)
    tN = torch.where(gt_t, tD, tN)

    sc = torch.where(torch.abs(sN) > eps, sN / sD.clamp_min(1e-8), torch.zeros_like(sN))
    tc = torch.where(torch.abs(tN) > eps, tN / tD.clamp_min(1e-8), torch.zeros_like(tN))
    Pc = P0 + sc.unsqueeze(-1) * u
    Qc = Q0 + tc.unsqueeze(-1) * v
    return Pc, Qc, sc, tc


def _resolve_overlap_translate_only(
    models: List[object],
    *,
    W: int,
    H: int,
    s_box_ref: float,
    gap_px: float,
    sep_iters: int,
    bbox_padding_px: float,
) -> float:
    total_shift = 0.0
    px2t = float(s_box_ref) / max(1.0, float(W))
    for _ in range(max(0, int(sep_iters))):
        moved = False
        boxes = []
        segs = []
        centers = []
        for m in models:
            minx, miny, maxx, maxy = _bbox_with_radius_canvas(m, W=W, H=H)
            pad = float(bbox_padding_px)
            boxes.append((minx - pad, miny - pad, maxx + pad, maxy + pad))
            P0, P1, Rm = _glyph_capsule_segments_canvas(m, W=W, H=H)
            segs.append((P0, P1, Rm))
            centers.append(0.5 * (P0.mean(dim=0) + P1.mean(dim=0)) if P0.numel() > 0 else torch.zeros((2,), dtype=torch.float32))
        for i in range(len(models)):
            for j in range(i + 1, len(models)):
                ax0, ay0, ax1, ay1 = boxes[i]
                bx0, by0, bx1, by1 = boxes[j]
                ovx = min(ax1, bx1) - max(ax0, bx0)
                ovy = min(ay1, by1) - max(ay0, by0)
                if ovx <= -float(gap_px) or ovy <= -float(gap_px):
                    continue
                P0a, P1a, Ra = segs[i]
                P0b, P1b, Rb = segs[j]
                if P0a.numel() == 0 or P0b.numel() == 0:
                    continue
                Pc, Qc, _, _ = _segment_segment_closest_points(
                    P0a[:, None, :],
                    P1a[:, None, :],
                    P0b[None, :, :],
                    P1b[None, :, :],
                )
                delta = Qc - Pc
                dist = torch.linalg.norm(delta, dim=-1)
                need = Ra[:, None] + Rb[None, :] + float(gap_px)
                pen = need - dist
                best_pen = float(pen.max().item())
                if best_pen <= 0.0:
                    continue
                idx = int(torch.argmax(pen).item())
                na = int(P0a.shape[0])
                ia = idx // int(P0b.shape[0])
                ib = idx % int(P0b.shape[0])
                dir_vec = delta[ia, ib]
                dir_n = float(torch.linalg.norm(dir_vec).item())
                if dir_n <= 1e-6:
                    dir_vec = centers[j] - centers[i]
                    dir_n = float(torch.linalg.norm(dir_vec).item())
                if dir_n <= 1e-6:
                    dir_vec = torch.tensor([1.0, 0.0], dtype=torch.float32)
                    dir_n = 1.0
                unit = dir_vec / dir_n
                push = 0.5 * best_pen
                da = (-float(unit[0].item()) * push * px2t, -float(unit[1].item()) * push * px2t)
                db = (float(unit[0].item()) * push * px2t, float(unit[1].item()) * push * px2t)
                for m, d in ((models[i], da), (models[j], db)):
                    if hasattr(m, "translate") and isinstance(m.translate, torch.Tensor):
                        m.translate.data.add_(torch.tensor([[d[0], d[1]]], device=m.translate.device, dtype=m.translate.dtype))
                total_shift += abs(da[0]) + abs(da[1]) + abs(db[0]) + abs(db[1])
                moved = True
        if not moved:
            break
    return float(total_shift)


class WindowedHistGradientRelayout:
    def __init__(self, cfg: WindowedHistGradientRelayoutConfig) -> None:
        self.cfg = cfg
        self.snapshot: Optional[List[Dict[str, torch.Tensor]]] = None
        self.gpost_accum: Optional[List[torch.Tensor]] = None
        self.steps_collected = 0
        self.window_start_it = 0

    def enabled(self) -> bool:
        return bool(self.cfg.enable) and int(self.cfg.window) > 0

    def begin_window(self, models: List[object], *, it_start: int) -> None:
        if not self.enabled():
            return
        self.snapshot = _snapshot_models(models)
        self.gpost_accum = []
        for m in models:
            p = getattr(m, "joint_xy", None)
            if isinstance(p, torch.Tensor):
                self.gpost_accum.append(torch.zeros_like(p.detach(), dtype=torch.float32))
            else:
                self.gpost_accum.append(torch.zeros((0, 2), dtype=torch.float32))
        self.steps_collected = 0
        self.window_start_it = int(it_start)

    def collect_pre_override_gpost(self, models: List[object]) -> None:
        if not self.enabled():
            return
        if self.snapshot is None or self.gpost_accum is None:
            self.begin_window(models, it_start=0)
        assert self.gpost_accum is not None
        for mi, m in enumerate(models):
            p = getattr(m, "joint_xy", None)
            if not isinstance(p, torch.Tensor) or p.grad is None:
                continue
            J = affine_J_from_model(m)
            invJ = _safe_inverse_2x2(J)
            grad_pre = p.grad.detach().to(torch.float32)
            grad_post = grad_pre @ invJ.T
            G_post = -grad_post
            if tuple(G_post.shape) == tuple(self.gpost_accum[mi].shape):
                self.gpost_accum[mi].add_(G_post)
        self.steps_collected += 1

    def should_apply(self, *, it_end: int) -> bool:
        if not self.enabled():
            return False
        return self.steps_collected >= int(self.cfg.window) and (int(it_end) % int(self.cfg.window) == 0)

    def apply_to_snapshot(
        self,
        models: List[object],
        optimizer: Optional[torch.optim.Optimizer],
        *,
        it_end: int,
        pix_grad_scale: float,
    ) -> Dict[str, Any]:
        if not self.enabled():
            return {"applied": False, "reason": "disabled"}
        if self.snapshot is None or self.gpost_accum is None:
            return {"applied": False, "reason": "missing_snapshot"}

        reduce_mode = str(self.cfg.reduce).lower().strip()
        denom = float(max(1, self.steps_collected)) if reduce_mode == "mean" else 1.0
        _restore_models(models, self.snapshot)

        G_hist = [(g / denom).detach().clone() for g in self.gpost_accum]
        packs = [build_bases_post_affine(m) for m in models]

        # Stage A: whole-word shared L0.
        bases_word = [[p.B_tx, p.B_ty, p.B_scale, p.B_theta] for p in packs]
        G_word_proj, a_word_raw = _project_ls_stacked(G_hist, bases_word, ridge=float(self.cfg.ridge), solve_cpu=True)

        theta_curs = [float(m.theta.detach().view(-1)[0].item()) if hasattr(m, "theta") else 0.0 for m in models]
        dtheta_raw = float(a_word_raw[3].item()) if int(a_word_raw.numel()) >= 4 else 0.0
        if float(self.cfg.theta_max_abs) > 0.0:
            dtheta_eff, _, _ = _theta_step_project_to_bounds_shared(
                theta_curs,
                dtheta_raw,
                theta_max_abs=float(self.cfg.theta_max_abs),
                theta_lr=float(self.cfg.theta_lr),
            )
        else:
            dtheta_eff = float(dtheta_raw)
        a_word = a_word_raw.detach().clone()
        if int(a_word.numel()) >= 4:
            a_word[3] = float(dtheta_eff)

        # Stage B: per-letter layout residual in parameter space, not joint space.
        per_letter: List[Dict[str, torch.Tensor]] = []
        for m, Gt, Gw, pack in zip(models, G_hist, G_word_proj, packs):
            R = Gt - Gw
            G_loc, a_loc = _project_ls(R, [pack.B_tx, pack.B_ty, pack.B_scale, pack.B_sx, pack.B_sy], ridge=float(self.cfg.ridge), solve_cpu=True)
            per_letter.append({
                "G_loc": G_loc,
                "a_loc": a_loc,
            })

        # Apply layout deltas on the window-start snapshot.
        delta_joint = 0.0
        delta_translate = 0.0
        delta_affine = 0.0
        delta_radius = 0.0

        with torch.no_grad():
            for m, pack, loc in zip(models, packs, per_letter):
                a_loc = loc["a_loc"].to(dtype=torch.float32)

                d_tx = float(self.cfg.apply_scale) * float(self.cfg.weight_translate) * float(self.cfg.grad_mul_translate) * float(pix_grad_scale) * (
                    float(a_word[0].item()) + float(a_loc[0].item())
                )
                d_ty = float(self.cfg.apply_scale) * float(self.cfg.weight_translate) * float(self.cfg.grad_mul_translate) * float(pix_grad_scale) * (
                    float(a_word[1].item()) + float(a_loc[1].item())
                )
                d_log_s = float(self.cfg.apply_scale) * float(self.cfg.weight_l0_affine) * float(self.cfg.grad_mul_affine) * float(pix_grad_scale) * (
                    float(a_word[2].item()) + float(a_loc[2].item())
                )
                d_theta = float(self.cfg.apply_scale) * float(self.cfg.weight_l0_affine) * float(self.cfg.grad_mul_affine) * float(pix_grad_scale) * float(a_word[3].item())
                d_sx = float(self.cfg.apply_scale) * float(self.cfg.weight_l1_affine) * float(self.cfg.grad_mul_affine) * float(pix_grad_scale) * float(a_loc[3].item())
                d_sy = float(self.cfg.apply_scale) * float(self.cfg.weight_l1_affine) * float(self.cfg.grad_mul_affine) * float(pix_grad_scale) * float(a_loc[4].item())

                if hasattr(m, "translate") and isinstance(m.translate, torch.Tensor):
                    dv = torch.tensor([[d_tx, d_ty]], device=m.translate.device, dtype=m.translate.dtype)
                    m.translate.data.add_(float(self.cfg.lr_translate) * dv)
                    delta_translate += float(torch.linalg.norm((float(self.cfg.lr_translate) * dv).float()).item())

                if hasattr(m, "log_scale") and isinstance(m.log_scale, torch.Tensor):
                    dv = torch.tensor([d_log_s], device=m.log_scale.device, dtype=m.log_scale.dtype)
                    m.log_scale.data.add_(float(self.cfg.lr_affine) * dv)
                    delta_affine += float(torch.linalg.norm((float(self.cfg.lr_affine) * dv).float()).item())

                if hasattr(m, "theta") and isinstance(m.theta, torch.Tensor):
                    dv = torch.tensor([d_theta], device=m.theta.device, dtype=m.theta.dtype)
                    m.theta.data.add_(float(self.cfg.lr_affine) * dv)
                    delta_affine += float(torch.linalg.norm((float(self.cfg.lr_affine) * dv).float()).item())

                if hasattr(m, "log_scale_xy") and isinstance(m.log_scale_xy, torch.Tensor):
                    dv = torch.tensor([[d_sx, d_sy]], device=m.log_scale_xy.device, dtype=m.log_scale_xy.dtype)
                    m.log_scale_xy.data.add_(float(self.cfg.lr_affine) * dv)
                    delta_affine += float(torch.linalg.norm((float(self.cfg.lr_affine) * dv).float()).item())

                # Optional tiny local joint term from unsatisfied residual.
                G_unsat = G_hist[models.index(m)] - G_word_proj[models.index(m)] - loc["G_loc"]
                if hasattr(m, "joint_xy") and isinstance(m.joint_xy, torch.Tensor) and G_unsat.numel() > 0:
                    J_new = affine_J_from_model(m).to(device=m.joint_xy.device, dtype=torch.float32)
                    d_pre = (float(self.cfg.apply_scale) * float(self.cfg.weight_jointxy) * float(self.cfg.grad_mul_jointxy) * float(pix_grad_scale)) * (G_unsat.to(m.joint_xy.device) @ _safe_inverse_2x2(J_new))
                    m.joint_xy.data.add_((float(self.cfg.lr_joint_xy) * d_pre).to(dtype=m.joint_xy.dtype))
                    delta_joint += float(torch.linalg.norm((float(self.cfg.lr_joint_xy) * d_pre).float()).item())

        # Separation projection in layout space.
        total_sep_shift = _resolve_overlap_translate_only(
            models,
            W=256,
            H=256,
            s_box_ref=max(1e-6, float(getattr(models[0], "s_box", 1.0))),
            gap_px=float(self.cfg.gap_px),
            sep_iters=int(self.cfg.sep_iters),
            bbox_padding_px=float(self.cfg.bbox_padding_px),
        )

        # Derive per-joint radius from realized L0+L1 affine only.
        with torch.no_grad():
            for m, snap_row, pack_old in zip(models, self.snapshot, packs):
                p_r = getattr(m, "joint_r_log", None)
                if not isinstance(p_r, torch.Tensor):
                    continue
                J_old = affine_J_from_model(type("Obj", (), {
                    "joint_xy": snap_row["joint_xy"],
                    "log_scale": snap_row["log_scale"],
                    "log_scale_xy": snap_row["log_scale_xy"],
                    "theta": snap_row["theta"],
                })()) if False else None
                # Rebuild old/new affine maps directly from snapshots/models.
                old_log_scale = snap_row.get("log_scale", None)
                old_log_sxy = snap_row.get("log_scale_xy", None)
                old_theta = snap_row.get("theta", None)
                if old_log_scale is None or old_log_sxy is None or old_theta is None:
                    continue
                log_scale_bak = m.log_scale.detach().clone() if hasattr(m, "log_scale") else None
                log_sxy_bak = m.log_scale_xy.detach().clone() if hasattr(m, "log_scale_xy") else None
                theta_bak = m.theta.detach().clone() if hasattr(m, "theta") else None
                m.log_scale.data.copy_(old_log_scale.to(device=m.log_scale.device, dtype=m.log_scale.dtype))
                m.log_scale_xy.data.copy_(old_log_sxy.to(device=m.log_scale_xy.device, dtype=m.log_scale_xy.dtype))
                m.theta.data.copy_(old_theta.to(device=m.theta.device, dtype=m.theta.dtype))
                J0 = affine_J_from_model(m).detach().to(device=p_r.device, dtype=torch.float32)
                m.log_scale.data.copy_(log_scale_bak.to(device=m.log_scale.device, dtype=m.log_scale.dtype))
                m.log_scale_xy.data.copy_(log_sxy_bak.to(device=m.log_scale_xy.device, dtype=m.log_scale.dtype))
                m.theta.data.copy_(theta_bak.to(device=m.theta.device, dtype=m.theta.dtype))
                J1 = affine_J_from_model(m).detach().to(device=p_r.device, dtype=torch.float32)

                A_delta = _safe_inverse_2x2(J0) @ J1
                N_old = _estimate_normals_post(m, pack_old.P_post.to(device=p_r.device, dtype=torch.float32))
                N_new = N_old @ A_delta
                scale_r = torch.linalg.norm(N_new, dim=1).clamp_min(1e-8)
                base = snap_row["joint_r_log"].to(device=p_r.device, dtype=p_r.dtype)
                p_r.data.copy_(base + torch.log(scale_r).to(dtype=p_r.dtype))
                delta_radius += float(torch.linalg.norm(torch.log(scale_r).float()).item())

        if optimizer is not None and bool(self.cfg.reset_optimizer_state):
            try:
                optimizer.state.clear()
            except Exception:
                pass
            try:
                optimizer.zero_grad(set_to_none=True)
            except Exception:
                pass

        payload = {
            "applied": True,
            "it_end": int(it_end),
            "window_start_it": int(self.window_start_it),
            "window_steps": int(self.steps_collected),
            "reduce": str(reduce_mode),
            "delta_joint_xy_norm": float(delta_joint),
            "delta_translate_norm": float(delta_translate),
            "delta_affine_norm": float(delta_affine),
            "delta_radius_follow_affine_norm": float(delta_radius),
            "sep_translate_norm": float(total_sep_shift),
        }
        _write_jsonl(str(self.cfg.log_jsonl_path or ""), payload)
        self.begin_window(models, it_start=int(it_end))
        return payload
