# -*- coding: utf-8 -*-
"""util_refactored.py

Single source of truth (dependency-light; NO diffvg) for sampling + soft union
+ optional bridge utilities shared across train/tidy/topo.

Key semantic: no cone into zero-radius
-------------------------------------
If a joint radius is 0 (or <= disable_eps):
  - that joint contributes no disk
  - any segment that touches such a joint contributes no samples
Therefore, if a r==0 joint is connected to other r>0 stroke, the final raster
is ONLY r>0 joints rendered as disks; we do NOT render a cone/tube into r==0.
"""

from __future__ import annotations
from typing import Dict, List, Optional, Tuple

import torch


def sample_joint_strokes_no_cone_to_zero(
    P_xy: torch.Tensor,          # (Nj,2) pixel coords
    R_px: torch.Tensor,          # (Nj,)
    S: torch.Tensor,             # (Ns,2) [s,e)
    *,
    samples_per_seg: int = 8,
    radius_boost: float = 1.0,
    disable_eps: float = 1e-4,
    include_disks: bool = True,
    include_segments: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    device = P_xy.device
    if P_xy is None or P_xy.numel() == 0:
        return (
            torch.zeros((0, 2), device=device, dtype=torch.float32),
            torch.zeros((0,), device=device, dtype=torch.float32),
        )

    P = P_xy.to(dtype=torch.float32)
    R = R_px.to(dtype=torch.float32).view(-1)
    Nj = int(P.shape[0])

    eps = float(disable_eps)
    sp = int(max(2, samples_per_seg))

    centers: List[torch.Tensor] = []
    radii: List[torch.Tensor] = []

    if include_disks:
        m = (R > eps)
        if bool(m.any().item()):
            centers.append(P[m])
            radii.append(R[m])

    if include_segments:
        S2 = torch.as_tensor(S, device=device, dtype=torch.long).reshape(-1, 2)
        t = torch.linspace(0.0, 1.0, steps=sp, device=device, dtype=torch.float32)

        for (s, e) in S2.tolist():
            s = int(s); e = int(e)
            if e - s < 2:
                continue
            s = max(0, min(Nj - 1, s))
            e = max(0, min(Nj, e))
            for j in range(s, e - 1):
                r0 = float(R[j].item())
                r1 = float(R[j + 1].item())
                if (r0 <= eps) or (r1 <= eps):
                    continue
                p0 = P[j]
                p1 = P[j + 1]
                pts = (1.0 - t)[:, None] * p0[None, :] + t[:, None] * p1[None, :]
                rr = (1.0 - t) * R[j] + t * R[j + 1]
                centers.append(pts)
                radii.append(rr)

    if not centers:
        return (
            torch.zeros((0, 2), device=device, dtype=torch.float32),
            torch.zeros((0,), device=device, dtype=torch.float32),
        )

    C = torch.cat(centers, dim=0).contiguous()
    Rr = torch.cat(radii, dim=0).contiguous()

    if float(radius_boost) != 1.0:
        Rr = Rr * float(radius_boost)

    Rr = torch.clamp(Rr, min=0.0)
    return C, Rr


def _sanitize_edges_undirected(edges: torch.Tensor, Nj: int) -> torch.Tensor:
    if edges is None or (not isinstance(edges, torch.Tensor)) or edges.numel() == 0:
        dev = edges.device if isinstance(edges, torch.Tensor) else torch.device("cpu")
        return torch.zeros((0, 2), dtype=torch.long, device=dev)
    e = edges.reshape(-1, 2).to(dtype=torch.long)
    a = e[:, 0]
    b = e[:, 1]
    ok = (a >= 0) & (b >= 0) & (a < int(Nj)) & (b < int(Nj)) & (a != b)
    e = e[ok]
    if e.numel() == 0:
        return torch.zeros((0, 2), dtype=torch.long, device=edges.device)
    a = torch.minimum(e[:, 0], e[:, 1])
    b = torch.maximum(e[:, 0], e[:, 1])
    e = torch.stack([a, b], dim=1)
    e = torch.unique(e, dim=0)
    return e


def sample_joint_edges_no_cone_to_zero(
    P_xy: torch.Tensor,          # (Nj,2) pixel coords
    R_px: torch.Tensor,          # (Nj,)
    edges: torch.Tensor,         # (E,2) undirected
    *,
    samples_per_seg: int = 8,
    radius_boost: float = 1.0,
    disable_eps: float = 1e-4,
    include_disks: bool = True,
    include_segments: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    device = P_xy.device
    if P_xy is None or P_xy.numel() == 0:
        return (
            torch.zeros((0, 2), device=device, dtype=torch.float32),
            torch.zeros((0,), device=device, dtype=torch.float32),
        )

    P = P_xy.to(dtype=torch.float32)
    R = R_px.to(dtype=torch.float32).view(-1)
    Nj = int(P.shape[0])
    eps = float(disable_eps)
    sp = int(max(2, samples_per_seg))

    centers: List[torch.Tensor] = []
    radii: List[torch.Tensor] = []

    if include_disks:
        m = (R > eps)
        if bool(m.any().item()):
            centers.append(P[m])
            radii.append(R[m])

    if include_segments:
        E = _sanitize_edges_undirected(edges, Nj)
        if E.numel() > 0:
            t = torch.linspace(0.0, 1.0, steps=sp, device=device, dtype=torch.float32)
            for (i, j) in E.tolist():
                i = int(i); j = int(j)
                r0 = float(R[i].item())
                r1 = float(R[j].item())
                if (r0 <= eps) or (r1 <= eps):
                    continue
                p0 = P[i]
                p1 = P[j]
                pts = (1.0 - t)[:, None] * p0[None, :] + t[:, None] * p1[None, :]
                rr = (1.0 - t) * R[i] + t * R[j]
                centers.append(pts)
                radii.append(rr)

    if not centers:
        return (
            torch.zeros((0, 2), device=device, dtype=torch.float32),
            torch.zeros((0,), device=device, dtype=torch.float32),
        )

    C = torch.cat(centers, dim=0).contiguous()
    Rr = torch.cat(radii, dim=0).contiguous()
    if float(radius_boost) != 1.0:
        Rr = Rr * float(radius_boost)
    Rr = torch.clamp(Rr, min=0.0)
    return C, Rr


def graph_endpoints_idx(edges: torch.Tensor, Nj: int) -> torch.Tensor:
    """
    Return node indices with degree==1 under undirected edges.
    """
    if edges is None or (not isinstance(edges, torch.Tensor)) or edges.numel() == 0 or int(Nj) <= 0:
        dev = edges.device if isinstance(edges, torch.Tensor) else torch.device("cpu")
        return torch.zeros((0,), dtype=torch.long, device=dev)
    e = _sanitize_edges_undirected(edges, int(Nj))
    if e.numel() == 0:
        return torch.zeros((0,), dtype=torch.long, device=edges.device)
    deg = torch.zeros((int(Nj),), device=e.device, dtype=torch.long)
    deg.index_add_(0, e[:, 0], torch.ones_like(e[:, 0], dtype=torch.long))
    deg.index_add_(0, e[:, 1], torch.ones_like(e[:, 1], dtype=torch.long))
    ends = torch.nonzero(deg == 1, as_tuple=False).view(-1)
    return ends

def soft_union_disks_alpha(
    centers_xy: torch.Tensor,
    radii: torch.Tensor,
    H: int,
    W: int,
    *,
    weights: Optional[torch.Tensor] = None,
    sigma: float = 1.2,
    chunk: int = 128,
    eps: float = 1e-6,
    disable_eps: float = 0.0,
) -> torch.Tensor:
    device = centers_xy.device
    if centers_xy.numel() == 0:
        return torch.zeros(1, 1, int(H), int(W), device=device, dtype=torch.float32)

    centers = centers_xy.to(dtype=torch.float32)
    r = radii.to(dtype=torch.float32).clamp(min=0.0)

    if weights is None:
        w = torch.ones_like(r)
    else:
        w = weights.to(dtype=torch.float32).clamp(0.0, 1.0)

    if float(disable_eps) > 0.0:
        enable = (r > float(disable_eps)).to(dtype=torch.float32)
        w = w * enable

    ys = torch.arange(int(H), device=device, dtype=torch.float32)
    xs = torch.arange(int(W), device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    pix = torch.stack([xx, yy], dim=-1).view(-1, 2)

    log_not = torch.zeros(pix.shape[0], device=device, dtype=torch.float32)

    N = int(centers.shape[0])
    step = int(max(1, chunk))
    for s in range(0, N, step):
        c = centers[s : s + step]
        rr = r[s : s + step]
        ww = w[s : s + step]

        diff = pix[:, None, :] - c[None, :, :]
        dist = torch.sqrt((diff * diff).sum(dim=-1) + 1e-12)

        logits = (rr[None, :] - dist) / float(sigma)
        occ = torch.sigmoid(logits) * ww[None, :]
        not_occ = (1.0 - occ).clamp(min=float(eps), max=1.0)
        log_not = log_not + torch.log(not_occ).sum(dim=1)

    alpha = 1.0 - torch.exp(log_not).clamp(0.0, 1.0)
    return alpha.view(1, 1, int(H), int(W))


def build_alpha_from_PRS(
    *,
    P_xy: torch.Tensor,
    R_px: torch.Tensor,
    S: torch.Tensor,
    H: int,
    W: int,
    samples_per_seg: int,
    sigma: float,
    chunk: int,
    radius_boost: float = 1.0,
    disable_eps: float = 1e-4,
    weights: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    C, Rr = sample_joint_strokes_no_cone_to_zero(
        P_xy,
        R_px,
        S,
        samples_per_seg=int(samples_per_seg),
        radius_boost=float(radius_boost),
        disable_eps=float(disable_eps),
    )

    a = soft_union_disks_alpha(
        C,
        Rr,
        H=int(H),
        W=int(W),
        weights=weights,
        sigma=float(sigma),
        chunk=int(chunk),
        disable_eps=float(disable_eps),
    ).clamp(0.0, 1.0)

    return a, {"centers": C, "radii": Rr}


# -------------------------- bridges (torch-only) -----------------------------

def stroke_endpoints_idx(joint_strokes: torch.Tensor) -> torch.Tensor:
    ends: List[int] = []
    for s, e in joint_strokes.tolist():
        s = int(s); e = int(e)
        if e <= s:
            continue
        ends.append(s)
        ends.append(e - 1)
    if not ends:
        return torch.zeros((0,), dtype=torch.long, device=joint_strokes.device)
    ends = sorted(set(ends))
    return torch.tensor(ends, dtype=torch.long, device=joint_strokes.device)


def _soft_anchor_side(
    P: torch.Tensor, R: torch.Tensor, *, side: str, kind: str,
    tau_x: float = 6.0, tau_y: float = 10.0
):
    if P.numel() == 0:
        z2 = P.new_zeros((2,))
        z1 = R.new_zeros(())
        w  = R.new_zeros((0,))
        return z2, z1, w

    if side == "right":
        xext = P[:, 0] + R
    elif side == "left":
        xext = -(P[:, 0] - R)
    else:
        raise ValueError(side)

    if kind == "top":
        score = xext / float(tau_x) - P[:, 1] / float(tau_y)
    elif kind == "bot":
        score = xext / float(tau_x) + P[:, 1] / float(tau_y)
    else:
        raise ValueError(kind)

    w = torch.softmax(score, dim=0)
    Pbar = (w[:, None] * P).sum(dim=0)
    Rbar = (w * R).sum()
    return Pbar, Rbar, w


def _sample_polyline(ctrl_pts: torch.Tensor, ctrl_r: torch.Tensor, n_per_seg: int):
    device = ctrl_pts.device
    t = torch.linspace(0.0, 1.0, steps=int(n_per_seg), device=device, dtype=torch.float32)
    C_list, R_list = [], []
    for i in range(ctrl_pts.shape[0] - 1):
        p0, p1 = ctrl_pts[i], ctrl_pts[i + 1]
        r0, r1 = ctrl_r[i], ctrl_r[i + 1]
        pts = (1.0 - t)[:, None] * p0[None, :] + t[:, None] * p1[None, :]
        rr  = (1.0 - t) * r0 + t * r1
        if i > 0:
            pts = pts[1:]
            rr  = rr[1:]
        C_list.append(pts)
        R_list.append(rr)
    if not C_list:
        return ctrl_pts.new_zeros((0, 2)), ctrl_r.new_zeros((0,))
    return torch.cat(C_list, dim=0), torch.cat(R_list, dim=0)


def _make_one_bridge_polyline(
    Pa: torch.Tensor, Ra: torch.Tensor,
    Pb: torch.Tensor, Rb: torch.Tensor,
    *,
    delta: float,
    radius_boost: float,
    n_per_seg: int,
    bridge_pad_px: float = 0.8,
):
    z0 = Pa.new_tensor(0.0)
    Pa_out = Pa + torch.stack([Ra + float(delta), z0])
    Pb_out = Pb - torch.stack([Rb + float(delta), z0])

    xmid = 0.5 * (Pa_out[0] + Pb_out[0])
    ymid = 0.5 * (Pa_out[1] + Pb_out[1])
    Pmid = torch.stack([xmid, ymid])

    ctrl_pts = torch.stack([Pa, Pa_out, Pmid, Pb_out, Pb], dim=0)

    r_mid = torch.maximum(Ra, Rb)
    ctrl_r = torch.stack([Ra, Ra, r_mid, Rb, Rb], dim=0) * float(radius_boost)
    ctrl_r = ctrl_r + float(bridge_pad_px)

    return _sample_polyline(ctrl_pts, ctrl_r, n_per_seg=int(n_per_seg))


def build_two_bridges_soft_adjacent_only(
    A_xy: torch.Tensor, A_r: torch.Tensor,
    B_xy: torch.Tensor, B_r: torch.Tensor,
    *,
    tau_x: float = 6.0,
    tau_y: float = 10.0,
    delta: float = 0.2,
    n_per_seg: int = 6,
    radius_boost: float = 1.25,
    bridge_pad_px: float = 0.8,
):
    if A_xy.numel() == 0 or B_xy.numel() == 0:
        z2 = A_xy.new_zeros((0, 2))
        z1 = A_r.new_zeros((0,))
        return z2, z1, z1, []

    A_top, Ar_top, _ = _soft_anchor_side(A_xy, A_r, side="right", kind="top", tau_x=tau_x, tau_y=tau_y)
    A_bot, Ar_bot, _ = _soft_anchor_side(A_xy, A_r, side="right", kind="bot", tau_x=tau_x, tau_y=tau_y)
    B_top, Br_top, _ = _soft_anchor_side(B_xy, B_r, side="left",  kind="top", tau_x=tau_x, tau_y=tau_y)
    B_bot, Br_bot, _ = _soft_anchor_side(B_xy, B_r, side="left",  kind="bot", tau_x=tau_x, tau_y=tau_y)

    Ct, Rt = _make_one_bridge_polyline(
        A_top, Ar_top, B_top, Br_top,
        delta=delta, radius_boost=radius_boost, n_per_seg=n_per_seg, bridge_pad_px=bridge_pad_px
    )
    Cb, Rb2 = _make_one_bridge_polyline(
        A_bot, Ar_bot, B_bot, Br_bot,
        delta=delta, radius_boost=radius_boost, n_per_seg=n_per_seg, bridge_pad_px=bridge_pad_px
    )

    centers = torch.cat([Ct, Cb], dim=0)
    radii   = torch.cat([Rt, Rb2], dim=0)
    weights = torch.ones_like(radii)
    return centers, radii, weights, [Ct, Cb]


def build_bridges_soft_adjacent_only(
    A_xy: torch.Tensor, A_r: torch.Tensor,
    B_xy: torch.Tensor, B_r: torch.Tensor,
    *,
    tau: float = 8.0,
    max_dist: float = 40.0,
    gate_s: float = 6.0,
    bridge_samples: int = 10,
    radius_boost: float = 1.25,
):
    Na = int(A_xy.shape[0])
    Nb = int(B_xy.shape[0])
    if Na == 0 or Nb == 0:
        z = A_xy.new_zeros((0, 2))
        return z, A_r.new_zeros((0,)), A_r.new_zeros((0,)), A_xy.new_zeros((0, 2)), A_r.new_zeros((0,))

    diff = A_xy[:, None, :] - B_xy[None, :, :]
    dist = torch.sqrt((diff * diff).sum(dim=-1) + 1e-12)

    w = torch.softmax(-dist / float(tau), dim=1)
    B_bar = (w[..., None] * B_xy[None, :, :]).sum(dim=1)
    R_bar = (w * B_r[None, :]).sum(dim=1)

    d = torch.sqrt(((A_xy - B_bar) ** 2).sum(dim=-1) + 1e-12)
    gate = torch.sigmoid((float(max_dist) - d) / float(gate_s)).clamp(0.0, 1.0)

    t = torch.linspace(0.0, 1.0, steps=int(bridge_samples), device=A_xy.device, dtype=torch.float32)
    C = (1.0 - t)[None, :, None] * A_xy[:, None, :] + t[None, :, None] * B_bar[:, None, :]
    R = (1.0 - t)[None, :] * A_r[:, None] + t[None, :] * R_bar[:, None]
    R = R * float(radius_boost)
    Ww = gate[:, None].expand_as(R)

    return C.reshape(-1, 2), R.reshape(-1), Ww.reshape(-1), B_bar, gate


def collect_outlineplus_bridge_debug(
    perC, perR, perS,
    *,
    tau: float = 8.0,
    max_dist: float = 40.0,
    gate_s: float = 6.0,
    bridge_samples: int = 10,
    radius_boost: float = 1.25,
    gate_thr: float = 0.15,
    max_bridges_per_pair: int = 10,
):
    import numpy as np

    device = perC[0].device if len(perC) else torch.device("cpu")
    bridge_polylines = []
    bridge_centers_all = []
    bridge_radii_all = []

    t = torch.linspace(0.0, 1.0, steps=int(bridge_samples), device=device, dtype=torch.float32)

    for i in range(len(perC) - 1):
        Ca, Ra, Sa = perC[i], perR[i], perS[i]
        Cb, Rb, Sb = perC[i + 1], perR[i + 1], perS[i + 1]

        ea = stroke_endpoints_idx(Sa)
        eb = stroke_endpoints_idx(Sb)
        if ea.numel() == 0 or eb.numel() == 0:
            continue

        A_xy, A_r = Ca[ea], Ra[ea]
        B_xy, B_r = Cb[eb], Rb[eb]
        Na, Nb = int(A_xy.shape[0]), int(B_xy.shape[0])
        if Na == 0 or Nb == 0:
            continue

        diff = A_xy[:, None, :] - B_xy[None, :, :]
        dist = torch.sqrt((diff * diff).sum(dim=-1) + 1e-12)

        w = torch.softmax(-dist / float(tau), dim=1)
        B_bar = (w[..., None] * B_xy[None, :, :]).sum(dim=1)
        R_bar = (w * B_r[None, :]).sum(dim=1)

        d = torch.sqrt(((A_xy - B_bar) ** 2).sum(dim=-1) + 1e-12)
        gate = torch.sigmoid((float(max_dist) - d) / float(gate_s)).clamp(0.0, 1.0)

        keep = torch.where(gate > float(gate_thr))[0]
        if keep.numel() == 0:
            continue
        if keep.numel() > int(max_bridges_per_pair):
            scores = gate[keep]
            topk = torch.topk(scores, k=int(max_bridges_per_pair), largest=True).indices
            keep = keep[topk]

        A_sel = A_xy[keep]
        B_sel = B_bar[keep]
        Ar_sel = A_r[keep]
        Br_sel = R_bar[keep]

        C_poly = (1.0 - t)[None, :, None] * A_sel[:, None, :] + t[None, :, None] * B_sel[:, None, :]
        R_poly = ((1.0 - t)[None, :] * Ar_sel[:, None] + t[None, :] * Br_sel[:, None]) * float(radius_boost)

        C_poly_np = C_poly.detach().cpu().numpy()
        for k in range(C_poly_np.shape[0]):
            bridge_polylines.append(C_poly_np[k])

        bridge_centers_all.append(C_poly.reshape(-1, 2))
        bridge_radii_all.append(R_poly.reshape(-1))

    if bridge_centers_all:
        bridge_centers = torch.cat(bridge_centers_all, dim=0)
        bridge_radii = torch.cat(bridge_radii_all, dim=0)
    else:
        bridge_centers = torch.zeros((0, 2), device=device, dtype=torch.float32)
        bridge_radii = torch.zeros((0,), device=device, dtype=torch.float32)

    return bridge_polylines, bridge_centers, bridge_radii
