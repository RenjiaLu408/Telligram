# -*- coding: utf-8 -*-
"""
Constraint projection for per-joint displacement fields.

Goal:
  keep a transferred displacement field close to the original one, while
  suppressing "neighbor attraction" and local collapse.

Typical usage:
  d_proj, dbg = project_displacement_with_constraints(
      P=current_points,            # (N,2) current joint positions
      d_raw=raw_displacement,      # (N,2) proposed update
      E=graph_edges,               # (M,2) optional
      S=stroke_ranges,             # (K,2) optional fallback
      source_idx=hot_indices,      # optional source joints
      cfg=ProjectionCfg(...),
  )
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch


@dataclass
class ProjectionCfg:
    # Blend toward neighbor-average displacement (graph Laplacian smoothing).
    smooth_lam: float = 0.15
    smooth_iters: int = 1
    # Anti-attraction threshold on radial relative motion wrt source nodes.
    # Enforce (d_i - d_s)·n_is >= -tau.
    no_inward_tau: float = 0.0
    # Per-node displacement capacity (px) if capacity tensor is not provided.
    capacity_px: float = 1.5
    # Edge-length lower bound after update: d_new >= min_edge_ratio * d_ref.
    min_edge_ratio: float = 0.80
    edge_guard_iters: int = 1
    # Keep mean displacement equal to raw mean (avoids drift introduced by projection).
    preserve_mean: bool = True
    eps: float = 1e-6


def _empty_edges(device: torch.device) -> torch.Tensor:
    return torch.zeros((0, 2), device=device, dtype=torch.long)


def unique_undirected_edges(E: Optional[torch.Tensor], N: int, device: torch.device) -> torch.Tensor:
    if E is None or (not isinstance(E, torch.Tensor)) or E.numel() == 0 or int(N) <= 1:
        return _empty_edges(device)
    e = E.reshape(-1, 2).to(device=device, dtype=torch.long)
    i = torch.minimum(e[:, 0], e[:, 1])
    j = torch.maximum(e[:, 0], e[:, 1])
    e2 = torch.stack([i, j], dim=1)
    valid = (
        (e2[:, 0] >= 0) & (e2[:, 0] < int(N)) &
        (e2[:, 1] >= 0) & (e2[:, 1] < int(N)) &
        (e2[:, 0] != e2[:, 1])
    )
    e2 = e2[valid]
    if e2.numel() == 0:
        return _empty_edges(device)
    return torch.unique(e2, dim=0)


def edges_from_strokes(S: Optional[torch.Tensor], N: int, device: torch.device) -> torch.Tensor:
    if S is None or (not isinstance(S, torch.Tensor)) or S.numel() == 0 or int(N) <= 1:
        return _empty_edges(device)
    S2 = S.reshape(-1, 2).to(device=device, dtype=torch.long)
    out = []
    for se in S2.tolist():
        s = int(se[0])
        e = int(se[1])
        if (e - s) < 2:
            continue
        s = max(0, min(int(N) - 1, s))
        e = max(0, min(int(N), e))
        if (e - s) < 2:
            continue
        i0 = torch.arange(s, e - 1, device=device, dtype=torch.long)
        out.append(torch.stack([i0, i0 + 1], dim=1))
    if len(out) == 0:
        return _empty_edges(device)
    return unique_undirected_edges(torch.cat(out, dim=0), N=N, device=device)


def _build_adjacency(E: torch.Tensor, N: int) -> Tuple[torch.Tensor, torch.Tensor]:
    if E.numel() == 0:
        return torch.zeros((0,), dtype=torch.long, device=E.device), torch.zeros((0,), dtype=torch.long, device=E.device)
    i0 = E[:, 0].to(dtype=torch.long)
    i1 = E[:, 1].to(dtype=torch.long)
    src = torch.cat([i0, i1], dim=0)
    dst = torch.cat([i1, i0], dim=0)
    valid = (
        (src >= 0) & (src < int(N)) &
        (dst >= 0) & (dst < int(N)) &
        (src != dst)
    )
    return src[valid], dst[valid]


@torch.no_grad()
def project_displacement_with_constraints(
    *,
    P: torch.Tensor,              # (N,2)
    d_raw: torch.Tensor,          # (N,2)
    E: Optional[torch.Tensor] = None,   # (M,2)
    S: Optional[torch.Tensor] = None,   # (K,2) stroke ranges [s,e)
    source_idx: Optional[torch.Tensor] = None,  # (Ns,)
    capacity_px: Optional[torch.Tensor] = None,  # scalar or (N,)
    cfg: Optional[ProjectionCfg] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    if cfg is None:
        cfg = ProjectionCfg()

    if P.ndim != 2 or d_raw.ndim != 2 or P.shape != d_raw.shape or int(P.shape[1]) != 2:
        raise ValueError(f"expect P,d_raw=(N,2), got P={tuple(P.shape)} d_raw={tuple(d_raw.shape)}")

    device = P.device
    dtype = P.dtype
    N = int(P.shape[0])
    if N <= 0:
        return d_raw, {
            "n_nodes": 0.0,
            "n_edges": 0.0,
            "anti_fix_count": 0.0,
            "edge_fix_count": 0.0,
            "mean_shift_norm": 0.0,
            "raw_norm_mean": 0.0,
            "proj_norm_mean": 0.0,
        }

    edges = unique_undirected_edges(E, N=N, device=device)
    if edges.numel() == 0:
        edges = edges_from_strokes(S, N=N, device=device)

    d = d_raw.detach().clone().to(device=device, dtype=dtype)
    target_mean = d_raw.mean(dim=0, keepdim=True).detach() if bool(cfg.preserve_mean) else None

    # 1) Graph smoothing (optional)
    if edges.numel() > 0 and int(cfg.smooth_iters) > 0 and float(cfg.smooth_lam) > 0.0:
        lam = float(max(0.0, min(1.0, float(cfg.smooth_lam))))
        src, dst = _build_adjacency(edges, N=N)
        for _ in range(int(cfg.smooth_iters)):
            acc = torch.zeros_like(d)
            deg = torch.zeros((N,), device=device, dtype=dtype)
            acc.index_add_(0, src, d[dst])
            deg.index_add_(0, src, torch.ones_like(src, dtype=dtype))
            avg = acc / deg.clamp_min(float(cfg.eps))[:, None]
            valid = (deg > 0.0).to(dtype=dtype).view(-1, 1)
            d = (1.0 - lam) * d + lam * (valid * avg + (1.0 - valid) * d)

    anti_fix_count = 0

    # 2) Anti-attraction wrt source nodes: prevent neighbors from moving inward.
    if source_idx is not None and isinstance(source_idx, torch.Tensor) and source_idx.numel() > 0 and edges.numel() > 0:
        sidx = source_idx.reshape(-1).to(device=device, dtype=torch.long)
        sidx = sidx[(sidx >= 0) & (sidx < N)]
        if sidx.numel() > 0:
            src, dst = _build_adjacency(edges, N=N)
            is_source = torch.zeros((N,), device=device, dtype=torch.bool)
            is_source[sidx] = True

            # edges where src is source, dst is neighbor
            m = is_source[src] & (~is_source[dst])
            ss = src[m]
            nn = dst[m]
            if ss.numel() > 0:
                tau = float(max(0.0, float(cfg.no_inward_tau)))
                v = P[nn] - P[ss]                      # source->neighbor
                n = v / torch.linalg.norm(v, dim=1, keepdim=True).clamp_min(float(cfg.eps))
                rel = d[nn] - d[ss]
                a = (rel * n).sum(dim=1)              # radial relative motion
                bad = (a < (-tau))
                if bool(bad.any().item()):
                    corr = 0.5 * ((-tau) - a[bad]).unsqueeze(1) * n[bad]
                    d[nn[bad]] = d[nn[bad]] + corr
                    d[ss[bad]] = d[ss[bad]] - corr
                    anti_fix_count = int(bad.sum().item())

    edge_fix_count = 0

    # 3) Edge-length guard: avoid local collapse after projection.
    if edges.numel() > 0 and int(cfg.edge_guard_iters) > 0 and float(cfg.min_edge_ratio) > 0.0:
        ratio = float(max(0.0, float(cfg.min_edge_ratio)))
        i0 = edges[:, 0].to(dtype=torch.long)
        i1 = edges[:, 1].to(dtype=torch.long)
        pref = P[i1] - P[i0]
        dref = torch.linalg.norm(pref, dim=1).clamp_min(float(cfg.eps))
        dmin = ratio * dref
        for _ in range(int(cfg.edge_guard_iters)):
            p0 = P[i0] + d[i0]
            p1 = P[i1] + d[i1]
            dv = p1 - p0
            dist = torch.linalg.norm(dv, dim=1).clamp_min(float(cfg.eps))
            bad = (dist < dmin)
            if not bool(bad.any().item()):
                continue
            n = dv[bad] / dist[bad].unsqueeze(1)
            push = 0.5 * (dmin[bad] - dist[bad]).unsqueeze(1)
            corr = push * n
            d[i0[bad]] = d[i0[bad]] - corr
            d[i1[bad]] = d[i1[bad]] + corr
            edge_fix_count += int(bad.sum().item())

    # 4) Capacity clamp (per-node max displacement)
    if capacity_px is None:
        cap = torch.full((N,), float(cfg.capacity_px), device=device, dtype=dtype)
    else:
        cap = capacity_px.to(device=device, dtype=dtype).reshape(-1)
        if cap.numel() == 1:
            cap = cap.expand(N)
        elif int(cap.numel()) != N:
            raise ValueError(f"capacity_px must be scalar or (N,), got {tuple(cap.shape)}")
    cap = torch.clamp(cap, min=0.0)
    mag = torch.linalg.norm(d, dim=1).clamp_min(float(cfg.eps))
    scale = torch.minimum(torch.ones_like(mag), cap / mag)
    d = d * scale.unsqueeze(1)

    # 5) Preserve mean displacement from raw field (optional).
    mean_shift_norm = 0.0
    if target_mean is not None:
        cur_mean = d.mean(dim=0, keepdim=True)
        shift = (target_mean - cur_mean)
        d = d + shift
        mean_shift_norm = float(torch.linalg.norm(shift).item())
        # Re-apply capacity after global shift
        mag2 = torch.linalg.norm(d, dim=1).clamp_min(float(cfg.eps))
        scale2 = torch.minimum(torch.ones_like(mag2), cap / mag2)
        d = d * scale2.unsqueeze(1)

    dbg = {
        "n_nodes": float(N),
        "n_edges": float(edges.shape[0]) if edges.numel() > 0 else 0.0,
        "anti_fix_count": float(anti_fix_count),
        "edge_fix_count": float(edge_fix_count),
        "mean_shift_norm": float(mean_shift_norm),
        "raw_norm_mean": float(torch.linalg.norm(d_raw, dim=1).mean().item()),
        "proj_norm_mean": float(torch.linalg.norm(d, dim=1).mean().item()),
    }
    return d, dbg

