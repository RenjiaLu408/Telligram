# -*- coding: utf-8 -*-
"""
calli_node_policy.py

Single source of truth for "special node" policy across TRAIN / TIDY / TOPO / L0L1L2.

Primary policy implemented here
-------------------------------
A node with radius <= zero_radius_eps is treated as DISABLED:
  - It must not be used to build constraints (edges / weld pairs / super-nodes).
  - It must not receive updates (delta) or gradients.
  - It must not contribute to rasterization samples.
  - Segments that touch a disabled node contribute NO tube samples
    (so there is no "cone" taper into radius==0 endpoints).

This module is intentionally torch-only (no diffvg / shapely / PIL).
It is designed to be imported everywhere.

Naming discipline
-----------------
- Prefer model API: `model.joint_xy` (Tensor[N,2]) and `model.joint_r_pix()` OR
  `model.joint_r_pix` (Tensor[N]).
- Radii are in pixels in the *current canvas domain* (same domain as joint_xy).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple, Union

import torch


Tensor = torch.Tensor


# ----------------------------- radii access -----------------------------


def get_joint_r_pix(model) -> Tensor:
    """
    Canonical accessor. Downstream code should standardize on this.

    Required:
      - model has `joint_r_pix` as Tensor[N] OR a callable returning Tensor[N]
    """
    jr = getattr(model, "joint_r_pix", None)
    if jr is None:
        raise AttributeError(
            "Model must expose `joint_r_pix` (Tensor) or `joint_r_pix()` (callable)."
        )
    if callable(jr):
        jr = jr()
    if not isinstance(jr, torch.Tensor):
        raise TypeError("`joint_r_pix` must be a torch.Tensor (or callable returning it).")
    return jr.view(-1)


def enabled_mask_from_radii(r_pix: Tensor, *, zero_radius_eps: float = 1e-4) -> torch.Tensor:
    """Return BoolTensor[N] where True means node is enabled (radius > eps)."""
    if not isinstance(r_pix, torch.Tensor):
        r_pix = torch.as_tensor(r_pix)
    return (r_pix.to(dtype=torch.float32) > float(zero_radius_eps))


# ----------------------------- edge / pair filtering -----------------------------


def filter_pairs_by_enabled(
    pairs_ij: Tensor,
    enabled: torch.Tensor,
) -> Tensor:
    """
    Filter pairs (M,2) by enabled mask.
    Keeps only pairs whose both endpoints are enabled.
    """
    if pairs_ij is None:
        return pairs_ij
    if not isinstance(pairs_ij, torch.Tensor):
        pairs_ij = torch.as_tensor(pairs_ij)
    if pairs_ij.numel() == 0:
        return pairs_ij.to(dtype=torch.long)
    pairs = pairs_ij.to(dtype=torch.long).view(-1, 2)

    en = enabled.to(device=pairs.device, dtype=torch.bool).view(-1)
    i = pairs[:, 0].clamp(min=0, max=en.numel() - 1)
    j = pairs[:, 1].clamp(min=0, max=en.numel() - 1)
    keep = en[i] & en[j]
    return pairs[keep]


def filter_edges_by_enabled(
    edges_ij: Tensor,
    enabled: torch.Tensor,
) -> Tensor:
    """
    Same as filter_pairs_by_enabled; naming is explicit for "stroke adjacency edges".
    """
    return filter_pairs_by_enabled(edges_ij, enabled)


# ----------------------------- update / grad masking -----------------------------


def mask_deltas_inplace(delta: Tensor, enabled: torch.Tensor) -> Tensor:
    """
    In-place mask for per-node deltas.
    delta: (N,*) with first dim N.
    """
    if delta is None:
        return delta
    if not isinstance(delta, torch.Tensor):
        raise TypeError("delta must be torch.Tensor")

    en = enabled.to(device=delta.device, dtype=torch.bool).view(-1)
    if delta.dim() == 1:
        delta[~en] = 0
    else:
        delta[~en, ...] = 0
    return delta


def mask_grads_inplace(param: Tensor, enabled: torch.Tensor) -> None:
    """
    If param.grad exists, zero it out for disabled nodes.
    param: Tensor with first dim N (e.g., joint_xy (N,2), joint_r (N,))
    """
    if param is None or not isinstance(param, torch.Tensor):
        return
    if param.grad is None:
        return
    g = param.grad
    en = enabled.to(device=g.device, dtype=torch.bool).view(-1)
    if g.dim() == 1:
        g[~en] = 0
    else:
        g[~en, ...] = 0


def assert_no_leak(
    tensor: Tensor,
    enabled: torch.Tensor,
    *,
    name: str = "tensor",
    tol: float = 0.0,
) -> None:
    """
    Assert disabled nodes are exactly zero (or <= tol).
    Useful after backprop or after delta construction.
    """
    if tensor is None:
        return
    if not isinstance(tensor, torch.Tensor):
        tensor = torch.as_tensor(tensor)
    en = enabled.to(device=tensor.device, dtype=torch.bool).view(-1)

    if tensor.dim() == 1:
        bad = tensor[~en].abs().max().item() if (~en).any().item() else 0.0
    else:
        bad = tensor[~en, ...].abs().max().item() if (~en).any().item() else 0.0
    if bad > float(tol):
        raise AssertionError(f"[calli_node_policy] leak on disabled nodes for {name}: max={bad} > tol={tol}")


# ----------------------------- sampling policy (no cone to zero) -----------------------------


@dataclass(frozen=True)
class SamplePack:
    centers_xy: Tensor  # (M,2)
    radii_px: Tensor    # (M,)
    enabled_mask: Tensor  # (N,) for reference


def collect_samples_no_cone(
    P_xy: Tensor,          # (N,2) pixel coords in same domain as raster
    R_px: Tensor,          # (N,) radii in pixels in same domain
    S: Tensor,             # (Ns,2) strokes as [start,end) indices into joints
    *,
    samples_per_seg: int = 8,
    radius_boost: float = 1.0,
    zero_radius_eps: float = 1e-4,
    include_disks: bool = True,
    include_segments: bool = True,
) -> SamplePack:
    """
    Build disk/tube samples with strict "no cone to zero":
      - disks: only nodes with R > eps
      - segments: only segments whose BOTH endpoints have R > eps
        (entire segment skipped if either endpoint disabled)

    This matches the policy needed to keep r==0 nodes truly "invisible".
    """
    if P_xy is None or R_px is None:
        device = torch.device("cpu")
        zC = torch.zeros((0, 2), device=device, dtype=torch.float32)
        zR = torch.zeros((0,), device=device, dtype=torch.float32)
        zE = torch.zeros((0,), device=device, dtype=torch.bool)
        return SamplePack(zC, zR, zE)

    device = P_xy.device
    P = P_xy.to(dtype=torch.float32)
    R = R_px.to(dtype=torch.float32).view(-1)
    N = int(P.shape[0])
    enabled = enabled_mask_from_radii(R, zero_radius_eps=float(zero_radius_eps)).to(device=device)

    centers = []
    radii = []

    # disks
    if include_disks and N > 0:
        m = enabled
        if bool(m.any().item()):
            centers.append(P[m])
            radii.append(R[m])

    # tubes along strokes
    if include_segments:
        S2 = torch.as_tensor(S, device=device, dtype=torch.long).view(-1, 2)
        sp = int(max(2, samples_per_seg))
        t = torch.linspace(0.0, 1.0, steps=sp, device=device, dtype=torch.float32)

        for (s, e) in S2.tolist():
            s = int(s); e = int(e)
            if e - s < 2:
                continue
            s = max(0, min(N - 1, s))
            e = max(0, min(N, e))
            for j in range(s, e - 1):
                if not (bool(enabled[j].item()) and bool(enabled[j + 1].item())):
                    continue  # strict: skip segments touching disabled endpoint
                p0 = P[j]
                p1 = P[j + 1]
                r0 = R[j]
                r1 = R[j + 1]
                pts = (1.0 - t)[:, None] * p0[None, :] + t[:, None] * p1[None, :]
                rr = (1.0 - t) * r0 + t * r1
                centers.append(pts)
                radii.append(rr)

    if centers:
        C = torch.cat(centers, dim=0).contiguous()
        Rr = torch.cat(radii, dim=0).contiguous()
        if float(radius_boost) != 1.0:
            Rr = Rr * float(radius_boost)
        Rr = Rr.clamp(min=0.0)
    else:
        C = torch.zeros((0, 2), device=device, dtype=torch.float32)
        Rr = torch.zeros((0,), device=device, dtype=torch.float32)

    return SamplePack(C, Rr, enabled)


# ----------------------------- weld helpers -----------------------------


def filter_weld_pairs(
    weld_pairs_ij: Tensor,
    r_pix: Tensor,
    *,
    zero_radius_eps: float = 1e-4,
) -> Tuple[Tensor, Tensor]:
    """
    Convenience: compute enabled mask from r_pix and filter weld_pairs.
    Returns (filtered_pairs, enabled_mask).
    """
    enabled = enabled_mask_from_radii(r_pix, zero_radius_eps=float(zero_radius_eps)).to(
        device=weld_pairs_ij.device if isinstance(weld_pairs_ij, torch.Tensor) else r_pix.device
    )
    filtered = filter_pairs_by_enabled(weld_pairs_ij, enabled)
    return filtered, enabled
