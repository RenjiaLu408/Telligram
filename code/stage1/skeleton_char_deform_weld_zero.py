# -*- coding: utf-8 -*-
from __future__ import annotations
from typing import Tuple, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import calli_node_policy as NP

def _inv_softplus(y: torch.Tensor) -> torch.Tensor:
    return torch.log(torch.expm1(torch.clamp(y, min=1e-6)))


def reconstruct_outline_inline_from_joints_glyph(
    joint_xy: torch.Tensor,
    joint_r_pix: torch.Tensor,
    outline_bind_joint_idx: torch.Tensor,
    outline_bind_joint_t: torch.Tensor,
    outline_bind_dir: torch.Tensor,
    outline_bind_alpha: torch.Tensor,
    inline_bind_joint_idx: torch.Tensor,
    inline_bind_joint_t: torch.Tensor,
    inline_bind_dir: torch.Tensor,
    inline_bind_alpha: torch.Tensor,
    joint_active: Optional[torch.Tensor] = None,  # (Nj,) bool/float; True means "active radius"
    zero_radius_eps: float = 1e-4,
    *,
    s_box: float,
    mask_res: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    用 stage3 保存的 binding 参数，从 joints 重建 outline / inline（glyph 坐标）
    """
    pixel_to_glyph = float(s_box) / float(mask_res)
    joint_r_glyph = joint_r_pix.to(torch.float32) * pixel_to_glyph

    # Active mask semantics:
    #   - If joint_active provided: use it (preferred).
    #   - Else: infer from joint_r_pix > eps.
    if joint_active is None:
        joint_active = (joint_r_pix.to(torch.float32) > float(zero_radius_eps))
    joint_active = joint_active.to(device=joint_xy.device)

    def _one(bind_joint_idx, bind_joint_t, bind_dir, bind_alpha):
        if bind_joint_idx.numel() == 0:
            return joint_xy.new_zeros((0, 2), dtype=torch.float32)
        j0 = bind_joint_idx[:, 0].long()
        j1 = bind_joint_idx[:, 1].long()
        t = bind_joint_t.to(torch.float32)
        t2 = t[:, None]
        # Default: linear along segment (this yields "cone" when one end radius is 0).
        C = (1.0 - t2) * joint_xy[j0] + t2 * joint_xy[j1]
        R = (1.0 - t) * joint_r_glyph[j0] + t * joint_r_glyph[j1]

        # ✅ New rule to match your desired semantics:
        # If one end is inactive (r≈0), DO NOT render cone/tube along the segment.
        # Collapse those bindings to the active endpoint's disk (C=that endpoint, R=that endpoint radius).
        a0 = joint_active[j0].to(torch.bool)
        a1 = joint_active[j1].to(torch.bool)
        m01 = a0 & (~a1)  # only j0 active
        m10 = (~a0) & a1  # only j1 active
        m00 = (~a0) & (~a1)  # neither active

        if bool(m01.any().item()):
            C = torch.where(m01[:, None], joint_xy[j0], C)
            R = torch.where(m01, joint_r_glyph[j0], R)
        if bool(m10.any().item()):
            C = torch.where(m10[:, None], joint_xy[j1], C)
            R = torch.where(m10, joint_r_glyph[j1], R)
        if bool(m00.any().item()):
            # fully inactive: collapse to zero-radius (effectively removed)
            R = torch.where(m00, torch.zeros_like(R), R)

        P = C + (bind_alpha.to(torch.float32) * R)[:, None] * bind_dir.to(torch.float32)
        return P.to(torch.float32)

    out_xy = _one(outline_bind_joint_idx, outline_bind_joint_t, outline_bind_dir, outline_bind_alpha)
    in_xy  = _one(inline_bind_joint_idx,  inline_bind_joint_t,  inline_bind_dir,  inline_bind_alpha)
    return out_xy, in_xy


def glyph_xy_to_canvas_xy(
    xy_glyph: torch.Tensor,
    bbox: torch.Tensor,
    s_box: float,
    W: int,
    H: int,
    flip_y: bool = True,
) -> torch.Tensor:
    """
    glyph -> canvas(px) 映射（跟你 pipeline 里常用那套一致）
    """
    xmin, ymin, xmax, ymax = [float(v) for v in bbox.tolist()]
    cx = 0.5 * (xmin + xmax)
    cy = 0.5 * (ymin + ymax)
    scale = 2.0 / float(s_box)

    x = xy_glyph[..., 0]
    y = xy_glyph[..., 1]
    xn = (x - cx) * scale
    yn = (y - cy) * scale
    if flip_y:
        yn = -yn

    px = ((xn + 1.0) * 0.5 * float(W)) - 0.5
    py = ((yn + 1.0) * 0.5 * float(H)) - 0.5
    return torch.stack([px, py], dim=-1).to(torch.float32)


class SkeletonCharDeform(nn.Module):
    """
    - joint_xy: nn.Parameter (glyph coords)
    - joint_r_u: nn.Parameter, base radius in pix via softplus
    - joint_r_log: nn.Parameter, multiplicative radius tweak: R = softplus(joint_r_u) * exp(clamp(joint_r_log))
    - outline/inline 由 stage3 的 binding 参数重建
    - ✅ 提供 L2 smooth 用的 edges builder（joint graph）
    - ✅ 新增：从 stage3 npz 读入 weld_pairs / pseudo_edges，用于 L2 smooth（不参与宽度/绘制）
    """

    def __init__(
        self,
        *,
        joint_xy_np: np.ndarray,
        joint_r_pix_np: np.ndarray,
        joint_strokes_np: np.ndarray,
        outline_strokes_np: np.ndarray,
        inline_strokes_np: np.ndarray,
        outline_bind_joint_idx_np: np.ndarray,
        outline_bind_joint_t_np: np.ndarray,
        outline_bind_dir_np: np.ndarray,
        outline_bind_alpha_np: np.ndarray,
        inline_bind_joint_idx_np: np.ndarray,
        inline_bind_joint_t_np: np.ndarray,
        inline_bind_dir_np: np.ndarray,
        inline_bind_alpha_np: np.ndarray,
        # ✅ skeleton->joint 段映射，用来建拓扑 edges（稳定来源）
        skel_joint_idx_np: Optional[np.ndarray] = None,
        # ✅ 新增：weld / pseudo edges（joint 索引空间）
        weld_pairs_np: Optional[np.ndarray] = None,
        pseudo_edges_np: Optional[np.ndarray] = None,
        weld_gid_per_joint_np: Optional[np.ndarray] = None,  # 仅 debug 可视化用
        graph_edges_np: Optional[np.ndarray] = None,         # NEW: true-graph edges
        graph_version: int = 1,
        bbox_np: np.ndarray,
        s_box: float,
        mask_res: int,
        canvas_W: int,
        canvas_H: int,
        device: torch.device,
        flip_y: bool = True,
        zero_radius_eps: float = 1e-4,
        freeze_base_radius: bool = True,
    ):
        super().__init__()
        self.register_buffer("bbox", torch.tensor(np.asarray(bbox_np, dtype=np.float32), device=device))
        self.s_box = float(s_box)
        self.mask_res = int(mask_res)
        self.canvas_W = int(canvas_W)
        self.canvas_H = int(canvas_H)
        self.flip_y = bool(flip_y)

        self.register_buffer("outline_strokes", torch.tensor(np.asarray(outline_strokes_np, dtype=np.int64), device=device))
        self.register_buffer("inline_strokes",  torch.tensor(np.asarray(inline_strokes_np,  dtype=np.int64), device=device))
        self.register_buffer("joint_strokes",   torch.tensor(np.asarray(joint_strokes_np,   dtype=np.int64), device=device))

        self.register_buffer("outline_bind_joint_idx", torch.tensor(np.asarray(outline_bind_joint_idx_np, dtype=np.int64), device=device))
        self.register_buffer("outline_bind_joint_t",   torch.tensor(np.asarray(outline_bind_joint_t_np,   dtype=np.float32), device=device))
        self.register_buffer("outline_bind_dir",       torch.tensor(np.asarray(outline_bind_dir_np,       dtype=np.float32), device=device))
        self.register_buffer("outline_bind_alpha",     torch.tensor(np.asarray(outline_bind_alpha_np,     dtype=np.float32), device=device))

        self.register_buffer("inline_bind_joint_idx",  torch.tensor(np.asarray(inline_bind_joint_idx_np,  dtype=np.int64), device=device))
        self.register_buffer("inline_bind_joint_t",    torch.tensor(np.asarray(inline_bind_joint_t_np,    dtype=np.float32), device=device))
        self.register_buffer("inline_bind_dir",        torch.tensor(np.asarray(inline_bind_dir_np,        dtype=np.float32), device=device))
        self.register_buffer("inline_bind_alpha",      torch.tensor(np.asarray(inline_bind_alpha_np,      dtype=np.float32), device=device))

        # ✅ skel_joint_idx: (Ns,2) 里是 (j0,j1)
        if skel_joint_idx_np is None:
            skel_joint_idx_np = np.zeros((0, 2), dtype=np.int64)
        self.register_buffer("skel_joint_idx", torch.tensor(np.asarray(skel_joint_idx_np, dtype=np.int64), device=device))

        # ✅ weld_pairs: (K,2) (可空)
        if weld_pairs_np is None:
            weld_pairs_np = np.zeros((0, 2), dtype=np.int64)
        self.register_buffer("weld_pairs", torch.tensor(np.asarray(weld_pairs_np, dtype=np.int64), device=device))

        # ✅ pseudo_edges: (M,2) (可空)
        if pseudo_edges_np is None:
            pseudo_edges_np = np.zeros((0, 2), dtype=np.int64)
        self.register_buffer("pseudo_edges", torch.tensor(np.asarray(pseudo_edges_np, dtype=np.int64), device=device))

        # ✅ weld_gid_per_joint: (Nj,) (可空，仅 debug)
        if weld_gid_per_joint_np is None:
            weld_gid_per_joint_np = np.zeros((0,), dtype=np.int64)
        self.register_buffer("weld_gid_per_joint", torch.tensor(np.asarray(weld_gid_per_joint_np, dtype=np.int64), device=device))

        # ✅ graph_edges: (E,2) (可空) - true graph
        if graph_edges_np is None:
            graph_edges_np = np.zeros((0, 2), dtype=np.int64)
        self.register_buffer("graph_edges", torch.tensor(np.asarray(graph_edges_np, dtype=np.int64), device=device))
        self.graph_version = int(graph_version)

        # --- trainable joints (glyph coords) ---
        joint_xy0 = torch.tensor(np.asarray(joint_xy_np, dtype=np.float32), device=device)
        self.joint_xy = nn.Parameter(joint_xy0.clone())

        # --- base radius in pixels via softplus ---
        r0 = torch.tensor(np.asarray(joint_r_pix_np, dtype=np.float32), device=device).view(-1)
        r0 = torch.clamp(r0, min=1e-3)
        self.joint_r_u = nn.Parameter(_inv_softplus(r0))
        r0_raw = torch.tensor(np.asarray(joint_r_pix_np, dtype=np.float32), device=device).view(-1)

        # ✅ Active/inactive semantics:
        #   - r<=eps is treated as DISABLED joint (effective radius must be exactly 0 everywhere downstream)
        #   - we still keep a numerically-stable parameter value for softplus (but we mask it out in outputs)
        eps = float(zero_radius_eps)
        self.zero_radius_eps = float(zero_radius_eps)
        joint_active = (r0_raw > eps)  # bool (Nj,)
        self.register_buffer("joint_active", joint_active)

        # For parameterization stability: inactive joints get a dummy tiny radius for inv_softplus,
        # but their effective radius is masked to 0 in joint_r_pix_base().
        r0_param = torch.where(
            joint_active,
            torch.clamp(r0_raw, min=1e-3),
            torch.full_like(r0_raw, 1e-3),
        )
        self.joint_r_u = nn.Parameter(_inv_softplus(r0_param))
        # --- multiplicative radius tweak ---
        Nj = int(r0_raw.numel())
        self.joint_r_log = nn.Parameter(torch.zeros((Nj,), device=device))

        if bool(freeze_base_radius):
            self.joint_r_u.requires_grad_(False)

        # for priors / debugging (optional)
        self.register_buffer("joint_xy_init", joint_xy0.clone())
        self.register_buffer("joint_r_pix_init_raw", r0_raw.clone())
        # convenient: effective init (masked)
        self.register_buffer("joint_r_pix_init_eff", (r0_raw * joint_active.to(r0_raw.dtype)).clone())

        # affine params in glyph space
        xmin, ymin, xmax, ymax = [float(v) for v in self.bbox.tolist()]
        cx = 0.5 * (xmin + xmax)
        cy = 0.5 * (ymin + ymax)
        self.register_buffer("center", torch.tensor([[cx, cy]], dtype=torch.float32, device=device))

        self.log_scale = nn.Parameter(torch.zeros(1, device=device))
        self.log_scale_xy = nn.Parameter(torch.zeros(1, 2, device=device))
        self.theta = nn.Parameter(torch.zeros(1, device=device))
        self.translate = nn.Parameter(torch.zeros(1, 2, device=device))

    # ---------------- radii ----------------
    def joint_r_pix_base(self) -> torch.Tensor:
        # ✅ mask inactive joints to exact zero radius
        base = F.softplus(self.joint_r_u)
        if hasattr(self, "joint_active") and self.joint_active is not None and self.joint_active.numel() == base.numel():
            return base * self.joint_active.to(base.dtype)
        return base

    def joint_r_pix(self, rlog_min: float = -0.7, rlog_max: float = 0.7) -> torch.Tensor:
        base = self.joint_r_pix_base()
        s = torch.exp(torch.clamp(self.joint_r_log, float(rlog_min), float(rlog_max)))
        return base * s
    def joint_active_mask(self) -> torch.Tensor:
        return self.joint_active

    def joint_enabled_mask(self) -> torch.Tensor:
        """BoolTensor[N]: True means this joint is enabled (radius>eps).

        This is the canonical mask that downstream (L0L1L2/topo/tidy) should use
        to filter edges/weld pairs and to zero-out grads/deltas.
        """
        if hasattr(self, 'joint_active') and self.joint_active is not None:
            return self.joint_active.to(dtype=torch.bool)
        # Fallback: derive from current radius (should rarely happen)
        r = self.joint_r_pix_base() if hasattr(self, 'joint_r_pix_base') else NP.get_joint_r_pix(self)
        eps = float(getattr(self, 'zero_radius_eps', 1e-4))
        return NP.enabled_mask_from_radii(r, zero_radius_eps=eps).to(dtype=torch.bool)
    # ---------------- affine ----------------
    def _apply_affine_glyph(self, P: torch.Tensor) -> torch.Tensor:
        Pc = P - self.center
        scalar = torch.exp(self.log_scale)               # (1,)
        scale_xy = torch.exp(self.log_scale_xy)          # (1,2)
        Pc = Pc * (scalar.unsqueeze(-1) * scale_xy)

        th = self.theta
        cos_t = torch.cos(th)
        sin_t = torch.sin(th)
        Rm = torch.stack(
            [
                torch.stack([cos_t, -sin_t], dim=-1),
                torch.stack([sin_t,  cos_t], dim=-1),
            ],
            dim=-2,
        )  # (1,2,2)

        shp = Pc.shape
        X = Pc.reshape(-1, 2).unsqueeze(0)               # (1,N,2)
        X = torch.bmm(X, Rm)[0].reshape(*shp)            # (N,2)
        return X + self.center + self.translate

    # ---------------- outline/inline ----------------
    def outline_inline_glyph(self, rlog_min: float = -0.7, rlog_max: float = 0.7) -> Tuple[torch.Tensor, torch.Tensor]:
        return reconstruct_outline_inline_from_joints_glyph(
            joint_xy=self.joint_xy,
            joint_r_pix=self.joint_r_pix(rlog_min=rlog_min, rlog_max=rlog_max),
            outline_bind_joint_idx=self.outline_bind_joint_idx,
            outline_bind_joint_t=self.outline_bind_joint_t,
            outline_bind_dir=self.outline_bind_dir,
            outline_bind_alpha=self.outline_bind_alpha,
            inline_bind_joint_idx=self.inline_bind_joint_idx,
            inline_bind_joint_t=self.inline_bind_joint_t,
            inline_bind_dir=self.inline_bind_dir,
            inline_bind_alpha=self.inline_bind_alpha,
            joint_active=self.joint_active if hasattr(self, "joint_active") else None,
            zero_radius_eps=1e-4,
            s_box=self.s_box,
            mask_res=self.mask_res,
        )

    def outline_inline_canvas(self, rlog_min: float = -0.7, rlog_max: float = 0.7) -> Tuple[torch.Tensor, torch.Tensor]:
        out_g, in_g = self.outline_inline_glyph(rlog_min=rlog_min, rlog_max=rlog_max)
        out_g = self._apply_affine_glyph(out_g)
        in_g  = self._apply_affine_glyph(in_g)
        out_c = glyph_xy_to_canvas_xy(out_g, self.bbox, self.s_box, self.canvas_W, self.canvas_H, flip_y=self.flip_y)
        in_c  = glyph_xy_to_canvas_xy(in_g,  self.bbox, self.s_box, self.canvas_W, self.canvas_H, flip_y=self.flip_y)
        return out_c, in_c

    # ---------------- joints canvas + radii canvas ----------------
    def joints_canvas(self, W: int | None = None, H: int | None = None) -> torch.Tensor:
        W = int(self.canvas_W if W is None else W)
        H = int(self.canvas_H if H is None else H)
        P = self._apply_affine_glyph(self.joint_xy)
        return glyph_xy_to_canvas_xy(P, self.bbox, self.s_box, W, H, flip_y=self.flip_y)

    def joint_r_canvas(self, W: int | None = None, rlog_min: float = -0.7, rlog_max: float = 0.7) -> torch.Tensor:
        W = int(self.canvas_W if W is None else W)
        return self.joint_r_pix(rlog_min=rlog_min, rlog_max=rlog_max) * (float(W) / float(self.mask_res))

    def joints_canvas_and_radii(self, W: int, H: int, rlog_min: float = -0.7, rlog_max: float = 0.7):
        P_c = self.joints_canvas(W=W, H=H)
        R_c = self.joint_r_canvas(W=W, rlog_min=rlog_min, rlog_max=rlog_max)
        return P_c, R_c

    # =======================
    # ✅ edges builder for L2
    # =======================
    @staticmethod
    def _sanitize_edges(edges: torch.Tensor, Nj: int, *, device: Optional[torch.device] = None) -> torch.Tensor:
        """
        edges: (M,2) long
        - drop invalid / self-loop
        - undirected: (min,max)
        - unique
        """
        if device is None:
            device = edges.device if isinstance(edges, torch.Tensor) else torch.device("cpu")

        if edges is None or edges.numel() == 0:
            return torch.zeros((0, 2), dtype=torch.long, device=device)

        e = edges.reshape(-1, 2).to(torch.long)
        a = e[:, 0]
        b = e[:, 1]

        valid = (a >= 0) & (b >= 0) & (a < Nj) & (b < Nj) & (a != b)
        e = e[valid]
        if e.numel() == 0:
            return torch.zeros((0, 2), dtype=torch.long, device=device)

        # undirected canonical
        a = torch.minimum(e[:, 0], e[:, 1])
        b = torch.maximum(e[:, 0], e[:, 1])
        e = torch.stack([a, b], dim=-1)

        # unique rows
        e = torch.unique(e, dim=0)
        return e

    @staticmethod
    def _expand_joint_strokes_to_edges(joint_strokes: torch.Tensor, Nj: int) -> torch.Tensor:
        """
        joint_strokes: (K,2) each row is [start,end) indices in joint list (end exclusive).
        return: consecutive edges (i,i+1) within each stroke.
        """
        dev = joint_strokes.device if isinstance(joint_strokes, torch.Tensor) else torch.device("cpu")
        if joint_strokes is None or joint_strokes.numel() == 0:
            return torch.zeros((0, 2), dtype=torch.long, device=dev)

        js = joint_strokes.reshape(-1, 2).to(torch.long)
        edges = []
        for s, e in js.tolist():
            s = int(s); e = int(e)
            s = max(0, min(s, Nj))
            e = max(0, min(e, Nj))
            if e - s < 2:
                continue
            for i in range(s, e - 1):
                edges.append((i, i + 1))

        if not edges:
            return torch.zeros((0, 2), dtype=torch.long, device=dev)
        return torch.tensor(edges, dtype=torch.long, device=dev)

    @torch.no_grad()
    def l2_edges(
        self,
        *,
        # base topology sources
        use_skel_joint_idx: bool = True,
        use_bind_joint_idx: bool = False,
        use_joint_strokes: bool = False,
        use_graph_edges: bool = True,
        # npz-added topology sources
        use_npz_weld_pairs: bool = True,
        use_pseudo_edges: bool = True,
    ) -> torch.Tensor:
        """
        返回用于 L2 smooth 的 joint graph edges: (M,2) long (undirected, unique).

        推荐默认：
          - use_skel_joint_idx=True（最稳定）
          - use_npz_weld_pairs=True（把 junction 焊接关系作为 L2 spring）
          - use_pseudo_edges=True（把多连通分量“伪连通”用于 smooth；不参与渲染/宽度）
          - use_graph_edges=True（true graph 优先）
        """
        Nj = int(self.joint_xy.shape[0])
        dev = self.joint_xy.device
        parts = []

        if int(getattr(self, "graph_version", 1)) >= 2:
            use_npz_weld_pairs = False

        # --- base ---
        if use_skel_joint_idx and self.skel_joint_idx.numel() > 0:
            parts.append(self.skel_joint_idx)

        if use_bind_joint_idx:
            if self.outline_bind_joint_idx.numel() > 0:
                parts.append(self.outline_bind_joint_idx)
            if self.inline_bind_joint_idx.numel() > 0:
                parts.append(self.inline_bind_joint_idx)

        if use_joint_strokes and self.joint_strokes.numel() > 0:
            parts.append(self._expand_joint_strokes_to_edges(self.joint_strokes, Nj))

        if use_graph_edges and hasattr(self, "graph_edges") and self.graph_edges is not None and self.graph_edges.numel() > 0:
            parts.append(self.graph_edges)

        # --- npz additions ---
        if use_npz_weld_pairs and hasattr(self, "weld_pairs") and self.weld_pairs is not None and self.weld_pairs.numel() > 0:
            parts.append(self.weld_pairs)

        if use_pseudo_edges and hasattr(self, "pseudo_edges") and self.pseudo_edges is not None and self.pseudo_edges.numel() > 0:
            parts.append(self.pseudo_edges)

        if not parts:
            return torch.zeros((0, 2), dtype=torch.long, device=dev)

        e = torch.cat([p.reshape(-1, 2).to(torch.long) for p in parts if p is not None and p.numel() > 0], dim=0).to(dev)
        e = self._sanitize_edges(e, Nj, device=dev)
        # Drop edges touching DISABLED joints (radius==0 policy)
        try:
            enabled = self.joint_enabled_mask().to(device=dev, dtype=torch.bool).view(-1)
            e = NP.filter_edges_by_enabled(e, enabled)
        except Exception:
            print("[skeleton assert]: NP WRONG!")
        return e

    # ---------------- factory ----------------
    @staticmethod
    def from_stage3_npz(
        npz: "np.lib.npyio.NpzFile | dict",
        *,
        canvas_W: int,
        canvas_H: int,
        device: torch.device,
        flip_y: bool = True,
        freeze_base_radius: bool = True,
    ) -> "SkeletonCharDeform":
        glyph_mask_recon = np.asarray(npz["glyph_mask_recon"])
        mask_res = int(glyph_mask_recon.shape[0])

        joint_strokes = npz["joint_strokes"] if "joint_strokes" in npz else np.zeros((0, 2), np.int32)
        skel_joint_idx = npz["skel_joint_idx"] if "skel_joint_idx" in npz else np.zeros((0, 2), np.int32)

        weld_pairs = npz["weld_pairs"] if "weld_pairs" in npz else np.zeros((0, 2), np.int32)
        pseudo_edges = npz["pseudo_edges"] if "pseudo_edges" in npz else np.zeros((0, 2), np.int32)
        weld_gid_per_joint = npz["weld_gid_per_joint"] if "weld_gid_per_joint" in npz else np.zeros((0,), np.int32)
        graph_edges = npz["graph_edges"] if "graph_edges" in npz else np.zeros((0, 2), np.int32)
        graph_version = int(npz["graph_version"]) if "graph_version" in npz else 1

        return SkeletonCharDeform(
            joint_xy_np=npz["joint_xy"],
            joint_r_pix_np=npz["joint_r_pix"],
            joint_strokes_np=joint_strokes,
            outline_strokes_np=npz["outline_strokes"],
            inline_strokes_np=npz["inline_strokes"],
            outline_bind_joint_idx_np=npz["outline_bind_joint_idx"],
            outline_bind_joint_t_np=npz["outline_bind_joint_t"],
            outline_bind_dir_np=npz["outline_bind_dir"],
            outline_bind_alpha_np=npz["outline_bind_alpha"],
            inline_bind_joint_idx_np=npz["inline_bind_joint_idx"],
            inline_bind_joint_t_np=npz["inline_bind_joint_t"],
            inline_bind_dir_np=npz["inline_bind_dir"],
            inline_bind_alpha_np=npz["inline_bind_alpha"],
            skel_joint_idx_np=skel_joint_idx,
            weld_pairs_np=weld_pairs,
            pseudo_edges_np=pseudo_edges,
            weld_gid_per_joint_np=weld_gid_per_joint,
            graph_edges_np=graph_edges,
            graph_version=graph_version,
            bbox_np=npz["bbox"],
            s_box=float(npz["s_box"]),
            mask_res=mask_res,
            canvas_W=int(canvas_W),
            canvas_H=int(canvas_H),
            device=device,
            flip_y=flip_y,
            freeze_base_radius=freeze_base_radius,
        )
