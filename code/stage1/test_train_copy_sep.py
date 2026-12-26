# -*- coding: utf-8 -*-
"""
train_skel_step1_L0L1L2_noverlap_weld.py

VSD 线路跑通版（围绕你当前痛点做最小侵入修复）：

1) ✅ 每个字母内部也做 morph-close + fill（per-letter postprocess）
2) ✅ 保证边界不参与 morph-close（border-safe close）
3) ✅ 可选 auto_close：自动搜索最小 word_close_radius 使整词刚好连成一块
4) ✅ 修复 radius 读取返回 tuple 导致的 .to() 崩溃
5) 保留：fixed_norm 一次性、sem_mode(fill/edge/mix)、loss 曲线 png、imgΔ、参数Δ、single-object regularizer

依赖外部：
- if_vsd_helper.IFVSDHelper
- visualization.save_composite_rgba
- test_render_camel_skeleton as R
- skeleton_char_deform.SkeletonCharDeform + glyph_xy_to_canvas_xy
"""

import os, math, glob, argparse, json
from pathlib import Path
from typing import Any, List, Tuple, Dict, Optional, Set
import colorsys
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
import unified_region_topo_like_v2_partition_patch7_coverproj_postshrink_lockr_springlen_tgtuniform_corepocs_reset_v2 as ur_topo
import unified_calligram_topo_v4_outline_zero as cg_topo
_HAS_CALLIGRAM_TOPO=True
from if_vsd_helper_new import IFVSDHelper
from visualization import save_composite_rgba
import R_refactored as R
import util_refactored as U
from sem_spacing_connectivity import (
    SemSpacingConfig,
    SemSpacingResult,
    optimize_letter_spacing_for_sem_connectivity,
)
from windowed_word_layout_solver import (
    WindowedHistGradientRelayout,
    WindowedHistGradientRelayoutConfig,
)
# --- import shims: ensure all modules (train/tidy/topo) see the same implementation ---
import sys
from l0l1l2_propagation_rotation_weld_zero import override_grads_L0L1L2
from skeleton_char_deform_weld_zero import SkeletonCharDeform, glyph_xy_to_canvas_xy
# Step1 tidy (external script, strict before/after viz)
# Use the translate-only + word-fit tidy variant (prevents shape changes during tidy
# while handling word oversize via uniform shrink instead of forced centering).
from step1_cloud_tidy_v5_hybrid_localdeform_strictviz_overlapfix_stablequeue_v4_chain_zero import Step1CloudTidy, TidyConfig, _apply_inv_affine_like_model, enforce_weld_joint_xy_, snapshots, save_before_after_panel_from_snaps, _live_s_box_ref
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw
# optional: for region partition via distance transform
try:
    from scipy.ndimage import distance_transform_edt
except Exception:
    distance_transform_edt = None

# ---------------- optional debug panel (mask-part / sensitivity / topo) ----------------
try:
    # Train-aligned + weld-aware topo panel (char_close + word_close + fill, with super-node welding)
    #tidy_maskpart_sens_topo_debug_viz_centerfix_row2label_v3_trainalign_weld_chain
    #topo_mc_wordmask_probe_v2
    from topo_mc_wordmask_probe_v2 import (
        dump_maskpart_sens_topo_panel,
        PanelConfig,
    )
    _HAS_MASKPART_PANEL = True
except Exception as _e:
    print('[warn] train-aligned weld topo panel unavailable:', repr(_e))
    _HAS_MASKPART_PANEL = False
# optional: tidy->topo preword skeleton resampling (standalone module)
try:
    import topo_preword_resample as _topo_pre_rs
    _HAS_TOPO_PRE_RESAMPLE = True
except Exception as _e:
    print("[warn] pre-topo resample module unavailable:", repr(_e))
    _topo_pre_rs = None
    _HAS_TOPO_PRE_RESAMPLE = False
def _rgba_to_whitebg_rgb_torch(rgba_hw4: torch.Tensor) -> torch.Tensor:
    """rgba: (H,W,4) in [0,1] -> rgb on white bg (H,W,3)"""
    rgb = rgba_hw4[..., :3]
    a = rgba_hw4[..., 3:4].clamp(0.0, 1.0)
    return rgb * a + (1.0 - a)  # white bg

@torch.no_grad()
def export_step2_cache(
    models: List[SkeletonCharDeform],
    chars: List[str],
    used_files: List[str],
    *,
    it: int,
    a_fill_11RR: torch.Tensor,                 # (1,1,edge_res,edge_res)
    a_close_11RR: Optional[torch.Tensor] = None,  # (1,1,edge_res,edge_res) morph-close output (pre-fill)
    fixed_norm: Tuple[torch.Tensor, float, torch.Tensor],
    W: int,
    H: int,
    edge_res: int,
    rlog_min: float,
    rlog_max: float,
    out_pt_path: str,
    # ✅ NEW: L2 reference + what to store
    joint_xy0_list: Optional[List[torch.Tensor]] = None,   # each: (Nj,2) on CPU/float
    save_ref_joint_xy0: bool = False,                      # store joint_xy0 per checkpoint (usually False)
    save_delta_joint_xy: bool = True,                      # store delta_joint_xy per checkpoint (usually True)
    # extra debug geometry
    save_extra_geom: bool = True,
):
    """
    导出 Step2 初始化 cache（Step1 -> Step2）：

    Always:
      - mask_full_11HW: (1,1,H,W) 与 word 骨架同分辨率 (H,W)
      - fixed_norm: src_center/sN/dst_center
      - per-glyph core params: joint_xy / translate / log_scale / theta
      - per-glyph optional params: log_scale_xy / joint_r_log (如果存在)

    New (L2 bookkeeping):
      - delta_joint_xy = joint_xy - joint_xy0  (精确 L2 形变，参数空间)
      - optionally store joint_xy0 (ref) per checkpoint (usually store once elsewhere)

    Optional debug:
      - joints_canvas_xy, joints_canvas_xy_norm, radii_canvas_px
    """
    os.makedirs(os.path.dirname(out_pt_path), exist_ok=True)

    # 1) mask: 用 a_fill（edge_res）缩放到 (H,W)
    mask_full = F.interpolate(
        a_fill_11RR.clamp(0.0, 1.0),
        size=(int(H), int(W)),
        mode="bilinear",
        align_corners=False,
    ).clamp(0.0, 1.0).contiguous()  # (1,1,H,W)

    # (optional) morph-close mask (pre-fill): 用 a_close（edge_res）缩放到 (H,W)
    mask_close = None
    if a_close_11RR is not None:
        mask_close = F.interpolate(
            a_close_11RR.clamp(0.0, 1.0),
            size=(int(H), int(W)),
            mode="bilinear",
            align_corners=False,
        ).clamp(0.0, 1.0).contiguous()  # (1,1,H,W)
    # 2) fixed_norm to cpu
    src_center0, sN0, dst_center0 = fixed_norm
    src_center0_cpu = src_center0.detach().cpu().float()
    dst_center0_cpu = dst_center0.detach().cpu().float()

    pack_models = []
    for i, (ch, m, fp) in enumerate(zip(chars, models, used_files)):
        # core params
        jxy = m.joint_xy.detach().cpu().float() if hasattr(m, "joint_xy") else None

        st = {
            "ch": ch,
            "npz_file": os.path.basename(fp),

            # ---- Step2 restore core ----
            "joint_xy": jxy,
            "translate": m.translate.detach().cpu().float() if hasattr(m, "translate") else None,
            "log_scale": m.log_scale.detach().cpu().float() if hasattr(m, "log_scale") else None,
            "theta": m.theta.detach().cpu().float() if hasattr(m, "theta") else None,

            # ---- optional (future unlock) ----
            "log_scale_xy": m.log_scale_xy.detach().cpu().float() if hasattr(m, "log_scale_xy") else None,
            "joint_r_log": m.joint_r_log.detach().cpu().float() if hasattr(m, "joint_r_log") else None,

            # ---- meta ----
            "bbox": m.bbox.detach().cpu().float() if hasattr(m, "bbox") else None,
            "s_box": float(getattr(m, "s_box", 0.0)),
            "s_box_orig": float(getattr(m, "s_box_orig", getattr(m, "s_box", 0.0))),
            "flip_y": bool(getattr(m, "flip_y", True)),
            "mask_res_src": int(getattr(m, "mask_res_src", 0)),
        }

        # ✅ NEW: store exact L2 delta in PARAM space (joint_xy)
        if (joint_xy0_list is not None) and (jxy is not None) and (i < len(joint_xy0_list)):
            jxy0 = joint_xy0_list[i]
            if isinstance(jxy0, torch.Tensor):
                jxy0 = jxy0.detach().cpu().float()
            else:
                # allow numpy/list input
                jxy0 = torch.as_tensor(jxy0, dtype=torch.float32, device="cpu")

            if bool(save_delta_joint_xy):
                # delta in same space as joint_xy (pre-affine glyph space)
                st["delta_joint_xy"] = (jxy - jxy0)

            if bool(save_ref_joint_xy0):
                st["joint_xy0"] = jxy0

        # optional debug geometry
        if bool(save_extra_geom):
            P_c, R_c = _joints_canvas_and_radii(
                m, W=int(W), H=int(H),
                rlog_min=float(rlog_min), rlog_max=float(rlog_max),
            )
            Pn = apply_canvas_normalize(P_c, src_center0, float(sN0), dst_center0)
            st["joints_canvas_xy"] = P_c.detach().cpu().float()
            st["joints_canvas_xy_norm"] = Pn.detach().cpu().float()
            st["radii_canvas_px"] = R_c.detach().cpu().float()
        
        # drop None to keep pt clean
        st = {k: v for k, v in st.items() if v is not None}
        pack_models.append(st)

    payload = {
        "it": int(it),
        "W": int(W),
        "H": int(H),
        "edge_res": int(edge_res),

         # (1,1,H,W) morph-close mask (pre-fill), optional (for calligram/blow)
         **({"mask_close_11HW": mask_close.detach().cpu().half()} if mask_close is not None else {}),

        "fixed_norm": {
            "src_center": src_center0_cpu,
            "sN": float(sN0),
            "dst_center": dst_center0_cpu,
        },

        "models": pack_models,

        # light metadata for debugging
        "has_joint_xy0": bool(save_ref_joint_xy0 and (joint_xy0_list is not None)),
        "has_delta_joint_xy": bool(save_delta_joint_xy and (joint_xy0_list is not None)),
    }

    torch.save(payload, out_pt_path)


@torch.no_grad()
def export_calligram_bundle_npz(
    models: List[SkeletonCharDeform],
    chars: List[str],
    *,
    fixed_norm: Tuple[torch.Tensor, float, torch.Tensor],
    W: int,
    H: int,
    edge_res: int,
    rlog_min: float,
    rlog_max: float,
    a_close_11RR: torch.Tensor,
    a_fill_11RR: torch.Tensor,
    out_npz_path: str,
    # optional extras (for downstream "blow"/fill)
    a_letters_list: Optional[List[torch.Tensor]] = None,
    sep_band_px: int = 3,
    sep_band_thr: float = 0.5,
    dump_debug_png: bool = True,
):
    """Dump a compact numpy bundle for downstream calligram "blow"/fill algorithms.

    Contains:
      - per glyph: joint_xy (glyph), joint_r_log, translate, log_scale, theta, log_scale_xy
      - per glyph (debug): joints_canvas_xy, radii_canvas_px
      - masks:
          * mask_close_11HW: morph-close result (a_close_11RR resized to HxW)
          * mask_fill_11HW:  filled result (a_fill_11RR resized to HxW)
          * mask_letters_base_11HW: union of per-letter masks (optional)
          * mask_sepband_11HW: separation band between letters (optional)
      - fixed_norm
    """
    os.makedirs(os.path.dirname(out_npz_path), exist_ok=True)

    a_close_hw = resize_mask(a_close_11RR, H, W, down_mode="max")
    a_fill_hw = resize_mask(a_fill_11RR,  H, W, down_mode="avg")

    src_center0, sN0, dst_center0 = fixed_norm
    data = {
        "W": int(W),
        "H": int(H),
        "edge_res": int(edge_res),
        "rlog_min": float(rlog_min),
        "rlog_max": float(rlog_max),
        "chars": np.array(list(chars)),
        "fixed_norm_src_center": src_center0.detach().cpu().float().numpy(),
        "fixed_norm_sN": np.array([float(sN0)], dtype=np.float32),
        "fixed_norm_dst_center": dst_center0.detach().cpu().float().numpy(),
        "mask_close_11HW": a_close_hw.detach().cpu().float().numpy(),
        "mask_fill_11HW": a_fill_hw.detach().cpu().float().numpy(),
    }

    mask_letters_base = None
    mask_sepband = None
    try:
        if isinstance(a_letters_list, list) and len(a_letters_list) > 0:
            a_letters = torch.cat(a_letters_list, dim=0).max(dim=0, keepdim=True).values  # (1,1,R,R)
            letters_hw = F.interpolate(
                a_letters.clamp(0.0, 1.0),
                size=(int(H), int(W)),
                mode="bilinear",
                align_corners=False,
            ).clamp(0.0, 1.0).contiguous()
            mask_letters_base = letters_hw
            data["mask_letters_base_11HW"] = letters_hw.detach().cpu().float().numpy()

            thr = float(sep_band_thr)
            rad = int(sep_band_px)

            def _dilate01(x11rr: torch.Tensor, r: int) -> torch.Tensor:
                if r <= 0:
                    return x11rr
                k = 2 * r + 1
                return F.max_pool2d(x11rr, kernel_size=k, stride=1, padding=r)

            bins = [(a > thr).to(dtype=torch.float32).clamp(0.0, 1.0) for a in a_letters_list]
            dil = [_dilate01(b, rad) for b in bins]
            s = torch.stack(dil, dim=0).sum(dim=0)  # (1,1,R,R)
            over = (s >= 2.0).to(dtype=torch.float32)

            union = torch.stack(bins, dim=0).max(dim=0).values  # (1,1,R,R)
            band = (over * (1.0 - union)).clamp(0.0, 1.0)

            band_hw = F.interpolate(
                band,
                size=(int(H), int(W)),
                mode="nearest",
            ).clamp(0.0, 1.0).contiguous()
            mask_sepband = band_hw
            data["mask_sepband_11HW"] = band_hw.detach().cpu().float().numpy()
    except Exception:
        pass

    for i, m in enumerate(models):
        if hasattr(m, "joint_xy"):
            data[f"g{i}_joint_xy"] = m.joint_xy.detach().cpu().float().numpy()
        if hasattr(m, "joint_r_log"):
            data[f"g{i}_joint_r_log"] = m.joint_r_log.detach().cpu().float().numpy()
        if hasattr(m, "translate"):
            data[f"g{i}_translate"] = m.translate.detach().cpu().float().numpy()
        if hasattr(m, "log_scale"):
            data[f"g{i}_log_scale"] = m.log_scale.detach().cpu().float().numpy()
        if hasattr(m, "theta"):
            data[f"g{i}_theta"] = m.theta.detach().cpu().float().numpy()
        if hasattr(m, "log_scale_xy"):
            data[f"g{i}_log_scale_xy"] = m.log_scale_xy.detach().cpu().float().numpy()

        try:
            P_c, R_c = _joints_canvas_and_radii(
                m, W=int(W), H=int(H),
                rlog_min=float(rlog_min), rlog_max=float(rlog_max),
            )
            data[f"g{i}_joints_canvas_xy"] = P_c.detach().cpu().float().numpy()
            data[f"g{i}_radii_canvas_px"] = R_c.detach().cpu().float().numpy()
        except Exception:
            pass

    np.savez_compressed(out_npz_path, **data)

    if bool(dump_debug_png):
        try:
            out_dir = os.path.dirname(out_npz_path)
            tag = os.path.splitext(os.path.basename(out_npz_path))[0].replace("calligram_bundle_", "")
            from PIL import Image

            if mask_letters_base is not None:
                a = mask_letters_base[0, 0].detach().cpu().float().numpy()
                im = Image.fromarray((a * 255.0 + 0.5).astype(np.uint8), mode="L")
                im.save(os.path.join(out_dir, f"calligram_letters_base_{tag}.png"))

            if mask_sepband is not None:
                a = mask_sepband[0, 0].detach().cpu().float().numpy()
                im = Image.fromarray((a * 255.0 + 0.5).astype(np.uint8), mode="L")
                im.save(os.path.join(out_dir, f"calligram_sepband_{tag}.png"))
        except Exception:
            pass


@torch.no_grad()
def save_close_mask_viz(
    models: List[SkeletonCharDeform],
    *,
    fixed_norm: Tuple[torch.Tensor, float, torch.Tensor],
    a_close_11RR: torch.Tensor,
    W: int,
    H: int,
    out_dir: str,
    tag: str,
):
    """Save morph-close mask + skeleton overlay."""
    os.makedirs(out_dir, exist_ok=True)
    a_close_hw = F.interpolate(
        a_close_11RR.clamp(0.0, 1.0),
        size=(int(H), int(W)),
        mode="bilinear",
        align_corners=False,
    ).clamp(0.0, 1.0).contiguous()[0, 0]  # (H,W)

    rgba = torch.cat(
        [
            torch.zeros((int(H), int(W), 3), device=a_close_hw.device, dtype=a_close_hw.dtype),
            a_close_hw.unsqueeze(-1),
        ],
        dim=-1,
    )
    save_composite_rgba(rgba, os.path.join(out_dir, f"mask_close_{tag}.png"))

    try:
        overlay = _overlay_skel_on_combine_rgba(
            rgba, models, fixed_norm,
            W=int(W), H=int(H), point_r=2, line_w=1,
        )
        save_composite_rgba(overlay, os.path.join(out_dir, f"mask_close_skel_{tag}.png"))
    except Exception:
        pass

    return a_close_hw

def _color_from_int_nonblack(k: int) -> tuple[int, int, int]:
    """stable pseudo-random vivid color (never black-ish)"""
    k = (k ^ 0x9E3779B9) & 0xFFFFFFFF
    k = (k * 1664525 + 1013904223) & 0xFFFFFFFF
    h = (k & 0xFFFF) / 65535.0

    k = (k * 1664525 + 1013904223) & 0xFFFFFFFF
    s = 0.75 + 0.25 * ((k & 0xFFFF) / 65535.0)  # high saturation

    k = (k * 1664525 + 1013904223) & 0xFFFFFFFF
    v = 0.60 + 0.30 * ((k & 0xFFFF) / 65535.0)  # avoid too dark

    r, g, b = colorsys.hsv_to_rgb(h, s, v)
    return (int(r * 255), int(g * 255), int(b * 255))


@torch.no_grad()
def _overlay_skel_on_combine_rgba(
    combine_rgba_hw4: torch.Tensor,   # (H,W,4) on device
    models: list,
    norm_both,                        # (src_center, sN, dst_center) from render_outline_or_both_word_rgba
    *,
    W: int,
    H: int,
    point_r: int = 2,
    line_w: int = 1,
) -> torch.Tensor:
    """
    把 joints 画成红点，把 graph_edges/joint_strokes 画成细彩线，overlay 到 combine 上。
    输出：RGBA (H,W,4)，alpha=1（方便直接看对比图）
    """
    # 1) 先把 combine_rgba 合到白底 RGB，方便 PIL 画
    rgb = _rgba_to_whitebg_rgb_torch(combine_rgba_hw4).clamp(0, 1)  # (H,W,3)
    img = (rgb.detach().cpu().numpy() * 255.0).round().astype(np.uint8)
    pil = Image.fromarray(img, mode="RGB")
    drw = ImageDraw.Draw(pil)

    # 2) 取 normalize 参数（对齐 result 的 normalize）
    src_center, sN, dst_center = norm_both
    src_center = src_center.detach().cpu().view(1, 2).float()
    dst_center = dst_center.detach().cpu().view(1, 2).float()
    sN = float(sN)

    # 3) per-char 画线 + 点
    for mi, m in enumerate(models):
        if not hasattr(m, "joints_canvas"):
            continue
        P = m.joints_canvas(W=int(W), H=int(H)).detach().cpu().float()  # (Nj,2) canvas px (未 norm)
        if P.numel() == 0:
            continue

        # apply same normalize as result
        Pn = (P - src_center) * sN + dst_center
        Pn_np = Pn.numpy()

        # edges (prefer true graph)
        edges = getattr(m, "graph_edges", None)
        if isinstance(edges, torch.Tensor) and edges.numel() > 0:
            E = edges.detach().cpu().numpy().astype(np.int64).reshape(-1, 2)
            for ei, (a, b) in enumerate(E.tolist()):
                a = int(a); b = int(b)
                if not (0 <= a < Pn_np.shape[0] and 0 <= b < Pn_np.shape[0]) or a == b:
                    continue
                x0, y0 = float(Pn_np[a, 0]), float(Pn_np[a, 1])
                x1, y1 = float(Pn_np[b, 0]), float(Pn_np[b, 1])
                cid = (mi + 1) * 1000000 + (ei + 1)
                col = _color_from_int_nonblack(cid)
                drw.line((x0, y0, x1, y1), fill=col, width=int(line_w))
        else:
            if hasattr(m, "joint_strokes") and m.joint_strokes is not None:
                S = m.joint_strokes.detach().cpu().numpy().astype(np.int64).reshape(-1, 2)
            else:
                S = np.zeros((0, 2), dtype=np.int64)

            # fallback: strokes
            for si, (s, e) in enumerate(S.tolist()):
                s = int(s); e = int(e)
                if e - s < 2:
                    continue
                for j in range(s, e - 1):
                    x0, y0 = float(Pn_np[j, 0]), float(Pn_np[j, 1])
                    x1, y1 = float(Pn_np[j + 1, 0]), float(Pn_np[j + 1, 1])
                    cid = (mi + 1) * 1000000 + (si + 1) * 1000 + (j + 1)
                    col = _color_from_int_nonblack(cid)
                    drw.line((x0, y0, x1, y1), fill=col, width=int(line_w))

        # 3.2 画红点
        for x, y in Pn_np:
            x = float(x); y = float(y)
            drw.ellipse((x - point_r, y - point_r, x + point_r, y + point_r), fill=(255, 0, 0))

    out_rgb = np.asarray(pil).astype(np.float32) / 255.0
    out_rgb = torch.from_numpy(out_rgb).to(device=combine_rgba_hw4.device, dtype=torch.float32)
    out_a = torch.ones((H, W, 1), device=combine_rgba_hw4.device, dtype=torch.float32)
    return torch.cat([out_rgb, out_a], dim=-1).clamp(0, 1)

# ---------------- loss curve png ----------------
def save_loss_curves_png(
    loss_dir: str,
    it_end: int,
    records: List[dict],
    *,
    window: int = 0,
):
    Path(loss_dir).mkdir(parents=True, exist_ok=True)
    if len(records) == 0:
        return

    if int(window) > 0 and len(records) > int(window):
        rec = records[-int(window):]
        title_range = f"last {int(window)} steps"
    else:
        rec = records
        title_range = f"0..{it_end}"

    xs = [int(r["it"]) for r in rec]

    loss_total = [float(r.get("loss", 0.0)) for r in rec]
    l_sem = [float(r.get("L_sem", 0.0)) for r in rec]
    l_rp  = [float(r.get("L_r_prior", 0.0)) for r in rec]
    l_sc = [float(r.get("L_single", 0.0)) for r in rec]
    l_sc_conn = [float(r.get("L_single_conn", 0.0)) for r in rec]
    l_sc_core = [float(r.get("L_single_core", 0.0)) for r in rec]

    img_d = [float(r.get("img_delta", 0.0)) for r in rec]
    d_joint_xy = [float(r.get("d_joint_xy", 0.0)) for r in rec]
    d_translate = [float(r.get("d_translate", 0.0)) for r in rec]

    # grad decomposition norms (from L0/L1/L2 override logs)
    gL0 = np.asarray([float(r.get("g_norm_L0", 0.0)) for r in rec], dtype=np.float32)
    gL1 = np.asarray([float(r.get("g_norm_L1", 0.0)) for r in rec], dtype=np.float32)
    gL2 = np.asarray([float(r.get("g_norm_L2", 0.0)) for r in rec], dtype=np.float32)
    gRes = np.asarray([float(r.get("g_norm_res", 0.0)) for r in rec], dtype=np.float32)
    denom = gL0 + gL1 + gL2 + gRes
    denom = np.where(denom > 1e-12, denom, 1.0)
    pL0 = gL0 / denom
    pL1 = gL1 / denom
    pL2 = gL2 / denom
    pRes = gRes / denom

    fig, axes = plt.subplots(3, 1, figsize=(10, 9.2), dpi=140, sharex=True)

    axes[0].plot(xs, loss_total, label="total")
    axes[0].plot(xs, l_sem, label="L_sem")
    axes[0].plot(xs, l_rp,  label="L_r_prior")
    axes[0].plot(xs, l_sc, label="L_single(total)")
    if any(abs(v) > 1e-12 for v in l_sc_conn):
        axes[0].plot(xs, l_sc_conn, label="L_single_conn")
    if any(abs(v) > 1e-12 for v in l_sc_core):
        axes[0].plot(xs, l_sc_core, label="L_single_core")
    axes[0].set_ylabel("loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="best")
    axes[0].set_title(f"Loss curves ({title_range})  end it={it_end}")

    axes[1].plot(xs, img_d,       label="imgΔ = mean|sem_alpha_t - sem_alpha_{t-1}|")
    axes[1].plot(xs, d_joint_xy,  label="Δjoint_xy (mean |Δ|)")
    axes[1].plot(xs, d_translate, label="Δtranslate (mean |Δ|)")
    axes[1].set_xlabel("iter")
    axes[1].set_ylabel("mean |Δ|")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="best")

    # L0/L1/L2/res grad ratio (most direct view of which layer is active)
    axes[2].stackplot(xs, pL0, pL1, pL2, pRes, labels=["L0", "L1", "L2", "res"], alpha=0.85)
    axes[2].set_xlabel("iter")
    axes[2].set_ylabel("grad ratio")
    axes[2].set_ylim(0.0, 1.0)
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(loc="upper left", ncol=4)

    out_path = os.path.join(loss_dir, f"loss_curve_{it_end:04d}.png")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# ---------------- morphology ----------------
# Default: use differentiable "soft close" to avoid blocky corners introduced by hard maxpool close.
# These globals are overridden by CLI in main().
_USE_SOFT_CLOSE = True
_SOFT_CLOSE_TAU = 0.04
# optional constrained bag (word-level envelope) config
_WORD_BAG_MODE = "legacy_close"  # legacy_close | constrained_sdf
_WORD_BAG_OUT_RADIUS = 0
_WORD_BAG_SMOOTH_SIGMA = 1.8
_WORD_BAG_SMOOTH_THR = 0.42
_WORD_BAG_ANCHOR_RADIUS = 1
_WORD_BAG_RECON_ITERS = 3
_WORD_BAG_POST_CLOSE_RADIUS = 1
_WORD_BAG_FILL_RECON_RADIUS = 0
import math
import torch
import torch.nn.functional as F

def soft_pool_max_lse(x, radius:int, tau:float, bias_correct:bool=True):
    r = int(radius)
    if r <= 0:
        return x
    k = 2*r + 1
    if tau <= 0:
        return F.max_pool2d(x, kernel_size=k, stride=1, padding=r)

    B,C,H,W = x.shape
    patches = F.unfold(x, kernel_size=k, padding=r).view(B, C, k*k, H*W)
    y = tau * torch.logsumexp(patches / tau, dim=2)  # (B,C,HW)

    if bias_correct:
        y = y - tau * math.log(k*k)  # 关键：去掉 τ log n 偏置

    return y.view(B,C,H,W)

def soft_erode_lse(x, r, tau):
    return -soft_pool_max_lse(-x, r, tau, bias_correct=True)

def soft_dilate_lse(x, r, tau):
    return soft_pool_max_lse(x, r, tau, bias_correct=True)

def soft_close_lse(x, r, tau):
    return soft_erode_lse(soft_dilate_lse(x, r, tau), r, tau)

def _soft_pool_max(x: torch.Tensor, radius: int, tau: float) -> torch.Tensor:
    """
    Differentiable approximation of max-pooling using LogSumExp:
      max(x) ≈ tau * logsumexp(x/tau)
    x: (B,C,H,W)
    """
    r = int(radius)
    if r <= 0:
        return x
    if float(tau) <= 0.0:
        # fall back to hard maxpool
        k = 2 * r + 1
        return F.max_pool2d(x, kernel_size=k, stride=1, padding=r)

    k = 2 * r + 1
    B, C, H, W = x.shape
    # (B, C*k*k, H*W)
    patches = F.unfold(x, kernel_size=k, padding=r)
    patches = patches.view(B, C, k * k, H * W)
    y = float(tau) * torch.logsumexp(patches / float(tau), dim=2)  # (B,C,HW)
    return y.view(B, C, H, W)

def _soft_dilate(x: torch.Tensor, radius: int, tau: float) -> torch.Tensor:
    return _soft_pool_max(x, int(radius), float(tau))

def _soft_erode(x: torch.Tensor, radius: int, tau: float) -> torch.Tensor:
    # min(x) = -max(-x)
    return -_soft_pool_max(-x, int(radius), float(tau))

def soft_close(alpha_11HW: torch.Tensor, close_radius: int, tau: float = 0.04) -> torch.Tensor:
    """
    Soft morphological close: dilate then erode (both soft).
    """
    r = int(close_radius)
    if r <= 0:
        return alpha_11HW
    dil = _soft_dilate(alpha_11HW, r, float(tau))
    ero = _soft_erode(dil, r, float(tau))
    return ero

def _dilate(x: torch.Tensor, radius: int) -> torch.Tensor:
    if int(radius) <= 0:
        return x
    k = int(radius) * 2 + 1
    return F.max_pool2d(x, kernel_size=k, stride=1, padding=int(radius))

def _erode(x: torch.Tensor, radius: int) -> torch.Tensor:
    if int(radius) <= 0:
        return x
    k = int(radius) * 2 + 1
    return -F.max_pool2d(-x, kernel_size=k, stride=1, padding=int(radius))


def _gaussian_blur_11HW(x_11HW: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian blur on (1,1,H,W)."""
    sig = float(sigma)
    if sig <= 0.0:
        return x_11HW
    r = int(max(1, math.ceil(3.0 * sig)))
    t = torch.arange(-r, r + 1, device=x_11HW.device, dtype=x_11HW.dtype)
    g = torch.exp(-0.5 * (t / sig) * (t / sig))
    g = g / (g.sum() + 1e-8)
    kx = g.view(1, 1, 1, -1)
    ky = g.view(1, 1, -1, 1)
    y = F.conv2d(x_11HW, kx, padding=(0, r))
    y = F.conv2d(y, ky, padding=(r, 0))
    return y


def _collect_letter_anchor_centers_edge_res(
    perP: List[torch.Tensor],
    perS: List[torch.Tensor],
    *,
    src_center0: torch.Tensor,
    sN0: float,
    dst_center0: torch.Tensor,
    sR: float,
) -> torch.Tensor:
    """
    Build anchor centers in edge_res coords from per-letter geometry.
    Anchors: stroke endpoints + x/y extrema + top curvature points.
    """
    centers = []
    for Pk, Sk in zip(perP, perS):
        if Pk is None or Pk.numel() == 0:
            continue
        Pn = apply_canvas_normalize(Pk, src_center0, float(sN0), dst_center0) * float(sR)
        if Pn.ndim != 2 or int(Pn.shape[0]) <= 0:
            continue
        Nj = int(Pn.shape[0])
        idx_set = set()

        # global extrema per letter (preserve pull-out possibilities)
        try:
            idx_set.add(int(torch.argmin(Pn[:, 0]).item()))
            idx_set.add(int(torch.argmax(Pn[:, 0]).item()))
            idx_set.add(int(torch.argmin(Pn[:, 1]).item()))
            idx_set.add(int(torch.argmax(Pn[:, 1]).item()))
        except Exception:
            pass

        # stroke endpoints + high-turn points
        if isinstance(Sk, torch.Tensor) and Sk.numel() > 0:
            for se in Sk.detach().cpu().tolist():
                s = int(se[0]); e = int(se[1])
                s = max(0, min(Nj - 1, s))
                e = max(0, min(Nj, e))
                if e - s >= 1:
                    idx_set.add(s)
                    idx_set.add(e - 1)
                if e - s >= 4:
                    Ps = Pn[s:e]
                    v0 = Ps[1:-1] - Ps[:-2]
                    v1 = Ps[2:] - Ps[1:-1]
                    n0 = torch.sqrt((v0 * v0).sum(dim=-1) + 1e-8)
                    n1 = torch.sqrt((v1 * v1).sum(dim=-1) + 1e-8)
                    cosv = ((v0 * v1).sum(dim=-1) / (n0 * n1 + 1e-8)).clamp(-1.0, 1.0)
                    turn = 1.0 - cosv
                    kk = int(min(2, int(turn.numel())))
                    if kk > 0:
                        tidx = torch.topk(turn, k=kk, largest=True).indices + int(s + 1)
                        for ti in tidx.detach().cpu().tolist():
                            ii = int(ti)
                            if 0 <= ii < Nj:
                                idx_set.add(ii)

        for ii in sorted(idx_set):
            if 0 <= ii < Nj:
                centers.append(Pn[ii])

    if len(centers) == 0:
        dev = perP[0].device if (isinstance(perP, list) and len(perP) > 0 and isinstance(perP[0], torch.Tensor)) else torch.device('cpu')
        return torch.zeros((0, 2), device=dev, dtype=torch.float32)
    return torch.stack(centers, dim=0).to(dtype=torch.float32)


def _build_constrained_bag_alpha(
    *,
    a_base: torch.Tensor,      # (1,1,RR,RR)
    perP: List[torch.Tensor],
    perS: List[torch.Tensor],
    src_center0: torch.Tensor,
    sN0: float,
    dst_center0: torch.Tensor,
    sR: float,
    edge_res: int,
    out_radius: int,
    smooth_sigma: float,
    smooth_thr: float,
    anchor_radius: int,
    recon_iters: int,
    post_close_radius: int,
    fill_recon_radius: int,
) -> torch.Tensor:
    """
    Constrained envelope-like bag:
      O = dilate(base, out_radius)
      S = gaussian(base, sigma) threshold-like soft base
      A = anchor disks (from letter extrema/endpoints/high-curvature)
      B = constrained propagation under O
      out = close(B) + optional fill
    """
    # outer admissible envelope (soft)
    O = _dilate(a_base, int(max(0, out_radius))).clamp(0.0, 1.0)

    # smooth base (soft threshold via steep sigmoid)
    S_blur = _gaussian_blur_11HW(a_base.clamp(0.0, 1.0), float(max(0.0, smooth_sigma)))
    S = torch.sigmoid((S_blur - float(smooth_thr)) * 12.0)

    # anchor disks from geometry
    C = _collect_letter_anchor_centers_edge_res(
        perP,
        perS,
        src_center0=src_center0,
        sN0=float(sN0),
        dst_center0=dst_center0,
        sR=float(sR),
    )
    if C.numel() > 0:
        rr = torch.full((int(C.shape[0]),), float(max(0, int(anchor_radius))), device=C.device, dtype=C.dtype)
        A = R.soft_union_disks_alpha(
            C,
            rr,
            H=int(edge_res),
            W=int(edge_res),
            sigma=0.65,
            chunk=256,
        ).clamp(0.0, 1.0)
    else:
        A = torch.zeros_like(a_base)

    # marker prefers smooth bag + anchors + original support
    cur = torch.maximum(torch.maximum(S, A), a_base.clamp(0.0, 1.0))
    cur = torch.minimum(cur, O)

    # constrained propagation (limited iterations to avoid flooding entire envelope)
    n_it = int(max(0, recon_iters))
    for _ in range(n_it):
        nxt = torch.minimum(_dilate(cur, 1), O)
        if float((nxt - cur).abs().max().detach().item()) < 1e-4:
            cur = nxt
            break
        cur = nxt

    out = cur.clamp(0.0, 1.0)
    if int(post_close_radius) > 0:
        out = morph_close_border_safe(out, int(post_close_radius), border_keep_px=int(post_close_radius) + 1)
    if int(fill_recon_radius) > 0:
        out = soft_fill_holes_reconstruct(out, recon_radius=int(fill_recon_radius))
    return out.clamp(0.0, 1.0)


def _collect_letter_anchor_centers_edge_res_from_edge(
    perP_edge: List[torch.Tensor],
    perS: List[torch.Tensor],
) -> torch.Tensor:
    """Build constrained-bag anchors directly from edge_res-space skeletons."""
    centers = []
    for Pn, Sk in zip(perP_edge, perS):
        if Pn is None or Pn.numel() == 0:
            continue
        Pn = Pn.detach().to(dtype=torch.float32)
        if Pn.ndim != 2 or int(Pn.shape[0]) <= 0:
            continue
        Nj = int(Pn.shape[0])
        idx_set = set()

        try:
            idx_set.add(int(torch.argmin(Pn[:, 0]).item()))
            idx_set.add(int(torch.argmax(Pn[:, 0]).item()))
            idx_set.add(int(torch.argmin(Pn[:, 1]).item()))
            idx_set.add(int(torch.argmax(Pn[:, 1]).item()))
        except Exception:
            pass

        if isinstance(Sk, torch.Tensor) and Sk.numel() > 0:
            for se in Sk.detach().cpu().tolist():
                s = int(se[0]); e = int(se[1])
                s = max(0, min(Nj - 1, s))
                e = max(0, min(Nj, e))
                if e - s >= 1:
                    idx_set.add(s)
                    idx_set.add(e - 1)
                if e - s >= 4:
                    Ps = Pn[s:e]
                    v0 = Ps[1:-1] - Ps[:-2]
                    v1 = Ps[2:] - Ps[1:-1]
                    n0 = torch.sqrt((v0 * v0).sum(dim=-1) + 1e-8)
                    n1 = torch.sqrt((v1 * v1).sum(dim=-1) + 1e-8)
                    cosv = ((v0 * v1).sum(dim=-1) / (n0 * n1 + 1e-8)).clamp(-1.0, 1.0)
                    turn = 1.0 - cosv
                    kk = int(min(2, int(turn.numel())))
                    if kk > 0:
                        tidx = torch.topk(turn, k=kk, largest=True).indices + int(s + 1)
                        for ti in tidx.detach().cpu().tolist():
                            ii = int(ti)
                            if 0 <= ii < Nj:
                                idx_set.add(ii)

        for ii in sorted(idx_set):
            if 0 <= ii < Nj:
                centers.append(Pn[ii])

    if len(centers) == 0:
        dev = perP_edge[0].device if (isinstance(perP_edge, list) and len(perP_edge) > 0 and isinstance(perP_edge[0], torch.Tensor)) else torch.device('cpu')
        return torch.zeros((0, 2), device=dev, dtype=torch.float32)
    return torch.stack(centers, dim=0).to(dtype=torch.float32)


def _build_constrained_bag_alpha_edge(
    *,
    a_base: torch.Tensor,
    perP_edge: List[torch.Tensor],
    perS: List[torch.Tensor],
    edge_res: int,
    out_radius: int,
    smooth_sigma: float,
    smooth_thr: float,
    anchor_radius: int,
    recon_iters: int,
    post_close_radius: int,
    fill_recon_radius: int,
) -> torch.Tensor:
    """Edge-res variant of constrained_sdf used by post-tidy rebuild."""
    O = _dilate(a_base, int(max(0, out_radius))).clamp(0.0, 1.0)
    S_blur = _gaussian_blur_11HW(a_base.clamp(0.0, 1.0), float(max(0.0, smooth_sigma)))
    S = torch.sigmoid((S_blur - float(smooth_thr)) * 12.0)

    C = _collect_letter_anchor_centers_edge_res_from_edge(perP_edge, perS)
    if C.numel() > 0 and (R is not None) and hasattr(R, "soft_union_disks_alpha"):
        rr = torch.full((int(C.shape[0]),), float(max(0, int(anchor_radius))), device=C.device, dtype=C.dtype)
        A = R.soft_union_disks_alpha(
            C,
            rr,
            H=int(edge_res),
            W=int(edge_res),
            sigma=0.65,
            chunk=256,
        ).clamp(0.0, 1.0)
    else:
        A = torch.zeros_like(a_base)

    cur = torch.maximum(torch.maximum(S, A), a_base.clamp(0.0, 1.0))
    cur = torch.minimum(cur, O)

    n_it = int(max(0, recon_iters))
    for _ in range(n_it):
        nxt = torch.minimum(_dilate(cur, 1), O)
        if float((nxt - cur).abs().max().detach().item()) < 1e-4:
            cur = nxt
            break
        cur = nxt

    out = cur.clamp(0.0, 1.0)
    if int(post_close_radius) > 0:
        out = morph_close_border_safe(out, int(post_close_radius), border_keep_px=int(post_close_radius) + 1)
    if int(fill_recon_radius) > 0:
        out = soft_fill_holes_reconstruct(out, recon_radius=int(fill_recon_radius))
    return out.clamp(0.0, 1.0)


def _apply_word_bag_to_word_alpha_edge_res(
    *,
    a_word: torch.Tensor,
    perP_edge: List[torch.Tensor],
    perS: List[torch.Tensor],
    edge_res: int,
    word_close_radius: int,
    word_close_border_keep_px: int,
    word_bag_mode: Optional[str] = None,
    word_bag_out_radius: Optional[int] = None,
    word_bag_smooth_sigma: Optional[float] = None,
    word_bag_smooth_thr: Optional[float] = None,
    word_bag_anchor_radius: Optional[int] = None,
    word_bag_recon_iters: Optional[int] = None,
    word_bag_post_close_radius: Optional[int] = None,
    word_bag_fill_recon_radius: Optional[int] = None,
) -> Tuple[torch.Tensor, Dict[str, object]]:
    global _WORD_BAG_MODE, _WORD_BAG_OUT_RADIUS, _WORD_BAG_SMOOTH_SIGMA, _WORD_BAG_SMOOTH_THR
    global _WORD_BAG_ANCHOR_RADIUS, _WORD_BAG_RECON_ITERS, _WORD_BAG_POST_CLOSE_RADIUS, _WORD_BAG_FILL_RECON_RADIUS
    bag_mode = str(_WORD_BAG_MODE if word_bag_mode is None else word_bag_mode).lower().strip()
    bag_out_r = int(_WORD_BAG_OUT_RADIUS if word_bag_out_radius is None else word_bag_out_radius)
    bag_sigma = float(_WORD_BAG_SMOOTH_SIGMA if word_bag_smooth_sigma is None else word_bag_smooth_sigma)
    bag_thr = float(_WORD_BAG_SMOOTH_THR if word_bag_smooth_thr is None else word_bag_smooth_thr)
    bag_anchor_r = int(_WORD_BAG_ANCHOR_RADIUS if word_bag_anchor_radius is None else word_bag_anchor_radius)
    bag_recon_iters = int(_WORD_BAG_RECON_ITERS if word_bag_recon_iters is None else word_bag_recon_iters)
    bag_post_close_r = int(_WORD_BAG_POST_CLOSE_RADIUS if word_bag_post_close_radius is None else word_bag_post_close_radius)
    bag_fill_r = int(_WORD_BAG_FILL_RECON_RADIUS if word_bag_fill_recon_radius is None else word_bag_fill_recon_radius)

    if bag_mode == "constrained_sdf":
        out_r = int(bag_out_r) if int(bag_out_r) > 0 else int(word_close_radius)
        a_word = _build_constrained_bag_alpha_edge(
            a_base=a_word,
            perP_edge=perP_edge,
            perS=perS,
            edge_res=int(edge_res),
            out_radius=int(max(0, out_r)),
            smooth_sigma=float(max(0.0, bag_sigma)),
            smooth_thr=float(bag_thr),
            anchor_radius=int(max(0, bag_anchor_r)),
            recon_iters=int(max(0, bag_recon_iters)),
            post_close_radius=int(max(0, bag_post_close_r)),
            fill_recon_radius=int(max(0, bag_fill_r)),
        )
    else:
        if int(word_close_radius) > 0:
            a_word = morph_close_border_safe(
                a_word,
                int(word_close_radius),
                border_keep_px=int(word_close_border_keep_px),
            )
        out_r = int(word_close_radius)

    return a_word.clamp(0.0, 1.0), {
        "word_bag_mode": str(bag_mode),
        "word_bag_out_radius": int(out_r),
    }


def morph_close(alpha_11HW: torch.Tensor, close_radius: int) -> torch.Tensor:
    if int(close_radius) <= 0:
        return alpha_11HW
    # Use soft_close by default (avoids hard blocky corners).
    # Can be disabled via CLI: --hard_close
    if bool(_USE_SOFT_CLOSE):
        return soft_close_lse(alpha_11HW, int(close_radius), tau=float(_SOFT_CLOSE_TAU))
    else:
        k = int(close_radius) * 2 + 1
        dil = F.max_pool2d(alpha_11HW, kernel_size=k, stride=1, padding=int(close_radius))
        ero = -F.max_pool2d(-dil, kernel_size=k, stride=1, padding=int(close_radius))
        return ero

def make_border_band_mask_like(x_11HW: torch.Tensor, band_px: int) -> torch.Tensor:
    """
    返回 border band mask: (1,1,H,W) in {0,1}
    band_px=0 -> 全 0
    """
    if int(band_px) <= 0:
        return torch.zeros_like(x_11HW)

    H = int(x_11HW.shape[-2])
    W = int(x_11HW.shape[-1])
    edges = torch.zeros_like(x_11HW)
    edges[:, :, 0, :] = 1
    edges[:, :, -1, :] = 1
    edges[:, :, :, 0] = 1
    edges[:, :, :, -1] = 1
    band = _dilate(edges, int(band_px))
    return (band > 0.5).to(x_11HW.dtype)

def morph_close_border_safe(alpha_11HW: torch.Tensor, close_radius: int, *, border_keep_px: Optional[int] = None) -> torch.Tensor:
    """
    对 alpha 做 close，但边界带宽 border_keep_px 内保持原值（不被 close 改动）。
    这样可以保证“边界一定不会被 morph-close 连上”。
    """
    r = int(close_radius)
    if r <= 0:
        return alpha_11HW
    if border_keep_px is None:
        border_keep_px = r + 1
    band = make_border_band_mask_like(alpha_11HW, int(border_keep_px))
    closed = morph_close(alpha_11HW, r)
    # 边界带保持原 alpha
    return torch.where(band > 0.5, alpha_11HW, closed)

def soft_fill_holes_reconstruct(alpha_11HW: torch.Tensor, recon_radius: int = 2) -> torch.Tensor:
    """可微近似填洞（形态学重建），用背景连通域。"""
    if int(recon_radius) <= 0:
        return alpha_11HW.clamp(0.0, 1.0)

    a = alpha_11HW.clamp(0.0, 1.0)
    bg = (1.0 - a).clamp(0.0, 1.0)

    seed = torch.zeros_like(bg)
    seed[:, :, 0, :] = bg[:, :, 0, :]
    seed[:, :, -1, :] = bg[:, :, -1, :]
    seed[:, :, :, 0] = bg[:, :, :, 0]
    seed[:, :, :, -1] = bg[:, :, :, -1]

    r = int(recon_radius)
    k = 2 * r + 1
    H = int(bg.shape[-2])
    W = int(bg.shape[-1])
    iters = int(math.ceil((max(H, W) + 1) / float(max(1, r))))

    cur = seed
    for _ in range(iters):
        cur = F.max_pool2d(cur, kernel_size=k, stride=1, padding=r)
        cur = torch.minimum(cur, bg)

    bg_connected = cur
    filled = (1.0 - bg_connected).clamp(0.0, 1.0)
    return filled

def edge_band_from_alpha(alpha_11HW: torch.Tensor, edge_px: int) -> torch.Tensor:
    a = alpha_11HW.clamp(0.0, 1.0)
    d = _dilate(a, int(edge_px))
    e = _erode(a, int(edge_px))
    return (d - e).clamp(0.0, 1.0)

def outer_edge_from_alpha(alpha_11HW: torch.Tensor, edge_px: int) -> torch.Tensor:
    a = alpha_11HW.clamp(0.0, 1.0)
    d = _dilate(a, int(edge_px))
    return (d - a).clamp(0.0, 1.0)

def downsample_max(x_11HW: torch.Tensor, out_hw: int) -> torch.Tensor:
    return F.adaptive_max_pool2d(x_11HW, (int(out_hw), int(out_hw)))

def downsample_avg(x_11HW: torch.Tensor, out_hw: int) -> torch.Tensor:
    return F.adaptive_avg_pool2d(x_11HW, (int(out_hw), int(out_hw)))


# ---------------- fixed norm ----------------
@torch.no_grad()
def compute_canvas_fixed_norm_from_points(points_xy: torch.Tensor, W: int, H: int, margin: float):
    device = points_xy.device
    if points_xy.numel() == 0:
        c = torch.tensor([(W - 1) * 0.5, (H - 1) * 0.5], device=device, dtype=torch.float32)
        return c, 1.0, c.clone()

    mn = points_xy.amin(dim=0)
    mx = points_xy.amax(dim=0)
    size = (mx - mn).clamp(min=1e-6)
    src_center = 0.5 * (mn + mx)
    dst_center = torch.tensor([(W - 1) * 0.5, (H - 1) * 0.5], device=device, dtype=torch.float32)

    avail_w = max(1.0, float(W) - 2.0 * float(margin))
    avail_h = max(1.0, float(H) - 2.0 * float(margin))
    s = float(min(avail_w / float(size[0].item()), avail_h / float(size[1].item())))

    return src_center.detach(), float(s), dst_center.detach()

def apply_canvas_normalize(points_xy: torch.Tensor, src_center: torch.Tensor, s: float, dst_center: torch.Tensor):
    return (points_xy - src_center) * float(s) + dst_center

@torch.no_grad()


def apply_canvas_denormalize(xy_norm: torch.Tensor,
                             src_center: torch.Tensor,
                             sN: float,
                             dst_center: torch.Tensor) -> torch.Tensor:
    """Inverse of apply_canvas_normalize.

    apply_canvas_normalize: (xy_canvas - src_center)*sN + dst_center
    => xy_canvas = (xy_norm - dst_center)/sN + src_center
    """
    return (xy_norm - dst_center) / float(sN) + src_center

def canvas_xy_to_glyph_xy_local(xy_canvas: torch.Tensor, *, bbox, s_box: float, W: int, H: int, flip_y: bool = True) -> torch.Tensor:
    """Inverse of glyph_xy_to_canvas_xy (local, before fixed_norm)."""
    if not torch.is_tensor(bbox):
        bbox_t = torch.tensor(bbox, dtype=xy_canvas.dtype, device=xy_canvas.device)
    else:
        bbox_t = bbox.to(device=xy_canvas.device, dtype=xy_canvas.dtype)
    center = 0.5 * (bbox_t[:2] + bbox_t[2:])
    x = xy_canvas[..., 0]
    y = xy_canvas[..., 1]
    x_norm = (x / max(float(W - 1), 1.0)) * 2.0 - 1.0
    y_norm = (y / max(float(H - 1), 1.0)) * 2.0 - 1.0
    if bool(flip_y):
        y_norm = -y_norm
    xy_norm = torch.stack([x_norm, y_norm], dim=-1)
    return xy_norm * (float(s_box) * 0.5) + center

def _zero_adam_state_for_param(optimizer, param: torch.nn.Parameter) -> None:
    """Reset Adam moments for a param after hard writeback."""
    if optimizer is None:
        return
    st = optimizer.state.get(param, None)
    if not isinstance(st, dict):
        return
    for k in ("exp_avg", "exp_avg_sq", "momentum_buffer"):
        v = st.get(k, None)
        if torch.is_tensor(v):
            v.zero_()


def _topo_reset_optimizer_state_for_model(optimizer, m: object, mode: str) -> None:
    """
    mode:
      - old : reset joint_xy / joint_r_log only
      - all : reset joint_xy / joint_r_log / translate / affine-like params
      - none: do nothing
    """
    md = str(mode).lower().strip()
    if md == "none":
        return
    if optimizer is None:
        return

    # always considered in old/all
    for n in ("joint_xy", "joint_r_log"):
        p = getattr(m, n, None)
        if isinstance(p, torch.nn.Parameter):
            _zero_adam_state_for_param(optimizer, p)

    if md != "all":
        return

    # extra states for all
    for n in ("translate", "theta", "log_scale", "log_scale_xy", "A"):
        p = getattr(m, n, None)
        if isinstance(p, torch.nn.Parameter):
            _zero_adam_state_for_param(optimizer, p)

@torch.no_grad()
def _topo_writeback_joint_xy_(
    models: List[object],
    perP_after_edge_res: List[torch.Tensor],
    *,
    fixed_norm: Tuple[torch.Tensor, float, torch.Tensor],
    W: int,
    H: int,
    edge_res: int,
    optimizer=None,
    canvas_keep_px: float = 0.0,
    optimizer_reset_mode: str = "old",
) -> None:
    """Write back topo points (edge_res space) into model.joint_xy.

    Guard is applied in the same normalized canvas space used by rendering
    (after fixed_norm, before edge_res scaling), so it will not shrink the word
    due to raw pre-normalization coordinates.
    """
    if not models:
        return
    if len(perP_after_edge_res) != len(models):
        raise ValueError(f"perP_after_edge_res length {len(perP_after_edge_res)} != num models {len(models)}")

    src_center, sN, dst_center = fixed_norm
    src_center = src_center.detach().cpu().float().view(1, 2)
    dst_center = dst_center.detach().cpu().float().view(1, 2)
    sN = float(sN)

    sR = float(edge_res) / float(W)
    keep = float(max(0.0, canvas_keep_px))

    # 1) edge_res space -> normalized canvas space (the visible coordinate system)
    P_norm_list: List[torch.Tensor] = []
    for k in range(len(models)):
        P_edge = perP_after_edge_res[k].detach().cpu().float()
        if P_edge.numel() == 0:
            P_norm_list.append(P_edge.reshape(-1, 2))
            continue
        P_norm = P_edge / max(1e-8, sR)
        P_norm_list.append(P_norm)

    # 2) word-global guard in normalized canvas space
    if keep > 0.0:
        non_empty = [p for p in P_norm_list if isinstance(p, torch.Tensor) and p.numel() > 0]
        if len(non_empty) > 0:
            allP = torch.cat(non_empty, dim=0)

            x_lo = float(keep)
            y_lo = float(keep)
            x_hi = float(max(x_lo, (float(W) - 1.0) - keep))
            y_hi = float(max(y_lo, (float(H) - 1.0) - keep))
            avail_w = max(1e-6, x_hi - x_lo)
            avail_h = max(1e-6, y_hi - y_lo)

            minxy = allP.amin(dim=0)
            maxxy = allP.amax(dim=0)
            size = (maxxy - minxy).clamp_min(1e-6)
            scale_fit = float(min(1.0, avail_w / float(size[0].item()), avail_h / float(size[1].item())))

            if scale_fit < 1.0 - 1e-8:
                ctr = 0.5 * (minxy + maxxy)
                for i in range(len(P_norm_list)):
                    Pk = P_norm_list[i]
                    if not isinstance(Pk, torch.Tensor) or Pk.numel() == 0:
                        continue
                    P_norm_list[i] = (Pk - ctr) * float(scale_fit) + ctr

                non_empty = [p for p in P_norm_list if isinstance(p, torch.Tensor) and p.numel() > 0]
                allP = torch.cat(non_empty, dim=0)
                minxy = allP.amin(dim=0)
                maxxy = allP.amax(dim=0)

            minx = float(minxy[0].item())
            maxx = float(maxxy[0].item())
            miny = float(minxy[1].item())
            maxy = float(maxxy[1].item())

            dx = 0.0
            dy = 0.0
            if minx < x_lo:
                dx += (x_lo - minx)
            if maxx > x_hi:
                dx += (x_hi - maxx)
            if miny < y_lo:
                dy += (y_lo - miny)
            if maxy > y_hi:
                dy += (y_hi - maxy)

            if abs(dx) > 1e-12 or abs(dy) > 1e-12:
                for i in range(len(P_norm_list)):
                    Pk = P_norm_list[i]
                    if not isinstance(Pk, torch.Tensor) or Pk.numel() == 0:
                        continue
                    Pk = Pk.clone()
                    Pk[:, 0].add_(float(dx))
                    Pk[:, 1].add_(float(dy))
                    P_norm_list[i] = Pk

            n_oob = 0
            for i in range(len(P_norm_list)):
                Pk = P_norm_list[i]
                if not isinstance(Pk, torch.Tensor) or Pk.numel() == 0:
                    continue
                oob = ((Pk[:, 0] < x_lo) | (Pk[:, 0] > x_hi) | (Pk[:, 1] < y_lo) | (Pk[:, 1] > y_hi))
                n_oob += int(oob.sum().item())
                if int(oob.sum().item()) > 0:
                    Pk = Pk.clone()
                    Pk[:, 0].clamp_(min=x_lo, max=x_hi)
                    Pk[:, 1].clamp_(min=y_lo, max=y_hi)
                    P_norm_list[i] = Pk

            if scale_fit < 1.0 - 1e-8 or abs(dx) > 1e-8 or abs(dy) > 1e-8 or n_oob > 0:
                print(
                    f"[topo_canvas_guard] keep={keep:.2f} scale={scale_fit:.4f} "
                    f"shift=({dx:.3f},{dy:.3f}) residual_oob={n_oob}"
                )

    # 3) normalized canvas -> raw canvas -> glyph-joint writeback
    for k, m in enumerate(models):
        P_norm = P_norm_list[k]
        if not isinstance(P_norm, torch.Tensor) or P_norm.numel() == 0:
            continue

        P_canvas = apply_canvas_denormalize(
            P_norm,
            src_center=src_center,
            sN=sN,
            dst_center=dst_center,
        )

        bbox = getattr(m, "bbox", None)
        if bbox is None:
            raise AttributeError("model missing bbox (needed for topo writeback)")
        s_box = float(getattr(m, "s_box", 0.0))
        if s_box <= 0:
            raise ValueError("model.s_box must be >0 for topo writeback")
        flip_y = bool(getattr(m, "flip_y", True))

        P_glyph_aff = canvas_xy_to_glyph_xy_local(
            P_canvas, bbox=bbox, s_box=s_box, W=int(W), H=int(H), flip_y=flip_y
        )

        if not hasattr(m, "joint_xy"):
            raise AttributeError("model missing joint_xy (needed for topo writeback)")

        P_joint = _apply_inv_affine_like_model(
            m,
            P_glyph_aff.to(device=m.joint_xy.device, dtype=torch.float32),
        ).detach().cpu()

        if tuple(m.joint_xy.shape) != tuple(P_joint.shape):
            raise ValueError(
                f"joint_xy shape {tuple(m.joint_xy.shape)} != topo P shape {tuple(P_joint.shape)} "
                "(topo should not change joint count)"
            )

        m.joint_xy.data.copy_(P_joint.to(dtype=m.joint_xy.dtype, device=m.joint_xy.device))
        enforce_weld_joint_xy_(m)
        _topo_reset_optimizer_state_for_model(optimizer, m, str(optimizer_reset_mode))


@torch.no_grad()
def _topo_writeback_joint_rlog_(
    models,
    perR_after_edge_res,
    *,
    fixed_norm,
    W: int,
    edge_res: int,
    optimizer=None,
    rlog_min: float = 0.0,
    rlog_max: float = 0.0,
    H: int = None,
    canvas_keep_px: float = 0.0,
    clip_to_canvas: bool = False,
    optimizer_reset_mode: str = "old",
):
    """
    Write back topo radii (edge_res coords) -> model.joint_r_log.
    Clip (optional) is evaluated in normalized canvas space (same as rendering).
    """
    if not models:
        return
    if len(perR_after_edge_res) != len(models):
        raise ValueError(f"perR_after_edge_res length {len(perR_after_edge_res)} != num models {len(models)}")

    if H is None:
        H = int(W)

    src_center, sN, dst_center = fixed_norm
    sN = float(sN)
    sR = float(edge_res) / float(W)
    keep = float(max(0.0, canvas_keep_px))
    src_center_t = src_center.detach().to(dtype=torch.float32).view(1, 2)
    dst_center_t = dst_center.detach().to(dtype=torch.float32).view(1, 2)

    for k, m in enumerate(models):
        if not hasattr(m, "joint_r_log"):
            continue

        R_edge_tgt = perR_after_edge_res[k].to(device=m.joint_r_log.device, dtype=torch.float32).view(-1)
        if R_edge_tgt.numel() == 0:
            continue
        R_edge_tgt = R_edge_tgt.clamp_min(0.0)

        if bool(clip_to_canvas):
            try:
                P_c_now = m.joints_canvas(W=int(W), H=int(H)).detach().to(device=m.joint_r_log.device, dtype=torch.float32)
            except Exception:
                P_c_now, _ = _joints_canvas_and_radii(
                    m,
                    W=int(W),
                    H=int(H),
                    rlog_min=float(rlog_min),
                    rlog_max=float(rlog_max),
                )
                P_c_now = P_c_now.detach().to(device=m.joint_r_log.device, dtype=torch.float32)

            if isinstance(P_c_now, torch.Tensor) and P_c_now.ndim == 2 and P_c_now.numel() > 0:
                Pn_now = apply_canvas_normalize(
                    P_c_now,
                    src_center_t.to(P_c_now.device),
                    float(sN),
                    dst_center_t.to(P_c_now.device),
                )
                x_lo = float(keep)
                y_lo = float(keep)
                x_hi = float(max(x_lo, (float(W) - 1.0) - keep))
                y_hi = float(max(y_lo, (float(H) - 1.0) - keep))

                max_r_norm = torch.minimum(
                    torch.minimum(Pn_now[:, 0] - x_lo, x_hi - Pn_now[:, 0]),
                    torch.minimum(Pn_now[:, 1] - y_lo, y_hi - Pn_now[:, 1]),
                ).clamp_min(0.0)
                max_r_edge = max_r_norm * float(sR)

                n = min(int(R_edge_tgt.numel()), int(max_r_edge.numel()))
                if n > 0:
                    r_before = R_edge_tgt[:n].clone()
                    R_edge_tgt[:n] = torch.minimum(R_edge_tgt[:n], max_r_edge[:n])
                    n_clip = int((R_edge_tgt[:n] < (r_before - 1e-6)).sum().item())
                    if n_clip > 0:
                        print(f"[topo_radius_guard] glyph={k} keep={keep:.2f} clipped_r={n_clip}/{n}")

        old_rlog = m.joint_r_log.data.detach().clone()
        try:
            m.joint_r_log.data.zero_()

            _, R_c_unit = _joints_canvas_and_radii(
                m, W=int(W), H=int(H),
                rlog_min=float(rlog_min), rlog_max=float(rlog_max),
            )
            R_c_unit = R_c_unit.to(dtype=torch.float32).view(-1)

            R_edge_unit = R_c_unit * (sN * sR)
            denom = torch.clamp(R_edge_unit, min=1e-8)
            exp_rlog = torch.clamp(R_edge_tgt / denom, min=1e-6)
            rlog = torch.log(exp_rlog)

            if not ((abs(float(rlog_min)) < 1e-12) and (abs(float(rlog_max)) < 1e-12)):
                rlog = torch.clamp(rlog, min=float(rlog_min), max=float(rlog_max))

            m.joint_r_log.data.copy_(rlog.to(dtype=m.joint_r_log.dtype))

        finally:
            if m.joint_r_log.data.numel() != R_edge_tgt.numel():
                m.joint_r_log.data.copy_(old_rlog)

        _topo_reset_optimizer_state_for_model(optimizer, m, str(optimizer_reset_mode))


def _maybe_dump_maskpart_panel(
    models: List[object],
    *,
    tidy_dir: str,
    tag: str,
    W: int,
    edge_res: int,
    fixed_norm: Tuple[torch.Tensor, float, torch.Tensor],
    rlog_min: float,
    rlog_max: float,
    cell_px: int = 192,
    return_after_points: bool = False,
    # train-aligned sem pipeline params
    samples_per_seg: int = 10,
    char_close_radius: int = 2,
    char_fill_recon_radius: int = 2,
    word_close_radius: int = 0,
    word_close_border_keep_px: int = 0,
    edge_fill_recon_radius: int = 2,
    soft_close_tau: float = 0.04,
    hard_close: bool = False,
):
    if not _HAS_MASKPART_PANEL:
        return
    if tidy_dir is None:
        return
    os.makedirs(tidy_dir, exist_ok=True)

    src_center0, sN0, dst_center0 = fixed_norm
    sN0 = float(sN0)
    sR = float(edge_res) / float(W)

    perP: List[torch.Tensor] = []
    perR: List[torch.Tensor] = []
    perS: List[torch.Tensor] = []

    for m in models:
        P_c, R_c = _joints_canvas_and_radii(
            m, W=int(W), H=int(W),
            rlog_min=float(rlog_min), rlog_max=float(rlog_max),
        )
        P_n = apply_canvas_normalize(
            P_c,
            src_center0.to(P_c.device),
            sN0,
            dst_center0.to(P_c.device),
        )
        P_e = (P_n * sR).detach().cpu().float()
        R_e = (R_c * sN0 * sR).detach().cpu().float()
        perP.append(P_e)
        perR.append(R_e)
        S = getattr(m, "joint_strokes", None)
        perS.append(torch.zeros((0, 2), dtype=torch.long) if S is None else S.detach().cpu().long())
    # weld(super-node) info (optional): prefer weld_gid_per_joint; fallback weld_pairs
    perWeldGid = []
    perWeldPairs = []
    any_gid = False
    any_pairs = False
    for m in models:
        gid = getattr(m, 'weld_gid_per_joint', None)
        if gid is None:
            perWeldGid.append(None)
        else:
            g = torch.as_tensor(gid, dtype=torch.long).detach().cpu()
            perWeldGid.append(g)
            any_gid = True
        wp = getattr(m, 'weld_pairs', None)
        if wp is None:
            perWeldPairs.append(None)
        else:
            p = torch.as_tensor(wp, dtype=torch.long).reshape(-1, 2).detach().cpu()
            perWeldPairs.append(p)
            any_pairs = True

    if not any_gid:
        perWeldGid = None
    if not any_pairs:
        perWeldPairs = None

    # panel config: strictly align with training sem pipeline
    cfg = PanelConfig(edge_res=int(edge_res), cell_px=int(cell_px))
    cfg.use_train_sem_pipeline = True
    cfg.samples_per_seg = int(samples_per_seg)
    cfg.char_close_radius = int(char_close_radius)
    cfg.char_fill_recon_radius = int(char_fill_recon_radius)
    cfg.word_close_radius = int(word_close_radius)
    cfg.word_close_border_keep_px = int(word_close_border_keep_px)
    cfg.edge_fill_recon_radius = int(edge_fill_recon_radius)
    cfg.use_soft_close = (not bool(hard_close))
    cfg.soft_close_tau = float(soft_close_tau)
    cfg.assign_use_close = True
    cfg.use_close_for_sd = True

    return dump_maskpart_sens_topo_panel(
        perP=perP, perR=perR, perS=perS,
        perWeldGid=perWeldGid, perWeldPairs=perWeldPairs,
        tidy_dir=tidy_dir, tag=tag, cfg=cfg, device='cpu',
        return_after_points=bool(return_after_points),
    )
# ---------------- "single object" connectedness regularizer ----------------
def _soft_center_of_mass_xy(a_11HW: torch.Tensor, power: float = 4.0, eps: float = 1e-6):
    a = a_11HW.clamp(0.0, 1.0)
    H, W = int(a.shape[-2]), int(a.shape[-1])
    w = (a + eps).pow(float(power))

    ys = torch.arange(H, device=a.device, dtype=torch.float32)
    xs = torch.arange(W, device=a.device, dtype=torch.float32)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")

    ww = w[0, 0]
    denom = ww.sum() + eps
    mx = (ww * xx).sum() / denom
    my = (ww * yy).sum() / denom
    return torch.stack([mx, my], dim=0)

def _build_multi_seed_from_letters(
    a_letters_list: Optional[List[torch.Tensor]],
    *,
    out_h: int,
    out_w: int,
    seed_sigma: float = 2.0,
    power: float = 4.0,
    eps: float = 1e-6,
) -> Optional[torch.Tensor]:
    """
    Build multi-seed map from per-letter masks to avoid global center squeezing.
    """
    if not isinstance(a_letters_list, list) or len(a_letters_list) <= 0:
        return None

    H = int(max(1, out_h))
    W = int(max(1, out_w))
    ys = torch.arange(H, device=a_letters_list[0].device, dtype=torch.float32)[None, None, :, None]
    xs = torch.arange(W, device=a_letters_list[0].device, dtype=torch.float32)[None, None, None, :]
    sig2 = (float(seed_sigma) ** 2) + float(eps)

    seeds: List[torch.Tensor] = []
    for a_i in a_letters_list:
        if (not isinstance(a_i, torch.Tensor)) or (a_i.numel() <= 0):
            continue
        ai = a_i.clamp(0.0, 1.0)
        if int(ai.shape[-2]) != H or int(ai.shape[-1]) != W:
            ai = F.interpolate(ai, size=(H, W), mode="bilinear", align_corners=False)
        ai = ai.clamp(0.0, 1.0)
        if float(ai.max().detach().item()) <= 1e-6:
            continue

        mu_i = _soft_center_of_mass_xy(ai, power=float(power), eps=float(eps)).detach()
        dx = xs - mu_i[0]
        dy = ys - mu_i[1]
        dist2 = dx * dx + dy * dy
        seed_i = torch.exp(-0.5 * dist2 / sig2).clamp(0.0, 1.0) * ai
        seeds.append(seed_i.clamp(0.0, 1.0))

    if len(seeds) <= 0:
        return None

    seed = seeds[0]
    for seed_i in seeds[1:]:
        seed = 1.0 - (1.0 - seed) * (1.0 - seed_i)
    return seed.clamp(0.0, 1.0)


def _soft_erode_11HW(a_11HW: torch.Tensor, radius: int) -> torch.Tensor:
    a = a_11HW.clamp(0.0, 1.0)
    r = int(max(0, radius))
    if r <= 0:
        return a
    k = 2 * r + 1
    return (-F.max_pool2d(-a, kernel_size=k, stride=1, padding=r)).clamp(0.0, 1.0)


def soft_connected_component_loss(
    a_11HW: torch.Tensor,
    *,
    seed_sigma: float = 2.0,
    dilate_radius: int = 2,
    iters: int = 0,
    power: float = 4.0,
    eps: float = 1e-6,
    seed_override: Optional[torch.Tensor] = None,
    detach_center: bool = True,
):
    a = a_11HW.clamp(0.0, 1.0)
    H, W = int(a.shape[-2]), int(a.shape[-1])

    if isinstance(seed_override, torch.Tensor) and seed_override.numel() > 0:
        seed = seed_override
        if int(seed.shape[-2]) != H or int(seed.shape[-1]) != W:
            seed = F.interpolate(seed, size=(H, W), mode="bilinear", align_corners=False)
        seed = seed.clamp(0.0, 1.0) * a
    else:
        mu = _soft_center_of_mass_xy(a, power=float(power), eps=eps)  # (x,y)
        if bool(detach_center):
            mu = mu.detach()

        xs = torch.arange(W, device=a.device, dtype=torch.float32)[None, None, None, :]
        ys = torch.arange(H, device=a.device, dtype=torch.float32)[None, None, :, None]

        dx = xs - mu[0]
        dy = ys - mu[1]
        dist2 = dx * dx + dy * dy
        sig2 = (float(seed_sigma) ** 2) + eps

        seed = torch.exp(-0.5 * dist2 / sig2).clamp(0.0, 1.0)
        seed = seed * a

    r = int(max(1, dilate_radius))
    k = 2 * r + 1
    if int(iters) <= 0:
        iters = int(math.ceil((max(H, W) + 1) / float(r)))

    cur = seed
    for _ in range(int(iters)):
        cur = F.max_pool2d(cur, kernel_size=k, stride=1, padding=r)
        cur = torch.minimum(cur, a)

    conn = cur.clamp(0.0, 1.0)
    loss = (a * (1.0 - conn)).mean()
    return loss, conn


@torch.no_grad()
def _inv_softplus_pos(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Stable inverse softplus for positive x."""
    x = torch.clamp(x, min=float(eps))
    return x + torch.log(torch.clamp(-torch.expm1(-x), min=float(eps)))


@torch.no_grad()
def _apply_npz_radius_scale_(
    m: SkeletonCharDeform,
    *,
    scale: float,
    ch: str = "?",
) -> None:
    """Post-load radius scaling on base radii (joint_r_u)."""
    s = float(scale)
    if (not math.isfinite(s)) or (s <= 0.0):
        raise ValueError(f"[npz_post_radius] invalid scale={scale!r}, must be > 0")
    if abs(s - 1.0) <= 1e-9:
        return
    if (not hasattr(m, "joint_r_u")) or (m.joint_r_u is None):
        return

    base = F.softplus(m.joint_r_u.detach())
    if hasattr(m, "joint_active") and (m.joint_active is not None) and (m.joint_active.numel() == base.numel()):
        active = m.joint_active.to(device=base.device, dtype=torch.bool).view(-1)
    else:
        active = torch.ones_like(base, dtype=torch.bool, device=base.device)

    n_active = int(active.sum().item())
    if n_active <= 0:
        return

    mean_before = float(base[active].mean().item())
    base_new = base.clone()
    base_new[active] = torch.clamp(base_new[active] * s, min=1e-6)
    m.joint_r_u.copy_(_inv_softplus_pos(base_new))
    mean_after = float(F.softplus(m.joint_r_u.detach())[active].mean().item())

    if hasattr(m, "joint_r_pix_init_raw") and (m.joint_r_pix_init_raw is not None) and (m.joint_r_pix_init_raw.numel() == base.numel()):
        init_raw = m.joint_r_pix_init_raw.detach().clone()
        init_raw[active] = torch.clamp(init_raw[active] * s, min=0.0)
        m.joint_r_pix_init_raw.copy_(init_raw)
        if hasattr(m, "joint_r_pix_init_eff") and (m.joint_r_pix_init_eff is not None) and (m.joint_r_pix_init_eff.numel() == init_raw.numel()):
            m.joint_r_pix_init_eff.copy_(init_raw * active.to(init_raw.dtype))

    print(
        f"[npz_post_radius] ch={ch!r} scale={s:.4f} active={n_active} "
        f"mean_base={mean_before:.4f}->{mean_after:.4f}"
    )


# ---------------- model loader (打印 bbox; 统一 s_box 在 main 里做) ----------------
def load_models_from_stage3_npz_dir(
    npz_dir: str,
    text: str,
    *,
    W: int,
    H: int,
    device: torch.device,
    flip_y: bool,
    freeze_base_radius: bool = True,
    npz_radius_scale: float = 1.0,
) -> Tuple[List[SkeletonCharDeform], List[str], List[str]]:
    print(f"[text]: {text!r}")
    npz_dir = os.path.abspath(npz_dir)
    radius_scale = float(npz_radius_scale)
    if (not math.isfinite(radius_scale)) or (radius_scale <= 0.0):
        raise ValueError(f"[load] --npz_radius_scale must be > 0, got {npz_radius_scale!r}")
    radius_scale_on = abs(radius_scale - 1.0) > 1e-9
    if radius_scale_on:
        print(f"[npz_post_radius] enabled scale={radius_scale:.4f}")

    files = sorted(glob.glob(os.path.join(npz_dir, "**", "*outline_binding*.npz"), recursive=True))
    if len(files) == 0:
        raise RuntimeError(f"[load] no '*outline_binding*.npz' found under: {npz_dir}")

    pool: Dict[str, List[str]] = {}
    for fp in files:
        base = os.path.basename(fp)
        if not base:
            continue
        ch0 = base[0]
        if not ch0.isalnum():
            continue
        pool.setdefault(ch0, []).append(fp)
    for k in list(pool.keys()):
        pool[k] = sorted(pool[k])

    default_fp: Dict[str, str] = {k: lst[0] for k, lst in pool.items() if lst}

    def _pick_fp_for_char(ch: str) -> str:
        if ch in pool:
            if len(pool[ch]) > 0:
                return pool[ch].pop(0)
            if ch in default_fp:
                return default_fp[ch]
        alt = ch.swapcase()
        if alt in pool:
            if len(pool[alt]) > 0:
                return pool[alt].pop(0)
            if alt in default_fp:
                return default_fp[alt]
        avail = "".join(sorted(pool.keys()))
        raise RuntimeError(f"[load] missing npz for char={ch!r} (or alt={alt!r}), avail leading-chars: {avail}")

    models: List[SkeletonCharDeform] = []
    used_files: List[str] = []

    # 忽略空白字符（避免找不到 npz）
    chars = [c for c in text if (not c.isspace()) and (c != "_")]

    for ch in chars:
        fp = _pick_fp_for_char(ch)
        used_files.append(fp)
        npz = np.load(fp, allow_pickle=True)

        bbox = np.asarray(npz["bbox"], dtype=np.float32).reshape(-1)
        bw = float(bbox[2] - bbox[0])
        bh = float(bbox[3] - bbox[1])
        s_box = float(np.asarray(npz["s_box"]).item()) if "s_box" in npz else float(max(bw, bh))
        print(f"[glyph bbox] ch={ch!r} file={os.path.basename(fp)} "
              f"bbox=[{bbox[0]:.4f},{bbox[1]:.4f},{bbox[2]:.4f},{bbox[3]:.4f}] "
              f"(w={bw:.4f}, h={bh:.4f}) s_box={s_box:.4f}")

        m = SkeletonCharDeform.from_stage3_npz(
            npz,
            canvas_W=int(W),
            canvas_H=int(H),
            device=device,
            flip_y=bool(flip_y),
            freeze_base_radius=bool(freeze_base_radius),
        )
        if radius_scale_on:
            _apply_npz_radius_scale_(m, scale=radius_scale, ch=ch)
                # ---- NEW: load precomputed weld/pseudo edges from npz ----
        def _load_int2(name: str):
            if name not in npz:
                return torch.zeros((0, 2), device=device, dtype=torch.long)
            arr = np.asarray(npz[name]).reshape(-1, 2)
            return torch.as_tensor(arr, device=device, dtype=torch.long)

        m.weld_pairs  = _load_int2("weld_pairs")     # (K,2) joint index pairs
        m.pseudo_edges = _load_int2("pseudo_edges")  # (M,2) extra smooth edges
        m.graph_edges  = _load_int2("graph_edges")   # (E,2) true graph edges

        # 可选：去重/无向化（防止重复边导致权重异常）
        m.weld_pairs  = _unique_undirected_edges(m.weld_pairs)
        m.pseudo_edges = _unique_undirected_edges(m.pseudo_edges)
        m.graph_edges  = _unique_undirected_edges(m.graph_edges)

        m.graph_version = int(npz["graph_version"]) if "graph_version" in npz else 1
        if int(m.graph_version) >= 2:
            m.weld_pairs = torch.zeros((0, 2), device=device, dtype=torch.long)

        # 保存原始 s_box，用于 shared s_box 后半径补偿
        m.s_box_orig = float(s_box)

        if "glyph_mask_recon" in npz:
            m.mask_res_src = int(np.asarray(npz["glyph_mask_recon"]).shape[0])
        elif "glyph_mask_orig" in npz:
            m.mask_res_src = int(np.asarray(npz["glyph_mask_orig"]).shape[0])
        else:
            m.mask_res_src = 256

        # ---- mesh reachability data (optional) ----
        def _npz_arr(name: str, dtype, reshape_2: Optional[int] = None):
            if name not in npz:
                return None
            arr = np.asarray(npz[name], dtype=dtype)
            if reshape_2 is None:
                return arr.reshape(-1)
            return arr.reshape(-1, reshape_2)

        mesh_v_xy_np = _npz_arr("mesh_v_xy", np.float32, 2)
        mesh_tri_np = _npz_arr("mesh_tri", np.int64, 3)
        mesh_bind_joint_idx_np = _npz_arr("mesh_bind_joint_idx", np.int64, 2)
        mesh_bind_joint_t_np = _npz_arr("mesh_bind_joint_t", np.float32, None)
        mesh_bind_dir_np = _npz_arr("mesh_bind_dir", np.float32, 2)
        mesh_bind_alpha_np = _npz_arr("mesh_bind_alpha", np.float32, None)

        mesh_ok = (
            mesh_v_xy_np is not None
            and mesh_tri_np is not None
            and mesh_bind_joint_idx_np is not None
            and mesh_bind_joint_t_np is not None
            and mesh_bind_dir_np is not None
            and mesh_bind_alpha_np is not None
        )
        if mesh_ok:
            Nv = int(mesh_v_xy_np.shape[0])
            if Nv == 0 or mesh_tri_np.size == 0:
                mesh_ok = False
        if mesh_ok:
            Nv = int(mesh_v_xy_np.shape[0])
            if (
                mesh_bind_joint_idx_np.shape[0] != Nv
                or mesh_bind_joint_t_np.shape[0] != Nv
                or mesh_bind_dir_np.shape[0] != Nv
                or mesh_bind_alpha_np.shape[0] != Nv
            ):
                mesh_ok = False

        if mesh_ok:
            V = torch.as_tensor(mesh_v_xy_np, device=device, dtype=torch.float32)
            T = torch.as_tensor(mesh_tri_np, device=device, dtype=torch.long)
            if T.numel() > 0:
                ok = (T >= 0) & (T < V.shape[0])
                ok = ok.all(dim=1)
                if ok.sum().item() != int(T.shape[0]):
                    T = T[ok]
            if T.numel() == 0:
                mesh_ok = False

        if mesh_ok:
            m.mesh_v_xy = V
            m.mesh_tri = T
            m.mesh_bind_joint_idx = torch.as_tensor(mesh_bind_joint_idx_np, device=device, dtype=torch.long)
            m.mesh_bind_joint_t = torch.as_tensor(mesh_bind_joint_t_np, device=device, dtype=torch.float32).view(-1)
            m.mesh_bind_dir = torch.as_tensor(mesh_bind_dir_np, device=device, dtype=torch.float32)
            m.mesh_bind_alpha = torch.as_tensor(mesh_bind_alpha_np, device=device, dtype=torch.float32).view(-1)

            v0 = V[T[:, 0]]
            v1 = V[T[:, 1]]
            v2 = V[T[:, 2]]
            det0 = (v1[:, 0] - v0[:, 0]) * (v2[:, 1] - v0[:, 1]) - (v1[:, 1] - v0[:, 1]) * (v2[:, 0] - v0[:, 0])
            eps_det0 = 1e-9
            tri_valid = det0.abs() > eps_det0
            sign0 = torch.sign(det0)
            sign0 = torch.where(sign0 == 0, torch.ones_like(sign0), sign0)
            m.mesh_tri_sign0 = sign0
            m.mesh_tri_valid = tri_valid
        else:
            m.mesh_v_xy = torch.zeros((0, 2), device=device, dtype=torch.float32)
            m.mesh_tri = torch.zeros((0, 3), device=device, dtype=torch.long)
            m.mesh_bind_joint_idx = torch.zeros((0, 2), device=device, dtype=torch.long)
            m.mesh_bind_joint_t = torch.zeros((0,), device=device, dtype=torch.float32)
            m.mesh_bind_dir = torch.zeros((0, 2), device=device, dtype=torch.float32)
            m.mesh_bind_alpha = torch.zeros((0,), device=device, dtype=torch.float32)
            m.mesh_tri_sign0 = torch.zeros((0,), device=device, dtype=torch.float32)
            m.mesh_tri_valid = torch.zeros((0,), device=device, dtype=torch.bool)
        m.mesh_ok = bool(mesh_ok)

        models.append(m)

    return models, used_files, chars


def _load_step2_cache_payload(cache_pt: str) -> Dict[str, Any]:
    if not cache_pt:
        raise ValueError("empty cache path")
    cache_pt = os.path.abspath(cache_pt)
    if not os.path.exists(cache_pt):
        raise FileNotFoundError(cache_pt)
    payload = torch.load(cache_pt, map_location="cpu")
    if not isinstance(payload, dict):
        raise TypeError(f"cache payload must be dict, got: {type(payload).__name__}")
    if "models" not in payload or not isinstance(payload["models"], list):
        raise KeyError("cache payload must contain list field `models`")
    return payload


@torch.no_grad()
def _copy_tensor_like_(dst: torch.Tensor, src: Any) -> bool:
    if not isinstance(dst, torch.Tensor):
        return False
    src_t = torch.as_tensor(src, dtype=dst.dtype, device=dst.device)
    if src_t.shape != dst.shape:
        if src_t.numel() != dst.numel():
            return False
        src_t = src_t.reshape(dst.shape)
    dst.copy_(src_t)
    return True


@torch.no_grad()
def _apply_cache_state_to_models(
    models: List[SkeletonCharDeform],
    chars: List[str],
    cache_payload: Dict[str, Any],
    *,
    strict_char_match: bool = False,
) -> None:
    cache_models = cache_payload.get("models", [])
    if not isinstance(cache_models, list) or len(cache_models) == 0:
        raise ValueError("cache payload models is empty")

    K = min(len(models), len(cache_models))
    if K <= 0:
        raise ValueError("no overlapping models between current word and cache")

    fields = ("joint_xy", "translate", "log_scale", "theta", "log_scale_xy", "joint_r_log")
    n_ok = 0
    for k in range(K):
        rec = cache_models[k]
        if not isinstance(rec, dict):
            continue
        ch_cache = str(rec.get("ch", ""))
        ch_cur = str(chars[k]) if k < len(chars) else ""
        if strict_char_match and ch_cache and ch_cur and (ch_cache != ch_cur):
            raise RuntimeError(f"char mismatch at idx={k}: cache={ch_cache!r} current={ch_cur!r}")

        m = models[k]
        for name in fields:
            if name not in rec:
                continue
            if not hasattr(m, name):
                continue
            dst = getattr(m, name)
            if not isinstance(dst, torch.Tensor):
                continue
            _copy_tensor_like_(dst, rec[name])
        n_ok += 1

    print(f"[cache_init] applied model state from cache: {n_ok}/{len(models)} glyphs")
    if len(cache_models) != len(models):
        print(f"[cache_init] warning: cache glyphs={len(cache_models)} current glyphs={len(models)} (applied first {K})")


def _to_mask_11hw(arr: Any) -> torch.Tensor:
    t = torch.as_tensor(arr, dtype=torch.float32)
    if t.numel() == 0:
        raise ValueError("empty mask tensor")

    if t.ndim == 2:
        t = t.unsqueeze(0).unsqueeze(0)  # 1,1,H,W
    elif t.ndim == 3:
        # CHW
        if int(t.shape[0]) in (1, 3, 4):
            c = int(t.shape[0])
            if c == 4:
                t = t[3:4]
            else:
                t = t[0:1]
            t = t.unsqueeze(0)  # 1,1,H,W
        # HWC
        elif int(t.shape[-1]) in (1, 3, 4):
            c = int(t.shape[-1])
            if c == 4:
                t = t[..., 3]
            else:
                t = t[..., 0]
            t = t.unsqueeze(0).unsqueeze(0)  # 1,1,H,W
        else:
            raise ValueError(f"unsupported 3D mask shape: {tuple(t.shape)}")
    elif t.ndim == 4:
        # BCHW or BHWC; keep first batch
        if int(t.shape[0]) > 1:
            t = t[0:1]
        if int(t.shape[1]) in (1, 3, 4):  # BCHW
            c = int(t.shape[1])
            if c == 4:
                t = t[:, 3:4]
            else:
                t = t[:, 0:1]
        elif int(t.shape[-1]) in (1, 3, 4):  # BHWC
            c = int(t.shape[-1])
            if c == 4:
                t = t[..., 3]
            else:
                t = t[..., 0]
            t = t.unsqueeze(1)
        else:
            raise ValueError(f"unsupported 4D mask shape: {tuple(t.shape)}")
    else:
        raise ValueError(f"unsupported mask ndim: {t.ndim}")

    t = t.to(dtype=torch.float32)
    mx = float(t.max().item()) if t.numel() > 0 else 1.0
    if mx > 1.0:
        t = t / 255.0
    return t.clamp(0.0, 1.0).contiguous()


def _load_condition_mask_11hw(mask_path: str, mask_key: str) -> torch.Tensor:
    if not mask_path:
        raise ValueError("empty mask path")
    p = os.path.abspath(mask_path)
    if not os.path.exists(p):
        raise FileNotFoundError(p)

    ext = os.path.splitext(p)[1].lower()
    arr: Any = None

    def _pick_from_dict(d: Dict[str, Any], key: str) -> Any:
        if key and key in d:
            return d[key]
        for cand in ("mask_fill_11HW", "mask_full_11HW", "mask_close_11HW", "mask_vsd_11RR", "sem_alpha"):
            if cand in d:
                return d[cand]
        raise KeyError(f"mask key not found: {key!r}")

    if ext == ".npz":
        z = np.load(p, allow_pickle=True)
        keys = set(z.files)
        if mask_key and (mask_key in keys):
            arr = z[mask_key]
        else:
            for cand in ("mask_fill_11HW", "mask_full_11HW", "mask_close_11HW", "mask_vsd_11RR", "sem_alpha"):
                if cand in keys:
                    arr = z[cand]
                    break
            if arr is None:
                raise KeyError(f"mask key not found in npz: {mask_key!r}; keys={sorted(list(keys))[:12]}")
    elif ext in (".pt", ".pth"):
        obj = torch.load(p, map_location="cpu")
        if isinstance(obj, dict):
            arr = _pick_from_dict(obj, str(mask_key))
        else:
            arr = obj
    elif ext in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"):
        arr = np.asarray(Image.open(p).convert("L"), dtype=np.float32)
    else:
        raise ValueError(f"unsupported mask file extension: {ext}")

    return _to_mask_11hw(arr)


def _apply_sem_condition(
    sem_alpha: torch.Tensor,
    cond_sem_alpha: Optional[torch.Tensor],
    *,
    mode: str,
    blend: float,
    straight_through: bool,
) -> torch.Tensor:
    if cond_sem_alpha is None:
        return sem_alpha
    mode = str(mode).lower()
    b = float(max(0.0, min(1.0, blend)))

    if mode == "blend":
        return ((1.0 - b) * sem_alpha + b * cond_sem_alpha).clamp(0.0, 1.0)

    # replace mode
    if bool(straight_through):
        # forward uses condition mask, backward keeps gradient on current sem_alpha
        sem_alpha = sem_alpha + (cond_sem_alpha - sem_alpha).detach()
        return sem_alpha.clamp(0.0, 1.0)
    return cond_sem_alpha.clamp(0.0, 1.0)


def _letters_area_vector(a_letters_list: List[torch.Tensor]) -> torch.Tensor:
    vals: List[torch.Tensor] = []
    dev = torch.device("cpu")
    dt = torch.float32
    for a in a_letters_list:
        if not isinstance(a, torch.Tensor):
            continue
        dev = a.device
        dt = a.dtype
        if a.numel() <= 0:
            continue
        vals.append(a.clamp(0.0, 1.0).mean())
    if len(vals) == 0:
        return torch.zeros((0,), device=dev, dtype=dt)
    return torch.stack(vals, dim=0)


def _letters_overlap_mass_soft(a_letters_list: List[torch.Tensor]) -> torch.Tensor:
    keep: List[torch.Tensor] = []
    dev = torch.device("cpu")
    dt = torch.float32
    for a in a_letters_list:
        if not isinstance(a, torch.Tensor):
            continue
        dev = a.device
        dt = a.dtype
        if a.ndim == 4 and a.numel() > 0:
            keep.append(a.clamp(0.0, 1.0))
    if len(keep) <= 1:
        return torch.zeros((), device=dev, dtype=dt)
    stack = torch.cat(keep, dim=0)  # (K,1,H,W)
    if stack.numel() <= 0:
        return torch.zeros((), device=dev, dtype=dt)
    overlap = F.relu(stack.sum(dim=0) - 1.0)
    return overlap.mean()


def _soft_hole_mass(alpha_11HW: torch.Tensor, recon_radius: int = 2) -> torch.Tensor:
    if not isinstance(alpha_11HW, torch.Tensor):
        return torch.zeros((), device=torch.device("cpu"), dtype=torch.float32)
    a = alpha_11HW.clamp(0.0, 1.0)
    if int(recon_radius) <= 0:
        return torch.zeros((), device=a.device, dtype=a.dtype)
    a_fill = soft_fill_holes_reconstruct(a, recon_radius=int(recon_radius)).clamp(0.0, 1.0)
    return (a_fill - a).clamp(0.0, 1.0).mean()


def _build_skel_point_refs_from_cache(
    cache_payload: Dict[str, Any],
    *,
    device: torch.device,
    weight_mode: str = "radius",
    weight_eps: float = 1e-3,
) -> Tuple[List[Optional[torch.Tensor]], List[Optional[torch.Tensor]]]:
    refs: List[Optional[torch.Tensor]] = []
    ws: List[Optional[torch.Tensor]] = []
    cache_models = cache_payload.get("models", [])
    if not isinstance(cache_models, list):
        return refs, ws

    for rec in cache_models:
        if not isinstance(rec, dict) or ("joint_xy" not in rec):
            refs.append(None)
            ws.append(None)
            continue

        jxy = torch.as_tensor(rec["joint_xy"], dtype=torch.float32, device=device).reshape(-1, 2)
        if int(jxy.shape[0]) <= 0:
            refs.append(None)
            ws.append(None)
            continue

        w = torch.ones((int(jxy.shape[0]),), dtype=torch.float32, device=device)
        if str(weight_mode).lower() == "radius" and ("joint_r_log" in rec):
            try:
                rlog = torch.as_tensor(rec["joint_r_log"], dtype=torch.float32, device=device).reshape(-1)
                n = min(int(w.shape[0]), int(rlog.shape[0]))
                if n > 0:
                    w[:n] = torch.exp(rlog[:n]).clamp_min(float(weight_eps))
            except Exception:
                pass
        w = w.clamp_min(float(weight_eps))
        refs.append(jxy)
        ws.append(w)

    return refs, ws


def _skel_point_alignment_loss(
    models: List[SkeletonCharDeform],
    ref_joint_xy_list: List[Optional[torch.Tensor]],
    ref_weight_list: List[Optional[torch.Tensor]],
) -> torch.Tensor:
    device = models[0].joint_xy.device
    total = torch.zeros((), device=device)
    used = 0
    K = min(len(models), len(ref_joint_xy_list), len(ref_weight_list))
    for k in range(K):
        j_ref = ref_joint_xy_list[k]
        w_ref = ref_weight_list[k]
        if j_ref is None or w_ref is None:
            continue

        j_cur = models[k].joint_xy
        if not isinstance(j_cur, torch.Tensor) or j_cur.ndim != 2 or int(j_cur.shape[-1]) != 2:
            continue

        j_ref = j_ref.to(device=j_cur.device, dtype=j_cur.dtype)
        w_ref = w_ref.to(device=j_cur.device, dtype=j_cur.dtype).reshape(-1)
        n = min(int(j_cur.shape[0]), int(j_ref.shape[0]), int(w_ref.shape[0]))
        if n <= 0:
            continue

        d2 = (j_cur[:n] - j_ref[:n]).pow(2).sum(dim=1)
        wk = w_ref[:n].clamp_min(1e-6)
        total = total + (d2 * wk).sum() / (wk.sum() + 1e-6)
        used += 1

    if used <= 0:
        return torch.zeros((), device=device)
    return total / float(used)


def _keep_shape_empty_stats() -> Dict[str, float]:
    return {
        "used": 0.0,
        "penalty_mean": 0.0,
        "ratio_w_mean": 0.0,
        "ratio_h_mean": 0.0,
        "ratio_area_mean": 0.0,
        "ratio_aspect_mean": 0.0,
        "ratio_w_min": 0.0,
        "ratio_h_min": 0.0,
        "ratio_area_min": 0.0,
        "ratio_aspect_min": 0.0,
        "ratio_aspect_max": 0.0,
    }


def _keep_shape_is_target(k: int, ch: str, char_targets: Set[str], idx_targets: Set[int]) -> bool:
    if len(char_targets) == 0 and len(idx_targets) == 0:
        return True
    if int(k) in idx_targets:
        return True
    if str(ch) in char_targets:
        return True
    return False


def _glyph_canvas_wh_area_aspect(
    m: SkeletonCharDeform,
    *,
    W: int,
    H: int,
    rlog_min: float,
    rlog_max: float,
    use_radius: bool,
    eps_px: float = 1e-4,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    P_c, R_c = _joints_canvas_and_radii(
        m,
        W=int(W),
        H=int(H),
        rlog_min=float(rlog_min),
        rlog_max=float(rlog_max),
    )
    if (not isinstance(P_c, torch.Tensor)) or P_c.ndim != 2 or int(P_c.shape[0]) <= 0:
        z = torch.zeros((), device=m.joint_xy.device, dtype=m.joint_xy.dtype)
        one = z + float(max(eps_px, 1e-6))
        return one, one, one, one

    if bool(use_radius):
        r = R_c.to(device=P_c.device, dtype=P_c.dtype).reshape(-1)
        if int(r.shape[0]) != int(P_c.shape[0]):
            r = torch.zeros((int(P_c.shape[0]),), device=P_c.device, dtype=P_c.dtype)
    else:
        r = torch.zeros((int(P_c.shape[0]),), device=P_c.device, dtype=P_c.dtype)

    x0 = (P_c[:, 0] - r).min()
    x1 = (P_c[:, 0] + r).max()
    y0 = (P_c[:, 1] - r).min()
    y1 = (P_c[:, 1] + r).max()

    eps_t = torch.as_tensor(float(max(eps_px, 1e-6)), device=P_c.device, dtype=P_c.dtype)
    w = (x1 - x0).clamp_min(eps_t)
    h = (y1 - y0).clamp_min(eps_t)
    a = (w * h).clamp_min(eps_t * eps_t)
    ar = w / h.clamp_min(eps_t)
    return w, h, a, ar


@torch.no_grad()
def _build_keep_shape_refs(
    models: List[SkeletonCharDeform],
    chars: List[str],
    *,
    W: int,
    H: int,
    rlog_min: float,
    rlog_max: float,
    use_radius: bool,
    char_targets: Set[str],
    idx_targets: Set[int],
    eps_px: float = 1e-4,
) -> List[Dict[str, Any]]:
    refs: List[Dict[str, Any]] = []
    for k, m in enumerate(models):
        ch = str(chars[k]) if int(k) < len(chars) else "?"
        if not _keep_shape_is_target(int(k), ch, char_targets, idx_targets):
            continue
        w0, h0, a0, ar0 = _glyph_canvas_wh_area_aspect(
            m,
            W=int(W),
            H=int(H),
            rlog_min=float(rlog_min),
            rlog_max=float(rlog_max),
            use_radius=bool(use_radius),
            eps_px=float(eps_px),
        )
        refs.append(
            {
                "idx": int(k),
                "ch": ch,
                "w0": float(w0.detach().cpu().item()),
                "h0": float(h0.detach().cpu().item()),
                "a0": float(a0.detach().cpu().item()),
                "ar0": float(ar0.detach().cpu().item()),
            }
        )
    return refs


def _keep_shape_soft_loss(
    models: List[SkeletonCharDeform],
    refs: List[Dict[str, Any]],
    *,
    W: int,
    H: int,
    rlog_min: float,
    rlog_max: float,
    use_radius: bool,
    w_min_ratio: float,
    h_min_ratio: float,
    area_min_ratio: float,
    aspect_min_ratio: float,
    aspect_max_ratio: float,
    eps_px: float = 1e-4,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    device = models[0].joint_xy.device
    stats = _keep_shape_empty_stats()
    if len(refs) <= 0:
        return torch.zeros((), device=device), stats

    total = torch.zeros((), device=device)
    used = 0
    pen_sum = 0.0
    rw_sum = 0.0
    rh_sum = 0.0
    ra_sum = 0.0
    rar_sum = 0.0
    rw_min = 1e30
    rh_min = 1e30
    ra_min = 1e30
    rar_min = 1e30
    rar_max = -1e30

    for rec in refs:
        k = int(rec.get("idx", -1))
        if k < 0 or k >= len(models):
            continue
        m = models[k]
        w, h, a, ar = _glyph_canvas_wh_area_aspect(
            m,
            W=int(W),
            H=int(H),
            rlog_min=float(rlog_min),
            rlog_max=float(rlog_max),
            use_radius=bool(use_radius),
            eps_px=float(eps_px),
        )

        w0 = max(float(rec.get("w0", 0.0)), float(max(eps_px, 1e-6)))
        h0 = max(float(rec.get("h0", 0.0)), float(max(eps_px, 1e-6)))
        a0 = max(float(rec.get("a0", 0.0)), float(max(eps_px * eps_px, 1e-8)))
        ar0 = max(float(rec.get("ar0", 0.0)), float(max(eps_px, 1e-6)))

        rw = w / w0
        rh = h / h0
        ra = a / a0
        rar = ar / ar0

        p = (
            F.relu(float(w_min_ratio) - rw).pow(2)
            + F.relu(float(h_min_ratio) - rh).pow(2)
            + F.relu(float(area_min_ratio) - ra).pow(2)
        )
        if float(aspect_min_ratio) > 0.0:
            p = p + F.relu(float(aspect_min_ratio) - rar).pow(2)
        if float(aspect_max_ratio) > 0.0:
            p = p + F.relu(rar - float(aspect_max_ratio)).pow(2)

        total = total + p
        used += 1

        p_i = float(p.detach().item())
        rw_i = float(rw.detach().item())
        rh_i = float(rh.detach().item())
        ra_i = float(ra.detach().item())
        rar_i = float(rar.detach().item())
        pen_sum += p_i
        rw_sum += rw_i
        rh_sum += rh_i
        ra_sum += ra_i
        rar_sum += rar_i
        rw_min = min(rw_min, rw_i)
        rh_min = min(rh_min, rh_i)
        ra_min = min(ra_min, ra_i)
        rar_min = min(rar_min, rar_i)
        rar_max = max(rar_max, rar_i)

    if used <= 0:
        return torch.zeros((), device=device), stats

    stats["used"] = float(used)
    stats["penalty_mean"] = float(pen_sum / max(1, used))
    stats["ratio_w_mean"] = float(rw_sum / max(1, used))
    stats["ratio_h_mean"] = float(rh_sum / max(1, used))
    stats["ratio_area_mean"] = float(ra_sum / max(1, used))
    stats["ratio_aspect_mean"] = float(rar_sum / max(1, used))
    stats["ratio_w_min"] = float(rw_min if math.isfinite(rw_min) else 0.0)
    stats["ratio_h_min"] = float(rh_min if math.isfinite(rh_min) else 0.0)
    stats["ratio_area_min"] = float(ra_min if math.isfinite(ra_min) else 0.0)
    stats["ratio_aspect_min"] = float(rar_min if math.isfinite(rar_min) else 0.0)
    stats["ratio_aspect_max"] = float(rar_max if math.isfinite(rar_max) else 0.0)
    return total / float(used), stats


def _parse_init_letter_scale_spec(spec: str, n_chars: int) -> List[float]:
    """
    Parse per-letter init scale specification.

    Supported formats:
      - Dense digits with exact length, e.g. text='bunny', spec='11211'
      - Comma/space separated floats, e.g. '1,1,2,1,1' or '1 1 2 1 1'
    """
    n = int(max(0, n_chars))
    if n <= 0:
        return []

    raw = str(spec).strip()
    if len(raw) == 0:
        return [1.0 for _ in range(n)]

    compact = "".join(ch for ch in raw if not ch.isspace())
    vals: List[float] = []

    if compact.isdigit() and len(compact) == n:
        vals = [float(int(ch)) for ch in compact]
    else:
        norm = raw.replace("，", ",").replace(" ", ",")
        toks = [t.strip() for t in norm.split(",") if len(t.strip()) > 0]
        vals = [float(t) for t in toks]

    if len(vals) != n:
        raise ValueError(
            f"[init_letter_scale] spec length mismatch: got {len(vals)} values, expected {n}. "
            f"spec={raw!r}"
        )

    out: List[float] = []
    for i, v in enumerate(vals):
        fv = float(v)
        if (not math.isfinite(fv)) or (fv <= 0.0):
            raise ValueError(f"[init_letter_scale] invalid scale at idx={i}: {v!r} (must be >0)")
        out.append(fv)
    return out


@torch.no_grad()
def _apply_init_letter_relative_scales_(
    models: List[SkeletonCharDeform],
    chars: List[str],
    scales: List[float],
) -> None:
    """
    Apply per-letter relative size in glyph space (uniform x/y scale around glyph center).
    This runs before word layout, so spacing/centering policy stays unchanged.
    """
    K = min(len(models), len(chars), len(scales))
    if K <= 0:
        return

    n_changed = 0
    for k in range(K):
        s = float(scales[k])
        if abs(s - 1.0) <= 1e-9:
            continue

        m = models[k]
        ch = str(chars[k])
        if (not hasattr(m, "joint_xy")) or (not isinstance(m.joint_xy, torch.Tensor)):
            continue

        c = getattr(m, "center", None)
        if not isinstance(c, torch.Tensor):
            bbox = getattr(m, "bbox", None)
            if isinstance(bbox, torch.Tensor) and bbox.numel() >= 4:
                x0, y0, x1, y1 = [float(v) for v in bbox.detach().cpu().view(-1)[:4].tolist()]
                c = torch.tensor([[(x0 + x1) * 0.5, (y0 + y1) * 0.5]], device=m.joint_xy.device, dtype=m.joint_xy.dtype)
            else:
                c = m.joint_xy.detach().mean(dim=0, keepdim=True)
        else:
            c = c.to(device=m.joint_xy.device, dtype=m.joint_xy.dtype)

        m.joint_xy.data.copy_((m.joint_xy.data - c) * s + c)
        enforce_weld_joint_xy_(m)

        if hasattr(m, "joint_xy_init") and isinstance(m.joint_xy_init, torch.Tensor) and tuple(m.joint_xy_init.shape) == tuple(m.joint_xy.shape):
            ci = c.to(device=m.joint_xy_init.device, dtype=m.joint_xy_init.dtype)
            m.joint_xy_init.copy_((m.joint_xy_init - ci) * s + ci)

        _apply_npz_radius_scale_(m, scale=s, ch=f"{ch}:init")

        n_changed += 1
        print(f"[init_letter_scale] idx={k} ch={ch!r} scale={s:.6g}")

    print(f"[init_letter_scale] changed {n_changed}/{K} glyphs")


# ---------------- init layout: proportional widths ----------------
@torch.no_grad()
def _estimate_char_bbox_canvas_outline_first(m: SkeletonCharDeform, *, W: int, H: int) -> Tuple[float, float, float, float]:
    try:
        out_xy, _ = m.outline_inline_canvas()
        pts = out_xy
        if pts is None or pts.numel() == 0:
            raise RuntimeError("empty outline")
        x0 = float(pts[:, 0].min().item())
        x1 = float(pts[:, 0].max().item())
        y0 = float(pts[:, 1].min().item())
        y1 = float(pts[:, 1].max().item())
        return x0, x1, y0, y1
    except Exception:
        P_c, R_c = _joints_canvas_and_radii(m, W=int(W), H=int(H), rlog_min=-1e9, rlog_max=1e9)
        if P_c.numel() == 0:
            return 0.0, 0.0, 0.0, 0.0
        x0 = float((P_c[:, 0] - R_c).min().item())
        x1 = float((P_c[:, 0] + R_c).max().item())
        y0 = float((P_c[:, 1] - R_c).min().item())
        y1 = float((P_c[:, 1] + R_c).max().item())
        return x0, x1, y0, y1

@torch.no_grad()
def layout_word_centered_proportional(models: List[SkeletonCharDeform], *, W: int, H: int, pad_px: float):
    bbs = []
    widths = []
    for m in models:
        x0, x1, y0, y1 = _estimate_char_bbox_canvas_outline_first(m, W=int(W), H=int(H))
        bbs.append((x0, x1, y0, y1))
        widths.append(max(0.0, x1 - x0))

    total = sum(widths) + float(pad_px) * max(0, len(widths) - 1)
    start_left = 0.5 * (float(W) - total)

    cur = start_left
    for (m, (x0, x1, _, _), w) in zip(models, bbs, widths):
        shift_px = cur - x0
        dx_glyph = shift_px * (float(getattr(m, "s_box", W)) / float(W))
        if hasattr(m, "translate") and isinstance(m.translate, torch.Tensor):
            m.translate.data[0, 0] += float(dx_glyph)
        cur += w + float(pad_px)

@torch.no_grad()
@torch.no_grad()
def layout_text_multiline_by_spaces_centered(
    models: List[SkeletonCharDeform],
    *,
    text: str,
    W: int,
    H: int,
    pad_px: float,
    line_gap_px: Optional[float] = None,
    line_v_align: str = "center",
    multiline_h_align: str = "center",
) -> Dict[str, float]:
    """
    Layout text into multiple lines by splitting `text` on whitespace.
    Each token becomes one line, preserving token order and glyph order.

    Placeholder support:
      - _ means an empty glyph slot (occupies one character position).
      - Placeholder slots affect horizontal alignment but do not create models.
    """
    toks = [t for t in str(text).split() if len(t) > 0]
    if len(models) == 0:
        return {"applied": 0.0, "n_lines": 0.0}
    if len(toks) <= 0:
        toks = ["".join(["x"] * int(len(models)))]

    _v_align_raw = str(line_v_align).strip()

    def _parse_line_v_aligns(spec: str, n_lines: int) -> List[str]:
        s = str(spec).strip()
        if len(s) == 0:
            return ["center"] * max(0, int(n_lines))
        if s.startswith("{") and s.endswith("}"):
            s = s[1:-1]
        elif s.startswith("[") and s.endswith("]"):
            s = s[1:-1]
        s = s.replace('"', "").replace("'", "")
        parts = [p.strip().lower() for p in s.split(",") if len(p.strip()) > 0]
        if len(parts) == 0:
            parts = [s.strip().lower()]
        vals = []
        for p in parts:
            if p in ("top", "center", "bottom"):
                vals.append(p)
            else:
                vals.append("center")
        if len(vals) <= 0:
            vals = ["center"]
        if int(n_lines) <= 0:
            return []
        if len(vals) >= int(n_lines):
            return vals[:int(n_lines)]
        vals.extend([vals[-1]] * (int(n_lines) - len(vals)))
        return vals

    _h_align = str(multiline_h_align).lower().strip()
    if _h_align not in ("left", "center", "right"):
        _h_align = "center"

    use_placeholder_slots = any("_" in t for t in toks)

    # ---------------- legacy path (no placeholders): keep exact old behavior ----------------
    if not use_placeholder_slots:
        lens = [sum(1 for ch in t if not ch.isspace()) for t in toks]
        if sum(lens) != int(len(models)):
            print(
                f"[init_multiline] skip: token char count mismatch "
                f"sum={sum(lens)} models={len(models)} text={text!r}"
            )
            return {"applied": 0.0, "n_lines": float(len(toks))}

        lines: List[List[int]] = []
        st = 0
        for ln in lens:
            ed = st + int(ln)
            lines.append(list(range(st, ed)))
            st = ed
        _v_align_by_line = _parse_line_v_aligns(_v_align_raw, len(lines))

        line_widths: List[float] = []
        for ids in lines:
            widths = []
            for i in ids:
                x0, x1, y0, y1 = _estimate_char_bbox_canvas_outline_first(models[i], W=int(W), H=int(H))
                widths.append(max(0.0, x1 - x0))
            total = sum(widths) + float(pad_px) * max(0, len(widths) - 1)
            line_widths.append(float(total))
        block_w = float(max(line_widths)) if len(line_widths) > 0 else 0.0
        block_left = 0.5 * (float(W) - block_w)

        for ids in lines:
            bbs = []
            widths = []
            for i in ids:
                x0, x1, y0, y1 = _estimate_char_bbox_canvas_outline_first(models[i], W=int(W), H=int(H))
                bbs.append((x0, x1, y0, y1))
                widths.append(max(0.0, x1 - x0))
            total = sum(widths) + float(pad_px) * max(0, len(widths) - 1)
            if _h_align == "left":
                start_left = float(block_left)
            elif _h_align == "right":
                start_left = float(block_left + block_w - float(total))
            else:
                start_left = float(block_left + 0.5 * (block_w - float(total)))
            cur = start_left
            for i, (x0, x1, _, _) in zip(ids, bbs):
                w = max(0.0, x1 - x0)
                shift_px = cur - x0
                dx_glyph = shift_px * (float(getattr(models[i], "s_box", W)) / float(W))
                if hasattr(models[i], "translate") and isinstance(models[i].translate, torch.Tensor):
                    models[i].translate.data[0, 0] += float(dx_glyph)
                cur += w + float(pad_px)

        for li, ids in enumerate(lines):
            vals: List[float] = []
            glyph_vals: List[float] = []
            _v_align_line = _v_align_by_line[li] if li < len(_v_align_by_line) else "center"
            for i in ids:
                x0, x1, y0, y1 = _estimate_char_bbox_canvas_outline_first(models[i], W=int(W), H=int(H))
                if _v_align_line == "top":
                    v = float(y0)
                elif _v_align_line == "bottom":
                    v = float(y1)
                else:
                    v = 0.5 * (float(y0) + float(y1))
                vals.append(v)
                glyph_vals.append(v)
            if len(vals) <= 0:
                continue
            v_tgt = float(np.median(np.asarray(vals, dtype=np.float32)))
            for i, v in zip(ids, glyph_vals):
                dy_px = float(v_tgt - float(v))
                if abs(dy_px) < 1e-6:
                    continue
                dy_glyph = dy_px * (float(getattr(models[i], "s_box", H)) / float(H))
                if hasattr(models[i], "translate") and isinstance(models[i].translate, torch.Tensor):
                    models[i].translate.data[0, 1] += float(dy_glyph)

        line_bbox = []
        line_heights = []
        for ids in lines:
            xs0, xs1, ys0, ys1 = [], [], [], []
            for i in ids:
                x0, x1, y0, y1 = _estimate_char_bbox_canvas_outline_first(models[i], W=int(W), H=int(H))
                xs0.append(x0); xs1.append(x1); ys0.append(y0); ys1.append(y1)
            y0l, y1l = float(min(ys0)), float(max(ys1))
            line_bbox.append((float(min(xs0)), float(max(xs1)), y0l, y1l))
            line_heights.append(max(0.0, y1l - y0l))

        if line_gap_px is None:
            line_gap_px = 0.0
        gap = float(line_gap_px)

        total_h = float(sum(line_heights) + gap * max(0, len(line_heights) - 1))
        top = 0.5 * (float(H) - total_h)
        target_centers = []
        cur_y = top
        for h in line_heights:
            target_centers.append(cur_y + 0.5 * float(h))
            cur_y += float(h) + gap

        max_abs_shift = 0.0
        for ids, bb, y_tgt in zip(lines, line_bbox, target_centers):
            y_cur = 0.5 * (float(bb[2]) + float(bb[3]))
            dy_px = float(y_tgt - y_cur)
            max_abs_shift = max(max_abs_shift, abs(dy_px))
            for i in ids:
                dy_glyph = dy_px * (float(getattr(models[i], "s_box", H)) / float(H))
                if hasattr(models[i], "translate") and isinstance(models[i].translate, torch.Tensor):
                    models[i].translate.data[0, 1] += float(dy_glyph)

        return {
            "applied": 1.0,
            "n_lines": float(len(lines)),
            "line_gap_px": float(gap),
            "line_v_align": str(_v_align_raw),
            "multiline_h_align": str(_h_align),
            "max_abs_shift_px": float(max_abs_shift),
            "placeholder_slots": 0.0,
        }

    # ---------------- placeholder path ----------------
    # Build per-line slot maps (None means placeholder slot _).
    lines_slots: List[List[Optional[int]]] = []
    model_idx = 0
    n_placeholders = 0
    for t in toks:
        slot_row: List[Optional[int]] = []
        for ch in t:
            if ch == "_":
                slot_row.append(None)
                n_placeholders += 1
            elif ch.isspace():
                continue
            else:
                if model_idx >= len(models):
                    print(
                        f"[init_multiline] skip: token/model mismatch "
                        f"models={len(models)} consumed={model_idx} text={text!r}"
                    )
                    return {"applied": 0.0, "n_lines": float(len(toks))}
                slot_row.append(model_idx)
                model_idx += 1
        if len(slot_row) <= 0:
            # Keep empty row shape stable: one empty slot
            slot_row = [None]
            n_placeholders += 1
        lines_slots.append(slot_row)

    _v_align_by_line = _parse_line_v_aligns(_v_align_raw, len(lines_slots))

    if model_idx != len(models):
        print(
            f"[init_multiline] skip: token/model mismatch "
            f"models={len(models)} consumed={model_idx} text={text!r}"
        )
        return {"applied": 0.0, "n_lines": float(len(toks))}

    # Estimate glyph widths once, derive a global slot width.
    glyph_w: List[float] = []
    for i in range(len(models)):
        x0, x1, _, _ = _estimate_char_bbox_canvas_outline_first(models[i], W=int(W), H=int(H))
        glyph_w.append(max(0.0, float(x1) - float(x0)))
    if len(glyph_w) > 0:
        slot_w = float(np.median(np.asarray(glyph_w, dtype=np.float32)))
    else:
        slot_w = max(1.0, float(W) / 32.0)
    slot_w = max(1.0, float(slot_w))

    line_widths: List[float] = []
    for slots in lines_slots:
        n_slots = int(len(slots))
        total = float(n_slots) * slot_w + float(pad_px) * max(0, n_slots - 1)
        line_widths.append(total)
    block_w = float(max(line_widths)) if len(line_widths) > 0 else 0.0
    block_left = 0.5 * (float(W) - block_w)

    # Horizontal placement by slots; glyphs are centered inside their slot cell.
    lines_ids: List[List[int]] = []
    for slots, total in zip(lines_slots, line_widths):
        if _h_align == "left":
            start_left = float(block_left)
        elif _h_align == "right":
            start_left = float(block_left + block_w - float(total))
        else:
            start_left = float(block_left + 0.5 * (block_w - float(total)))

        ids: List[int] = []
        for j, mi in enumerate(slots):
            if mi is None:
                continue
            x0, x1, _, _ = _estimate_char_bbox_canvas_outline_first(models[mi], W=int(W), H=int(H))
            w = max(0.0, float(x1) - float(x0))
            cell_left = start_left + float(j) * (slot_w + float(pad_px))
            target_left = float(cell_left + 0.5 * (slot_w - w))
            shift_px = float(target_left - float(x0))
            dx_glyph = shift_px * (float(getattr(models[mi], "s_box", W)) / float(W))
            if hasattr(models[mi], "translate") and isinstance(models[mi].translate, torch.Tensor):
                models[mi].translate.data[0, 0] += float(dx_glyph)
            ids.append(int(mi))
        lines_ids.append(ids)

    # Per-line vertical character alignment (top/center/bottom), skipping placeholders.
    for li, ids in enumerate(lines_ids):
        if len(ids) <= 0:
            continue
        vals: List[float] = []
        glyph_vals: List[float] = []
        _v_align_line = _v_align_by_line[li] if li < len(_v_align_by_line) else "center"
        for i in ids:
            x0, x1, y0, y1 = _estimate_char_bbox_canvas_outline_first(models[i], W=int(W), H=int(H))
            if _v_align_line == "top":
                v = float(y0)
            elif _v_align_line == "bottom":
                v = float(y1)
            else:
                v = 0.5 * (float(y0) + float(y1))
            vals.append(v)
            glyph_vals.append(v)
        v_tgt = float(np.median(np.asarray(vals, dtype=np.float32)))
        for i, v in zip(ids, glyph_vals):
            dy_px = float(v_tgt - float(v))
            if abs(dy_px) < 1e-6:
                continue
            dy_glyph = dy_px * (float(getattr(models[i], "s_box", H)) / float(H))
            if hasattr(models[i], "translate") and isinstance(models[i].translate, torch.Tensor):
                models[i].translate.data[0, 1] += float(dy_glyph)

    # Stack lines vertically by actual line bbox after horizontal placement.
    line_bbox = []
    line_heights = []
    for ids in lines_ids:
        if len(ids) <= 0:
            h0 = max(1.0, slot_w)
            line_bbox.append((0.0, 0.0, 0.0, h0))
            line_heights.append(float(h0))
            continue
        xs0, xs1, ys0, ys1 = [], [], [], []
        for i in ids:
            x0, x1, y0, y1 = _estimate_char_bbox_canvas_outline_first(models[i], W=int(W), H=int(H))
            xs0.append(x0); xs1.append(x1); ys0.append(y0); ys1.append(y1)
        y0l, y1l = float(min(ys0)), float(max(ys1))
        line_bbox.append((float(min(xs0)), float(max(xs1)), y0l, y1l))
        line_heights.append(max(0.0, y1l - y0l))

    if line_gap_px is None:
        line_gap_px = 0.0
    gap = float(line_gap_px)

    total_h = float(sum(line_heights) + gap * max(0, len(line_heights) - 1))
    top = 0.5 * (float(H) - total_h)
    target_centers = []
    cur_y = top
    for h in line_heights:
        target_centers.append(cur_y + 0.5 * float(h))
        cur_y += float(h) + gap

    max_abs_shift = 0.0
    for ids, bb, y_tgt in zip(lines_ids, line_bbox, target_centers):
        if len(ids) <= 0:
            continue
        y_cur = 0.5 * (float(bb[2]) + float(bb[3]))
        dy_px = float(y_tgt - y_cur)
        max_abs_shift = max(max_abs_shift, abs(dy_px))
        for i in ids:
            dy_glyph = dy_px * (float(getattr(models[i], "s_box", H)) / float(H))
            if hasattr(models[i], "translate") and isinstance(models[i].translate, torch.Tensor):
                models[i].translate.data[0, 1] += float(dy_glyph)

    return {
        "applied": 1.0,
        "n_lines": float(len(lines_ids)),
        "line_gap_px": float(gap),
        "line_v_align": str(_v_align_raw),
        "multiline_h_align": str(_h_align),
        "max_abs_shift_px": float(max_abs_shift),
        "placeholder_slots": float(n_placeholders),
    }
def align_word_baseline_translate_only(
    models: List[SkeletonCharDeform],
    *,
    W: int,
    H: int,
    q: float = 0.98,
    max_shift_px: float = 80.0,
) -> Dict[str, float]:
    """
    Align per-glyph baseline in canvas space (y down is +) using translate-only.

    Heuristic: baseline_y ≈ quantile(outline_y, q) (near the bottom envelope).
    This is meant to fix cases where each glyph was pre-centered by its own bbox,
    so assembling the word keeps inconsistent vertical offsets.
    """
    if len(models) == 0:
        return {"ok": 1.0, "baseline_px": 0.0, "max_abs_shift_px": 0.0}

    # Collect per-glyph baseline candidates in canvas pixels.
    yb: List[float] = []
    for m in models:
        try:
            out_xy, _ = m.outline_inline_canvas()
        except Exception:
            out_xy = None

        if isinstance(out_xy, torch.Tensor) and out_xy.numel() > 0:
            y = out_xy[:, 1].to(dtype=torch.float32)
            if y.numel() >= 8:
                yb_i = float(torch.quantile(y, float(q)).item())
            else:
                yb_i = float(y.max().item())
        else:
            # Fallback: bbox bottom in canvas space (y1 is "lower" because y increases downward).
            _, _, _, y1 = _estimate_char_bbox_canvas_outline_first(m, W=int(W), H=int(H))
            yb_i = float(y1)

        yb.append(yb_i)

    baseline_px = float(np.median(np.array(yb, dtype=np.float32)))
    max_abs = 0.0

    # Shift each glyph in translate-y so its baseline matches the shared baseline.
    # IMPORTANT: use _canvas_shift_px_to_translate_glyph to handle flip_y properly.
    for m, yb_i in zip(models, yb):
        dy_px = float(baseline_px - float(yb_i))
        if float(max_shift_px) > 0:
            dy_px = float(np.clip(dy_px, -float(max_shift_px), float(max_shift_px)))
        max_abs = max(max_abs, abs(dy_px))
        if abs(dy_px) < 1e-6:
            continue

        dx_g, dy_g = _canvas_shift_px_to_translate_glyph(m, 0.0, dy_px, W=int(W))
        if hasattr(m, "translate") and isinstance(m.translate, torch.Tensor):
            m.translate.data[0, 0] += float(dx_g)
            m.translate.data[0, 1] += float(dy_g)

    return {"ok": 1.0, "baseline_px": float(baseline_px), "max_abs_shift_px": float(max_abs)}
@torch.no_grad()
def align_word_center_vertical_translate_only(
    models: List[SkeletonCharDeform],
    *,
    W: int,
    H: int,
    max_shift_px: float = 80.0,
) -> Dict[str, float]:
    """
    Align per-glyph vertical center (instead of baseline) in canvas space (y down is +) using translate-only.
    
    This fixes vertical positioning by aligning character centers rather than baselines.
    Original horizontal alignment logic is preserved.
    """
    if len(models) == 0:
        return {"ok": 1.0, "vertical_center_px": 0.0, "max_abs_shift_px": 0.0}

    # Collect per-glyph vertical center in canvas pixels.
    y_centers: List[float] = []
    
    for m in models:
        try:
            out_xy, _ = m.outline_inline_canvas()
        except Exception:
            out_xy = None

        if isinstance(out_xy, torch.Tensor) and out_xy.numel() > 0:
            y = out_xy[:, 1].to(dtype=torch.float32)
            y_min, y_max = float(y.min().item()), float(y.max().item())
            y_center = (y_min + y_max) / 2.0
        else:
            # Fallback: use bbox center
            x0, y0, x1, y1 = _estimate_char_bbox_canvas_outline_first(m, W=int(W), H=int(H))
            y_center = (float(y0) + float(y1)) / 2.0

        y_centers.append(y_center)

    # Use median of all vertical centers as the shared vertical alignment line
    vertical_center_px = float(np.median(np.array(y_centers, dtype=np.float32)))
    max_abs = 0.0

    # Shift each glyph vertically so its center matches the shared vertical center
    for m, y_center_i in zip(models, y_centers):
        dy_px = float(vertical_center_px - float(y_center_i))
        if float(max_shift_px) > 0:
            dy_px = float(np.clip(dy_px, -float(max_shift_px), float(max_shift_px)))
        max_abs = max(max_abs, abs(dy_px))
        if abs(dy_px) < 1e-6:
            continue

        dx_g, dy_g = _canvas_shift_px_to_translate_glyph(m, 0.0, dy_px, W=int(W))
        if hasattr(m, "translate") and isinstance(m.translate, torch.Tensor):
            m.translate.data[0, 0] += float(dx_g)
            m.translate.data[0, 1] += float(dy_g)

    return {"ok": 1.0, "vertical_center_px": float(vertical_center_px), "max_abs_shift_px": float(max_abs)}


def _parse_init_word_xyratio(spec: str):
    """Parse init word aspect ratio spec. Accepts: none | a,b | a:b."""
    t = str(spec).strip().lower()
    if t in ("", "none", "null", "off", "orig", "original"):
        return None
    t = t.replace("，", ",")
    if ":" in t:
        ps = t.split(":")
    else:
        ps = t.split(",")
    ps = [x.strip() for x in ps if len(x.strip()) > 0]
    if len(ps) != 2:
        raise ValueError(f"[init_word_xyratio] invalid spec={spec!r}; expect 'a,b' or 'a:b' or 'none'.")
    a = float(ps[0]); b = float(ps[1])
    if (not math.isfinite(a)) or (not math.isfinite(b)) or a <= 0.0 or b <= 0.0:
        raise ValueError(f"[init_word_xyratio] invalid values: {a}, {b} (must be >0)")
    return (a, b)


def _parse_init_word_uniform_scale(spec) -> float:
    t = str(spec).strip().lower()
    if t in ("", "none", "null", "off", "orig", "original"):
        return 1.0
    v = float(t)
    if (not math.isfinite(v)) or v <= 0.0:
        raise ValueError(f"[init_word_uniform_scale] invalid value: {spec!r} (must be >0 or 'none')")
    return float(v)


@torch.no_grad()
def _collect_glyph_bbox_centers_canvas(models: List[SkeletonCharDeform], *, W: int, H: int):
    bbs = []
    centers = []
    for m in models:
        x0, x1, y0, y1 = _estimate_char_bbox_canvas_outline_first(m, W=int(W), H=int(H))
        bbs.append((x0, x1, y0, y1))
        centers.append(((x0 + x1) * 0.5, (y0 + y1) * 0.5))
    return bbs, centers


@torch.no_grad()
def apply_init_word_xyratio_(models: List[SkeletonCharDeform], *, W: int, H: int, xyratio_spec: str) -> Dict[str, float]:
    """After initial layout, enforce word bbox aspect ratio by anisotropic x/y scaling around word center."""
    rr = _parse_init_word_xyratio(xyratio_spec)
    if rr is None or len(models) == 0:
        return {"ok": 1.0, "enabled": 0.0, "sx": 1.0, "sy": 1.0}

    bbs, centers = _collect_glyph_bbox_centers_canvas(models, W=int(W), H=int(H))
    xs = [b[0] for b in bbs] + [b[1] for b in bbs]
    ys = [b[2] for b in bbs] + [b[3] for b in bbs]
    x0, x1 = float(min(xs)), float(max(xs))
    y0, y1 = float(min(ys)), float(max(ys))
    ww = max(1e-6, x1 - x0)
    hh = max(1e-6, y1 - y0)
    cur = ww / hh
    tgt = float(rr[0]) / float(rr[1])

    # Preserve area while changing aspect: sx/sy=tgt/cur and sx*sy=1
    q = max(1e-8, tgt / cur)
    sx = float(math.sqrt(q))
    sy = float(1.0 / max(1e-8, sx))

    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)

    for m, (gx, gy) in zip(models, centers):
        if hasattr(m, "log_scale_xy") and isinstance(m.log_scale_xy, torch.Tensor) and m.log_scale_xy.numel() >= 2:
            m.log_scale_xy.data[0, 0] += float(math.log(max(1e-8, sx)))
            m.log_scale_xy.data[0, 1] += float(math.log(max(1e-8, sy)))
        elif hasattr(m, "log_scale") and isinstance(m.log_scale, torch.Tensor) and m.log_scale.numel() == 1:
            # Fallback: no anisotropic support, keep shape scale unchanged.
            pass

        nx = cx + sx * (float(gx) - cx)
        ny = cy + sy * (float(gy) - cy)
        dx_px = float(nx - gx)
        dy_px = float(ny - gy)
        dx_g, dy_g = _canvas_shift_px_to_translate_glyph(m, dx_px, dy_px, W=int(W))
        if hasattr(m, "translate") and isinstance(m.translate, torch.Tensor):
            m.translate.data[0, 0] += float(dx_g)
            m.translate.data[0, 1] += float(dy_g)

    return {"ok": 1.0, "enabled": 1.0, "sx": float(sx), "sy": float(sy), "ratio_cur": float(cur), "ratio_tgt": float(tgt)}


@torch.no_grad()
def apply_init_word_uniform_scale_(models: List[SkeletonCharDeform], *, W: int, H: int, scale: float) -> Dict[str, float]:
    """Apply uniform word-level scaling around word center after initial layout."""
    s = float(scale)
    if (len(models) == 0) or (not math.isfinite(s)) or s <= 0.0 or abs(s - 1.0) < 1e-8:
        return {"ok": 1.0, "enabled": 0.0, "scale": 1.0}

    bbs, centers = _collect_glyph_bbox_centers_canvas(models, W=int(W), H=int(H))
    xs = [b[0] for b in bbs] + [b[1] for b in bbs]
    ys = [b[2] for b in bbs] + [b[3] for b in bbs]
    cx = 0.5 * (float(min(xs)) + float(max(xs)))
    cy = 0.5 * (float(min(ys)) + float(max(ys)))

    log_s = float(math.log(max(1e-8, s)))
    for m, (gx, gy) in zip(models, centers):
        if hasattr(m, "log_scale_xy") and isinstance(m.log_scale_xy, torch.Tensor) and m.log_scale_xy.numel() >= 2:
            m.log_scale_xy.data[0, 0] += log_s
            m.log_scale_xy.data[0, 1] += log_s
        elif hasattr(m, "log_scale") and isinstance(m.log_scale, torch.Tensor) and m.log_scale.numel() == 1:
            m.log_scale.data[0] += log_s

        nx = cx + s * (float(gx) - cx)
        ny = cy + s * (float(gy) - cy)
        dx_px = float(nx - gx)
        dy_px = float(ny - gy)
        dx_g, dy_g = _canvas_shift_px_to_translate_glyph(m, dx_px, dy_px, W=int(W))
        if hasattr(m, "translate") and isinstance(m.translate, torch.Tensor):
            m.translate.data[0, 0] += float(dx_g)
            m.translate.data[0, 1] += float(dy_g)

    return {"ok": 1.0, "enabled": 1.0, "scale": float(s)}


@torch.no_grad()
def apply_init_layout_style_(models: List[SkeletonCharDeform], *, W: int, H: int, style: str, amp_px: float) -> Dict[str, float]:
    """Apply stylized vertical arrangement after initial layout.

    style:
      - none
      - arch_center_low: middle lower, ends higher (in y-down image coordinates)
      - diag_up: left low -> right high
      - diag_down: left high -> right low
    """
    st = str(style).strip().lower()
    A = float(amp_px)
    if st in ("", "none", "off") or abs(A) < 1e-8 or len(models) <= 1:
        return {"ok": 1.0, "enabled": 0.0, "amp_px": float(A)}

    _, centers = _collect_glyph_bbox_centers_canvas(models, W=int(W), H=int(H))
    # Left-to-right order by center x
    idx = list(range(len(models)))
    idx.sort(key=lambda i: float(centers[i][0]))

    tvals = {}
    n = len(idx)
    for rk, i in enumerate(idx):
        if n == 1:
            t = 0.0
        else:
            t = -1.0 + 2.0 * (float(rk) / float(n - 1))
        tvals[i] = t

    dy = [0.0 for _ in models]
    if st == "arch_center_low":
        raw = [1.0 - tvals[i] * tvals[i] for i in range(len(models))]  # center max
        mu = float(sum(raw) / max(1, len(raw)))
        dy = [A * (r - mu) for r in raw]
    elif st == "diag_up":
        raw = [-tvals[i] for i in range(len(models))]  # left +, right - in y-down => up to right
        mu = float(sum(raw) / max(1, len(raw)))
        dy = [A * (r - mu) for r in raw]
    elif st == "diag_down":
        raw = [tvals[i] for i in range(len(models))]
        mu = float(sum(raw) / max(1, len(raw)))
        dy = [A * (r - mu) for r in raw]
    else:
        raise ValueError(f"[init_layout_style] unknown style={style!r}")

    for m, dypx in zip(models, dy):
        dx_g, dy_g = _canvas_shift_px_to_translate_glyph(m, 0.0, float(dypx), W=int(W))
        if hasattr(m, "translate") and isinstance(m.translate, torch.Tensor):
            m.translate.data[0, 0] += float(dx_g)
            m.translate.data[0, 1] += float(dy_g)

    return {"ok": 1.0, "enabled": 1.0, "amp_px": float(A)}

# ---------------- radii helpers / bugfix for tuple return ----------------
def _first_tensor(x):
    if isinstance(x, (tuple, list)):
        return x[0]
    return x

def _get_joint_r_pix_tensor(m: SkeletonCharDeform, rlog_min: float, rlog_max: float) -> torch.Tensor:
    """Return joint radius in mask pixels as a 1D Tensor.

    Tries to call joint_r_pix with (rlog_min, rlog_max) if supported; falls back
    to the legacy no-arg signature for backward compatibility.
    """
    jr = getattr(m, "joint_r_pix", None)
    # Treat (rlog_min, rlog_max) == (0, 0) as a sentinel for "no clamp".
    # This lets users keep --rlog_min=0 --rlog_max=0 to mean "freeze radius" without
    # collapsing topo-written radii back to exp(0) during rendering.
    if abs(float(rlog_min)) < 1e-12 and abs(float(rlog_max)) < 1e-12:
        rlog_min_eff, rlog_max_eff = -1e9, 1e9
    else:
        rlog_min_eff, rlog_max_eff = float(rlog_min), float(rlog_max)

    if jr is None:
        raise AttributeError("model has no joint_r_pix")

    if callable(jr):
        # IMPORTANT:
        # We use (rlog_min==0 and rlog_max==0) as a "radius lock" flag from CLI.
        # In this mode we want:
        #   - VSD does NOT optimize joint_r_log (handled elsewhere by args.l2_no_radius)
        #   - rendering/sampling uses the actual joint_r_log written back by topo
        # Therefore: treat 0/0 as "NO CLAMP" (pass a very wide range).
        if (abs(float(rlog_min)) < 1e-12) and (abs(float(rlog_max)) < 1e-12):
            rlog_min_eff = -1e9
            rlog_max_eff = 1e9
            try:
                return jr(rlog_min=rlog_min_eff, rlog_max=rlog_max_eff)
            except TypeError:
                return jr()
        try:
            out = jr(rlog_min=float(rlog_min_eff), rlog_max=float(rlog_max_eff))  # new signature
        except TypeError:
            out = jr()  # legacy signature
    else:
        out = jr

    out = _first_tensor(out)
    if not isinstance(out, torch.Tensor):
        raise TypeError(f"joint_r_pix must return Tensor, got {type(out)}")
    return out


def _joints_canvas_and_radii(m: SkeletonCharDeform, W: int, H: int, rlog_min: float, rlog_max: float):
    """
    ✅ 统一用 shared m.s_box 做 glyph->canvas
    ✅ 半径包含 exp(joint_r_log)
    ✅ 半径补偿 (s_box_orig / s_box_ref)
    """
    device = m.joint_xy.device

    # joints glyph -> affine glyph -> canvas
    P_g = m.joint_xy.to(device=device, dtype=torch.float32)
    if hasattr(m, "_apply_affine_glyph"):
        P_g = m._apply_affine_glyph(P_g)

    P_c = glyph_xy_to_canvas_xy(
        P_g, m.bbox, m.s_box, int(W), int(H),
        flip_y=bool(getattr(m, "flip_y", True))
    )

    # radius in mask pixels
    # NOTE: SkeletonCharDeform.joint_r_pix(...) already includes exp(clamp(joint_r_log)).
    R_pix = _get_joint_r_pix_tensor(m, rlog_min=rlog_min, rlog_max=rlog_max).to(device=device, dtype=torch.float32).view(-1)

    # mask-pixel -> canvas-pixel
    mask_res_src = int(getattr(m, "mask_res_src", W))
    R_c = R_pix * (float(W) / float(mask_res_src))

    # shared s_box radius compensation
    s_box_orig = float(getattr(m, "s_box_orig", float(m.s_box)))
    s_box_ref  = float(m.s_box)
    R_c = R_c * (s_box_orig / max(1e-8, s_box_ref))

    return P_c, R_c


# ---------------- alpha building: per-letter close+fill then union ----------------
def collect_per_char_samples_canvas(
    models: List[SkeletonCharDeform],
    *,
    W: int,
    H: int,
    device: torch.device,
    samples_per_seg: int,
    rlog_min: float,
    rlog_max: float,
    do_samples: bool = True,
):
    """
    返回每个字符自己的 tube samples（用于 per-letter alpha）
    """
    per_centers = []
    per_radii = []
    perP, perR, perS = [], [], []

    for m in models:
        P_c, R_c = _joints_canvas_and_radii(m, W=W, H=H, rlog_min=rlog_min, rlog_max=rlog_max)
        # IMPORTANT: when building debug panels on a different device (e.g. cuda:1),
        # P_c / R_c must be moved too; otherwise you'll hit device mismatch (cuda:0 vs cuda:1).
        if P_c.device != device:
            P_c = P_c.to(device=device)
        if R_c.device != device:
            R_c = R_c.to(device=device)
        S = m.joint_strokes.to(device=device, dtype=torch.long)
        perP.append(P_c)
        perR.append(R_c)
        perS.append(S)

        edges = getattr(m, "graph_edges", None)
        if isinstance(edges, torch.Tensor) and edges.numel() > 0:
            edges = edges.to(device=device, dtype=torch.long)
            c_s, r_s = R.sample_joint_edges_canvas(
                P_c, R_c, edges,
                samples_per_seg=int(samples_per_seg),
            )
        else:
            c_s, r_s = R.sample_joint_strokes_canvas(P_c, R_c, S, samples_per_seg=int(samples_per_seg))
        if bool(do_samples) and int(samples_per_seg) > 0:
            if isinstance(edges, torch.Tensor) and edges.numel() > 0:
                c_s, r_s = R.sample_joint_edges_canvas(
                    P_c, R_c, edges,
                    samples_per_seg=int(samples_per_seg),
                )
            else:
                c_s, r_s = R.sample_joint_strokes_canvas(P_c, R_c, S, samples_per_seg=int(samples_per_seg))
        else:
            c_s = torch.zeros((0, 2), device=device, dtype=torch.float32)
            r_s = torch.zeros((0,), device=device, dtype=torch.float32)
        per_centers.append(c_s)
        per_radii.append(r_s)

    return per_centers, per_radii, perP, perR, perS


def collect_bridge_samples_canvas(
    models: List[SkeletonCharDeform],
    *,
    perP: List[torch.Tensor],
    perR: List[torch.Tensor],
    perS: List[torch.Tensor],
    bridge_samples: int,
    radius_boost: float,
    device: torch.device,
    use_bridges: bool,
):
    bridge_centers_all, bridge_radii_all = [], []
    if bool(use_bridges):
        for i in range(len(models) - 1):
            Pa, Ra, Sa = perP[i], perR[i], perS[i]
            Pb, Rb, Sb = perP[i + 1], perR[i + 1], perS[i + 1]

            Ea = getattr(models[i], "graph_edges", None)
            Eb = getattr(models[i + 1], "graph_edges", None)
            if isinstance(Ea, torch.Tensor) and Ea.numel() > 0:
                ea = R.graph_endpoints_idx(Ea.to(device=device, dtype=torch.long), Nj=int(Pa.shape[0]))
            else:
                ea = R.stroke_endpoints_idx(Sa)
            if isinstance(Eb, torch.Tensor) and Eb.numel() > 0:
                eb = R.graph_endpoints_idx(Eb.to(device=device, dtype=torch.long), Nj=int(Pb.shape[0]))
            else:
                eb = R.stroke_endpoints_idx(Sb)
            if ea.numel() == 0 or eb.numel() == 0:
                continue

            A_xy, A_r = Pa[ea], Ra[ea]
            B_xy, B_r = Pb[eb], Rb[eb]

            n_per_seg = int(max(2, bridge_samples))
            bc, br, _, _ = R.build_two_bridges_soft_adjacent_only(
                A_xy, A_r, B_xy, B_r,
                tau_x=8.0, tau_y=12.0,
                delta=0.2,
                n_per_seg=int(n_per_seg),
                radius_boost=float(radius_boost),
            )
            if bc.numel() > 0:
                bridge_centers_all.append(bc)
                bridge_radii_all.append(br)

    bridge_centers = torch.cat(bridge_centers_all, dim=0) if bridge_centers_all else torch.zeros((0, 2), device=device)
    bridge_radii   = torch.cat(bridge_radii_all,   dim=0) if bridge_radii_all   else torch.zeros((0,),    device=device)
    return bridge_centers, bridge_radii


def _capsule_edges_from_strokes(S: torch.Tensor, Nj: int) -> torch.Tensor:
    """Build (E,2) edges for consecutive joints inside each stroke range [s,e).
    Auto-fix 1-based stroke indexing if it looks like that.
    """
    if (S is None) or (not isinstance(S, torch.Tensor)) or S.numel() == 0 or int(Nj) <= 1:
        dev = S.device if isinstance(S, torch.Tensor) else torch.device("cpu")
        return torch.zeros((0, 2), device=dev, dtype=torch.long)

    dev = S.device
    S2 = S.to(device=dev, dtype=torch.long).reshape(-1, 2)

    # optional 1-based fix: (min>=1, no zeros, max hits Nj or Nj-1)
    # try:
    #     smin = int(S2.min().item())
    #     smax = int(S2.max().item())
    #     if (smin >= 1) and (not bool((S2 == 0).any().item())) and (smax in (int(Nj), int(Nj) - 1)):
    #         S2 = S2 - 1
    # except Exception:
    #     pass

    edges = []
    for se in S2:
        s = int(se[0].item())
        e = int(se[1].item())
        if s < 0 or e > int(Nj) or (e - s) < 2:
            continue
        i0 = torch.arange(s, e - 1, device=dev, dtype=torch.long)
        edges.append(torch.stack([i0, i0 + 1], dim=1))

    if not edges:
        return torch.zeros((0, 2), device=dev, dtype=torch.long)
    return torch.cat(edges, dim=0)


def soft_union_capsules_alpha(
    P0: torch.Tensor,
    P1: torch.Tensor,
    R0: torch.Tensor,
    R1: torch.Tensor,
    *,
    H: int,
    W: int,
    sigma: float,
    chunk: int,
    fill_mode: str = "solid",
) -> torch.Tensor:
    """Differentiable alpha union of capsules (line-segment + linearly interpolated radius)."""
    device = P0.device
    H = int(H); W = int(W)
    yy, xx = torch.meshgrid(
        torch.arange(H, device=device, dtype=torch.float32),
        torch.arange(W, device=device, dtype=torch.float32),
        indexing="ij",
    )
    grid = torch.stack([xx, yy], dim=-1).view(-1, 2)  # (HW,2)

    P0 = P0.to(dtype=torch.float32)
    P1 = P1.to(dtype=torch.float32)
    R0 = R0.to(dtype=torch.float32).clamp(min=0.0)
    R1 = R1.to(dtype=torch.float32).clamp(min=0.0)

    alpha = torch.zeros((grid.shape[0],), device=device, dtype=torch.float32)
    sigma2 = float(max(1e-6, float(sigma) * float(sigma)))
    step = max(1, int(chunk))
    eps = 1e-8
    fill_mode_l = str(fill_mode).lower()
    if fill_mode_l not in ("solid", "shell"):
        fill_mode_l = "solid"

    N = int(P0.shape[0])
    for i in range(0, N, step):
        p0 = P0[i:i + step]  # (m,2)
        p1 = P1[i:i + step]
        r0 = R0[i:i + step]  # (m,)
        r1 = R1[i:i + step]

        u = p1 - p0  # (m,2)
        uu = (u * u).sum(dim=-1).clamp(min=eps)  # (m,)

        x = grid[:, None, :]            # (HW,1,2)
        w = x - p0[None, :, :]          # (HW,m,2)
        t = (w * u[None, :, :]).sum(dim=-1) / uu[None, :]  # (HW,m)
        t = t.clamp(0.0, 1.0)

        c = p0[None, :, :] + t[..., None] * u[None, :, :]  # (HW,m,2)
        r = r0[None, :] + t * (r1 - r0)[None, :]           # (HW,m)
        d = torch.sqrt(((x - c) ** 2).sum(dim=-1) + eps)    # (HW,m)

        if fill_mode_l == "shell":
            d_eff = (d - r).abs()
        else:
            d_eff = (d - r).clamp(min=0.0)
        a = torch.exp(-0.5 * (d_eff * d_eff) / sigma2)      # (HW,m)

        a_chunk = 1.0 - torch.prod(1.0 - a, dim=1)          # (HW,)
        alpha = 1.0 - (1.0 - alpha) * (1.0 - a_chunk)

    return alpha.view(1, 1, H, W)

def build_word_alpha_edge_res_fixednorm(
    models: List[SkeletonCharDeform],
    *,
    W: int,
    H: int,
    edge_res: int,
    device: torch.device,
    fixed_norm: Tuple[torch.Tensor, float, torch.Tensor],
    samples_per_seg: int,
    sigma: float,
    chunk: int,
    bridge_samples: int,
    radius_boost: float,
    tube_mode: str = "samples",
    capsule_fill_mode: str = "solid",
    rlog_min: float,
    rlog_max: float,
    use_bridges: bool,
    # NEW:
    char_close_radius: int,
    char_fill_recon_radius: int,
    word_close_radius: int,
    word_close_border_keep_px: int,
    # optional constrained bag mode (global fallback if None)
    word_bag_mode: Optional[str] = None,
    word_bag_out_radius: Optional[int] = None,
    word_bag_smooth_sigma: Optional[float] = None,
    word_bag_smooth_thr: Optional[float] = None,
    word_bag_anchor_radius: Optional[int] = None,
    word_bag_recon_iters: Optional[int] = None,
    word_bag_post_close_radius: Optional[int] = None,
    word_bag_fill_recon_radius: Optional[int] = None,
) -> Tuple[torch.Tensor, Dict]:
    """
    产出 a_word (1,1,edge_res,edge_res)：
      per-letter tube -> (close+fill) -> union -> (+bridges) -> word_close(border_safe)
    """
    src_center0, sN0, dst_center0 = fixed_norm

    per_centers, per_radii, perP, perR, perS = collect_per_char_samples_canvas(
        models,
        W=W, H=H, device=device,
        samples_per_seg=samples_per_seg,
        rlog_min=rlog_min, rlog_max=rlog_max,
        do_samples=(str(tube_mode).lower() != "capsule"),
    )

    bridge_centers, bridge_radii = collect_bridge_samples_canvas(
        models,
        perP=perP, perR=perR, perS=perS,
        bridge_samples=bridge_samples,
        radius_boost=radius_boost,
        device=device,
        use_bridges=use_bridges,
    )

    sR = float(edge_res) / float(W)
    sigma_R = float(sigma) * sR

    # resolve bag config (defaults from globals to avoid touching all callsites)
    global _WORD_BAG_MODE, _WORD_BAG_OUT_RADIUS, _WORD_BAG_SMOOTH_SIGMA, _WORD_BAG_SMOOTH_THR
    global _WORD_BAG_ANCHOR_RADIUS, _WORD_BAG_RECON_ITERS, _WORD_BAG_POST_CLOSE_RADIUS, _WORD_BAG_FILL_RECON_RADIUS
    bag_mode = str(_WORD_BAG_MODE if word_bag_mode is None else word_bag_mode).lower().strip()
    bag_out_r = int(_WORD_BAG_OUT_RADIUS if word_bag_out_radius is None else word_bag_out_radius)
    bag_sigma = float(_WORD_BAG_SMOOTH_SIGMA if word_bag_smooth_sigma is None else word_bag_smooth_sigma)
    bag_thr = float(_WORD_BAG_SMOOTH_THR if word_bag_smooth_thr is None else word_bag_smooth_thr)
    bag_anchor_r = int(_WORD_BAG_ANCHOR_RADIUS if word_bag_anchor_radius is None else word_bag_anchor_radius)
    bag_recon_iters = int(_WORD_BAG_RECON_ITERS if word_bag_recon_iters is None else word_bag_recon_iters)
    bag_post_close_r = int(_WORD_BAG_POST_CLOSE_RADIUS if word_bag_post_close_radius is None else word_bag_post_close_radius)
    bag_fill_r = int(_WORD_BAG_FILL_RECON_RADIUS if word_bag_fill_recon_radius is None else word_bag_fill_recon_radius)

    # --- per-letter alpha ---
    a_letters = None
    a_letters_list = []
    perP_edge_list = []
    perS_list = []
    tube_mode_l = str(tube_mode).lower()
    capsule_fill_mode_l = str(capsule_fill_mode).lower()
    for k, (c_s, r_s, Pk, Rk, Sk) in enumerate(zip(per_centers, per_radii, perP, perR, perS)):
        P_edge_k = apply_canvas_normalize(Pk, src_center0, float(sN0), dst_center0) * sR
        perP_edge_list.append(P_edge_k)
        perS_list.append(Sk)
        if tube_mode_l == "capsule":
            # joints/radii -> fixed_norm -> edge_res
            Pn = P_edge_k
            Rn = (Rk * float(sN0)) * sR
            edges = None
            ge = getattr(models[k], "graph_edges", None)
            if isinstance(ge, torch.Tensor) and ge.numel() > 0:
                edges = _unique_undirected_edges(ge.to(device=device, dtype=torch.long))
            if edges is None or edges.numel() == 0:
                edges = _capsule_edges_from_strokes(Sk, Nj=int(Pn.shape[0]))
            if edges.numel() == 0:
                # fallback: union of joint disks (no stroke info)
                if Pn.numel() == 0:
                    a_i = torch.zeros((1, 1, int(edge_res), int(edge_res)), device=device, dtype=torch.float32)
                else:
                    a_i = R.soft_union_disks_alpha(
                        Pn, Rn,
                        H=int(edge_res), W=int(edge_res),
                        sigma=float(sigma_R), chunk=int(chunk),
                    ).clamp(0.0, 1.0)
            else:
                i0 = edges[:, 0]
                i1 = edges[:, 1]
                a_i = soft_union_capsules_alpha(
                    Pn[i0], Pn[i1],
                    Rn[i0], Rn[i1],
                    H=int(edge_res), W=int(edge_res),
                    sigma=float(sigma_R), chunk=int(chunk),
                    fill_mode=capsule_fill_mode_l,
                ).clamp(0.0, 1.0)
        else:
            # legacy: sample disks along strokes
            if c_s.numel() == 0:
                a_i = torch.zeros((1, 1, int(edge_res), int(edge_res)), device=device, dtype=torch.float32)
            else:
                c_n = apply_canvas_normalize(c_s, src_center0, float(sN0), dst_center0)
                r_n = r_s * float(sN0)
                a_i = R.soft_union_disks_alpha(
                    c_n * sR, r_n * sR,
                    H=int(edge_res), W=int(edge_res),
                    sigma=float(sigma_R), chunk=int(chunk),
                ).clamp(0.0, 1.0)

        # ✅ per-letter close+fill（restore legacy soft-alpha close path）
        if int(char_close_radius) > 0:
            a_i = morph_close_border_safe(a_i, int(char_close_radius), border_keep_px=int(char_close_radius) + 1)
        if int(char_fill_recon_radius) > 0:
            a_i = soft_fill_holes_reconstruct(a_i, recon_radius=int(char_fill_recon_radius))

        a_letters_list.append(a_i)

        if a_letters is None:
            a_letters = a_i
        else:
            a_letters = 1.0 - (1.0 - a_letters) * (1.0 - a_i)

    if a_letters is None:
        a_letters = torch.zeros((1, 1, int(edge_res), int(edge_res)), device=device)

    # --- bridges alpha ---
    if bridge_centers.numel() > 0:
        bc_n = apply_canvas_normalize(bridge_centers, src_center0, float(sN0), dst_center0)
        br_n = bridge_radii * float(sN0)
        a_bridge = R.soft_union_disks_alpha(
            bc_n * sR, br_n * sR,
            H=int(edge_res), W=int(edge_res),
            sigma=float(sigma_R), chunk=int(chunk),
            weights=torch.ones_like(br_n),
        ).clamp(0.0, 1.0)
        a_word = 1.0 - (1.0 - a_letters) * (1.0 - a_bridge)
    else:
        a_bridge = torch.zeros_like(a_letters)
        a_word = a_letters

    # word-level envelope stage:
    # - legacy_close: original behavior (morph-close with border-safe)
    # - constrained_sdf: smooth outer bag with anchor-preserving constrained propagation
    if bag_mode == "constrained_sdf":
        out_r = int(bag_out_r) if int(bag_out_r) > 0 else int(word_close_radius)
        a_word = _build_constrained_bag_alpha(
            a_base=a_word,
            perP=perP,
            perS=perS,
            src_center0=src_center0,
            sN0=float(sN0),
            dst_center0=dst_center0,
            sR=float(sR),
            edge_res=int(edge_res),
            out_radius=int(max(0, out_r)),
            smooth_sigma=float(max(0.0, bag_sigma)),
            smooth_thr=float(bag_thr),
            anchor_radius=int(max(0, bag_anchor_r)),
            recon_iters=int(max(0, bag_recon_iters)),
            post_close_radius=int(max(0, bag_post_close_r)),
            fill_recon_radius=int(max(0, bag_fill_r)),
        )
    else:
        if int(word_close_radius) > 0:
            a_word = morph_close_border_safe(
                a_word, int(word_close_radius),
                border_keep_px=int(word_close_border_keep_px),
            )

    debug = {
        "a_bridge_only_11RR": a_bridge,
        "a_letters_list": a_letters_list,
        "perP_edge_list": perP_edge_list,
        "perS_list": perS_list,
        "word_bag_mode": str(bag_mode),
        "word_bag_out_radius": int(out_r if bag_mode == "constrained_sdf" else int(word_close_radius)),
        "capsule_fill_mode": str(capsule_fill_mode_l),
    }
    return a_word.clamp(0.0, 1.0), debug

import math
import torch

@torch.no_grad()
def fit_similarity_2d_umeyama(X: torch.Tensor, Y: torch.Tensor, eps: float = 1e-8):
    """
    Fit similarity transform Y ≈ s * X @ R + t
    X, Y: (N,2) in float32/float64
    Return: s (scalar), R (2,2), t (1,2)
    """
    assert X.ndim == 2 and Y.ndim == 2 and X.shape[1] == 2 and Y.shape[1] == 2
    X = X.to(dtype=torch.float64)
    Y = Y.to(dtype=torch.float64)

    N = X.shape[0]
    if N < 2:
        s = torch.tensor(1.0, device=X.device, dtype=torch.float64)
        R = torch.eye(2, device=X.device, dtype=torch.float64)
        t = (Y.mean(dim=0, keepdim=True) - X.mean(dim=0, keepdim=True))
        return s, R, t

    muX = X.mean(dim=0, keepdim=True)
    muY = Y.mean(dim=0, keepdim=True)
    Xc = X - muX
    Yc = Y - muY

    # covariance
    cov = (Xc.T @ Yc) / max(1.0, float(N))  # (2,2)

    # SVD
    U, S, Vh = torch.linalg.svd(cov)  # cov = U diag(S) Vh
    V = Vh.T

    # handle reflection: ensure det(R)=+1
    detUV = torch.det(U @ V.T)
    D = torch.diag(torch.tensor([1.0, 1.0], device=X.device, dtype=torch.float64))
    if detUV < 0:
        D[1, 1] = -1.0

    R = U @ D @ V.T  # (2,2)

    varX = (Xc * Xc).sum() / max(1.0, float(N))  # scalar (sum of variances over dims)
    if varX < eps:
        s = torch.tensor(1.0, device=X.device, dtype=torch.float64)
    else:
        s = (S * torch.diag(D)).sum() / varX  # trace(diag(S) D) / varX

    t = muY - s * (muX @ R)  # (1,2)

    return s, R, t


@torch.no_grad()
def similarity_inverse_apply(Y: torch.Tensor, s: torch.Tensor, R: torch.Tensor, t: torch.Tensor, eps: float = 1e-8):
    """
    Given Y ≈ s * X @ R + t, compute X_hat ≈ (Y - t) @ R^T / s
    Y: (N,2), t: (1,2)
    """
    s_val = float(s.item())
    s_val = max(s_val, eps)
    return (Y.to(dtype=torch.float64) - t) @ R.T / s_val


@torch.no_grad()
def _stats_1d(x: torch.Tensor):
    x = x.detach().flatten().to(dtype=torch.float64)
    if x.numel() == 0:
        return dict(mean=0.0, rms=0.0, p90=0.0, p95=0.0, p99=0.0, max=0.0, N=0)
    x_sorted, _ = torch.sort(x)
    N = x_sorted.numel()
    def q(p):
        idx = min(N - 1, max(0, int(math.floor(p * (N - 1)))))
        return float(x_sorted[idx].item())
    mean = float(x.mean().item())
    rms = float(torch.sqrt((x * x).mean()).item())
    return dict(mean=mean, rms=rms, p90=q(0.90), p95=q(0.95), p99=q(0.99), max=float(x.max().item()), N=int(N))


@torch.no_grad()
def print_range_log(tag: str, it_end: int, deltas_px: torch.Tensor):
    st = _stats_1d(deltas_px)
    print(f"[{tag}][it_end={it_end}] joints_canvas Δpx: "
          f"mean={st['mean']:.4f}  rms={st['rms']:.4f}  "
          f"p90={st['p90']:.4f}  p95={st['p95']:.4f}  p99={st['p99']:.4f}  "
          f"max={st['max']:.4f}  (N={st['N']})")


@torch.no_grad()
def topk_chars_by_max_delta(chars, Nj_list, deltas_px: torch.Tensor, k: int = 6):
    # split deltas by per-char Nj
    out = []
    off = 0
    for ch, Nj in zip(chars, Nj_list):
        d = deltas_px[off:off + Nj]
        off += Nj
        if d.numel() == 0:
            continue
        out.append((ch, float(d.max().item()), float(d.mean().item()), int(Nj)))
    out.sort(key=lambda x: x[1], reverse=True)
    out = out[:int(k)]
    print(f"[L2_RANGE] top{len(out)} chars by max Δpx:")
    for ch, mx, mn, Nj in out:
        print(f"  ch={ch!r}  max={mx:.4f}  mean={mn:.4f}  Nj={Nj}")

# ---------------- misc ----------------
@torch.no_grad()
def sanitize_joint_rlog(models: List[torch.nn.Module], log_min: float, log_max: float):
    for m in models:
        if hasattr(m, "joint_r_log"):
            m.joint_r_log.data = torch.nan_to_num(m.joint_r_log.data, nan=0.0, posinf=0.0, neginf=0.0)
            # m.joint_r_log.data.clamp_(float(log_min), float(log_max))

@torch.no_grad()
def _mul_param_grads(params: List[torch.nn.Parameter], factor: float):
    if factor == 1.0:
        return
    for p in params:
        if p is None or (not isinstance(p, torch.Tensor)) or (p.grad is None):
            continue
        p.grad.mul_(float(factor))


@torch.no_grad()
def _compute_fixed_norm_from_models_current_layout(
    models: List[SkeletonCharDeform],
    *,
    W: int,
    H: int,
    device: torch.device,
    samples_per_seg: int,
    bridge_samples: int,
    radius_boost: float,
    rlog_min: float,
    rlog_max: float,
    use_bridges: bool,
    tube_mode: str,
    norm_margin_px: float,
) -> Tuple[torch.Tensor, float, torch.Tensor]:
    per_centers, _, perP, perR, perS = collect_per_char_samples_canvas(
        models,
        W=int(W),
        H=int(H),
        device=device,
        samples_per_seg=int(samples_per_seg),
        rlog_min=float(rlog_min),
        rlog_max=float(rlog_max),
        do_samples=(str(tube_mode).lower() != "capsule"),
    )

    pts0 = [c for c in per_centers if c.numel() > 0]
    if len(pts0) == 0:
        pts0 = [pp for pp in perP if pp.numel() > 0]

    if bool(use_bridges):
        bc0, _ = collect_bridge_samples_canvas(
            models,
            perP=perP,
            perR=perR,
            perS=perS,
            bridge_samples=int(bridge_samples),
            tube_mode=str(tube_mode),
            radius_boost=float(radius_boost),
            device=device,
            use_bridges=True,
        )
        if bc0.numel() > 0:
            pts0.append(bc0)

    pts0 = torch.cat(pts0, dim=0) if pts0 else torch.zeros((0, 2), device=device)
    src_center0, sN0, dst_center0 = compute_canvas_fixed_norm_from_points(
        pts0,
        W=int(W),
        H=int(H),
        margin=float(norm_margin_px),
    )
    return src_center0, float(sN0), dst_center0


@torch.no_grad()
def auto_find_layout_pad_px_for_connectivity(
    models: List[SkeletonCharDeform],
    *,
    W: int,
    H: int,
    edge_res: int,
    sem_size: int,
    device: torch.device,
    pad_px_init: float,
    pad_px_min: float,
    pad_step_px: float,
    max_evals: int,
    samples_per_seg: int,
    sigma: float,
    chunk: int,
    bridge_samples: int,
    radius_boost: float,
    rlog_min: float,
    rlog_max: float,
    use_bridges: bool,
    tube_mode: str,
    capsule_fill_mode: str = "solid",
    char_close_radius: int,
    char_fill_recon_radius: int,
    word_close_radius: int,
    word_close_border_keep_px: int,
    edge_fill_recon_radius: int,
    seed_sigma: float,
    dilate_r: int,
    power: float,
    eps_target: float,
    use_multi_seed: bool,
    detach_center: bool,
    norm_margin_px: float,
    require_black_bridge: bool,
    black_thr: float,
    black_gain: float,
    multiline_text: str = "",
    debug_out_dir: str = "",
    multiline_micro_max_shrink_px: float = 1.5,
) -> Dict[str, Any]:
    def _shift_model_xy_by_px(mi: SkeletonCharDeform, dx_px: float, dy_px: float = 0.0):
        sbox = float(getattr(mi, "s_box", W))
        if hasattr(mi, "translate") and isinstance(mi.translate, torch.Tensor):
            mi.translate.data[0, 0] += float(dx_px) * (sbox / float(W))
            mi.translate.data[0, 1] += float(dy_px) * (sbox / float(W))

    def _parse_slots(text: str, n_models: int):
        toks = str(text).split()
        if len(toks) <= 1:
            return [], [], False
        lines_slots: List[List[Optional[int]]] = []
        model_idx = 0
        for t in toks:
            row: List[Optional[int]] = []
            for ch in t:
                if ch == "_":
                    row.append(None)
                elif ch.isspace():
                    continue
                else:
                    if model_idx >= n_models:
                        return [], [], False
                    row.append(int(model_idx))
                    model_idx += 1
            if len(row) <= 0:
                row = [None]
            lines_slots.append(row)
        if model_idx != n_models:
            return [], [], False
        return lines_slots, toks, True

    def _eval_connectivity(cur_models: List[SkeletonCharDeform]) -> Tuple[float, torch.Tensor, Dict[str, Any]]:
        fixed_norm = _compute_fixed_norm_from_models_current_layout(
            cur_models,
            W=int(W),
            H=int(H),
            device=device,
            samples_per_seg=int(samples_per_seg),
            bridge_samples=int(bridge_samples),
            radius_boost=float(radius_boost),
            rlog_min=float(rlog_min),
            rlog_max=float(rlog_max),
            use_bridges=bool(use_bridges),
            tube_mode=str(tube_mode),
            norm_margin_px=float(norm_margin_px),
        )
        a_word, dbg = build_word_alpha_edge_res_fixednorm(
            cur_models,
            W=int(W),
            H=int(H),
            edge_res=int(edge_res),
            device=device,
            fixed_norm=fixed_norm,
            samples_per_seg=int(samples_per_seg),
            sigma=float(sigma),
            chunk=int(chunk),
            bridge_samples=int(bridge_samples),
            radius_boost=float(radius_boost),
            rlog_min=float(rlog_min),
            rlog_max=float(rlog_max),
            tube_mode=str(tube_mode),
            capsule_fill_mode=str(capsule_fill_mode),
            use_bridges=bool(use_bridges),
            char_close_radius=int(_char_close_eff),
            char_fill_recon_radius=int(_char_fill_eff),
            word_close_radius=int(_word_close_eff),
            word_close_border_keep_px=int(word_close_border_keep_px),
        )
        a_fill = soft_fill_holes_reconstruct(a_word, recon_radius=int(_edge_fill_eff))
        fill_sem = downsample_avg(a_fill, int(sem_size))

        seed_override = None
        if bool(use_multi_seed):
            seed_override = _build_multi_seed_from_letters(
                dbg.get("a_letters_list", None) if isinstance(dbg, dict) else None,
                out_h=int(sem_size),
                out_w=int(sem_size),
                seed_sigma=float(seed_sigma),
                power=float(power),
            )
        fill_sem_eval = fill_sem
        if bool(require_black_bridge):
            fill_sem_eval = torch.sigmoid((fill_sem - float(black_thr)) * float(black_gain))

        L_single, _ = soft_connected_component_loss(
            fill_sem_eval,
            seed_sigma=float(seed_sigma),
            dilate_radius=int(dilate_r),
            iters=0,
            power=float(power),
            seed_override=seed_override,
            detach_center=bool(detach_center),
        )
        return float(L_single.detach().item()), a_fill, dbg

    def _hard_accept_from_dbg(a_word: torch.Tensor, dbg: Dict[str, Any]) -> Tuple[bool, Dict[str, float]]:
        a_letters = dbg.get("a_letters_list", None) if isinstance(dbg, dict) else None
        if not isinstance(a_letters, list) or len(a_letters) <= 0:
            return False, {"ok_conn": 0.0, "ok_overlap": 0.0, "overlap_mass": 0.0}

        # Rule A: pre-close letters must have zero overlap.
        overlap_mass = float(_letters_overlap_mass_soft(a_letters).detach().item())
        ok_overlap = bool(overlap_mass <= 1e-6)

        # Rule B: post-close connectivity from lower-left letter reaches all letters.
        m = (a_word[0, 0].detach().cpu().numpy() > 0.5)
        Hm, Wm = int(m.shape[0]), int(m.shape[1])

        boxes = []
        seeds = []
        for ai in a_letters:
            bi = (ai[0, 0].detach().cpu().numpy() > 0.5)
            ys, xs = np.where(bi)
            if len(xs) <= 0:
                boxes.append((1e9, -1e9, -1e9, 1e9))
                seeds.append(None)
                continue
            x0, x1 = float(xs.min()), float(xs.max())
            y0, y1 = float(ys.min()), float(ys.max())
            boxes.append((x0, x1, y0, y1))
            seeds.append((int(ys[0]), int(xs[0])))

        valid_ids = [i for i, sd in enumerate(seeds) if sd is not None]
        if len(valid_ids) == 0:
            return False, {"ok_conn": 0.0, "ok_overlap": float(int(ok_overlap)), "overlap_mass": overlap_mass}

        # lower-left letter: largest y1 (lower), tie by smallest x0 (left)
        anchor = min(valid_ids, key=lambda i: (-boxes[i][3], boxes[i][0]))

        from collections import deque
        vis = np.zeros((Hm, Wm), dtype=np.uint8)
        q = deque()
        sy, sx = seeds[anchor]
        if (0 <= sy < Hm) and (0 <= sx < Wm) and m[sy, sx]:
            q.append((sy, sx)); vis[sy, sx] = 1
        else:
            ys, xs = np.where(m)
            if len(xs) <= 0:
                return False, {"ok_conn": 0.0, "ok_overlap": float(int(ok_overlap)), "overlap_mass": overlap_mass}
            q.append((int(ys[0]), int(xs[0]))); vis[int(ys[0]), int(xs[0])] = 1

        while q:
            y, x = q.popleft()
            if y > 0 and (not vis[y-1, x]) and m[y-1, x]: vis[y-1, x]=1; q.append((y-1, x))
            if y+1 < Hm and (not vis[y+1, x]) and m[y+1, x]: vis[y+1, x]=1; q.append((y+1, x))
            if x > 0 and (not vis[y, x-1]) and m[y, x-1]: vis[y, x-1]=1; q.append((y, x-1))
            if x+1 < Wm and (not vis[y, x+1]) and m[y, x+1]: vis[y, x+1]=1; q.append((y, x+1))

        ok_conn = True
        for i in valid_ids:
            bi = (a_letters[i][0, 0].detach().cpu().numpy() > 0.5)
            if not bool((vis & bi).any()):
                ok_conn = False
                break

        ok = bool(ok_conn and ok_overlap)
        return ok, {
            "ok_conn": float(int(ok_conn)),
            "ok_overlap": float(int(ok_overlap)),
            "overlap_mass": float(overlap_mass),
        }

    def _find_line_pad(cur_models: List[SkeletonCharDeform], p0: float, pmin: float, step: float, n_eval_cap: int):
        cands = [p0]
        cur = p0
        for _ in range(max(0, n_eval_cap - 1)):
            cur = max(pmin, cur - step)
            if abs(cur - cands[-1]) < 1e-9:
                break
            cands.append(cur)
            if cur <= pmin + 1e-9:
                break

        pass_pad = None
        pass_loss = None
        best_loss = float("inf")
        for pv in cands:
            layout_word_centered_proportional(cur_models, W=int(W), H=int(H), pad_px=float(pv))
            align_word_center_vertical_translate_only(cur_models, W=int(W), H=int(H))
            lv, _, _ = _eval_connectivity(cur_models)
            if lv < best_loss:
                best_loss = lv
            if lv <= float(eps_target):
                pass_pad = float(pv)
                pass_loss = float(lv)
                break

        # keep micro-adjust semantics: if no pass, keep current pad (no forced shrink)
        final_pad = float(p0 if pass_pad is None else pass_pad)
        layout_word_centered_proportional(cur_models, W=int(W), H=int(H), pad_px=final_pad)
        align_word_center_vertical_translate_only(cur_models, W=int(W), H=int(H))
        final_loss = float(pass_loss if pass_loss is not None else best_loss)
        return final_pad, final_loss, int(len(cands)), int(pass_pad is not None)

    def _place_multiline_with_anchor(lines_slots: List[List[Optional[int]]], line_pads: List[float]):
        line_ids: List[List[int]] = []
        line_xstarts: List[Dict[int, float]] = []

        for li, slots in enumerate(lines_slots):
            ids = [int(v) for v in slots if v is not None]
            line_ids.append(ids)
            if len(ids) <= 0:
                line_xstarts.append({})
                continue

            widths: Dict[int, float] = {}
            for mi in ids:
                x0, x1, _, _ = _estimate_char_bbox_canvas_outline_first(models[mi], W=int(W), H=int(H))
                widths[mi] = max(0.0, float(x1) - float(x0))

            total = float(sum(widths[i] for i in ids) + float(line_pads[li]) * max(0, len(ids) - 1))
            left = 0.5 * (float(W) - total)
            x_by_slot: Dict[int, float] = {}
            cur = float(left)
            for sj, mi_opt in enumerate(slots):
                if mi_opt is None:
                    continue
                mi = int(mi_opt)
                x0, _, _, _ = _estimate_char_bbox_canvas_outline_first(models[mi], W=int(W), H=int(H))
                dx = float(cur - float(x0))
                _shift_model_xy_by_px(models[mi], dx, 0.0)
                x_by_slot[int(sj)] = float(cur)
                cur += float(widths[mi]) + float(line_pads[li])
            line_xstarts.append(x_by_slot)

        base_idx = -1
        for li, mp in enumerate(line_xstarts):
            if len(mp) > 0:
                base_idx = li
                break

        if base_idx >= 0:
            base_map = line_xstarts[base_idx]
            for li, slots in enumerate(lines_slots):
                if li == base_idx or len(line_ids[li]) <= 0:
                    continue
                anchor_slot = None
                for sj, mi_opt in enumerate(slots):
                    if mi_opt is not None and int(sj) in base_map:
                        anchor_slot = int(sj)
                        break
                if anchor_slot is None:
                    continue
                mi0 = int(next(v for j, v in enumerate(slots) if v is not None and int(j) == anchor_slot))
                x0, _, _, _ = _estimate_char_bbox_canvas_outline_first(models[mi0], W=int(W), H=int(H))
                dx_line = float(base_map[anchor_slot] - float(x0))
                for mi in line_ids[li]:
                    _shift_model_xy_by_px(models[mi], dx_line, 0.0)

        line_bbox = []
        line_heights = []
        for ids in line_ids:
            if len(ids) <= 0:
                line_bbox.append((0.0, 0.0, 0.0, float(H)))
                line_heights.append(float(H))
                continue
            xs0, xs1, ys0, ys1 = [], [], [], []
            for mi in ids:
                x0, x1, y0, y1 = _estimate_char_bbox_canvas_outline_first(models[mi], W=int(W), H=int(H))
                xs0.append(float(x0)); xs1.append(float(x1)); ys0.append(float(y0)); ys1.append(float(y1))
            y0l, y1l = float(min(ys0)), float(max(ys1))
            line_bbox.append((float(min(xs0)), float(max(xs1)), y0l, y1l))
            line_heights.append(max(0.0, y1l - y0l))

        gap = 0.0
        total_h = float(sum(line_heights) + gap * max(0, len(line_heights) - 1))
        y_top = 0.5 * (float(H) - total_h)
        centers = []
        cur = y_top
        for h in line_heights:
            centers.append(cur + 0.5 * h)
            cur += h + gap

        for ids, bb, yc in zip(line_ids, line_bbox, centers):
            if len(ids) <= 0:
                continue
            cy = 0.5 * (float(bb[2]) + float(bb[3]))
            dy = float(yc - cy)
            for mi in ids:
                _shift_model_xy_by_px(models[mi], 0.0, dy)

    p0 = float(max(0.0, pad_px_init))
    pmin = float(max(0.0, min(p0, pad_px_min)))
    step = float(max(1e-3, pad_step_px))
    n_eval_cap = int(max(1, max_evals))

    _char_close_eff = int(max(0, int(char_close_radius)))
    _char_fill_eff = int(max(0, int(char_fill_recon_radius)))
    _word_close_eff = int(max(0, int(word_close_radius)))
    _edge_fill_eff = int(max(0, int(edge_fill_recon_radius)))

    lines_slots, line_texts, is_multiline = _parse_slots(str(multiline_text).strip(), len(models))
    line_group_ids: List[List[int]] = []
    line_groups: List[List[SkeletonCharDeform]] = []
    if bool(is_multiline):
        for row in lines_slots:
            ids = [int(v) for v in row if v is not None]
            line_group_ids.append(ids)
            line_groups.append([models[i] for i in ids])

    if len(line_groups) <= 1:
        line_groups = []
        line_group_ids = []
        line_texts = []

    line_pads_final: List[float] = []
    line_losses_final: List[float] = []
    line_found_flags: List[int] = []
    total_evals = 0

    if len(line_groups) > 1:
        _pmin_micro = max(float(pmin), float(p0) - max(0.0, float(multiline_micro_max_shrink_px)))
        for lmods in line_groups:
            lp, ll, ne, fd = _find_line_pad(lmods, p0, _pmin_micro, step, n_eval_cap)
            line_pads_final.append(float(lp))
            line_losses_final.append(float(ll))
            line_found_flags.append(int(fd))
            total_evals += int(ne)
        _place_multiline_with_anchor(lines_slots, line_pads_final)
        loss_line_max_final = max(line_losses_final) if len(line_losses_final) > 0 else float("inf")
        found = int(all(int(v) == 1 for v in line_found_flags))
        pad_final = float(np.mean(np.asarray(line_pads_final, dtype=np.float32))) if len(line_pads_final) > 0 else float(p0)

        _, full_alpha_fill, full_dbg = _eval_connectivity(models)
        line_alpha_debug: List[torch.Tensor] = []
        _letters = full_dbg.get("a_letters_list", None) if isinstance(full_dbg, dict) else None
        for ids, lmods in zip(line_group_ids, line_groups):
            if isinstance(_letters, list) and len(ids) > 0:
                aa = torch.zeros_like(full_alpha_fill)
                for mi in ids:
                    if 0 <= int(mi) < len(_letters):
                        aa = torch.maximum(aa, _letters[int(mi)].to(device=aa.device, dtype=aa.dtype))
                line_alpha_debug.append(aa.detach())
            else:
                _, a_line_fill, _ = _eval_connectivity(lmods)
                line_alpha_debug.append(a_line_fill.detach())

        if len(str(debug_out_dir).strip()) > 0 and len(line_alpha_debug) > 0:
            _dbg_png = os.path.join(str(debug_out_dir), "auto_pad_multiline_debug.png")
            _full_for_dbg = full_alpha_fill
            _save_auto_pad_multiline_debug_panel(
                out_path=_dbg_png,
                full_alpha_11RR=_full_for_dbg,
                line_alpha_11RR_list=line_alpha_debug,
                line_texts=line_texts,
                line_losses=line_losses_final,
                eps_target=float(eps_target),
                pad_final=float(pad_final),
            )

        return {
            "found": int(found),
            "pad_init": float(p0),
            "pad_min": float(pmin),
            "pad_step": float(step),
            "pad_final": float(pad_final),
            "loss_final": float(loss_line_max_final),
            "loss_line_max_final": float(loss_line_max_final),
            "require_black_bridge": int(bool(require_black_bridge)),
            "black_thr": float(black_thr),
            "black_gain": float(black_gain),
            "eps_target": float(eps_target),
            "n_eval": int(total_evals),
            "multiline_lines": int(len(line_groups)),
            "line_losses_final": [float(v) for v in line_losses_final],
            "line_texts": [str(t) for t in line_texts],
            "line_pads_final": [float(v) for v in line_pads_final],
            "line_found_flags": [int(v) for v in line_found_flags],
            "accept_rule": "loss_le_eps",
        }

    lp, ll, ne, fd = _find_line_pad(models, p0, pmin, step, n_eval_cap)
    return {
        "found": int(fd),
        "pad_init": float(p0),
        "pad_min": float(pmin),
        "pad_step": float(step),
        "pad_final": float(lp),
        "loss_final": float(ll),
        "loss_line_max_final": float(ll),
        "require_black_bridge": int(bool(require_black_bridge)),
        "black_thr": float(black_thr),
        "black_gain": float(black_gain),
        "eps_target": float(eps_target),
        "n_eval": int(ne),
        "multiline_lines": 0,
        "line_losses_final": [],
        "line_texts": [],
        "line_pads_final": [],
        "line_found_flags": [],
        "accept_rule": "loss_le_eps",
    }


# ---------------- auto_close ----------------
@torch.no_grad()
def auto_find_word_close_radius(
    models: List[SkeletonCharDeform],
    *,
    W: int,
    H: int,
    edge_res: int,
    sem_size: int,
    device: torch.device,
    fixed_norm: Tuple[torch.Tensor, float, torch.Tensor],
    samples_per_seg: int,
    sigma: float,
    chunk: int,
    bridge_samples: int,
    radius_boost: float,
    rlog_min: float,
    rlog_max: float,
    use_bridges: bool,
    char_close_radius: int,
    char_fill_recon_radius: int,
    edge_fill_recon_radius: int,
    tube_mode: str = "samples",
    capsule_fill_mode: str = "solid",
    # connectedness params
    seed_sigma: float,
    dilate_r: int,
    power: float,
    eps_target: float,
    max_r: int,
    word_close_border_keep_px: int,
    use_multi_seed: bool = True,
    detach_center: bool = True,
) -> int:
    """
    搜索最小 word_close_radius，使 sem_alpha 的 disconnected mass < eps_target。
    """
    best = int(max_r)
    for r in range(int(max_r) + 1):
        a_word, dbg = build_word_alpha_edge_res_fixednorm(
            models,
            W=W, H=H, edge_res=edge_res,
            device=device, fixed_norm=fixed_norm,
            samples_per_seg=samples_per_seg,
            sigma=sigma, chunk=chunk,
            bridge_samples=bridge_samples,
            radius_boost=radius_boost,
            rlog_min=rlog_min, rlog_max=rlog_max,
            tube_mode=str(tube_mode),
            capsule_fill_mode=str(capsule_fill_mode),
            use_bridges=use_bridges,
            char_close_radius=char_close_radius,
            char_fill_recon_radius=char_fill_recon_radius,
            word_close_radius=r,
            word_close_border_keep_px=word_close_border_keep_px,
        )
        a_fill = soft_fill_holes_reconstruct(a_word, recon_radius=int(_edge_fill_eff))
        fill_sem = downsample_avg(a_fill, int(sem_size))
        single_seed_override = None
        if bool(use_multi_seed):
            single_seed_override = _build_multi_seed_from_letters(
                dbg.get("a_letters_list", None) if isinstance(dbg, dict) else None,
                out_h=int(sem_size),
                out_w=int(sem_size),
                seed_sigma=float(seed_sigma),
                power=float(power),
            )

        L_single, _ = soft_connected_component_loss(
            fill_sem,
            seed_sigma=float(seed_sigma),
            dilate_radius=int(dilate_r),
            iters=0,
            power=float(power),
            seed_override=single_seed_override,
            detach_center=bool(detach_center),
        )
        if float(L_single.item()) <= float(eps_target):
            best = int(r)
            break
    return best

# ---------------- gap: per-letter alpha (lightweight) ----------------
def build_letters_alpha_edge_res_fixednorm(
    models: List[SkeletonCharDeform],
    *,
    W: int,
    H: int,
    edge_res: int,
    device: torch.device,
    fixed_norm: Tuple[torch.Tensor, float, torch.Tensor],
    samples_per_seg: int,
    sigma: float,
    chunk: int,
    rlog_min: float,
    rlog_max: float,
    tube_mode: str = "samples",
    capsule_fill_mode: str = "solid",
    char_close_radius: int,
    char_fill_recon_radius: int,
) -> List[torch.Tensor]:
    """
    只构建每个字母的 alpha（带 per-letter close+fill），不做 bridges/word_close，供 gap 投影使用。
    返回 a_letters_list: List[(1,1,R,R)]
    """
    src_center0, sN0, dst_center0 = fixed_norm

    per_centers, per_radii, perP, perR, perS = collect_per_char_samples_canvas(
        models,
        W=W, H=H, device=device,
        samples_per_seg=int(samples_per_seg),
        rlog_min=float(rlog_min), rlog_max=float(rlog_max),
        do_samples=(str(tube_mode).lower() != "capsule"),
    )

    sR = float(edge_res) / float(W)
    sigma_R = float(sigma) * sR

    a_letters_list: List[torch.Tensor] = []
    tube_mode_l = str(tube_mode).lower()
    capsule_fill_mode_l = str(capsule_fill_mode).lower()
    for k, (c_s, r_s, Pk, Rk, Sk) in enumerate(zip(per_centers, per_radii, perP, perR, perS)):
        if tube_mode_l == "capsule":
            Pn = apply_canvas_normalize(Pk, src_center0, float(sN0), dst_center0) * sR
            Rn = (Rk * float(sN0)) * sR
            edges = None
            ge = getattr(models[k], "graph_edges", None)
            if isinstance(ge, torch.Tensor) and ge.numel() > 0:
                edges = _unique_undirected_edges(ge.to(device=device, dtype=torch.long))
            if edges is None or edges.numel() == 0:
                edges = _capsule_edges_from_strokes(Sk, Nj=int(Pn.shape[0]))
            if edges.numel() == 0:
                if Pn.numel() == 0:
                    a_i = torch.zeros((1, 1, int(edge_res), int(edge_res)), device=device, dtype=torch.float32)
                else:
                    a_i = R.soft_union_disks_alpha(
                        Pn, Rn,
                        H=int(edge_res), W=int(edge_res),
                        sigma=float(sigma_R), chunk=int(chunk),
                    ).clamp(0.0, 1.0)
            else:
                i0 = edges[:, 0]
                i1 = edges[:, 1]
                a_i = soft_union_capsules_alpha(
                    Pn[i0], Pn[i1],
                    Rn[i0], Rn[i1],
                    H=int(edge_res), W=int(edge_res),
                    sigma=float(sigma_R), chunk=int(chunk),
                    fill_mode=capsule_fill_mode_l,
                ).clamp(0.0, 1.0)
        else:
            if c_s.numel() == 0:
                a_i = torch.zeros((1, 1, int(edge_res), int(edge_res)), device=device, dtype=torch.float32)
            else:
                c_n = apply_canvas_normalize(c_s, src_center0, float(sN0), dst_center0)
                r_n = r_s * float(sN0)
                a_i = R.soft_union_disks_alpha(
                    c_n * sR, r_n * sR,
                    H=int(edge_res), W=int(edge_res),
                    sigma=float(sigma_R), chunk=int(chunk),
                ).clamp(0.0, 1.0)

        # per-letter close + fill
        if int(char_close_radius) > 0:
            a_i = morph_close_border_safe(a_i, int(char_close_radius), border_keep_px=int(char_close_radius) + 1)
        if int(char_fill_recon_radius) > 0:
            a_i = soft_fill_holes_reconstruct(a_i, recon_radius=int(char_fill_recon_radius))

        a_letters_list.append(a_i)

    return a_letters_list


def _ocr_snap_subsample_idx(n: int, max_pts: int, device: torch.device) -> torch.Tensor:
    if int(max_pts) <= 0 or int(n) <= int(max_pts):
        return torch.arange(int(n), device=device, dtype=torch.long)
    t = torch.linspace(0, float(n), steps=int(max_pts), device=device, dtype=torch.float32, requires_grad=False)
    idx = torch.clamp(t.floor().to(torch.long), min=0, max=max(0, int(n) - 1))
    return idx


@torch.no_grad()
def build_letters_alpha_outline_inline_fixednorm(
    models: List[SkeletonCharDeform],
    *,
    W: int,
    H: int,
    edge_res: int,
    device: torch.device,
    fixed_norm: Tuple[torch.Tensor, float, torch.Tensor],
    rlog_min: float,
    rlog_max: float,
    max_poly_pts: int = 256,
    spp: int = 1,
    seed: int = 0,
    even_odd: bool = True,
    post_close_radius: int = 0,
    post_fill_recon_radius: int = 0,
) -> List[torch.Tensor]:
    """
    Build per-letter alpha by rasterizing outline+inline polygons.
    This preserves counters/holes (e.g., 'a','e') when even_odd is enabled.
    """
    src_center0, sN0, dst_center0 = fixed_norm
    sR = float(edge_res) / float(max(1, int(W)))

    render_poly = getattr(R, "_render_alpha_from_polygons_cpu", None)
    if render_poly is None:
        raise RuntimeError("R._render_alpha_from_polygons_cpu is unavailable")

    a_letters_list: List[torch.Tensor] = []
    for m in models:
        try:
            out_xy, in_xy = m.outline_inline_canvas(rlog_min=float(rlog_min), rlog_max=float(rlog_max))
        except TypeError:
            out_xy, in_xy = m.outline_inline_canvas()

        polys: List[torch.Tensor] = []
        if isinstance(out_xy, torch.Tensor) and out_xy.ndim == 2 and out_xy.shape[-1] == 2:
            for s0, e0 in m.outline_strokes.tolist():
                s0 = int(s0); e0 = int(e0)
                if e0 - s0 < 3:
                    continue
                pts = out_xy[s0:e0]
                idx = _ocr_snap_subsample_idx(int(pts.shape[0]), int(max_poly_pts), device=pts.device)
                p = pts[idx]
                p = apply_canvas_normalize(p, src_center0, float(sN0), dst_center0) * sR
                polys.append(p)

        if isinstance(in_xy, torch.Tensor) and in_xy.ndim == 2 and in_xy.shape[-1] == 2:
            for s1, e1 in m.inline_strokes.tolist():
                s1 = int(s1); e1 = int(e1)
                if e1 - s1 < 3:
                    continue
                pts = in_xy[s1:e1]
                idx = _ocr_snap_subsample_idx(int(pts.shape[0]), int(max_poly_pts), device=pts.device)
                p = pts[idx]
                p = apply_canvas_normalize(p, src_center0, float(sN0), dst_center0) * sR
                polys.append(p)

        if len(polys) <= 0:
            a_i = torch.zeros((1, 1, int(edge_res), int(edge_res)), device=device, dtype=torch.float32)
        else:
            a_i = render_poly(
                polys,
                W=int(edge_res),
                H=int(edge_res),
                spp=int(max(1, int(spp))),
                seed=int(seed),
                even_odd_rule=bool(even_odd),
            ).to(device=device, dtype=torch.float32).clamp(0.0, 1.0)

        if int(post_close_radius) > 0:
            a_i = morph_close_border_safe(a_i, int(post_close_radius), border_keep_px=int(post_close_radius) + 1)
        if int(post_fill_recon_radius) > 0:
            a_i = soft_fill_holes_reconstruct(a_i, recon_radius=int(post_fill_recon_radius))

        a_letters_list.append(a_i)

    return a_letters_list


# ---------------- gap: overlap violation on adjacent letters ----------------
def gap_overlap_adjacent(
    a_letters_list: List[torch.Tensor],
    *,
    gap_px: int,
    thr: float = 0.45,
    gain: float = 20.0,
) -> torch.Tensor:
    """
    用“膨胀后的重叠”表达最小 gap：
      先把 alpha 硬化 -> dilate(gap//2) -> 相邻字母两两 overlap mean
    返回 o_gap: (K,) K=len-1
    """
    if len(a_letters_list) <= 1:
        if len(a_letters_list) == 0:
            return torch.zeros((0,), device="cpu")
        return torch.zeros((0,), device=a_letters_list[0].device)

    r = int(max(0, gap_px // 2))
    d_list = []
    for a in a_letters_list:
        # 硬化一点（但仍可微）
        ah = torch.sigmoid((a - float(thr)) * float(gain))
        dh = _dilate(ah, r) if r > 0 else ah
        d_list.append(dh)

    ovs = []
    for i in range(len(d_list) - 1):
        ovs.append((d_list[i] * d_list[i + 1]).mean())
    return torch.stack(ovs, dim=0)

@torch.no_grad()


def _save_init_layout_stage_debug_outline(
    models: List[SkeletonCharDeform],
    *,
    W: int,
    H: int,
    edge_res: int,
    device: torch.device,
    samples_per_seg: int,
    bridge_samples: int,
    radius_boost: float,
    rlog_min: float,
    rlog_max: float,
    use_bridges: bool,
    tube_mode: str,
    norm_margin_px: float,
    out_png: str,
):
    try:
        fixed_norm = _compute_fixed_norm_from_models_current_layout(
            models,
            W=int(W),
            H=int(H),
            device=device,
            samples_per_seg=int(samples_per_seg),
            bridge_samples=int(bridge_samples),
            radius_boost=float(radius_boost),
            rlog_min=float(rlog_min),
            rlog_max=float(rlog_max),
            use_bridges=bool(use_bridges),
            tube_mode=str(tube_mode),
            norm_margin_px=float(norm_margin_px),
        )
        a_letters = build_letters_alpha_outline_inline_fixednorm(
            models,
            W=int(W),
            H=int(H),
            edge_res=int(edge_res),
            device=device,
            fixed_norm=fixed_norm,
            rlog_min=float(rlog_min),
            rlog_max=float(rlog_max),
            max_poly_pts=256,
            spp=1,
            seed=0,
            even_odd=True,
            post_close_radius=0,
            post_fill_recon_radius=0,
        )
        if isinstance(a_letters, list) and len(a_letters) > 0:
            a_union = torch.stack([a[0, 0] for a in a_letters], dim=0).max(dim=0).values.clamp(0.0, 1.0)
        else:
            a_union = torch.zeros((int(edge_res), int(edge_res)), device=device, dtype=torch.float32)
        rgba = torch.cat([
            torch.zeros(int(edge_res), int(edge_res), 3, device=device),
            a_union.unsqueeze(-1),
        ], dim=-1).clamp(0.0, 1.0)
        save_composite_rgba(rgba, out_png)
    except Exception as _e:
        print(f"[init_layout_debug] save failed: {type(_e).__name__}: {_e}")


def _save_auto_pad_multiline_debug_panel(
    *,
    out_path: str,
    full_alpha_11RR: torch.Tensor,
    line_alpha_11RR_list: List[torch.Tensor],
    line_texts: List[str],
    line_losses: List[float],
    eps_target: float,
    pad_final: float,
):
    try:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        R = int(full_alpha_11RR.shape[-1])

        rows: List[Image.Image] = []
        full_np = (full_alpha_11RR[0, 0].detach().cpu().clamp(0.0, 1.0).numpy() * 255.0).astype(np.uint8)
        full_im = Image.fromarray(full_np, mode='L').convert('RGB')

        hdr_h = 24
        row_h = 24 + R + 8
        panel_w = max(int(R), 640)
        panel_h = hdr_h + row_h * (1 + len(line_alpha_11RR_list)) + 8
        panel = Image.new('RGB', (panel_w, panel_h), (255, 255, 255))
        dr = ImageDraw.Draw(panel)

        dr.text((8, 6), f"auto_pad multiline report | eps={float(eps_target):.6f} | pad={float(pad_final):.3f}", fill=(0, 0, 0))

        y = hdr_h
        dr.text((8, y), "full word", fill=(0, 0, 0))
        panel.paste(full_im, (8, y + 20))
        y += row_h

        for i, a_line in enumerate(line_alpha_11RR_list):
            ln = (a_line[0, 0].detach().cpu().clamp(0.0, 1.0).numpy() * 255.0).astype(np.uint8)
            im = Image.fromarray(ln, mode='L').convert('RGB')
            txt = line_texts[i] if i < len(line_texts) else f"line_{i+1}"
            lv = float(line_losses[i]) if i < len(line_losses) else float('nan')
            ok = (lv <= float(eps_target)) if np.isfinite(lv) else False
            dr.text((8, y), f"line {i+1}: token='{txt}'  loss={lv:.6f}  pass={int(ok)}", fill=(0, 0, 0))
            panel.paste(im, (8, y + 20))
            y += row_h

        panel.save(out_path)
    except Exception as _e:
        print(f"[auto_pad_debug] save failed: {type(_e).__name__}: {_e}")

def auto_pad_adjacent_contact_mean(
    a_letters_list: List[torch.Tensor],
    *,
    thr: float = 0.45,
    gain: float = 20.0,
    dilate_px: int = 1,
) -> torch.Tensor:
    """
    Adjacent-letter contact proxy for auto-pad:
    harden per-letter alpha, optional small dilation, then measure adjacent overlap mean.
    """
    if len(a_letters_list) <= 1:
        if len(a_letters_list) == 0:
            return torch.zeros((0,), device="cpu")
        return torch.zeros((0,), device=a_letters_list[0].device)

    r = int(max(0, dilate_px))
    d_list = []
    for a in a_letters_list:
        ah = torch.sigmoid((a - float(thr)) * float(gain))
        dh = _dilate(ah, r) if r > 0 else ah
        d_list.append(dh)

    ovs = []
    for i in range(len(d_list) - 1):
        ovs.append((d_list[i] * d_list[i + 1]).mean())
    return torch.stack(ovs, dim=0)


# ---------------- gap: projection step (translate-only) ----------------
def gap_project_translate_only(
    models: List[SkeletonCharDeform],
    translate_params: List[torch.nn.Parameter],
    *,
    W: int,
    H: int,
    edge_res: int,
    device: torch.device,
    fixed_norm: Tuple[torch.Tensor, float, torch.Tensor],
    samples_per_seg: int,
    sigma: float,
    chunk: int,
    rlog_min: float,
    rlog_max: float,
    char_close_radius: int,
    char_fill_recon_radius: int,
    gap_px: int,
    gap_eps: float,
    gap_thr: float,
    gap_gain: float,
    proj_steps: int,
    proj_lr_px: float,
    proj_max_step_px: float,
    s_box_ref: float,
) -> Dict[str, float]:
    """
    在 optimizer.step() 之后做 1~2 次“投影修正”：
    - 只更新 translate（不碰 joint/affine）
    - 直到 o_gap <= gap_eps 或用完 proj_steps
    返回日志：o_before/o_after/steps_used
    """
    out = {"o_before": 0.0, "o_after": 0.0, "steps_used": 0.0}
    if int(gap_px) <= 0 or int(proj_steps) <= 0 or len(translate_params) == 0 or len(models) <= 1:
        return out

    # 把“像素步长”转成 translate 的 glyph 单位（与你 layout 里 dx_glyph 的换算一致）
    lr_glyph = float(proj_lr_px) * (float(s_box_ref) / float(W))
    max_step_glyph = float(proj_max_step_px) * (float(s_box_ref) / float(W)) if float(proj_max_step_px) > 0 else 0.0

    o_before = 0.0
    o_after = 0.0
    steps_used = 0

    for k in range(int(proj_steps)):
        a_letters_list = build_letters_alpha_edge_res_fixednorm(
            models,
            W=int(W), H=int(H), edge_res=int(edge_res),
            device=device, fixed_norm=fixed_norm,
            samples_per_seg=int(samples_per_seg),
            sigma=float(sigma), chunk=int(chunk),
            rlog_min=float(rlog_min), rlog_max=float(rlog_max),
            char_close_radius=int(_char_close_eff),
            char_fill_recon_radius=int(_char_fill_eff),
        )

        o_gap = gap_overlap_adjacent(
            a_letters_list,
            gap_px=int(gap_px),
            thr=float(gap_thr),
            gain=float(gap_gain),
        )

        o_max = float(o_gap.max().detach().item()) if o_gap.numel() > 0 else 0.0
        if k == 0:
            o_before = o_max

        # 已满足约束
        if (o_gap.numel() == 0) or (o_max <= float(gap_eps)):
            o_after = o_max
            steps_used = k
            break

        # hinge 违反量
        cp = F.relu(o_gap - float(gap_eps))
        L = (cp * cp).sum()

        grads = torch.autograd.grad(
            L,
            translate_params,
            retain_graph=False,
            create_graph=False,
            allow_unused=True,
        )

        with torch.no_grad():
            for p, g in zip(translate_params, grads):
                if g is None:
                    continue
                gn = g.norm().clamp(min=1e-6)
                step = lr_glyph * (g / gn)

                if max_step_glyph > 0:
                    step = step.clamp(min=-max_step_glyph, max=max_step_glyph)

                p.add_(-step)

        # 下一轮会重新算 o_gap
        o_after = o_max
        steps_used = k + 1

    # 最终再算一次 o_after（确保“after”是投影后的）
    a_letters_list = build_letters_alpha_edge_res_fixednorm(
        models,
        W=int(W), H=int(H), edge_res=int(edge_res),
        device=device, fixed_norm=fixed_norm,
        samples_per_seg=int(samples_per_seg),
        sigma=float(sigma), chunk=int(chunk),
        rlog_min=float(rlog_min), rlog_max=float(rlog_max),
        char_close_radius=int(_char_close_eff),
        char_fill_recon_radius=int(_char_fill_eff),
    )
    o_gap = gap_overlap_adjacent(
        a_letters_list, gap_px=int(gap_px),
        thr=float(gap_thr), gain=float(gap_gain),
    )
    o_after = float(o_gap.max().detach().item()) if o_gap.numel() > 0 else 0.0

    out["o_before"] = float(o_before)
    out["o_after"] = float(o_after)
    out["steps_used"] = float(steps_used)
    return out
def _canvas_shift_px_to_translate_glyph(m: SkeletonCharDeform, dx_px: float, dy_px: float, *, W: int) -> Tuple[float, float]:
    """
    把 canvas 像素位移 (dx_px, dy_px) 换算成 translate 的 glyph 单位增量。
    注意 y 方向受 flip_y 影响：flip_y=True 时 canvas 的 +dy 往下，对应 glyph 的 -dy。
    """
    s_box = float(getattr(m, "s_box", 1.0))
    dx_g = float(dx_px) * (s_box / float(W))
    dy_g = float(dy_px) * (s_box / float(W))
    if bool(getattr(m, "flip_y", True)):
        dy_g = -dy_g
    return dx_g, dy_g


@torch.no_grad()
def project_word_bbox_into_canvas_translate_only(
    models: List[SkeletonCharDeform],
    *,
    W: int,
    H: int,
    margin_px: float,
) -> Dict[str, float]:
    """
    Hard constraint: keep the whole word inside canvas [margin, W-1-margin] × [margin, H-1-margin].

    Behavior:
      - If the word bbox is oversize, first SHRINK the whole word (uniform) and (optionally) its layout
        instead of teleporting to center.
      - Then apply minimal translate clamp (no forced centering when it already fits).

    This avoids the failure mode: translate-only + hard-centering => all words collapse to canvas center.
    """
    if len(models) == 0:
        return {"dx_px": 0.0, "dy_px": 0.0, "scale": 1.0, "ok": 1.0}

    lo_x = float(margin_px)
    hi_x = float(W - 1) - float(margin_px)
    lo_y = float(margin_px)
    hi_y = float(H - 1) - float(margin_px)
    avail_w = max(1.0, hi_x - lo_x)
    avail_h = max(1.0, hi_y - lo_y)

    extra_shrink = 0.995
    min_scale = 0.25
    scale_layout = True

    def _word_bbox():
        xs0, xs1, ys0, ys1 = [], [], [], []
        for m in models:
            x0, x1, y0, y1 = _estimate_char_bbox_canvas_outline_first(m, W=int(W), H=int(H))
            xs0.append(float(x0)); xs1.append(float(x1))
            ys0.append(float(y0)); ys1.append(float(y1))
        x0 = float(min(xs0)); x1 = float(max(xs1))
        y0 = float(min(ys0)); y1 = float(max(ys1))
        bw = max(1e-6, x1 - x0)
        bh = max(1e-6, y1 - y0)
        cx = 0.5 * (x0 + x1)
        cy = 0.5 * (y0 + y1)
        return x0, x1, y0, y1, bw, bh, cx, cy

    # ---------- (A) oversize -> shrink word instead of hard-centering ----------
    scale_total = 1.0
    x0, x1, y0, y1, bw, bh, cx, cy = _word_bbox()
    if (bw > avail_w + 1e-6) or (bh > avail_h + 1e-6):
        sx = avail_w / max(1e-6, bw)
        sy = avail_h / max(1e-6, bh)
        s = float(min(1.0, sx, sy) * float(extra_shrink))
        s = float(max(s, float(min_scale)))
        if s < 0.999999:
            # record pre centers for layout scaling
            c_word0 = (float(cx), float(cy))
            g_cent0 = []
            for m in models:
                x0m, x1m, y0m, y1m = _estimate_char_bbox_canvas_outline_first(m, W=int(W), H=int(H))
                g_cent0.append((0.5 * (float(x0m) + float(x1m)), 0.5 * (float(y0m) + float(y1m))))

            # scale shapes
            for m in models:
                if hasattr(m, "log_scale_xy") and isinstance(m.log_scale_xy, torch.Tensor) and m.log_scale_xy.numel() >= 2:
                    m.log_scale_xy.data[0, 0] += float(math.log(max(1e-8, s)))
                    m.log_scale_xy.data[0, 1] += float(math.log(max(1e-8, s)))
                elif hasattr(m, "log_scale") and isinstance(m.log_scale, torch.Tensor) and m.log_scale.numel() == 1:
                    m.log_scale.data[0] += float(math.log(max(1e-8, s)))

            # scale layout (move glyph centers toward word center)
            if bool(scale_layout):
                x0, x1, y0, y1, bw, bh, cx, cy = _word_bbox()
                c_word1 = (float(cx), float(cy))
                for m, (cgx0, cgy0) in zip(models, g_cent0):
                    tgt_x = c_word0[0] + float(s) * (float(cgx0) - c_word0[0])
                    tgt_y = c_word0[1] + float(s) * (float(cgy0) - c_word0[1])
                    # current center after scaling
                    x0m, x1m, y0m, y1m = _estimate_char_bbox_canvas_outline_first(m, W=int(W), H=int(H))
                    cgx1 = 0.5 * (float(x0m) + float(x1m))
                    cgy1 = 0.5 * (float(y0m) + float(y1m))
                    dx_px = float(tgt_x - cgx1)
                    dy_px = float(tgt_y - cgy1)
                    if abs(dx_px) > 1e-6 or abs(dy_px) > 1e-6:
                        dx_g, dy_g = _canvas_shift_px_to_translate_glyph(m, dx_px, dy_px, W=int(W))
                        if hasattr(m, "translate") and isinstance(m.translate, torch.Tensor):
                            m.translate.data[0, 0] += float(dx_g)
                            m.translate.data[0, 1] += float(dy_g)

            scale_total *= float(s)

    # ---------- (B) minimal translate clamp (no forced centering if it already fits) ----------
    x0, x1, y0, y1, bw, bh, cx, cy = _word_bbox()
    dx_px = 0.0
    dy_px = 0.0

    if bw <= avail_w + 1e-6:
        if x0 < lo_x:
            dx_px = lo_x - x0
        elif x1 > hi_x:
            dx_px = hi_x - x1
    else:
        # still oversize: keep center inside as best effort
        if cx < lo_x:
            dx_px = lo_x - cx
        elif cx > hi_x:
            dx_px = hi_x - cx

    if bh <= avail_h + 1e-6:
        if y0 < lo_y:
            dy_px = lo_y - y0
        elif y1 > hi_y:
            dy_px = hi_y - y1
    else:
        if cy < lo_y:
            dy_px = lo_y - cy
        elif cy > hi_y:
            dy_px = hi_y - cy

    if abs(dx_px) > 1e-9 or abs(dy_px) > 1e-9:
        for m in models:
            if not (hasattr(m, "translate") and isinstance(m.translate, torch.Tensor)):
                continue
            dx_g, dy_g = _canvas_shift_px_to_translate_glyph(m, dx_px, dy_px, W=int(W))
            m.translate.data[0, 0] += float(dx_g)
            m.translate.data[0, 1] += float(dy_g)

    # ---------- ok ----------
    x0, x1, y0, y1, bw, bh, cx, cy = _word_bbox()
    ok = 1.0
    if (x0 < lo_x - 1e-3) or (x1 > hi_x + 1e-3) or (y0 < lo_y - 1e-3) or (y1 > hi_y + 1e-3):
        ok = 0.0

    return {"dx_px": float(dx_px), "dy_px": float(dy_px), "scale": float(scale_total), "ok": float(ok)}


@torch.no_grad()
def fit_layout_bbox_into_canvas_geometry_only(
    models: List[SkeletonCharDeform],
    *,
    W: int,
    H: int,
    margin_px: float,
    min_scale: float = 0.60,
    extra_shrink: float = 0.995,
) -> Dict[str, float]:
    if len(models) == 0:
        return {"dx_px": 0.0, "dy_px": 0.0, "scale": 1.0, "ok": 1.0}

    lo_x = float(margin_px)
    hi_x = float(W - 1) - float(margin_px)
    lo_y = float(margin_px)
    hi_y = float(H - 1) - float(margin_px)
    avail_w = max(1.0, hi_x - lo_x)
    avail_h = max(1.0, hi_y - lo_y)

    def _word_bbox():
        xs0, xs1, ys0, ys1 = [], [], [], []
        for m in models:
            x0, x1, y0, y1 = _estimate_char_bbox_canvas_outline_first(m, W=int(W), H=int(H))
            xs0.append(float(x0)); xs1.append(float(x1))
            ys0.append(float(y0)); ys1.append(float(y1))
        x0 = float(min(xs0)); x1 = float(max(xs1))
        y0 = float(min(ys0)); y1 = float(max(ys1))
        bw = max(1e-6, x1 - x0)
        bh = max(1e-6, y1 - y0)
        cx = 0.5 * (x0 + x1)
        cy = 0.5 * (y0 + y1)
        return x0, x1, y0, y1, bw, bh, cx, cy

    scale_total = 1.0
    x0, x1, y0, y1, bw, bh, cx, cy = _word_bbox()
    if (bw > avail_w + 1e-6) or (bh > avail_h + 1e-6):
        sx = avail_w / max(1e-6, bw)
        sy = avail_h / max(1e-6, bh)
        s = float(min(1.0, sx, sy) * float(extra_shrink))
        s = float(max(float(min_scale), s))
        if s < 0.999999:
            g_cent0 = []
            for m in models:
                x0m, x1m, y0m, y1m = _estimate_char_bbox_canvas_outline_first(m, W=int(W), H=int(H))
                g_cent0.append((0.5 * (float(x0m) + float(x1m)), 0.5 * (float(y0m) + float(y1m))))

            for m, (gx0, gy0) in zip(models, g_cent0):
                gx1 = float(cx + (gx0 - cx) * s)
                gy1 = float(cy + (gy0 - cy) * s)
                dx_px = float(gx1 - gx0)
                dy_px = float(gy1 - gy0)
                dx_g, dy_g = _canvas_shift_px_to_translate_glyph(m, dx_px, dy_px, W=int(W))
                if hasattr(m, "translate") and isinstance(m.translate, torch.Tensor):
                    m.translate.data[0, 0] += float(dx_g)
                    m.translate.data[0, 1] += float(dy_g)
            scale_total *= float(s)

    x0, x1, y0, y1, bw, bh, cx, cy = _word_bbox()
    dx_px = 0.0
    if x0 < lo_x:
        dx_px = lo_x - x0
    elif x1 > hi_x:
        dx_px = hi_x - x1

    dy_px = 0.0
    if y0 < lo_y:
        dy_px = lo_y - y0
    elif y1 > hi_y:
        dy_px = hi_y - y1

    if abs(dx_px) > 1e-9 or abs(dy_px) > 1e-9:
        for m in models:
            if not (hasattr(m, "translate") and isinstance(m.translate, torch.Tensor)):
                continue
            dx_g, dy_g = _canvas_shift_px_to_translate_glyph(m, dx_px, dy_px, W=int(W))
            m.translate.data[0, 0] += float(dx_g)
            m.translate.data[0, 1] += float(dy_g)

    x0, x1, y0, y1, bw, bh, cx, cy = _word_bbox()
    ok = 1.0
    if (x0 < lo_x - 1e-3) or (x1 > hi_x + 1e-3) or (y0 < lo_y - 1e-3) or (y1 > hi_y + 1e-3):
        ok = 0.0

    return {"dx_px": float(dx_px), "dy_px": float(dy_px), "scale": float(scale_total), "ok": float(ok)}

def _overlay_blur_under_result(
    rgba_result: torch.Tensor,         # (H,W,4)  result/both/proxy
    sem_alpha_1x1ss: torch.Tensor,     # (1,1,S,S)  blur alpha in [0,1]
    *,
    H: int,
    W: int,
    blur_opacity: float = 0.25,        # 越大 blur 越明显
    blur_gray: float = 0.75,           # 0=黑 1=白（建议 0.7~0.85）
    blur_outside_only: bool = False,   # True: blur 仅显示在前景外侧
) -> torch.Tensor:
    """
    生成一张 (H,W,4) 的 combine：底层白底 + 浅灰 blur，再把 result 盖上去。
    输出 alpha=1（方便直接对比，不透明白底）。
    """
    dev = rgba_result.device
    dtype = rgba_result.dtype

    # upsample blur alpha to (H,W)
    a_blur = F.interpolate(
        sem_alpha_1x1ss, size=(H, W), mode="bilinear", align_corners=False
    )[0, 0].clamp(0.0, 1.0)  # (H,W)

    # result alpha (straight alpha)
    rgb_top = rgba_result[..., 0:3].clamp(0.0, 1.0)
    a_top = rgba_result[..., 3:4].clamp(0.0, 1.0)

    # optional: avoid dark halo crossing into foreground boundaries
    if bool(blur_outside_only):
        a_blur = a_blur * (1.0 - a_top[..., 0])

    # blur layer on white background: white -> gray inside mask
    # rgb_bg = (1 - t)*white + t*gray, where t = blur_opacity * a_blur
    t = (float(blur_opacity) * a_blur).clamp(0.0, 1.0)  # (H,W)
    gray = torch.full((H, W), float(blur_gray), device=dev, dtype=dtype)
    rgb_bg = (1.0 - t) + t * gray  # (H,W), since white=1
    rgb_bg = rgb_bg.unsqueeze(-1).repeat(1, 1, 3)  # (H,W,3)

    rgb_out = rgb_top * a_top + rgb_bg * (1.0 - a_top)
    a_out = torch.ones((H, W, 1), device=dev, dtype=dtype)

    return torch.cat([rgb_out, a_out], dim=-1)
def _safe_inverse_2x2(M: torch.Tensor, eps: float = 1e-10) -> torch.Tensor:
    det = M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]
    if float(abs(det).item()) < eps:
        M = M + eps * torch.eye(2, device=M.device, dtype=M.dtype)
    return torch.inverse(M)


def _sigma_min_2x2(M: torch.Tensor) -> float:
    svals = torch.linalg.svdvals(M.to(dtype=torch.float64))
    return float(torch.min(svals).item())


def _damped_pinv_2x2(M: torch.Tensor, lam: float, eps: float = 1e-10) -> torch.Tensor:
    lam = max(float(lam), 0.0)
    I = torch.eye(2, device=M.device, dtype=M.dtype)
    A = M @ M.t()
    if lam > 0.0:
        A = A + lam * I
    else:
        A = A + float(eps) * I
    A_inv = _safe_inverse_2x2(A, eps=float(eps))
    return M.t() @ A_inv


def _affine_J_from_model(m) -> torch.Tensor:
    device = m.joint_xy.device
    log_scale = (m.log_scale.detach().view(1) if hasattr(m, "log_scale") else torch.zeros((1,), device=device))
    log_sxy = (m.log_scale_xy.detach().view(1, 2) if hasattr(m, "log_scale_xy") else torch.zeros((1, 2), device=device))
    th = (m.theta.detach().view(1) if hasattr(m, "theta") else torch.zeros((1,), device=device))

    scalar = torch.exp(log_scale)[0]
    sxy = torch.exp(log_sxy)[0]  # (2,)
    S = scalar * sxy             # (2,)

    cos_t = torch.cos(th)[0]
    sin_t = torch.sin(th)[0]
    R = torch.stack(
        [torch.stack([cos_t, -sin_t]),
         torch.stack([sin_t,  cos_t])],
        dim=0
    ).to(device=device, dtype=torch.float32)

    J = torch.diag(S.to(dtype=torch.float32)) @ R  # (2,2)
    return J


def _unique_undirected_edges(e: torch.Tensor) -> torch.Tensor:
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

def solve_smooth_graph(R: torch.Tensor, edges: torch.Tensor, *, lam: float, eps_diag: float = 1e-6, solve_cpu: bool = True) -> torch.Tensor:
    # X = argmin ||X-R||^2 + lam * sum_e ||Xi-Xj||^2  => (I + lam L)X = R
    assert R.ndim == 2 and R.shape[1] == 2
    N = int(R.shape[0])
    if N == 0 or lam <= 0.0 or edges is None or edges.numel() == 0:
        return R

    dev = R.device
    e = _unique_undirected_edges(edges).to(torch.long).to(device=dev)
    if e.numel() == 0:
        return R
    i = e[:, 0]
    j = e[:, 1]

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

def _build_polyline_edges_from_strokes(joint_strokes: torch.Tensor):
    S = joint_strokes.detach().cpu().long().reshape(-1, 2)
    edges = []
    sid = []
    lid = []
    for k, (s, e) in enumerate(S.tolist()):
        s = int(s); e = int(e)
        if e - s < 2:
            continue
        le = 0
        for j in range(s, e - 1):
            edges.append((j, j + 1))
            sid.append(k)
            lid.append(le)
            le += 1
    dev = joint_strokes.device
    if len(edges) == 0:
        return (torch.zeros((0, 2), dtype=torch.long, device=dev),
                torch.zeros((0,), dtype=torch.long, device=dev),
                torch.zeros((0,), dtype=torch.long, device=dev))
    return (torch.tensor(edges, dtype=torch.long, device=dev),
            torch.tensor(sid, dtype=torch.long, device=dev),
            torch.tensor(lid, dtype=torch.long, device=dev))

def _edges_from_model_for_selfcoll(m):
    dev = m.joint_xy.device
    ge = getattr(m, "graph_edges", None)
    if isinstance(ge, torch.Tensor) and ge.numel() > 0:
        e = _unique_undirected_edges(ge.to(device=dev, dtype=torch.long))
        sid = torch.full((e.shape[0],), -1, dtype=torch.long, device=dev)
        lid = torch.arange(e.shape[0], dtype=torch.long, device=dev)
        return e, sid, lid
    if (hasattr(m, "joint_strokes")) and (m.joint_strokes is not None) and (m.joint_strokes.numel() > 0):
        return _build_polyline_edges_from_strokes(m.joint_strokes.to(device=dev))
    return (torch.zeros((0, 2), dtype=torch.long, device=dev),
            torch.zeros((0,), dtype=torch.long, device=dev),
            torch.zeros((0,), dtype=torch.long, device=dev))

def _precompute_selfcoll_pairs_for_model(m, *, near_k: int = 2, max_pairs: int = 4000):
    edges, sid, lid = _edges_from_model_for_selfcoll(m)
    E = int(edges.shape[0])
    dev = m.joint_xy.device
    if E <= 1:
        m._sc_edges = edges
        m._sc_pair_a = torch.zeros((0,), dtype=torch.long, device=dev)
        m._sc_pair_b = torch.zeros((0,), dtype=torch.long, device=dev)
        return

    ea, eb = [], []
    edges_cpu = edges.detach().cpu().numpy()
    sid_cpu = sid.detach().cpu().numpy()
    lid_cpu = lid.detach().cpu().numpy()

    for i in range(E):
        a0, a1 = int(edges_cpu[i, 0]), int(edges_cpu[i, 1])
        for j in range(i + 1, E):
            b0, b1 = int(edges_cpu[j, 0]), int(edges_cpu[j, 1])
            # share endpoint -> skip
            if (a0 == b0) or (a0 == b1) or (a1 == b0) or (a1 == b1):
                continue
            # same stroke & near -> skip
            if int(sid_cpu[i]) >= 0 and int(sid_cpu[j]) >= 0:
                if int(sid_cpu[i]) == int(sid_cpu[j]) and abs(int(lid_cpu[i]) - int(lid_cpu[j])) <= int(near_k):
                    continue
            ea.append(i); eb.append(j)

    if len(ea) == 0:
        m._sc_edges = edges
        m._sc_pair_a = torch.zeros((0,), dtype=torch.long, device=dev)
        m._sc_pair_b = torch.zeros((0,), dtype=torch.long, device=dev)
        return

    pa = torch.tensor(ea, dtype=torch.long, device=dev)
    pb = torch.tensor(eb, dtype=torch.long, device=dev)
    if int(max_pairs) > 0 and pa.numel() > int(max_pairs):
        idx = torch.randperm(pa.numel(), device=dev)[: int(max_pairs)]
        pa = pa[idx]; pb = pb[idx]

    m._sc_edges = edges
    m._sc_pair_a = pa
    m._sc_pair_b = pb

def _segseg_closest_st(p0, p1, q0, q1, eps: float = 1e-8):
    # returns s,t, cp,cq, dist
    u = p1 - p0
    v = q1 - q0
    w = p0 - q0
    a = (u * u).sum(dim=-1)
    b = (u * v).sum(dim=-1)
    c = (v * v).sum(dim=-1)
    d = (u * w).sum(dim=-1)
    e = (v * w).sum(dim=-1)

    denom = a * c - b * b
    denom = torch.where(denom.abs() < eps, denom.sign() * eps + eps, denom)

    s = (b * e - c * d) / denom
    t = (a * e - b * d) / denom
    s = s.clamp(0.0, 1.0)
    t = t.clamp(0.0, 1.0)

    cp = p0 + s[..., None] * u
    cq = q0 + t[..., None] * v
    diff = cp - cq
    dist = torch.sqrt((diff * diff).sum(dim=-1) + eps)
    return s, t, cp, cq, dist

@torch.no_grad()
def selfcoll_project_jointxy(
    models: List[SkeletonCharDeform],
    *,
    W: int,
    H: int,
    gap_px: float,
    eps_px: float,
    lr: float,
    max_step_px: float,
    proj_steps: int,
    l2_lam: float,
    rlog_min: float,
    rlog_max: float,
    inv_damp_lam: float = 1e-3,
    pre_max_step: float = 0.0,
    affine_sigma_soft: float = 0.0,
    affine_sigma_hard: float = 0.0,
):
    """
    无loss权重：每iter后做投影，把 segment-seg 穿透推开；推开量沿骨架做L2传播。

    Stability guards (to avoid parameter-space blow-up when affine is near-singular):
    1) post->pre uses damped pseudo-inverse instead of plain inverse;
    2) optional pre-space per-joint step clamp;
    3) optional affine sigma soft/hard gates.
    """
    if int(proj_steps) <= 0:
        return {
            "max_pen_px": 0.0,
            "steps_used": 0,
            "min_sigma": 0.0,
            "n_soft": 0,
            "n_hard": 0,
            "max_pre_step": 0.0,
        }

    max_pen = 0.0
    steps_used = 0
    min_sigma_seen = float('inf')
    n_soft = 0
    n_hard = 0
    max_pre_step_seen = 0.0

    for k in range(int(proj_steps)):
        max_pen_k = 0.0
        any_fix = False

        for m in models:
            if (not hasattr(m, "_sc_pair_a")) or (m._sc_pair_a.numel() == 0):
                continue

            # current geometry in canvas
            P_c, R_c = _joints_canvas_and_radii(
                m,
                W=int(W),
                H=int(H),
                rlog_min=float(rlog_min),
                rlog_max=float(rlog_max),
            )
            Nj = int(P_c.shape[0])
            if Nj <= 1:
                continue

            edges = m._sc_edges
            pa = m._sc_pair_a
            pb = m._sc_pair_b

            eA = edges[pa]  # (P,2)
            eB = edges[pb]

            a0 = eA[:, 0]
            a1 = eA[:, 1]
            b0 = eB[:, 0]
            b1 = eB[:, 1]

            p0 = P_c[a0]
            p1 = P_c[a1]
            q0 = P_c[b0]
            q1 = P_c[b1]

            # per-edge radius: avg endpoints
            rp = 0.5 * (R_c[a0] + R_c[a1])
            rq = 0.5 * (R_c[b0] + R_c[b1])
            margin = rp + rq + float(gap_px)

            s_, t_, cp, cq, dist = _segseg_closest_st(p0, p1, q0, q1)
            pen = margin - dist  # (P,)
            pen_max = float(pen.max().item()) if pen.numel() > 0 else 0.0
            max_pen_k = max(max_pen_k, pen_max)

            active = pen > float(eps_px)
            if active.sum().item() == 0:
                continue

            any_fix = True
            pen_a = pen[active]
            s_a = s_[active]
            t_a = t_[active]
            cp_a = cp[active]
            cq_a = cq[active]
            a0a = a0[active]
            a1a = a1[active]
            b0a = b0[active]
            b1a = b1[active]
            dist_a = dist[active]

            # normal n: from q to p
            diff = cp_a - cq_a
            dist_safe = dist_a.clamp(min=1e-6).unsqueeze(-1)
            n = diff / dist_safe
            # fallback when almost zero: use p0-q0
            fb = p0[active] - q0[active]
            fb_norm = torch.sqrt((fb * fb).sum(dim=-1, keepdim=True) + 1e-6)
            n = torch.where((dist_a > 1e-6).unsqueeze(-1), n, fb / fb_norm)

            # move only a fraction to avoid jitter
            push = (float(lr) * pen_a).clamp(min=0.0)  # (M,)

            w_p0 = 1.0 - s_a
            w_p1 = s_a
            w_q0 = 1.0 - t_a
            w_q1 = t_a

            delta = torch.zeros_like(P_c)  # canvas px

            delta.index_add_(0, a0a, n * (push * w_p0).unsqueeze(-1))
            delta.index_add_(0, a1a, n * (push * w_p1).unsqueeze(-1))
            delta.index_add_(0, b0a, -n * (push * w_q0).unsqueeze(-1))
            delta.index_add_(0, b1a, -n * (push * w_q1).unsqueeze(-1))

            # per-joint clamp in canvas px
            if float(max_step_px) > 0:
                mag = torch.sqrt((delta * delta).sum(dim=-1, keepdim=True) + 1e-9)
                scale = (float(max_step_px) / mag).clamp(max=1.0)
                delta = delta * scale

            # canvas(px) -> post-affine glyph delta
            fac = float(getattr(m, "s_box", 1.0)) / float(W)
            d_post = delta * fac
            if bool(getattr(m, "flip_y", True)):
                d_post[:, 1] = -d_post[:, 1]

            # L2 propagate the push field
            if float(l2_lam) > 0.0:
                e_smooth = m.l2_edges(
                    use_skel_joint_idx=False,
                    use_bind_joint_idx=False,
                    use_joint_strokes=False,
                    use_graph_edges=True,
                ).to(device=d_post.device, dtype=torch.long)
                d_post = solve_smooth_graph(d_post, e_smooth, lam=float(l2_lam), solve_cpu=True)

            # post -> pre with stability guards
            J = _affine_J_from_model(m).to(device=d_post.device, dtype=torch.float32)
            sigma_min = _sigma_min_2x2(J)
            if math.isfinite(sigma_min):
                min_sigma_seen = min(min_sigma_seen, float(sigma_min))
            else:
                sigma_min = 0.0

            if float(affine_sigma_hard) > 0.0 and float(sigma_min) < float(affine_sigma_hard):
                n_hard += 1
                continue

            atten = 1.0
            if float(affine_sigma_soft) > 0.0 and float(sigma_min) < float(affine_sigma_soft):
                n_soft += 1
                atten = max(0.0, min(1.0, float(sigma_min) / max(float(affine_sigma_soft), 1e-8)))
            if atten <= 0.0:
                continue
            if atten < 1.0:
                d_post = d_post * float(atten)

            lam_eff = max(float(inv_damp_lam), 0.0)
            if float(affine_sigma_soft) > 0.0 and float(sigma_min) < float(affine_sigma_soft):
                ratio = float(affine_sigma_soft) / max(float(sigma_min), 1e-8)
                lam_eff = max(float(inv_damp_lam), 0.0) * (ratio * ratio)

            pinvJ = _damped_pinv_2x2(J, lam=float(lam_eff))
            d_pre = d_post @ pinvJ  # (N,2)

            mag_pre = torch.sqrt((d_pre * d_pre).sum(dim=-1, keepdim=True) + 1e-9)
            max_pre_step_seen = max(max_pre_step_seen, float(mag_pre.max().item()))
            if float(pre_max_step) > 0.0:
                scale_pre = (float(pre_max_step) / mag_pre).clamp(max=1.0)
                d_pre = d_pre * scale_pre

            m.joint_xy.data.add_(d_pre)

        steps_used = k + 1
        max_pen = max(max_pen, max_pen_k)
        if (not any_fix) or (max_pen_k <= float(eps_px)):
            break

    if not math.isfinite(min_sigma_seen):
        min_sigma_seen = 0.0

    return {
        "max_pen_px": float(max_pen),
        "steps_used": int(steps_used),
        "min_sigma": float(min_sigma_seen),
        "n_soft": int(n_soft),
        "n_hard": int(n_hard),
        "max_pre_step": float(max_pre_step_seen),
    }
@torch.no_grad()
def make_selfcoll_force_post_fn(
    *,
    W: int,
    H: int,
    gap_px: float,
    eps_px: float,
    lr: float,
    max_step_px: float,
    l2_lam: float,
    rlog_min: float,
    rlog_max: float,
):
    """
    Build a closure extra_force_post_fn(models)->List[(Nj,2)] in *post-affine glyph* space.

    This reuses the exact self-collision geometry used by selfcoll_project_jointxy(),
    but returns the suggested per-joint *post-space delta field* instead of applying it.

    The returned tensors are intended to be injected into override_grads_L0L1L2 via
    extra_force_post_fn (force convention: G = -grad in post space).

    Notes:
    - This function is torch.no_grad(); it will NOT add autograd graph overhead.
    - It only activates on active penetrations (pen > eps_px).
    """

    W = int(W); H = int(H)
    gap_px = float(gap_px); eps_px = float(eps_px)
    lr = float(lr); max_step_px = float(max_step_px)
    l2_lam = float(l2_lam); rlog_min = float(rlog_min); rlog_max = float(rlog_max)

    def _fn(models: List[SkeletonCharDeform]):
        out: List[torch.Tensor] = []
        for m in models:
            if (not hasattr(m, '_sc_pair_a')) or (m._sc_pair_a is None) or (m._sc_pair_a.numel() == 0):
                out.append(torch.zeros_like(m.joint_xy))
                continue

            # current geometry in canvas
            P_c, R_c = _joints_canvas_and_radii(m, W=W, H=H, rlog_min=rlog_min, rlog_max=rlog_max)
            Nj = int(P_c.shape[0])
            if Nj <= 1:
                out.append(torch.zeros_like(m.joint_xy))
                continue

            edges = m._sc_edges
            pa = m._sc_pair_a
            pb = m._sc_pair_b

            eA = edges[pa]
            eB = edges[pb]

            a0 = eA[:, 0]; a1 = eA[:, 1]
            b0 = eB[:, 0]; b1 = eB[:, 1]

            p0 = P_c[a0]; p1 = P_c[a1]
            q0 = P_c[b0]; q1 = P_c[b1]

            rp = 0.5 * (R_c[a0] + R_c[a1])
            rq = 0.5 * (R_c[b0] + R_c[b1])
            margin = rp + rq + gap_px

            s, t, cp, cq, dist = _segseg_closest_st(p0, p1, q0, q1)
            pen = (margin - dist)
            active = (pen > eps_px)
            if active.sum().item() == 0:
                out.append(torch.zeros_like(m.joint_xy))
                continue

            pen_a = pen[active]
            s_a = s[active]
            t_a = t[active]
            cp_a = cp[active]
            cq_a = cq[active]
            a0a = a0[active]; a1a = a1[active]
            b0a = b0[active]; b1a = b1[active]
            dist_a = dist[active]

            diff = (cp_a - cq_a)
            dist_safe = dist_a.clamp(min=1e-6).unsqueeze(-1)
            n = diff / dist_safe
            fb = (p0[active] - q0[active])
            fb_norm = torch.sqrt((fb * fb).sum(dim=-1, keepdim=True) + 1e-6)
            n = torch.where((dist_a > 1e-6).unsqueeze(-1), n, fb / fb_norm)

            push = (lr * pen_a).clamp(min=0.0)
            w_p0 = (1.0 - s_a)
            w_p1 = s_a
            w_q0 = (1.0 - t_a)
            w_q1 = t_a

            delta = torch.zeros_like(P_c)  # canvas px
            delta.index_add_(0, a0a,  (n * (push * w_p0).unsqueeze(-1)))
            delta.index_add_(0, a1a,  (n * (push * w_p1).unsqueeze(-1)))
            delta.index_add_(0, b0a, (-n * (push * w_q0).unsqueeze(-1)))
            delta.index_add_(0, b1a, (-n * (push * w_q1).unsqueeze(-1)))

            if max_step_px > 0:
                mag = torch.sqrt((delta * delta).sum(dim=-1, keepdim=True) + 1e-9)
                scale = (max_step_px / mag).clamp(max=1.0)
                delta = delta * scale

            # canvas(px) -> post-affine glyph delta
            fac = float(getattr(m, 's_box', 1.0)) / float(W)
            d_post = delta * fac
            if bool(getattr(m, 'flip_y', True)):
                d_post[:, 1] = -d_post[:, 1]

            # propagate the push field along skeleton
            if l2_lam > 0.0:
                e_smooth = m.l2_edges(
                    use_skel_joint_idx=False,
                    use_bind_joint_idx=False,
                    use_joint_strokes=False,
                    use_graph_edges=True,
                ).to(device=d_post.device, dtype=torch.long)
                d_post = solve_smooth_graph(d_post, e_smooth, lam=l2_lam, solve_cpu=True)

            out.append(d_post.to(device=m.joint_xy.device, dtype=m.joint_xy.dtype))

        return out

    return _fn

def _bind_points_from_joints(
    joint_xy: torch.Tensor,
    joint_r_pix: torch.Tensor,
    bind_joint_idx: torch.Tensor,
    bind_joint_t: torch.Tensor,
    bind_dir: torch.Tensor,
    bind_alpha: torch.Tensor,
    *,
    joint_active: Optional[torch.Tensor],
    s_box: float,
    mask_res: int,
    zero_radius_eps: float = 1e-4,
) -> torch.Tensor:
    if bind_joint_idx.numel() == 0:
        return joint_xy.new_zeros((0, 2), dtype=torch.float32)

    pixel_to_glyph = float(s_box) / float(mask_res)
    joint_r_glyph = joint_r_pix.to(torch.float32) * pixel_to_glyph

    if joint_active is None:
        joint_active = (joint_r_pix.to(torch.float32) > float(zero_radius_eps))
    joint_active = joint_active.to(device=joint_xy.device)

    j0 = bind_joint_idx[:, 0].long()
    j1 = bind_joint_idx[:, 1].long()
    t = bind_joint_t.to(torch.float32)
    t2 = t[:, None]

    C = (1.0 - t2) * joint_xy[j0] + t2 * joint_xy[j1]
    R = (1.0 - t) * joint_r_glyph[j0] + t * joint_r_glyph[j1]

    a0 = joint_active[j0].to(torch.bool)
    a1 = joint_active[j1].to(torch.bool)
    m01 = a0 & (~a1)
    m10 = (~a0) & a1
    m00 = (~a0) & (~a1)

    if bool(m01.any().item()):
        C = torch.where(m01[:, None], joint_xy[j0], C)
        R = torch.where(m01, joint_r_glyph[j0], R)
    if bool(m10.any().item()):
        C = torch.where(m10[:, None], joint_xy[j1], C)
        R = torch.where(m10, joint_r_glyph[j1], R)
    if bool(m00.any().item()):
        R = torch.where(m00, torch.zeros_like(R), R)

    P = C + (bind_alpha.to(torch.float32) * R)[:, None] * bind_dir.to(torch.float32)
    return P.to(torch.float32)

@torch.no_grad()
def make_mesh_reach_force_post_fn(
    *,
    W: int,
    H: int,
    eps_det_px: float,
    pullback_w: float,
    max_step_px: float,
    rlog_min: float,
    rlog_max: float,
):
    """
    Mesh reachability in post-affine glyph space:
      - rebuild mesh vertices from joint binding
      - detect near-flip via per-triangle signed area
      - map risk to joints and pull back toward init
    """
    W = int(W)
    H = int(H)
    eps_det_px = float(eps_det_px)
    pullback_w = float(pullback_w)
    max_step_px = float(max_step_px)
    rlog_min = float(rlog_min)
    rlog_max = float(rlog_max)

    def _fn(models: List[SkeletonCharDeform]):
        out: List[torch.Tensor] = []
        for m in models:
            T = getattr(m, "mesh_tri", None)
            if T is None or T.numel() == 0:
                out.append(torch.zeros_like(m.joint_xy))
                continue
            if not bool(getattr(m, "mesh_ok", True)):
                out.append(torch.zeros_like(m.joint_xy))
                continue
            if getattr(m, "mesh_bind_joint_idx", None) is None or m.mesh_bind_joint_idx.numel() == 0:
                out.append(torch.zeros_like(m.joint_xy))
                continue

            joint_r_pix = m.joint_r_pix(rlog_min=rlog_min, rlog_max=rlog_max)
            V_g = _bind_points_from_joints(
                joint_xy=m.joint_xy,
                joint_r_pix=joint_r_pix,
                bind_joint_idx=m.mesh_bind_joint_idx,
                bind_joint_t=m.mesh_bind_joint_t,
                bind_dir=m.mesh_bind_dir,
                bind_alpha=m.mesh_bind_alpha,
                joint_active=m.joint_active if hasattr(m, "joint_active") else None,
                s_box=float(getattr(m, "s_box", 1.0)),
                mask_res=int(getattr(m, "mask_res", H)),
                zero_radius_eps=float(getattr(m, "zero_radius_eps", 1e-4)),
            )
            if V_g.numel() == 0:
                out.append(torch.zeros_like(m.joint_xy))
                continue

            V_post = m._apply_affine_glyph(V_g)

            v0 = V_post[T[:, 0]]
            v1 = V_post[T[:, 1]]
            v2 = V_post[T[:, 2]]
            det = (v1[:, 0] - v0[:, 0]) * (v2[:, 1] - v0[:, 1]) - (v1[:, 1] - v0[:, 1]) * (v2[:, 0] - v0[:, 0])

            sign0 = getattr(m, "mesh_tri_sign0", None)
            if sign0 is None or sign0.numel() != det.numel():
                out.append(torch.zeros_like(m.joint_xy))
                continue
            det_eff = det * sign0.to(device=det.device, dtype=det.dtype)

            tri_valid = getattr(m, "mesh_tri_valid", None)
            tri_valid_f = None
            if tri_valid is not None and tri_valid.numel() == det_eff.numel():
                tri_valid_f = tri_valid.to(device=det.device, dtype=det.dtype)

            s_box = float(getattr(m, "s_box", 1.0))
            sx = float(W) / s_box
            sy = float(H) / s_box
            det_eff_px = det_eff * (sx * sy)

            eps = float(eps_det_px)
            if eps <= 0.0:
                eps = 1e-12
            risk_t = (eps - det_eff_px) / eps
            risk_t = risk_t.clamp(min=0.0, max=1.0)
            if tri_valid_f is not None:
                risk_t = risk_t * tri_valid_f

            Nv = int(V_post.shape[0])
            risk_v = torch.zeros((Nv,), device=V_post.device, dtype=V_post.dtype)
            cnt_v = torch.zeros((Nv,), device=V_post.device, dtype=V_post.dtype)
            one = torch.ones_like(risk_t)
            risk_v.index_add_(0, T[:, 0], risk_t)
            risk_v.index_add_(0, T[:, 1], risk_t)
            risk_v.index_add_(0, T[:, 2], risk_t)
            cnt_v.index_add_(0, T[:, 0], one)
            cnt_v.index_add_(0, T[:, 1], one)
            cnt_v.index_add_(0, T[:, 2], one)
            risk_v = risk_v / (cnt_v + 1e-6)

            j_idx = m.mesh_bind_joint_idx
            t = m.mesh_bind_joint_t
            j0 = j_idx[:, 0].long()
            j1 = j_idx[:, 1].long()
            w0 = (1.0 - t)
            w1 = t
            Nj = int(m.joint_xy.shape[0])
            risk_j = torch.zeros((Nj,), device=V_post.device, dtype=V_post.dtype)
            cnt_j = torch.zeros((Nj,), device=V_post.device, dtype=V_post.dtype)
            risk_j.index_add_(0, j0, risk_v * w0)
            risk_j.index_add_(0, j1, risk_v * w1)
            cnt_j.index_add_(0, j0, w0)
            cnt_j.index_add_(0, j1, w1)
            risk_j = risk_j / (cnt_j + 1e-6)

            if hasattr(m, "joint_active") and m.joint_active is not None:
                risk_j = risk_j * m.joint_active.to(dtype=risk_j.dtype, device=risk_j.device)

            if pullback_w != 0.0:
                P_post = m._apply_affine_glyph(m.joint_xy)
                P0_post = m._apply_affine_glyph(m.joint_xy_init)
                F = float(pullback_w) * risk_j[:, None] * (P0_post - P_post)
            else:
                F = torch.zeros_like(m.joint_xy)

            if float(max_step_px) > 0.0:
                max_step_g = float(max_step_px) * (float(getattr(m, "s_box", 1.0)) / float(W))
                mag = torch.sqrt((F * F).sum(dim=-1, keepdim=True) + 1e-9)
                scale = (max_step_g / mag).clamp(max=1.0)
                F = F * scale

            out.append(F.to(device=m.joint_xy.device, dtype=m.joint_xy.dtype))

        return out

    return _fn
@torch.no_grad()
def make_intercoll_force_post_fn(
    *,
    W: int,
    H: int,
    # broadphase
    neighbor_k: int,
    bbox_expand_px: float,
    # narrowphase contact
    gap_px: float,
    eps_px: float,
    lr: float,
    max_step_px: float,
    # cost control
    max_edges: int,
    max_seg_pairs: int,
    # optional smoothing (in post space)
    l2_lam: float,
    # radii conversion
    rlog_min: float,
    rlog_max: float,
):
    """
    Build a closure extra_force_post_fn(models)->List[(Nj,2)] in *post-affine glyph* space,
    for *inter-letter* collisions.

    Broadphase:
      - compute per-glyph AABB in canvas px from joints +/- radii
      - expand AABB by bbox_expand_px
      - for each glyph i, select up to neighbor_k neighbors by center distance among overlapping AABBs

    Narrowphase:
      - use polyline edges from m._sc_edges (precomputed from joint_strokes)
      - subsample edges to <= max_edges
      - evaluate segment-segment closest points (vectorized) and penetration
      - accumulate per-joint canvas delta, clamp, convert to post-space delta
      - optional graph smoothing in post space (lam=l2_lam)

    Returned tensors are "delta-like forces" (same convention as other extra_force_post_fn examples).
    This function runs in torch.no_grad(): it won't add autograd graph overhead.
    """
    W = int(W); H = int(H)
    neighbor_k = int(neighbor_k)
    bbox_expand_px = float(bbox_expand_px)
    gap_px = float(gap_px); eps_px = float(eps_px)
    lr = float(lr); max_step_px = float(max_step_px)
    max_edges = int(max_edges)
    max_seg_pairs = int(max_seg_pairs)
    l2_lam = float(l2_lam)
    rlog_min = float(rlog_min); rlog_max = float(rlog_max)

    def _subsample_edges_stride(edges: torch.Tensor, max_e: int) -> torch.Tensor:
        if edges is None or edges.numel() == 0:
            return edges
        E = int(edges.shape[0])
        if max_e <= 0 or E <= max_e:
            return edges
        stride = int(math.ceil(E / float(max_e)))
        idx = torch.arange(0, E, stride, device=edges.device, dtype=torch.long)
        return edges.index_select(0, idx)

    def _aabb_from_Pc_Rc(Pc: torch.Tensor, Rc: torch.Tensor, pad: float) -> Tuple[float, float, float, float, float, float]:
        # returns (x0,y0,x1,y1,cx,cy) in canvas px
        x0 = float((Pc[:, 0] - Rc).min().item()) - pad
        y0 = float((Pc[:, 1] - Rc).min().item()) - pad
        x1 = float((Pc[:, 0] + Rc).max().item()) + pad
        y1 = float((Pc[:, 1] + Rc).max().item()) + pad
        cx = 0.5 * (x0 + x1)
        cy = 0.5 * (y0 + y1)
        return x0, y0, x1, y1, cx, cy

    def _aabb_overlap(a, b) -> bool:
        ax0, ay0, ax1, ay1, _, _ = a
        bx0, by0, bx1, by1, _, _ = b
        return (ax0 <= bx1) and (bx0 <= ax1) and (ay0 <= by1) and (by0 <= ay1)

    def _fn(models: List[SkeletonCharDeform]):
        n = len(models)
        if n <= 1:
            return [torch.zeros_like(m.joint_xy) for m in models]

        # ---- precompute per-glyph canvas geometry & AABB ----
        Pc_list: List[torch.Tensor] = []
        Rc_list: List[torch.Tensor] = []
        aabb_list = []
        for m in models:
            Pc, Rc = _joints_canvas_and_radii(m, W=W, H=H, rlog_min=rlog_min, rlog_max=rlog_max)
            Pc_list.append(Pc)
            Rc_list.append(Rc)
            aabb_list.append(_aabb_from_Pc_Rc(Pc, Rc, pad=bbox_expand_px))

        # ---- broadphase neighbor selection (AABB overlap + KNN by center distance) ----
        pairs = set()
        if neighbor_k <= 0:
            # treat as "no limit": still only keep AABB-overlapping pairs
            for i in range(n):
                for j in range(i + 1, n):
                    if _aabb_overlap(aabb_list[i], aabb_list[j]):
                        pairs.add((i, j))
        else:
            for i in range(n):
                ai = aabb_list[i]
                _, _, _, _, cxi, cyi = ai
                cand = []
                for j in range(n):
                    if j == i:
                        continue
                    aj = aabb_list[j]
                    if not _aabb_overlap(ai, aj):
                        continue
                    _, _, _, _, cxj, cyj = aj
                    d2 = (cxi - cxj) * (cxi - cxj) + (cyi - cyj) * (cyi - cyj)
                    cand.append((d2, j))
                if len(cand) == 0:
                    continue
                cand.sort(key=lambda x: x[0])
                for _, j in cand[:neighbor_k]:
                    a, b = (i, j) if i < j else (j, i)
                    pairs.add((a, b))

        if len(pairs) == 0:
            return [torch.zeros_like(m.joint_xy) for m in models]

        # ---- narrowphase: segment-segment contacts for each candidate pair ----
        out_post = [torch.zeros_like(m.joint_xy) for m in models]  # post-space deltas

        for (ia, ib) in sorted(list(pairs)):
            ma = models[ia]
            mb = models[ib]

            # polyline edges (topology fixed). We reuse m._sc_edges which is built from joint_strokes.
            ea = getattr(ma, "_sc_edges", None)
            eb = getattr(mb, "_sc_edges", None)
            if ea is None or eb is None or ea.numel() == 0 or eb.numel() == 0:
                continue
            ea = _subsample_edges_stride(ea, max_edges)
            eb = _subsample_edges_stride(eb, max_edges)

            E_a = int(ea.shape[0])
            E_b = int(eb.shape[0])
            if E_a <= 0 or E_b <= 0:
                continue

            # cap segment-pair explosion further, if needed
            if max_seg_pairs > 0 and (E_a * E_b) > max_seg_pairs:
                # keep more from the smaller side; further subsample the larger side
                if E_a >= E_b:
                    target_a = max(1, int(max_seg_pairs // max(1, E_b)))
                    ea = _subsample_edges_stride(ea, target_a)
                else:
                    target_b = max(1, int(max_seg_pairs // max(1, E_a)))
                    eb = _subsample_edges_stride(eb, target_b)
                E_a = int(ea.shape[0])
                E_b = int(eb.shape[0])
                if E_a <= 0 or E_b <= 0:
                    continue

            Pa = Pc_list[ia]
            Pb = Pc_list[ib]
            Ra = Rc_list[ia]
            Rb = Rc_list[ib]

            a0 = ea[:, 0]; a1 = ea[:, 1]
            b0 = eb[:, 0]; b1 = eb[:, 1]

            p0 = Pa[a0]  # (E_a,2)
            p1 = Pa[a1]
            q0 = Pb[b0]  # (E_b,2)
            q1 = Pb[b1]

            rp = 0.5 * (Ra[a0] + Ra[a1])  # (E_a,)
            rq = 0.5 * (Rb[b0] + Rb[b1])  # (E_b,)

            # broadcast to (E_a,E_b,2) then flatten
            p0f = p0[:, None, :].expand(E_a, E_b, 2).reshape(-1, 2)
            p1f = p1[:, None, :].expand(E_a, E_b, 2).reshape(-1, 2)
            q0f = q0[None, :, :].expand(E_a, E_b, 2).reshape(-1, 2)
            q1f = q1[None, :, :].expand(E_a, E_b, 2).reshape(-1, 2)

            s, t, cp, cq, dist = _segseg_closest_st(p0f, p1f, q0f, q1f)
            dist2 = dist.reshape(E_a, E_b)
            margin = (rp[:, None] + rq[None, :] + gap_px)
            pen2 = (margin - dist2)

            active = (pen2 > eps_px)
            if active.sum().item() == 0:
                continue

            # gather active indices (ea_idx, eb_idx)
            idx = active.nonzero(as_tuple=False)  # (M,2)
            iae = idx[:, 0]
            ibe = idx[:, 1]
            M = int(idx.shape[0])

            # map to flattened indices to reuse s,t,cp,cq,dist arrays
            flat = (iae * E_b + ibe).to(torch.long)
            pen = pen2[iae, ibe]  # (M,)
            dist_a = dist.reshape(-1)[flat]
            cp_a = cp[flat]
            cq_a = cq[flat]
            s_a = s[flat]
            t_a = t[flat]

            diff = (cp_a - cq_a)
            dist_safe = dist_a.clamp(min=1e-6).unsqueeze(-1)
            nrm = diff / dist_safe
            # fallback normal if dist ~ 0
            fb = (p0f[flat] - q0f[flat])
            fb_norm = torch.sqrt((fb * fb).sum(dim=-1, keepdim=True) + 1e-6)
            nrm = torch.where((dist_a > 1e-6).unsqueeze(-1), nrm, fb / fb_norm)

            push = (lr * pen).clamp(min=0.0)  # (M,)

            # endpoint weights
            w_p0 = (1.0 - s_a)
            w_p1 = s_a
            w_q0 = (1.0 - t_a)
            w_q1 = t_a

            # accumulate canvas deltas for each glyph
            delta_a = torch.zeros_like(Pa)
            delta_b = torch.zeros_like(Pb)

            a0a = a0[iae]; a1a = a1[iae]
            b0b = b0[ibe]; b1b = b1[ibe]

            dvec = (push.unsqueeze(-1) * nrm)  # (M,2)
            delta_a.index_add_(0, a0a,  (w_p0.unsqueeze(-1) * dvec))
            delta_a.index_add_(0, a1a,  (w_p1.unsqueeze(-1) * dvec))
            delta_b.index_add_(0, b0b, (-w_q0.unsqueeze(-1) * dvec))
            delta_b.index_add_(0, b1b, (-w_q1.unsqueeze(-1) * dvec))

            # per-joint clamp (canvas px)
            if max_step_px > 0.0:
                mag_a = torch.sqrt((delta_a * delta_a).sum(dim=-1, keepdim=True) + 1e-9)
                scl_a = (max_step_px / mag_a).clamp(max=1.0)
                delta_a = delta_a * scl_a

                mag_b = torch.sqrt((delta_b * delta_b).sum(dim=-1, keepdim=True) + 1e-9)
                scl_b = (max_step_px / mag_b).clamp(max=1.0)
                delta_b = delta_b * scl_b

            # canvas(px) -> post-affine glyph delta
            fac_a = float(getattr(ma, 's_box', 1.0)) / float(W)
            fac_b = float(getattr(mb, 's_box', 1.0)) / float(W)
            dpost_a = delta_a * fac_a
            dpost_b = delta_b * fac_b
            if bool(getattr(ma, 'flip_y', True)):
                dpost_a[:, 1] = -dpost_a[:, 1]
            if bool(getattr(mb, 'flip_y', True)):
                dpost_b[:, 1] = -dpost_b[:, 1]

            # optional smoothing in post space (propagate the push field along skeleton)
            if l2_lam > 0.0:
                # use polyline edges (same indices)
                e_smooth_a = getattr(ma, "_sc_edges", None)
                e_smooth_b = getattr(mb, "_sc_edges", None)
                if isinstance(e_smooth_a, torch.Tensor) and e_smooth_a.numel() > 0:
                    dpost_a = solve_smooth_graph(dpost_a, e_smooth_a.to(device=dpost_a.device, dtype=torch.long), lam=l2_lam, solve_cpu=True)
                if isinstance(e_smooth_b, torch.Tensor) and e_smooth_b.numel() > 0:
                    dpost_b = solve_smooth_graph(dpost_b, e_smooth_b.to(device=dpost_b.device, dtype=torch.long), lam=l2_lam, solve_cpu=True)

            out_post[ia].add_(dpost_a.to(device=out_post[ia].device, dtype=out_post[ia].dtype))
            out_post[ib].add_(dpost_b.to(device=out_post[ib].device, dtype=out_post[ib].dtype))

        return out_post

    return _fn

@torch.no_grad()
def summarize_L2_range_at_end(
    models: List[SkeletonCharDeform],
    chars: List[str],
    init_joints_canvas: List[torch.Tensor],
    *,
    W: int,
    H: int,
    tag: str = "FINAL",
):
    """
    输出 joints 在 canvas(px) 的位移统计：mean/RMS/p90/p95/p99/max
    这就是你构建 skeleton-only L2 数据集最直接的“扰动范围”参考。
    """
    all_mag = []
    per_char_max = []

    for i, m in enumerate(models):
        P0 = init_joints_canvas[i]  # (Nj,2)
        P1 = m.joints_canvas(W=int(W), H=int(H)).detach()
        if P0.numel() == 0 or P1.numel() == 0:
            continue
        Nj = min(P0.shape[0], P1.shape[0])
        d = (P1[:Nj] - P0[:Nj]).float()
        mag = torch.linalg.norm(d, dim=1)  # (Nj,)
        all_mag.append(mag)

        c = chars[i] if i < len(chars) else f"#{i}"
        per_char_max.append((c, float(mag.max().item()), float(mag.mean().item()), int(Nj)))

    if len(all_mag) == 0:
        print(f"[L2_RANGE][{tag}] empty (no joints)")
        return

    x = torch.cat(all_mag, dim=0).detach().cpu()
    x_sorted, _ = torch.sort(x)

    def q(p: float) -> float:
        # 兼容没有 torch.quantile 的环境：手写分位数
        n = x_sorted.numel()
        if n <= 1:
            return float(x_sorted[0].item())
        idx = int(round(p * (n - 1)))
        idx = max(0, min(n - 1, idx))
        return float(x_sorted[idx].item())

    mean = float(x.mean().item())
    rms  = float(torch.sqrt((x * x).mean()).item())
    mx   = float(x.max().item())

    print(
        f"[L2_RANGE][{tag}] joints_canvas Δpx: "
        f"mean={mean:.4f}  rms={rms:.4f}  "
        f"p90={q(0.90):.4f}  p95={q(0.95):.4f}  p99={q(0.99):.4f}  max={mx:.4f}  "
        f"(N={x.numel()})"
    )

    # 可选：每个字符打印一行（只看 max/mean，定位哪个字母最“扭”）
    per_char_max.sort(key=lambda t: t[1], reverse=True)
    topk = min(8, len(per_char_max))
    print(f"[L2_RANGE][{tag}] top{topk} chars by max Δpx:")
    for c, mmax, mmean, Nj in per_char_max[:topk]:
        print(f"  ch={c!r}  max={mmax:.4f}  mean={mmean:.4f}  Nj={Nj}")
import numpy as np
import os
import torch

import numpy as np

def _sample_on_strokes(Q: np.ndarray, S, samples_per_seg: int):
    """
    Q: (Nj,2) float32
    S: (Ks,2) int (torch 或 numpy 都可)
    return: Q_dense (N,2)
    """
    Q = np.asarray(Q, dtype=np.float32)
    Nj = int(Q.shape[0])
    if Nj == 0:
        return Q

    # ---- to numpy int64 ----
    if hasattr(S, "detach"):
        S = S.detach().cpu().numpy()
    S = np.asarray(S, dtype=np.int64).reshape(-1, 2)
    if S.shape[0] == 0:
        return Q

    # ---- auto-fix 1-based indexing (optional) ----
    # 如果出现 max==Nj 且 min>=1，通常意味着 1-based
    smin = int(S.min())
    smax = int(S.max())
    if (smin >= 1) and (not np.any(S == 0)) and (smax in (Nj, Nj - 1)):
        S = S - 1
        smin = int(S.min())
        smax = int(S.max())
        print(f"[warn] joint_strokes looks 1-based, auto shift -1 (Nj={Nj})")

    # ---- filter invalid STROKE RANGES [s,e) ----
    # Valid if:
    #   0 <= s < Nj
    #   0 <  e <= Nj   (end-exclusive => e==Nj is legal)
    #   e - s >= 2     (need at least one segment)
    s = S[:, 0]
    e = S[:, 1]
    valid = (s >= 0) & (s < Nj) & (e > s) & (e <= Nj) & ((e - s) >= 2)
    if not np.all(valid):
        bad = S[~valid]
        print(f"[warn] drop invalid strokes: {bad.shape[0]}/{S.shape[0]}  (Nj={Nj}, min={smin}, max={smax})")
        if bad.shape[0] > 0:
            print(f"[warn] bad[:10]={bad[:10]}")
        S = S[valid]
        if S.shape[0] == 0:
            return Q  # 没有有效边就只返回 joints

    # ---- sample ----
    # always include original joints
    pts = [Q]

    K = int(S.shape[0])
    sps = int(max(0, samples_per_seg))
    if sps <= 0:
        return Q

    # Sampling parameter t in (0,1), exclude endpoints (endpoints already in Q).
    t = np.linspace(0.0, 1.0, sps + 2, dtype=np.float32)[1:-1]  # (sps,)
    t = t.reshape(1, -1, 1)  # (1,sps,1)

    dense_chunks = []
    for (ss, ee) in S.tolist():
        ss = int(ss); ee = int(ee)
        # segments: (ss,ss+1), ... , (ee-2,ee-1)
        if ee - ss < 2:
            continue
        A = Q[ss:ee-1]   # (L,2)
        B = Q[ss+1:ee]   # (L,2)
        if A.shape[0] == 0:
            continue
        A = A.reshape(-1, 1, 2)
        B = B.reshape(-1, 1, 2)
        P = (1.0 - t) * A + t * B  # (L,sps,2)
        dense_chunks.append(P.reshape(-1, 2))
    if len(dense_chunks) > 0:
        pts.append(np.concatenate(dense_chunks, axis=0).astype(np.float32))

    Q_dense = np.concatenate(pts, axis=0).astype(np.float32)

    # 可选：去重（避免很多重合点）
    # Q_dense = np.unique(Q_dense.round(6), axis=0).astype(np.float32)

    return Q_dense

def _sample_on_edges(Q: np.ndarray, E, samples_per_seg: int):
    """
    Q: (Nj,2) float32
    E: (K,2) int edge list
    return: Q_dense (N,2)
    """
    Q = np.asarray(Q, dtype=np.float32)
    Nj = int(Q.shape[0])
    if Nj == 0:
        return Q

    if hasattr(E, "detach"):
        E = E.detach().cpu().numpy()
    E = np.asarray(E, dtype=np.int64).reshape(-1, 2)
    if E.shape[0] == 0:
        return Q

    # filter invalid edges
    a = E[:, 0]
    b = E[:, 1]
    valid = (a >= 0) & (b >= 0) & (a < Nj) & (b < Nj) & (a != b)
    E = E[valid]
    if E.shape[0] == 0:
        return Q

    pts = [Q]
    sps = int(max(0, samples_per_seg))
    if sps <= 0:
        return Q

    t = np.linspace(0.0, 1.0, sps + 2, dtype=np.float32)[1:-1]
    t = t.reshape(1, -1, 1)

    dense_chunks = []
    for (i, j) in E.tolist():
        i = int(i); j = int(j)
        A = Q[i].reshape(1, 1, 2)
        B = Q[j].reshape(1, 1, 2)
        P = (1.0 - t) * A + t * B
        dense_chunks.append(P.reshape(-1, 2))
    if len(dense_chunks) > 0:
        pts.append(np.concatenate(dense_chunks, axis=0).astype(np.float32))

    Q_dense = np.concatenate(pts, axis=0).astype(np.float32)
    return Q_dense

@torch.no_grad()
def export_step1_target_pointcloud_npz(models, chars, out_npz_path: str, samples_per_seg: int = 8):
    """
    保存 Step1 的“目标点云”：post-affine glyph space
    这里改成：沿 joint_strokes 密集采样（比 joint_xy 密很多）
    """
    import os
    import numpy as np

    names = []
    Q_list = []
    Nj_list = []

    for i, (ch, m) in enumerate(zip(chars, models)):
        if hasattr(m, "_apply_affine_glyph"):
            Q = m._apply_affine_glyph(m.joint_xy).detach().cpu().numpy().astype(np.float32)
        else:
            Q = m.joint_xy.detach().cpu().numpy().astype(np.float32)

        # 优先用 graph_edges（真图），否则退回 joint_strokes
        E = getattr(m, "graph_edges", None)
        if isinstance(E, torch.Tensor) and E.numel() > 0:
            Q_dense = _sample_on_edges(Q, E, int(samples_per_seg))
        else:
            S = getattr(m, "joint_strokes", None)
            if isinstance(S, torch.Tensor):
                S = S.detach().cpu().numpy()
            if S is None:
                Q_dense = Q
            else:
                Q_dense = _sample_on_strokes(Q, S, int(samples_per_seg))

        Nj = int(Q_dense.shape[0])
        names.append(f"{i:02d}_{ch}")
        Q_list.append(Q_dense)
        Nj_list.append(Nj)

    if len(Q_list) == 0:
        Q_cat = np.zeros((0, 2), np.float32)
        offsets = np.zeros((0,), np.int32)
        Nj_arr = np.zeros((0,), np.int32)
    else:
        Nj_arr = np.asarray(Nj_list, dtype=np.int32)
        offsets = np.zeros((len(Q_list),), dtype=np.int32)
        offsets[1:] = np.cumsum(Nj_arr[:-1], dtype=np.int32)
        Q_cat = np.concatenate(Q_list, axis=0).astype(np.float32)

    os.makedirs(os.path.dirname(out_npz_path), exist_ok=True)
    np.savez(
        out_npz_path,
        glyph_name=np.asarray(names, dtype=np.unicode_),
        Q_cat=Q_cat,
        offsets=offsets,
        Nj=Nj_arr,
        coord_space=np.asarray("post_affine_glyph", dtype=np.unicode_),
        point_type=np.asarray("stroke_samples", dtype=np.unicode_),
        samples_per_seg=np.asarray(int(samples_per_seg), np.int32),
    )
    print("[Step1 targets] saved:", out_npz_path, " total_pts=", int(Q_cat.shape[0]))


@torch.no_grad()
def export_last_pre_topo_input_npz(
    *,
    models: List[SkeletonCharDeform],
    chars: List[str],
    fixed_norm: Tuple[torch.Tensor, float, torch.Tensor],
    mask_fill_11RR: torch.Tensor,
    mask_vsd_11RR: Optional[torch.Tensor],
    mask_topo_target_11RR: Optional[torch.Tensor] = None,
    mask_topo_target_source: str = "",
    W: int,
    H: int,
    edge_res: int,
    samples_per_seg: int,
    rlog_min: float,
    rlog_max: float,
    it_end: int,
    topo_tag: str,
    out_npz_path: str,
):
    """
    Export a debug snapshot right before the LAST topo call:
      - per-letter skeleton points/radii (edge_res space)
      - current mask used before entering topo
      - vsd snapshot mask (if provided)
      - topo target mask actually written into preword_pack (if provided)
    """
    os.makedirs(os.path.dirname(out_npz_path), exist_ok=True)

    data: Dict[str, object] = {
        "it_end": np.asarray(int(it_end), dtype=np.int32),
        "topo_tag": np.asarray(str(topo_tag)),
        "W": np.asarray(int(W), dtype=np.int32),
        "H": np.asarray(int(H), dtype=np.int32),
        "edge_res": np.asarray(int(edge_res), dtype=np.int32),
        "chars": np.asarray(list(chars)),
        "mask_fill_11RR": mask_fill_11RR[0, 0].detach().cpu().float().numpy(),
    }
    if isinstance(mask_vsd_11RR, torch.Tensor) and mask_vsd_11RR.numel() > 0:
        data["mask_vsd_11RR"] = mask_vsd_11RR[0, 0].detach().cpu().float().numpy()
    if isinstance(mask_topo_target_11RR, torch.Tensor) and mask_topo_target_11RR.numel() > 0:
        data["mask_topo_target_11RR"] = mask_topo_target_11RR[0, 0].detach().cpu().float().numpy()
        data["mask_topo_target_source"] = np.asarray(str(mask_topo_target_source or "mask_topo_target_11RR"))

    try:
        _, skel, tube_union = preword_collect_tubes_and_skeleton_from_models(
            models,
            fixed_norm=fixed_norm,
            W=int(W),
            H=int(H),
            edge_res=int(edge_res),
            samples_per_seg=int(samples_per_seg),
            rlog_min=float(rlog_min),
            rlog_max=float(rlog_max),
            tube_margin_px=1.5,
        )
        if isinstance(tube_union, np.ndarray):
            data["tube_union_RR"] = tube_union.astype(np.uint8)
        if isinstance(skel, dict):
            perP = skel.get("perP_edge", None)
            perR = skel.get("perR_edge", None)
            perS = skel.get("perS", None)
            perG = skel.get("perG", None)
            if isinstance(perP, list) and isinstance(perR, list) and isinstance(perS, list):
                K = int(min(len(perP), len(perR), len(perS)))
                data["skel_K"] = np.asarray(K, dtype=np.int32)
                data["skel_Nj"] = np.asarray(
                    [int(perP[k].shape[0]) if isinstance(perP[k], np.ndarray) else 0 for k in range(K)],
                    dtype=np.int32,
                )
                for k in range(K):
                    if isinstance(perP[k], np.ndarray):
                        data[f"skel_P_edge_{k:03d}"] = perP[k].astype(np.float32)
                    if isinstance(perR[k], np.ndarray):
                        data[f"skel_R_edge_{k:03d}"] = perR[k].astype(np.float32)
                    if isinstance(perS[k], np.ndarray):
                        data[f"skel_S_{k:03d}"] = perS[k].astype(np.int32)
                    if isinstance(perG, list) and k < len(perG) and isinstance(perG[k], np.ndarray):
                        data[f"skel_G_edge_{k:03d}"] = perG[k].astype(np.int32)
    except Exception as e:
        data["export_warn"] = np.asarray(f"skeleton_pack_failed: {type(e).__name__}: {e}")

    np.savez_compressed(out_npz_path, **data)
    print(f"[pre_topo_last] exported: {out_npz_path}")
import torch

def resize_mask(alpha_11RR, H, W, *, down_mode="avg"):
    # alpha_11RR: (1,1,R,R)
    R_h, R_w = alpha_11RR.shape[-2:]
    if (R_h, R_w) == (H, W):
        return alpha_11RR.clamp(0, 1)

    # downsample: use area/avg/max to avoid aliasing
    if (R_h > H) or (R_w > W):
        if down_mode == "max":
            return torch.nn.functional.adaptive_max_pool2d(alpha_11RR, (H, W)).clamp(0, 1)
        else:
            return torch.nn.functional.adaptive_avg_pool2d(alpha_11RR, (H, W)).clamp(0, 1)

    # upsample: bilinear is fine
    return torch.nn.functional.interpolate(
        alpha_11RR, size=(H, W), mode="bilinear", align_corners=False
    ).clamp(0, 1)



# ---------------- pre-word export: harden -> (optional erode) -> region partition ----------------
@torch.no_grad()
def preword_harden01(alpha_11RR: torch.Tensor, thr: float = 0.5) -> torch.Tensor:
    """alpha_11RR -> {0,1} float mask (1,1,R,R)."""
    return (alpha_11RR > float(thr)).to(dtype=torch.float32).clamp(0.0, 1.0)


@torch.no_grad()
def preword_erode01_square(mask_11RR: torch.Tensor, r: int) -> torch.Tensor:
    """
    Erosion on {0,1} mask using square struct element (fast torch maxpool trick).
    mask - erode ~= 1 - dilate(1-mask).
    """
    r = int(r)
    if r <= 0:
        return mask_11RR
    inv = (1.0 - mask_11RR).clamp(0.0, 1.0)
    k = 2 * r + 1
    inv_dil = F.max_pool2d(inv, kernel_size=k, stride=1, padding=r)
    return (1.0 - inv_dil).clamp(0.0, 1.0)


@torch.no_grad()
def preword_letters_stack(a_letters_list, *, thr: float = 0.5) -> Optional[torch.Tensor]:
    """
    Pack per-letter alpha list -> (N,R,R) float in [0,1] (CPU-friendly later).
    """
    if (not a_letters_list) or (not isinstance(a_letters_list, (list, tuple))):
        return None
    try:
        xs = []
        for a in a_letters_list:
            if not isinstance(a, torch.Tensor):
                continue
            if a.ndim != 4:
                continue
            xs.append(a[0, 0].clamp(0.0, 1.0))
        if not xs:
            return None
        return torch.stack(xs, dim=0)
    except Exception:
        return None


def _safe_token(s: str) -> str:
    t = str(s)
    out = []
    for ch in t:
        if ch.isalnum() or ch in ("-", "_"):
            out.append(ch)
        else:
            out.append("_")
    y = "".join(out).strip("_")
    return y if y else "x"


def _parse_ocr_l2_targets(spec: str) -> Tuple[Set[str], Set[int]]:
    """
    Parse target selector for snapshot export.
    Examples:
      ""            -> all letters
      "a,e,m"       -> chars {'a','e','m'}
      "idx:0,idx:3" -> indices {0,3}
      "#2,#5"       -> indices {2,5}
      "camel"       -> chars {'c','a','m','e','l'}
    """
    chars: Set[str] = set()
    idxs: Set[int] = set()
    text = str(spec).strip()
    if len(text) == 0:
        return chars, idxs

    toks = [x.strip() for x in text.replace(" ", ",").split(",") if len(x.strip()) > 0]
    if len(toks) == 1:
        t0 = toks[0]
        low = t0.lower()
        if (not low.startswith("idx:")) and (not t0.startswith("#")) and (len(t0) > 1):
            toks = list(t0)

    for tok in toks:
        low = tok.lower()
        if low.startswith("idx:"):
            try:
                idxs.add(int(low.split(":", 1)[1]))
            except Exception:
                pass
            continue
        if tok.startswith("#"):
            try:
                idxs.add(int(tok[1:]))
            except Exception:
                pass
            continue
        if len(tok) > 0:
            chars.add(tok[0])
    return chars, idxs


def _is_ocr_l2_target(k: int, ch: str, char_targets: Set[str], idx_targets: Set[int]) -> bool:
    if len(char_targets) == 0 and len(idx_targets) == 0:
        return True
    if int(k) in idx_targets:
        return True
    if str(ch) in char_targets:
        return True
    return False


@torch.no_grad()
def _alpha_to_ocr_u8(
    alpha_11rr: torch.Tensor,
    *,
    image_res: int,
    pad_px: int,
    invert: bool = False,
    thr: float = 0.45,
) -> np.ndarray:
    """
    Convert (1,1,R,R) alpha into centered OCR grayscale square image.
    Default output: black glyph on white background.
    """
    image_res = int(max(16, image_res))
    pad_px = int(max(0, pad_px))
    a = alpha_11rr[0, 0].detach().float().clamp(0.0, 1.0).cpu().numpy()
    m = (a > float(thr))
    if int(m.sum()) <= 0:
        bg = 0 if bool(invert) else 255
        return np.full((image_res, image_res), bg, dtype=np.uint8)

    ys, xs = np.where(m)
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    crop = a[y0:y1 + 1, x0:x1 + 1]
    if pad_px > 0:
        crop = np.pad(crop, ((pad_px, pad_px), (pad_px, pad_px)), mode="constant", constant_values=0.0)

    h, w = int(crop.shape[0]), int(crop.shape[1])
    s = int(max(1, h, w))
    sq = np.zeros((s, s), dtype=np.float32)
    oy = (s - h) // 2
    ox = (s - w) // 2
    sq[oy:oy + h, ox:ox + w] = crop

    if bool(invert):
        arr = np.clip(sq * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    else:
        arr = np.clip((1.0 - sq) * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    resampling = getattr(Image, "Resampling", Image)
    img = Image.fromarray(arr, mode="L").resize((image_res, image_res), resample=resampling.BILINEAR)
    return np.asarray(img, dtype=np.uint8)


@torch.no_grad()
def export_l2_letter_snapshots_for_ocr(
    *,
    models: List[SkeletonCharDeform],
    chars: List[str],
    joint_xy0_list: List[torch.Tensor],
    a_letters_list: List[torch.Tensor],
    it_end: int,
    out_root: str,
    image_res: int,
    pad_px: int,
    invert: bool,
    char_targets: Set[str],
    idx_targets: Set[int],
) -> int:
    """
    Export per-letter snapshot:
      - OCR image png (from current per-letter alpha)
      - per-sample npz: joint_xy, joint_xy0, delta_joint_xy, affine params
      - append one-line json manifest
    """
    if len(models) == 0 or len(a_letters_list) == 0:
        return 0
    os.makedirs(out_root, exist_ok=True)
    img_dir = os.path.join(out_root, "images")
    npz_dir = os.path.join(out_root, "params")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(npz_dir, exist_ok=True)
    manifest_path = os.path.join(out_root, "manifest.jsonl")

    K = min(len(models), len(chars), len(a_letters_list), len(joint_xy0_list))
    recs: List[Dict[str, object]] = []
    saved = 0

    for k in range(K):
        ch = str(chars[k])
        if not _is_ocr_l2_target(k, ch, char_targets, idx_targets):
            continue
        a = a_letters_list[k]
        if (not isinstance(a, torch.Tensor)) or a.ndim != 4:
            continue
        m = models[k]
        jxy = m.joint_xy.detach().cpu().float() if hasattr(m, "joint_xy") else torch.zeros((0, 2), dtype=torch.float32)
        j0 = joint_xy0_list[k]
        if isinstance(j0, torch.Tensor):
            j0 = j0.detach().cpu().float()
        else:
            j0 = torch.as_tensor(j0, dtype=torch.float32)

        shape_match = (tuple(jxy.shape) == tuple(j0.shape))
        if shape_match:
            dxy = (jxy - j0)
        else:
            n = int(min(jxy.shape[0], j0.shape[0]))
            dxy = (jxy[:n] - j0[:n]) if n > 0 else torch.zeros((0, 2), dtype=torch.float32)

        img_u8 = _alpha_to_ocr_u8(
            a,
            image_res=int(image_res),
            pad_px=int(pad_px),
            invert=bool(invert),
        )
        stem = f"it{int(it_end):06d}_idx{k:03d}_{_safe_token(ch)}"
        img_rel = os.path.join("images", f"{stem}.png")
        npz_rel = os.path.join("params", f"{stem}.npz")
        Image.fromarray(img_u8, mode="L").save(os.path.join(out_root, img_rel))

        tr = m.translate.detach().cpu().float().view(-1).numpy() if hasattr(m, "translate") else np.zeros((2,), dtype=np.float32)
        ls = m.log_scale.detach().cpu().float().view(-1).numpy() if hasattr(m, "log_scale") else np.zeros((1,), dtype=np.float32)
        lxy = m.log_scale_xy.detach().cpu().float().view(-1).numpy() if hasattr(m, "log_scale_xy") else np.zeros((2,), dtype=np.float32)
        th = m.theta.detach().cpu().float().view(-1).numpy() if hasattr(m, "theta") else np.zeros((1,), dtype=np.float32)

        np.savez_compressed(
            os.path.join(out_root, npz_rel),
            char=np.asarray(ch),
            char_index=np.asarray(int(k), dtype=np.int32),
            iter=np.asarray(int(it_end), dtype=np.int32),
            image_u8=img_u8.astype(np.uint8),
            joint_xy=jxy.numpy().astype(np.float32),
            joint_xy0=j0.numpy().astype(np.float32),
            delta_joint_xy=dxy.numpy().astype(np.float32),
            delta_l2_norm=np.asarray(float(torch.linalg.norm(dxy).item()) if int(dxy.numel()) > 0 else 0.0, dtype=np.float32),
            joint_shape_match=np.asarray(bool(shape_match)),
            translate=tr.astype(np.float32),
            log_scale=ls.astype(np.float32),
            log_scale_xy=lxy.astype(np.float32),
            theta=th.astype(np.float32),
        )

        recs.append(
            {
                "iter": int(it_end),
                "char": ch,
                "char_index": int(k),
                "image_file": img_rel,
                "param_file": npz_rel,
                "joint_shape_match": bool(shape_match),
                "delta_l2_norm": float(torch.linalg.norm(dxy).item()) if int(dxy.numel()) > 0 else 0.0,
                "mask_area_px": int((a[0, 0] > 0.45).sum().item()),
            }
        )
        saved += 1

    if len(recs) > 0:
        with open(manifest_path, "a", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return int(saved)


@torch.no_grad()
def preword_partition_regions(
    mask_core_11RR: torch.Tensor,
    a_letters_list,
    *,
    letter_thr: float = 0.5,
    letter_dilate_px: int = 2,
) -> Optional[np.ndarray]:
    """
    Return labels_RR int32 in [-1..K-1].
    -1: background
    inside mask_core: assign to nearest letter via distance_transform_edt if available,
    otherwise fallback to argmax(alpha).
    """
    if (not a_letters_list) or (not isinstance(mask_core_11RR, torch.Tensor)) or mask_core_11RR.ndim != 4:
        return None

    mask_bin = (mask_core_11RR[0, 0] > 0.5).detach().cpu().numpy().astype(bool)
    K = int(len(a_letters_list))
    if K <= 0:
        return None

    # prepare per-letter bins (optionally dilated a bit for better coverage)
    bins = []
    for a in a_letters_list:
        if not isinstance(a, torch.Tensor) or a.ndim != 4:
            bins.append(None)
            continue
        b = (a[0, 0] > float(letter_thr)).to(dtype=torch.float32).view(1, 1, a.shape[-2], a.shape[-1])
        rad = int(max(0, int(letter_dilate_px)))
        if rad > 0:
            k = 2 * rad + 1
            b = F.max_pool2d(b, kernel_size=k, stride=1, padding=rad)
        bins.append((b[0, 0] > 0.5).detach().cpu().numpy().astype(bool))

    # fallback: argmax soft alpha (fast)
    if distance_transform_edt is None:
        try:
            stack = torch.stack([a[0, 0].clamp(0.0, 1.0) for a in a_letters_list], dim=0)  # (K,R,R)
            labels = torch.argmax(stack, dim=0).detach().cpu().numpy().astype(np.int32)
            labels[~mask_bin] = -1
            return labels
        except Exception:
            return None

    # DT-based nearest ownership
    dts = []
    for b in bins:
        if b is None:
            # large distance for invalid
            dts.append(np.full(mask_bin.shape, 1e6, dtype=np.float32))
            continue
        # edt returns distance to nearest zero; (~b) has zeros inside b => dt gives distance to b
        dt = distance_transform_edt(~b).astype(np.float32)
        dts.append(dt)
    dt_stack = np.stack(dts, axis=0)  # (K,R,R)
    labels = np.argmin(dt_stack, axis=0).astype(np.int32)
    labels[~mask_bin] = -1
    return labels


def preword_labels_to_panel_png(
    *,
    mask_hard_RR: np.ndarray,   # bool
    labels_RR: Optional[np.ndarray],  # int32, -1 bg
    out_path: str,
    # NEW: skeleton overlay (edge_res coords)
    skel: Optional[Dict[str, object]] = None,
    vis_res: int = 256,
) -> None:
    """
    Save a single visualization (vis_res x vis_res):
      - background: black
      - mask: white
      - region boundaries: red
      - skeleton overlay: per-letter colored edges + joints + radius circles
    """
    H0, W0 = mask_hard_RR.shape
    vis_res = int(vis_res)
    if vis_res <= 0:
        vis_res = 256

    # (A) nearest resample to vis_res if needed (keeps labels crisp)
    if (H0 != vis_res) or (W0 != vis_res):
        ys = (np.arange(vis_res) * (float(H0) / float(vis_res))).astype(np.int32)
        xs = (np.arange(vis_res) * (float(W0) / float(vis_res))).astype(np.int32)
        ys = np.clip(ys, 0, H0 - 1)
        xs = np.clip(xs, 0, W0 - 1)
        mask = mask_hard_RR[ys[:, None], xs[None, :]]
        lbl = labels_RR[ys[:, None], xs[None, :]] if labels_RR is not None else None
        scale = float(vis_res) / float(H0)
    else:
        mask = mask_hard_RR
        lbl = labels_RR
        scale = 1.0

    H, W = mask.shape
    # (B) base: black bg, white mask
    base = np.zeros((H, W, 3), dtype=np.uint8)
    base[mask] = np.array([255, 255, 255], dtype=np.uint8)

    # (C) boundaries in red
    if lbl is not None:
        m = mask
        edge = np.zeros((H, W), dtype=bool)
        for axis, sh in [(0, 1), (0, -1), (1, 1), (1, -1)]:
            lbl2 = np.roll(lbl, shift=sh, axis=axis)
            m2 = np.roll(m, shift=sh, axis=axis)
            edge |= (m & m2 & (lbl >= 0) & (lbl2 >= 0) & (lbl != lbl2))
        base[edge] = np.array([255, 0, 0], dtype=np.uint8)

    img = Image.fromarray(base, mode="RGB")
    draw = ImageDraw.Draw(img)

    # (D) skeleton overlay
    if isinstance(skel, dict):
        perP = skel.get("perP_edge", None)  # List[np.ndarray] (Nj,2)
        perR = skel.get("perR_edge", None)  # List[np.ndarray] (Nj,)
        perS = skel.get("perS", None)       # List[np.ndarray] (Ns,2)
        if isinstance(perP, list) and isinstance(perR, list) and isinstance(perS, list):
            K = min(len(perP), len(perR), len(perS))
            for k in range(K):
                col = _color_from_int_nonblack(int(k))
                Pk = perP[k]
                Rk = perR[k]
                Sk = perS[k]
                if not isinstance(Pk, np.ndarray) or Pk.size == 0:
                    continue
                Pk = Pk.astype(np.float32) * float(scale)
                if isinstance(Rk, np.ndarray) and Rk.size > 0:
                    Rk = Rk.astype(np.float32) * float(scale)
                else:
                    Rk = np.zeros((Pk.shape[0],), dtype=np.float32)

                # edges: stroke ranges (s,e) draw polyline segments
                if isinstance(Sk, np.ndarray) and Sk.size > 0:
                    Sk = Sk.reshape(-1, 2).astype(np.int32)
                    for se in Sk:
                        s = int(se[0]); e = int(se[1])
                        if e - s < 2:
                            continue
                        s = max(0, min(Pk.shape[0] - 1, s))
                        e = max(0, min(Pk.shape[0], e))
                        for j in range(s, e - 1):
                            x0, y0 = float(Pk[j, 0]), float(Pk[j, 1])
                            x1, y1 = float(Pk[j + 1, 0]), float(Pk[j + 1, 1])
                            draw.line([(x0, y0), (x1, y1)], fill=col, width=2)

                # joints + radius circles
                for j in range(Pk.shape[0]):
                    x, y = float(Pk[j, 0]), float(Pk[j, 1])
                    rr = float(Rk[j]) if j < Rk.shape[0] else 0.0
                    rr = max(0.0, rr)
                    # radius ring
                    if rr >= 0.5:
                        draw.ellipse((x - rr, y - rr, x + rr, y + rr), outline=col, width=1)
                    # joint dot
                    rdot = 2.2
                    draw.ellipse((x - rdot, y - rdot, x + rdot, y + rdot), fill=col)

    img.save(out_path)


def _rasterize_disks_bool_pil(
    centers_xy: np.ndarray,  # (N,2) float32
    radii: np.ndarray,       # (N,)  float32
    *,
    H: int,
    W: int,
    margin_px: float = 1.5,
) -> np.ndarray:
    """
    Rasterize union-of-disks into a bool mask using PIL (fast enough at save_every cadence).
    margin_px expands disks to make inclusion robust (guarantee-like).
    """
    H = int(H); W = int(W)
    if (centers_xy is None) or (radii is None) or (centers_xy.size == 0) or (radii.size == 0):
        return np.zeros((H, W), dtype=bool)
    img = Image.new("L", (W, H), 0)
    dr = ImageDraw.Draw(img)
    c = centers_xy.reshape(-1, 2).astype(np.float32)
    r = radii.reshape(-1).astype(np.float32)
    m = float(margin_px)
    for (x, y), rr in zip(c, r):
        rr2 = float(rr) + m
        if rr2 <= 0.1:
            continue
        x0 = x - rr2; y0 = y - rr2; x1 = x + rr2; y1 = y + rr2
        dr.ellipse((x0, y0, x1, y1), fill=255)
    return (np.array(img, dtype=np.uint8) > 0)


@torch.no_grad()
def preword_collect_tubes_and_skeleton_from_models(
    models: List["SkeletonCharDeform"],
    *,
    fixed_norm: Tuple[torch.Tensor, float, torch.Tensor],
    W: int,
    H: int,
    edge_res: int,
    samples_per_seg: int,
    rlog_min: float,
    rlog_max: float,
    tube_margin_px: float = 1.5,
) -> Tuple[List[np.ndarray], Dict[str, object], np.ndarray]:
    """
    Build per-letter tube masks (joint_disk/capsule approximation) + skeleton packs in edge_res coords.
    Returns:
      tube_masks: List[bool(H,W)]
      skel: {"perP_edge": List[np.ndarray], "perR_edge": List[np.ndarray], "perS": List[np.ndarray], "perG": List[np.ndarray]}
      tube_union: bool(H,W)
    """
    if (models is None) or (len(models) <= 0):
        z = np.zeros((int(edge_res), int(edge_res)), dtype=bool)
        return [], {"perP_edge": [], "perR_edge": [], "perS": []}, z

    device = None
    try:
        if hasattr(models[0], "joint_xy") and isinstance(models[0].joint_xy, torch.Tensor):
            device = models[0].joint_xy.device
    except Exception:
        device = None
    if device is None:
        device = torch.device("cpu")

    src_center0, sN0, dst_center0 = fixed_norm
    sN0 = float(sN0)
    sR = float(edge_res) / float(W)

    per_centers, per_radii, perP, perR, perS = collect_per_char_samples_canvas(
        models,
        W=int(W), H=int(H), device=device,
        samples_per_seg=int(samples_per_seg),
        rlog_min=float(rlog_min), rlog_max=float(rlog_max),
    )

    tube_masks: List[np.ndarray] = []
    perP_edge: List[np.ndarray] = []
    perR_edge: List[np.ndarray] = []
    perS_np: List[np.ndarray] = []
    perG_np: List[np.ndarray] = []

    tube_union = np.zeros((int(edge_res), int(edge_res)), dtype=bool)

    K = int(len(models))
    for k in range(K):
        # ---- skeleton joints (edge_res coords) ----
        Pk = perP[k].to(dtype=torch.float32)
        Rk = perR[k].to(dtype=torch.float32).view(-1)
        Pn = apply_canvas_normalize(Pk, src_center0, sN0, dst_center0) * float(sR)
        Rn = (Rk * float(sN0)) * float(sR)
        Pn_np = Pn.detach().cpu().numpy().astype(np.float32)
        Rn_np = Rn.detach().cpu().numpy().astype(np.float32)
        perP_edge.append(Pn_np)
        perR_edge.append(Rn_np)
        try:
            Sn = perS[k].detach().cpu().numpy().astype(np.int32).reshape(-1, 2)
        except Exception:
            Sn = np.zeros((0, 2), dtype=np.int32)
        perS_np.append(Sn)
        try:
            Ge = getattr(models[k], "graph_edges", None)
            if isinstance(Ge, torch.Tensor) and Ge.numel() > 0:
                Gn = Ge.detach().cpu().numpy().astype(np.int32).reshape(-1, 2)
            else:
                Gn = np.zeros((0, 2), dtype=np.int32)
        except Exception:
            Gn = np.zeros((0, 2), dtype=np.int32)
        perG_np.append(Gn)

        # ---- tube samples (edge_res coords) ----
        ck = per_centers[k]
        rk = per_radii[k]
        if (ck is None) or (not isinstance(ck, torch.Tensor)) or (ck.numel() == 0):
            # fallback: just joint disks
            ck_n = Pn
            rk_n = Rn
        else:
            ck = ck.to(dtype=torch.float32)
            rk = rk.to(dtype=torch.float32).view(-1)
            ck_n = apply_canvas_normalize(ck, src_center0, sN0, dst_center0) * float(sR)
            rk_n = (rk * float(sN0)) * float(sR)

        c_np = ck_n.detach().cpu().numpy().astype(np.float32).reshape(-1, 2)
        r_np = rk_n.detach().cpu().numpy().astype(np.float32).reshape(-1)
        mk = _rasterize_disks_bool_pil(
            c_np, r_np,
            H=int(edge_res), W=int(edge_res),
            margin_px=float(tube_margin_px),
        )
        tube_masks.append(mk)
        tube_union |= mk

    skel = {"perP_edge": perP_edge, "perR_edge": perR_edge, "perS": perS_np, "perG": perG_np}
    return tube_masks, skel, tube_union
import numpy as np, math

def _pca_theta(P: np.ndarray) -> float:
    """Compute PCA principal axis angle (radians) for a 2D point cloud P (Nx2)."""
    if P is None or len(P) < 2:
        return 0.0
    X = np.asarray(P, np.float64)
    X -= X.mean(axis=0, keepdims=True)
    C = np.cov(X.T)
    w, v = np.linalg.eigh(C)
    axis = v[:, np.argmax(w)]
    return float(math.atan2(axis[1], axis[0]))


def _resolve_topo_target_mask(
    *,
    topo_target_mask_source: str,
    pack_fill_11RR: Optional[torch.Tensor],
    mask_vsd_pre_tidy_11RR: Optional[torch.Tensor],
    post_tidy_fill_11RR: Optional[torch.Tensor] = None,
) -> Tuple[Optional[torch.Tensor], str]:
    """Choose the mask written into preword_pack for topo M*.

    `post_tidy_fill` is the new default: use tidy-updated fill when available,
    otherwise fall back to the current pack fill, and finally the legacy VSD
    snapshot if nothing else exists.
    """
    src = str(topo_target_mask_source).strip().lower()
    if src == "vsd_pre_tidy":
        return mask_vsd_pre_tidy_11RR, "vsd_pre_tidy"
    if src == "current_fill":
        if isinstance(pack_fill_11RR, torch.Tensor) and pack_fill_11RR.numel() > 0:
            return pack_fill_11RR, "current_fill"
        return mask_vsd_pre_tidy_11RR, "vsd_pre_tidy_fallback"
    if src == "post_tidy_fill":
        if isinstance(post_tidy_fill_11RR, torch.Tensor) and post_tidy_fill_11RR.numel() > 0:
            return post_tidy_fill_11RR, "post_tidy_fill"
        if isinstance(pack_fill_11RR, torch.Tensor) and pack_fill_11RR.numel() > 0:
            return pack_fill_11RR, "current_fill_fallback"
        return mask_vsd_pre_tidy_11RR, "vsd_pre_tidy_fallback"
    raise ValueError(f"unknown topo_target_mask_source: {topo_target_mask_source}")

@torch.no_grad()
def dump_preword_pack(
    *,
    out_dir: str,
    tag: str,
    a_fill_11RR: torch.Tensor,
    a_letters_list,
    chars: List[str],
    word_close_radius: int,
    # NEW: strong constraint + skeleton overlay inputs
    save_pca_theta0: bool = True,  # ✅ 新增: 保存每个字母的L0骨架PCA角
    models: Optional[List["SkeletonCharDeform"]] = None,
    fixed_norm: Optional[Tuple[torch.Tensor, float, torch.Tensor]] = None,
    W: int = 256,
    H: int = 256,
    edge_res: int = 256,
    samples_per_seg: int = 10,
    rlog_min: float = -0.7,
    rlog_max: float = 0.7,
    tube_margin_px: float = 1.5,
    vis_res: int = 256,
    hard_thr: float = 0.5,
    do_erode: bool = False,
    mask_vsd_11RR: Optional[torch.Tensor] = None,
    mask_topo_target_11RR: Optional[torch.Tensor] = None,
    mask_topo_target_source: str = "",
    template_theta0_list: Optional[List[float]] = None,  # ✅ NEW: per-letter L0 theta (radians), length K
    erode_r_override: int = -1,
    letter_thr: float = 0.5,
    letter_dilate_px: int = 2,
    template_joint_xy_glyph_list: Optional[List[torch.Tensor]] = None,  # ✅ NEW
) -> None:
    os.makedirs(out_dir, exist_ok=True)
    # (0) build tube masks + skeleton from joint/radius/capsule (STRONG CONSTRAINT)
    tube_masks = None
    tube_union = None
    skel = None
    if (models is not None) and (fixed_norm is not None) and (int(edge_res) > 0):
        try:
            tube_masks, skel, tube_union = preword_collect_tubes_and_skeleton_from_models(
                models,
                fixed_norm=fixed_norm,
                W=int(W), H=int(H),
                edge_res=int(edge_res),
                samples_per_seg=int(samples_per_seg),
                rlog_min=float(rlog_min),
                rlog_max=float(rlog_max),
                tube_margin_px=float(tube_margin_px),
            )
        except Exception:
            tube_masks, skel, tube_union = None, None, None

    # (1) harden
    hard_11RR = preword_harden01(a_fill_11RR, thr=float(hard_thr))

    # (2) optional erode by word-close radius (or override)
    er = int(erode_r_override) if int(erode_r_override) >= 0 else int(word_close_radius)
    core_11RR = preword_erode01_square(hard_11RR, er) if bool(do_erode) else hard_11RR

    # NEW: ensure tube pixels are INCLUDED in partition domain (avoid “tube fell into background”)
    if isinstance(tube_union, np.ndarray) and tube_union.dtype == bool and tube_union.shape == (int(edge_res), int(edge_res)):
        tu = torch.from_numpy(tube_union.astype(np.uint8)).to(device=hard_11RR.device).view(1, 1, int(edge_res), int(edge_res)).float()
        hard_11RR = ((hard_11RR > 0.5) | (tu > 0.5)).float()
        core_11RR = ((core_11RR > 0.5) | (tu > 0.5)).float()
    # (3) partition regions
    labels = preword_partition_regions(
        core_11RR,
        a_letters_list,
        letter_thr=float(letter_thr),
        letter_dilate_px=int(letter_dilate_px),
    )

    # NEW: STRONG CONSTRAINT FIX (forced): each letter’s tube must belong to its own region
    if (labels is not None) and isinstance(tube_masks, list) and (len(tube_masks) > 0):
        try:
            K = min(len(tube_masks), int(len(chars)))
            # make sure labels outside hard mask are -1
            mask_hard = (hard_11RR[0, 0] > 0.5).detach().cpu().numpy().astype(bool)
            labels = labels.astype(np.int32)
            labels[~mask_hard] = -1

            # forced reclaim
            for k in range(K):
                mk = tube_masks[k]
                if isinstance(mk, np.ndarray) and mk.dtype == bool and mk.shape == labels.shape:
                    labels[mk] = int(k)

            # fill any remaining holes inside mask_hard by nearest labeled pixel (optional but stabilizes visualization)
            holes = mask_hard & (labels < 0)
            if holes.any():
                try:
                    good = mask_hard & (labels >= 0)
                    if good.any() and (distance_transform_edt is not None):
                        # nearest neighbor indices to GOOD pixels
                        _, inds = distance_transform_edt(~good, return_indices=True)
                        oy, ox = np.nonzero(holes)
                        ny = inds[0, oy, ox]
                        nx = inds[1, oy, ox]
                        labels[oy, ox] = labels[ny, nx]
                except Exception:
                    pass
        except Exception:
            pass

    # (4) output per-word panel png
    mask_hard = (hard_11RR[0, 0] > 0.5).detach().cpu().numpy().astype(bool)
    panel_path = os.path.join(out_dir, f"preword_panel_{tag}.png")
    preword_labels_to_panel_png(
        mask_hard_RR=mask_hard,
        labels_RR=labels,
        out_path=panel_path,
        skel=skel,
        vis_res=int(vis_res),
    )

    # data interface for downstream region partition / topo restore
    npz_path = os.path.join(out_dir, f"preword_pack_{tag}.npz")
    data = {}
    try:
        data["mask_hard_RR"] = hard_11RR[0, 0].detach().cpu().float().numpy()
        data["mask_core_RR"] = core_11RR[0, 0].detach().cpu().float().numpy()
        # VSD-seen stable mask captured at end of VSD step (pre-tidy).
        # If not provided, fall back to a_fill_11RR (whatever the caller passed).
        _m_vsd = mask_vsd_11RR if (mask_vsd_11RR is not None) else a_fill_11RR
        data["mask_vsd_11RR"] = _m_vsd[0, 0].detach().cpu().float().numpy()
        _m_topo = mask_topo_target_11RR if (mask_topo_target_11RR is not None) else _m_vsd
        data["mask_topo_target_11RR"] = _m_topo[0, 0].detach().cpu().float().numpy()
        data["mask_topo_target_source"] = np.asarray(
            str(mask_topo_target_source or ("mask_topo_target_11RR" if (mask_topo_target_11RR is not None) else "mask_vsd_11RR"))
        )
        if labels is not None:
            data["labels_RR"] = labels.astype(np.int32)
        data["chars"] = np.array(list(chars))

        # ✅ NEW: 保存每个字母L0的PCA角(以骨架edge_res空间为准)
        if bool(save_pca_theta0) and isinstance(models, list) and fixed_norm is not None:
            try:
                src_center, sN, dst_center = fixed_norm
                src_center = src_center.detach().cpu().float().view(1, 2)
                dst_center = dst_center.detach().cpu().float().view(1, 2)
                sN = float(sN)
                theta0_list = []
                for m in models:
                    P_edge, _ = _joints_canvas_and_radii(
                        m, W=int(W), H=int(H),
                        rlog_min=float(rlog_min), rlog_max=float(rlog_max),
                    )
                    # ✅ CPU-only: 统一到CPU，避免 cuda/cpu 混用
                    P_edge_cpu = P_edge.detach().cpu().float()
                    Pn_cpu = apply_canvas_normalize(
                        P_edge_cpu,
                        src_center,        # 已经是cpu float(1,2)
                        float(sN),
                        dst_center,        # 已经是cpu float(1,2)
                    )
                    th = float(_pca_theta(Pn_cpu.numpy()))
                    theta0_list.append(th)
                data["skel_theta0_pca_rad"] = np.asarray(theta0_list, np.float32)
                data["skel_theta0_pca_deg"] = np.asarray(theta0_list, np.float32) * (180.0 / np.pi)
            except Exception as e:
                print(f"Error in saving PCA theta0: {e}")
        # ✅ NEW: save per-letter L0 theta (radians) for topo orientation lock
        # Stored as an array to match your request.
        if template_theta0_list is not None:
            try:
                th = np.asarray(list(template_theta0_list), dtype=np.float32).reshape(-1)
                Kc = int(len(chars))
                # pad / truncate to exactly K chars
                if th.shape[0] < Kc:
                    th2 = np.zeros((Kc,), dtype=np.float32)
                    th2[: th.shape[0]] = th
                    th = th2
                elif th.shape[0] > Kc:
                    th = th[:Kc]
                data["skel_theta0_rad"] = th
                data["skel_theta0_deg"] = th * (180.0 / np.pi)  # debug convenience
            except Exception as e:
                print(f"Error in template theta0 list: {e}")
        # NEW: save tube union for debugging (single array, small)
        # NEW: save tube union for debugging (single array, small)
        if isinstance(tube_union, np.ndarray):
            data["tube_union_RR"] = tube_union.astype(np.uint8)

        # ✅ NEW: save per-letter tube masks (K, RR, RR) so unified_topo can reclaim appendages after remap/rebuild
        if isinstance(tube_masks, list) and len(tube_masks) > 0:
            try:
                K = min(len(tube_masks), int(len(chars)))
                tm_list = []
                for k in range(K):
                    mk = tube_masks[k]
                    if isinstance(mk, np.ndarray) and mk.shape == (int(edge_res), int(edge_res)):
                        tm_list.append(mk.astype(np.uint8))
                    else:
                        # fallback empty mask if missing / wrong shape
                        tm_list.append(np.zeros((int(edge_res), int(edge_res)), np.uint8))
                data["tube_masks_RR"] = np.stack(tm_list, axis=0)  # (K, RR, RR)
            except Exception:
                pass
        # ✅ NEW: save "ideal" skeleton reference in edge_res coords: skel_Pref_edge_###
        # template_joint_xy_glyph_list: List[Tensor(Nj,2)] in *glyph joint* coords (same as m.joint_xy)
        if (template_joint_xy_glyph_list is not None) and (models is not None) and (fixed_norm is not None):
            try:
                src_center0, sN0, dst_center0 = fixed_norm
                src_center0 = src_center0.detach().to(device=models[0].joint_xy.device, dtype=torch.float32).view(1, 2)
                dst_center0 = dst_center0.detach().to(device=models[0].joint_xy.device, dtype=torch.float32).view(1, 2)
                sN0 = float(sN0)
                sR = float(edge_res) / float(W)

                Kref = min(len(models), len(template_joint_xy_glyph_list))
                for k in range(Kref):
                    m = models[k]
                    tpl = template_joint_xy_glyph_list[k]
                    if not isinstance(tpl, torch.Tensor):
                        continue
                    if (tpl.numel() == 0) or (not hasattr(m, "joint_xy")):
                        continue
                    if tuple(tpl.shape) != tuple(m.joint_xy.shape):
                        # joint 数必须一致，否则 topo 的 dir/shrink 对不上索引
                        continue

                    # 1) 用 template 临时替换 joint_xy
                    old_xy = m.joint_xy.data.detach().clone()
                    m.joint_xy.data.copy_(tpl.to(device=m.joint_xy.device, dtype=m.joint_xy.dtype))

                    # 2) 走训练侧同一条 forward 得到 canvas 坐标
                    P_c_ref, _ = _joints_canvas_and_radii(
                        m, W=int(W), H=int(H),
                        rlog_min=float(rlog_min), rlog_max=float(rlog_max),
                    )  # P_c_ref: canvas px

                    # 3) 恢复原 joint_xy
                    m.joint_xy.data.copy_(old_xy)

                    # 4) canvas -> fixed_norm -> edge_res（跟你 skel_P_edge_### 一致）
                    Pn = apply_canvas_normalize(P_c_ref.to(dtype=torch.float32), src_center0, sN0, dst_center0)
                    Pref_edge = (Pn * float(sR)).detach().cpu().numpy().astype(np.float32)

                    data[f"skel_Pref_edge_{k:03d}"] = Pref_edge
            except Exception:
                pass


        # NEW: save skeleton (optional; small K)
        if isinstance(skel, dict):
            try:
                perP_edge = skel.get("perP_edge", None)
                perR_edge = skel.get("perR_edge", None)
                perS = skel.get("perS", None)
                perG = skel.get("perG", None)
                if isinstance(perP_edge, list) and isinstance(perR_edge, list) and isinstance(perS, list):
                    data["skel_K"] = int(len(perP_edge))
                    try:
                        data["skel_Nj"] = np.asarray(
                            [int(p.shape[0]) if isinstance(p, np.ndarray) else 0 for p in perP_edge],
                            dtype=np.int32,
                        )
                    except Exception:
                        pass
                    for k in range(len(perP_edge)):
                        if isinstance(perP_edge[k], np.ndarray):
                            data[f"skel_P_edge_{k:03d}"] = perP_edge[k].astype(np.float32)
                        if isinstance(perR_edge[k], np.ndarray):
                            data[f"skel_R_edge_{k:03d}"] = perR_edge[k].astype(np.float32)
                        if isinstance(perS[k], np.ndarray):
                            data[f"skel_S_{k:03d}"] = perS[k].astype(np.int32)
                        if isinstance(perG, list) and k < len(perG) and isinstance(perG[k], np.ndarray):
                            data[f"skel_G_edge_{k:03d}"] = perG[k].astype(np.int32)
            except Exception:
                pass

        # ✅ NEW: save weld(super-node) info per letter for standalone topo
        # Prefer weld_gid_per_joint if present; also save weld_pairs as a fallback.
        if isinstance(models, list) and len(models) > 0:
            try:
                Kc = int(len(chars))
                for k in range(min(Kc, len(models))):
                    m = models[k]
                    # per-joint group id (len Nj). Only ids that appear >=2 will be enforced by topo.
                    gid = getattr(m, "weld_gid_per_joint", None)
                    if gid is not None:
                        try:
                            g = torch.as_tensor(gid, dtype=torch.int32).detach().cpu().numpy().reshape(-1)
                            data[f"skel_weld_gid_{k:03d}"] = g.astype(np.int32)
                        except Exception:
                            pass
                    # explicit pair list (N,2)
                    wp = getattr(m, "weld_pairs", None)
                    if wp is not None:
                        try:
                            if isinstance(wp, torch.Tensor):
                                p = wp.detach().cpu().numpy()
                            else:
                                p = np.asarray(wp)
                            p = p.reshape(-1, 2).astype(np.int32)
                            data[f"skel_weld_pairs_{k:03d}"] = p
                        except Exception:
                            pass
            except Exception:
                pass
        ls = preword_letters_stack(a_letters_list)
        if isinstance(ls, torch.Tensor):
            data["letters_stack_NRR"] = ls.detach().cpu().float().numpy()
        np.savez_compressed(npz_path, **data)
    except Exception:
        pass



# ---------------- post-tidy state loader + alpha rebuild (edge_res space, no stale caches) ----------------
def _load_tidy_post_state_npz(post_npz_path: str, *, device: torch.device) -> Dict[str, object]:
    """
    Load tidy-exported post_state_{tag}_edge{edge_res}.npz.
    Returns:
      {
        "W": int,
        "edge_res": int,
        "num_chars": int,
        "perP_edge": List[torch.Tensor] (Nj,2) float32 on device
        "perR_edge": List[torch.Tensor] (Nj,)  float32 on device
        "perS": List[torch.Tensor]      (Ns,2) int64   on device
      }
    """
    z = np.load(post_npz_path, allow_pickle=True)
    n = int(z["num_chars"])
    out = {
        "W": int(z.get("W", 256)),
        "edge_res": int(z.get("edge_res", 256)),
        "num_chars": int(n),
        "perP_edge": [],
        "perR_edge": [],
        "perS": [],
        "perE": [],
    }
    for k in range(n):
        P = z[f"P_edge_{k:03d}"].astype(np.float32).reshape(-1, 2)
        Rr = z[f"R_edge_{k:03d}"].astype(np.float32).reshape(-1)
        S = z.get(f"S_{k:03d}", np.zeros((0, 2), np.int64)).astype(np.int64).reshape(-1, 2)
        G = z.get(f"G_{k:03d}", np.zeros((0, 2), np.int64)).astype(np.int64).reshape(-1, 2)
        out["perP_edge"].append(torch.from_numpy(P).to(device=device, dtype=torch.float32))
        out["perR_edge"].append(torch.from_numpy(Rr).to(device=device, dtype=torch.float32))
        out["perS"].append(torch.from_numpy(S).to(device=device, dtype=torch.long))
        out["perE"].append(torch.from_numpy(G).to(device=device, dtype=torch.long))
    return out


@torch.no_grad()
def _collect_tube_samples_from_PRS_edge_res(
    P_edge: torch.Tensor,   # (Nj,2) in edge_res coords
    R_edge: torch.Tensor,   # (Nj,)  in edge_res px
    S: torch.Tensor,        # (Ns,2) strokes ranges [s,e)
    *,
    samples_per_seg: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Build tube samples in edge_res coords from joints + strokes.
    This intentionally mirrors collect_per_char_samples_canvas() but avoids any model/fixed_norm dependency.
    """
    if P_edge is None or P_edge.numel() == 0:
        return torch.zeros((0, 2), device=P_edge.device, dtype=torch.float32), torch.zeros((0,), device=P_edge.device, dtype=torch.float32)
    P = P_edge.to(dtype=torch.float32)
    Rr = R_edge.to(dtype=torch.float32).view(-1)
    Nj = int(P.shape[0])

    centers = [P]
    radii = [Rr]

    S = torch.as_tensor(S, device=P.device, dtype=torch.long).reshape(-1, 2)
    sp = int(max(2, samples_per_seg))

    # strokes are ranges (s,e); build polyline edges (j -> j+1)
    for se in S.tolist():
        s = int(se[0]); e = int(se[1])
        if e - s < 2:
            continue
        s = max(0, min(Nj - 1, s))
        e = max(0, min(Nj, e))
        for j in range(s, e - 1):
            p0 = P[j]; p1 = P[j + 1]
            r0 = Rr[j]; r1 = Rr[j + 1]
            t = torch.linspace(0.0, 1.0, steps=sp, device=P.device, dtype=torch.float32)
            pts = p0[None, :] * (1.0 - t[:, None]) + p1[None, :] * t[:, None]
            rs = r0 * (1.0 - t) + r1 * t
            centers.append(pts)
            radii.append(rs)

    C = torch.cat(centers, dim=0) if len(centers) > 1 else centers[0]
    RR = torch.cat(radii, dim=0) if len(radii) > 1 else radii[0]
    return C, RR


@torch.no_grad()
def _collect_tube_samples_from_PRE_edge_res(
    P_edge: torch.Tensor,
    R_edge: torch.Tensor,
    E: torch.Tensor,
    *,
    samples_per_seg: int,
    zero_radius_eps: float = 1e-4,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Collect tube samples from graph edges in edge_res coords."""
    if P_edge is None or P_edge.numel() == 0:
        return torch.zeros((0, 2), device=P_edge.device, dtype=torch.float32), torch.zeros((0,), device=P_edge.device, dtype=torch.float32)
    P = P_edge.to(dtype=torch.float32)
    Rr = R_edge.to(dtype=torch.float32).view(-1)
    Nj = int(P.shape[0])
    sp = int(max(2, samples_per_seg))

    centers = []
    radii = []

    active = (Rr > float(zero_radius_eps))
    if bool(active.any().item()):
        centers.append(P[active])
        radii.append(Rr[active])

    E = torch.as_tensor(E, device=P.device, dtype=torch.long).reshape(-1, 2)
    for ij in E.tolist():
        i = int(ij[0]); j = int(ij[1])
        if i < 0 or j < 0 or i >= Nj or j >= Nj or i == j:
            continue
        if (not bool(active[i].item())) or (not bool(active[j].item())):
            continue
        p0 = P[i]; p1 = P[j]
        r0 = Rr[i]; r1 = Rr[j]
        t = torch.linspace(0.0, 1.0, steps=sp, device=P.device, dtype=torch.float32)
        pts = p0[None, :] * (1.0 - t[:, None]) + p1[None, :] * t[:, None]
        rs = r0 * (1.0 - t) + r1 * t
        centers.append(pts)
        radii.append(rs)

    if len(centers) == 0:
        return torch.zeros((0, 2), device=P.device, dtype=torch.float32), torch.zeros((0,), device=P.device, dtype=torch.float32)
    C = torch.cat(centers, dim=0) if len(centers) > 1 else centers[0]
    RR = torch.cat(radii, dim=0) if len(radii) > 1 else radii[0]
    return C, RR


@torch.no_grad()
def build_word_alpha_edge_res_from_post_state(
    *,
    perP_edge: List[torch.Tensor],
    perR_edge: List[torch.Tensor],
    perS: List[torch.Tensor],
    perE: Optional[List[torch.Tensor]] = None,
    W: int,
    edge_res: int,
    device: torch.device,
    samples_per_seg: int,
    sigma: float,
    chunk: int,
    tube_mode: str = "samples",
    capsule_fill_mode: str = "solid",
    # same close/fill semantics as training
    char_close_radius: int,
    char_fill_recon_radius: int,
    word_close_radius: int,
    word_close_border_keep_px: int,
    word_bag_mode: Optional[str] = None,
    word_bag_out_radius: Optional[int] = None,
    word_bag_smooth_sigma: Optional[float] = None,
    word_bag_smooth_thr: Optional[float] = None,
    word_bag_anchor_radius: Optional[int] = None,
    word_bag_recon_iters: Optional[int] = None,
    word_bag_post_close_radius: Optional[int] = None,
    word_bag_fill_recon_radius: Optional[int] = None,
) -> Tuple[torch.Tensor, Dict]:
    """
    Rebuild a_word + per-letter alphas purely from tidy-exported post-state (edge_res coords).
    This avoids using any stale a_letters_list from the forward pass before tidy.
    """
    K = int(len(perP_edge))
    sR = float(edge_res) / float(W)
    sigma_R = float(sigma) * float(sR)
    tube_mode_l = str(tube_mode).lower()
    capsule_fill_mode_l = str(capsule_fill_mode).lower()

    a_letters_list = []
    a_letters = None
    capsule_letters = 0
    capsule_disk_fallback_letters = 0
    sample_letters = 0
    for k in range(K):
        Pk = perP_edge[k].to(device=device, dtype=torch.float32)
        Rk = perR_edge[k].to(device=device, dtype=torch.float32).view(-1).clamp(min=0.0)
        Nj = int(Pk.shape[0])
        if int(Rk.shape[0]) != Nj:
            n = int(min(Nj, int(Rk.shape[0])))
            Pk = Pk[:n]
            Rk = Rk[:n]
            Nj = int(n)

        if tube_mode_l == "capsule":
            if Nj <= 0:
                a_i = torch.zeros((1, 1, int(edge_res), int(edge_res)), device=device, dtype=torch.float32)
            else:
                edges = None
                if isinstance(perE, list) and k < len(perE) and isinstance(perE[k], torch.Tensor) and perE[k].numel() > 0:
                    edges = _unique_undirected_edges(perE[k].to(device=device, dtype=torch.long))
                if edges is None or edges.numel() == 0:
                    if isinstance(perS, list) and k < len(perS) and isinstance(perS[k], torch.Tensor):
                        edges = _capsule_edges_from_strokes(perS[k].to(device=device, dtype=torch.long), Nj=int(Nj))
                    else:
                        edges = torch.zeros((0, 2), device=device, dtype=torch.long)

                if edges is None or edges.numel() == 0:
                    capsule_disk_fallback_letters += 1
                    a_i = R.soft_union_disks_alpha(
                        Pk, Rk,
                        H=int(edge_res), W=int(edge_res),
                        sigma=float(sigma_R), chunk=int(chunk),
                    ).clamp(0.0, 1.0)
                else:
                    edges = edges.reshape(-1, 2)
                    valid = (
                        (edges[:, 0] >= 0) & (edges[:, 0] < int(Nj)) &
                        (edges[:, 1] >= 0) & (edges[:, 1] < int(Nj)) &
                        (edges[:, 0] != edges[:, 1])
                    )
                    edges = edges[valid]
                    if edges.numel() == 0:
                        capsule_disk_fallback_letters += 1
                        a_i = R.soft_union_disks_alpha(
                            Pk, Rk,
                            H=int(edge_res), W=int(edge_res),
                            sigma=float(sigma_R), chunk=int(chunk),
                        ).clamp(0.0, 1.0)
                    else:
                        capsule_letters += 1
                        i0 = edges[:, 0]
                        i1 = edges[:, 1]
                        a_i = soft_union_capsules_alpha(
                            Pk[i0], Pk[i1],
                            Rk[i0], Rk[i1],
                            H=int(edge_res), W=int(edge_res),
                            sigma=float(sigma_R), chunk=int(chunk),
                            fill_mode=capsule_fill_mode_l,
                        ).clamp(0.0, 1.0)
        else:
            sample_letters += 1
            if isinstance(perE, list) and k < len(perE) and perE[k].numel() > 0:
                C, RR = _collect_tube_samples_from_PRE_edge_res(
                    Pk,
                    Rk,
                    perE[k].to(device=device),
                    samples_per_seg=int(samples_per_seg),
                )
            else:
                C, RR = _collect_tube_samples_from_PRS_edge_res(
                    Pk,
                    Rk,
                    perS[k].to(device=device),
                    samples_per_seg=int(samples_per_seg),
                )
            if C.numel() == 0:
                a_i = torch.zeros((1, 1, int(edge_res), int(edge_res)), device=device, dtype=torch.float32)
            else:
                a_i = R.soft_union_disks_alpha(
                    C, RR,
                    H=int(edge_res), W=int(edge_res),
                    sigma=float(sigma_R), chunk=int(chunk),
                ).clamp(0.0, 1.0)

        if int(char_close_radius) > 0:
            a_i = morph_close_border_safe(a_i, int(char_close_radius), border_keep_px=int(char_close_radius) + 1)
        if int(char_fill_recon_radius) > 0:
            a_i = soft_fill_holes_reconstruct(a_i, recon_radius=int(char_fill_recon_radius))

        a_letters_list.append(a_i)
        if a_letters is None:
            a_letters = a_i
        else:
            a_letters = 1.0 - (1.0 - a_letters) * (1.0 - a_i)

    if a_letters is None:
        a_letters = torch.zeros((1, 1, int(edge_res), int(edge_res)), device=device)
    a_word = a_letters

    a_word, bag_dbg = _apply_word_bag_to_word_alpha_edge_res(
        a_word=a_word,
        perP_edge=perP_edge,
        perS=perS,
        edge_res=int(edge_res),
        word_close_radius=int(max(0, int(word_close_radius))),
        word_close_border_keep_px=int(word_close_border_keep_px),
        word_bag_mode=word_bag_mode,
        word_bag_out_radius=word_bag_out_radius,
        word_bag_smooth_sigma=word_bag_smooth_sigma,
        word_bag_smooth_thr=word_bag_smooth_thr,
        word_bag_anchor_radius=word_bag_anchor_radius,
        word_bag_recon_iters=word_bag_recon_iters,
        word_bag_post_close_radius=word_bag_post_close_radius,
        word_bag_fill_recon_radius=word_bag_fill_recon_radius,
    )

    return a_word.clamp(0.0, 1.0), {
        "a_letters_list": a_letters_list,
        "perP_edge_list": perP_edge,
        "perS_list": perS,
        "render_mode": str(tube_mode_l),
        "capsule_fill_mode": str(capsule_fill_mode_l),
        "capsule_letters": int(capsule_letters),
        "capsule_disk_fallback_letters": int(capsule_disk_fallback_letters),
        "sample_letters": int(sample_letters),
        "word_bag_mode": str(bag_dbg.get("word_bag_mode", "legacy_close")),
        "word_bag_out_radius": int(bag_dbg.get("word_bag_out_radius", int(word_close_radius))),
    }


def _resolve_sem_proxy_envelope_params(args) -> Dict[str, float]:
    out_r = int(getattr(args, "sem_proxy_out_radius", -1))
    if out_r < 0:
        out_r = int(getattr(args, "word_bag_out_radius", 0))
        if out_r <= 0:
            out_r = int(getattr(args, "word_close_radius", 0))

    smooth_sigma = float(getattr(args, "sem_proxy_smooth_sigma", -1.0))
    if smooth_sigma < 0.0:
        smooth_sigma = float(getattr(args, "word_bag_smooth_sigma", 1.8))

    smooth_thr = float(getattr(args, "sem_proxy_smooth_thr", -1.0))
    if smooth_thr < 0.0:
        smooth_thr = float(getattr(args, "word_bag_smooth_thr", 0.42))

    anchor_r = int(getattr(args, "sem_proxy_anchor_radius", -1))
    if anchor_r < 0:
        anchor_r = max(1, int(getattr(args, "word_bag_anchor_radius", 0)))

    recon_iters = int(getattr(args, "sem_proxy_recon_iters", -1))
    if recon_iters < 0:
        recon_iters = int(getattr(args, "word_bag_recon_iters", 3))

    post_close_r = int(getattr(args, "sem_proxy_post_close_radius", -1))
    if post_close_r < 0:
        post_close_r = max(1, int(getattr(args, "word_bag_post_close_radius", 1)))

    fill_recon_r = int(getattr(args, "sem_proxy_fill_recon_radius", -1))
    if fill_recon_r < 0:
        fill_recon_r = int(getattr(args, "word_bag_fill_recon_radius", 0))

    return {
        "out_radius": int(max(0, out_r)),
        "smooth_sigma": float(max(0.0, smooth_sigma)),
        "smooth_thr": float(smooth_thr),
        "anchor_radius": int(max(0, anchor_r)),
        "recon_iters": int(max(0, recon_iters)),
        "post_close_radius": int(max(0, post_close_r)),
        "fill_recon_radius": int(max(0, fill_recon_r)),
    }


def _build_sem_proxy_fill_11RR(
    a_fill_11RR: torch.Tensor,
    dbg: Optional[Dict[str, object]],
    *,
    edge_res: int,
    args,
) -> Tuple[torch.Tensor, Dict[str, object]]:
    mode = str(getattr(args, "sem_proxy_mode", "exact_fill")).lower().strip()
    proxy = a_fill_11RR.clamp(0.0, 1.0)
    env_params = _resolve_sem_proxy_envelope_params(args)
    meta: Dict[str, object] = {"sem_proxy_mode": str(mode), **env_params}

    if mode == "exact_fill":
        return proxy, meta

    if mode == "blurred_fill":
        proxy = torch.sigmoid(
            (_gaussian_blur_11HW(proxy, float(env_params["smooth_sigma"])) - float(env_params["smooth_thr"])) * 12.0
        ).clamp(0.0, 1.0)
        if int(env_params["post_close_radius"]) > 0:
            proxy = morph_close(proxy, int(env_params["post_close_radius"]))
        if int(env_params["fill_recon_radius"]) > 0:
            proxy = soft_fill_holes_reconstruct(proxy, recon_radius=int(env_params["fill_recon_radius"]))
        return proxy.clamp(0.0, 1.0), meta

    perP_edge = dbg.get("perP_edge_list", None) if isinstance(dbg, dict) else None
    perS = dbg.get("perS_list", None) if isinstance(dbg, dict) else None
    have_geom = isinstance(perP_edge, list) and isinstance(perS, list) and len(perP_edge) == len(perS) and len(perP_edge) > 0
    if not have_geom:
        meta["fallback"] = "blurred_fill"
        proxy = torch.sigmoid(
            (_gaussian_blur_11HW(proxy, float(env_params["smooth_sigma"])) - float(env_params["smooth_thr"])) * 12.0
        ).clamp(0.0, 1.0)
        if int(env_params["post_close_radius"]) > 0:
            proxy = morph_close(proxy, int(env_params["post_close_radius"]))
        if int(env_params["fill_recon_radius"]) > 0:
            proxy = soft_fill_holes_reconstruct(proxy, recon_radius=int(env_params["fill_recon_radius"]))
        return proxy.clamp(0.0, 1.0), meta

    envelope = _build_constrained_bag_alpha_edge(
        a_base=proxy,
        perP_edge=perP_edge,
        perS=perS,
        edge_res=int(edge_res),
        out_radius=int(env_params["out_radius"]),
        smooth_sigma=float(env_params["smooth_sigma"]),
        smooth_thr=float(env_params["smooth_thr"]),
        anchor_radius=int(env_params["anchor_radius"]),
        recon_iters=int(env_params["recon_iters"]),
        post_close_radius=int(env_params["post_close_radius"]),
        fill_recon_radius=int(env_params["fill_recon_radius"]),
    ).clamp(0.0, 1.0)

    if mode == "constrained_envelope":
        return envelope, meta

    if mode == "blend_envelope":
        blend = float(max(0.0, min(1.0, float(getattr(args, "sem_proxy_blend", 0.6)))))
        meta["sem_proxy_blend"] = float(blend)
        proxy = ((1.0 - blend) * proxy + blend * envelope).clamp(0.0, 1.0)
        return proxy, meta

    meta["fallback"] = "exact_fill"
    return a_fill_11RR.clamp(0.0, 1.0), meta


def _build_sem_alpha_from_proxy_fill(
    sem_proxy_fill_11RR: torch.Tensor,
    *,
    args,
    cond_sem_alpha: Optional[torch.Tensor],
    straight_through: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if bool(args.outer_edge_only):
        sem_proxy_edge = outer_edge_from_alpha(sem_proxy_fill_11RR, edge_px=int(args.edge_px))
    else:
        sem_proxy_edge = edge_band_from_alpha(sem_proxy_fill_11RR, edge_px=int(args.edge_px))
    if float(args.edge_gain) > 0:
        sem_proxy_edge = torch.sigmoid((sem_proxy_edge - float(args.edge_thr)) * float(args.edge_gain))

    fill_sem = downsample_avg(sem_proxy_fill_11RR, int(args.sem_size))
    edge_sem = downsample_max(sem_proxy_edge, int(args.sem_size))

    if args.sem_mode == "fill":
        sem_alpha = fill_sem
    elif args.sem_mode == "edge":
        sem_alpha = edge_sem
    else:
        sem_alpha = torch.clamp(fill_sem + float(args.mix_edge_w) * edge_sem, 0.0, 1.0)
    sem_alpha = _apply_sem_condition(
        sem_alpha,
        cond_sem_alpha,
        mode=str(getattr(args, "cond_mask_mode", "replace")),
        blend=float(getattr(args, "cond_mask_blend", 1.0)),
        straight_through=bool(straight_through),
    )
    return sem_alpha, sem_proxy_edge.clamp(0.0, 1.0)


def _zoom_alpha_center_11HW(mask_11hw: torch.Tensor, zoom: float) -> torch.Tensor:
    """Uniformly zoom mask around canvas center in mask space (differentiable)."""
    z = float(zoom)
    if (not math.isfinite(z)) or z <= 0.0 or abs(z - 1.0) < 1e-8:
        return mask_11hw
    if (not isinstance(mask_11hw, torch.Tensor)) or mask_11hw.ndim != 4:
        return mask_11hw
    n = int(mask_11hw.shape[0])
    theta = torch.tensor(
        [[[1.0 / z, 0.0, 0.0], [0.0, 1.0 / z, 0.0]]],
        dtype=mask_11hw.dtype,
        device=mask_11hw.device,
    ).repeat(n, 1, 1)
    grid = F.affine_grid(theta, size=mask_11hw.size(), align_corners=False)
    out = F.grid_sample(mask_11hw, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    return out.clamp(0.0, 1.0)


def _append_post_tidy_rebuild_log_txt(
    *,
    out_dir: str,
    it_end: int,
    post_npz: str,
    dbg: Dict[str, object],
) -> None:
    """Append post-tidy rebuild mode stats to a text log under out_dir."""
    try:
        os.makedirs(out_dir, exist_ok=True)
        fp = os.path.join(out_dir, "post_tidy_rebuild_log.txt")
        mode = str(dbg.get("render_mode", "unknown"))
        cap = int(dbg.get("capsule_letters", 0))
        cap_fb = int(dbg.get("capsule_disk_fallback_letters", 0))
        sample = int(dbg.get("sample_letters", 0))
        line = f"{int(it_end)}\t{mode}\t{cap}\t{cap_fb}\t{sample}\t{str(post_npz)}\n"
        need_header = (not os.path.exists(fp)) or (os.path.getsize(fp) == 0)
        with open(fp, "a", encoding="utf-8") as f:
            if need_header:
                f.write("it_end\tmode\tcapsule_letters\tcapsule_disk_fallback\tsample_letters\tpost_state_npz\n")
            f.write(line)
    except Exception:
        pass
 

def _append_tidy_stage_log_jsonl(
    *,
    out_dir: str,
    it_end: int,
    stage: str,
    payload: Dict[str, Any],
) -> None:
    """Append tidy/topo stage diagnostics for per-iteration attribution."""
    try:
        os.makedirs(out_dir, exist_ok=True)
        fp = os.path.join(out_dir, "tidy_stage_log.jsonl")
        rec: Dict[str, Any] = {"it_end": int(it_end), "stage": str(stage)}
        if isinstance(payload, dict):
            rec.update(payload)
        with open(fp, "a", encoding="utf-8") as f:
            f.write(json.dumps(_json_safe_obj(rec), ensure_ascii=False) + "\n")
    except Exception:
        pass


def _json_safe_obj(v):
    try:
        import numpy as _np
        if isinstance(v, _np.generic):
            return v.item()
        if isinstance(v, _np.ndarray):
            return v.tolist()
    except Exception:
        pass

    if isinstance(v, (str, int, float, bool)) or (v is None):
        return v
    if isinstance(v, (list, tuple)):
        return [_json_safe_obj(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _json_safe_obj(x) for k, x in v.items()}
    return str(v)


def _dump_run_args_json(
    *,
    out_dir: str,
    args: argparse.Namespace,
    effective: Optional[Dict[str, Any]] = None,
) -> None:
    """Persist effective runtime args for post-run traceability."""
    try:
        from datetime import datetime, timezone
        os.makedirs(out_dir, exist_ok=True)
        payload = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "cwd": os.getcwd(),
            "argv": list(sys.argv),
            "args": {str(k): _json_safe_obj(v) for k, v in vars(args).items()},
        }
        if isinstance(effective, dict) and len(effective) > 0:
            payload["effective"] = {str(k): _json_safe_obj(v) for k, v in effective.items()}

        out_path = os.path.join(out_dir, "run_args.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2, sort_keys=True)
        print(f"[run_args] saved: {out_path}")
    except Exception as e:
        print(f"[run_args] save failed: {type(e).__name__}: {e}")


# ---------------- main ----------------
def main():
    import math

    ap = argparse.ArgumentParser()
    ap.add_argument("--text", type=str, required=True)
    ap.add_argument("--npz_dir", type=str, required=True)
    ap.add_argument("--npz_radius_scale", type=float, default=1.0,
                    help="Post-load scale for base joint radii from NPZ (1.0 disables).")
    ap.add_argument("--init_letter_scale_spec", type=str, default="",
                    help="Per-letter init relative scale, e.g. text='bunny' with '11211' (3rd letter x2 in x/y).")
    ap.add_argument("--init_word_xyratio", type=str, default="none",
                    help="After initial layout, force word bbox aspect ratio. e.g. '1,1' or '4:3' or 'none'.")
    ap.add_argument("--init_word_uniform_scale", type=str, default="1.0",
                    help="After initial layout (and xyratio), apply uniform word-level scale around word center; accepts float or 'none'.")
    ap.add_argument("--post_vsd_zoom", type=float, default=1.0,
                    help="Extra uniform word-level zoom applied once right before optimization/VSD loop.")
    ap.add_argument("--init_layout_style", type=str, default="none",
                    choices=["none", "arch_center_low", "diag_up", "diag_down"],
                    help="Initial vertical arrangement style applied after layout.")
    ap.add_argument("--init_layout_style_amp_px", type=float, default=0.0,
                    help="Amplitude (in canvas px) for init layout style. 0 disables style offsets.")
    ap.add_argument("--init_multiline_gap_px", type=float, default=0.0,
                    help="Line gap(px) for space-split multiline init layout; 0=tight touch, >0 looser, <0 overlap.")
    ap.add_argument("--init_line_v_align", type=str, default="center",
                    help="Per-line glyph vertical alignment for init layout. Supports single value (top/center/bottom) or per-line list like {top,center,bottom}.")
    ap.add_argument("--init_multiline_h_align", type=str, default="center",
                    choices=["left", "center", "right"],
                    help="Horizontal alignment across lines for multiline init layout.")
    ap.add_argument("--init_prefit_enable", type=int, default=1, choices=[0, 1],
                    help="1: before close-based auto-pad, run standard fit-to-canvas (shape+layout).")
    ap.add_argument("--init_prefit_margin_px", type=float, default=-1.0,
                    help="Margin(px) for prefit. <0 uses --norm_margin_px.")
    ap.add_argument("--auto_pad_multiline_micro_max_shrink_px", type=float, default=1.5,
                    help="For multiline auto_pad, max pad shrink per line (px). Keeps close-stage as micro-adjust.")

    ap.add_argument("--prompt", type=str, required=True)
    ap.add_argument("--if_model_path", type=str, required=True)

    ap.add_argument("--negative_prompt", type=str, default=(
        "ugly, blurry, low quality, deformed, background, scenery, environment, context, objects, text, watermark, noisy, "
        "multi object, multiple objects, two objects, double, pair, twins, duplicated, side by side, "
        "disconnected, split, separated, detached parts, floating parts, collage"
    ))

    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--W", type=int, default=256)
    ap.add_argument("--H", type=int, default=256)
    ap.add_argument("--iters", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0,
                    help="run-level random seed; 0 disables seeding (uses global randomness)")
    ap.add_argument("--save_every", type=int, default=100)
    ap.add_argument("--pad_px", type=float, default=6.0)
    ap.add_argument("--flip_y", action="store_true")
    # soft close (anti blocky corners)
    ap.add_argument(
        "--soft_close_tau",
        type=float,
        default=0.04,
        help="tau for soft_close (LogSumExp pooling). Smaller -> closer to maxpool; larger -> smoother/rounder.",
    )
    ap.add_argument("--hard_close", action="store_true", help="use hard maxpool close instead of soft_close")

    # fixed norm
    ap.add_argument("--norm_margin_px", type=float, default=10.0)

    # raster sizes
    ap.add_argument("--edge_res", type=int, default=256)
    ap.add_argument("--sem_size", type=int, default=96)
    # debug panel (mask-part / sensitivity / topo). 0 disables.
    ap.add_argument("--maskpart_panel_every", type=int, default=200,
                    help="Dump mask-part debug panel every N iters (0=disable). Suggest: 200 (same as tidy.every).")
    ap.add_argument("--maskpart_panel_cell_px", type=int, default=192,
                    help="Tile size for mask-part debug panel.")
    # post-train processing chain at save points
    # - none:       train only
    # - tidy:       train -> tidy -> train
    # - topo:       train -> topo -> train
    # - tidy_topo:  train -> tidy -> topo -> train
    ap.add_argument(
        "--postproc_mode",
        type=str,
        default="tidy_topo",
        choices=["none", "tidy", "topo", "tidy_topo"],
        help="Choose which post-processing steps to run during training.",
    )
    ap.add_argument(
        "--topo_every",
        type=int,
        default=400,
        help="Topo cadence in iterations. In tidy_topo mode, this value also drives tidy cadence.",
    )
    ap.add_argument(
        "--topo_loss_mode",
        type=str,
        default="step0",
        choices=["step0", "smooth", "ocr"],
        help="Topo loss gate mode: step0|smooth|ocr",
    )
    ap.add_argument("--topo_w_trocr_feature", type=float, default=0.20,
                    help="TrOCR feature loss weight when topo_loss_mode=ocr.")
    ap.add_argument("--topo_trocr_path", type=str, default="/mnt/d/code/word2vg/saved_models/trOCR",
                    help="Local TrOCR model path for topo ocr mode.")
    ap.add_argument("--topo_trocr_input_res", type=int, default=384,
                    help="TrOCR input render resolution for topo ocr mode.")
    ap.add_argument("--topo_trocr_invert_alpha", type=int, default=0, choices=[0,1],
                    help="Invert alpha before TrOCR (0/1).")
    ap.add_argument(
        "--topo_shape_prior_mode",
        type=str,
        default="weighted_laplacian",
        choices=["legacy_step0", "weighted_laplacian"],
        help="Topo geometric pullback prior: legacy_step0 (existing step0-ref path) or weighted_laplacian (new weighted geometry regression).",
    )
    ap.add_argument(
        "--topo_shape_reg_w",
        type=float,
        default=0.35,
        help="Weight of weighted_laplacian shape regression (used when --topo_shape_prior_mode=weighted_laplacian).",
    )
    ap.add_argument(
        "--topo_shape_reg_sigma_px",
        type=float,
        default=24.0,
        help="Gaussian distance scale (pixels) for weighted_laplacian shape regression.",
    )
    ap.add_argument(
        "--topo_shape_reg_knn",
        type=int,
        default=0,
        help="Append KNN edges for weighted_laplacian shape regression (0 disables).",
    )
    ap.add_argument(
        "--topo_shape_reg_align_ref",
        type=int,
        default=1,
        choices=[0, 1],
        help="1: similarity-align reference before weighted regression (recommended).",
    )
    ap.add_argument(
        "--topo_shape_reg_allow_scale",
        type=int,
        default=1,
        choices=[0, 1],
        help="When align_ref=1, whether to allow isotropic scale in similarity alignment.",
    )
    ap.add_argument(
        "--topo_shape_reg_dir_w",
        type=float,
        default=0.20,
        help="Extra edge-direction tether kept active in weighted_laplacian mode. Set 0 to recover pure weighted-only behavior.",
    )
    ap.add_argument(
        "--topo_theta_lock_deg",
        type=float,
        default=-1.0,
        help="Hard-lock model theta during topo around L0 reference. <0: follow --theta; 0: disable; >0: explicit degrees.",
    )
    ap.add_argument(
        "--topo_canvas_keep_px",
        type=float,
        default=-1.0,
        help="Canvas margin(px) guard used during topo writeback for points/radii. <0 uses --canvas_keep_px; 0 disables.",
    )
    ap.add_argument(
        "--topo_radius_canvas_clip",
        type=int,
        default=1,
        choices=[0, 1],
        help="1: clip topo-written radii by per-joint distance to canvas border (with topo_canvas_keep_px).",
    )
    ap.add_argument(
        "--topo_lockr_spacing_mode",
        type=int,
        default=0,
        choices=[0, 1],
        help="1: lock radius R during topo while keeping previous stable topo behavior (no extra spacing push).",
    )
    ap.add_argument("--topo_lockr_spacing_eta", type=float, default=0.90,
                    help="reserved: spacing-forcing param (inactive in current lockR-only mode).")
    ap.add_argument("--topo_lockr_spacing_margin_px", type=float, default=0.5,
                    help="reserved: spacing-forcing param (inactive in current lockR-only mode).")
    ap.add_argument("--topo_lockr_spacing_floor_px", type=float, default=0.0,
                    help="reserved: spacing-forcing param (inactive in current lockR-only mode).")
    ap.add_argument("--topo_lockr_spacing_hard_rounds", type=int, default=12,
                    help="reserved: spacing-forcing param (inactive in current lockR-only mode).")
    ap.add_argument("--topo_lockr_spacing_hard_iters", type=int, default=2,
                    help="reserved: spacing-forcing param (inactive in current lockR-only mode).")
    ap.add_argument("--topo_lockr_spacing_disable_inside_proj", type=int, default=1, choices=[0, 1],
                    help="1: disable inside-mask projection in topo (legacy compatibility knob).")
    ap.add_argument("--topo_inside_proj_enable", type=int, default=-1, choices=[-1, 0, 1],
                    help="Inside-mask projection switch for topo: -1 follow legacy knob, 0 off, 1 on.")
    ap.add_argument("--topo_inside_proj_every", type=int, default=3,
                    help="Apply inside-mask projection every N topo iterations (when enabled).")
    ap.add_argument("--topo_inside_proj_step", type=float, default=0.5,
                    help="Step size (edge_res px) of inside-mask projection (when enabled).")
    ap.add_argument("--topo_smooth_mode", type=str, default="taubin", choices=["laplacian", "taubin"],
                    help="Topo smoothing mode: laplacian (legacy, shrinking) or taubin (non-shrinking).")
    ap.add_argument("--topo_taubin_lambda", type=float, default=0.35,
                    help="Taubin smoothing lambda (positive pass).")
    ap.add_argument("--topo_taubin_mu", type=float, default=-0.37,
                    help="Taubin smoothing mu (negative pass, should be < 0).")
    ap.add_argument("--topo_taubin_cycles", type=int, default=1,
                    help="Taubin smoothing cycles per smoothing call.")
    ap.add_argument("--topo_taubin_base_w", type=float, default=0.10,
                    help="Reference legacy laplacian w used to scale Taubin lambda/mu.")

    # optional: tidy->topo preword skeleton resampling (acts on preword_pack only)
    ap.add_argument("--topo_pre_resample_enable", type=int, default=0, choices=[0, 1],
                    help="1: enable pre-topo skeleton resampling between tidy and topo.")
    ap.add_argument("--topo_pre_resample_only_problem", type=int, default=1, choices=[0, 1],
                    help="1: only resample letters whose edge-length ratios are abnormal.")
    ap.add_argument("--topo_pre_resample_len_ratio_hi", type=float, default=1.8,
                    help="Trigger threshold: max(seg_len)/mean(seg_len) > this.")
    ap.add_argument("--topo_pre_resample_len_ratio_lo", type=float, default=0.55,
                    help="Trigger threshold: min(seg_len)/mean(seg_len) < this.")
    ap.add_argument("--topo_pre_resample_max_move_px", type=float, default=3.0,
                    help=">0: move cap in edge_res px (legacy path: reject whole letter; mask-aware path: cap only sensitive points).")
    ap.add_argument("--topo_pre_resample_mask_aware_move_limit", type=int, default=1, choices=[0, 1],
                    help="1: only cap mask-sensitive points; mask-insensitive points are not capped.")
    ap.add_argument("--topo_pre_resample_mask_sensitivity_margin_px", type=float, default=1.5,
                    help="Sensitivity margin in px: points near mask boundary are treated as sensitive.")
    ap.add_argument("--topo_pre_resample_mask_path_samples", type=int, default=7,
                    help="Samples along old->new point segment for mask-leaving sensitivity check.")
    ap.add_argument("--topo_pre_resample_mask_sensitivity_mode", type=str, default="strict", choices=["heuristic", "strict"],
                    help="Mask sensitivity mode for move cap: heuristic (fast) or strict (binary-mask invariance, radius-aware).")
    ap.add_argument("--topo_pre_resample_mask_bin_thr", type=float, default=0.5,
                    help="Binarization threshold for mask sensitivity checks (strict mode uses this binary mask).")
    ap.add_argument("--topo_pre_resample_mask_strict_radius_scale", type=float, default=1.0,
                    help="Strict mode: scale on local point radius for disk/capsule inside-mask checks.")
    ap.add_argument("--topo_pre_resample_mask_strict_extra_px", type=float, default=0.5,
                    help="Strict mode: extra radius margin (px) added to sensitivity checks.")
    ap.add_argument("--topo_pre_resample_keep_endpoints", type=int, default=1, choices=[0, 1],
                    help="1: keep first/last point fixed during per-letter resampling.")
    ap.add_argument("--topo_pre_resample_verbose", type=int, default=0, choices=[0, 1],
                    help="1: print per-topo resample summary.")

    # optional per-letter region cut in topo (use preword labels_RR ownership)
    ap.add_argument("--topo_region_cut_enable", type=int, default=1, choices=[0, 1],
                    help="1: project each letter skeleton back into its own preword region labels_RR during topo.")
    ap.add_argument("--topo_region_cut_every", type=int, default=1,
                    help="Apply region-cut projection every N topo iterations.")
    ap.add_argument("--topo_region_cut_step", type=float, default=0.8,
                    help="Step size (edge_res px) for region-cut projection.")
    ap.add_argument("--topo_region_cut_dilate_px", type=int, default=1,
                    help="Dilate labels_RR region by this many pixels before region-cut projection.")
    ap.add_argument("--topo_region_cut_smooth_w", type=float, default=0.06,
                    help="Smoothing weight after each region-cut projection.")
    ap.add_argument("--topo_target_mask_source", type=str, default="post_tidy_fill",
                    choices=["post_tidy_fill", "current_fill", "vsd_pre_tidy"],
                    help="Source of preword_pack['mask_topo_target_11RR']: post_tidy_fill uses tidy-updated fill when available, current_fill uses the pack fill, vsd_pre_tidy keeps legacy pre-tidy VSD snapshot.")
    ap.add_argument("--topo_step_self_metric_mode", type=str, default="seg_only",
                    choices=["seg_only", "seg_plus_capsule", "weighted", "capsule_only"],
                    help="Step-acceptor self-overlap metric: seg_only ignores soft capsule proximity; seg_plus_capsule keeps legacy behavior.")
    ap.add_argument("--topo_step_self_capsule_weight", type=float, default=0.15,
                    help="When --topo_step_self_metric_mode=weighted, use self_seg + w*self_capsule for step ranking.")

    # optional fake-overlap transparency guidance for topo (standalone module)
    ap.add_argument("--topo_fake_overlap_enable", type=int, default=0, choices=[0, 1],
                    help="1: enable fake-overlap transparency guidance in calligram topo.")
    ap.add_argument("--topo_fake_overlap_module", type=str, default="topo_fake_overlap_transparency_guidance",
                    help="Module name for fake-overlap guidance.")
    ap.add_argument("--topo_fake_overlap_weight", type=float, default=0.20,
                    help="Weight of fake-overlap guidance loss in topo.")
    ap.add_argument("--topo_fake_overlap_strength", type=float, default=0.90,
                    help="Transparency/corrosion strength for fake-overlap guidance.")
    ap.add_argument("--topo_fake_overlap_conf_weight", type=float, default=0.05,
                    help="Extra mean-conflict term weight inside fake-overlap guidance.")
    ap.add_argument("--topo_fake_overlap_k_step", type=float, default=1.6,
                    help="Sample spacing factor: step = k_step * mean(R).")
    ap.add_argument("--topo_fake_overlap_probe_scale", type=float, default=0.95,
                    help="Probe scale for sample-pair pseudo-overlap model.")
    ap.add_argument("--topo_fake_overlap_shell_margin_px", type=float, default=0.5,
                    help="Extra shell margin (px) in pseudo-overlap gap model.")
    ap.add_argument("--topo_fake_overlap_tau", type=float, default=0.0,
                    help="Tau in pseudo-overlap sigmoid(gap) model.")
    ap.add_argument("--topo_fake_overlap_temp", type=float, default=0.35,
                    help="Temperature in pseudo-overlap sigmoid(gap) model.")
    ap.add_argument("--topo_fake_overlap_max_samples", type=int, default=640,
                    help="Max sampled points used by fake-overlap guidance.")
    ap.add_argument("--topo_fake_overlap_focus_inter", type=int, default=1, choices=[0, 1],
                    help="1: include inter-letter sample pairs in fake-overlap guidance.")
    ap.add_argument("--topo_fake_overlap_focus_self", type=int, default=1, choices=[0, 1],
                    help="1: include intra-letter non-adjacent sample pairs in fake-overlap guidance.")

    # (optional) stop right after topo writeback and export final bundle
    ap.add_argument(
        "--finalize_after_topo",
        action="store_true",
        help="If set, when topo writeback happens (train->tidy->topo->tidy), dump final bundle and stop immediately.",
    )
    ap.add_argument(
        "--finalize_after_topo_min_it",
        type=int,
        default=-1,
        help="Only trigger finalize_after_topo when it_end >= this. -1 means iters-1.",
    )

    # outlineplus samples
    ap.add_argument("--samples_per_seg", type=int, default=10)
    ap.add_argument("--bridge_samples", type=int, default=8)
    ap.add_argument("--radius_boost", type=float, default=1.35)
    ap.add_argument("--sigma", type=float, default=1.4)
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--tube_mode", type=str, default="samples", choices=["samples", "capsule"],
                    help="tube rendering: samples=sample disks along strokes; capsule=per-segment capsules (ignores samples_per_seg).")
    ap.add_argument("--capsule_fill_mode", type=str, default="solid", choices=["solid", "shell"],
                    help="capsule rendering fill: solid=old filled swept radius; shell=only render d~=R boundary without filling the radius interior.")
    ap.add_argument("--capsule", action="store_true", help="alias for --tube_mode capsule")
    ap.add_argument("--no_bridges", action="store_true", help="不开桥：仅靠 close 连接")

    # per-letter close + word close
    ap.add_argument("--char_close_radius", type=int, default=2, help="每个字母内部 morph-close 半径")
    ap.add_argument("--char_fill_recon_radius", type=int, default=2, help="每个字母内部填洞半径")
    ap.add_argument("--word_close_radius", type=int, default=0, help="整词层面的 close 半径（用于连字母）")
    ap.add_argument(
        "--word_close_border_keep_px",
        type=int,
        default=-1,
        help="边界保护带宽；-1 表示自动=word_close_radius+1（强烈建议不要关）",
    )
    ap.add_argument(
        "--word_bag_mode",
        type=str,
        default="legacy_close",
        choices=["legacy_close", "constrained_sdf"],
        help="整词网兜模式：legacy_close=原始 close；constrained_sdf=平滑外包络+锚点约束传播。",
    )
    ap.add_argument(
        "--word_bag_out_radius",
        type=int,
        default=0,
        help="constrained_sdf 外包络半径；<=0 时退化为 word_close_radius。",
    )
    ap.add_argument("--word_bag_smooth_sigma", type=float, default=1.8,
                    help="constrained_sdf 的高斯平滑 sigma。")
    ap.add_argument("--word_bag_smooth_thr", type=float, default=0.42,
                    help="constrained_sdf 平滑基底阈值。")
    ap.add_argument("--word_bag_anchor_radius", type=int, default=1,
                    help="constrained_sdf 锚点圆盘半径。")
    ap.add_argument("--word_bag_recon_iters", type=int, default=3,
                    help="constrained_sdf 约束传播迭代次数。")
    ap.add_argument("--word_bag_post_close_radius", type=int, default=1,
                    help="constrained_sdf 结果的轻量后处理 close 半径。")
    ap.add_argument("--word_bag_fill_recon_radius", type=int, default=0,
                    help="constrained_sdf 结果的可选填洞重建半径。")

    # auto_close
    ap.add_argument("--auto_close", action="store_true", help="自动搜索最小 word_close_radius 使整词连成一块")
    ap.add_argument("--auto_close_max_r", type=int, default=18)
    ap.add_argument("--auto_close_eps", type=float, default=0.002)
    ap.add_argument("--auto_pad_connect", type=int, default=0, choices=[0, 1],
                    help="1: 自动下调 pad_px，搜索 bag/word mask 刚好连通的字母间距。")
    ap.add_argument("--auto_pad_min_px", type=float, default=0.0,
                    help="自动 pad 搜索的最小 pad_px 下界。")
    ap.add_argument("--auto_pad_step_px", type=float, default=0.5,
                    help="自动 pad 搜索步长（px）。")
    ap.add_argument("--auto_pad_eps", type=float, default=-1.0,
                    help="连通阈值；<0 时复用 --auto_close_eps。")
    ap.add_argument("--auto_pad_max_evals", type=int, default=80,
                    help="自动 pad 搜索最多评估次数。")
    ap.add_argument("--auto_pad_require_black_bridge", type=int, default=0, choices=[0, 1],
                    help="1: auto-pad 连通判定只认“黑桥”（先阈值硬化后再做连通性损失）。")
    ap.add_argument("--auto_pad_black_thr", type=float, default=0.55,
                    help="auto_pad_require_black_bridge=1 时使用的黑桥阈值（0~1）。")
    ap.add_argument("--auto_pad_black_gain", type=float, default=28.0,
                    help="auto_pad_require_black_bridge=1 时阈值硬化斜率，越大越接近硬阈值。")
    ap.add_argument("--stop_when_connected", action="store_true", help="如果连通性满足 auto_close_eps，则提前停止训练")
    ap.add_argument("--stop_patience", type=int, default=20, help="满足条件连续多少次才停止")

    # fill pipeline（word fill）
    ap.add_argument("--edge_fill_recon_radius", type=int, default=2)
    ap.add_argument("--edge_px", type=int, default=2)
    ap.add_argument("--edge_gain", type=float, default=0.0)
    ap.add_argument("--edge_thr", type=float, default=0.15)
    ap.add_argument("--outer_edge_only", action="store_true")

    ap.add_argument("--sem_mode", type=str, default="fill", choices=["fill", "edge", "mix"])
    ap.add_argument("--mix_edge_w", type=float, default=0.35)
    ap.add_argument(
        "--sem_proxy_mode",
        type=str,
        default="exact_fill",
        choices=["exact_fill", "blurred_fill", "constrained_envelope", "blend_envelope"],
        help="Letter-derived proxy used for VSD semantics: exact_fill keeps current behavior; envelope modes expose a lower-frequency semantic silhouette while staying tied to the letters.",
    )
    ap.add_argument("--sem_proxy_blend", type=float, default=0.60,
                    help="Blend weight used when --sem_proxy_mode=blend_envelope.")
    ap.add_argument("--sem_proxy_out_radius", type=int, default=-1,
                    help="Semantic envelope outer radius. <0 follows word-bag settings.")
    ap.add_argument("--sem_proxy_smooth_sigma", type=float, default=-1.0,
                    help="Semantic envelope / blurred-fill sigma. <0 follows word-bag settings.")
    ap.add_argument("--sem_proxy_smooth_thr", type=float, default=-1.0,
                    help="Semantic envelope / blurred-fill threshold. <0 follows word-bag settings.")
    ap.add_argument("--sem_proxy_anchor_radius", type=int, default=-1,
                    help="Semantic envelope anchor radius. <0 uses max(1, word_bag_anchor_radius).")
    ap.add_argument("--sem_proxy_recon_iters", type=int, default=-1,
                    help="Semantic envelope constrained propagation iterations. <0 follows word-bag settings.")
    ap.add_argument("--sem_proxy_post_close_radius", type=int, default=-1,
                    help="Semantic proxy post-close radius. <0 follows word-bag settings.")
    ap.add_argument("--sem_proxy_fill_recon_radius", type=int, default=-1,
                    help="Semantic proxy hole-fill reconstruction radius. <0 follows word-bag settings.")

    # combine visualization
    ap.add_argument(
        "--combine_source",
        type=str,
        default="capsule_over_proxy",
        choices=["capsule_over_proxy", "proxy_fill", "both_fixed"],
        help="combine*.png composition mode: capsule_over_proxy (black=capsule, gray=proxy_fill), proxy_fill, or both_fixed.",
    )
    ap.add_argument("--combine_blur_opacity", type=float, default=0.22,
                    help="Opacity of semantic blur underlay in combine*.png.")
    ap.add_argument("--combine_blur_gray", type=float, default=0.82,
                    help="Blur gray level in combine*.png (0=black, 1=white).")
    ap.add_argument("--combine_blur_outside_only", type=int, default=1, choices=[0, 1],
                    help="1: only show semantic blur outside black foreground to avoid drag-like dark halos.")

    # optimize (原始)
    ap.add_argument("--lr_joint_xy", type=float, default=0.10)
    ap.add_argument("--lr_translate", type=float, default=0.08)
    ap.add_argument("--lr_radius", type=float, default=0.012, help="radius(joint_r_log) 的学习率（在 use_l0l1l2 且未禁用 radius 时生效）")
    ap.add_argument("--clip_joint_xy", type=float, default=20.0)
    ap.add_argument("--clip_translate", type=float, default=50.0)
    ap.add_argument("--clip_radius", type=float, default=10.0, help="radius(joint_r_log) 的 grad clip")

    ap.add_argument("--rlog_min", type=float, default=-0.7)
    ap.add_argument("--rlog_max", type=float, default=0.7)
    ap.add_argument("--w_r_prior", type=float, default=0.0, help="radius prior：sum(mean(r_log^2))，只有 r_log 训练时才会产生梯度")
    ap.add_argument("--radius_warmup_frac", type=float, default=0.0)

    # VSD
    ap.add_argument("--w_sem", type=float, default=120.0)
    ap.add_argument("--guidance_scale", type=float, default=8.5)
    ap.add_argument("--vsd_constraint_proj_enable", action="store_true",
                    help="Enable geometric hard projection at L0/L1/L2 R2 stage inside VSD gradient decomposition.")
    ap.add_argument("--vsd_constraint_proj_every", type=int, default=1,
                    help="Run R2-stage geometric projection every N iterations (when enabled).")
    ap.add_argument("--vsd_constraint_proj_source_topk", type=int, default=4,
                    help="Use top-K largest displacement joints as source nodes (<=0 disables source nodes).")
    ap.add_argument("--vsd_constraint_proj_source_min_disp_px", type=float, default=0.25,
                    help="Minimum displacement(px) to be considered as source node.")
    ap.add_argument("--vsd_constraint_proj_smooth_lam", type=float, default=0.15,
                    help="Graph smoothing blend lambda in constraint projection.")
    ap.add_argument("--vsd_constraint_proj_smooth_iters", type=int, default=1,
                    help="Graph smoothing iterations in constraint projection.")
    ap.add_argument("--vsd_constraint_proj_no_inward_tau_px", type=float, default=0.0,
                    help="Anti-attraction tolerance tau in px; enforce radial relative motion >= -tau.")
    ap.add_argument("--vsd_constraint_proj_capacity_px", type=float, default=1.5,
                    help="Per-joint displacement cap in px during projection.")
    ap.add_argument("--vsd_constraint_proj_min_edge_ratio", type=float, default=0.80,
                    help="Edge-length lower bound ratio after projection.")
    ap.add_argument("--vsd_constraint_proj_edge_guard_iters", type=int, default=1,
                    help="Edge-length guard iterations in projection.")
    ap.add_argument("--vsd_constraint_proj_preserve_mean", type=int, default=1, choices=[0, 1],
                    help="1 keeps raw mean displacement after projection; 0 disables.")
    ap.add_argument("--vsd_constraint_proj_restore_enable", action="store_true",
                    help="Enable a weak restoration component toward per-glyph init shape (joint_xy_init).")
    ap.add_argument("--vsd_constraint_proj_restore_w", type=float, default=0.08,
                    help="Global gain for restoration component (small value recommended).")
    ap.add_argument("--vsd_constraint_proj_restore_start_px", type=float, default=2.0,
                    help="Restoration starts when |P-P_init| exceeds this px threshold.")
    ap.add_argument("--vsd_constraint_proj_restore_band_px", type=float, default=4.0,
                    help="Gate ramp width in px after restore_start_px.")
    ap.add_argument("--vsd_constraint_proj_restore_max_step_px", type=float, default=0.25,
                    help="Per-step max restoration displacement in px per joint.")
    ap.add_argument("--vsd_constraint_proj_restore_max_frac", type=float, default=0.35,
                    help="Restoration cap as fraction of |R2_raw| per joint (anti-dilution).")
    ap.add_argument("--vsd_constraint_proj_hole_enable", action="store_true",
                    help="Enable hole-sentinel correction (area/width/height guards) for counter letters.")
    ap.add_argument("--vsd_constraint_proj_hole_area_ratio", type=float, default=0.60,
                    help="Lower bound ratio for hole area A_cur >= ratio * A_init.")
    ap.add_argument("--vsd_constraint_proj_hole_h_ratio", type=float, default=0.55,
                    help="Lower bound ratio for hole bbox height.")
    ap.add_argument("--vsd_constraint_proj_hole_w_ratio", type=float, default=0.55,
                    help="Lower bound ratio for hole bbox width.")
    ap.add_argument("--vsd_constraint_proj_hole_area_w", type=float, default=0.50,
                    help="Weight of radial expansion for area deficit.")
    ap.add_argument("--vsd_constraint_proj_hole_h_w", type=float, default=0.35,
                    help="Weight of vertical expansion for hole-height deficit.")
    ap.add_argument("--vsd_constraint_proj_hole_w_w", type=float, default=0.35,
                    help="Weight of horizontal expansion for hole-width deficit.")
    ap.add_argument("--vsd_constraint_proj_hole_max_pt_step_px", type=float, default=0.40,
                    help="Max per-inline-sentinel correction step in px.")
    ap.add_argument("--vsd_constraint_proj_hole_joint_max_step_px", type=float, default=0.35,
                    help="Max per-joint hole correction step in px.")
    ap.add_argument("--vsd_constraint_proj_hole_joint_max_frac_raw", type=float, default=0.35,
                    help="Hole correction cap as fraction of |R2_raw| per joint.")
    ap.add_argument("--vsd_constraint_proj_hole_joint_min_step_px", type=float, default=0.0,
                    help="Lower bound on per-joint hole-correction cap (px), prevents tiny-raw suppression.")
    ap.add_argument("--vsd_constraint_proj_hole_joint_frac_raw_floor_px", type=float, default=0.0,
                    help="Floor on |R2_raw| (px) used by hole_joint_max_frac_raw when raw is near zero.")
    ap.add_argument("--vsd_constraint_proj_log_every", type=int, default=50,
                    help="Print projection summary every N projection runs (0 disables periodic print).")
    ap.add_argument("--vsd_mask_guard_enable", action="store_true",
                    help="Enable VSD mask-guard module: ST-close + close-debt + raw area/overlap/hole guards.")
    ap.add_argument("--vsd_mask_guard_straight_through", type=int, default=1, choices=[0, 1],
                    help="1: sem forward uses close mask while backward keeps raw-mask gradients (ST-close).")
    ap.add_argument("--vsd_mask_guard_raw_grad_w", type=float, default=0.20,
                    help="When ST-close is on, additional backward weight from raw branch.")
    ap.add_argument("--vsd_mask_guard_close_grad_w", type=float, default=1.00,
                    help="When ST-close is on, backward weight from close branch.")
    ap.add_argument("--w_vsd_mask_guard_close_debt", type=float, default=0.05,
                    help="Weight of close-debt penalty.")
    ap.add_argument("--vsd_mask_guard_close_debt_delta", type=float, default=0.16,
                    help="Debt hinge threshold on mean|close-raw| / mean(raw).")
    ap.add_argument("--w_vsd_mask_guard_raw_area", type=float, default=0.25,
                    help="Weight of per-letter raw-area floor penalty.")
    ap.add_argument("--vsd_mask_guard_raw_area_min_ratio", type=float, default=0.72,
                    help="Raw area lower bound ratio vs. first-step reference.")
    ap.add_argument("--w_vsd_mask_guard_raw_overlap", type=float, default=0.12,
                    help="Weight of soft raw inter-letter overlap penalty.")
    ap.add_argument("--w_vsd_mask_guard_raw_hole", type=float, default=0.20,
                    help="Weight of raw hole-area floor penalty.")
    ap.add_argument("--vsd_mask_guard_raw_hole_min_ratio", type=float, default=0.70,
                    help="Raw hole-area lower bound ratio vs. first-step reference.")
    ap.add_argument("--vsd_mask_guard_raw_hole_ref_min", type=float, default=0.002,
                    help="Minimum reference hole mass to activate hole penalty.")
    ap.add_argument("--vsd_mask_guard_raw_hole_recon_radius", type=int, default=2,
                    help="Reconstruction radius used for soft hole-mass estimation.")
    ap.add_argument("--vsd_mask_guard_warmup_iters", type=int, default=300,
                    help="Linear warmup iterations for mask-guard penalties.")
    ap.add_argument("--vsd_mask_guard_log_every", type=int, default=20,
                    help="Write mask-guard metrics every N iterations (<=0 disables).")
    ap.add_argument("--l0l1l2_log_every", type=int, default=1,
                    help="Write L0/L1/L2 attribution logs every N iterations (1=every step, 0=disable).")

    # single-object
    ap.add_argument("--w_single", type=float, default=12.0)
    ap.add_argument("--single_seed_sigma", type=float, default=2.0)
    ap.add_argument("--single_dilate_r", type=int, default=2)
    ap.add_argument("--single_power", type=float, default=4.0)
    ap.add_argument("--single_detach_center", type=int, default=1, choices=[0, 1],
                    help="1: disconnect center-of-mass gradient in L_single to reduce squeeze.")
    ap.add_argument("--single_use_multi_seed", type=int, default=1, choices=[0, 1],
                    help="1: build L_single seeds per-letter instead of one global center seed.")
    ap.add_argument("--w_single_core", type=float, default=4.0,
                    help="Extra single-object loss on an eroded semantic core to break thin bridges between duplicated entities (0 disables).")
    ap.add_argument("--single_core_erode_r", type=int, default=2,
                    help="Erosion radius for the core single-object loss; larger values are stricter against connected duplicate objects.")
    ap.add_argument("--w_overlap", type=float, default=0.0,
                    help="Weight on soft inter-letter overlap penalty ReLU(sum_k alpha_k(x)-1).")

    # grad multipliers (原始)
    ap.add_argument("--grad_mul_jointxy", type=float, default=1.0)
    ap.add_argument("--grad_mul_translate", type=float, default=1.0)
    ap.add_argument("--grad_mul_radius", type=float, default=1.0)

    # IO
    ap.add_argument("--out_dir", type=str, default="out_step1_fixednorm_fill")
    ap.add_argument("--anomaly", action="store_true")

    # stage hand-off / init
    ap.add_argument("--init_from_cache_pt", type=str, default="",
                    help="Optional Step2 cache pt path. If set, initialize joint/affine/radius from this cache.")
    ap.add_argument("--init_from_cache_strict_char", action="store_true",
                    help="When loading --init_from_cache_pt, require per-index char match.")

    # stage2 mask condition
    ap.add_argument("--cond_mask_path", type=str, default="",
                    help="Optional mask source (.npz/.pt/.png...). Used as direct condition for sem_alpha.")
    ap.add_argument("--cond_mask_key", type=str, default="mask_fill_11HW",
                    help="Mask key for .npz/.pt condition file.")
    ap.add_argument("--cond_mask_mode", type=str, default="replace", choices=["replace", "blend"],
                    help="How to apply condition mask to sem_alpha.")
    ap.add_argument("--cond_mask_blend", type=float, default=1.0,
                    help="Blend ratio used when --cond_mask_mode=blend.")
    ap.add_argument("--cond_mask_straight_through", action="store_true",
                    help="In replace mode: forward uses condition mask, backward keeps grad on current sem_alpha.")
    ap.add_argument("--cond_mask_binarize_thr", type=float, default=-1.0,
                    help=">=0 enables binarization threshold on loaded condition mask.")

    # geometry restore objective (skel-point weighted sum)
    ap.add_argument("--w_skel_point", type=float, default=0.0,
                    help="Weight for skel-point geometric objective.")
    ap.add_argument("--skel_point_ref_cache_pt", type=str, default="",
                    help="Step2 cache pt used as skel-point target. Empty -> fallback to --init_from_cache_pt.")
    ap.add_argument("--skel_point_weight_mode", type=str, default="radius", choices=["uniform", "radius"],
                    help="Node weighting mode for skel-point objective.")
    ap.add_argument("--skel_point_weight_eps", type=float, default=1e-3,
                    help="Minimum per-node weight for skel-point objective.")

    # soft keep-shape objective (防止字母被压没 / 拉成异常长条)
    ap.add_argument("--w_keep_shape", type=float, default=0.0,
                    help="Weight for per-glyph soft keep-shape loss.")
    ap.add_argument("--keep_shape_targets", type=str, default="",
                    help="Target selector for keep-shape loss. Same format as --ocr_l2_letters. Empty=all glyphs.")
    ap.add_argument("--keep_shape_use_radius", type=int, default=1, choices=[0, 1],
                    help="1: bbox includes radius; 0: bbox from skeleton joints only.")
    ap.add_argument("--keep_shape_w_min_ratio", type=float, default=0.68,
                    help="Lower bound ratio for bbox width (w_cur / w_ref).")
    ap.add_argument("--keep_shape_h_min_ratio", type=float, default=0.68,
                    help="Lower bound ratio for bbox height (h_cur / h_ref).")
    ap.add_argument("--keep_shape_area_min_ratio", type=float, default=0.52,
                    help="Lower bound ratio for bbox area (A_cur / A_ref).")
    ap.add_argument("--keep_shape_aspect_min_ratio", type=float, default=0.60,
                    help="Lower bound for aspect ratio ratio ((w/h)_cur / (w/h)_ref). <=0 disables.")
    ap.add_argument("--keep_shape_aspect_max_ratio", type=float, default=1.70,
                    help="Upper bound for aspect ratio ratio ((w/h)_cur / (w/h)_ref). <=0 disables.")
    ap.add_argument("--keep_shape_warmup_iters", type=int, default=300,
                    help="Linear warmup iterations for keep-shape loss gate (<=0 means no warmup).")
    ap.add_argument("--keep_shape_log_every", type=int, default=1,
                    help="Write keep-shape metrics to keep_shape_log.txt every N iterations (<=0 disables).")

    # ---------------- L0L1L2 propagation ----------------
    ap.add_argument("--use_l0l1l2", action="store_true", help="启用 L0/L1/L2 传播：覆写 joint_xy/affine 的 grads（Step1 建议开启）")

    # Step1 默认开启 L1(aniso) + radius residual；如需复现旧行为可用 --l2_no_L1 / --l2_no_radius
    ap.add_argument("--l2_no_L1", action="store_true", help="禁用 L1(log_scale_xy) 的投影/更新（默认启用）")
    ap.add_argument("--l2_no_radius", action="store_true", help="禁用 radius(joint_r_log) residual 更新（默认启用）")
    ap.add_argument("--l2_pure_inject", action="store_true", help="纯L2注入模式：关闭L0/L1分解通道，仅保留L2（以及可选residual）")
    ap.add_argument("--l2_pure_l2_only", action="store_true", help="严格纯L2模式：在l2_pure_inject基础上额外关闭主residual与radius-residual，仅保留L2")
    ap.add_argument("--l2_direct_rawG", action="store_true", help="直接raw-G模式：不做任何分解/平滑，joint_xy直接使用loss.backward()得到的原始梯度")

    # L1 safety
    ap.add_argument("--l2_l1_gain", type=float, default=1.0, help="L1 更新倍率（投影系数 a1 的 gain）")
    ap.add_argument("--l2_l1_clamp", type=float, default=0.0, help="对 a1 做 abs clamp（0 表示不 clamp）")

    ap.add_argument("--l2_lam", type=float, default=0.12, help="L2 smooth lambda (Step1 推荐 0.08~0.25)")
    ap.add_argument("--l2_ridge", type=float, default=1e-6)
    ap.add_argument("--l2_edges_mode", type=str, default="strokes", choices=["skel", "bind", "strokes", "graph", "all"])
    ap.add_argument("--l2_weld_strength", type=float, default=4.0,
               help="use npz weld_pairs; repeat edges to make weld stiffer")

    # radius residual (treat as another 'res layer')
    ap.add_argument("--l2_r_mode", type=str, default="res", choices=["res", "mix", "raw"], help="radius 更新方式：res/mix/raw")
    ap.add_argument("--l2_r_lam", type=float, default=0.5, help="radius smooth lambda（在 radius_mode=res/mix 时用于低频）")
    ap.add_argument("--l2_r_res_w", type=float, default=0.25, help="radius residual weight（mode=res or mix）")
    ap.add_argument("--l2_r_smooth_w", type=float, default=0.0, help="radius smooth weight（仅 mode=mix）")
    ap.add_argument("--l2_r_clamp", type=float, default=0.5, help="clamp 单步 radius 参数 delta（joint_r_log 空间）")
    ap.add_argument("--l2_r_keep_mean", action="store_true", help="不移除 radius 的全局均值（默认 remove_mean=True，避免全局变粗/变细捷径）")


    # Step1：不使用 residual，但保留 CLI 不破坏
    ap.add_argument("--l2_use_residual", action="store_true")
    ap.add_argument("--l2_res_w", type=float, default=0.0)

    # ---- windowed historical gradient relayout (apply to window-start snapshot only) ----
    ap.add_argument("--hist_relayout_enable", type=int, default=0, choices=[0, 1],
                    help="1: collect final injected param grads over a fixed window, then restore the window-start snapshot and apply one macro relayout step.")
    ap.add_argument("--hist_relayout_window", type=int, default=200,
                    help="Historical relayout window length in iterations.")
    ap.add_argument("--hist_relayout_reduce", type=str, default="sum", choices=["sum", "mean"],
                    help="How to reduce collected per-step param grads before applying to the window-start snapshot.")
    ap.add_argument("--hist_relayout_apply_scale", type=float, default=1.0,
                    help="Global scale on the reduced historical param grads during macro relayout.")
    ap.add_argument("--hist_relayout_w_jointxy", type=float, default=1.0,
                    help="Weight on historical joint_xy grads in macro relayout.")
    ap.add_argument("--hist_relayout_w_translate", type=float, default=1.0,
                    help="Weight on historical translate grads in macro relayout.")
    ap.add_argument("--hist_relayout_w_l0_affine", type=float, default=1.0,
                    help="Weight on historical L0 affine grads (log_scale/theta) in macro relayout.")
    ap.add_argument("--hist_relayout_w_l1_affine", type=float, default=1.0,
                    help="Weight on historical L1 affine grads (log_scale_xy) in macro relayout.")
    ap.add_argument("--hist_relayout_clamp_jointxy", type=float, default=0.0,
                    help="Per-joint max norm clamp for macro joint_xy delta in parameter space; <=0 disables.")
    ap.add_argument("--hist_relayout_clamp_translate", type=float, default=0.0,
                    help="Max norm clamp for per-letter macro translate delta in parameter space; <=0 disables.")
    ap.add_argument("--hist_relayout_clamp_log_scale", type=float, default=0.0,
                    help="Abs clamp on macro log_scale delta; <=0 disables.")
    ap.add_argument("--hist_relayout_clamp_theta_deg", type=float, default=0.0,
                    help="Abs clamp on macro theta delta in degrees; <=0 disables.")
    ap.add_argument("--hist_relayout_clamp_log_scale_xy", type=float, default=0.0,
                    help="Abs clamp on macro log_scale_xy delta; <=0 disables.")
    ap.add_argument("--hist_relayout_reset_optimizer_state", type=int, default=1, choices=[0, 1],
                    help="1: clear optimizer state after restoring the window-start snapshot and applying macro relayout.")

    ap.add_argument("--lr_affine", type=float, default=0.02)
    ap.add_argument("--clip_affine", type=float, default=5.0)
    ap.add_argument("--grad_mul_affine", type=float, default=1.0)

    # -------- NEW: theta hard cap (degrees, |theta|<=cap), and optional canvas keep --------
    ap.add_argument("--theta", type=float, default=0.0, help="theta 旋转硬上限（角度制，|theta|<=cap；<=0 表示关闭）")
    ap.add_argument("--canvas_keep_px", type=float, default=0.0, help="把整词 joint bbox 硬投影到画布边界内的留白(px)；<=0 关闭（只做 theta cap）")
    ap.add_argument(
        "--topo_writeback_optimizer_reset_mode",
        type=str,
        default="old",
        choices=["old", "all", "none"],
        help="Topo writeback后优化器状态重置模式: old=仅xy/r_log, all=xy/r_log/translate/affine, none=不清理",
    )
    # ----------------------------------------------------

    # ---- self-collision projection (no loss weight) ----
    ap.add_argument("--selfcoll_proj_steps", type=int, default=2, help="每次iter后做几次自交投影")
    ap.add_argument("--selfcoll_gap_px", type=float, default=1.5, help="最小净空(px)，会加到 segment 半径上")
    ap.add_argument("--selfcoll_eps_px", type=float, default=0.25, help="小于该穿透深度(px)不处理，防抖")
    ap.add_argument("--selfcoll_lr", type=float, default=0.6, help="每次投影修正比例(0..1)，越大越硬")
    ap.add_argument("--selfcoll_max_step_px", type=float, default=2.0, help="单次投影每个joint最大位移(px)")
    ap.add_argument("--selfcoll_l2_lam", type=float, default=0.25, help="把推开量沿骨架做L2传播的lambda；0=不传播")
    ap.add_argument("--selfcoll_near_k", type=int, default=2, help="同一stroke内边序差<=k的pair跳过")
    ap.add_argument("--selfcoll_max_pairs", type=int, default=4000, help="每个glyph最多pair数(>0随机截断)")
    ap.add_argument("--selfcoll_log_every", type=int, default=50, help="self-collision 日志间隔（iter）；0关闭")
    ap.add_argument("--topo_post_selfcoll_steps", type=int, default=0, help="topo写回后额外做几次自交投影；0关闭")
    ap.add_argument("--topo_post_selfcoll_gap_px", type=float, default=-1.0, help="<0 使用 selfcoll_gap_px")
    ap.add_argument("--topo_post_selfcoll_eps_px", type=float, default=-1.0, help="<0 使用 selfcoll_eps_px")
    ap.add_argument("--topo_post_selfcoll_lr", type=float, default=-1.0, help="<0 使用 selfcoll_lr")
    ap.add_argument("--topo_post_selfcoll_max_step_px", type=float, default=-1.0, help="<0 使用 selfcoll_max_step_px")
    ap.add_argument("--topo_post_selfcoll_l2_lam", type=float, default=-1.0, help="<0 使用 selfcoll_l2_lam")
    ap.add_argument("--selfcoll_inv_damp_lam", type=float, default=1e-3, help="selfcoll post->pre 反解使用阻尼伪逆的基准lambda")
    ap.add_argument("--selfcoll_pre_max_step", type=float, default=0.06, help="selfcoll 每步每joint在pre(glyph)空间最大位移；<=0关闭")
    ap.add_argument("--selfcoll_affine_sigma_soft", type=float, default=0.20, help="affine最小奇异值软阈值；低于该值自动衰减selfcoll推力")
    ap.add_argument("--selfcoll_affine_sigma_hard", type=float, default=0.05, help="affine最小奇异值硬阈值；低于该值跳过该glyph自交更新")
    ap.add_argument("--topo_post_selfcoll_inv_damp_lam", type=float, default=-1.0, help="<0 使用 selfcoll_inv_damp_lam")
    ap.add_argument("--topo_post_selfcoll_pre_max_step", type=float, default=-1.0, help="<0 使用 selfcoll_pre_max_step")
    ap.add_argument("--topo_post_selfcoll_affine_sigma_soft", type=float, default=-1.0, help="<0 使用 selfcoll_affine_sigma_soft")
    ap.add_argument("--topo_post_selfcoll_affine_sigma_hard", type=float, default=-1.0, help="<0 使用 selfcoll_affine_sigma_hard")
    # NEW: inject self-collision as an external force into L0/L1/L2 propagation (instead of post-step projection)
    ap.add_argument("--selfcoll_force_enable", action="store_true", help="把自碰撞推开作为外力注入 L0/L1/L2（推荐先用 inject=R2）")
    ap.add_argument("--selfcoll_force_w_post", type=float, default=1.0, help="自碰撞外力权重（注入到 L0/L1/L2 的 post-space force）")
    ap.add_argument("--selfcoll_force_inject", type=str, default="R2", choices=["G_post", "R2", "G_res"], help="注入点：G_post(分解前)/R2(推荐)/G_res(仅残差)")
    ap.add_argument("--selfcoll_force_keep_L0_like", action="store_true", help="不要从外力里移除 L0-like 分量(tx/ty/theta)；默认会移除以避免整体漂移")

    ap.add_argument("--selfcoll_force_disable_proj", action="store_true", help="启用 selfcoll_force 时禁用 post-step selfcoll projection（避免重复）")

    # NEW: inter-letter collision as L0/L1/L2 external force (broadphase AABB + KNN + segment narrowphase)
    ap.add_argument("--intercoll_force_enable", action="store_true", help="把字符间 overlap 推挤作为外力注入 L0/L1/L2（AABB邻居筛选 + segment窄相）")
    ap.add_argument("--intercoll_force_w_post", type=float, default=1.0, help="字符间外力权重（post-space）")
    ap.add_argument("--intercoll_force_inject", type=str, default="R2", choices=["G_post", "R2", "G_res"], help="注入点：G_post/R2/G_res")
    ap.add_argument("--intercoll_force_keep_L0_like", action="store_true", help="不要从字符间外力里移除 L0-like 分量；默认移除防止整体漂移")

    ap.add_argument("--intercoll_neighbor_k", type=int, default=4, help="每个glyph最多选择K个AABB重叠邻居（K<=0表示不限制，仅AABB重叠）")
    ap.add_argument("--intercoll_bbox_expand_px", type=float, default=8.0, help="AABB broadphase 扩张(px)")
    ap.add_argument("--intercoll_max_edges", type=int, default=256, help="每个glyph用于窄相的最大边数（stride subsample）")
    ap.add_argument("--intercoll_max_seg_pairs", type=int, default=65536, help="每个候选对最多评估的segment对数（控制E_a*E_b）")

    ap.add_argument("--intercoll_gap_px", type=float, default=0.0, help="字符间最小间隙目标(px)，0表示只防穿插不追gap")
    ap.add_argument("--intercoll_eps_px", type=float, default=0.25, help="penetration激活阈值(px)")
    ap.add_argument("--intercoll_lr", type=float, default=0.15, help="每步推挤系数（越小越不拖慢VSD）")
    ap.add_argument("--intercoll_max_step_px", type=float, default=2.0, help="每步每joint最大推挤(px)")
    ap.add_argument("--intercoll_l2_lam", type=float, default=0.0, help="字符间外力在post空间沿骨架扩散的平滑系数(>0启用)")
 
    # ---- mesh reachability (no-flip) ----
    ap.add_argument("--use_mesh_reach", action="store_true", help="启用 Mesh 可达性限制（no-flip），开启时默认回拉")
    ap.add_argument("--mesh_reach_eps_px", type=float, default=0.5, help="三角形有向面积阈值(px^2)，越大越保守")
    ap.add_argument("--mesh_reach_pullback", type=float, default=0.6, help="回拉强度（post-space 外力系数）")
    ap.add_argument("--mesh_reach_max_step_px", type=float, default=2.0, help="单步回拉最大位移(px)")

    # ---------------- pre-word dump (harden -> (erode) -> region partition) ----------------
    ap.add_argument("--no_preword_dump", action="store_true", help="Disable dumping pre-word panel/npz every save_every.")
    ap.add_argument("--no_init_step0_npz", action="store_true",
                    help="Disable dumping step2_cache/pre_topo_last_input_0000.npz after init preview.")
    ap.add_argument("--stop_after_init_step0_npz", action="store_true",
                    help="Exit after init preview and step2_cache/pre_topo_last_input_0000.npz are written.")
    ap.add_argument("--preword_harden_thr", type=float, default=0.5)
    ap.add_argument("--preword_do_erode", action="store_true",
                    help="Erode hardened mask by word_close_radius (approx subtract word-close).")
    ap.add_argument("--preword_erode_r", type=int, default=-1,
                    help="Override erosion radius; -1 uses word_close_radius.")
    ap.add_argument("--preword_letter_thr", type=float, default=0.5,
                    help="Threshold for per-letter masks used in region partition.")
    ap.add_argument("--preword_letter_dilate_px", type=int, default=2,
                    help="Dilate per-letter bins before DT partition (helps cover bridges).")
    # tube primitive
    # ---------------- OCR L2 snapshot export (offline OCR dataset) ----------------
    ap.add_argument("--ocr_l2_snapshot_enable", action="store_true",
                    help="Export specified-letter L2 deformation snapshots during training.")
    ap.add_argument("--ocr_l2_every", type=int, default=100,
                    help="Snapshot period (iters).")
    ap.add_argument("--ocr_l2_letters", type=str, default="",
                    help="Target letters/indices. Examples: 'a,e,m' or 'idx:0,idx:3' or '#2,#5' or 'camel'. Empty=all.")
    ap.add_argument("--ocr_l2_dirname", type=str, default="ocr_l2_snapshots",
                    help="Output subdir under out_dir for OCR-L2 snapshots.")
    ap.add_argument("--ocr_l2_image_res", type=int, default=96,
                    help="Exported OCR image resolution.")
    ap.add_argument("--ocr_l2_pad_px", type=int, default=4,
                    help="Crop padding before resize.")
    ap.add_argument("--ocr_l2_invert", action="store_true",
                    help="If set, export white-on-black OCR images (default black-on-white).")
    ap.add_argument("--ocr_l2_render_mode", type=str, default="tube_post",
                    choices=["tube_post", "tube_raw", "outline_both"],
                    help="Snapshot mask source: tube_post (legacy close+fill), tube_raw (no close/fill), outline_both (outline+inline polygons).")
    ap.add_argument("--ocr_l2_close_radius", type=int, default=-1,
                    help="Snapshot close radius override. -1=auto (tube_post uses char_close_radius; others use 0).")
    ap.add_argument("--ocr_l2_fill_recon_radius", type=int, default=-1,
                    help="Snapshot fill-recon radius override. -1=auto (tube_post uses char_fill_recon_radius; others use 0).")
    ap.add_argument("--ocr_l2_even_odd", type=int, default=1, choices=[0, 1],
                    help="For outline_both renderer: 1 enables even-odd hole carving (recommended).")
    ap.add_argument("--ocr_l2_max_poly_pts", type=int, default=256,
                    help="For outline_both renderer: max points per contour ring (<=0 means no subsample).")
    ap.add_argument("--ocr_l2_spp", type=int, default=1,
                    help="For outline_both renderer: diffvg samples per pixel.")

    args = ap.parse_args()
    if bool(getattr(args, "capsule", False)):
        args.tube_mode = "capsule"
    args.tube_mode = str(getattr(args, "tube_mode", "samples")).lower()
    args.capsule_fill_mode = str(getattr(args, "capsule_fill_mode", "solid")).lower()
    args.ocr_l2_render_mode = str(getattr(args, "ocr_l2_render_mode", "tube_post")).lower()
    # ---------------- radius lock mode (0/0 flag) ----------------
    # 用户经常用 --rlog_min=0 --rlog_max=0 来表达“VSD 阶段 radius 固定”。
    # 但 topo 写回半径也会走 rlog clamp；如果不做特殊处理，写回会被立刻夹回 0。
    # 这里把 0/0 解释为“冻结 radius 的梯度更新（VSD 阶段不变），但允许 topo 在阶段切换时重设 radius”。
    _user_rlog_min = float(args.rlog_min)
    _user_rlog_max = float(args.rlog_max)
    args._radius_lock_flag = (abs(_user_rlog_min) < 1e-12 and abs(_user_rlog_max) < 1e-12)
    if args._radius_lock_flag:
        # 记录用户输入（仅用于日志/调试）
        args._user_rlog_min = _user_rlog_min
        args._user_rlog_max = _user_rlog_max

        # 将 rlog 的数值范围 clamp 还原为 argparse 默认值，避免 topo writeback 被夹死。
        # _def_rlog_min = float(ap.get_default("rlog_min"))
        # _def_rlog_max = float(ap.get_default("rlog_max"))
        # args.rlog_min = _def_rlog_min
        # args.rlog_max = _def_rlog_max

        # 关键：强制关闭 radius 的梯度更新，让 VSD 阶段 radius 固定；topo 写回仍然会直接改 joint_r_log。
        args.l2_no_radius = True

        print(
            "[RADIUS_LOCK] detected --rlog_min=0 & --rlog_max=0 -> "
            "freeze radius grads during VSD; do NOT clamp rlog; topo writeback sets absolute rlog."
        )

    # apply soft-close config (globals used by morph_close)
    global _USE_SOFT_CLOSE, _SOFT_CLOSE_TAU
    global _WORD_BAG_MODE, _WORD_BAG_OUT_RADIUS, _WORD_BAG_SMOOTH_SIGMA, _WORD_BAG_SMOOTH_THR
    global _WORD_BAG_ANCHOR_RADIUS, _WORD_BAG_RECON_ITERS, _WORD_BAG_POST_CLOSE_RADIUS, _WORD_BAG_FILL_RECON_RADIUS
    _USE_SOFT_CLOSE = (not bool(args.hard_close))
    _SOFT_CLOSE_TAU = float(args.soft_close_tau)
    _WORD_BAG_MODE = str(getattr(args, "word_bag_mode", "legacy_close")).lower().strip()
    _WORD_BAG_OUT_RADIUS = int(max(0, int(getattr(args, "word_bag_out_radius", 0))))
    _WORD_BAG_SMOOTH_SIGMA = float(max(0.0, float(getattr(args, "word_bag_smooth_sigma", 1.8))))
    _WORD_BAG_SMOOTH_THR = float(getattr(args, "word_bag_smooth_thr", 0.42))
    _WORD_BAG_ANCHOR_RADIUS = int(max(0, int(getattr(args, "word_bag_anchor_radius", 1))))
    _WORD_BAG_RECON_ITERS = int(max(0, int(getattr(args, "word_bag_recon_iters", 3))))
    _WORD_BAG_POST_CLOSE_RADIUS = int(max(0, int(getattr(args, "word_bag_post_close_radius", 1))))
    _WORD_BAG_FILL_RECON_RADIUS = int(max(0, int(getattr(args, "word_bag_fill_recon_radius", 0))))
    print(f"[soft_close] enabled={_USE_SOFT_CLOSE} tau={_SOFT_CLOSE_TAU:.6g}")
    print(
        f"[word_bag] mode={_WORD_BAG_MODE} out_r={_WORD_BAG_OUT_RADIUS} "
        f"sigma={_WORD_BAG_SMOOTH_SIGMA:.4g} thr={_WORD_BAG_SMOOTH_THR:.4g} "
        f"anchor_r={_WORD_BAG_ANCHOR_RADIUS} recon_iters={_WORD_BAG_RECON_ITERS} "
        f"post_close_r={_WORD_BAG_POST_CLOSE_RADIUS} fill_recon_r={_WORD_BAG_FILL_RECON_RADIUS}"
    )

    # --------------------- run-level seeding (set ONCE) ---------------------
    def _seed_all(seed: int):
        import random
        import numpy as np
        import torch
        os.environ["PYTHONHASHSEED"] = str(int(seed))
        random.seed(int(seed))
        np.random.seed(int(seed))
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))

    if int(args.seed) != 0:
        _seed_all(int(args.seed))
        print("[seed] using seed =", int(args.seed), " torch.initial_seed()=", torch.initial_seed())
    else:
        print("[seed] disabled (seed=0). torch.initial_seed()=", torch.initial_seed())
    # -----------------------------------------------------------------------

    if args.anomaly:
        torch.autograd.set_detect_anomaly(True)

    device_str = ("cuda:0" if (args.device == "auto" and torch.cuda.is_available()) else args.device)
    if device_str == "auto":
        device_str = "cpu"
    device = torch.device(device_str)
    print("[DEV]", device)
    direct_rawG = bool(args.use_l0l1l2) and bool(getattr(args, "l2_direct_rawG", False))
    pure_l2_only = bool(args.use_l0l1l2) and bool(getattr(args, "l2_pure_l2_only", False))
    pure_l2_inject = bool(args.use_l0l1l2) and (bool(getattr(args, "l2_pure_inject", False)) or pure_l2_only)
    train_L1 = bool(args.use_l0l1l2) and (not bool(args.l2_no_L1)) and (not pure_l2_inject) and (not direct_rawG)
    train_radius = bool(args.use_l0l1l2) and (not bool(args.l2_no_radius)) and (not pure_l2_only) and (not direct_rawG)
    l2_res_on = bool(args.use_l0l1l2) and (not pure_l2_only) and (not direct_rawG) and bool(args.l2_use_residual) and (float(args.l2_res_w) != 0.0)
    _mode_name = "DIRECT_RAW_G" if direct_rawG else ("PURE_L2_ONLY" if pure_l2_only else ("PURE_L2_INJECT" if pure_l2_inject else "L0 + L2-smooth"))
    print(
        "[MODE] Step1 = " + _mode_name
        + (" + residual" if l2_res_on else "")
        + f", L1={'ON' if train_L1 else 'OFF'}"
        + f", radius={'ON' if train_radius else 'OFF'}"
    )

    # VSD RNG: use a dedicated Generator so runs differ when --seed differs,
    # and are reproducible within a run, without re-seeding every iter.
    g_vsd = None
    if int(args.seed) != 0:
        if device.type == "cuda":
            g_vsd = torch.Generator(device=device).manual_seed(int(args.seed))
        else:
            g_vsd = torch.Generator().manual_seed(int(args.seed))
    theta_max_abs = float(math.radians(float(args.theta))) if float(args.theta) > 0.0 else 0.0
    if theta_max_abs > 0.0:
        print(f"[theta_cap] |theta| <= {args.theta:.3f} deg  (= {theta_max_abs:.6f} rad)")

    if float(args.canvas_keep_px) > 0.0:
        print(f"[canvas_keep] keep_px={float(args.canvas_keep_px):.3f}  (hard projection via translate)")

    topo_canvas_keep_px = float(getattr(args, "topo_canvas_keep_px", -1.0))
    if topo_canvas_keep_px < 0.0:
        topo_canvas_keep_px = float(getattr(args, "canvas_keep_px", 0.0))
    if topo_canvas_keep_px > 0.0:
        print(
            f"[topo_canvas_guard] keep_px={float(topo_canvas_keep_px):.3f} "
            f"radius_clip={int(getattr(args, 'topo_radius_canvas_clip', 1))}"
        )

    # diffvg init
    R.init_diffvg_cpu()

    # dirs
    os.makedirs(args.out_dir, exist_ok=True)
    blur_dir = os.path.join(args.out_dir, "blur")
    debug_dir = os.path.join(args.out_dir, "debug")
    result_dir = os.path.join(args.out_dir, "result")
    loss_dir = os.path.join(args.out_dir, "loss")
    combine_dir = os.path.join(args.out_dir, "combine")
    pre_word_dir = os.path.join(args.out_dir, "pre-word")
    step2_cache_dir = os.path.join(args.out_dir, "step2_cache")
    pt_dir = os.path.join(args.out_dir, "pt")

    for d in [blur_dir, debug_dir, result_dir, loss_dir, combine_dir, pre_word_dir, step2_cache_dir, pt_dir]:
        os.makedirs(d, exist_ok=True)

    _dump_run_args_json(
        out_dir=str(args.out_dir),
        args=args,
        effective={
            "device": str(device),
            "use_soft_close": bool(_USE_SOFT_CLOSE),
            "soft_close_tau": float(_SOFT_CLOSE_TAU),
            "word_bag_mode": str(_WORD_BAG_MODE),
            "word_bag_out_radius": int(_WORD_BAG_OUT_RADIUS),
            "word_bag_smooth_sigma": float(_WORD_BAG_SMOOTH_SIGMA),
            "word_bag_smooth_thr": float(_WORD_BAG_SMOOTH_THR),
            "word_bag_anchor_radius": int(_WORD_BAG_ANCHOR_RADIUS),
            "word_bag_recon_iters": int(_WORD_BAG_RECON_ITERS),
            "word_bag_post_close_radius": int(_WORD_BAG_POST_CLOSE_RADIUS),
            "word_bag_fill_recon_radius": int(_WORD_BAG_FILL_RECON_RADIUS),
        },
    )

    vsd_constraint_proj_enable = bool(getattr(args, "vsd_constraint_proj_enable", False))
    vsd_constraint_proj_every = max(1, int(getattr(args, "vsd_constraint_proj_every", 1)))
    vsd_constraint_proj_log_every = int(getattr(args, "vsd_constraint_proj_log_every", 50))
    vsd_constraint_proj_source_topk = int(getattr(args, "vsd_constraint_proj_source_topk", 4))
    vsd_constraint_proj_source_min_disp_px = float(getattr(args, "vsd_constraint_proj_source_min_disp_px", 0.25))
    vsd_constraint_proj_runs = 0
    vsd_constraint_proj_log_txt = os.path.join(args.out_dir, "vsd_constraint_proj_log.txt")
    if vsd_constraint_proj_enable:
        if not bool(getattr(args, "use_l0l1l2", False)):
            print("[vsd_proj] requires --use_l0l1l2 (projection is inserted at R2 stage); disabling.")
            vsd_constraint_proj_enable = False
        else:
            with open(vsd_constraint_proj_log_txt, "w", encoding="utf-8") as f:
                f.write(
                    "it,glyphs,nodes,n_edges,source_nodes,anti_fix_count,edge_fix_count,"
                    "raw_norm_mean_px,proj_norm_mean_px,corr_norm_mean_px,mean_shift_norm,"
                    "restore_norm_mean_px,restore_gate_mean,"
                    "hole_loops_total,hole_loops_closed,hole_loops_active,hole_corr_norm_mean_px,"
                    "hole_raw_norm_mean_px,hole_cap_mean_px,hole_cap_floor_hits,hole_cap_floor_hit_ratio\n"
                )
            print(
                f"[vsd_proj] enabled every={vsd_constraint_proj_every} "
                f"source_topk={vsd_constraint_proj_source_topk} "
                f"cap_px={float(getattr(args, 'vsd_constraint_proj_capacity_px', 1.5)):.3f} "
                f"min_edge_ratio={float(getattr(args, 'vsd_constraint_proj_min_edge_ratio', 0.8)):.3f} "
                f"restore={int(bool(getattr(args, 'vsd_constraint_proj_restore_enable', False)))} "
                f"restore_w={float(getattr(args, 'vsd_constraint_proj_restore_w', 0.08)):.3f} "
                f"hole={int(bool(getattr(args, 'vsd_constraint_proj_hole_enable', False)))}"
            )

    vsd_mask_guard_enable = bool(getattr(args, "vsd_mask_guard_enable", False))
    vsd_mask_guard_log_every = int(getattr(args, "vsd_mask_guard_log_every", 20))
    vsd_mask_guard_log_txt = os.path.join(args.out_dir, "vsd_mask_guard_log.txt")
    if vsd_mask_guard_enable:
        with open(vsd_mask_guard_log_txt, "w", encoding="utf-8") as f:
            f.write(
                "it,gate,debt_ratio,L_close_debt,L_raw_area,L_raw_overlap,L_raw_hole,"
                "area_ratio_min,hole_ratio_min,hole_active_n\n"
            )
        print(
            f"[vsd_mask_guard] enabled st={int(getattr(args, 'vsd_mask_guard_straight_through', 1))} "
            f"gw_close={float(getattr(args, 'vsd_mask_guard_close_grad_w', 1.0)):.3f} "
            f"gw_raw={float(getattr(args, 'vsd_mask_guard_raw_grad_w', 0.2)):.3f} "
            f"w_debt={float(getattr(args, 'w_vsd_mask_guard_close_debt', 0.0)):.3f} "
            f"w_area={float(getattr(args, 'w_vsd_mask_guard_raw_area', 0.0)):.3f} "
            f"w_overlap={float(getattr(args, 'w_vsd_mask_guard_raw_overlap', 0.0)):.3f} "
            f"w_hole={float(getattr(args, 'w_vsd_mask_guard_raw_hole', 0.0)):.3f}"
        )

    selfcoll_log_every = int(getattr(args, "selfcoll_log_every", 50))
    selfcoll_inv_damp_lam = max(0.0, float(getattr(args, "selfcoll_inv_damp_lam", 1e-3)))
    selfcoll_pre_max_step = max(0.0, float(getattr(args, "selfcoll_pre_max_step", 0.0)))
    selfcoll_affine_sigma_soft = max(0.0, float(getattr(args, "selfcoll_affine_sigma_soft", 0.0)))
    selfcoll_affine_sigma_hard = max(0.0, float(getattr(args, "selfcoll_affine_sigma_hard", 0.0)))
    if (selfcoll_affine_sigma_soft > 0.0) and (selfcoll_affine_sigma_hard > selfcoll_affine_sigma_soft):
        selfcoll_affine_sigma_hard = selfcoll_affine_sigma_soft

    selfcoll_log_txt = os.path.join(args.out_dir, "selfcoll_log.txt")
    with open(selfcoll_log_txt, "w", encoding="utf-8") as f:
        f.write(
            "it,stage,max_pen_px,steps_used,proj_steps,gap_px,eps_px,lr,max_step_px,l2_lam,"
            "inv_damp_lam,pre_max_step,sigma_soft,sigma_hard,min_sigma,n_soft,n_hard,max_pre_step\n"
        )

    topo_post_selfcoll_steps = max(0, int(getattr(args, "topo_post_selfcoll_steps", 0)))
    topo_post_selfcoll_gap_px = float(getattr(args, "topo_post_selfcoll_gap_px", -1.0))
    topo_post_selfcoll_eps_px = float(getattr(args, "topo_post_selfcoll_eps_px", -1.0))
    topo_post_selfcoll_lr = float(getattr(args, "topo_post_selfcoll_lr", -1.0))
    topo_post_selfcoll_max_step_px = float(getattr(args, "topo_post_selfcoll_max_step_px", -1.0))
    topo_post_selfcoll_l2_lam = float(getattr(args, "topo_post_selfcoll_l2_lam", -1.0))
    topo_post_selfcoll_inv_damp_lam = float(getattr(args, "topo_post_selfcoll_inv_damp_lam", -1.0))
    topo_post_selfcoll_pre_max_step = float(getattr(args, "topo_post_selfcoll_pre_max_step", -1.0))
    topo_post_selfcoll_affine_sigma_soft = float(getattr(args, "topo_post_selfcoll_affine_sigma_soft", -1.0))
    topo_post_selfcoll_affine_sigma_hard = float(getattr(args, "topo_post_selfcoll_affine_sigma_hard", -1.0))

    if topo_post_selfcoll_gap_px < 0.0:
        topo_post_selfcoll_gap_px = float(args.selfcoll_gap_px)
    if topo_post_selfcoll_eps_px < 0.0:
        topo_post_selfcoll_eps_px = float(args.selfcoll_eps_px)
    if topo_post_selfcoll_lr < 0.0:
        topo_post_selfcoll_lr = float(args.selfcoll_lr)
    if topo_post_selfcoll_max_step_px < 0.0:
        topo_post_selfcoll_max_step_px = float(args.selfcoll_max_step_px)
    if topo_post_selfcoll_l2_lam < 0.0:
        topo_post_selfcoll_l2_lam = float(args.selfcoll_l2_lam)
    if topo_post_selfcoll_inv_damp_lam < 0.0:
        topo_post_selfcoll_inv_damp_lam = float(selfcoll_inv_damp_lam)
    if topo_post_selfcoll_pre_max_step < 0.0:
        topo_post_selfcoll_pre_max_step = float(selfcoll_pre_max_step)
    if topo_post_selfcoll_affine_sigma_soft < 0.0:
        topo_post_selfcoll_affine_sigma_soft = float(selfcoll_affine_sigma_soft)
    if topo_post_selfcoll_affine_sigma_hard < 0.0:
        topo_post_selfcoll_affine_sigma_hard = float(selfcoll_affine_sigma_hard)

    topo_post_selfcoll_inv_damp_lam = max(0.0, float(topo_post_selfcoll_inv_damp_lam))
    topo_post_selfcoll_pre_max_step = max(0.0, float(topo_post_selfcoll_pre_max_step))
    topo_post_selfcoll_affine_sigma_soft = max(0.0, float(topo_post_selfcoll_affine_sigma_soft))
    topo_post_selfcoll_affine_sigma_hard = max(0.0, float(topo_post_selfcoll_affine_sigma_hard))
    if (topo_post_selfcoll_affine_sigma_soft > 0.0) and (topo_post_selfcoll_affine_sigma_hard > topo_post_selfcoll_affine_sigma_soft):
        topo_post_selfcoll_affine_sigma_hard = topo_post_selfcoll_affine_sigma_soft

    if int(args.selfcoll_proj_steps) > 0:
        print(
            f"[selfcoll_proj] per-iter steps={int(args.selfcoll_proj_steps)} "
            f"gap={float(args.selfcoll_gap_px):.3f} eps={float(args.selfcoll_eps_px):.3f} "
            f"lr={float(args.selfcoll_lr):.3f} max_step={float(args.selfcoll_max_step_px):.3f} "
            f"l2_lam={float(args.selfcoll_l2_lam):.3f} "
            f"damp_lam={float(selfcoll_inv_damp_lam):.3g} pre_cap={float(selfcoll_pre_max_step):.4f} "
            f"sigma_soft={float(selfcoll_affine_sigma_soft):.4f} sigma_hard={float(selfcoll_affine_sigma_hard):.4f}"
        )
    if topo_post_selfcoll_steps > 0:
        print(
            f"[topo_post_selfcoll] steps={int(topo_post_selfcoll_steps)} "
            f"gap={float(topo_post_selfcoll_gap_px):.3f} eps={float(topo_post_selfcoll_eps_px):.3f} "
            f"lr={float(topo_post_selfcoll_lr):.3f} max_step={float(topo_post_selfcoll_max_step_px):.3f} "
            f"l2_lam={float(topo_post_selfcoll_l2_lam):.3f} "
            f"damp_lam={float(topo_post_selfcoll_inv_damp_lam):.3g} pre_cap={float(topo_post_selfcoll_pre_max_step):.4f} "
            f"sigma_soft={float(topo_post_selfcoll_affine_sigma_soft):.4f} sigma_hard={float(topo_post_selfcoll_affine_sigma_hard):.4f}"
        )

    l0l1l2_log_every = int(getattr(args, "l0l1l2_log_every", 1))
    l0l1l2_summary_log_txt = os.path.join(args.out_dir, "l0l1l2_decomp_summary_log.txt")
    l0l1l2_glyph_log_txt = os.path.join(args.out_dir, "l0l1l2_decomp_glyph_log.txt")
    if bool(getattr(args, "use_l0l1l2", False)) and int(l0l1l2_log_every) != 0:
        with open(l0l1l2_summary_log_txt, "w", encoding="utf-8") as f:
            f.write(
                "it,n_glyph,norm_G,norm_L0,norm_L1,norm_L2,norm_res,norm_r_res,"
                "ratio_L0,ratio_L1,ratio_L2,ratio_res,d_joint_xy,d_translate,img_delta\n"
            )
        with open(l0l1l2_glyph_log_txt, "w", encoding="utf-8") as f:
            f.write(
                "it,glyph_i,ch,Nj,norm_G,norm_L0,norm_L1,norm_L2,norm_res,"
                "ratio_L0,ratio_L1,ratio_L2,ratio_res,"
                "a0_tx,a0_ty,a0_log_scale,a0_theta_deg,a1_sx,a1_sy,"
                "theta_cur_deg,theta_next_deg,theta_clipped,edges_base,edges_aug\n"
            )
        print(f"[l0l1l2_log] enabled every={int(l0l1l2_log_every)} summary={l0l1l2_summary_log_txt}")

    loss_records: List[dict] = []
    loss_scale_log_txt = os.path.join(args.out_dir, "loss_scale_log.txt")
    with open(loss_scale_log_txt, "w", encoding="utf-8") as f:
        f.write(
            "it,loss,"
            "w_sem,L_sem,Lw_sem,"
            "w_r_prior,L_r_prior,Lw_r_prior,"
            "w_single,L_single_conn,Lw_single_conn,"
            "w_single_core,L_single_core,Lw_single_core,"
            "w_overlap,L_overlap,Lw_overlap,"
            "w_skel_point,L_skel_point,Lw_skel_point,"
            "w_keep_shape,keep_shape_gate,L_keep_shape,Lw_keep_shape,"
            "L_single,Lw_single_total\n"
        )
    cond_sem_alpha: Optional[torch.Tensor] = None
    cond_mask_edge_alpha: Optional[torch.Tensor] = None
    skel_point_ref_joint_xy: List[Optional[torch.Tensor]] = []
    skel_point_ref_weights: List[Optional[torch.Tensor]] = []
    keep_shape_refs: List[Dict[str, Any]] = []
    keep_shape_char_targets: Set[str] = set()
    keep_shape_idx_targets: Set[int] = set()
    keep_shape_log_txt = os.path.join(args.out_dir, "keep_shape_log.txt")
    keep_shape_log_every = int(getattr(args, "keep_shape_log_every", 1))
    keep_shape_log_enabled = False

    # load models
    models, used, chars = load_models_from_stage3_npz_dir(
        npz_dir=args.npz_dir,
        text=args.text,
        W=int(args.W),
        H=int(args.H),
        device=device,
        flip_y=bool(args.flip_y),
        freeze_base_radius=True,
        npz_radius_scale=float(args.npz_radius_scale),
    )
    print("[load] used npz:")
    for fp in used:
        print(" ", fp)

    # OCR-L2 snapshot export config (offline OCR training data)
    ocr_l2_char_targets, ocr_l2_idx_targets = _parse_ocr_l2_targets(str(getattr(args, "ocr_l2_letters", "")))
    ocr_l2_out_root = os.path.join(args.out_dir, str(getattr(args, "ocr_l2_dirname", "ocr_l2_snapshots")))
    ocr_l2_render_mode = str(getattr(args, "ocr_l2_render_mode", "tube_post")).lower()
    ocr_l2_close_radius = int(getattr(args, "ocr_l2_close_radius", -1))
    ocr_l2_fill_recon_radius = int(getattr(args, "ocr_l2_fill_recon_radius", -1))
    if ocr_l2_close_radius < 0:
        if ocr_l2_render_mode == "tube_post":
            ocr_l2_close_radius = int(getattr(args, "char_close_radius", 0))
        else:
            ocr_l2_close_radius = 0
    if ocr_l2_fill_recon_radius < 0:
        if ocr_l2_render_mode == "tube_post":
            ocr_l2_fill_recon_radius = int(getattr(args, "char_fill_recon_radius", 0))
        else:
            ocr_l2_fill_recon_radius = 0
    ocr_l2_even_odd = bool(int(getattr(args, "ocr_l2_even_odd", 1)))
    ocr_l2_max_poly_pts = int(getattr(args, "ocr_l2_max_poly_pts", 256))
    ocr_l2_spp = int(max(1, int(getattr(args, "ocr_l2_spp", 1))))
    if bool(getattr(args, "ocr_l2_snapshot_enable", False)):
        os.makedirs(ocr_l2_out_root, exist_ok=True)
        print(
            "[ocr_l2_snap] enabled:",
            "every=", int(max(1, int(getattr(args, "ocr_l2_every", 100)))),
            "mode=", ocr_l2_render_mode,
            "close=", int(ocr_l2_close_radius),
            "fill=", int(ocr_l2_fill_recon_radius),
            "even_odd=", bool(ocr_l2_even_odd),
            "poly_pts=", int(ocr_l2_max_poly_pts),
            "spp=", int(ocr_l2_spp),
            "chars=", sorted(list(ocr_l2_char_targets)),
            "idx=", sorted(list(ocr_l2_idx_targets)),
            "out=", ocr_l2_out_root,
        )

    # keep-shape target selector
    keep_shape_char_targets, keep_shape_idx_targets = _parse_ocr_l2_targets(
        str(getattr(args, "keep_shape_targets", ""))
    )

    # unify s_box across word
    s_box_ref = max(float(getattr(m, "s_box_orig", float(m.s_box))) for m in models)
    print(f"[layout] shared s_box_ref = {s_box_ref:.6f}")
    with torch.no_grad():
        for m in models:
            m.s_box = float(s_box_ref)

    # optional: per-letter relative init size (before layout, so spacing/centering policy is unchanged)
    init_scales = _parse_init_letter_scale_spec(str(getattr(args, "init_letter_scale_spec", "")), len(chars))
    if len(str(getattr(args, "init_letter_scale_spec", "")).strip()) > 0:
        _apply_init_letter_relative_scales_(models, chars, init_scales)

    print("[glyph bbox -> approx canvas(px) under shared s_box_ref]")
    for ch, m in zip(chars, models):
        bb = m.bbox.detach().cpu().numpy().astype(np.float32).reshape(-1)
        bw = float(bb[2] - bb[0])
        bh = float(bb[3] - bb[1])
        bw_px = bw * float(args.W) / float(s_box_ref)
        bh_px = bh * float(args.W) / float(s_box_ref)
        print(f"  {ch!r}: bbox(w={bw:.4f}, h={bh:.4f}) -> ({bw_px:.1f}px, {bh_px:.1f}px)")

    # layout: auto multiline by spaces, otherwise legacy single-line
    _layout_multiline_stats = layout_text_multiline_by_spaces_centered(
        models,
        text=str(args.text),
        W=int(args.W),
        H=int(args.H),
        pad_px=float(args.pad_px),
        line_gap_px=float(getattr(args, "init_multiline_gap_px", 0.0)),
        line_v_align=str(getattr(args, "init_line_v_align", "center")),
        multiline_h_align=str(getattr(args, "init_multiline_h_align", "center")),
    )
    if int(_layout_multiline_stats.get("applied", 0.0)) > 0:
        print(
            "[init_layout] multiline_by_spaces:",
            f"lines={int(_layout_multiline_stats.get('n_lines', 1.0))}",
            f"line_gap_px={float(_layout_multiline_stats.get('line_gap_px', 0.0)):.3f}",
            f"line_v_align={str(_layout_multiline_stats.get('line_v_align', 'center'))}",
            f"multiline_h_align={str(_layout_multiline_stats.get('multiline_h_align', 'center'))}",
            f"max_dy_px={float(_layout_multiline_stats.get('max_abs_shift_px', 0.0)):.3f}",
        )
    else:
        layout_word_centered_proportional(models, W=int(args.W), H=int(args.H), pad_px=float(args.pad_px))
        align_word_center_vertical_translate_only(models, W=int(args.W), H=int(args.H))
        print("[init_layout] single_line")

    try:
        _save_init_layout_stage_debug_outline(
            models,
            W=int(args.W),
            H=int(args.H),
            edge_res=int(args.edge_res),
            device=device,
            samples_per_seg=int(args.samples_per_seg),
            bridge_samples=int(args.bridge_samples),
            radius_boost=float(args.radius_boost),
            rlog_min=float(args.rlog_min),
            rlog_max=float(args.rlog_max),
            use_bridges=bool((not bool(args.no_bridges))),
            tube_mode=str(args.tube_mode),
            norm_margin_px=float(args.norm_margin_px),
            out_png=os.path.join(debug_dir, "init_stage1_standard_layout.png"),
        )
    except Exception:
        pass

    # stage hand-off init from previous cache
    init_cache_payload: Optional[Dict[str, Any]] = None
    if str(getattr(args, "init_from_cache_pt", "")).strip():
        init_cache_payload = _load_step2_cache_payload(str(args.init_from_cache_pt).strip())
        _apply_cache_state_to_models(
            models,
            chars,
            init_cache_payload,
            strict_char_match=bool(getattr(args, "init_from_cache_strict_char", False)),
        )

    _auto_pad_multiline_kept = False
    _auto_pad_applied = False
    _init_prefit_scale = 1.0
    if False and bool(int(getattr(args, "init_prefit_enable", 1))):
        _mfit = float(getattr(args, "init_prefit_margin_px", -1.0))
        if _mfit < 0.0:
            _mfit = float(getattr(args, "norm_margin_px", 10.0))
        _fit_ret = project_word_bbox_into_canvas_translate_only(
            models,
            W=int(args.W),
            H=int(args.H),
            margin_px=float(_mfit),
        )
        _init_prefit_scale = float(_fit_ret.get('scale', 1.0))
        print(
            f"[init_prefit] margin={float(_mfit):.3f} "
            f"scale={float(_init_prefit_scale):.6f} "
            f"dx={float(_fit_ret.get('dx_px', 0.0)):.3f} dy={float(_fit_ret.get('dy_px', 0.0)):.3f}"
        )

    try:
        _save_init_layout_stage_debug_outline(
            models,
            W=int(args.W),
            H=int(args.H),
            edge_res=int(args.edge_res),
            device=device,
            samples_per_seg=int(args.samples_per_seg),
            bridge_samples=int(args.bridge_samples),
            radius_boost=float(args.radius_boost),
            rlog_min=float(args.rlog_min),
            rlog_max=float(args.rlog_max),
            use_bridges=bool((not bool(args.no_bridges))),
            tube_mode=str(args.tube_mode),
            norm_margin_px=float(args.norm_margin_px),
            out_png=os.path.join(debug_dir, "init_stage2_fit_to_canvas.png"),
        )
    except Exception:
        pass

    if bool(int(getattr(args, "auto_pad_connect", 0))):
        _auto_pad_eps = float(getattr(args, "auto_pad_eps", -1.0))
        if _auto_pad_eps < 0.0:
            _auto_pad_eps = float(getattr(args, "auto_close_eps", 0.002))

        _char_close_eff = int(max(0, int(args.char_close_radius)))
        _char_fill_eff = int(max(0, int(args.char_fill_recon_radius)))
        _word_close_eff = int(max(0, int(args.word_close_radius)))
        _edge_fill_eff = int(max(0, int(args.edge_fill_recon_radius)))
        _word_close_border_keep = max(
            1,
            int(args.word_close_border_keep_px)
            if int(args.word_close_border_keep_px) >= 0
            else int(args.word_close_radius) + 1,
        )

        def _auto_pad_shift_model_xy_by_px(mi: SkeletonCharDeform, dx_px: float, dy_px: float = 0.0):
            sbox = float(getattr(mi, "s_box", int(args.W)))
            if hasattr(mi, "translate") and isinstance(mi.translate, torch.Tensor):
                mi.translate.data[0, 0] += float(dx_px) * (sbox / float(args.W))
                mi.translate.data[0, 1] += float(dy_px) * (sbox / float(args.W))

        def _auto_pad_eval_sem_connectivity(cur_models: List[SkeletonCharDeform]) -> float:
            fixed_norm_eval = _compute_fixed_norm_from_models_current_layout(
                cur_models,
                W=int(args.W),
                H=int(args.H),
                device=device,
                samples_per_seg=int(args.samples_per_seg),
                bridge_samples=int(args.bridge_samples),
                radius_boost=float(args.radius_boost),
                rlog_min=float(args.rlog_min),
                rlog_max=float(args.rlog_max),
                use_bridges=bool((not bool(args.no_bridges))),
                tube_mode=str(args.tube_mode),
                norm_margin_px=float(args.norm_margin_px),
            )
            a_word_eval, dbg_eval = build_word_alpha_edge_res_fixednorm(
                cur_models,
                W=int(args.W),
                H=int(args.H),
                edge_res=int(args.edge_res),
                device=device,
                fixed_norm=fixed_norm_eval,
                samples_per_seg=int(args.samples_per_seg),
                sigma=float(args.sigma),
                chunk=int(args.chunk),
                bridge_samples=int(args.bridge_samples),
                radius_boost=float(args.radius_boost),
                rlog_min=float(args.rlog_min),
                rlog_max=float(args.rlog_max),
                tube_mode=str(args.tube_mode),
                capsule_fill_mode=str(args.capsule_fill_mode),
                use_bridges=bool((not bool(args.no_bridges))),
                char_close_radius=int(_char_close_eff),
                char_fill_recon_radius=int(_char_fill_eff),
                word_close_radius=int(_word_close_eff),
                word_close_border_keep_px=int(_word_close_border_keep),
            )
            a_fill_eval = soft_fill_holes_reconstruct(a_word_eval, recon_radius=int(_edge_fill_eff))
            fill_sem_eval = downsample_avg(a_fill_eval, int(args.sem_size))

            _seed_override = None
            if bool(int(getattr(args, "single_use_multi_seed", 1))):
                _seed_override = _build_multi_seed_from_letters(
                    dbg_eval.get("a_letters_list", None) if isinstance(dbg_eval, dict) else None,
                    out_h=int(args.sem_size),
                    out_w=int(args.sem_size),
                    seed_sigma=float(args.single_seed_sigma),
                    power=float(args.single_power),
                )
            if bool(int(getattr(args, "auto_pad_require_black_bridge", 0))):
                fill_sem_eval = torch.sigmoid(
                    (fill_sem_eval - float(getattr(args, "auto_pad_black_thr", 0.55)))
                    * float(getattr(args, "auto_pad_black_gain", 28.0))
                )

            L_single_eval, _ = soft_connected_component_loss(
                fill_sem_eval,
                seed_sigma=float(args.single_seed_sigma),
                dilate_radius=int(args.single_dilate_r),
                iters=0,
                power=float(args.single_power),
                seed_override=_seed_override,
                detach_center=bool(int(getattr(args, "single_detach_center", 1))),
            )
            return float(L_single_eval.detach().item())

        def _auto_pad_hard_connected(cur_models: List[SkeletonCharDeform]) -> bool:
            # post-close hard connectivity only

            fixed_norm_eval = _compute_fixed_norm_from_models_current_layout(
                cur_models,
                W=int(args.W),
                H=int(args.H),
                device=device,
                samples_per_seg=int(args.samples_per_seg),
                bridge_samples=int(args.bridge_samples),
                radius_boost=float(args.radius_boost),
                rlog_min=float(args.rlog_min),
                rlog_max=float(args.rlog_max),
                use_bridges=bool((not bool(args.no_bridges))),
                tube_mode=str(args.tube_mode),
                norm_margin_px=float(args.norm_margin_px),
            )
            a_word_eval, dbg_eval = build_word_alpha_edge_res_fixednorm(
                cur_models,
                W=int(args.W),
                H=int(args.H),
                edge_res=int(args.edge_res),
                device=device,
                fixed_norm=fixed_norm_eval,
                samples_per_seg=int(args.samples_per_seg),
                sigma=float(args.sigma),
                chunk=int(args.chunk),
                bridge_samples=int(args.bridge_samples),
                radius_boost=float(args.radius_boost),
                rlog_min=float(args.rlog_min),
                rlog_max=float(args.rlog_max),
                tube_mode=str(args.tube_mode),
                capsule_fill_mode=str(args.capsule_fill_mode),
                use_bridges=bool((not bool(args.no_bridges))),
                char_close_radius=int(_char_close_eff),
                char_fill_recon_radius=int(_char_fill_eff),
                word_close_radius=int(_word_close_eff),
                word_close_border_keep_px=int(_word_close_border_keep),
            )
            a_fill_eval = soft_fill_holes_reconstruct(a_word_eval, recon_radius=int(_edge_fill_eff))
            fill_sem_eval = downsample_avg(a_fill_eval, int(args.sem_size))
            _thr = float(getattr(args, "auto_pad_black_thr", 0.55))
            m = (fill_sem_eval[0, 0].detach().cpu().numpy() >= _thr)
            if m.sum() <= 0:
                return False
            a_letters = dbg_eval.get("a_letters_list", None) if isinstance(dbg_eval, dict) else None
            if not isinstance(a_letters, list) or len(a_letters) <= 0:
                return False
            from collections import deque
            ys, xs = np.where(m)
            sy, sx = int(ys[0]), int(xs[0])
            Hm, Wm = int(m.shape[0]), int(m.shape[1])
            vis = np.zeros((Hm, Wm), dtype=np.uint8)
            q = deque([(sy, sx)])
            vis[sy, sx] = 1
            while q:
                y, x = q.popleft()
                if y > 0 and (not vis[y-1, x]) and m[y-1, x]: vis[y-1, x] = 1; q.append((y-1, x))
                if y + 1 < Hm and (not vis[y+1, x]) and m[y+1, x]: vis[y+1, x] = 1; q.append((y+1, x))
                if x > 0 and (not vis[y, x-1]) and m[y, x-1]: vis[y, x-1] = 1; q.append((y, x-1))
                if x + 1 < Wm and (not vis[y, x+1]) and m[y, x+1]: vis[y, x+1] = 1; q.append((y, x+1))
            for ai in a_letters:
                bi = (downsample_avg(ai, int(args.sem_size))[0, 0].detach().cpu().numpy() >= _thr)
                if bi.sum() <= 0:
                    continue
                if not bool((vis & bi).any()):
                    return False
            return True

        def _auto_pad_pre_overlap_mass(cur_models: List[SkeletonCharDeform]) -> float:
            fixed_norm_eval = _compute_fixed_norm_from_models_current_layout(
                cur_models,
                W=int(args.W),
                H=int(args.H),
                device=device,
                samples_per_seg=int(args.samples_per_seg),
                bridge_samples=int(args.bridge_samples),
                radius_boost=float(args.radius_boost),
                rlog_min=float(args.rlog_min),
                rlog_max=float(args.rlog_max),
                use_bridges=bool((not bool(args.no_bridges))),
                tube_mode=str(args.tube_mode),
                norm_margin_px=float(args.norm_margin_px),
            )
            _a_word, _dbg = build_word_alpha_edge_res_fixednorm(
                cur_models,
                W=int(args.W),
                H=int(args.H),
                edge_res=int(args.edge_res),
                device=device,
                fixed_norm=fixed_norm_eval,
                samples_per_seg=int(args.samples_per_seg),
                sigma=float(args.sigma),
                chunk=int(args.chunk),
                bridge_samples=int(args.bridge_samples),
                radius_boost=float(args.radius_boost),
                rlog_min=float(args.rlog_min),
                rlog_max=float(args.rlog_max),
                tube_mode=str(args.tube_mode),
                capsule_fill_mode=str(args.capsule_fill_mode),
                use_bridges=bool((not bool(args.no_bridges))),
                char_close_radius=int(_char_close_eff),
                char_fill_recon_radius=int(_char_fill_eff),
                word_close_radius=int(_word_close_eff),
                word_close_border_keep_px=int(_word_close_border_keep),
            )
            _letters = _dbg.get("a_letters_list", None) if isinstance(_dbg, dict) else None
            if not isinstance(_letters, list) or len(_letters) <= 1:
                return 0.0
            return float(_letters_overlap_mass_soft(_letters).detach().item())

        _auto_pad_pre_shift_total = 0.0
        _auto_pad_pre_max_abs = max(0.0, float(max(0.0, float(args.pad_px) - float(getattr(args, "auto_pad_min_px", 0.0)))))
        _auto_pad_bridge_px = float(max(0.0, (2.0 * float(_word_close_eff) + float(_char_close_eff)) * (float(args.sem_size) / max(1.0, float(args.edge_res)))))
        _auto_pad_shift_acc = [0.0 for _ in range(len(models))]
        if len(models) >= 2 and _auto_pad_pre_max_abs > 0.0:
            for _i in range(len(models) - 1):
                _x0_i, _x1_i, _, _ = _estimate_char_bbox_canvas_outline_first(models[_i], W=int(args.W), H=int(args.H))
                _x0_j, _x1_j, _, _ = _estimate_char_bbox_canvas_outline_first(models[_i + 1], W=int(args.W), H=int(args.H))
                _gap = float(_x0_j) - float(_x1_i)
                _need = max(0.0, _gap - _auto_pad_bridge_px)
                if _need <= 1e-6:
                    continue
                _move = 0.5 * float(_need)
                _left_budget = max(0.0, _auto_pad_pre_max_abs - abs(_auto_pad_shift_acc[_i]))
                _right_budget = max(0.0, _auto_pad_pre_max_abs - abs(_auto_pad_shift_acc[_i + 1]))
                _move = min(_move, _left_budget, _right_budget)
                if _move <= 1e-6:
                    continue
                _auto_pad_shift_model_xy_by_px(models[_i], +float(_move), 0.0)
                _auto_pad_shift_model_xy_by_px(models[_i + 1], -float(_move), 0.0)
                _auto_pad_shift_acc[_i] += float(_move)
                _auto_pad_shift_acc[_i + 1] -= float(_move)
                _auto_pad_pre_shift_total += float(_move)

        _auto_pad_cfg = SemSpacingConfig(
            eps_target=float(_auto_pad_eps),
            max_outer_rounds=max(1, int(getattr(args, "auto_pad_max_evals", 80))),
            pair_passes_per_round=1,
            step_px_init=max(1e-3, float(getattr(args, "auto_pad_step_px", 0.5))),
            step_px_min=max(1e-3, 0.25 * float(getattr(args, "auto_pad_step_px", 0.5))),
            step_decay=0.5,
            max_shift_abs_px=float(_auto_pad_pre_max_abs),
            anchor_mode="center",
            early_stop_patience=2,
        )
        _auto_pad_ret = optimize_letter_spacing_for_sem_connectivity(
            models,
            evaluate_fn=_auto_pad_eval_sem_connectivity,
            apply_shift_fn=_auto_pad_shift_model_xy_by_px,
            config=_auto_pad_cfg,
        )

        _auto_pad_overlap_mass = float(_auto_pad_pre_overlap_mass(models))
        _auto_pad_hard_conn = bool(_auto_pad_hard_connected(models)) and bool(_auto_pad_overlap_mass <= 1e-6)
        _auto_pad_ret = SemSpacingResult(
            found=int(_auto_pad_hard_conn),
            loss_init=float(_auto_pad_ret.loss_init),
            loss_final=float(_auto_pad_ret.loss_final),
            n_evals=int(_auto_pad_ret.n_evals),
            rounds_used=int(_auto_pad_ret.rounds_used),
            step_final_px=float(_auto_pad_ret.step_final_px),
            shifts_px=list(_auto_pad_ret.shifts_px),
            history=list(_auto_pad_ret.history),
        )

        _auto_pad_fallback_shift_total = 0.0
        _auto_pad_fallback_rounds = 0
        if int(_auto_pad_ret.found) == 0 and len(models) >= 2 and _auto_pad_pre_max_abs > 0.0:
            _center_idx = 0.5 * float(max(0, len(models) - 1))
            _step_fb = max(1e-3, float(getattr(args, "auto_pad_step_px", 0.5)))
            _cur_loss_fb = float(_auto_pad_ret.loss_final)
            _hard_fb = bool(_auto_pad_hard_conn)
            _max_fb_rounds = max(1, int(getattr(args, "auto_pad_max_evals", 80)))
            _fb_shift_acc = [0.0 for _ in range(len(models))]
            for _rd in range(_max_fb_rounds):
                _moved_this_round = 0
                _round_dx = [0.0 for _ in range(len(models))]
                for _i in range(len(models)):
                    _rel = _center_idx - float(_i)
                    if abs(_rel) <= 1e-12:
                        continue
                    _sign = 1.0 if _rel > 0.0 else -1.0
                    _budget = max(0.0, _auto_pad_pre_max_abs - abs(_fb_shift_acc[_i]))
                    _dx = float(min(_step_fb, _budget)) * _sign
                    if abs(_dx) <= 1e-12:
                        continue
                    _auto_pad_shift_model_xy_by_px(models[_i], _dx, 0.0)
                    _round_dx[_i] += float(_dx)
                    _fb_shift_acc[_i] += float(_dx)
                    _auto_pad_fallback_shift_total += abs(float(_dx))
                    _moved_this_round += 1
                _auto_pad_fallback_rounds = _rd + 1
                if _moved_this_round <= 0:
                    break
                _overlap_fb = float(_auto_pad_pre_overlap_mass(models))
                if _overlap_fb > 1e-6:
                    for _j, _dxj in enumerate(_round_dx):
                        if abs(_dxj) > 1e-12:
                            _auto_pad_shift_model_xy_by_px(models[_j], -float(_dxj), 0.0)
                            _fb_shift_acc[_j] -= float(_dxj)
                            _auto_pad_fallback_shift_total -= abs(float(_dxj))
                    break
                _cur_loss_fb = float(_auto_pad_eval_sem_connectivity(models))
                _hard_fb = bool(_auto_pad_hard_connected(models)) and bool(_overlap_fb <= 1e-6)
                if _hard_fb:
                    break
            _auto_pad_ret = SemSpacingResult(
                found=int(_hard_fb),
                loss_init=float(_auto_pad_ret.loss_init),
                loss_final=float(_cur_loss_fb),
                n_evals=int(_auto_pad_ret.n_evals),
                rounds_used=int(_auto_pad_ret.rounds_used),
                step_final_px=float(_auto_pad_ret.step_final_px),
                shifts_px=list(_auto_pad_ret.shifts_px),
                history=list(_auto_pad_ret.history),
            )

        print(
            f"[auto_pad] found={int(_auto_pad_ret.found)} "
            f"L_single={float(_auto_pad_ret.loss_init):.6f}->{float(_auto_pad_ret.loss_final):.6f} "
            f"black_bridge={int(getattr(args, 'auto_pad_require_black_bridge', 0))} "
            f"thr={float(getattr(args, 'auto_pad_black_thr', 0.55)):.3f} "
            f"gain={float(getattr(args, 'auto_pad_black_gain', 28.0)):.1f} "
            f"eps={float(_auto_pad_eps):.6f} "
            f"evals={int(_auto_pad_ret.n_evals)} rounds={int(_auto_pad_ret.rounds_used)} "
            f"step_final={float(_auto_pad_ret.step_final_px):.4f} pre_bridge_px={float(_auto_pad_bridge_px):.3f} pre_shift_total={float(_auto_pad_pre_shift_total):.3f} "
            f"fallback_shift_total={float(_auto_pad_fallback_shift_total):.3f} fallback_rounds={int(_auto_pad_fallback_rounds)} hard_thr={float(getattr(args, 'auto_pad_black_thr', 0.55)):.3f} overlap_mass={float(_auto_pad_overlap_mass):.6f}"
        )
        _auto_pad_applied = True

    # Re-apply multiline layout after auto-pad only for non-multiline-auto-pad path.
    if bool(int(getattr(args, "init_prefit_enable", 1))):
        print("[init_prefit] short-circuited by code path")

    if (not bool(_auto_pad_multiline_kept)) and (not bool(_auto_pad_applied)):
        _layout_multiline_stats_post = layout_text_multiline_by_spaces_centered(
            models,
            text=str(args.text),
            W=int(args.W),
            H=int(args.H),
            pad_px=float(args.pad_px),
            line_gap_px=float(getattr(args, "init_multiline_gap_px", 0.0)),
            line_v_align=str(getattr(args, "init_line_v_align", "center")),
            multiline_h_align=str(getattr(args, "init_multiline_h_align", "center")),
        )
        if int(_layout_multiline_stats_post.get("applied", 0.0)) > 0:
            print(
                "[init_layout] multiline_by_spaces_post_auto_pad:",
                f"lines={int(_layout_multiline_stats_post.get('n_lines', 1.0))}",
                f"line_gap_px={float(_layout_multiline_stats_post.get('line_gap_px', 0.0)):.3f}",
                f"line_v_align={str(_layout_multiline_stats_post.get('line_v_align', 'center'))}",
                f"multiline_h_align={str(_layout_multiline_stats_post.get('multiline_h_align', 'center'))}",
                f"max_dy_px={float(_layout_multiline_stats_post.get('max_abs_shift_px', 0.0)):.3f}",
            )
    else:
        print("[init_layout] keep_auto_pad_multiline_anchor=1 (skip post auto-pad relayout)")

    # Optional init-shape controls (apply after auto-pad relayout, before optimization)
    _xyratio_spec = str(getattr(args, "init_word_xyratio", "none"))
    _uniform_scale = _parse_init_word_uniform_scale(getattr(args, "init_word_uniform_scale", "1.0"))
    _layout_style = str(getattr(args, "init_layout_style", "none"))
    _layout_amp = float(getattr(args, "init_layout_style_amp_px", 0.0))
    _xyratio_stats = apply_init_word_xyratio_(
        models, W=int(args.W), H=int(args.H), xyratio_spec=_xyratio_spec
    )
    _uniform_scale_stats = apply_init_word_uniform_scale_(
        models, W=int(args.W), H=int(args.H), scale=_uniform_scale
    )
    _style_stats = apply_init_layout_style_(
        models, W=int(args.W), H=int(args.H), style=_layout_style, amp_px=_layout_amp
    )
    print(
        "[init_layout_ctrl]",
        f"xyratio={_xyratio_spec}",
        f"applied={int(_xyratio_stats.get('applied', 0.0))}",
        f"cur={float(_xyratio_stats.get('cur_ratio', 0.0)):.6f}",
        f"target={float(_xyratio_stats.get('target_ratio', 0.0)):.6f}",
        f"sx={float(_xyratio_stats.get('sx', 1.0)):.6f}",
        f"sy={float(_xyratio_stats.get('sy', 1.0)):.6f}",
        f"uniform_scale={float(_uniform_scale_stats.get('scale', 1.0)):.6f}",
        f"uniform_scale_applied={int(_uniform_scale_stats.get('enabled', 0.0))}",
        f"style={_layout_style}",
        f"amp={_layout_amp:.3f}",
        f"style_applied={int(_style_stats.get('applied', 0.0))}",
    )

    print("[post_vsd_zoom]", f"zoom={float(getattr(args, 'post_vsd_zoom', 1.0)):.6f}", "target=sem_proxy_fill->sem_alpha")

    # ---- precompute self-collision edge pairs (topology only) ----
    for m in models:
        _precompute_selfcoll_pairs_for_model(
            m,
            near_k=int(args.selfcoll_near_k),
            max_pairs=int(args.selfcoll_max_pairs),
        )

    # ---------------- init snapshot (Step2 ref, ONCE) ----------------
    # ✅ 只抓一次 joint_xy0_list（参数空间精确 ref），并且只写一次到磁盘（避免覆盖）
    with torch.no_grad():
        joint_xy0_list: List[torch.Tensor] = []
        for m in models:
            joint_xy0_list.append(m.joint_xy.detach().clone().cpu().float())

    ref_path = os.path.join(args.out_dir, "step2_ref_jointxy0.pt")
    if not os.path.exists(ref_path):
        torch.save(
            {
                "text": args.text,
                "chars": chars,
                "used_files": [os.path.basename(x) for x in used],
                "joint_xy0_list": joint_xy0_list,
            },
            ref_path,
        )
        print("[Step2 ref] saved:", ref_path)
    else:
        print("[Step2 ref] exists:", ref_path)
    # ---------------------------------------------------------------

    # stage2 mask condition (static, preloaded once)
    if str(getattr(args, "cond_mask_path", "")).strip():
        cond_11hw = _load_condition_mask_11hw(
            str(args.cond_mask_path).strip(),
            str(getattr(args, "cond_mask_key", "mask_fill_11HW")),
        ).to(device=device, dtype=torch.float32)
        if float(getattr(args, "cond_mask_binarize_thr", -1.0)) >= 0.0:
            thr = float(getattr(args, "cond_mask_binarize_thr", 0.5))
            cond_11hw = (cond_11hw >= thr).to(dtype=torch.float32)
        cond_sem_alpha = F.interpolate(
            cond_11hw,
            size=(int(args.sem_size), int(args.sem_size)),
            mode="bilinear",
            align_corners=False,
        ).clamp(0.0, 1.0).contiguous()
        cond_mask_edge_alpha = F.interpolate(
            cond_11hw,
            size=(int(args.edge_res), int(args.edge_res)),
            mode="bilinear",
            align_corners=False,
        ).clamp(0.0, 1.0).contiguous()
        print(
            "[cond_mask] loaded:",
            str(args.cond_mask_path),
            "key=",
            str(getattr(args, "cond_mask_key", "mask_fill_11HW")),
            "mode=",
            str(getattr(args, "cond_mask_mode", "replace")),
            "blend=",
            float(getattr(args, "cond_mask_blend", 1.0)),
            "straight_through=",
            bool(getattr(args, "cond_mask_straight_through", False)),
        )
        try:
            cond_rgba = torch.cat(
                [
                    (1.0 - cond_sem_alpha).repeat(1, 3, 1, 1).squeeze(0).permute(1, 2, 0),
                    cond_sem_alpha.squeeze(0).permute(1, 2, 0),
                ],
                dim=-1,
            )
            save_composite_rgba(cond_rgba, os.path.join(debug_dir, "cond_mask_sem.png"))
        except Exception:
            pass

    if bool(getattr(args, "stop_after_init_step0_npz", False)):
        with torch.no_grad():
            use_bridges_0000 = (not bool(args.no_bridges))
            per_centers, per_radii, perP, perR, perS = collect_per_char_samples_canvas(
                models,
                W=int(args.W),
                H=int(args.H),
                device=device,
                samples_per_seg=int(args.samples_per_seg),
                rlog_min=float(args.rlog_min),
                rlog_max=float(args.rlog_max),
                do_samples=(str(args.tube_mode).lower() != "capsule"),
            )
            pts0 = [c for c in per_centers if c.numel() > 0]
            if len(pts0) == 0:
                pts0 = [p for p in perP if p.numel() > 0]
            if use_bridges_0000:
                bc0, _ = collect_bridge_samples_canvas(
                    models,
                    perP=perP,
                    perR=perR,
                    perS=perS,
                    bridge_samples=int(args.bridge_samples),
                    tube_mode=str(args.tube_mode),
                    radius_boost=float(args.radius_boost),
                    device=device,
                    use_bridges=True,
                )
                if bc0.numel() > 0:
                    pts0.append(bc0)
            pts0 = torch.cat(pts0, dim=0) if pts0 else torch.zeros((0, 2), device=device)
            src_center0, sN0, dst_center0 = compute_canvas_fixed_norm_from_points(
                pts0, W=int(args.W), H=int(args.H), margin=float(args.norm_margin_px)
            )
            fixed_norm_0000 = (src_center0, float(sN0), dst_center0)

            a_word_0000, _ = build_word_alpha_edge_res_fixednorm(
                models,
                W=int(args.W),
                H=int(args.H),
                edge_res=int(args.edge_res),
                device=device,
                fixed_norm=fixed_norm_0000,
                samples_per_seg=int(args.samples_per_seg),
                sigma=float(args.sigma),
                chunk=int(args.chunk),
                bridge_samples=int(args.bridge_samples),
                radius_boost=float(args.radius_boost),
                rlog_min=float(args.rlog_min),
                rlog_max=float(args.rlog_max),
                use_bridges=use_bridges_0000,
                tube_mode=str(args.tube_mode),
                capsule_fill_mode=str(args.capsule_fill_mode),
                char_close_radius=int(args.char_close_radius),
                char_fill_recon_radius=int(args.char_fill_recon_radius),
                word_close_radius=int(args.word_close_radius),
                word_close_border_keep_px=int(args.word_close_border_keep_px),
            )
            a_word_0000 = _zoom_alpha_center_11HW(
                a_word_0000,
                float(getattr(args, "post_vsd_zoom", 1.0)),
            )
            a_fill_0000 = soft_fill_holes_reconstruct(
                a_word_0000,
                recon_radius=int(args.edge_fill_recon_radius),
            )

            ff_rgba = torch.cat(
                [torch.zeros(int(args.edge_res), int(args.edge_res), 3, device=device), a_fill_0000[0, 0].unsqueeze(-1)],
                dim=-1,
            ).clamp(0, 1)
            save_composite_rgba(ff_rgba, os.path.join(debug_dir, "init_fill_full.png"))

            white = torch.ones((int(args.H), int(args.W), 4), device=device, dtype=torch.float32)
            white[..., 3] = 1.0
            skel_rgba = _overlay_skel_on_combine_rgba(
                white,
                models,
                fixed_norm_0000,
                W=int(args.W),
                H=int(args.H),
                point_r=2,
                line_w=1,
            )
            save_composite_rgba(skel_rgba, os.path.join(step2_cache_dir, "skel_0000.png"))

            out_npz_0000 = os.path.join(step2_cache_dir, "pre_topo_last_input_0000.npz")
            export_last_pre_topo_input_npz(
                models=models,
                chars=chars,
                fixed_norm=fixed_norm_0000,
                mask_fill_11RR=a_fill_0000,
                mask_vsd_11RR=a_word_0000,
                mask_topo_target_11RR=None,
                mask_topo_target_source="",
                W=int(args.W),
                H=int(args.H),
                edge_res=int(args.edge_res),
                samples_per_seg=int(args.samples_per_seg),
                rlog_min=float(args.rlog_min),
                rlog_max=float(args.rlog_max),
                it_end=0,
                topo_tag="init_0000",
                out_npz_path=out_npz_0000,
            )
        print(f"[checkpoint_npz] stage=pre_topo path={out_npz_0000}")
        print("[init_step0_npz] stop_after_init_step0_npz=1; exiting before VSD helper and optimization loop.")
        return

    # stage geometry objective refs (skel-point weighted sum)
    if float(getattr(args, "w_skel_point", 0.0)) > 0.0:
        skel_ref_path = str(getattr(args, "skel_point_ref_cache_pt", "")).strip()
        if not skel_ref_path:
            skel_ref_path = str(getattr(args, "init_from_cache_pt", "")).strip()
        if skel_ref_path:
            skel_payload = _load_step2_cache_payload(skel_ref_path)
            skel_point_ref_joint_xy, skel_point_ref_weights = _build_skel_point_refs_from_cache(
                skel_payload,
                device=device,
                weight_mode=str(getattr(args, "skel_point_weight_mode", "radius")),
                weight_eps=float(getattr(args, "skel_point_weight_eps", 1e-3)),
            )
            print(
                "[skel_point] enabled: w=",
                float(getattr(args, "w_skel_point", 0.0)),
                "ref=",
                skel_ref_path,
                "mode=",
                str(getattr(args, "skel_point_weight_mode", "radius")),
            )
        else:
            print("[skel_point] warning: w_skel_point>0 but no ref cache set; disabling skel-point loss.")
            args.w_skel_point = 0.0

    # ---- baseline joints_canvas (P0) for final stats (contains initial L0) ----
    with torch.no_grad():
        P0_list = []
        Nj_list = []
        for m in models:
            P0 = m.joints_canvas(W=int(args.W), H=int(args.H)).detach().clone().to(device=device)
            P0_list.append(P0)
            Nj_list.append(int(P0.shape[0]))
        P0_all = torch.cat(P0_list, dim=0) if P0_list else torch.zeros((0, 2), device=device)

    # ---- template glyph joints (standard npz snapshot) for unified-region supervision ----
    # This stays in glyph coords; later we map it through *current* affine to build P_target.
    with torch.no_grad():
        tpl_joint_xy0_glyph_list = [m.joint_xy.detach().clone() for m in models]
        # ✅ NEW: capture per-letter L0 theta (radians) so topo can lock orientation around it
        tpl_theta0_list = []
        for m in models:
            if hasattr(m, "theta"):
                try:
                    tpl_theta0_list.append(float(m.theta.detach().cpu().float().item()))
                except Exception:
                    tpl_theta0_list.append(0.0)
            else:
                tpl_theta0_list.append(0.0)
    # -------------------------------------------------------------------------

    # ---------------- Step1: enable L1(aniso) + radius residual ----------------
    # NOTE: whether they actually update is controlled by --use_l0l1l2 plus --l2_no_L1/--l2_no_radius.
    with torch.no_grad():
        for m in models:
            if hasattr(m, "joint_r_log") and isinstance(m.joint_r_log, torch.Tensor):
                m.joint_r_log.requires_grad_(bool(train_radius))
            if hasattr(m, "log_scale_xy") and isinstance(m.log_scale_xy, torch.Tensor):
                m.log_scale_xy.requires_grad_(bool(train_L1))
    # -------------------------------------------------------------------------

    # params
    joint_xy_params = [m.joint_xy for m in models if hasattr(m, "joint_xy") and m.joint_xy.requires_grad]
    translate_params = [m.translate for m in models if hasattr(m, "translate") and m.translate.requires_grad]

    radius_params = [m.joint_r_log for m in models if hasattr(m, "joint_r_log") and isinstance(m.joint_r_log, torch.Tensor) and m.joint_r_log.requires_grad]

    # Step1: affine 训练 L0 相关（log_scale + theta）以及（可选）L1(log_scale_xy)
    affine_params = []
    for m in models:
        if hasattr(m, "log_scale") and isinstance(m.log_scale, torch.Tensor) and m.log_scale.requires_grad:
            affine_params.append(m.log_scale)
        if hasattr(m, "theta") and isinstance(m.theta, torch.Tensor) and m.theta.requires_grad:
            affine_params.append(m.theta)
        if train_L1 and hasattr(m, "log_scale_xy") and isinstance(m.log_scale_xy, torch.Tensor) and m.log_scale_xy.requires_grad:
            affine_params.append(m.log_scale_xy)

    param_groups = [
        {"params": joint_xy_params, "lr": float(args.lr_joint_xy)},
        {"params": translate_params, "lr": float(args.lr_translate)},
        {"params": affine_params, "lr": float(args.lr_affine)},
    ]
    if len(radius_params) > 0:
        param_groups.append({"params": radius_params, "lr": float(args.lr_radius)})
    optimizer = torch.optim.Adam(param_groups)

    hist_relayout: Optional[WindowedHistGradientRelayout] = None

    use_vsd_sem = float(getattr(args, "w_sem", 0.0)) > 0.0
    vsd_helper = None
    text_embeddings = None
    if use_vsd_sem:
        vsd_helper = IFVSDHelper(
            model_id_or_path=args.if_model_path,
            device=device,
            negative_prompt=args.negative_prompt,
        )
    else:
        print("[VSD] disabled (w_sem <= 0): pure geometry optimization path")

    # ---- optional: self-collision as L0/L1/L2 external force (gradient override) ----
    extra_selfcoll_force_post_fn = None
    if bool(getattr(args, 'selfcoll_force_enable', False)):
        extra_selfcoll_force_post_fn = make_selfcoll_force_post_fn(
            W=int(args.W),
            H=int(args.H),
            gap_px=float(args.selfcoll_gap_px),
            eps_px=float(args.selfcoll_eps_px),
            lr=float(args.selfcoll_lr),
            max_step_px=float(args.selfcoll_max_step_px),
            l2_lam=float(args.selfcoll_l2_lam),
            rlog_min=float(args.rlog_min),
            rlog_max=float(args.rlog_max),
        )
        print('[selfcoll_force] enabled: inject=', str(getattr(args, 'selfcoll_force_inject', 'R2')),
              ' w_post=', float(getattr(args, 'selfcoll_force_w_post', 1.0)),
              ' remove_L0_like=', (not bool(getattr(args, 'selfcoll_force_keep_L0_like', False))))
    # ---- optional: inter-letter collision as L0/L1/L2 external force (AABB+KNN broadphase) ----
    extra_intercoll_force_post_fn = None
    if bool(getattr(args, 'intercoll_force_enable', False)):
        extra_intercoll_force_post_fn = make_intercoll_force_post_fn(
            W=int(args.W),
            H=int(args.H),
            neighbor_k=int(getattr(args, 'intercoll_neighbor_k', 4)),
            bbox_expand_px=float(getattr(args, 'intercoll_bbox_expand_px', 8.0)),
            gap_px=float(getattr(args, 'intercoll_gap_px', 0.0)),
            eps_px=float(getattr(args, 'intercoll_eps_px', 0.25)),
            lr=float(getattr(args, 'intercoll_lr', 0.15)),
            max_step_px=float(getattr(args, 'intercoll_max_step_px', 2.0)),
            max_edges=int(getattr(args, 'intercoll_max_edges', 256)),
            max_seg_pairs=int(getattr(args, 'intercoll_max_seg_pairs', 65536)),
            l2_lam=float(getattr(args, 'intercoll_l2_lam', 0.0)),
            rlog_min=float(args.rlog_min),
            rlog_max=float(args.rlog_max),
        )
        print('[intercoll_force] enabled: K=', int(getattr(args, 'intercoll_neighbor_k', 4)),
              ' expand_px=', float(getattr(args, 'intercoll_bbox_expand_px', 8.0)),
              ' lr=', float(getattr(args, 'intercoll_lr', 0.15)),
              ' inject=', str(getattr(args, 'intercoll_force_inject', 'R2')),
              ' w_post=', float(getattr(args, 'intercoll_force_w_post', 1.0)),
              ' remove_L0_like=', (not bool(getattr(args, 'intercoll_force_keep_L0_like', False))))

    # ---- optional: mesh reachability (no-flip) as L0/L1/L2 external force ----
    extra_mesh_force_post_fn = None
    if bool(getattr(args, "use_mesh_reach", False)):
        extra_mesh_force_post_fn = make_mesh_reach_force_post_fn(
            W=int(args.W),
            H=int(args.H),
            eps_det_px=float(getattr(args, "mesh_reach_eps_px", 0.5)),
            pullback_w=float(getattr(args, "mesh_reach_pullback", 0.6)),
            max_step_px=float(getattr(args, "mesh_reach_max_step_px", 2.0)),
            rlog_min=float(args.rlog_min),
            rlog_max=float(args.rlog_max),
        )
        n_ok = sum(1 for m in models if bool(getattr(m, "mesh_ok", False)))
        if n_ok < len(models):
            print(f"[mesh_reach] warning: mesh data missing for {len(models) - n_ok}/{len(models)} glyphs; they will be skipped.")
        print(
            "[mesh_reach] enabled: eps_px=",
            float(getattr(args, "mesh_reach_eps_px", 0.5)),
            " pullback=",
            float(getattr(args, "mesh_reach_pullback", 0.6)),
            " max_step_px=",
            float(getattr(args, "mesh_reach_max_step_px", 2.0)),
        )

    # ---- combine multiple extra force hooks into one (sum) ----
    extra_force_post_fn = None
    extra_force_inject = None
    extra_force_remove_L0_like = True
    if (
        (extra_selfcoll_force_post_fn is not None)
        or (extra_intercoll_force_post_fn is not None)
        or (extra_mesh_force_post_fn is not None)
    ):
        # choose a single inject mode for the combined force (prefer intercoll > selfcoll > mesh)
        if extra_intercoll_force_post_fn is not None:
            extra_force_inject = str(getattr(args, "intercoll_force_inject", "R2"))
            extra_force_remove_L0_like = (not bool(getattr(args, "intercoll_force_keep_L0_like", False)))
        elif extra_selfcoll_force_post_fn is not None:
            extra_force_inject = str(getattr(args, "selfcoll_force_inject", "R2"))
            extra_force_remove_L0_like = (not bool(getattr(args, "selfcoll_force_keep_L0_like", False)))
        else:
            extra_force_inject = "R2"
            extra_force_remove_L0_like = True

        w_sc = float(getattr(args, "selfcoll_force_w_post", 1.0)) if extra_selfcoll_force_post_fn is not None else 0.0
        w_ic = float(getattr(args, "intercoll_force_w_post", 1.0)) if extra_intercoll_force_post_fn is not None else 0.0
        w_mr = 1.0 if extra_mesh_force_post_fn is not None else 0.0

        def _combined(models_):
            out = [torch.zeros_like(m_.joint_xy) for m_ in models_]
            if extra_selfcoll_force_post_fn is not None and w_sc != 0.0:
                F = extra_selfcoll_force_post_fn(models_)
                for k in range(len(out)):
                    out[k].add_(F[k].to(device=out[k].device, dtype=out[k].dtype) * w_sc)
            if extra_intercoll_force_post_fn is not None and w_ic != 0.0:
                F = extra_intercoll_force_post_fn(models_)
                for k in range(len(out)):
                    out[k].add_(F[k].to(device=out[k].device, dtype=out[k].dtype) * w_ic)
            if extra_mesh_force_post_fn is not None and w_mr != 0.0:
                F = extra_mesh_force_post_fn(models_)
                for k in range(len(out)):
                    out[k].add_(F[k].to(device=out[k].device, dtype=out[k].dtype) * w_mr)
            return out

        extra_force_post_fn = _combined
 
    if use_vsd_sem:
        pos_embeds, neg_embeds = vsd_helper.get_text_embeds_VA(
            prompt=args.prompt,
            negative_prompt=args.negative_prompt,
        )
        text_embeddings = torch.cat([neg_embeds, pos_embeds], dim=0)

    use_bridges = (not bool(args.no_bridges))
    print(f"[bridges] use_bridges={use_bridges}")

    # --- fixed_norm0 (一次性) ---
    with torch.no_grad():
        per_centers, per_radii, perP, perR, perS = collect_per_char_samples_canvas(
            models,
            W=int(args.W),
            H=int(args.H),
            device=device,
            samples_per_seg=int(args.samples_per_seg),
            rlog_min=float(args.rlog_min),
            rlog_max=float(args.rlog_max),
            do_samples=(str(args.tube_mode).lower() != "capsule"),
        )
        pts0 = [c for c in per_centers if c.numel() > 0]
        if len(pts0) == 0:
            pts0 = [p for p in perP if p.numel() > 0]
        if use_bridges:
            bc0, _ = collect_bridge_samples_canvas(
                models,
                perP=perP,
                perR=perR,
                perS=perS,
                bridge_samples=int(args.bridge_samples),
                tube_mode=str(args.tube_mode),
                radius_boost=float(args.radius_boost),
                device=device,
                use_bridges=True,
            )
            if bc0.numel() > 0:
                pts0.append(bc0)
        pts0 = torch.cat(pts0, dim=0) if pts0 else torch.zeros((0, 2), device=device)
        src_center0, sN0, dst_center0 = compute_canvas_fixed_norm_from_points(
            pts0, W=int(args.W), H=int(args.H), margin=float(args.norm_margin_px)
        )

    fixed_norm = (src_center0, float(sN0), dst_center0)
    print(
        "[fixed_norm] sN0=",
        float(sN0),
        "src_center0=",
        src_center0.detach().cpu().numpy(),
        "dst_center0=",
        dst_center0.detach().cpu().numpy(),
    )
    # extra: print as one line + full tuple style (方便你 grep)
    try:
        _src = src_center0.detach().cpu().numpy()
        _dst = dst_center0.detach().cpu().numpy()
        print(f"[fixed_norm_tuple] src_center={_src}  sN={float(sN0):.6g}  dst_center={_dst}")
    except Exception as _e:
        print(f"[fixed_norm_tuple] (print failed: {_e})")
    # border keep px default
    if int(args.word_close_border_keep_px) < 0:
        args.word_close_border_keep_px = int(args.word_close_radius) + 1

    # --- auto_close (可选) ---
    if bool(args.auto_close):
        r_auto = auto_find_word_close_radius(
            models,
            W=int(args.W),
            H=int(args.H),
            edge_res=int(args.edge_res),
            sem_size=int(args.sem_size),
            device=device,
            fixed_norm=fixed_norm,
            samples_per_seg=int(args.samples_per_seg),
            sigma=float(args.sigma),
            chunk=int(args.chunk),
            bridge_samples=int(args.bridge_samples),
            radius_boost=float(args.radius_boost),
            rlog_min=float(args.rlog_min),
            rlog_max=float(args.rlog_max),
            use_bridges=use_bridges,
            tube_mode=str(args.tube_mode),
            capsule_fill_mode=str(args.capsule_fill_mode),
            char_close_radius=int(args.char_close_radius),
            char_fill_recon_radius=int(args.char_fill_recon_radius),
            edge_fill_recon_radius=int(args.edge_fill_recon_radius),
            seed_sigma=float(args.single_seed_sigma),
            dilate_r=int(args.single_dilate_r),
            power=float(args.single_power),
            eps_target=float(args.auto_close_eps),
            max_r=int(args.auto_close_max_r),
            word_close_border_keep_px=max(1, int(args.auto_close_max_r) + 1),
            use_multi_seed=bool(int(getattr(args, "single_use_multi_seed", 1))),
            detach_center=bool(int(getattr(args, "single_detach_center", 1))),
        )
        args.word_close_radius = int(r_auto)
        args.word_close_border_keep_px = int(args.word_close_radius) + 1
        print(
            f"[auto_close] picked word_close_radius={args.word_close_radius} (eps={args.auto_close_eps}) "
            f" border_keep={args.word_close_border_keep_px}"
        )

    # grad scale base
    pix_grad_scale = (float(s_box_ref) / float(args.W)) * (float(args.edge_res) / float(args.sem_size)) / float(sN0)
    print(f"[grad_scale] s_box_ref={s_box_ref:.6g} W={args.W} pix_grad_scale={pix_grad_scale:.6g}")
    print(
        f"[grad_scale] jointxy *= {args.grad_mul_jointxy}*pix_grad_scale, "
        f"translate *= {args.grad_mul_translate}*pix_grad_scale, "
        f"affine(L0) *= {args.grad_mul_affine}*pix_grad_scale"
    )

    theta_lr_cap = float(args.lr_affine) * float(args.grad_mul_affine) * float(pix_grad_scale)

    if bool(int(getattr(args, "hist_relayout_enable", 0))):
        hist_cfg = WindowedHistGradientRelayoutConfig(
            enable=True,
            window=int(max(1, int(getattr(args, "hist_relayout_window", 200)))),
            reduce=str(getattr(args, "hist_relayout_reduce", "sum")),
            apply_scale=float(getattr(args, "hist_relayout_apply_scale", 1.0)),
            weight_jointxy=float(getattr(args, "hist_relayout_w_jointxy", 1.0)),
            weight_translate=float(getattr(args, "hist_relayout_w_translate", 1.0)),
            weight_l0_affine=float(getattr(args, "hist_relayout_w_l0_affine", 1.0)),
            weight_l1_affine=float(getattr(args, "hist_relayout_w_l1_affine", 1.0)),
            reset_optimizer_state=bool(int(getattr(args, "hist_relayout_reset_optimizer_state", 1))),
            log_jsonl_path=os.path.join(args.out_dir, "hist_relayout_log.jsonl"),
            theta_max_abs=float(theta_max_abs),
            theta_lr=float(theta_lr_cap),
            grad_mul_jointxy=float(args.grad_mul_jointxy),
            grad_mul_translate=float(args.grad_mul_translate),
            grad_mul_affine=float(args.grad_mul_affine),
            lr_joint_xy=float(args.lr_joint_xy),
            lr_translate=float(args.lr_translate),
            lr_affine=float(args.lr_affine),
        )
        hist_relayout = WindowedHistGradientRelayout(hist_cfg)
        hist_relayout.begin_window(models, it_start=0)
        print(
            f"[hist_relayout] enabled window={int(hist_cfg.window)} reduce={str(hist_cfg.reduce)} "
            f"apply_scale={float(hist_cfg.apply_scale):.4f} mode=L0L1L2_on_snapshot radius=follow_affine_only"
        )

    # preview init
    with torch.no_grad():
        a_word, dbg = build_word_alpha_edge_res_fixednorm(
            models,
            W=int(args.W),
            H=int(args.H),
            edge_res=int(args.edge_res),
            device=device,
            fixed_norm=fixed_norm,
            samples_per_seg=int(args.samples_per_seg),
            sigma=float(args.sigma),
            chunk=int(args.chunk),
            bridge_samples=int(args.bridge_samples),
            radius_boost=float(args.radius_boost),
            rlog_min=float(args.rlog_min),
            rlog_max=float(args.rlog_max),
            use_bridges=use_bridges,
            tube_mode=str(args.tube_mode),
            capsule_fill_mode=str(args.capsule_fill_mode),
            char_close_radius=int(args.char_close_radius),
            char_fill_recon_radius=int(args.char_fill_recon_radius),
            word_close_radius=int(args.word_close_radius),
            word_close_border_keep_px=int(args.word_close_border_keep_px),
        )

        a_word = _zoom_alpha_center_11HW(
            a_word,
            float(getattr(args, "post_vsd_zoom", 1.0)),
        )
        a_fill = soft_fill_holes_reconstruct(a_word, recon_radius=int(args.edge_fill_recon_radius))

        if bool(args.outer_edge_only):
            edge_full = outer_edge_from_alpha(a_fill, edge_px=int(args.edge_px))
        else:
            edge_full = edge_band_from_alpha(a_fill, edge_px=int(args.edge_px))
        if float(args.edge_gain) > 0:
            edge_full = torch.sigmoid((edge_full - float(args.edge_thr)) * float(args.edge_gain))

        sem_proxy_fill, _ = _build_sem_proxy_fill_11RR(
            a_fill,
            dbg,
            edge_res=int(args.edge_res),
            args=args,
        )
        sem_alpha, _ = _build_sem_alpha_from_proxy_fill(
            sem_proxy_fill,
            args=args,
            cond_sem_alpha=cond_sem_alpha,
            straight_through=bool(getattr(args, "cond_mask_straight_through", False)),
        )

        sem_rgb = (1.0 - sem_alpha).repeat(1, 3, 1, 1).contiguous()
        sem_rgba = torch.cat(
            [sem_rgb.squeeze(0).permute(1, 2, 0), sem_alpha.squeeze(0).permute(1, 2, 0)], dim=-1
        )
        save_composite_rgba(sem_rgba, os.path.join(blur_dir, "init_sem.png"))

        sem_proxy_rgba = torch.cat(
            [torch.zeros(int(args.edge_res), int(args.edge_res), 3, device=device), sem_proxy_fill[0, 0].unsqueeze(-1)],
            dim=-1,
        ).clamp(0, 1)
        save_composite_rgba(sem_proxy_rgba, os.path.join(debug_dir, "init_sem_proxy_fill.png"))

        ef_rgba = torch.cat(
            [torch.zeros(int(args.edge_res), int(args.edge_res), 3, device=device), edge_full[0, 0].unsqueeze(-1)],
            dim=-1,
        ).clamp(0, 1)
        save_composite_rgba(ef_rgba, os.path.join(debug_dir, "init_edge_full.png"))

        ff_rgba = torch.cat(
            [torch.zeros(int(args.edge_res), int(args.edge_res), 3, device=device), a_fill[0, 0].unsqueeze(-1)],
            dim=-1,
        ).clamp(0, 1)
        save_composite_rgba(ff_rgba, os.path.join(debug_dir, "init_fill_full.png"))

        rgba_both, norm_both = R.render_outline_or_both_word_rgba(
            models,
            W=int(args.W),
            H=int(args.H),
            device=device,
            mode="both",
            spp=1,
            seed=0,
            max_poly_pts=256,
            normalize_word=True,
            margin=float(args.norm_margin_px),
        )
        save_composite_rgba(rgba_both, os.path.join(result_dir, "init_both.png"))

        rgba_both_fixed, norm_both_fixed = R.render_outline_or_both_word_rgba(
            models,
            W=int(args.W),
            H=int(args.H),
            device=device,
            mode="both",
            spp=1,
            seed=0,
            max_poly_pts=256,
            normalize_word=False,
            margin=float(args.norm_margin_px),
            fixed_norm=fixed_norm,
        )
        save_composite_rgba(rgba_both_fixed, os.path.join(result_dir, "init_both_fixed.png"))

        init_proxy = a_fill
        if int(args.edge_res) != int(args.W) or int(args.edge_res) != int(args.H):
            init_proxy = F.interpolate(
                init_proxy,
                size=(int(args.H), int(args.W)),
                mode="bilinear",
                align_corners=False,
            )
        init_proxy_alpha = init_proxy[0, 0].clamp(0.0, 1.0)
        init_proxy_rgba = torch.cat(
            [torch.zeros(int(args.H), int(args.W), 3, device=device), init_proxy_alpha.unsqueeze(-1)],
            dim=-1,
        ).clamp(0.0, 1.0)
        save_composite_rgba(init_proxy_rgba, os.path.join(result_dir, "init_proxy_fill.png"))

        combine_source = str(getattr(args, "combine_source", "capsule_over_proxy"))
        if combine_source == "proxy_fill":
            combine_rgba = _overlay_blur_under_result(
                init_proxy_rgba,
                sem_alpha,
                H=int(args.H),
                W=int(args.W),
                blur_opacity=float(args.combine_blur_opacity),
                blur_gray=float(args.combine_blur_gray),
                blur_outside_only=bool(int(args.combine_blur_outside_only)),
            )
        elif combine_source == "both_fixed":
            combine_rgba = _overlay_blur_under_result(
                rgba_both_fixed,
                sem_alpha,
                H=int(args.H),
                W=int(args.W),
                blur_opacity=float(args.combine_blur_opacity),
                blur_gray=float(args.combine_blur_gray),
                blur_outside_only=bool(int(args.combine_blur_outside_only)),
            )
        else:
            init_capsule_word, _ = build_word_alpha_edge_res_fixednorm(
                models,
                W=int(args.W),
                H=int(args.H),
                edge_res=int(args.edge_res),
                device=device,
                fixed_norm=fixed_norm,
                samples_per_seg=int(args.samples_per_seg),
                sigma=float(args.sigma),
                chunk=int(args.chunk),
                bridge_samples=int(args.bridge_samples),
                radius_boost=float(args.radius_boost),
                rlog_min=float(args.rlog_min),
                rlog_max=float(args.rlog_max),
                use_bridges=use_bridges,
                tube_mode="capsule",
                capsule_fill_mode=str(args.capsule_fill_mode),
                char_close_radius=0,
                char_fill_recon_radius=0,
                word_close_radius=0,
                word_close_border_keep_px=0,
            )
            init_capsule = init_capsule_word
            if int(args.edge_res) != int(args.W) or int(args.edge_res) != int(args.H):
                init_capsule = F.interpolate(
                    init_capsule,
                    size=(int(args.H), int(args.W)),
                    mode="bilinear",
                    align_corners=False,
                )
            init_capsule_alpha = init_capsule[0, 0].clamp(0.0, 1.0)
            init_capsule_rgba = torch.cat(
                [torch.zeros(int(args.H), int(args.W), 3, device=device), init_capsule_alpha.unsqueeze(-1)],
                dim=-1,
            ).clamp(0.0, 1.0)
            combine_rgba = _overlay_blur_under_result(
                init_capsule_rgba,
                a_fill,
                H=int(args.H),
                W=int(args.W),
                blur_opacity=1.0,
                blur_gray=float(args.combine_blur_gray),
                blur_outside_only=False,
            )
        save_composite_rgba(combine_rgba, os.path.join(combine_dir, "init_combine.png"))

        if not bool(getattr(args, "no_init_step0_npz", False)):
            white = torch.ones((int(args.H), int(args.W), 4), device=device, dtype=torch.float32)
            white[..., 3] = 1.0
            skel_rgba = _overlay_skel_on_combine_rgba(
                white,
                models,
                fixed_norm,
                W=int(args.W),
                H=int(args.H),
                point_r=2,
                line_w=1,
            )
            save_composite_rgba(skel_rgba, os.path.join(step2_cache_dir, "skel_0000.png"))

            out_npz_0000 = os.path.join(step2_cache_dir, "pre_topo_last_input_0000.npz")
            export_last_pre_topo_input_npz(
                models=models,
                chars=chars,
                fixed_norm=fixed_norm,
                mask_fill_11RR=a_fill,
                mask_vsd_11RR=a_word,
                mask_topo_target_11RR=None,
                mask_topo_target_source="",
                W=int(args.W),
                H=int(args.H),
                edge_res=int(args.edge_res),
                samples_per_seg=int(args.samples_per_seg),
                rlog_min=float(args.rlog_min),
                rlog_max=float(args.rlog_max),
                it_end=0,
                topo_tag="init_0000",
                out_npz_path=out_npz_0000,
            )
            print(f"[checkpoint_npz] stage=pre_topo path={out_npz_0000}")

        if bool(getattr(args, "stop_after_init_step0_npz", False)):
            print("[init_step0_npz] stop_after_init_step0_npz=1; exiting before optimization loop.")
            return

    # ---- cache init joints_canvas for final L2-range summary ----
    with torch.no_grad():
        init_joints_canvas = [m.joints_canvas(W=int(args.W), H=int(args.H)).detach().clone() for m in models]
    # ------------------------------------------------------------
    # post-processing chain switches (tidy/topo)
    # ------------------------------------------------------------
    _pp = str(getattr(args, "postproc_mode", "tidy_topo"))
    _enable_tidy = _pp in ("tidy", "tidy_topo")
    _enable_topo = _pp in ("topo", "tidy_topo")

    tidy = None
    cfg = None
    tidy_dir = os.path.join(args.out_dir, "tidy")
    topo_root_dir = os.path.join(args.out_dir, "topo")

    def _dump_topo_fail_reason_json(
        *,
        phase: str,
        it_end: int,
        topo_tag: Optional[str],
        cg_dir: str,
        reason: str,
        preword_npz: Optional[str] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        try:
            os.makedirs(cg_dir, exist_ok=True)
            _tag = str(topo_tag) if isinstance(topo_tag, str) and len(str(topo_tag)) > 0 else "unknown"
            _safe_tag = _tag.replace(os.sep, "_")
            out_path = os.path.join(cg_dir, f"topo_fail_reason_{int(it_end):04d}_{_safe_tag}.json")
            payload: Dict[str, Any] = {
                "it_end": int(it_end),
                "topo_tag": _tag,
                "phase": str(phase),
                "reason": str(reason),
                "postproc_mode": str(getattr(args, "postproc_mode", "")),
                "word_bag_mode": str(getattr(args, "word_bag_mode", "")),
                "topo_shape_prior_mode": str(getattr(args, "topo_shape_prior_mode", "")),
                "topo_lockr_spacing_mode": int(getattr(args, "topo_lockr_spacing_mode", 0)),
                "topo_pre_resample_enable": int(getattr(args, "topo_pre_resample_enable", 0)),
                "out_dir": str(args.out_dir),
                "cg_dir": str(cg_dir),
            }
            if isinstance(preword_npz, str):
                payload["preword_npz"] = str(preword_npz)
                payload["preword_npz_exists"] = bool(os.path.exists(preword_npz))
            if isinstance(extra, dict) and len(extra) > 0:
                payload["extra"] = extra
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            print(f"[topo][fail_dump] saved: {out_path}")
        except Exception as _e_fail_dump:
            print(f"[topo][fail_dump] failed: {type(_e_fail_dump).__name__}({_e_fail_dump})")

    # ---------------- Step1 tidy (optional) ----------------
    # joint_xy0_list：建议你在模型刚创建完、训练还没开始时 snapshot
    if _enable_tidy:
        tidy_every = 200
        if _enable_topo:
            _N_tidy = int(getattr(args, "topo_every", 0))
            if _N_tidy > 0:
                tidy_every = _N_tidy
        _tidy_topoguard_enable = bool(int(os.environ.get("TIDY_TOPOLOGY_GUARD_ENABLE", "0")))
        _tidy_topoguard_modes = str(os.environ.get("TIDY_TOPOLOGY_GUARD_MODES", "inter_maskinv,reassign_virtual,proj_tan"))
        _tidy_topoguard_action = str(os.environ.get("TIDY_TOPOLOGY_GUARD_FAIL_ACTION", "rollback"))

        cfg = TidyConfig(
            # cadence: in tidy_topo mode, follow --topo_every
            every=int(tidy_every),
            inter_enable=True,
            # replace old tidy: inter-only disentangle + mask-invariant point-radius polish
            inter_mode="inter_maskinv",
            inter_span=max(1, len(models) - 1),
            inter_topk=64,
            inter_gap_px=0.0,
            inter_eps_px=1e-4,

            # disable proj_tan fit stages; this pass is purely inter-letter cleanup
            proj_outer_loops=0,
            proj_tan_enable=False,
            proj_spread_enable=False,
            reparam_enable=False,
            translate_only_strict=False,

            # avoid global word shrink fallback
            word_fit_enable=False,

            # keep radius numerically stable
            radius_guard_enable=True,
            radius_step_max_mul=1.05,
            lock_theta_to_prepare=False,

            # post-inter micro adjust: point+radius overlap polish, but only mask-invariant points can move
            inter_radius_polish_enable=True,
            inter_radius_polish_sweeps=10,
            inter_radius_polish_near_mul=1.12,
            inter_radius_polish_relax=0.50,
            inter_radius_polish_sweep_cap=0.85,
            inter_radius_mask_invariant_enable=True,
            # align mask-guard close with word close so "close compensation" is actually usable
            inter_radius_mask_close_radius=int(max(1, int(args.word_close_radius))),
            # allow tiny morphology-equivalent pixel drift instead of exact 0px lock
            inter_radius_mask_change_tol=int(max(8, round(0.0008 * float(args.edge_res) * float(args.edge_res)))),
            inter_radius_mask_max_checks=96,
            inter_maskinv_skip_no_overlap=True,
            inter_maskinv_translate_only=False,
            inter_maskinv_hard_enforce=True,
            inter_maskinv_hard_retry_count=1,
            inter_maskinv_hard_retry_rounds=22,

            # raster settings shared with mask-invariance checks
            reassign_mask_res=int(args.edge_res),
            reassign_samples_per_seg=int(args.samples_per_seg),
            reassign_sigma=float(args.sigma),
            reassign_alpha_thr=0.45,
            reassign_zero_radius_eps=1e-4,
            reassign_char_close_radius=int(args.char_close_radius),
            reassign_char_fill_recon_radius=int(args.char_fill_recon_radius),
            reassign_word_close_radius=int(args.word_close_radius),
            reassign_word_close_border_keep_px=int(args.word_close_border_keep_px),
            reassign_word_bag_mode=str(getattr(args, "word_bag_mode", "legacy_close")),
            reassign_word_bag_out_radius=int(getattr(args, "word_bag_out_radius", 0)),
            reassign_word_bag_smooth_sigma=float(getattr(args, "word_bag_smooth_sigma", 1.8)),
            reassign_word_bag_smooth_thr=float(getattr(args, "word_bag_smooth_thr", 0.42)),
            reassign_word_bag_anchor_radius=int(getattr(args, "word_bag_anchor_radius", 1)),
            reassign_word_bag_recon_iters=int(getattr(args, "word_bag_recon_iters", 3)),
            reassign_word_bag_post_close_radius=int(getattr(args, "word_bag_post_close_radius", 1)),
            reassign_word_bag_fill_recon_radius=int(getattr(args, "word_bag_fill_recon_radius", 0)),
            reassign_soft_close_tau=float(getattr(args, "soft_close_tau", 0.04)),
            reassign_hard_close=bool(getattr(args, "hard_close", False)),
            reassign_keep_word_cc=True,
            reassign_keep_char_cc=True,
            reassign_rounds=14,
            reassign_step_px=1.6,
            reassign_max_nodes_per_conflict=6,
            reassign_overlap_area_min_px=4,
            reassign_span=max(1, len(models) - 1),
            # this stage is inter-only; no intra-letter cleanup here
            reassign_self_overlap_enable=False,
            # allow bridge-style local reconnect only when connectivity breaks
            reassign_virtual_enable=True,
            reassign_virtual_bridge_pull_px=1.25,
            reassign_virtual_max_per_char=2,
            reassign_debug_enable=False,
            reassign_debug_dump_rounds=False,

            # export per-letter OCR samples right after tidy
            ocr_export_enable=True,
            ocr_export_require_no_overlap=True,
            ocr_export_dirname="ocr_export_tidy",
            ocr_export_image_res=96,
            ocr_export_pad_px=4,
            ocr_export_invert=False,
            ocr_export_save_png=True,
            ocr_export_save_json=True,
            ocr_export_save_npz=True,
            ocr_export_mask_res=int(args.edge_res),

            # optional topology-preserve guard (step0 reference based)
            topology_guard_enable=bool(_tidy_topoguard_enable),
            topology_guard_apply_modes=str(_tidy_topoguard_modes),
            topology_guard_fail_action=str(_tidy_topoguard_action),

            # overlap solver knobs
            inter_translate_enable=True,
            inter_translate_max_px=18.0,
            inter_translate_apply_cap_px=18.0,
            inter_translate_damping=0.8,
            inter_translate_budget_mul=10.0,
            inter_squash_enable=False,
            inter_scale_fallback_enable=False,
            QP_solver=False,

            # visualization
            viz_dump_outer_steps=False,
        )

        tidy = Step1CloudTidy(
            joint_xy0_list=joint_xy0_list,
            W=int(args.W),
            s_box_ref=s_box_ref,
            fixed_norm=fixed_norm,
            char_labels=chars,
            cfg=cfg,
        )
        tidy.prepare(models)
        os.makedirs(tidy_dir, exist_ok=True)
    else:
        # topo-only may still want a place to dump artifacts
        os.makedirs(topo_root_dir, exist_ok=True)

    if float(getattr(args, "w_keep_shape", 0.0)) > 0.0:
        keep_shape_refs = _build_keep_shape_refs(
            models,
            chars,
            W=int(args.W),
            H=int(args.H),
            rlog_min=float(args.rlog_min),
            rlog_max=float(args.rlog_max),
            use_radius=bool(int(getattr(args, "keep_shape_use_radius", 1))),
            char_targets=keep_shape_char_targets,
            idx_targets=keep_shape_idx_targets,
            eps_px=1e-4,
        )
        if len(keep_shape_refs) <= 0:
            print("[keep_shape] warning: no target glyph selected; disabling keep-shape loss.")
            args.w_keep_shape = 0.0
        else:
            with open(keep_shape_log_txt, "w", encoding="utf-8") as f:
                f.write(
                    "it,gate,used,L_keep_shape,penalty_mean,"
                    "ratio_w_mean,ratio_h_mean,ratio_area_mean,ratio_aspect_mean,"
                    "ratio_w_min,ratio_h_min,ratio_area_min,ratio_aspect_min,ratio_aspect_max\n"
                )
            keep_shape_log_enabled = (int(keep_shape_log_every) > 0)
            print(
                "[keep_shape] enabled: w=",
                float(getattr(args, "w_keep_shape", 0.0)),
                "targets(chars)=",
                sorted(list(keep_shape_char_targets)),
                "targets(idx)=",
                sorted(list(keep_shape_idx_targets)),
                "N_ref=",
                int(len(keep_shape_refs)),
                "use_radius=",
                int(bool(int(getattr(args, "keep_shape_use_radius", 1)))),
                "warmup_iters=",
                int(getattr(args, "keep_shape_warmup_iters", 300)),
                "log_every=",
                int(keep_shape_log_every),
            )

    prev_sem_alpha: Optional[torch.Tensor] = None
    prev_joint_xy_params: Optional[List[torch.Tensor]] = None
    prev_translate_params: Optional[List[torch.Tensor]] = None
    vsd_mask_guard_ref_areas: Optional[List[float]] = None
    vsd_mask_guard_ref_holes: Optional[List[float]] = None

    ok_count = 0
    it_end = 0
    did_final_export = False
    did_last_pre_topo_dump = False
    preword_dumped_it = -1
    # Last resolved topo target snapshot (for checkpoint export even before first topo trigger)
    _mask_topo_target_last: Optional[torch.Tensor] = None
    _mask_topo_target_last_src: str = "uninitialized"
    # main loop
    pbar = tqdm(range(int(args.iters)), ncols=120)
    for it in pbar:
        # snapshot of the RR mask that VSD actually saw this iter (pre-tidy)
        mask_vsd_11RR_snapshot = None
        if it == 0:
            m = models[0]
            print("[named_parameters containing affine-ish keywords]")
            for name, p in m.named_parameters():
                if any(s in name.lower() for s in ["a0","a1","theta","scale","trans","translate","affine","rot","log"]):
                    print(f"  {name:30s} shape={tuple(p.shape)} req_grad={p.requires_grad}")


        it_end = int(it + 1)

        optimizer.zero_grad(set_to_none=True)

        a_word, dbg = build_word_alpha_edge_res_fixednorm(
            models,
            W=int(args.W),
            H=int(args.H),
            edge_res=int(args.edge_res),
            device=device,
            fixed_norm=fixed_norm,
            samples_per_seg=int(args.samples_per_seg),
            sigma=float(args.sigma),
            chunk=int(args.chunk),
            bridge_samples=int(args.bridge_samples),
            radius_boost=float(args.radius_boost),
            rlog_min=float(args.rlog_min),
            rlog_max=float(args.rlog_max),
            use_bridges=use_bridges,
            tube_mode=str(args.tube_mode),
            capsule_fill_mode=str(args.capsule_fill_mode),
            char_close_radius=int(args.char_close_radius),
            char_fill_recon_radius=int(args.char_fill_recon_radius),
            word_close_radius=int(args.word_close_radius),
            word_close_border_keep_px=int(args.word_close_border_keep_px),
        )

        a_word = _zoom_alpha_center_11HW(
            a_word,
            float(getattr(args, "post_vsd_zoom", 1.0)),
        )
        a_fill = soft_fill_holes_reconstruct(a_word, recon_radius=int(args.edge_fill_recon_radius))
        if bool(args.outer_edge_only):
            edge_full = outer_edge_from_alpha(a_fill, edge_px=int(args.edge_px))
        else:
            edge_full = edge_band_from_alpha(a_fill, edge_px=int(args.edge_px))
        if float(args.edge_gain) > 0:
            edge_full = torch.sigmoid((edge_full - float(args.edge_thr)) * float(args.edge_gain))

        sem_proxy_fill, _ = _build_sem_proxy_fill_11RR(
            a_fill,
            dbg,
            edge_res=int(args.edge_res),
            args=args,
        )
        # IMPORTANT: this is the full-res mask used to build sem_alpha -> vsd_loss (pre-tidy).
        # Keep a detached snapshot so later tidy/topo won't affect what we dump.
        mask_vsd_11RR_snapshot = _apply_sem_condition(
            sem_proxy_fill,
            cond_mask_edge_alpha,
            mode=str(getattr(args, "cond_mask_mode", "replace")),
            blend=float(getattr(args, "cond_mask_blend", 1.0)),
            straight_through=False,
        ).detach()
        sem_alpha, _ = _build_sem_alpha_from_proxy_fill(
            sem_proxy_fill,
            args=args,
            cond_sem_alpha=cond_sem_alpha,
            straight_through=bool(getattr(args, "cond_mask_straight_through", False)),
        )

        sem_rgb = (1.0 - sem_alpha).repeat(1, 3, 1, 1).contiguous()

        img_delta = 0.0
        if prev_sem_alpha is not None:
            img_delta = float((sem_alpha - prev_sem_alpha).abs().mean().detach().cpu().item())
        prev_sem_alpha = sem_alpha.detach()

        d_joint_xy = 0.0
        d_translate = 0.0
        vsd_proj_corr_px = 0.0
        vsd_proj_edges = 0.0
        vsd_proj_anti = 0.0
        with torch.no_grad():
            if joint_xy_params:
                if prev_joint_xy_params is None:
                    prev_joint_xy_params = [p.detach().clone() for p in joint_xy_params]
                else:
                    s = 0.0
                    n = 0
                    for p, p_prev in zip(joint_xy_params, prev_joint_xy_params):
                        dp = (p.detach() - p_prev).abs()
                        s += float(dp.sum().item())
                        n += int(dp.numel())
                        p_prev.copy_(p.detach())
                    d_joint_xy = (s / max(1, n))

            if translate_params:
                if prev_translate_params is None:
                    prev_translate_params = [p.detach().clone() for p in translate_params]
                else:
                    s = 0.0
                    n = 0
                    for p, p_prev in zip(translate_params, prev_translate_params):
                        dp = (p.detach() - p_prev).abs()
                        s += float(dp.sum().item())
                        n += int(dp.numel())
                        p_prev.copy_(p.detach())
                    d_translate = (s / max(1, n))

        # VSD
        if use_vsd_sem:
            L_sem, _ = vsd_helper.vsd_loss(
                latents=sem_rgb,
                prompt_embeddings=text_embeddings,
                guidance_scale=float(args.guidance_scale),
                grad_scale=1.0,
                generator=g_vsd,
            )
        else:
            L_sem = torch.zeros((), device=device)

        # radius prior：只有在 joint_r_log 训练(未冻结)时才会产生梯度
        if float(args.w_r_prior) > 0:
            L_r_prior = torch.zeros((), device=device)
            for m in models:
                if hasattr(m, "joint_r_log") and isinstance(m.joint_r_log, torch.Tensor) and m.joint_r_log.requires_grad:
                    L_r_prior = L_r_prior + (m.joint_r_log ** 2).mean()
        else:
            L_r_prior = torch.zeros((), device=device)

        # single-object
        L_single_conn = torch.zeros((), device=device)
        L_single_core = torch.zeros((), device=device)
        conn_map = None
        conn_core_map = None
        sem_alpha_core = None
        use_single_conn = float(args.w_single) > 0
        use_single_core = float(getattr(args, "w_single_core", 0.0)) > 0 and int(getattr(args, "single_core_erode_r", 0)) > 0
        if use_single_conn or use_single_core:
            single_seed_override = None
            if bool(int(getattr(args, "single_use_multi_seed", 1))):
                single_seed_override = _build_multi_seed_from_letters(
                    dbg.get("a_letters_list", None) if isinstance(dbg, dict) else None,
                    out_h=int(sem_alpha.shape[-2]),
                    out_w=int(sem_alpha.shape[-1]),
                    seed_sigma=float(args.single_seed_sigma),
                    power=float(args.single_power),
                )
            if use_single_conn:
                L_single_conn, conn_map = soft_connected_component_loss(
                    sem_alpha,
                    seed_sigma=float(args.single_seed_sigma),
                    dilate_radius=int(args.single_dilate_r),
                    iters=0,
                    power=float(args.single_power),
                    seed_override=single_seed_override,
                    detach_center=bool(int(getattr(args, "single_detach_center", 1))),
                )
            if use_single_core:
                sem_alpha_core = _soft_erode_11HW(sem_alpha, int(getattr(args, "single_core_erode_r", 0)))
                L_single_core, conn_core_map = soft_connected_component_loss(
                    sem_alpha_core,
                    seed_sigma=float(args.single_seed_sigma),
                    dilate_radius=int(args.single_dilate_r),
                    iters=0,
                    power=float(args.single_power),
                    seed_override=single_seed_override,
                    detach_center=bool(int(getattr(args, "single_detach_center", 1))),
                )
            L_single = L_single_conn + L_single_core
        else:
            L_single = torch.zeros((), device=device)

        if float(getattr(args, "w_overlap", 0.0)) > 0.0:
            _letters_overlap = dbg.get("a_letters_list", None) if isinstance(dbg, dict) else None
            if isinstance(_letters_overlap, list) and len(_letters_overlap) > 1:
                L_overlap = _letters_overlap_mass_soft(_letters_overlap)
            else:
                L_overlap = torch.zeros((), device=device)
        else:
            L_overlap = torch.zeros((), device=device)

        if float(getattr(args, "w_skel_point", 0.0)) > 0.0:
            L_skel_point = _skel_point_alignment_loss(
                models,
                skel_point_ref_joint_xy,
                skel_point_ref_weights,
            )
        else:
            L_skel_point = torch.zeros((), device=device)

        keep_shape_stats = _keep_shape_empty_stats()
        if float(getattr(args, "w_keep_shape", 0.0)) > 0.0 and len(keep_shape_refs) > 0:
            L_keep_shape, keep_shape_stats = _keep_shape_soft_loss(
                models,
                keep_shape_refs,
                W=int(args.W),
                H=int(args.H),
                rlog_min=float(args.rlog_min),
                rlog_max=float(args.rlog_max),
                use_radius=bool(int(getattr(args, "keep_shape_use_radius", 1))),
                w_min_ratio=float(getattr(args, "keep_shape_w_min_ratio", 0.68)),
                h_min_ratio=float(getattr(args, "keep_shape_h_min_ratio", 0.68)),
                area_min_ratio=float(getattr(args, "keep_shape_area_min_ratio", 0.52)),
                aspect_min_ratio=float(getattr(args, "keep_shape_aspect_min_ratio", 0.60)),
                aspect_max_ratio=float(getattr(args, "keep_shape_aspect_max_ratio", 1.70)),
                eps_px=1e-4,
            )
            _warm = int(getattr(args, "keep_shape_warmup_iters", 300))
            if _warm > 0:
                keep_shape_gate = min(1.0, float(it_end) / float(max(1, _warm)))
            else:
                keep_shape_gate = 1.0
        else:
            L_keep_shape = torch.zeros((), device=device)
            keep_shape_gate = 0.0

        Lw_sem = float(args.w_sem) * L_sem
        Lw_r_prior = float(args.w_r_prior) * L_r_prior
        Lw_single_conn = float(args.w_single) * L_single_conn
        Lw_single_core = float(getattr(args, "w_single_core", 0.0)) * L_single_core
        Lw_overlap = float(getattr(args, "w_overlap", 0.0)) * L_overlap
        Lw_skel_point = float(getattr(args, "w_skel_point", 0.0)) * L_skel_point
        Lw_keep_shape = float(getattr(args, "w_keep_shape", 0.0)) * float(keep_shape_gate) * L_keep_shape
        Lw_single_total = Lw_single_conn + Lw_single_core

        loss = (
            Lw_sem
            + Lw_r_prior
            + Lw_single_conn
            + Lw_single_core
            + Lw_overlap
            + Lw_skel_point
            + Lw_keep_shape
        )
        loss.backward()

        if hist_relayout is not None:
            hist_relayout.collect_pre_override_gpost(models)

        # ---------------- Step1: L0/L1/L2 (+radius residual) propagation ----------------
        l0l1l2_logs: List[dict] = []
        if bool(args.use_l0l1l2):
            if bool(direct_rawG):
                # DIRECT_RAW_G: keep raw joint_xy gradients from loss.backward(),
                # and zero out all non-joint channels (translate/affine/radius).
                with torch.no_grad():
                    for p in translate_params:
                        if p.grad is not None:
                            p.grad.zero_()
                    for p in affine_params:
                        if p.grad is not None:
                            p.grad.zero_()
                    for p in radius_params:
                        if p.grad is not None:
                            p.grad.zero_()

                for m in models:
                    g = m.joint_xy.grad if (hasattr(m, "joint_xy") and isinstance(m.joint_xy, torch.Tensor)) else None
                    nG = float(torch.linalg.norm(g.detach()).item()) if isinstance(g, torch.Tensor) else 0.0
                    Nj = int(m.joint_xy.shape[0]) if (hasattr(m, "joint_xy") and isinstance(m.joint_xy, torch.Tensor)) else -1
                    l0l1l2_logs.append({
                        "Nj": int(Nj),
                        "norm_G": float(nG),
                        "norm_L0": 0.0,
                        "norm_L1": 0.0,
                        "norm_L2": float(nG),
                        "norm_res": 0.0,
                        "norm_r_res": 0.0,
                        "ratio_L0": 0.0,
                        "ratio_L1": 0.0,
                        "ratio_L2": 1.0 if nG > 0.0 else 0.0,
                        "ratio_res": 0.0,
                        "mode": "direct_rawG",
                    })
            else:
                l0l1l2_logs = override_grads_L0L1L2(
                    models,
                    lam_smooth=float(args.l2_lam),
                ridge=float(args.l2_ridge),
                edges_mode=str(args.l2_edges_mode),
                solve_cpu=True,
                canvas_W=int(args.W),
                canvas_H=int(args.H),

                apply_L0=(not bool(pure_l2_inject)),
                apply_L1=bool(train_L1),
                enable_L1_proj=bool(train_L1),
                apply_L2=True,
                global_L0=(not bool(pure_l2_inject)),
                global_L0_mode="trans",
                global_L1=False,
                use_residual=(bool(args.l2_use_residual) and (not bool(pure_l2_only))),
                residual_weight=(float(args.l2_res_w) if (not bool(pure_l2_only)) else 0.0),

                # L1 controls
                l1_gain=float(args.l2_l1_gain),
                clamp_a1=float(args.l2_l1_clamp),

                # radius residual (treat as another 'res' channel)
                use_radius=(bool(train_radius) and (not bool(pure_l2_only))),
                radius_mode=str(args.l2_r_mode),
                lam_r_smooth=float(args.l2_r_lam),
                radius_res_weight=float(args.l2_r_res_w),
                radius_smooth_weight=float(args.l2_r_smooth_w),
                clamp_dr=float(args.l2_r_clamp),
                radius_remove_mean=(not bool(args.l2_r_keep_mean)),
                radius_attr_candidates=("joint_r_log",),

                theta_max_abs=float(theta_max_abs),
                theta_lr=float(theta_lr_cap),
                # boundary_gate_enable=True, boundary_gate_mode="topk", boundary_gate_topk_frac=0.3,
                # NEW
                weld_strength=float(args.l2_weld_strength),

                # NEW: inject combined external forces (self-coll + inter-letter coll) into L0/L1/L2 (post-space)
                extra_force_post_fn=extra_force_post_fn,
                extra_force_post_weight=1.0 if extra_force_post_fn is not None else 0.0,
                extra_force_post_inject=str(extra_force_inject) if extra_force_inject is not None else "R2",
                extra_force_post_remove_L0_like=bool(extra_force_remove_L0_like),

                # NEW: geometric hard projection at R2 stage (inside decomposition, before L2 smoothing)
                vsd_constraint_proj_enable=bool(
                    vsd_constraint_proj_enable
                    and bool(use_vsd_sem)
                    and (int(it_end) % int(vsd_constraint_proj_every) == 0)
                ),
                vsd_constraint_proj_source_topk=int(vsd_constraint_proj_source_topk),
                vsd_constraint_proj_source_min_disp_px=float(vsd_constraint_proj_source_min_disp_px),
                vsd_constraint_proj_smooth_lam=float(getattr(args, "vsd_constraint_proj_smooth_lam", 0.15)),
                vsd_constraint_proj_smooth_iters=int(getattr(args, "vsd_constraint_proj_smooth_iters", 1)),
                vsd_constraint_proj_no_inward_tau_px=float(getattr(args, "vsd_constraint_proj_no_inward_tau_px", 0.0)),
                vsd_constraint_proj_capacity_px=float(getattr(args, "vsd_constraint_proj_capacity_px", 1.5)),
                vsd_constraint_proj_min_edge_ratio=float(getattr(args, "vsd_constraint_proj_min_edge_ratio", 0.80)),
                vsd_constraint_proj_edge_guard_iters=int(getattr(args, "vsd_constraint_proj_edge_guard_iters", 1)),
                vsd_constraint_proj_preserve_mean=bool(int(getattr(args, "vsd_constraint_proj_preserve_mean", 1))),
                vsd_constraint_proj_restore_enable=bool(getattr(args, "vsd_constraint_proj_restore_enable", False)),
                vsd_constraint_proj_restore_w=float(getattr(args, "vsd_constraint_proj_restore_w", 0.08)),
                vsd_constraint_proj_restore_start_px=float(getattr(args, "vsd_constraint_proj_restore_start_px", 2.0)),
                vsd_constraint_proj_restore_band_px=float(getattr(args, "vsd_constraint_proj_restore_band_px", 4.0)),
                vsd_constraint_proj_restore_max_step_px=float(getattr(args, "vsd_constraint_proj_restore_max_step_px", 0.25)),
                vsd_constraint_proj_restore_max_frac=float(getattr(args, "vsd_constraint_proj_restore_max_frac", 0.35)),
                vsd_constraint_proj_hole_enable=bool(getattr(args, "vsd_constraint_proj_hole_enable", False)),
                vsd_constraint_proj_hole_area_ratio=float(getattr(args, "vsd_constraint_proj_hole_area_ratio", 0.60)),
                vsd_constraint_proj_hole_h_ratio=float(getattr(args, "vsd_constraint_proj_hole_h_ratio", 0.55)),
                vsd_constraint_proj_hole_w_ratio=float(getattr(args, "vsd_constraint_proj_hole_w_ratio", 0.55)),
                vsd_constraint_proj_hole_area_w=float(getattr(args, "vsd_constraint_proj_hole_area_w", 0.50)),
                vsd_constraint_proj_hole_h_w=float(getattr(args, "vsd_constraint_proj_hole_h_w", 0.35)),
                vsd_constraint_proj_hole_w_w=float(getattr(args, "vsd_constraint_proj_hole_w_w", 0.35)),
                vsd_constraint_proj_hole_max_pt_step_px=float(getattr(args, "vsd_constraint_proj_hole_max_pt_step_px", 0.40)),
                vsd_constraint_proj_hole_joint_max_step_px=float(getattr(args, "vsd_constraint_proj_hole_joint_max_step_px", 0.35)),
                vsd_constraint_proj_hole_joint_max_frac_raw=float(getattr(args, "vsd_constraint_proj_hole_joint_max_frac_raw", 0.35)),
                vsd_constraint_proj_hole_joint_min_step_px=float(getattr(args, "vsd_constraint_proj_hole_joint_min_step_px", 0.0)),
                vsd_constraint_proj_hole_joint_frac_raw_floor_px=float(getattr(args, "vsd_constraint_proj_hole_joint_frac_raw_floor_px", 0.0)),
            )

        # aggregate grad decomposition (for plotting / debugging)
        g_norm_L0 = 0.0
        g_norm_L1 = 0.0
        g_norm_L2 = 0.0
        g_norm_res = 0.0
        g_norm_r_res = 0.0
        g_ratio_L0 = 0.0
        g_ratio_L1 = 0.0
        g_ratio_L2 = 0.0
        g_ratio_res = 0.0
        sq_L0 = 0.0
        sq_L1 = 0.0
        sq_L2 = 0.0
        sq_res = 0.0
        sq_r_res = 0.0
        if isinstance(l0l1l2_logs, list) and len(l0l1l2_logs) > 0:
            for x in l0l1l2_logs:
                sq_L0 += float(x.get("norm_L0", 0.0)) ** 2
                sq_L1 += float(x.get("norm_L1", 0.0)) ** 2
                sq_L2 += float(x.get("norm_L2", 0.0)) ** 2
                sq_res += float(x.get("norm_res", 0.0)) ** 2
                rdbg = x.get("radius", None)
                if isinstance(rdbg, dict):
                    sq_r_res += float(rdbg.get("norm_r_res", 0.0)) ** 2
            g_norm_L0 = math.sqrt(sq_L0)
            g_norm_L1 = math.sqrt(sq_L1)
            g_norm_L2 = math.sqrt(sq_L2)
            g_norm_res = math.sqrt(sq_res)
            g_norm_r_res = math.sqrt(sq_r_res)
            sq_tot = float(sq_L0 + sq_L1 + sq_L2 + sq_res)
            if sq_tot > 1e-12:
                g_ratio_L0 = float(sq_L0 / sq_tot)
                g_ratio_L1 = float(sq_L1 / sq_tot)
                g_ratio_L2 = float(sq_L2 / sq_tot)
                g_ratio_res = float(sq_res / sq_tot)

        # detailed attribution logs (summary + per-glyph)
        if bool(getattr(args, "use_l0l1l2", False)) and int(l0l1l2_log_every) != 0:
            _N_ll = max(1, int(abs(l0l1l2_log_every)))
            if (int(it_end) == 1) or (int(it_end) % _N_ll == 0):
                sq_G = 0.0
                for _x in l0l1l2_logs:
                    sq_G += float(_x.get("norm_G", 0.0)) ** 2
                g_norm_G = math.sqrt(sq_G)
                with open(l0l1l2_summary_log_txt, "a", encoding="utf-8") as f:
                    f.write(
                        f"{int(it_end)},{int(len(l0l1l2_logs))},"
                        f"{float(g_norm_G):.6f},{float(g_norm_L0):.6f},{float(g_norm_L1):.6f},"
                        f"{float(g_norm_L2):.6f},{float(g_norm_res):.6f},{float(g_norm_r_res):.6f},"
                        f"{float(g_ratio_L0):.6f},{float(g_ratio_L1):.6f},{float(g_ratio_L2):.6f},{float(g_ratio_res):.6f},"
                        f"{float(d_joint_xy):.6f},{float(d_translate):.6f},{float(img_delta):.6f}\n"
                    )

                def _v_at(v, idx=0, default=0.0):
                    try:
                        if isinstance(v, torch.Tensor):
                            vv = v.detach().view(-1)
                            if int(vv.numel()) > int(idx):
                                return float(vv[int(idx)].item())
                            return float(default)
                        if isinstance(v, (list, tuple)):
                            if int(len(v)) > int(idx):
                                return float(v[int(idx)])
                            return float(default)
                        return float(v)
                    except Exception:
                        return float(default)

                with open(l0l1l2_glyph_log_txt, "a", encoding="utf-8") as f:
                    for x in l0l1l2_logs:
                        gi = int(x.get("i", -1))
                        ch = str(chars[gi]) if (gi >= 0 and gi < len(chars)) else "?"
                        nG = float(x.get("norm_G", 0.0))
                        n0 = float(x.get("norm_L0", 0.0))
                        n1 = float(x.get("norm_L1", 0.0))
                        n2 = float(x.get("norm_L2", 0.0))
                        nr = float(x.get("norm_res", 0.0))
                        sqg = n0 * n0 + n1 * n1 + n2 * n2 + nr * nr
                        if sqg > 1e-12:
                            r0 = (n0 * n0) / sqg
                            r1 = (n1 * n1) / sqg
                            r2 = (n2 * n2) / sqg
                            rr = (nr * nr) / sqg
                        else:
                            r0 = r1 = r2 = rr = 0.0
                        a0 = x.get("a0", None)
                        a1 = x.get("a1", None)
                        tcap = x.get("theta_cap", {}) if isinstance(x.get("theta_cap", {}), dict) else {}
                        a0_theta_deg = _v_at(a0, 3, 0.0) * (180.0 / math.pi)
                        th_cur_deg = float(tcap.get("theta_cur", 0.0)) * (180.0 / math.pi)
                        th_next_deg = float(tcap.get("theta_next", 0.0)) * (180.0 / math.pi)
                        th_clipped = 1 if bool(tcap.get("clipped", False)) else 0
                        f.write(
                            f"{int(it_end)},{gi},{ch},{int(x.get('Nj', 0))},"
                            f"{nG:.6f},{n0:.6f},{n1:.6f},{n2:.6f},{nr:.6f},"
                            f"{r0:.6f},{r1:.6f},{r2:.6f},{rr:.6f},"
                            f"{_v_at(a0, 0, 0.0):.6f},{_v_at(a0, 1, 0.0):.6f},{_v_at(a0, 2, 0.0):.6f},{a0_theta_deg:.6f},"
                            f"{_v_at(a1, 0, 0.0):.6f},{_v_at(a1, 1, 0.0):.6f},"
                            f"{th_cur_deg:.6f},{th_next_deg:.6f},{th_clipped},"
                            f"{int(x.get('edges_base', 0))},{int(x.get('edges_aug', 0))}\n"
                        )

        # aggregate in-decomposition geometric projection stats (R2 stage)
        vsd_proj_glyphs = 0.0
        vsd_proj_nodes = 0.0
        vsd_proj_sources = 0.0
        vsd_proj_edge_fix = 0.0
        vsd_proj_mean_shift = 0.0
        vsd_proj_raw_px = 0.0
        vsd_proj_proj_px = 0.0
        vsd_proj_restore_norm = 0.0
        vsd_proj_restore_gate = 0.0
        vsd_proj_hole_loops_total = 0.0
        vsd_proj_hole_loops_closed = 0.0
        vsd_proj_hole_loops_active = 0.0
        vsd_proj_hole_corr_norm = 0.0
        vsd_proj_hole_raw_norm = 0.0
        vsd_proj_hole_cap_mean = 0.0
        vsd_proj_hole_cap_floor_hits = 0.0
        vsd_proj_hole_cap_floor_hit_ratio = 0.0
        if isinstance(l0l1l2_logs, list) and len(l0l1l2_logs) > 0:
            for x in l0l1l2_logs:
                gp = x.get("geom_proj", None) if isinstance(x, dict) else None
                if not isinstance(gp, dict):
                    continue
                if not bool(gp.get("applied", False)):
                    continue
                vsd_proj_glyphs += 1.0
                vsd_proj_nodes += float(gp.get("nodes", 0.0))
                vsd_proj_edges += float(gp.get("n_edges", 0.0))
                vsd_proj_sources += float(gp.get("source_nodes", 0.0))
                vsd_proj_anti += float(gp.get("anti_fix_count", 0.0))
                vsd_proj_edge_fix += float(gp.get("edge_fix_count", 0.0))
                vsd_proj_corr_px += float(gp.get("corr_norm_mean_px", 0.0))
                vsd_proj_mean_shift += float(gp.get("mean_shift_norm", 0.0))
                vsd_proj_raw_px += float(gp.get("raw_norm_mean_px", 0.0))
                vsd_proj_proj_px += float(gp.get("proj_norm_mean_px", 0.0))
                vsd_proj_restore_norm += float(gp.get("restore_norm_mean_px", 0.0))
                vsd_proj_restore_gate += float(gp.get("restore_gate_mean", 0.0))
                vsd_proj_hole_loops_total += float(gp.get("hole_loops_total", 0.0))
                vsd_proj_hole_loops_closed += float(gp.get("hole_loops_closed", 0.0))
                vsd_proj_hole_loops_active += float(gp.get("hole_loops_active", 0.0))
                vsd_proj_hole_corr_norm += float(gp.get("hole_corr_norm_mean_px", 0.0))
                vsd_proj_hole_raw_norm += float(gp.get("hole_raw_norm_mean_px", 0.0))
                vsd_proj_hole_cap_mean += float(gp.get("hole_cap_mean_px", 0.0))
                vsd_proj_hole_cap_floor_hits += float(gp.get("hole_cap_floor_hits", 0.0))
                vsd_proj_hole_cap_floor_hit_ratio += float(gp.get("hole_cap_floor_hit_ratio", 0.0))
            if vsd_proj_glyphs > 0.0:
                g_inv = 1.0 / float(vsd_proj_glyphs)
                vsd_proj_corr_px *= g_inv
                vsd_proj_edges *= g_inv
                vsd_proj_anti *= g_inv
                vsd_proj_sources *= g_inv
                vsd_proj_edge_fix *= g_inv
                vsd_proj_mean_shift *= g_inv
                vsd_proj_raw_px *= g_inv
                vsd_proj_proj_px *= g_inv
                vsd_proj_restore_norm *= g_inv
                vsd_proj_restore_gate *= g_inv
                vsd_proj_hole_loops_total *= g_inv
                vsd_proj_hole_loops_closed *= g_inv
                vsd_proj_hole_loops_active *= g_inv
                vsd_proj_hole_corr_norm *= g_inv
                vsd_proj_hole_raw_norm *= g_inv
                vsd_proj_hole_cap_mean *= g_inv
                vsd_proj_hole_cap_floor_hits *= g_inv
                vsd_proj_hole_cap_floor_hit_ratio *= g_inv
                vsd_constraint_proj_runs += 1
                with open(vsd_constraint_proj_log_txt, "a", encoding="utf-8") as f:
                    f.write(
                        f"{int(it_end)},{float(vsd_proj_glyphs):.0f},{float(vsd_proj_nodes):.0f},"
                        f"{float(vsd_proj_edges):.0f},{float(vsd_proj_sources):.0f},"
                        f"{float(vsd_proj_anti):.0f},{float(vsd_proj_edge_fix):.0f},"
                        f"{float(vsd_proj_raw_px):.6f},{float(vsd_proj_proj_px):.6f},{float(vsd_proj_corr_px):.6f},"
                        f"{float(vsd_proj_mean_shift):.6f},{float(vsd_proj_restore_norm):.6f},"
                        f"{float(vsd_proj_restore_gate):.6f},{float(vsd_proj_hole_loops_total):.6f},"
                        f"{float(vsd_proj_hole_loops_closed):.6f},{float(vsd_proj_hole_loops_active):.6f},"
                        f"{float(vsd_proj_hole_corr_norm):.6f},{float(vsd_proj_hole_raw_norm):.6f},"
                        f"{float(vsd_proj_hole_cap_mean):.6f},{float(vsd_proj_hole_cap_floor_hits):.6f},"
                        f"{float(vsd_proj_hole_cap_floor_hit_ratio):.6f}\n"
                    )
                if int(vsd_constraint_proj_log_every) > 0 and (
                    (int(vsd_constraint_proj_runs) % int(vsd_constraint_proj_log_every) == 0)
                    or (int(it_end) == 1)
                ):
                    print(
                        f"[vsd_proj][it={int(it_end)}] raw={float(vsd_proj_raw_px):.4f}px "
                        f"proj={float(vsd_proj_proj_px):.4f}px corr={float(vsd_proj_corr_px):.4f}px "
                        f"restore={float(vsd_proj_restore_norm):.4f}px gate={float(vsd_proj_restore_gate):.3f} "
                        f"hole_act={float(vsd_proj_hole_loops_active):.2f} hole_corr={float(vsd_proj_hole_corr_norm):.4f}px "
                        f"hole_cap={float(vsd_proj_hole_cap_mean):.4f}px floor_hit={float(vsd_proj_hole_cap_floor_hit_ratio):.3f} "
                        f"edges={float(vsd_proj_edges):.1f} anti_fix={float(vsd_proj_anti):.1f} "
                        f"edge_fix={float(vsd_proj_edge_fix):.1f} src={float(vsd_proj_sources):.1f}"
                    )

        # force same translate grad mean (your original logic)
        with torch.no_grad():
            g_list = []
            for m in models:
                if hasattr(m, "translate") and (m.translate is not None) and (m.translate.grad is not None):
                    g_list.append(m.translate.grad.detach().clone().view(1, 2))
            if len(g_list) > 0:
                g_mean = torch.cat(g_list, dim=0).mean(dim=0, keepdim=True)
                for m in models:
                    if hasattr(m, "translate") and (m.translate is not None) and (m.translate.grad is not None):
                        m.translate.grad[:] = g_mean

        # grad scaling
        g_joint = float(args.grad_mul_jointxy) * float(pix_grad_scale)
        g_trans = float(args.grad_mul_translate) * float(pix_grad_scale)
        g_affine = float(args.grad_mul_affine) * float(pix_grad_scale)
        g_radius = float(args.grad_mul_radius) * float(pix_grad_scale)

        _mul_param_grads(joint_xy_params, g_joint)
        _mul_param_grads(translate_params, g_trans)
        _mul_param_grads(affine_params, g_affine)
        _mul_param_grads(radius_params, g_radius)

        # clip
        if joint_xy_params:
            torch.nn.utils.clip_grad_norm_(joint_xy_params, max_norm=float(args.clip_joint_xy))
        if translate_params:
            torch.nn.utils.clip_grad_norm_(translate_params, max_norm=float(args.clip_translate))
        if affine_params:
            torch.nn.utils.clip_grad_norm_(affine_params, max_norm=float(args.clip_affine))
        if radius_params:
            torch.nn.utils.clip_grad_norm_(radius_params, max_norm=float(args.clip_radius))
        hist_relayout_info: Dict[str, Any] = {"applied": False}
        if hist_relayout is not None:
            if hist_relayout.should_apply(it_end=int(it_end)):
                hist_relayout_info = hist_relayout.apply_to_snapshot(
                    models,
                    optimizer,
                    it_end=int(it_end),
                    pix_grad_scale=float(pix_grad_scale),
                )
                if bool(hist_relayout_info.get("applied", False)):
                    print(
                        f"[hist_relayout] it={int(it_end)} window=({int(hist_relayout_info.get('window_start_it', 0))},"
                        f"{int(it_end)}] steps={int(hist_relayout_info.get('window_steps', 0))} "
                        f"d_joint={float(hist_relayout_info.get('delta_joint_xy_norm', 0.0)):.4f} "
                        f"d_translate={float(hist_relayout_info.get('delta_translate_norm', 0.0)):.4f} "
                        f"d_affine={float(hist_relayout_info.get('delta_affine_norm', 0.0)):.4f} "
                        f"d_radius_follow_affine={float(hist_relayout_info.get('delta_radius_follow_affine_norm', 0.0)):.4f}"
                    )
        if not bool(hist_relayout_info.get("applied", False)):
            optimizer.step()
        # In radius-lock mode (CLI: rlog_min=rlog_max=0), topo writes back absolute rlog values.
        # Do NOT clamp them here; only keep a very wide numeric guard against NaN/Inf.
        if bool(getattr(args, "_radius_lock_flag", False)):
            sanitize_joint_rlog(models, log_min=-1e9, log_max=1e9)
        else:
            sanitize_joint_rlog(models, log_min=float(args.rlog_min), log_max=float(args.rlog_max))

        # theta hard clamp
        if theta_max_abs > 0.0:
            with torch.no_grad():
                for m in models:
                    if hasattr(m, "theta") and isinstance(m.theta, torch.Tensor):
                        m.theta.data.clamp_(-float(theta_max_abs), float(theta_max_abs))

        # OCR-L2 snapshots (offline OCR data): export current selected-letter masks + L2 params.
        # Triggered before non-gradient post steps (self-coll/tidy), so the snapshot matches optimizer step state.
        if bool(getattr(args, "ocr_l2_snapshot_enable", False)):
            _snap_every = int(max(1, int(getattr(args, "ocr_l2_every", 100))))
            if (int(it_end) % _snap_every) == 0:
                try:
                    with torch.no_grad():
                        if str(ocr_l2_render_mode) == "outline_both":
                            a_letters_snap = build_letters_alpha_outline_inline_fixednorm(
                                models,
                                W=int(args.W),
                                H=int(args.H),
                                edge_res=int(args.edge_res),
                                device=device,
                                fixed_norm=fixed_norm,
                                rlog_min=float(args.rlog_min),
                                rlog_max=float(args.rlog_max),
                                max_poly_pts=int(ocr_l2_max_poly_pts),
                                spp=int(ocr_l2_spp),
                                seed=int(getattr(args, "seed", 0)),
                                even_odd=bool(ocr_l2_even_odd),
                                post_close_radius=int(ocr_l2_close_radius),
                                post_fill_recon_radius=int(ocr_l2_fill_recon_radius),
                            )
                        else:
                            _snap_close = int(ocr_l2_close_radius)
                            _snap_fill = int(ocr_l2_fill_recon_radius)
                            if str(ocr_l2_render_mode) == "tube_raw":
                                _snap_close = 0
                                _snap_fill = 0
                            a_letters_snap = build_letters_alpha_edge_res_fixednorm(
                                models,
                                W=int(args.W),
                                H=int(args.H),
                                edge_res=int(args.edge_res),
                                device=device,
                                fixed_norm=fixed_norm,
                                samples_per_seg=int(args.samples_per_seg),
                                sigma=float(args.sigma),
                                chunk=int(args.chunk),
                                rlog_min=float(args.rlog_min),
                                rlog_max=float(args.rlog_max),
                                tube_mode=str(args.tube_mode),
                                capsule_fill_mode=str(args.capsule_fill_mode),
                                char_close_radius=int(_snap_close),
                                char_fill_recon_radius=int(_snap_fill),
                            )
                        _n_saved = export_l2_letter_snapshots_for_ocr(
                            models=models,
                            chars=chars,
                            joint_xy0_list=joint_xy0_list,
                            a_letters_list=a_letters_snap,
                            it_end=int(it_end),
                            out_root=ocr_l2_out_root,
                            image_res=int(getattr(args, "ocr_l2_image_res", 96)),
                            pad_px=int(getattr(args, "ocr_l2_pad_px", 4)),
                            invert=bool(getattr(args, "ocr_l2_invert", False)),
                            char_targets=ocr_l2_char_targets,
                            idx_targets=ocr_l2_idx_targets,
                        )
                    if int(_n_saved) > 0:
                        print(f"[ocr_l2_snap] it={int(it_end)} saved={int(_n_saved)} -> {ocr_l2_out_root}")
                except Exception as _e:
                    print(f"[ocr_l2_snap] failed at it={int(it_end)}: {type(_e).__name__}: {_e}")

        # keep inside canvas (translate-only)
        keep = float(args.canvas_keep_px)
        if keep > 0.0:
            with torch.no_grad():
                Wc = float(args.W)
                Hc = float(args.H)
                px2t = float(s_box_ref) / max(1.0, Wc)

                for m in models:
                    if (not hasattr(m, "translate")) or (m.translate is None) or (not isinstance(m.translate, torch.Tensor)):
                        continue

                    P = m.joints_canvas(W=int(args.W), H=int(args.H)).detach()
                    if P.numel() == 0:
                        continue

                    minx = float(P[:, 0].min().item())
                    maxx = float(P[:, 0].max().item())
                    miny = float(P[:, 1].min().item())
                    maxy = float(P[:, 1].max().item())

                    dx = 0.0
                    dy = 0.0
                    if minx < keep:
                        dx += (keep - minx)
                    if maxx > (Wc - keep):
                        dx += ((Wc - keep) - maxx)
                    if miny < keep:
                        dy += (keep - miny)
                    if maxy > (Hc - keep):
                        dy += ((Hc - keep) - maxy)

                    if dx != 0.0 or dy != 0.0:
                        dT = torch.tensor([[dx * px2t, dy * px2t]], device=m.translate.device, dtype=m.translate.dtype)
                        m.translate.data.add_(dT)

        # self-collision projection
        if (int(args.selfcoll_proj_steps) > 0) and (not (bool(getattr(args, 'selfcoll_force_enable', False)) and bool(getattr(args, 'selfcoll_force_disable_proj', False)))):
            _sc_ret = selfcoll_project_jointxy(
                models,
                W=int(args.W),
                H=int(args.H),
                gap_px=float(args.selfcoll_gap_px),
                eps_px=float(args.selfcoll_eps_px),
                lr=float(args.selfcoll_lr),
                max_step_px=float(args.selfcoll_max_step_px),
                proj_steps=int(args.selfcoll_proj_steps),
                l2_lam=float(args.selfcoll_l2_lam),
                rlog_min=float(args.rlog_min),
                rlog_max=float(args.rlog_max),
                inv_damp_lam=float(selfcoll_inv_damp_lam),
                pre_max_step=float(selfcoll_pre_max_step),
                affine_sigma_soft=float(selfcoll_affine_sigma_soft),
                affine_sigma_hard=float(selfcoll_affine_sigma_hard),
            )
            if int(selfcoll_log_every) != 0:
                _N_sc = max(1, int(abs(selfcoll_log_every)))
                if (int(it_end) == 1) or (int(it_end) % _N_sc == 0):
                    with open(selfcoll_log_txt, "a", encoding="utf-8") as f:
                        f.write(
                            f"{int(it_end)},vsd_iter,{float(_sc_ret.get('max_pen_px', 0.0)):.6f},"
                            f"{int(_sc_ret.get('steps_used', 0))},{int(args.selfcoll_proj_steps)},"
                            f"{float(args.selfcoll_gap_px):.6f},{float(args.selfcoll_eps_px):.6f},"
                            f"{float(args.selfcoll_lr):.6f},{float(args.selfcoll_max_step_px):.6f},"
                            f"{float(args.selfcoll_l2_lam):.6f},{float(selfcoll_inv_damp_lam):.6g},"
                            f"{float(selfcoll_pre_max_step):.6f},{float(selfcoll_affine_sigma_soft):.6f},"
                            f"{float(selfcoll_affine_sigma_hard):.6f},{float(_sc_ret.get('min_sigma', 0.0)):.6f},"
                            f"{int(_sc_ret.get('n_soft', 0))},{int(_sc_ret.get('n_hard', 0))},"
                            f"{float(_sc_ret.get('max_pre_step', 0.0)):.6f}\n"
                        )
                # ✅ 每步都问一次（现在返回是否真的做了 tidy）
        # 默认：pre-word 使用本轮前向算出来的 mask（若本轮发生 tidy，会在下面被刷新成 tidy 后版本）
        preword_a_fill = a_fill
        preword_dbg = dbg

        # ---------------- postproc: tidy (optional) ----------------
        # 默认：pre-word 使用本轮前向算出来的 mask（若本轮发生 tidy，会在下面被刷新成 tidy 后版本）
        preword_a_fill = a_fill
        preword_dbg = dbg
        tidy_info = {"did_tidy": False}

        if _enable_tidy and (tidy is not None):
            # ✅ 每步都问一次（由 tidy 内部 cfg.every 决定是否真的执行）
            tidy_info = tidy.maybe_tidy(
            it_end,
            models,
            optimizer=optimizer,
            tidy_dir=tidy_dir,
            # NEW: export post-tidy state for region partition
            export_post_state=True,
            export_edge_res=int(args.edge_res),
            rlog_min=float(args.rlog_min),
            rlog_max=float(args.rlog_max),
            )
            _append_tidy_stage_log_jsonl(
                out_dir=str(args.out_dir),
                it_end=int(it_end),
                stage="pre_tidy",
                payload={
                    "did_tidy": int(bool(tidy_info.get("did_tidy", False))),
                    "tag": str(tidy_info.get("tag", "")),
                    "has_overlap_before": int(bool(tidy_info.get("has_overlap", False))) if isinstance(tidy_info, dict) else 0,
                    "involved_before": list(tidy_info.get("involved", [])) if isinstance(tidy_info, dict) else [],
                    "post_state_npz": str(tidy_info.get("post_state_npz", "")) if isinstance(tidy_info, dict) else "",
                    "post_state_err": str(tidy_info.get("post_state_err", "")) if isinstance(tidy_info, dict) else "",
                },
            )

        # ------------------------------------------------------------
        # After FIRST tidy: rebuild masks from tidy-exported post-state,
        # then run harden + (optional erode) + region partition dump.
        # This prevents accidentally using a_letters_list/a_fill computed BEFORE tidy.
        # ------------------------------------------------------------
        a_fill_post_tidy = None
        dbg_post_tidy = None
        if bool(tidy_info.get("did_tidy", False)):
            post_npz = tidy_info.get("post_state_npz", None)
            if isinstance(post_npz, str) and (len(post_npz) > 0) and os.path.exists(post_npz):
                try:
                    post = _load_tidy_post_state_npz(post_npz, device=device)
                    a_word_post_tidy, dbg_post_tidy = build_word_alpha_edge_res_from_post_state(
                        perP_edge=post["perP_edge"],
                        perR_edge=post["perR_edge"],
                        perS=post["perS"],
                        perE=post.get("perE", None),
                        W=int(args.W),
                        edge_res=int(args.edge_res),
                        device=device,
                        samples_per_seg=int(args.samples_per_seg),
                        sigma=float(args.sigma),
                        chunk=int(args.chunk),
                        tube_mode=str(args.tube_mode),
                        capsule_fill_mode=str(args.capsule_fill_mode),
                        char_close_radius=int(args.char_close_radius),
                        char_fill_recon_radius=int(args.char_fill_recon_radius),
                        word_close_radius=int(args.word_close_radius),
                        word_close_border_keep_px=int(args.word_close_border_keep_px),
                        word_bag_mode=str(getattr(args, "word_bag_mode", "legacy_close")),
                        word_bag_out_radius=int(getattr(args, "word_bag_out_radius", 0)),
                        word_bag_smooth_sigma=float(getattr(args, "word_bag_smooth_sigma", 1.8)),
                        word_bag_smooth_thr=float(getattr(args, "word_bag_smooth_thr", 0.42)),
                        word_bag_anchor_radius=int(getattr(args, "word_bag_anchor_radius", 1)),
                        word_bag_recon_iters=int(getattr(args, "word_bag_recon_iters", 3)),
                        word_bag_post_close_radius=int(getattr(args, "word_bag_post_close_radius", 1)),
                        word_bag_fill_recon_radius=int(getattr(args, "word_bag_fill_recon_radius", 0)),
                    )
                    _append_post_tidy_rebuild_log_txt(
                        out_dir=str(args.out_dir),
                        it_end=int(it_end),
                        post_npz=str(post_npz),
                        dbg=dbg_post_tidy,
                    )
                    a_fill_post_tidy = soft_fill_holes_reconstruct(
                        a_word_post_tidy, recon_radius=int(args.edge_fill_recon_radius)
                    )

                    # (optional) quick debug: save post-tidy fill mask
                    try:
                        if tidy_dir is not None:
                            ff_rgba = torch.cat(
                                [torch.zeros(int(args.edge_res), int(args.edge_res), 3, device=device),
                                 a_fill_post_tidy[0, 0].unsqueeze(-1)],
                                dim=-1
                            ).clamp(0, 1)
                            save_composite_rgba(ff_rgba, os.path.join(debug_dir, f"fill_post_tidy_{it_end:04d}.png"))
                    except Exception:
                        pass

                    # ✅ FIRST tidy 后就切 region（你要的“第一次tidy后就走硬化Mask+切region”）
                    try:
                        if not bool(getattr(args, "no_preword_dump", False)):
                            _mask_topo_target_post_tidy, _mask_topo_target_post_tidy_src = _resolve_topo_target_mask(
                                topo_target_mask_source=str(getattr(args, "topo_target_mask_source", "post_tidy_fill")),
                                pack_fill_11RR=a_fill_post_tidy,
                                mask_vsd_pre_tidy_11RR=mask_vsd_11RR_snapshot,
                                post_tidy_fill_11RR=a_fill_post_tidy,
                            )
                            dump_preword_pack(
                                out_dir=pre_word_dir,
                                tag=f"{it_end:04d}_post_tidy",
                                a_fill_11RR=a_fill_post_tidy,
                                mask_vsd_11RR=mask_vsd_11RR_snapshot,
                                mask_topo_target_11RR=_mask_topo_target_post_tidy,
                                mask_topo_target_source=_mask_topo_target_post_tidy_src,
                                a_letters_list=dbg_post_tidy.get("a_letters_list", []),
                                chars=chars,
                                word_close_radius=int(args.word_close_radius),
                                # NEW: strong constraint + skeleton overlay
                                models=models,
                                fixed_norm=fixed_norm,
                                W=int(args.W),
                                H=int(args.H),
                                edge_res=int(args.edge_res),
                                samples_per_seg=int(args.samples_per_seg),
                                rlog_min=float(args.rlog_min),
                                rlog_max=float(args.rlog_max),
                                tube_margin_px=1.5,
                                vis_res=256,
                                template_theta0_list=tpl_theta0_list,  # ✅ NEW
                                template_joint_xy_glyph_list=tpl_joint_xy0_glyph_list,  # ✅ NEW
                                hard_thr=float(getattr(args, "preword_harden_thr", 0.5)),
                                do_erode=bool(getattr(args, "preword_do_erode", False)),
                                erode_r_override=int(getattr(args, "preword_erode_r", -1)),
                                letter_thr=float(getattr(args, "preword_letter_thr", 0.5)),
                                letter_dilate_px=int(getattr(args, "preword_letter_dilate_px", 2)),
                            )
                    except Exception:
                        pass

                    # ✅ 更新本 iter 后续用到的 mask/dbg，避免 save_every 继续用“tidy前缓存”
                    a_word = a_word_post_tidy
                    a_fill = a_fill_post_tidy
                    dbg = dbg_post_tidy
                except Exception as e:
                    print(f"[post_tidy_region] failed: {type(e).__name__}: {e}")
 
        did_topo_writeback = False

        # ------------------------------------------------------------
        # 第一次 tidy 完成后：立刻做 pre-word（硬化mask -> (可选)erode -> 切region -> 导出）
        # 目的：region partition 基于 tidy 后“拉开/去overlap”的稳定形态，避免 tidy 前 overlap 造成乱切
        # ------------------------------------------------------------
        if bool(tidy_info.get("did_tidy", False)):
            try:
                with torch.no_grad():
                    a_word_t1, dbg_t1 = build_word_alpha_edge_res_fixednorm(
                        models,
                        W=int(args.W), H=int(args.H), edge_res=int(args.edge_res),
                        device=device, fixed_norm=fixed_norm,
                        samples_per_seg=int(args.samples_per_seg),
                        sigma=float(args.sigma),
                        chunk=int(args.chunk),
                        bridge_samples=int(args.bridge_samples),
                        radius_boost=float(args.radius_boost),
                        rlog_min=float(args.rlog_min),
                        rlog_max=float(args.rlog_max),
                        use_bridges=use_bridges,
                        tube_mode=str(args.tube_mode),
                        capsule_fill_mode=str(args.capsule_fill_mode),
                        char_close_radius=int(args.char_close_radius),
                        char_fill_recon_radius=int(args.char_fill_recon_radius),
                        word_close_radius=int(args.word_close_radius),
                        word_close_border_keep_px=int(args.word_close_border_keep_px),
                    )
                    a_fill_t1 = soft_fill_holes_reconstruct(a_word_t1, recon_radius=int(args.edge_fill_recon_radius))

                preword_a_fill = a_fill_t1
                preword_dbg = dbg_t1

                if not bool(getattr(args, "no_preword_dump", False)):
                        # 如果本轮刚在 tidy 后导出过，这里就别重复导出了（防止文件爆炸）
                    if int(it_end) != int(preword_dumped_it):
                        _mask_topo_target_preword, _mask_topo_target_preword_src = _resolve_topo_target_mask(
                            topo_target_mask_source=str(getattr(args, "topo_target_mask_source", "post_tidy_fill")),
                            pack_fill_11RR=preword_a_fill,
                            mask_vsd_pre_tidy_11RR=mask_vsd_11RR_snapshot,
                        )
                        dump_preword_pack(
                            out_dir=pre_word_dir,
                            tag=f"{it_end:04d}",
                            a_fill_11RR=preword_a_fill,
                            mask_vsd_11RR=mask_vsd_11RR_snapshot,
                            mask_topo_target_11RR=_mask_topo_target_preword,
                            mask_topo_target_source=_mask_topo_target_preword_src,
                            a_letters_list=preword_dbg.get("a_letters_list", []),
                            chars=chars,
                            word_close_radius=int(args.word_close_radius),
                            hard_thr=float(getattr(args, "preword_harden_thr", 0.5)),
                            do_erode=bool(getattr(args, "preword_do_erode", False)),
                            erode_r_override=int(getattr(args, "preword_erode_r", -1)),
                            letter_thr=float(getattr(args, "preword_letter_thr", 0.5)),
                            letter_dilate_px=int(getattr(args, "preword_letter_dilate_px", 2)),
                            # NEW: strong constraint + skeleton overlay
                            models=models,
                            fixed_norm=fixed_norm,
                            W=int(args.W),
                            H=int(args.H),
                            edge_res=int(args.edge_res),
                            samples_per_seg=int(args.samples_per_seg),
                            template_theta0_list=tpl_theta0_list,  # ✅ NEW
                            template_joint_xy_glyph_list=tpl_joint_xy0_glyph_list,  # ✅ NEW
                            rlog_min=float(args.rlog_min),
                            rlog_max=float(args.rlog_max),
                            tube_margin_px=1.5,
                            vis_res=256,
                        )
                    preword_dumped_it = int(it_end)
            except Exception:
                pass
        # ------------------------------------------------------------
        # Topo writeback (optional)
        # - tidy_topo: trigger immediately after tidy did_tidy
        # - topo:      trigger on a fixed cadence (args.topo_every)
        # ------------------------------------------------------------
        if _enable_topo:
            _topo_trigger = False
            _topo_tag = None
            if _enable_tidy:
                _topo_trigger = bool(tidy_info.get("did_tidy", False))
                _topo_tag = f"{it_end:04d}_post_tidy"
            else:
                _N = int(getattr(args, "topo_every", 0))
                _topo_trigger = (_N > 0) and (int(it_end) % _N == 0)
                _topo_tag = f"{it_end:04d}_pre_topo"

            if _topo_trigger:
                cg_base = tidy_dir if _enable_tidy else topo_root_dir
                cg_dir = os.path.join(cg_base, "calligram_topo")
                os.makedirs(cg_dir, exist_ok=True)
                preword_npz = None
                cg_ret = {}
                _cad = 0
                if _enable_tidy and (tidy is not None):
                    try:
                        _cad = int(getattr(tidy.cfg, "every", 0))
                    except Exception:
                        _cad = 0
                if _cad <= 0:
                    _cad = int(getattr(args, "topo_every", 0))
                if _cad <= 0:
                    _cad = 1

                _is_last_topo_trigger = (int(it_end) + int(_cad) > int(args.iters))
                _topo_input_fill = a_fill
                if _enable_tidy and isinstance(a_fill_post_tidy, torch.Tensor) and str(_topo_tag).endswith("_post_tidy"):
                    _topo_input_fill = a_fill_post_tidy
                _mask_topo_target_last, _mask_topo_target_last_src = _resolve_topo_target_mask(
                    topo_target_mask_source=str(getattr(args, "topo_target_mask_source", "post_tidy_fill")),
                    pack_fill_11RR=_topo_input_fill,
                    mask_vsd_pre_tidy_11RR=mask_vsd_11RR_snapshot,
                    post_tidy_fill_11RR=a_fill_post_tidy,
                )
                # Export pre-topo snapshot for every topo trigger so intermediate checkpoints are selectable.
                try:
                    pre_topo_npz = os.path.join(
                        step2_cache_dir,
                        f"pre_topo_last_input_{int(it_end):04d}.npz",
                    )
                    export_last_pre_topo_input_npz(
                        models=models,
                        chars=chars,
                        fixed_norm=fixed_norm,
                        mask_fill_11RR=_topo_input_fill,
                        mask_vsd_11RR=mask_vsd_11RR_snapshot,
                        mask_topo_target_11RR=_mask_topo_target_last,
                        mask_topo_target_source=_mask_topo_target_last_src,
                        W=int(args.W),
                        H=int(args.H),
                        edge_res=int(args.edge_res),
                        samples_per_seg=int(args.samples_per_seg),
                        rlog_min=float(args.rlog_min),
                        rlog_max=float(args.rlog_max),
                        it_end=int(it_end),
                        topo_tag=str(_topo_tag),
                        out_npz_path=pre_topo_npz,
                    )
                    if bool(_is_last_topo_trigger):
                        did_last_pre_topo_dump = True
                except Exception as _e_pre_topo:
                    print(f"[pre_topo_last] export failed: {type(_e_pre_topo).__name__}({_e_pre_topo})")
                try:
                    if not bool(_HAS_CALLIGRAM_TOPO):
                        _msg = "unified_calligram_topo_v4_outline_zero not available"
                        print(f"[topo] {_msg}")
                        _dump_topo_fail_reason_json(
                            phase="module_unavailable",
                            it_end=int(it_end),
                            topo_tag=_topo_tag,
                            cg_dir=cg_dir,
                            reason=_msg,
                            preword_npz=preword_npz,
                        )
                    else:
                        # ensure we have a preword pack for the current geometry/mask
                        preword_npz = os.path.join(pre_word_dir, f"preword_pack_{_topo_tag}.npz")
                        if not os.path.exists(preword_npz):
                            # NOTE: topo depends on the region partition inside preword_pack.
                            # We force-generate it here even if --no_preword_dump was set.
                            _topo_pack_fill = a_fill
                            _topo_pack_dbg = dbg
                            if _enable_tidy and str(_topo_tag).endswith("_post_tidy"):
                                if isinstance(a_fill_post_tidy, torch.Tensor) and a_fill_post_tidy.numel() > 0:
                                    _topo_pack_fill = a_fill_post_tidy
                                if isinstance(dbg_post_tidy, dict):
                                    _topo_pack_dbg = dbg_post_tidy
                            _mask_topo_target_force, _mask_topo_target_force_src = _resolve_topo_target_mask(
                                topo_target_mask_source=str(getattr(args, "topo_target_mask_source", "post_tidy_fill")),
                                pack_fill_11RR=_topo_pack_fill,
                                mask_vsd_pre_tidy_11RR=mask_vsd_11RR_snapshot,
                                post_tidy_fill_11RR=a_fill_post_tidy,
                            )
                            dump_preword_pack(
                                out_dir=pre_word_dir,
                                tag=_topo_tag,
                                a_fill_11RR=_topo_pack_fill,
                                mask_vsd_11RR=mask_vsd_11RR_snapshot,
                                mask_topo_target_11RR=_mask_topo_target_force,
                                mask_topo_target_source=_mask_topo_target_force_src,
                                a_letters_list=_topo_pack_dbg.get("a_letters_list", []),
                                chars=chars,
                                word_close_radius=int(args.word_close_radius),
                                models=models,
                                fixed_norm=fixed_norm,
                                W=int(args.W),
                                H=int(args.H),
                                edge_res=int(args.edge_res),
                                samples_per_seg=int(args.samples_per_seg),
                                rlog_min=float(args.rlog_min),
                                rlog_max=float(args.rlog_max),
                                tube_margin_px=1.5,
                                vis_res=256,
                                template_theta0_list=tpl_theta0_list,
                                template_joint_xy_glyph_list=tpl_joint_xy0_glyph_list,
                                hard_thr=float(getattr(args, "preword_harden_thr", 0.5)),
                                do_erode=bool(getattr(args, "preword_do_erode", False)),
                                erode_r_override=int(getattr(args, "preword_erode_r", -1)),
                                letter_thr=float(getattr(args, "preword_letter_thr", 0.5)),
                                letter_dilate_px=int(getattr(args, "preword_letter_dilate_px", 2)),
                            )

                        if not os.path.exists(preword_npz):
                            _msg = f"preword pack missing: {preword_npz}"
                            print(f"[topo] {_msg}")
                            _dump_topo_fail_reason_json(
                                phase="preword_missing",
                                it_end=int(it_end),
                                topo_tag=_topo_tag,
                                cg_dir=cg_dir,
                                reason=_msg,
                                preword_npz=preword_npz,
                            )
                        else:
                            if bool(int(getattr(args, "topo_pre_resample_enable", 0))):
                                if _HAS_TOPO_PRE_RESAMPLE and (_topo_pre_rs is not None):
                                    try:
                                        rs_dir = os.path.join(pre_word_dir, "pre_topo_resample")
                                        os.makedirs(rs_dir, exist_ok=True)
                                        _rs_base = os.path.splitext(os.path.basename(preword_npz))[0]
                                        preword_npz_rs = os.path.join(rs_dir, f"{_rs_base}_rs.npz")
                                        rs_info = _topo_pre_rs.maybe_resample_preword_pack(
                                            preword_pack_npz=preword_npz,
                                            out_npz_path=preword_npz_rs,
                                            enable=True,
                                            only_problem_letters=bool(int(getattr(args, "topo_pre_resample_only_problem", 1))),
                                            len_ratio_hi=float(getattr(args, "topo_pre_resample_len_ratio_hi", 1.8)),
                                            len_ratio_lo=float(getattr(args, "topo_pre_resample_len_ratio_lo", 0.55)),
                                            max_move_px=float(getattr(args, "topo_pre_resample_max_move_px", 3.0)),
                                            mask_aware_move_limit=bool(int(getattr(args, "topo_pre_resample_mask_aware_move_limit", 1))),
                                            mask_sensitivity_margin_px=float(getattr(args, "topo_pre_resample_mask_sensitivity_margin_px", 1.5)),
                                            mask_path_samples=int(getattr(args, "topo_pre_resample_mask_path_samples", 7)),
                                            mask_sensitivity_mode=str(getattr(args, "topo_pre_resample_mask_sensitivity_mode", "strict")),
                                            mask_bin_thr=float(getattr(args, "topo_pre_resample_mask_bin_thr", 0.5)),
                                            mask_strict_radius_scale=float(getattr(args, "topo_pre_resample_mask_strict_radius_scale", 1.0)),
                                            mask_strict_extra_px=float(getattr(args, "topo_pre_resample_mask_strict_extra_px", 0.5)),
                                            keep_endpoints=bool(int(getattr(args, "topo_pre_resample_keep_endpoints", 1))),
                                            verbose=bool(int(getattr(args, "topo_pre_resample_verbose", 0))),
                                        )
                                        if bool(rs_info.get("applied", 0)):
                                            preword_npz = preword_npz_rs
                                        print(
                                            f"[topo][pre-resample] applied={int(bool(rs_info.get('applied', 0)))} "
                                            f"changed={int(rs_info.get('n_changed', 0))}/{int(rs_info.get('n_letters', 0))} "
                                            f"skip_small={int(rs_info.get('n_skipped_small', 0))} "
                                            f"skip_not_problem={int(rs_info.get('n_skipped_not_problem', 0))}"
                                        )
                                    except Exception as _e_pre_rs:
                                        print(f"[topo][pre-resample] failed: {type(_e_pre_rs).__name__}({_e_pre_rs})")
                                else:
                                    print("[topo][pre-resample] requested but module unavailable")

                            _topo_shape_mode = str(getattr(args, "topo_shape_prior_mode", "legacy_step0")).lower().strip()
                            _use_weighted_shape = (_topo_shape_mode == "weighted_laplacian")
                            _w_dir = float(getattr(args, "topo_shape_reg_dir_w", 0.20)) if _use_weighted_shape else 1.0
                            _w_shrink = 0.0 if _use_weighted_shape else 0.12
                            _enable_sim_proj = (not _use_weighted_shape)
                            _topo_theta_lock_deg = float(getattr(args, "topo_theta_lock_deg", -1.0))
                            if _topo_theta_lock_deg < 0.0:
                                _topo_theta_lock_deg = float(getattr(args, "theta", 0.0))
                            if _topo_theta_lock_deg < 0.0:
                                _topo_theta_lock_deg = 0.0

                            _lockr_only = bool(int(getattr(args, "topo_lockr_spacing_mode", 0)))
                            _inside_ov = int(getattr(args, "topo_inside_proj_enable", -1))
                            if _inside_ov in (0, 1):
                                _inside_enable = bool(_inside_ov)
                            else:
                                _inside_enable = (not bool(int(getattr(args, "topo_lockr_spacing_disable_inside_proj", 0))))
                            _inside_every = int(max(1, int(getattr(args, "topo_inside_proj_every", 3)))) if _inside_enable else 0
                            _inside_step = float(max(0.0, float(getattr(args, "topo_inside_proj_step", 0.5))))
                            _stage_coll_early = 0.35
                            _stage_coll_mid = 0.85
                            _stage_coll_late = 1.00

                            cg_cfg = cg_topo.UnifiedCalligramTopoCfg(
                                topo_loss_mode=str(getattr(args, "topo_loss_mode", "step0")),
                                w_trocr_feature=float(getattr(args, "topo_w_trocr_feature", 0.20)),
                                trocr_path=str(getattr(args, "topo_trocr_path", "/mnt/d/code/word2vg/saved_models/trOCR")),
                                trocr_input_res=int(getattr(args, "topo_trocr_input_res", 384)),
                                trocr_invert_alpha=bool(int(getattr(args, "topo_trocr_invert_alpha", 0))),
                                gamma_close=1.0,  # keep close radii unchanged across topo calls
                                soft_close_tau=float(getattr(args, "soft_close_tau", 0.04)),
                                hard_close=bool(getattr(args, "hard_close", False)),
                                char_fill_recon_radius=int(getattr(args, "char_fill_recon_radius", 2)),
                                edge_fill_recon_radius=int(getattr(args, "edge_fill_recon_radius", 2)),
                                word_close_border_keep_px=int(getattr(args, "word_close_border_keep_px", -1)),
                                word_bag_mode=str(getattr(args, "word_bag_mode", "legacy_close")),
                                word_bag_out_radius=int(getattr(args, "word_bag_out_radius", 0)),
                                word_bag_smooth_sigma=float(getattr(args, "word_bag_smooth_sigma", 1.8)),
                                word_bag_smooth_thr=float(getattr(args, "word_bag_smooth_thr", 0.42)),
                                word_bag_anchor_radius=int(getattr(args, "word_bag_anchor_radius", 1)),
                                word_bag_recon_iters=int(getattr(args, "word_bag_recon_iters", 3)),
                                word_bag_post_close_radius=int(getattr(args, "word_bag_post_close_radius", 1)),
                                word_bag_fill_recon_radius=int(getattr(args, "word_bag_fill_recon_radius", 0)),
                                theta_lock_deg=float(_topo_theta_lock_deg),
                                debug_print=False,
                                # pure standalone step-acceptor path (no mixed guards)
                                enable_geom_guard=False,
                                enable_readability_guidance=False,
                                enable_step_acceptor=True,
                                step_acceptor_eval_every=1,
                                step_acceptor_alpha_list="1.0,0.5,0.25,0.1,0.05",
                                step_acceptor_warmup_ratio=0.60,
                                step_acceptor_inter_start=24,
                                step_acceptor_inter_final=0,
                                step_acceptor_self_start=24,
                                step_acceptor_self_final=0,
                                step_acceptor_self_metric_mode=str(getattr(args, "topo_step_self_metric_mode", "seg_only")),
                                step_acceptor_self_capsule_weight=float(getattr(args, "topo_step_self_capsule_weight", 0.15)),
                                step_acceptor_core_start=0.92,
                                step_acceptor_core_final=0.995,
                                step_acceptor_thin_start=0.88,
                                step_acceptor_thin_final=0.98,
                                step_acceptor_xor_out_start=0.08,
                                step_acceptor_xor_out_final=0.01,
                                step_acceptor_readability_weight_mean=float(getattr(args, "topo_step_read_w_mean", 0.35)),
                                step_acceptor_readability_weight_min=float(getattr(args, "topo_step_read_w_min", 0.65)),
                                step_acceptor_enable_neutral_escape=bool(int(getattr(args, "topo_step_neutral_escape", 1))),
                                step_acceptor_neutral_max_alpha=float(getattr(args, "topo_step_neutral_max_alpha", 0.25)),
                                step_acceptor_neutral_inter_tol=float(getattr(args, "topo_step_neutral_inter_tol", 0.0)),
                                step_acceptor_neutral_self_tol=float(getattr(args, "topo_step_neutral_self_tol", 0.0)),
                                step_acceptor_neutral_mask_tol=float(getattr(args, "topo_step_neutral_mask_tol", 0.005)),
                                step_acceptor_neutral_read_drop=float(getattr(args, "topo_step_neutral_read_drop", 1.0)),
                                step_acceptor_neutral_read_min_drop=float(getattr(args, "topo_step_neutral_read_min_drop", 0.5)),
                                enable_fake_overlap_guidance=bool(int(getattr(args, "topo_fake_overlap_enable", 0))),
                                fake_overlap_module=str(getattr(args, "topo_fake_overlap_module", "topo_fake_overlap_transparency_guidance")),
                                w_fake_overlap=float(getattr(args, "topo_fake_overlap_weight", 0.20)),
                                fake_overlap_strength=float(getattr(args, "topo_fake_overlap_strength", 0.90)),
                                fake_overlap_conf_weight=float(getattr(args, "topo_fake_overlap_conf_weight", 0.05)),
                                fake_overlap_k_step=float(getattr(args, "topo_fake_overlap_k_step", 1.6)),
                                fake_overlap_probe_scale=float(getattr(args, "topo_fake_overlap_probe_scale", 0.95)),
                                fake_overlap_shell_margin_px=float(getattr(args, "topo_fake_overlap_shell_margin_px", 0.5)),
                                fake_overlap_tau=float(getattr(args, "topo_fake_overlap_tau", 0.0)),
                                fake_overlap_temp=float(getattr(args, "topo_fake_overlap_temp", 0.35)),
                                fake_overlap_max_samples=int(getattr(args, "topo_fake_overlap_max_samples", 640)),
                                fake_overlap_focus_inter=bool(int(getattr(args, "topo_fake_overlap_focus_inter", 1))),
                                fake_overlap_focus_self=bool(int(getattr(args, "topo_fake_overlap_focus_self", 1))),
                                lr_xy=0.06,
                                max_step_px=1.2,
                                lr_r=0.0 if _lockr_only else 0.05,
                                max_r_step_px=0.0 if _lockr_only else 2.0,
                                freeze_radius=bool(_lockr_only),
                                enable_dt_radius_chase=(not _lockr_only),
                                w_dt_radius=0.0 if _lockr_only else 0.15,
                                sim_scale_radius=(not _lockr_only),
                                collision_iters=3,
                                collision_alpha=0.55,
                                collision_max_push=1.6,
                                gap_px=1.0,
                                multiline_collision_enable=bool(int(getattr(args, "topo_multiline_collision_enable", 1))),
                                multiline_text=str(getattr(args, "text", "")),
                                multiline_crossline_dy_bias=float(getattr(args, "topo_multiline_crossline_dy_bias", 0.85)),
                                multiline_sameline_dx_bias=float(getattr(args, "topo_multiline_sameline_dx_bias", 0.20)),
                                # keep old stable behavior: no extra spacing-forcing in lockR mode
                                closeaware_gap_enable=False,
                                closeaware_gap_eta=float(getattr(args, "topo_lockr_spacing_eta", 0.90)),
                                closeaware_gap_margin_px=float(getattr(args, "topo_lockr_spacing_margin_px", 0.5)),
                                closeaware_gap_floor_px=float(getattr(args, "topo_lockr_spacing_floor_px", 0.0)),
                                hard_final_inter_cleanup=False,
                                hard_final_inter_rounds=int(getattr(args, "topo_lockr_spacing_hard_rounds", 12)),
                                hard_final_inter_iters=int(getattr(args, "topo_lockr_spacing_hard_iters", 2)),
                                self_collision_iters=2,
                                self_alpha=0.45,
                                self_max_push=1.3,
                                self_margin_px=0.3,
                                smooth_mode=str(getattr(args, "topo_smooth_mode", "taubin")),
                                taubin_lambda=float(getattr(args, "topo_taubin_lambda", 0.35)),
                                taubin_mu=float(getattr(args, "topo_taubin_mu", -0.37)),
                                taubin_cycles=int(getattr(args, "topo_taubin_cycles", 1)),
                                taubin_base_w=float(getattr(args, "topo_taubin_base_w", 0.10)),
                                stage_collision_scale_early=float(_stage_coll_early),
                                stage_collision_scale_mid=float(_stage_coll_mid),
                                stage_collision_scale_late=float(_stage_coll_late),
                                enable_inside_mask_proj=bool(_inside_enable),
                                inside_proj_every=int(_inside_every),
                                inside_proj_step=float(_inside_step),
                                enable_region_cut_proj=bool(int(getattr(args, "topo_region_cut_enable", 1))),
                                region_cut_every=int(getattr(args, "topo_region_cut_every", 1)),
                                region_cut_step=float(getattr(args, "topo_region_cut_step", 0.8)),
                                region_cut_dilate_px=int(getattr(args, "topo_region_cut_dilate_px", 1)),
                                region_cut_smooth_w=float(getattr(args, "topo_region_cut_smooth_w", 0.06)),
                                use_mesh_reach=True,
                                mesh_reach_eps_px=0.5,
                                mesh_reach_pullback=0.6,
                                mesh_reach_max_step_px=2.0,
                                mesh_reach_every=1,
                                # shape-prior comparison switch:
                                # legacy_step0: use existing direction/shrink + sim-proj
                                # weighted_laplacian: use weighted geometry-regression module,
                                # optionally with a weak edge-direction tether for branch ordering.
                                w_dir=float(_w_dir),
                                w_shrink=float(_w_shrink),
                                enable_sim_proj=bool(_enable_sim_proj),
                                enable_weighted_shape_regression=bool(_use_weighted_shape),
                                shape_reg_weight=float(getattr(args, "topo_shape_reg_w", 0.35)),
                                shape_reg_sigma_px=float(getattr(args, "topo_shape_reg_sigma_px", 24.0)),
                                shape_reg_knn=int(getattr(args, "topo_shape_reg_knn", 0)),
                                shape_reg_align_ref=bool(int(getattr(args, "topo_shape_reg_align_ref", 1))),
                                shape_reg_allow_scale=bool(int(getattr(args, "topo_shape_reg_allow_scale", 1))),
                            )
                            print(
                                f"[topo] loss_mode={str(getattr(args, 'topo_loss_mode', 'step0'))} "
                                f"w_trocr={float(getattr(args, 'topo_w_trocr_feature', 0.20)):.3f} "
                                f"shape_prior_mode={_topo_shape_mode} "
                                f"use_weighted_shape={int(_use_weighted_shape)} "
                                f"w_dir={float(_w_dir):.3f} w_shrink={float(_w_shrink):.3f} "
                                f"weighted_dir_w={float(getattr(args, 'topo_shape_reg_dir_w', 0.20)):.3f} "
                                f"sim_proj={int(_enable_sim_proj)} "
                                f"lockR_only={int(_lockr_only)} "
                                f"inside_proj={int(_inside_enable)}(every={int(_inside_every)} step={float(_inside_step):.3f}) "
                                f"region_cut={int(bool(int(getattr(args, 'topo_region_cut_enable', 1))))} "
                                f"target_mask={str(getattr(args, 'topo_target_mask_source', 'post_tidy_fill'))} "
                                f"step_self_mode={str(getattr(args, 'topo_step_self_metric_mode', 'seg_only'))} "
                                f"step_self_caps_w={float(getattr(args, 'topo_step_self_capsule_weight', 0.15)):.3f} "
                                f"shape_reg_w={float(getattr(args, 'topo_shape_reg_w', 0.35)):.3f} "
                                f"theta_lock_deg={float(_topo_theta_lock_deg):.3f} "
                                f"fake_overlap={int(bool(int(getattr(args, 'topo_fake_overlap_enable', 0))))} "
                                f"w_fake={float(getattr(args, 'topo_fake_overlap_weight', 0.20)):.3f}"
                            )

                    cg_ret = cg_topo.maybe_unified_calligram(
                        it_end,
                        models,
                        optimizer,
                        preword_pack_npz=preword_npz,
                        template_joint_xy_glyph_list=tpl_joint_xy0_glyph_list,
                        fixed_norm=fixed_norm,
                        W=int(args.W),
                        H=int(args.H),
                        edge_res=int(args.edge_res),
                        rlog_min=float(args.rlog_min),
                        rlog_max=float(args.rlog_max),
                        out_dir=cg_dir,
                        cfg=cg_cfg,
                        char_close_radius=int(args.char_close_radius),
                        word_close_radius=int(args.word_close_radius),
                    )

                    # write back geometry (points + radii)
                    perP_after = cg_ret.get("perP_after", None)
                    perR_after = cg_ret.get("perR_after", None)
                    if perP_after is not None:
                        _topo_writeback_joint_xy_(
                            models,
                            perP_after,
                            fixed_norm=fixed_norm,
                            W=int(args.W),
                            H=int(args.H),
                            edge_res=int(args.edge_res),
                            optimizer=optimizer,
                            canvas_keep_px=float(topo_canvas_keep_px),
                            optimizer_reset_mode=str(getattr(args, "topo_writeback_optimizer_reset_mode", "old")),
                        )
                    _lockr_only_now = bool(int(getattr(args, "topo_lockr_spacing_mode", 0)))
                    if (perR_after is not None) and (not _lockr_only_now):
                        _topo_writeback_joint_rlog_(
                            models,
                            perR_after,
                            fixed_norm=fixed_norm,
                            W=int(args.W),
                            H=int(args.H),
                            edge_res=int(args.edge_res),
                            rlog_min=float(args.rlog_min),
                            rlog_max=float(args.rlog_max),
                            optimizer=optimizer,
                            canvas_keep_px=float(topo_canvas_keep_px),
                            clip_to_canvas=bool(int(getattr(args, "topo_radius_canvas_clip", 1))),
                            optimizer_reset_mode=str(getattr(args, "topo_writeback_optimizer_reset_mode", "old")),
                        )


                    # update close radii for next train loop
                    if "char_close_new" in cg_ret:
                        args.char_close_radius = int(cg_ret["char_close_new"])
                    if "word_close_new" in cg_ret:
                        args.word_close_radius = int(cg_ret["word_close_new"])

                    did_topo_writeback = bool((perP_after is not None) or (perR_after is not None))
                    if bool(did_topo_writeback):
                        # Export post-topo snapshot for every topo trigger so intermediate checkpoints are selectable.
                        try:
                            post_topo_npz = os.path.join(
                                step2_cache_dir,
                                f"post_topo_last_input_{int(it_end):04d}.npz",
                            )
                            export_last_pre_topo_input_npz(
                                models=models,
                                chars=chars,
                                fixed_norm=fixed_norm,
                                mask_fill_11RR=_topo_input_fill,
                                mask_vsd_11RR=mask_vsd_11RR_snapshot,
                                mask_topo_target_11RR=_mask_topo_target_last,
                                mask_topo_target_source=_mask_topo_target_last_src,
                                W=int(args.W),
                                H=int(args.H),
                                edge_res=int(args.edge_res),
                                samples_per_seg=int(args.samples_per_seg),
                                rlog_min=float(args.rlog_min),
                                rlog_max=float(args.rlog_max),
                                it_end=int(it_end),
                                topo_tag=str(_topo_tag) + "_post",
                                out_npz_path=post_topo_npz,
                            )
                        except Exception as _e_post_topo:
                            print(f"[post_topo_last] export failed: {type(_e_post_topo).__name__}({_e_post_topo})")
                    if not bool(did_topo_writeback):
                        _reason = "no writeback from topo"
                        if isinstance(cg_ret, dict):
                            _reason = str(cg_ret.get("reason", _reason))
                        _dump_topo_fail_reason_json(
                            phase="no_writeback",
                            it_end=int(it_end),
                            topo_tag=_topo_tag,
                            cg_dir=cg_dir,
                            reason=_reason,
                            preword_npz=preword_npz,
                            extra={
                                "cg_ret_keys": sorted(list(cg_ret.keys())) if isinstance(cg_ret, dict) else [],
                                "did_writeback": int(bool(cg_ret.get("did_writeback", False))) if isinstance(cg_ret, dict) else 0,
                            },
                        )
                except Exception as e:
                    print(f"[topo] failed: {type(e).__name__}({repr(e)})")
                    _dump_topo_fail_reason_json(
                        phase="exception",
                        it_end=int(it_end),
                        topo_tag=_topo_tag,
                        cg_dir=cg_dir,
                        reason=f"{type(e).__name__}: {repr(e)}",
                        preword_npz=preword_npz,
                    )

        # For the main cg_topo path, always do a post-topo inter-overlap cleanup/check.
        # (Previously this only happened in --use_old_topo branch.)
        if bool(did_topo_writeback) and _enable_tidy and (tidy is not None) and (not bool(getattr(args, "use_old_topo", False))):
            try:
                _tag_post = f"{int(it_end):06d}_post_topo"
                _post_tidy_ret = tidy.overlap_check_once(models, optimizer=optimizer, tidy_dir=tidy_dir, tag=_tag_post)
                _append_tidy_stage_log_jsonl(
                    out_dir=str(args.out_dir),
                    it_end=int(it_end),
                    stage="post_topo_tidy",
                    payload={
                        "executed": 1,
                        "tag": str(_tag_post),
                        "has_overlap_before": int(bool(_post_tidy_ret.get("has_overlap", False))) if isinstance(_post_tidy_ret, dict) else 0,
                        "involved_before": list(_post_tidy_ret.get("involved", [])) if isinstance(_post_tidy_ret, dict) else [],
                    },
                )
            except Exception as _e_post:
                print(f"[topo->tidy_post] failed: {type(_e_post).__name__}({_e_post})")
                _append_tidy_stage_log_jsonl(
                    out_dir=str(args.out_dir),
                    it_end=int(it_end),
                    stage="post_topo_tidy",
                    payload={"executed": 0, "error": f"{type(_e_post).__name__}: {_e_post}"},
                )

        # train -> tidy -> topo -> tidy -> train
        # 1) 第一次 tidy 完成后：运行 topo 可视化 + 写回
        if bool(tidy_info.get("did_tidy", False)) and bool(_HAS_MASKPART_PANEL) and bool(getattr(args, "use_old_topo", False)):
            topo_dir = os.path.join(tidy_dir, 'maskpart_panel')
            os.makedirs(topo_dir, exist_ok=True)

            topo_ret = _maybe_dump_maskpart_panel(
                models,
                tidy_dir=topo_dir,
                tag=f'it{it_end:04d}_topo',
                W=int(args.W),
                edge_res=int(args.edge_res),
                fixed_norm=fixed_norm,
                rlog_min=float(args.rlog_min),
                rlog_max=float(args.rlog_max),
                cell_px=int(args.maskpart_panel_cell_px),
                samples_per_seg=int(args.samples_per_seg),
                char_close_radius=int(args.char_close_radius),
                char_fill_recon_radius=int(args.char_fill_recon_radius),
                word_close_radius=int(args.word_close_radius),
                # auto_close=bool(args.auto_close),
                # auto_close_min=int(args.auto_close_min),
                # auto_close_max=int(args.auto_close_max),
                # auto_close_step=int(args.auto_close_step),
                hard_close=bool(args.hard_close),
                soft_close_tau=float(args.soft_close_tau),
                return_after_points=True,
            )

            if isinstance(topo_ret, dict) and ("perP_after" in topo_ret):
                _topo_writeback_joint_xy_(
                    models,
                    topo_ret["perP_after"],
                    fixed_norm=fixed_norm,
                    W=int(args.W),
                    H=int(args.H),
                    edge_res=int(args.edge_res),
                    optimizer=optimizer,
                    canvas_keep_px=float(topo_canvas_keep_px),
                    optimizer_reset_mode=str(getattr(args, "topo_writeback_optimizer_reset_mode", "old")),
                )
                did_topo_writeback = True

            # 2) topo 写回后：第二次 tidy（只做 overlap 检测/修复）
            # 2) topo 写回后：第二次 tidy（只做 overlap 检测/修复）
            snaps2_before = None
            if tidy_dir is not None:
                try:
                    s_box_ref2 = _live_s_box_ref(models, float(getattr(tidy, "s_box_ref", args.s_box_ref)))
                    snaps2_before = snapshots(
                        models,
                        W=int(args.W),
                        s_box_ref=s_box_ref2,
                        fixed_norm=fixed_norm,
                        show_skel_if_present=bool(getattr(tidy.cfg, "viz_show_skel_if_present", False)),
                    )
                except Exception:
                    snaps2_before = None

            tag6 = str(tidy_info.get("tag") or f"{int(it_end):06d}")


            _post_tidy_ret_old = tidy.overlap_check_once(models, optimizer=optimizer, tidy_dir=tidy_dir, tag=f"{tag6}_post_topo")
            _append_tidy_stage_log_jsonl(
                out_dir=str(args.out_dir),
                it_end=int(it_end),
                stage="post_topo_tidy_old_path",
                payload={
                    "executed": 1,
                    "tag": str(f"{tag6}_post_topo"),
                    "has_overlap_before": int(bool(_post_tidy_ret_old.get("has_overlap", False))) if isinstance(_post_tidy_ret_old, dict) else 0,
                    "involved_before": list(_post_tidy_ret_old.get("involved", [])) if isinstance(_post_tidy_ret_old, dict) else [],
                },
            )
                        # 3) 合成 2x2： (tidy1 before/after) + (post-topo tidy2 before/after)
            #    - 旧逻辑依赖 snaps2_before 成功，否则整段 silently skip，导致你看不到 2x2
            #    - 新逻辑：优先复用 overlap_check_once(...) 自己导出的 row2；如果 row2 不存在再用 snaps2 兜底生成
            if tidy_dir is not None:
                try:

                    os.makedirs(tidy_dir, exist_ok=True)
                    tag6 = str(tidy_info.get("tag") or f"{int(it_end):06d}")

                    row1_path = os.path.join(tidy_dir, f"tidy_{tag6}_before_after.png")
                    row2_path = os.path.join(tidy_dir, f"tidy_{tag6}_post_topo_before_after.png")
                    out_2x2_path = os.path.join(tidy_dir, f"tidy_{tag6}_2x2.png")

                    if (not os.path.exists(row2_path)) and (snaps2_before is not None):
                        s_box_ref2 = _live_s_box_ref(models, float(getattr(tidy, "s_box_ref", args.s_box_ref)))
                        snaps2_after = snapshots(
                            models,
                            W=int(args.W),
                            s_box_ref=s_box_ref2,
                            fixed_norm=fixed_norm,
                            show_skel_if_present=bool(getattr(tidy.cfg, "viz_show_skel_if_present", False)),
                        )
                        save_before_after_panel_from_snaps(
                            snaps_before=snaps2_before,
                            snaps_after=snaps2_after,
                            out_path=row2_path,
                            title_left="post-topo before",
                            title_right="post-topo after",
                            dpi=int(getattr(tidy.cfg, "viz_dpi", 160)),
                            pad=float(getattr(tidy.cfg, "viz_pad", 0.02)),
                        )

                    from PIL import Image
                    if os.path.exists(row1_path) and os.path.exists(row2_path):
                        im1 = Image.open(row1_path).convert("RGB")
                        im2 = Image.open(row2_path).convert("RGB")

                        W2 = max(im1.width, im2.width)
                        out = Image.new("RGB", (W2, im1.height + im2.height), (255, 255, 255))
                        out.paste(im1, ((W2 - im1.width) // 2, 0))
                        out.paste(im2, ((W2 - im2.width) // 2, im1.height))
                        out.save(out_2x2_path)
                    else:
                        print(f"[tidy2x2] skip: row1={os.path.exists(row1_path)} row2={os.path.exists(row2_path)} "
                              f"({os.path.basename(row1_path)} / {os.path.basename(row2_path)})")
                except Exception as e:
                    print(f"[tidy2x2] failed: {type(e).__name__}: {e}")
                # topo 写回之后
                if did_topo_writeback:
                    with torch.no_grad():
                        a_word_post, dbg_post = build_word_alpha_edge_res_fixednorm(
                            models,
                            W=int(args.W), H=int(args.H), edge_res=int(args.edge_res),
                            device=device, fixed_norm=fixed_norm,
                            samples_per_seg=int(args.samples_per_seg),
                            sigma=float(args.sigma),
                            chunk=int(args.chunk),
                            bridge_samples=int(args.bridge_samples),
                            radius_boost=float(args.radius_boost),
                            rlog_min=float(args.rlog_min),
                            rlog_max=float(args.rlog_max),
                            use_bridges=use_bridges,
                            tube_mode=str(args.tube_mode),
                            capsule_fill_mode=str(args.capsule_fill_mode),
                            char_close_radius=int(args.char_close_radius),
                            char_fill_recon_radius=int(args.char_fill_recon_radius),
                            word_close_radius=int(args.word_close_radius),
                            word_close_border_keep_px=int(args.word_close_border_keep_px),
                        )
                        a_fill_post = soft_fill_holes_reconstruct(
                            a_word_post, recon_radius=int(args.edge_fill_recon_radius)
                        )

                    # ✅ 用 post-topo 的 a_fill_post 来存图（别再用旧的 a_fill）
                    ff_rgba = torch.cat(
                        [torch.zeros(int(args.edge_res), int(args.edge_res), 3, device=device),
                        a_fill_post[0, 0].unsqueeze(-1)],
                        dim=-1
                    ).clamp(0, 1)
                    save_composite_rgba(ff_rgba, os.path.join(debug_dir, f"fill_after_topo_{it_end:04d}.png"))

                    # （可选但强烈建议）如果你希望 step2 cache / bundle 也严格是 post-topo：
                    # a_fill = a_fill_post
                    # a_word = a_word_post


        # optional: one extra self-collision cleanup immediately after topo writeback
        if bool(did_topo_writeback) and int(topo_post_selfcoll_steps) > 0:
            _sc_topo_ret = selfcoll_project_jointxy(
                models,
                W=int(args.W),
                H=int(args.H),
                gap_px=float(topo_post_selfcoll_gap_px),
                eps_px=float(topo_post_selfcoll_eps_px),
                lr=float(topo_post_selfcoll_lr),
                max_step_px=float(topo_post_selfcoll_max_step_px),
                proj_steps=int(topo_post_selfcoll_steps),
                l2_lam=float(topo_post_selfcoll_l2_lam),
                rlog_min=float(args.rlog_min),
                rlog_max=float(args.rlog_max),
                inv_damp_lam=float(topo_post_selfcoll_inv_damp_lam),
                pre_max_step=float(topo_post_selfcoll_pre_max_step),
                affine_sigma_soft=float(topo_post_selfcoll_affine_sigma_soft),
                affine_sigma_hard=float(topo_post_selfcoll_affine_sigma_hard),
            )
            print(
                f"[topo_post_selfcoll] it={int(it_end)} "
                f"max_pen_px={float(_sc_topo_ret.get('max_pen_px', 0.0)):.4f} "
                f"steps={int(_sc_topo_ret.get('steps_used', 0))} "
                f"min_sigma={float(_sc_topo_ret.get('min_sigma', 0.0)):.4f} "
                f"n_soft={int(_sc_topo_ret.get('n_soft', 0))} n_hard={int(_sc_topo_ret.get('n_hard', 0))}"
            )
            if int(selfcoll_log_every) != 0:
                with open(selfcoll_log_txt, "a", encoding="utf-8") as f:
                    f.write(
                        f"{int(it_end)},topo_post,{float(_sc_topo_ret.get('max_pen_px', 0.0)):.6f},"
                        f"{int(_sc_topo_ret.get('steps_used', 0))},{int(topo_post_selfcoll_steps)},"
                        f"{float(topo_post_selfcoll_gap_px):.6f},{float(topo_post_selfcoll_eps_px):.6f},"
                        f"{float(topo_post_selfcoll_lr):.6f},{float(topo_post_selfcoll_max_step_px):.6f},"
                        f"{float(topo_post_selfcoll_l2_lam):.6f},{float(topo_post_selfcoll_inv_damp_lam):.6g},"
                        f"{float(topo_post_selfcoll_pre_max_step):.6f},{float(topo_post_selfcoll_affine_sigma_soft):.6f},"
                        f"{float(topo_post_selfcoll_affine_sigma_hard):.6f},{float(_sc_topo_ret.get('min_sigma', 0.0)):.6f},"
                        f"{int(_sc_topo_ret.get('n_soft', 0))},{int(_sc_topo_ret.get('n_hard', 0))},"
                        f"{float(_sc_topo_ret.get('max_pre_step', 0.0)):.6f}\n"
                    )

        # ---- optional: finalize right after topo writeback (avoid going back to train) ----
        if (not did_final_export) and bool(getattr(args, "finalize_after_topo", True)) and bool(did_topo_writeback):
            min_it = int(getattr(args, "finalize_after_topo_min_it", -1))
            if min_it < 0:
                min_it = int(args.iters) - 1
            if int(it_end) >= int(min_it):
                final_dir = os.path.join(step2_cache_dir, "calligram_final")
                os.makedirs(final_dir, exist_ok=True)
                tag = f"{int(it_end):04d}"

                with torch.no_grad():
                    a_word_final, dbg_final = build_word_alpha_edge_res_fixednorm(
                        models,
                        W=int(args.W), H=int(args.H), edge_res=int(args.edge_res),
                        device=device, fixed_norm=fixed_norm,
                        samples_per_seg=int(args.samples_per_seg),
                        sigma=float(args.sigma),
                        chunk=int(args.chunk),
                        bridge_samples=int(args.bridge_samples),
                        radius_boost=float(args.radius_boost),
                        rlog_min=float(args.rlog_min),
                        rlog_max=float(args.rlog_max),
                        use_bridges=use_bridges,
                        tube_mode=str(args.tube_mode),
                        capsule_fill_mode=str(args.capsule_fill_mode),
                        char_close_radius=int(args.char_close_radius),
                        char_fill_recon_radius=int(args.char_fill_recon_radius),
                        word_close_radius=int(args.word_close_radius),
                        word_close_border_keep_px=int(args.word_close_border_keep_px),
                    )
                    a_fill_final = soft_fill_holes_reconstruct(
                        a_word_final, recon_radius=int(args.edge_fill_recon_radius)
                    )

                    # ------------------------------
                    # Post-topo VSD inputs (same sem definition as training)
                    # ------------------------------
                    try:
                        if bool(getattr(args, "dump_post_topo_vsd", True)):
                            if bool(args.outer_edge_only):
                                edge_full_final = outer_edge_from_alpha(a_fill_final, edge_px=int(args.edge_px))
                            else:
                                edge_full_final = edge_band_from_alpha(a_fill_final, edge_px=int(args.edge_px))
                            if float(args.edge_gain) > 0:
                                edge_full_final = torch.sigmoid((edge_full_final - float(args.edge_thr)) * float(args.edge_gain))

                            sem_proxy_fill_final, _ = _build_sem_proxy_fill_11RR(
                                a_fill_final,
                                dbg_final,
                                edge_res=int(args.edge_res),
                                args=args,
                            )
                            sem_alpha_final, _ = _build_sem_alpha_from_proxy_fill(
                                sem_proxy_fill_final,
                                args=args,
                                cond_sem_alpha=cond_sem_alpha,
                                straight_through=False,
                            )

                            sem_rgb_final = (1.0 - sem_alpha_final).repeat(1, 3, 1, 1).contiguous()
                            sem_rgba_final = torch.cat([
                                sem_rgb_final.squeeze(0).permute(1, 2, 0),
                                sem_alpha_final.squeeze(0).permute(1, 2, 0),
                            ], dim=-1)
                            save_composite_rgba(sem_rgba_final, os.path.join(final_dir, f"sem_post_topo_{tag}.png"))

                            proxy_sem_final_rgba = torch.cat([
                                torch.zeros(int(args.edge_res), int(args.edge_res), 3, device=device),
                                sem_proxy_fill_final[0, 0].unsqueeze(-1),
                            ], dim=-1).clamp(0.0, 1.0)
                            save_composite_rgba(proxy_sem_final_rgba, os.path.join(final_dir, f"sem_proxy_fill_post_topo_{tag}.png"))

                            torch.save({
                                "sem_rgb": sem_rgb_final.detach().cpu(),
                                "sem_alpha": sem_alpha_final.detach().cpu(),
                            }, os.path.join(final_dir, f"vsd_latents_post_topo_{tag}.pt"))

                            # HxW proxy fill for direct comparison with npz mask_fill_11HW
                            proxy_hw = a_fill_final
                            if int(args.edge_res) != int(args.W) or int(args.edge_res) != int(args.H):
                                proxy_hw = F.interpolate(proxy_hw, size=(int(args.H), int(args.W)), mode="bilinear", align_corners=False)
                            proxy_alpha = proxy_hw[0, 0].clamp(0.0, 1.0)
                            proxy_rgba = torch.cat([
                                torch.zeros(int(args.H), int(args.W), 3, device=device),
                                proxy_alpha.unsqueeze(-1),
                            ], dim=-1).clamp(0.0, 1.0)
                            save_composite_rgba(proxy_rgba, os.path.join(final_dir, f"proxy_fill_post_topo_{tag}.png"))
                    except Exception as e:
                        print(f"[post_topo_vsd_dump] failed at it_end={int(it_end)}: {type(e).__name__}: {e}")
                save_close_mask_viz(
                    models,
                    fixed_norm=fixed_norm,
                    a_close_11RR=a_word_final,
                    W=int(args.W),
                    H=int(args.H),
                    out_dir=final_dir,
                    tag=tag,
                )

                out_pt = os.path.join(final_dir, f"cache_{tag}.pt")
                export_step2_cache(
                    models,
                    chars,
                    used,
                    it=int(it_end),
                    a_fill_11RR=a_fill_final,
                    a_close_11RR=a_word_final,
                    fixed_norm=fixed_norm,
                    W=int(args.W),
                    H=int(args.H),
                    edge_res=int(args.edge_res),
                    rlog_min=float(args.rlog_min),
                    rlog_max=float(args.rlog_max),
                    out_pt_path=out_pt,
                    joint_xy0_list=joint_xy0_list,
                    save_extra_geom=True,
                )
                a_letters_list = None
                try:
                    if isinstance(dbg_final, dict):
                        a_letters_list = dbg_final.get("a_letters_list", None)
                except Exception:
                    a_letters_list = None
                out_npz = os.path.join(final_dir, f"calligram_bundle_{tag}.npz")
                export_calligram_bundle_npz(
                    models,
                    chars,
                    fixed_norm=fixed_norm,
                    W=int(args.W),
                    H=int(args.H),
                    edge_res=int(args.edge_res),
                    rlog_min=float(args.rlog_min),
                    rlog_max=float(args.rlog_max),
                    a_close_11RR=a_word_final,
                    a_fill_11RR=a_fill_final,
                    out_npz_path=out_npz,
                    a_letters_list=a_letters_list,
                    sep_band_px=int(getattr(args, "sep_band_px", 3)),
                    sep_band_thr=float(getattr(args, "sep_band_thr", 0.5)),
                )

                print(f"[finalize_after_topo] exported final bundle at it_end={int(it_end)} -> {final_dir}")
                did_final_export = True
                break
        loss_records.append(
            {
                "it": int(it_end),
                "loss": float(loss.detach().item()),
                "L_sem": float(L_sem.detach().item()),
                "L_r_prior": float(L_r_prior.detach().item()),
                "L_single": float(L_single.detach().item()),
                "L_single_conn": float(L_single_conn.detach().item()),
                "L_single_core": float(L_single_core.detach().item()),
                "L_overlap": float(L_overlap.detach().item()),
                "L_skel_point": float(L_skel_point.detach().item()),
                "L_keep_shape": float(L_keep_shape.detach().item()),
                "Lw_sem": float(Lw_sem.detach().item()),
                "Lw_r_prior": float(Lw_r_prior.detach().item()),
                "Lw_single_conn": float(Lw_single_conn.detach().item()),
                "Lw_single_core": float(Lw_single_core.detach().item()),
                "Lw_single_total": float(Lw_single_total.detach().item()),
                "Lw_overlap": float(Lw_overlap.detach().item()),
                "Lw_skel_point": float(Lw_skel_point.detach().item()),
                "Lw_keep_shape": float(Lw_keep_shape.detach().item()),
                "keep_shape_gate": float(keep_shape_gate),
                "keep_shape_used": float(keep_shape_stats.get("used", 0.0)),
                "keep_shape_penalty_mean": float(keep_shape_stats.get("penalty_mean", 0.0)),
                "keep_shape_w_ratio_min": float(keep_shape_stats.get("ratio_w_min", 0.0)),
                "keep_shape_h_ratio_min": float(keep_shape_stats.get("ratio_h_min", 0.0)),
                "keep_shape_area_ratio_min": float(keep_shape_stats.get("ratio_area_min", 0.0)),
                "keep_shape_aspect_ratio_min": float(keep_shape_stats.get("ratio_aspect_min", 0.0)),
                "keep_shape_aspect_ratio_max": float(keep_shape_stats.get("ratio_aspect_max", 0.0)),
                "img_delta": float(img_delta),
                "d_joint_xy": float(d_joint_xy),
                "d_translate": float(d_translate),
                "g_norm_L0": float(g_norm_L0),
                "g_norm_L1": float(g_norm_L1),
                "g_norm_L2": float(g_norm_L2),
                "g_norm_res": float(g_norm_res),
                "g_norm_r_res": float(g_norm_r_res),
                "g_ratio_L0": float(g_ratio_L0),
                "g_ratio_L1": float(g_ratio_L1),
                "g_ratio_L2": float(g_ratio_L2),
                "g_ratio_res": float(g_ratio_res),
                "vsd_proj_corr_px": float(vsd_proj_corr_px),
                "vsd_proj_edges": float(vsd_proj_edges),
                "vsd_proj_anti_fix": float(vsd_proj_anti),
                "vsd_proj_hole_active": float(vsd_proj_hole_loops_active),
                "vsd_proj_hole_corr_px": float(vsd_proj_hole_corr_norm),
            }
        )
        with open(loss_scale_log_txt, "a", encoding="utf-8") as f:
            f.write(
                f"{int(it_end)},{float(loss.detach().item()):.9g},"
                f"{float(args.w_sem):.9g},{float(L_sem.detach().item()):.9g},{float(Lw_sem.detach().item()):.9g},"
                f"{float(args.w_r_prior):.9g},{float(L_r_prior.detach().item()):.9g},{float(Lw_r_prior.detach().item()):.9g},"
                f"{float(args.w_single):.9g},{float(L_single_conn.detach().item()):.9g},{float(Lw_single_conn.detach().item()):.9g},"
                f"{float(getattr(args, 'w_single_core', 0.0)):.9g},{float(L_single_core.detach().item()):.9g},{float(Lw_single_core.detach().item()):.9g},"
                f"{float(getattr(args, 'w_overlap', 0.0)):.9g},{float(L_overlap.detach().item()):.9g},{float(Lw_overlap.detach().item()):.9g},"
                f"{float(getattr(args, 'w_skel_point', 0.0)):.9g},{float(L_skel_point.detach().item()):.9g},{float(Lw_skel_point.detach().item()):.9g},"
                f"{float(getattr(args, 'w_keep_shape', 0.0)):.9g},{float(keep_shape_gate):.9g},{float(L_keep_shape.detach().item()):.9g},{float(Lw_keep_shape.detach().item()):.9g},"
                f"{float(L_single.detach().item()):.9g},{float(Lw_single_total.detach().item()):.9g}\n"
            )

        if bool(keep_shape_log_enabled):
            _N_ks = int(abs(keep_shape_log_every))
            if _N_ks > 0 and ((int(it_end) == 1) or (int(it_end) % _N_ks == 0)):
                with open(keep_shape_log_txt, "a", encoding="utf-8") as f:
                    f.write(
                        f"{int(it_end)},{float(keep_shape_gate):.6f},{float(keep_shape_stats.get('used', 0.0)):.0f},"
                        f"{float(L_keep_shape.detach().item()):.6g},{float(keep_shape_stats.get('penalty_mean', 0.0)):.6g},"
                        f"{float(keep_shape_stats.get('ratio_w_mean', 0.0)):.6g},{float(keep_shape_stats.get('ratio_h_mean', 0.0)):.6g},"
                        f"{float(keep_shape_stats.get('ratio_area_mean', 0.0)):.6g},{float(keep_shape_stats.get('ratio_aspect_mean', 0.0)):.6g},"
                        f"{float(keep_shape_stats.get('ratio_w_min', 0.0)):.6g},{float(keep_shape_stats.get('ratio_h_min', 0.0)):.6g},"
                        f"{float(keep_shape_stats.get('ratio_area_min', 0.0)):.6g},{float(keep_shape_stats.get('ratio_aspect_min', 0.0)):.6g},"
                        f"{float(keep_shape_stats.get('ratio_aspect_max', 0.0)):.6g}\n"
                    )
        # early stop disabled: keep connectedness stats but never break training loop
        if bool(args.stop_when_connected) and bool(args.auto_close):
            if float(L_single_conn.detach().item()) <= float(args.auto_close_eps):
                ok_count += 1
            else:
                ok_count = 0
            if ok_count >= int(args.stop_patience):
                print(
                    f"[early stop disabled] connected for {ok_count} steps at it={it_end}, "
                    f"L_single_conn={float(L_single_conn.item()):.6g}; continue training"
                )
                ok_count = 0

        pbar.set_postfix(
            {
                "loss": float(loss.detach().item()),
                "L_sem": float(L_sem.detach().item()),
                "L_single": float(L_single.detach().item()),
                "L_skel": float(L_skel_point.detach().item()),
                "L_keep": float(L_keep_shape.detach().item()),
            }
        )

        if (it_end) % int(args.save_every) == 0:
            # print("s_box_ref", float(s_box_ref), "W", int(args.W))
            # print("s_box_orig", float(getattr(m, "s_box_orig", getattr(m, "s_box", -1.0))),
            #     "mask_res_src", float(getattr(m, "mask_res_src", -1.0)))
            # tidy.maybe_tidy(it, models, optimizer=optimizer, tidy_dir=tidy_dir)
            with torch.no_grad():
                sem_rgba = torch.cat(
                    [sem_rgb.squeeze(0).permute(1, 2, 0), sem_alpha.squeeze(0).permute(1, 2, 0)], dim=-1
                )
                save_composite_rgba(sem_rgba, os.path.join(blur_dir, f"sem_{it_end:04d}.png"))

                # debug: same sem canvas, but with a 2px red border for quick visual alignment checks
                debug_sem_rgba = sem_rgba.clone()
                _h = int(debug_sem_rgba.shape[0])
                _w = int(debug_sem_rgba.shape[1])
                _t = int(min(2, max(1, _h), max(1, _w)))
                debug_sem_rgba[:_t, :, 0] = 1.0
                debug_sem_rgba[:_t, :, 1] = 0.0
                debug_sem_rgba[:_t, :, 2] = 0.0
                debug_sem_rgba[:_t, :, 3] = 1.0
                debug_sem_rgba[_h - _t:, :, 0] = 1.0
                debug_sem_rgba[_h - _t:, :, 1] = 0.0
                debug_sem_rgba[_h - _t:, :, 2] = 0.0
                debug_sem_rgba[_h - _t:, :, 3] = 1.0
                debug_sem_rgba[:, :_t, 0] = 1.0
                debug_sem_rgba[:, :_t, 1] = 0.0
                debug_sem_rgba[:, :_t, 2] = 0.0
                debug_sem_rgba[:, :_t, 3] = 1.0
                debug_sem_rgba[:, _w - _t:, 0] = 1.0
                debug_sem_rgba[:, _w - _t:, 1] = 0.0
                debug_sem_rgba[:, _w - _t:, 2] = 0.0
                debug_sem_rgba[:, _w - _t:, 3] = 1.0
                save_composite_rgba(debug_sem_rgba, os.path.join(blur_dir, f"debug_sem_{it_end:04d}.png"))

                ef_rgba = torch.cat(
                    [torch.zeros(int(args.edge_res), int(args.edge_res), 3, device=device), edge_full[0, 0].unsqueeze(-1)],
                    dim=-1,
                ).clamp(0, 1)
                save_composite_rgba(ef_rgba, os.path.join(debug_dir, f"edge_full_{it_end:04d}.png"))

                ff_rgba = torch.cat(
                    [torch.zeros(int(args.edge_res), int(args.edge_res), 3, device=device), a_fill[0, 0].unsqueeze(-1)],
                    dim=-1,
                ).clamp(0, 1)
                save_composite_rgba(ff_rgba, os.path.join(debug_dir, f"fill_full_{it_end:04d}.png"))

                sem_proxy_rgba = torch.cat(
                    [torch.zeros(int(args.edge_res), int(args.edge_res), 3, device=device), sem_proxy_fill[0, 0].unsqueeze(-1)],
                    dim=-1,
                ).clamp(0, 1)
                save_composite_rgba(sem_proxy_rgba, os.path.join(debug_dir, f"sem_proxy_fill_{it_end:04d}.png"))

                # # ---------------- pre-word: harden -> (optional erode) -> region partition -> dump ----------------
                # try:
                #     if not bool(getattr(args, "no_preword_dump", False)):
                #         dump_preword_pack(
                #             out_dir=pre_word_dir,
                #             tag=f"{it_end:04d}",
                #             a_fill_11RR=a_fill,  # use filled mask for "occupied region"
                #             a_letters_list=dbg.get("a_letters_list", []),
                #             chars=chars,
                #             word_close_radius=int(args.word_close_radius),
                #             hard_thr=float(getattr(args, "preword_harden_thr", 0.5)),
                #             do_erode=bool(getattr(args, "preword_do_erode", False)),
                #             erode_r_override=int(getattr(args, "preword_erode_r", -1)),
                #             letter_thr=float(getattr(args, "preword_letter_thr", 0.5)),
                #             letter_dilate_px=int(getattr(args, "preword_letter_dilate_px", 2)),
                #         )
                # except Exception:
                #     pass
                if conn_map is not None:
                    conn = conn_map.clamp(0.0, 1.0)
                    conn_rgb = torch.zeros(int(args.sem_size), int(args.sem_size), 3, device=device)
                    conn_rgba = torch.cat([conn_rgb, conn[0, 0].unsqueeze(-1)], dim=-1)
                    save_composite_rgba(conn_rgba, os.path.join(debug_dir, f"conn_{it_end:04d}.png"))
                if sem_alpha_core is not None:
                    core_rgba = torch.cat(
                        [sem_rgb.squeeze(0).permute(1, 2, 0), sem_alpha_core.squeeze(0).permute(1, 2, 0)], dim=-1
                    )
                    save_composite_rgba(core_rgba, os.path.join(debug_dir, f"sem_core_{it_end:04d}.png"))
                if conn_core_map is not None:
                    conn_core = conn_core_map.clamp(0.0, 1.0)
                    conn_core_rgb = torch.zeros(int(args.sem_size), int(args.sem_size), 3, device=device)
                    conn_core_rgba = torch.cat([conn_core_rgb, conn_core[0, 0].unsqueeze(-1)], dim=-1)
                    save_composite_rgba(conn_core_rgba, os.path.join(debug_dir, f"conn_core_{it_end:04d}.png"))

                rgba_both, norm_both = R.render_outline_or_both_word_rgba(
                    models,
                    W=int(args.W),
                    H=int(args.H),
                    device=device,
                    mode="both",
                    spp=1,
                    seed=int(it),
                    max_poly_pts=256,
                    normalize_word=True,
                    margin=float(args.norm_margin_px),
                )
                save_composite_rgba(rgba_both, os.path.join(result_dir, f"both_{it_end:04d}.png"))

                rgba_both_fixed, norm_both_fixed = R.render_outline_or_both_word_rgba(
                    models,
                    W=int(args.W),
                    H=int(args.H),
                    device=device,
                    mode="both",
                    spp=1,
                    seed=int(it),
                    max_poly_pts=256,
                    normalize_word=False,
                    margin=float(args.norm_margin_px),
                    fixed_norm=fixed_norm,
                )
                save_composite_rgba(rgba_both_fixed, os.path.join(result_dir, f"both_fixed_{it_end:04d}.png"))

                # debug: print norm_both_fixed and compare it with fixed_norm
                # (用来定位 “fill_full≈skel 但 both_fixed 不像” 是否来自 normalize 口径不一致)
                try:
                    with torch.no_grad():
                        s_src, s_sN, s_dst = norm_both_fixed
                        f_src, f_sN, f_dst = fixed_norm
                        d_src = float(torch.norm((s_src - f_src).to(torch.float32)).item())
                        d_dst = float(torch.norm((s_dst - f_dst).to(torch.float32)).item())
                        d_sN  = float(s_sN) - float(f_sN)
                        print(
                            f"[norm_both_fixed][it={it_end}] "
                            f"sN={float(s_sN):.6g} (Δ{d_sN:+.3g})  "
                            f"|src-fixed|={d_src:.3g}px  |dst-fixed|={d_dst:.3g}px  "
                            f"src={s_src.detach().cpu().numpy()}  dst={s_dst.detach().cpu().numpy()}"
                        )
                except Exception as _e:
                    print(f"[norm_both_fixed][it={it_end}] (print failed: {_e})")
                # (proxy) 用 a_fill 直接生成一张“skel+radius 真正在优化的形状”图，保证与 sem/fixed_norm 一致
                proxy = a_fill
                if int(args.edge_res) != int(args.W) or int(args.edge_res) != int(args.H):
                    proxy = F.interpolate(
                        proxy, size=(int(args.H), int(args.W)),
                        mode="bilinear", align_corners=False
                    )
                proxy_alpha = proxy[0, 0].clamp(0.0, 1.0)  # (H,W)
                proxy_rgba = torch.cat(
                    [torch.zeros(int(args.H), int(args.W), 3, device=device), proxy_alpha.unsqueeze(-1)],
                    dim=-1
                ).clamp(0.0, 1.0)
                save_composite_rgba(proxy_rgba, os.path.join(result_dir, f"proxy_fill_{it_end:04d}.png"))

                combine_source = str(getattr(args, "combine_source", "capsule_over_proxy"))
                if combine_source == "proxy_fill":
                    combine_rgba = _overlay_blur_under_result(
                        proxy_rgba,
                        sem_alpha,
                        H=int(args.H),
                        W=int(args.W),
                        blur_opacity=float(args.combine_blur_opacity),
                        blur_gray=float(args.combine_blur_gray),
                        blur_outside_only=bool(int(args.combine_blur_outside_only)),
                    )
                elif combine_source == "both_fixed":
                    combine_rgba = _overlay_blur_under_result(
                        rgba_both_fixed,
                        sem_alpha,
                        H=int(args.H),
                        W=int(args.W),
                        blur_opacity=float(args.combine_blur_opacity),
                        blur_gray=float(args.combine_blur_gray),
                        blur_outside_only=bool(int(args.combine_blur_outside_only)),
                    )
                else:
                    capsule_word, _ = build_word_alpha_edge_res_fixednorm(
                        models,
                        W=int(args.W),
                        H=int(args.H),
                        edge_res=int(args.edge_res),
                        device=device,
                        fixed_norm=fixed_norm,
                        samples_per_seg=int(args.samples_per_seg),
                        sigma=float(args.sigma),
                        chunk=int(args.chunk),
                        bridge_samples=int(args.bridge_samples),
                        radius_boost=float(args.radius_boost),
                        rlog_min=float(args.rlog_min),
                        rlog_max=float(args.rlog_max),
                        use_bridges=use_bridges,
                        tube_mode="capsule",
                        capsule_fill_mode=str(args.capsule_fill_mode),
                        char_close_radius=0,
                        char_fill_recon_radius=0,
                        word_close_radius=0,
                        word_close_border_keep_px=0,
                    )
                    capsule = capsule_word
                    if int(args.edge_res) != int(args.W) or int(args.edge_res) != int(args.H):
                        capsule = F.interpolate(
                            capsule,
                            size=(int(args.H), int(args.W)),
                            mode="bilinear",
                            align_corners=False,
                        )
                    capsule_alpha = capsule[0, 0].clamp(0.0, 1.0)
                    capsule_rgba = torch.cat(
                        [torch.zeros(int(args.H), int(args.W), 3, device=device), capsule_alpha.unsqueeze(-1)],
                        dim=-1,
                    ).clamp(0.0, 1.0)
                    combine_rgba = _overlay_blur_under_result(
                        capsule_rgba,
                        a_fill,
                        H=int(args.H),
                        W=int(args.W),
                        blur_opacity=1.0,
                        blur_gray=float(args.combine_blur_gray),
                        blur_outside_only=False,
                    )
                save_composite_rgba(combine_rgba, os.path.join(combine_dir, f"combine_raw_{it_end:04d}.png"))
                with torch.no_grad():
                    print("[after norm] T0", models[0].translate.detach().cpu().numpy(),
                        "T1", models[1].translate.detach().cpu().numpy(),
                        "ΔT01", (models[1].translate-models[0].translate).norm().item())
                combine_rgba_overlay = _overlay_skel_on_combine_rgba(
                    combine_rgba,
                    models,
                    fixed_norm,  # IMPORTANT: combine_rgba/sem_alpha 都在 fixed_norm 空间
                    W=int(args.W),
                    H=int(args.H),
                    point_r=2,
                    line_w=1,
                )
                save_composite_rgba(combine_rgba_overlay, os.path.join(combine_dir, f"combine_{it_end:04d}.png"))

                # (A) skeleton-only image
                white = torch.ones((int(args.H), int(args.W), 4), device=device, dtype=torch.float32)
                white[..., 3] = 1.0
                skel_rgba = _overlay_skel_on_combine_rgba(
                    white,
                    models,
                    fixed_norm,
                    W=int(args.W),
                    H=int(args.H),
                    point_r=2,
                    line_w=1,
                )
                save_composite_rgba(skel_rgba, os.path.join(step2_cache_dir, f"skel_{it_end:04d}.png"))

                # (B) Step2 cache pt
                out_pt = os.path.join(pt_dir, f"cache_{it_end:04d}.pt")
                export_step2_cache(
                    models,
                    chars,
                    used,
                    it=int(it_end),
                    a_fill_11RR=a_fill,
                    a_close_11RR=a_word,
                    fixed_norm=fixed_norm,
                    W=int(args.W),
                    H=int(args.H),
                    edge_res=int(args.edge_res),
                    rlog_min=float(args.rlog_min),
                    rlog_max=float(args.rlog_max),
                    out_pt_path=out_pt,
                    # ✅ 关键：把“参数空间精确 ref”传进去，让 export 内部能写 delta(L2)
                    joint_xy0_list=joint_xy0_list,
                    save_extra_geom=True,
                )
                # (C) Unified NPZ snapshot with strict topo stage naming:
                # pre_topo_* is only for states before topo in this iteration;
                # if topo writeback happened, checkpoint export must use post_topo_*.
                _stage_npz_prefix = "post_topo_last_input" if bool(did_topo_writeback) else "pre_topo_last_input"
                out_npz = os.path.join(step2_cache_dir, f"{_stage_npz_prefix}_{it_end:04d}.npz")
                export_last_pre_topo_input_npz(
                    models=models,
                    chars=chars,
                    fixed_norm=fixed_norm,
                    mask_fill_11RR=a_fill,
                    mask_vsd_11RR=mask_vsd_11RR_snapshot if isinstance(mask_vsd_11RR_snapshot, torch.Tensor) else a_word,
                    mask_topo_target_11RR=_mask_topo_target_last if isinstance(_mask_topo_target_last, torch.Tensor) else None,
                    mask_topo_target_source=str(_mask_topo_target_last_src),
                    W=int(args.W),
                    H=int(args.H),
                    edge_res=int(args.edge_res),
                    samples_per_seg=int(args.samples_per_seg),
                    rlog_min=float(args.rlog_min),
                    rlog_max=float(args.rlog_max),
                    it_end=int(it_end),
                    topo_tag=f"checkpoint_{int(it_end):04d}",
                    out_npz_path=out_npz,
                )
                print(f"[checkpoint_npz] stage={'post_topo' if bool(did_topo_writeback) else 'pre_topo'} path={out_npz}")

                save_loss_curves_png(loss_dir=loss_dir, it_end=int(it_end), records=loss_records, window=0)

                if bool(args.use_l0l1l2) and isinstance(l0l1l2_logs, list) and len(l0l1l2_logs) > 0:
                    x = l0l1l2_logs[0]
                    rdbg = x.get("radius", None)
                    r_str = ""
                    if isinstance(rdbg, dict):
                        r_str = f" |r_res|={float(rdbg.get('norm_r_res',0.0)):.4g} |d_r|={float(rdbg.get('norm_d_r',0.0)):.4g}"
                    print(
                        "[L0/L1/L2] it=",
                        it_end,
                        "Nj=",
                        x.get("Nj", -1),
                        "edges_base=",
                        x.get("edges_base", -1),
                        "edges_aug=",
                        x.get("edges_aug", -1),
                        "added=",
                        x.get("edges_added", -1),
                        "|G|=",
                        f"{float(x.get('norm_G',0.0)):.4g}",
                        "|L0|=",
                        f"{float(x.get('norm_L0',0.0)):.4g}",
                        "|L1|=",
                        f"{float(x.get('norm_L1',0.0)):.4g}",
                        "|L2|=",
                        f"{float(x.get('norm_L2',0.0)):.4g}",
                        "|res|=",
                        f"{float(x.get('norm_res',0.0)):.4g}",
                        "a0(tx,ty,ls,th)=",
                        x.get("a0").detach().cpu().numpy() if isinstance(x.get("a0"), torch.Tensor) else x.get("a0"),
                        "a1(sx,sy)=",
                        x.get("a1").detach().cpu().numpy() if isinstance(x.get("a1"), torch.Tensor) else x.get("a1"),
                        r_str,
                    )

    # ✅ loop 后统一做 end summary（避免缩进错）
    summarize_L2_range_at_end(
        models,
        chars,
        init_joints_canvas,
        W=int(args.W),
        H=int(args.H),
        tag=f"it_end={int(it_end)}",
    )
    # ---- final bundle (always dump once if not already) ----
    if not did_final_export or it_end % 200 == 0:
        final_dir = os.path.join(step2_cache_dir, "calligram_final")
        os.makedirs(final_dir, exist_ok=True)
        tag = f"{int(it_end):04d}"
        with torch.no_grad():
            a_word_final, _ = build_word_alpha_edge_res_fixednorm(
                models,
                W=int(args.W), H=int(args.H), edge_res=int(args.edge_res),
                device=device, fixed_norm=fixed_norm,
                samples_per_seg=int(args.samples_per_seg),
                sigma=float(args.sigma),
                chunk=int(args.chunk),
                bridge_samples=int(args.bridge_samples),
                radius_boost=float(args.radius_boost),
                rlog_min=float(args.rlog_min),
                rlog_max=float(args.rlog_max),
                use_bridges=use_bridges,
                tube_mode=str(args.tube_mode),
                capsule_fill_mode=str(args.capsule_fill_mode),
                char_close_radius=int(args.char_close_radius),
                char_fill_recon_radius=int(args.char_fill_recon_radius),
                word_close_radius=int(args.word_close_radius),
                word_close_border_keep_px=int(args.word_close_border_keep_px),
            )
            a_fill_final = soft_fill_holes_reconstruct(
                a_word_final, recon_radius=int(args.edge_fill_recon_radius)
            )
        save_close_mask_viz(
            models,
            fixed_norm=fixed_norm,
            a_close_11RR=a_word_final,
            W=int(args.W),
            H=int(args.H),
            out_dir=final_dir,
            tag=tag,
        )
        out_npz = os.path.join(final_dir, f"calligram_bundle_{tag}.npz")
        export_calligram_bundle_npz(
            models,
            chars,
            fixed_norm=fixed_norm,
            W=int(args.W),
            H=int(args.H),
            edge_res=int(args.edge_res),
            rlog_min=float(args.rlog_min),
            rlog_max=float(args.rlog_max),
            a_close_11RR=a_word_final,
            a_fill_11RR=a_fill_final,
            out_npz_path=out_npz,
        )
        did_final_export = True
        print(f"[final_bundle] exported at it_end={int(it_end)} -> {final_dir}")

    print("Done.")
    print("  out_dir:", args.out_dir)

    # ---- final L0-fit + remove-L0 residual stats ----
    with torch.no_grad():
        Pt_list = []
        for m in models:
            Pt = m.joints_canvas(W=int(args.W), H=int(args.H)).detach().to(device=device)
            Pt_list.append(Pt)
        Pt_all = torch.cat(Pt_list, dim=0) if Pt_list else torch.zeros((0, 2), device=device)

        d_raw = (Pt_all - P0_all).norm(dim=1)

        # fit similarity: Pt ≈ s * P0 @ R + t
        s, Rm, t = fit_similarity_2d_umeyama(P0_all, Pt_all)

        # inverse-map Pt back to P0 frame => remove-L0
        Pt_noL0 = similarity_inverse_apply(Pt_all, s, Rm, t)
        d_noL0 = (Pt_noL0 - P0_all.to(dtype=torch.float64)).norm(dim=1).to(dtype=torch.float32)

        theta = math.degrees(math.atan2(float(Rm[1, 0].item()), float(Rm[0, 0].item())))
        print(
            f"[L0_FIT][it_end={int(it_end)}] scale={float(s.item()):.6f}  "
            f"theta_deg={theta:.4f}  tx={float(t[0,0].item()):.4f}px  ty={float(t[0,1].item()):.4f}px"
        )

        print_range_log("RAW_RANGE", int(it_end), d_raw)
        print_range_log("NO_L0_RANGE", int(it_end), d_noL0)

        print("[RAW_RANGE] per-char:")
        topk_chars_by_max_delta(chars, Nj_list, d_raw, k=6)

        print("[NO_L0_RANGE] per-char:")
        topk_chars_by_max_delta(chars, Nj_list, d_noL0, k=6)

    # per-char remove-L0
    with torch.no_grad():
        d_noL0_perchar = []
        off = 0
        for ch, Nj in zip(chars, Nj_list):
            X = P0_all[off : off + Nj]
            Y = Pt_all[off : off + Nj]
            off += Nj
            if Nj < 2:
                d_noL0_perchar.append((Y - X).norm(dim=1))
                continue
            s, Rm, t = fit_similarity_2d_umeyama(X, Y)
            Y_noL0 = similarity_inverse_apply(Y, s, Rm, t).to(dtype=torch.float32)
            d_noL0_perchar.append((Y_noL0 - X.to(dtype=torch.float32)).norm(dim=1))

        d_noL0_pc = torch.cat(d_noL0_perchar, dim=0) if d_noL0_perchar else torch.zeros((0,), device=device)
        print_range_log("NO_L0_PERCHAR_RANGE", int(it_end), d_noL0_pc)


if __name__ == "__main__":
    main()
