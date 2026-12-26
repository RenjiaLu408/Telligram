#!/usr/bin/env python3
import argparse
import colorsys
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from release_defaults import REGION_ASSIGNMENT_DEFAULTS


def _color_from_int_nonblack(k: int) -> Tuple[int, int, int]:
    """Deterministic vivid color (avoid black)."""
    k = int(k) & 0xFFFFFFFF
    k = (k * 1664525 + 1013904223) & 0xFFFFFFFF
    h = (k & 0xFFFF) / 65535.0
    k = (k * 1664525 + 1013904223) & 0xFFFFFFFF
    s = 0.72 + 0.24 * ((k & 0xFFFF) / 65535.0)
    k = (k * 1664525 + 1013904223) & 0xFFFFFFFF
    v = 0.68 + 0.28 * ((k & 0xFFFF) / 65535.0)
    r, g, b = colorsys.hsv_to_rgb(h, s, v)
    return int(r * 255), int(g * 255), int(b * 255)


def _softmax(logits: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    m = logits.max(axis=0, keepdims=True)
    e = np.exp(logits - m)
    return e / (e.sum(axis=0, keepdims=True) + eps)


def _load_capsules(pre_topo_npz: Path) -> Tuple[int, int, int, List[str], List[Dict[str, np.ndarray]]]:
    z = np.load(pre_topo_npz, allow_pickle=True)
    src_w = int(np.array(z["W"]).item())
    src_h = int(np.array(z["H"]).item())
    edge_res = int(np.array(z["edge_res"]).item()) if "edge_res" in z else src_w

    if "chars" in z:
        chars = [str(x) for x in np.array(z["chars"]).tolist()]
    else:
        chars = []

    if "skel_K" in z:
        k_count = int(np.array(z["skel_K"]).item())
    else:
        k_count = 0
        while f"skel_P_edge_{k_count:03d}" in z:
            k_count += 1

    parts: List[Dict[str, np.ndarray]] = []
    for k in range(k_count):
        p_key = f"skel_P_edge_{k:03d}"
        g_key = f"skel_G_edge_{k:03d}"
        r_key = f"skel_R_edge_{k:03d}"
        if p_key not in z:
            continue

        p = np.asarray(z[p_key], dtype=np.float32).reshape(-1, 2)
        if g_key in z and np.asarray(z[g_key]).size > 0:
            e = np.asarray(z[g_key], dtype=np.int32).reshape(-1, 2)
        else:
            n = p.shape[0]
            if n >= 2:
                e = np.stack(
                    [np.arange(0, n - 1, dtype=np.int32), np.arange(1, n, dtype=np.int32)],
                    axis=1,
                )
            else:
                e = np.zeros((0, 2), dtype=np.int32)

        if r_key in z:
            r = np.asarray(z[r_key], dtype=np.float32).reshape(-1)
            if r.shape[0] != p.shape[0]:
                if r.shape[0] < p.shape[0]:
                    pad = np.full((p.shape[0] - r.shape[0],), float(np.median(r) if r.size else 1.0), dtype=np.float32)
                    r = np.concatenate([r, pad], axis=0)
                else:
                    r = r[: p.shape[0]]
        else:
            r = np.ones((p.shape[0],), dtype=np.float32)

        parts.append({"P": p, "E": e, "R": r})

    if len(chars) < len(parts):
        for i in range(len(chars), len(parts)):
            chars.append(f"char{i}")
    chars = chars[: len(parts)]

    return src_w, src_h, edge_res, chars, parts


def _min_norm_dist_to_capsules(
    xy: np.ndarray,
    p: np.ndarray,
    e: np.ndarray,
    r: np.ndarray,
    radius_floor_px: float,
) -> np.ndarray:
    """
    Return min over capsules: distance(point, segment) / radius_interp.
    xy: (N,2), p:(M,2), e:(L,2), r:(M,)
    """
    n = xy.shape[0]
    best = np.full((n,), np.inf, dtype=np.float32)
    x = xy[:, 0]
    y = xy[:, 1]

    if e.size == 0:
        # Fallback to point capsules.
        for i in range(p.shape[0]):
            dx = x - float(p[i, 0])
            dy = y - float(p[i, 1])
            d = np.hypot(dx, dy)
            rr = max(float(r[i]), radius_floor_px)
            best = np.minimum(best, d / rr)
        return best

    for ab in e:
        ia = int(ab[0])
        ib = int(ab[1])
        if not (0 <= ia < p.shape[0] and 0 <= ib < p.shape[0]):
            continue
        if ia == ib:
            continue
        ax, ay = float(p[ia, 0]), float(p[ia, 1])
        bx, by = float(p[ib, 0]), float(p[ib, 1])
        ra = float(r[ia])
        rb = float(r[ib])

        vx = bx - ax
        vy = by - ay
        vv = vx * vx + vy * vy
        if vv <= 1e-10:
            dx = x - ax
            dy = y - ay
            d = np.hypot(dx, dy)
            rr = max(0.5 * (ra + rb), radius_floor_px)
            best = np.minimum(best, d / rr)
            continue

        t = ((x - ax) * vx + (y - ay) * vy) / vv
        t = np.clip(t, 0.0, 1.0)
        px = ax + t * vx
        py = ay + t * vy
        d = np.hypot(x - px, y - py)
        rr = ra + t * (rb - ra)
        rr = np.maximum(rr, radius_floor_px)
        best = np.minimum(best, d / rr)

    # Also include node spheres, avoid missing near loose joints.
    for i in range(p.shape[0]):
        dx = x - float(p[i, 0])
        dy = y - float(p[i, 1])
        d = np.hypot(dx, dy)
        rr = max(float(r[i]), radius_floor_px)
        best = np.minimum(best, d / rr)

    return best


def _build_unary_logits_on_fg(
    fg_xy: np.ndarray,
    parts: List[Dict[str, np.ndarray]],
    sx: float,
    sy: float,
    tau: float,
    radius_floor_px: float,
) -> np.ndarray:
    """Return logits on foreground only, shape (K, N_fg)."""
    k_count = len(parts)
    n_fg = fg_xy.shape[0]
    logits = np.full((k_count, n_fg), -1e6, dtype=np.float32)
    radius_scale = 0.5 * (float(sx) + float(sy))
    tau_safe = max(float(tau), 1e-6)

    for k, item in enumerate(parts):
        p = np.asarray(item["P"], dtype=np.float32).copy()
        e = np.asarray(item["E"], dtype=np.int32)
        r = np.asarray(item["R"], dtype=np.float32).copy()
        if p.size == 0:
            continue

        p[:, 0] *= float(sx)
        p[:, 1] *= float(sy)
        r *= float(radius_scale)
        d_norm = _min_norm_dist_to_capsules(
            xy=fg_xy,
            p=p,
            e=e,
            r=r,
            radius_floor_px=float(radius_floor_px),
        )
        logits[k, :] = -d_norm / tau_safe

    return logits


def _meanfield_smooth_labels(
    fg: np.ndarray,
    unary_logits_fg: np.ndarray,
    ys: np.ndarray,
    xs: np.ndarray,
    iters: int,
    sigma: float,
    unary_weight: float,
    smooth_weight: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (labels_full, probs_full)."""
    h, w = fg.shape
    k_count, _ = unary_logits_fg.shape
    eps = 1e-8

    probs_fg = _softmax(unary_logits_fg, eps=eps)
    probs_full = np.zeros((k_count, h, w), dtype=np.float32)
    probs_full[:, ys, xs] = probs_fg
    fg_f = fg.astype(np.float32)

    sigma_safe = max(float(sigma), 1e-6)
    den = ndi.gaussian_filter(fg_f, sigma=sigma_safe, mode="nearest") + eps

    uw = float(unary_weight)
    sw = float(smooth_weight)

    for _ in range(max(0, int(iters))):
        smooth_full = np.zeros_like(probs_full)
        for k in range(k_count):
            num = ndi.gaussian_filter(probs_full[k] * fg_f, sigma=sigma_safe, mode="nearest")
            smooth_full[k] = num / den
        smooth_fg = np.clip(smooth_full[:, ys, xs], eps, 1.0)
        logits_fg = uw * unary_logits_fg + sw * np.log(smooth_fg)
        probs_fg = _softmax(logits_fg, eps=eps)
        probs_full.fill(0.0)
        probs_full[:, ys, xs] = probs_fg

    labels = np.full((h, w), -1, dtype=np.int32)
    labels[ys, xs] = np.argmax(probs_fg, axis=0).astype(np.int32)
    return labels, probs_full


def _cleanup_small_islands(
    labels: np.ndarray,
    fg: np.ndarray,
    min_area: int,
    passes: int,
) -> Tuple[np.ndarray, int]:
    h, w = labels.shape
    assert fg.shape == (h, w)
    st = np.ones((3, 3), dtype=bool)
    total_reassigned = 0
    k_count = int(labels[fg].max()) + 1 if fg.any() else 0

    for _ in range(max(0, int(passes))):
        changed_this_pass = 0
        for k in range(k_count):
            comp, ncomp = ndi.label((labels == k) & fg, structure=st)
            if ncomp <= 0:
                continue
            sizes = np.bincount(comp.ravel())
            for cid in range(1, ncomp + 1):
                area = int(sizes[cid]) if cid < sizes.shape[0] else 0
                if area <= 0 or area >= int(min_area):
                    continue
                cmask = comp == cid
                ring = ndi.binary_dilation(cmask, structure=st) & fg & (~cmask)
                if ring.any():
                    nb = labels[ring]
                    vals, cnt = np.unique(nb, return_counts=True)
                    ord_idx = np.argsort(-cnt)
                    target = int(vals[ord_idx[0]])
                    if target == k and len(ord_idx) > 1:
                        target = int(vals[ord_idx[1]])
                else:
                    target = (k + 1) % max(k_count, 1)
                labels[cmask] = target
                changed_this_pass += area
        total_reassigned += changed_this_pass
        if changed_this_pass == 0:
            break

    return labels, int(total_reassigned)


def _label_boundary(fg: np.ndarray, labels: np.ndarray) -> np.ndarray:
    b = np.zeros_like(fg, dtype=bool)
    # Horizontal neighbors.
    neq = labels[:, 1:] != labels[:, :-1]
    b[:, 1:] |= neq
    b[:, :-1] |= neq
    # Vertical neighbors.
    neq = labels[1:, :] != labels[:-1, :]
    b[1:, :] |= neq
    b[:-1, :] |= neq
    return b & fg


def main() -> None:
    ap = argparse.ArgumentParser(description="Smooth capsule-based full assignment of mask foreground pixels to letters.")
    ap.add_argument("--base_mask", type=str, required=True, help="Binary/gray mask image; white region will be assigned.")
    ap.add_argument("--pre_topo_npz", type=str, required=True, help="pre_topo_last_input_xxxx.npz")
    ap.add_argument("--output_dir", type=str, required=True)
    ap.add_argument("--threshold", type=int, default=127)

    # Energy / smoothing controls.
    ap.add_argument("--tau", type=float, default=0.16, help="Unary temperature for normalized capsule distance.")
    ap.add_argument("--mf_iters", type=int, default=20)
    ap.add_argument("--mf_sigma", type=float, default=2.2)
    ap.add_argument("--mf_unary_weight", type=float, default=1.0)
    ap.add_argument("--mf_smooth_weight", type=float, default=2.4)
    ap.add_argument("--radius_floor_px", type=float, default=1.0)

    # Cleanup controls.
    ap.add_argument("--cleanup_min_area", type=int, default=96)
    ap.add_argument("--cleanup_passes", type=int, default=2)
    ap.set_defaults(**REGION_ASSIGNMENT_DEFAULTS)
    args = ap.parse_args()

    base_mask = Path(args.base_mask)
    pre_topo_npz = Path(args.pre_topo_npz)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not base_mask.exists():
        raise FileNotFoundError(f"base_mask not found: {base_mask}")
    if not pre_topo_npz.exists():
        raise FileNotFoundError(f"pre_topo npz not found: {pre_topo_npz}")

    base_u8 = np.asarray(Image.open(base_mask).convert("L"), dtype=np.uint8)
    fg = base_u8 >= int(args.threshold)
    h, w = fg.shape
    ys, xs = np.where(fg)
    if ys.size == 0:
        raise RuntimeError(f"No foreground pixels after threshold={args.threshold}: {base_mask}")
    fg_xy = np.stack([xs.astype(np.float32), ys.astype(np.float32)], axis=1)

    src_w, src_h, edge_res, chars, parts = _load_capsules(pre_topo_npz)
    if len(parts) == 0:
        raise RuntimeError(f"No skeleton capsules found in: {pre_topo_npz}")

    sx = float(w) / float(src_w)
    sy = float(h) / float(src_h)

    unary_logits_fg = _build_unary_logits_on_fg(
        fg_xy=fg_xy,
        parts=parts,
        sx=sx,
        sy=sy,
        tau=float(args.tau),
        radius_floor_px=float(args.radius_floor_px),
    )

    labels, probs_full = _meanfield_smooth_labels(
        fg=fg,
        unary_logits_fg=unary_logits_fg,
        ys=ys,
        xs=xs,
        iters=int(args.mf_iters),
        sigma=float(args.mf_sigma),
        unary_weight=float(args.mf_unary_weight),
        smooth_weight=float(args.mf_smooth_weight),
    )

    labels, reassigned = _cleanup_small_islands(
        labels=labels,
        fg=fg,
        min_area=int(args.cleanup_min_area),
        passes=int(args.cleanup_passes),
    )

    k_count = len(parts)
    per_counts: List[int] = []
    for k in range(k_count):
        per_counts.append(int(np.sum((labels == k) & fg)))

    # Confidence / margin (before cleanup) for diagnosis.
    probs_fg = probs_full[:, ys, xs]
    top2 = np.partition(probs_fg, -2, axis=0)[-2:, :]
    margin = (top2[1] - top2[0]).astype(np.float32)
    margin_map = np.zeros((h, w), dtype=np.float32)
    margin_map[ys, xs] = margin
    margin_u8 = np.clip(np.round(255.0 * margin_map), 0, 255).astype(np.uint8)

    # Color map.
    color = np.zeros((h, w, 3), dtype=np.uint8)
    palette = np.array([_color_from_int_nonblack(i + 1) for i in range(k_count)], dtype=np.uint8)
    valid = fg & (labels >= 0)
    color[valid] = palette[labels[valid]]

    base_rgb = np.stack([base_u8, base_u8, base_u8], axis=-1)
    overlay = base_rgb.copy()
    alpha = 0.62
    overlay[valid] = np.clip((1.0 - alpha) * base_rgb[valid] + alpha * color[valid], 0, 255).astype(np.uint8)

    boundary = _label_boundary(fg, labels)
    boundary_vis = base_rgb.copy()
    boundary_vis[boundary] = np.array([255, 64, 64], dtype=np.uint8)

    # Outputs.
    np.savez_compressed(
        out_dir / "managed_smooth_capsule_regions_label_map.npz",
        label_map=labels.astype(np.int16),
        foreground_mask=fg.astype(np.uint8),
        margin=margin_map.astype(np.float32),
    )
    Image.fromarray(color, mode="RGB").save(out_dir / "managed_smooth_capsule_regions_color.png")
    Image.fromarray(overlay, mode="RGB").save(out_dir / "managed_smooth_capsule_regions_overlay_on_mask.png")
    Image.fromarray(boundary_vis, mode="RGB").save(out_dir / "managed_smooth_capsule_regions_boundary_on_mask.png")
    Image.fromarray(margin_u8, mode="L").save(out_dir / "managed_smooth_capsule_regions_margin.png")

    for k in range(k_count):
        ch = chars[k] if k < len(chars) else f"{k}"
        m = ((labels == k) & fg).astype(np.uint8) * 255
        Image.fromarray(m, mode="L").save(out_dir / f"letter_{k:02d}_{ch}_managed_smooth_capsule_region.png")

    meta = {
        "base_mask": str(base_mask.resolve()),
        "pre_topo_npz": str(pre_topo_npz.resolve()),
        "output_dir": str(out_dir.resolve()),
        "base_size": [int(w), int(h)],
        "source_wh": [int(src_w), int(src_h)],
        "source_edge_res": int(edge_res),
        "num_letters": int(k_count),
        "chars": chars,
        "foreground_pixels": int(ys.size),
        "assigned_pixels": int(np.sum(valid)),
        "per_letter_pixels": per_counts,
        "algorithm": {
            "assignment_metric": "capsule normalized distance (distance_to_segment / radius_interp)",
            "inference": "mean-field style soft assignment with Gaussian-normalized spatial smoothing",
            "cleanup": "small connected-component reassignment by neighborhood majority",
            "tau": float(args.tau),
            "mf_iters": int(args.mf_iters),
            "mf_sigma": float(args.mf_sigma),
            "mf_unary_weight": float(args.mf_unary_weight),
            "mf_smooth_weight": float(args.mf_smooth_weight),
            "radius_floor_px": float(args.radius_floor_px),
            "cleanup_min_area": int(args.cleanup_min_area),
            "cleanup_passes": int(args.cleanup_passes),
        },
        "cleanup_reassigned_pixels": int(reassigned),
    }
    with open(out_dir / "managed_smooth_capsule_regions_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"[done] base_mask={base_mask}")
    print(f"[done] pre_topo_npz={pre_topo_npz}")
    print(f"[done] output_dir={out_dir}")
    print(f"[done] source_wh={src_w}x{src_h}, target_wh={w}x{h}")
    print(f"[done] foreground={int(ys.size)} assigned={int(np.sum(valid))}")
    print(f"[done] cleanup_reassigned_pixels={int(reassigned)}")
    print(f"[done] per_letter_pixels={per_counts}")


if __name__ == "__main__":
    main()
