#!/usr/bin/env python3
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.interpolate import splprep, splev
from scipy.ndimage import (
    binary_erosion,
    binary_fill_holes,
    distance_transform_cdt,
    distance_transform_edt,
    gaussian_filter,
    label,
    zoom,
)
from skimage.measure import find_contours


def load_rgba(path: Path) -> tuple[np.ndarray, np.ndarray]:
    arr = np.array(Image.open(path).convert("RGBA"), dtype=np.uint8)
    return arr[..., :3], arr[..., 3]


def load_mask_binary(path: Path, white_thresh: int) -> np.ndarray:
    gray = np.array(Image.open(path).convert("L"), dtype=np.uint8)
    return gray >= int(white_thresh)


def color_mask(rgb: np.ndarray, alpha: np.ndarray, sat_delta: int, min_value: int, min_alpha: int) -> np.ndarray:
    r = rgb[..., 0].astype(np.int16)
    g = rgb[..., 1].astype(np.int16)
    b = rgb[..., 2].astype(np.int16)
    maxc = np.maximum(np.maximum(r, g), b)
    minc = np.minimum(np.minimum(r, g), b)
    return ((maxc - minc) >= sat_delta) & (maxc >= min_value) & (alpha >= min_alpha)


def save_rgb(path: Path, arr: np.ndarray):
    Image.fromarray(arr, mode="RGB").save(path)


def save_rgba(path: Path, rgb: np.ndarray, alpha_mask: np.ndarray):
    rgba = np.zeros((rgb.shape[0], rgb.shape[1], 4), dtype=np.uint8)
    rgba[..., :3] = rgb
    rgba[..., 3] = np.where(alpha_mask, 255, 0).astype(np.uint8)
    Image.fromarray(rgba, mode="RGBA").save(path)


def remove_small_islands(mask: np.ndarray, min_area: int) -> np.ndarray:
    if min_area <= 0 or not np.any(mask):
        return mask.astype(bool)
    lbl, nc = label(mask.astype(bool))
    out = np.zeros_like(mask, dtype=bool)
    for idx in range(1, int(nc) + 1):
        comp = lbl == idx
        if int(np.sum(comp)) >= int(min_area):
            out |= comp
    return out


def _parse_combine_groups(raw_groups: list[str], n_inputs: int) -> list[list[int]]:
    groups: list[list[int]] = []
    used: set[int] = set()

    for raw in raw_groups:
        parts = [s.strip() for s in str(raw).split(",") if s.strip()]
        if len(parts) < 2:
            raise ValueError(f"--combine expects at least two 1-based input indices, got: {raw}")
        grp = [int(v) - 1 for v in parts]
        for idx in grp:
            if idx < 0 or idx >= n_inputs:
                raise ValueError(f"--combine index out of range for {n_inputs} inputs: {idx + 1}")
            if idx in used:
                raise ValueError(f"input index used by multiple --combine groups: {idx + 1}")
            used.add(idx)
        groups.append(grp)

    for idx in range(n_inputs):
        if idx not in used:
            groups.append([idx])
    return groups


def _load_group_source(
    paths: list[Path],
    input_kind: str,
    sat_delta: int,
    min_value: int,
    min_alpha: int,
    mask_white_thresh: int,
    mask_rgb: tuple[int, int, int],
    mask_min_island_area: int,
) -> tuple[np.ndarray, np.ndarray]:
    if str(input_kind) == "mask":
        first_mask = load_mask_binary(paths[0], white_thresh=mask_white_thresh)
        h, w = first_mask.shape
        out_rgb = np.zeros((h, w, 3), dtype=np.uint8)
        out_rgb[..., 0] = int(mask_rgb[0])
        out_rgb[..., 1] = int(mask_rgb[1])
        out_rgb[..., 2] = int(mask_rgb[2])
        out_mask = np.zeros((h, w), dtype=bool)
        for p in paths:
            m = load_mask_binary(p, white_thresh=mask_white_thresh)
            if m.shape != (h, w):
                raise ValueError(f"Image size mismatch in combined group: {p}")
            out_mask |= m
        out_mask = remove_small_islands(out_mask, min_area=int(mask_min_island_area))
        return out_rgb, out_mask

    rgb0, alpha0 = load_rgba(paths[0])
    out_rgb = np.zeros_like(rgb0)
    out_mask = np.zeros_like(alpha0, dtype=bool)
    for p in paths:
        rgb, alpha = load_rgba(p)
        if rgb.shape != rgb0.shape or alpha.shape != alpha0.shape:
            raise ValueError(f"Image size mismatch in combined group: {p}")
        m = color_mask(rgb, alpha, sat_delta=sat_delta, min_value=min_value, min_alpha=min_alpha)
        out_rgb[m] = rgb[m]
        out_mask |= m
    return out_rgb, out_mask


def apply_min_gap(candidate: np.ndarray, occupied: np.ndarray, min_gap_px: float) -> np.ndarray:
    if min_gap_px <= 0 or not occupied.any():
        return candidate
    dist8 = distance_transform_cdt(~occupied, metric="chessboard")
    gap_i = int(np.ceil(float(min_gap_px)))
    return candidate & (dist8 > gap_i)


def erode_mask(mask: np.ndarray, erode_px: int) -> np.ndarray:
    if erode_px <= 0 or not mask.any():
        return mask
    out = binary_erosion(mask, structure=np.ones((3, 3), dtype=bool), iterations=int(erode_px), border_value=0)
    return out.astype(bool)


def paint_with_nearest_source_color(
    canvas: np.ndarray,
    out_mask: np.ndarray,
    src_rgb: np.ndarray,
    src_mask: np.ndarray,
):
    if not out_mask.any():
        return

    direct = out_mask & src_mask
    if direct.any():
        canvas[direct] = src_rgb[direct]

    expanded = out_mask & (~src_mask)
    if not expanded.any() or not src_mask.any():
        return

    _, (iy, ix) = distance_transform_edt(~src_mask, return_indices=True)
    ey, ex = np.where(expanded)
    ny = iy[ey, ex]
    nx = ix[ey, ex]
    canvas[ey, ex] = src_rgb[ny, nx]


def _smooth_component_with_sdf(comp: np.ndarray, sigma: float, preserve_area: bool) -> np.ndarray:
    if sigma <= 0 or not comp.any():
        return comp

    filled = binary_fill_holes(comp)
    sdf = distance_transform_edt(filled) - distance_transform_edt(~filled)
    sdf_blur = gaussian_filter(sdf.astype(np.float32), sigma=sigma)

    if not preserve_area:
        return sdf_blur >= 0.0

    target_area = int(filled.sum())
    if target_area <= 0:
        return np.zeros_like(comp, dtype=bool)

    flat = sdf_blur.ravel()
    if target_area >= flat.size:
        return np.ones_like(comp, dtype=bool)

    kth = np.partition(flat, flat.size - target_area)[flat.size - target_area]
    return sdf_blur >= kth


def smooth_mask_sdf(mask: np.ndarray, sigma: float, preserve_area: bool = True) -> np.ndarray:
    if sigma <= 0 or not mask.any():
        return mask

    out = np.zeros_like(mask, dtype=bool)
    comp_labels, n_comp = label(mask)
    if n_comp == 0:
        return mask

    pad = int(np.ceil(3.0 * sigma)) + 2
    h, w = mask.shape

    for idx in range(1, n_comp + 1):
        ys, xs = np.where(comp_labels == idx)
        if ys.size == 0:
            continue
        y0 = max(0, int(ys.min()) - pad)
        y1 = min(h, int(ys.max()) + 1 + pad)
        x0 = max(0, int(xs.min()) - pad)
        x1 = min(w, int(xs.max()) + 1 + pad)

        local = comp_labels[y0:y1, x0:x1] == idx
        local_smoothed = _smooth_component_with_sdf(local, sigma=sigma, preserve_area=preserve_area)
        out[y0:y1, x0:x1] |= local_smoothed

    return out


def _depth_of_contour(contour_idx: int, hierarchy: np.ndarray) -> int:
    depth = 0
    p = hierarchy[0, contour_idx, 3]
    while p != -1:
        depth += 1
        p = hierarchy[0, p, 3]
    return depth


def _dedup_seq_points(points: np.ndarray) -> np.ndarray:
    if points.shape[0] <= 1:
        return points.astype(np.float32)
    dedup = [points[0]]
    for p in points[1:]:
        if p[0] != dedup[-1][0] or p[1] != dedup[-1][1]:
            dedup.append(p)
    return np.asarray(dedup, dtype=np.float32)


def _fit_closed_spline_float(points: np.ndarray, smooth_strength: float, sample_factor: float) -> np.ndarray:
    points = _dedup_seq_points(points)
    if points.shape[0] < 8:
        return points

    x = points[:, 0]
    y = points[:, 1]
    smooth_s = max(0.0, float(smooth_strength)) * float(points.shape[0])

    try:
        tck, _ = splprep([x, y], s=smooth_s, per=True)
    except Exception:
        return points

    n_samples = max(64, int(round(points.shape[0] * max(1.0, sample_factor))))
    u_new = np.linspace(0.0, 1.0, num=n_samples, endpoint=False)
    x_new, y_new = splev(u_new, tck)
    return np.stack([x_new, y_new], axis=1).astype(np.float32)


def _fit_closed_spline(points: np.ndarray, smooth_strength: float, sample_factor: float) -> np.ndarray:
    fit = _fit_closed_spline_float(points, smooth_strength, sample_factor)
    return np.round(fit).astype(np.int32)


def _resample_closed_polyline(points: np.ndarray, n_out: int) -> np.ndarray:
    pts = points.astype(np.float32)
    if pts.shape[0] <= 1 or n_out <= 1:
        return np.repeat(pts[:1], max(1, n_out), axis=0)
    p2 = np.vstack([pts, pts[:1]])
    seg = np.linalg.norm(p2[1:] - p2[:-1], axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(s[-1])
    if total <= 1e-6:
        return np.repeat(pts[:1], n_out, axis=0)
    t = np.linspace(0.0, total, num=n_out, endpoint=False)
    x = np.interp(t, s, p2[:, 0])
    y = np.interp(t, s, p2[:, 1])
    return np.stack([x, y], axis=1).astype(np.float32)


def _constrain_fitted_points_min_width_global(
    fitted: np.ndarray,
    reference: np.ndarray,
    src_mask: np.ndarray,
    w: int,
    h: int,
    is_hole: bool | None,
    inset_px: float,
) -> np.ndarray:
    if fitted.shape[0] == 0 or inset_px < 0:
        return fitted

    sdf = distance_transform_edt(src_mask) - distance_transform_edt(~src_mask)
    ref = _resample_closed_polyline(reference, fitted.shape[0])
    out = fitted.copy()
    inset = float(max(0.0, inset_px))

    def sdf_val(pt_xy: np.ndarray) -> float:
        x = int(np.clip(np.round(pt_xy[0]), 0, w - 1))
        y = int(np.clip(np.round(pt_xy[1]), 0, h - 1))
        return float(sdf[y, x])

    def is_safe(pt_xy: np.ndarray) -> bool:
        v = sdf_val(pt_xy)
        if is_hole is None:
            return abs(v) <= inset
        if is_hole:
            return v >= -inset
        return v <= inset

    for i in range(out.shape[0]):
        q = out[i]
        if is_safe(q):
            continue
        p = ref[i]
        best = None
        lo, hi = 0.0, 1.0
        for _ in range(16):
            mid = 0.5 * (lo + hi)
            c = q * (1.0 - mid) + p * mid
            if is_safe(c):
                best = c
                hi = mid
            else:
                lo = mid
        out[i] = best if best is not None else p
    return out


def _constrain_fitted_points_gap_global(
    fitted: np.ndarray,
    reference: np.ndarray,
    occupied: np.ndarray,
    w: int,
    h: int,
    gap_px: float,
) -> np.ndarray:
    if fitted.shape[0] == 0 or gap_px <= 0 or (not np.any(occupied)):
        return fitted

    dist8 = distance_transform_cdt(~occupied, metric="chessboard")
    gap_i = int(np.ceil(float(gap_px)))
    ref = _resample_closed_polyline(reference, fitted.shape[0])
    out = fitted.copy()

    def is_safe(pt_xy: np.ndarray) -> bool:
        x = int(np.clip(np.round(pt_xy[0]), 0, w - 1))
        y = int(np.clip(np.round(pt_xy[1]), 0, h - 1))
        return int(dist8[y, x]) > gap_i

    for i in range(out.shape[0]):
        q = out[i]
        if is_safe(q):
            continue
        p = ref[i]
        best = None
        lo, hi = 0.0, 1.0
        for _ in range(14):
            mid = 0.5 * (lo + hi)
            c = q * (1.0 - mid) + p * mid
            if is_safe(c):
                best = c
                hi = mid
            else:
                lo = mid
        out[i] = best if best is not None else p
    return out


def _svg_paths_from_smoothed_mask(
    mask: np.ndarray,
    spline_smooth: float,
    sample_factor: float,
    min_hole_area: float,
    preserve_min_width: bool,
    max_inset_px: float,
    occupied: np.ndarray | None = None,
    min_gap_px: float = 0.0,
    sdf_upscale: float = 6.0,
) -> list[str]:
    if not np.any(mask):
        return []
    h, w = mask.shape
    work = np.asarray(mask, dtype=bool)
    sdf = distance_transform_edt(work) - distance_transform_edt(~work)
    upscale = float(max(2.0, sdf_upscale))
    sdf_up = zoom(sdf.astype(np.float32), zoom=upscale, order=1)
    contours_up = find_contours(sdf_up, level=0.0)
    out_paths: list[str] = []
    for contour in contours_up:
        pts = np.stack([contour[:, 1] / upscale, contour[:, 0] / upscale], axis=1).astype(np.float32)
        pts = _dedup_seq_points(pts)
        if pts.shape[0] < 3:
            continue
        fitted_f = _fit_closed_spline_float(
            pts,
            smooth_strength=max(0.0, float(spline_smooth)) * 0.35,
            sample_factor=max(1.75, float(sample_factor) * 1.75),
        )
        if fitted_f.shape[0] < 3:
            continue
        if preserve_min_width:
            fitted_f = _constrain_fitted_points_min_width_global(
                fitted_f,
                pts.astype(np.float32),
                work,
                w=w,
                h=h,
                is_hole=None,
                inset_px=float(max_inset_px),
            )
        if occupied is not None and min_gap_px > 0:
            fitted_f = _constrain_fitted_points_gap_global(
                fitted_f,
                pts.astype(np.float32),
                occupied,
                w=w,
                h=h,
                gap_px=float(min_gap_px),
            )
        area = abs(float(np.sum(
            fitted_f[:, 0] * np.roll(fitted_f[:, 1], -1) - np.roll(fitted_f[:, 0], -1) * fitted_f[:, 1]
        )) * 0.5)
        if area < float(min_hole_area):
            continue
        cmd = _closed_points_to_cubic_path(fitted_f, tension=1.0)
        if cmd:
            out_paths.append(cmd)
    return out_paths


def _svg_paths_from_initial_fitted_contours(
    contours: list[np.ndarray],
    is_holes: list[bool],
    base_mask: np.ndarray,
    spline_smooth: float,
    sample_factor: float,
    min_hole_area: float,
    preserve_min_width: bool,
    max_inset_px: float,
    occupied: np.ndarray | None = None,
    min_gap_px: float = 0.0,
    supersample_scale: int = 8,
) -> list[str]:
    if len(contours) == 0:
        return []
    h, w = base_mask.shape
    ss = int(max(2, supersample_scale))
    hi_h = int(h * ss)
    hi_w = int(w * ss)
    hi_mask = np.zeros((hi_h, hi_w), dtype=np.uint8)

    try:
        import cv2
    except Exception:
        return _svg_paths_from_smoothed_mask(
            base_mask,
            spline_smooth=spline_smooth,
            sample_factor=sample_factor,
            min_hole_area=min_hole_area,
            preserve_min_width=preserve_min_width,
            max_inset_px=max_inset_px,
            occupied=occupied,
            min_gap_px=min_gap_px,
            sdf_upscale=6.0,
        )

    for pts, is_hole in zip(contours, is_holes):
        if pts.shape[0] < 3:
            continue
        fitted_f = _fit_closed_spline_float(pts, smooth_strength=spline_smooth, sample_factor=sample_factor)
        if fitted_f.shape[0] < 3:
            continue
        if preserve_min_width:
            fitted_f = _constrain_fitted_points_min_width_global(
                fitted_f,
                pts.astype(np.float32),
                base_mask,
                w=w,
                h=h,
                is_hole=is_hole,
                inset_px=float(max_inset_px),
            )
        if occupied is not None and min_gap_px > 0:
            fitted_f = _constrain_fitted_points_gap_global(
                fitted_f,
                pts.astype(np.float32),
                occupied,
                w=w,
                h=h,
                gap_px=float(min_gap_px),
            )
        hi_pts = np.round(fitted_f * float(ss)).astype(np.int32).reshape(-1, 1, 2)
        area = abs(float(np.sum(
            fitted_f[:, 0] * np.roll(fitted_f[:, 1], -1) - np.roll(fitted_f[:, 0], -1) * fitted_f[:, 1]
        )) * 0.5)
        if is_hole and min_hole_area > 0 and area < float(min_hole_area):
            continue
        cv2.drawContours(hi_mask, [hi_pts], contourIdx=-1, color=(0 if is_hole else 255), thickness=cv2.FILLED)

    if not np.any(hi_mask):
        return []

    sdf_hi = distance_transform_edt(hi_mask > 0) - distance_transform_edt(~(hi_mask > 0))
    contours_hi = find_contours(sdf_hi.astype(np.float32), level=0.0)
    out_paths: list[str] = []
    for contour in contours_hi:
        pts = np.stack([contour[:, 1] / float(ss), contour[:, 0] / float(ss)], axis=1).astype(np.float32)
        pts = _dedup_seq_points(pts)
        if pts.shape[0] < 3:
            continue
        fitted_f = _fit_closed_spline_float(
            pts,
            smooth_strength=max(0.0, float(spline_smooth)) * 0.25,
            sample_factor=max(2.0, float(sample_factor) * 2.0),
        )
        if fitted_f.shape[0] < 3:
            continue
        area = abs(float(np.sum(
            fitted_f[:, 0] * np.roll(fitted_f[:, 1], -1) - np.roll(fitted_f[:, 0], -1) * fitted_f[:, 1]
        )) * 0.5)
        if area < float(min_hole_area):
            continue
        cmd = _closed_points_to_cubic_path(fitted_f, tension=1.0)
        if cmd:
            out_paths.append(cmd)
    return out_paths


def smooth_mask_spline_with_paths(
    mask: np.ndarray,
    spline_smooth: float,
    sample_factor: float,
    epsilon: float,
    min_hole_area: float,
    preserve_min_width: bool = False,
    max_inset_px: float = 0.75,
    occupied: np.ndarray | None = None,
    min_gap_px: float = 0.0,
) -> tuple[np.ndarray, list[str]]:
    if not mask.any():
        return mask, []

    h, w = mask.shape

    try:
        import cv2
    except Exception:
        print("[WARN] cv2 unavailable; fallback to SDF smoothing")
        return smooth_mask_sdf(mask, sigma=max(0.0, spline_smooth), preserve_area=True), []

    src = mask.astype(np.uint8) * 255
    contours, hierarchy = cv2.findContours(src, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hierarchy is None or len(contours) == 0:
        return mask, []

    out = np.zeros_like(src, dtype=np.uint8)
    svg_seed_contours: list[np.ndarray] = []
    svg_seed_is_holes: list[bool] = []

    for i, contour in enumerate(contours):
        pts = contour[:, 0, :]
        if pts.shape[0] < 3:
            continue

        if epsilon > 0:
            approx = cv2.approxPolyDP(contour, epsilon=float(epsilon), closed=True)
            pts = approx[:, 0, :]
            if pts.shape[0] < 3:
                continue

        fitted_f = _fit_closed_spline_float(pts, smooth_strength=spline_smooth, sample_factor=sample_factor)
        if fitted_f.shape[0] < 3:
            continue

        depth = _depth_of_contour(i, hierarchy)
        is_hole = depth % 2 == 1
        svg_seed_contours.append(pts.astype(np.float32))
        svg_seed_is_holes.append(bool(is_hole))
        if preserve_min_width:
            fitted_f = _constrain_fitted_points_min_width_global(
                fitted_f,
                pts.astype(np.float32),
                mask,
                w=w,
                h=h,
                is_hole=is_hole,
                inset_px=float(max_inset_px),
            )
        if occupied is not None and min_gap_px > 0:
            fitted_f = _constrain_fitted_points_gap_global(
                fitted_f,
                pts.astype(np.float32),
                occupied,
                w=w,
                h=h,
                gap_px=float(min_gap_px),
            )

        fitted_i = np.round(fitted_f).astype(np.int32).reshape(-1, 1, 2)
        area = abs(float(np.sum(
            fitted_f[:, 0] * np.roll(fitted_f[:, 1], -1) - np.roll(fitted_f[:, 0], -1) * fitted_f[:, 1]
        )) * 0.5)
        if is_hole and min_hole_area > 0 and area < float(min_hole_area):
            continue

        cv2.drawContours(out, [fitted_i], contourIdx=-1, color=(0 if is_hole else 255), thickness=cv2.FILLED)

    out_bool = out > 0
    if not np.any(out_bool):
        return out_bool, []
    out_paths = _svg_paths_from_initial_fitted_contours(
        svg_seed_contours,
        svg_seed_is_holes,
        out_bool,
        spline_smooth=spline_smooth,
        sample_factor=sample_factor,
        min_hole_area=min_hole_area,
        preserve_min_width=preserve_min_width,
        max_inset_px=max_inset_px,
        occupied=occupied,
        min_gap_px=min_gap_px,
        supersample_scale=8,
    )
    return out_bool, out_paths


def smooth_mask_spline(
    mask: np.ndarray,
    spline_smooth: float,
    sample_factor: float,
    epsilon: float,
    min_hole_area: float,
) -> np.ndarray:
    out, _ = smooth_mask_spline_with_paths(
        mask,
        spline_smooth=spline_smooth,
        sample_factor=sample_factor,
        epsilon=epsilon,
        min_hole_area=min_hole_area,
        preserve_min_width=False,
        max_inset_px=0.75,
        occupied=None,
        min_gap_px=0.0,
    )
    return out


def _fmt(x: float) -> str:
    return f"{x:.3f}".rstrip("0").rstrip(".")


def _parse_svg_color(color: str | None) -> tuple[int, int, int] | None:
    if color is None:
        return None
    s = str(color).strip()
    if not s:
        return None
    if s.startswith("#"):
        t = s[1:]
        if len(t) == 3:
            t = "".join(ch * 2 for ch in t)
        if len(t) != 6:
            raise ValueError(f"Invalid hex color: {color}")
        return (int(t[0:2], 16), int(t[2:4], 16), int(t[4:6], 16))
    parts = [p.strip() for p in s.split(",")]
    if len(parts) != 3:
        raise ValueError(f"Invalid color format: {color}")
    vals = tuple(int(float(v)) for v in parts)
    if any(v < 0 or v > 255 for v in vals):
        raise ValueError(f"Color channel out of range: {color}")
    return vals


def _closed_points_to_cubic_path(points_xy: np.ndarray, tension: float = 1.0) -> str:
    pts = _dedup_seq_points(points_xy)
    n = pts.shape[0]
    if n < 3:
        return ""

    cmds = [f"M {_fmt(float(pts[0,0]))} {_fmt(float(pts[0,1]))}"]
    t = float(tension)
    for i in range(n):
        p0 = pts[(i - 1) % n]
        p1 = pts[i]
        p2 = pts[(i + 1) % n]
        p3 = pts[(i + 2) % n]

        c1 = p1 + (p2 - p0) * (t / 6.0)
        c2 = p2 - (p3 - p1) * (t / 6.0)
        cmds.append(
            "C "
            f"{_fmt(float(c1[0]))} {_fmt(float(c1[1]))} "
            f"{_fmt(float(c2[0]))} {_fmt(float(c2[1]))} "
            f"{_fmt(float(p2[0]))} {_fmt(float(p2[1]))}"
        )
    cmds.append("Z")
    return " ".join(cmds)


def _svg_paths_from_mask_sdf(
    mask: np.ndarray,
    spline_smooth: float,
    sample_factor: float,
    min_hole_area: float,
    preserve_min_width: bool,
    max_inset_px: float,
    occupied: np.ndarray | None = None,
    min_gap_px: float = 0.0,
) -> list[str]:
    if not np.any(mask):
        return []
    h, w = mask.shape
    out_bool = np.asarray(mask, dtype=bool)
    sdf = distance_transform_edt(out_bool) - distance_transform_edt(~out_bool)
    upscale = 4.0
    sdf_up = zoom(sdf.astype(np.float32), zoom=upscale, order=1)
    contours_up = find_contours(sdf_up, level=0.0)
    out_paths: list[str] = []

    def _resample_closed_polyline_local(points: np.ndarray, n_out: int) -> np.ndarray:
        pts = points.astype(np.float32)
        if pts.shape[0] <= 1 or n_out <= 1:
            return np.repeat(pts[:1], max(1, n_out), axis=0)
        p2 = np.vstack([pts, pts[:1]])
        seg = np.linalg.norm(p2[1:] - p2[:-1], axis=1)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        total = float(s[-1])
        if total <= 1e-6:
            return np.repeat(pts[:1], n_out, axis=0)
        t = np.linspace(0.0, total, num=n_out, endpoint=False)
        x = np.interp(t, s, p2[:, 0])
        y = np.interp(t, s, p2[:, 1])
        return np.stack([x, y], axis=1).astype(np.float32)

    def _constrain_gap_local(fitted: np.ndarray, reference: np.ndarray) -> np.ndarray:
        if fitted.shape[0] == 0 or occupied is None or min_gap_px <= 0 or (not np.any(occupied)):
            return fitted
        dist8 = distance_transform_cdt(~occupied, metric='chessboard')
        gap_i = int(np.ceil(float(min_gap_px)))
        ref = _resample_closed_polyline_local(reference, fitted.shape[0])
        out = fitted.copy()

        def is_safe(pt_xy: np.ndarray) -> bool:
            x = int(np.clip(np.round(pt_xy[0]), 0, w - 1))
            y = int(np.clip(np.round(pt_xy[1]), 0, h - 1))
            return int(dist8[y, x]) > gap_i

        for i in range(out.shape[0]):
            q = out[i]
            if is_safe(q):
                continue
            p = ref[i]
            best = None
            lo, hi = 0.0, 1.0
            for _ in range(14):
                mid = 0.5 * (lo + hi)
                c = q * (1.0 - mid) + p * mid
                if is_safe(c):
                    best = c
                    hi = mid
                else:
                    lo = mid
            out[i] = best if best is not None else p
        return out

    for contour in contours_up:
        pts = np.stack([contour[:, 1] / upscale, contour[:, 0] / upscale], axis=1).astype(np.float32)
        pts = _dedup_seq_points(pts)
        if pts.shape[0] < 3:
            continue
        fitted_f = _fit_closed_spline_float(
            pts,
            smooth_strength=max(0.0, float(spline_smooth)) * 0.35,
            sample_factor=max(1.5, float(sample_factor) * 1.5),
        )
        if fitted_f.shape[0] < 3:
            continue
        if preserve_min_width:
            fitted_f = _constrain_fitted_points_min_width_global(
                fitted_f,
                pts.astype(np.float32),
                out_bool,
                w=w,
                h=h,
                is_hole=None,
                inset_px=float(max_inset_px),
            )
        if occupied is not None and min_gap_px > 0:
            fitted_f = _constrain_gap_local(fitted_f, pts.astype(np.float32))
        area = abs(float(np.sum(
            fitted_f[:, 0] * np.roll(fitted_f[:, 1], -1) - np.roll(fitted_f[:, 0], -1) * fitted_f[:, 1]
        )) * 0.5)
        if area < float(min_hole_area):
            continue
        cmd = _closed_points_to_cubic_path(fitted_f, tension=1.0)
        if cmd:
            out_paths.append(cmd)
    return out_paths


def export_svg(
    svg_path: Path,
    layers: list[tuple],
    w: int,
    h: int,
    spline_smooth: float,
    sample_factor: float,
    epsilon: float,
    min_hole_area: float,
    min_gap_px: float,
    override_color: tuple[int, int, int] | None = None,
    override_opacity: float | None = None,
    stack_mode: str = "gap",
    preserve_min_width: bool = True,
    max_inset_px: float = 0.75,
):
    try:
        import cv2  # type: ignore
    except Exception:
        cv2 = None

    def _resample_closed_polyline(points: np.ndarray, n_out: int) -> np.ndarray:
        pts = points.astype(np.float32)
        if pts.shape[0] <= 1 or n_out <= 1:
            return np.repeat(pts[:1], max(1, n_out), axis=0)
        p2 = np.vstack([pts, pts[:1]])
        seg = np.linalg.norm(p2[1:] - p2[:-1], axis=1)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        total = float(s[-1])
        if total <= 1e-6:
            return np.repeat(pts[:1], n_out, axis=0)
        t = np.linspace(0.0, total, num=n_out, endpoint=False)
        x = np.interp(t, s, p2[:, 0])
        y = np.interp(t, s, p2[:, 1])
        return np.stack([x, y], axis=1).astype(np.float32)

    def _signed_area(points_xy: np.ndarray) -> float:
        if points_xy.shape[0] < 3:
            return 0.0
        x = points_xy[:, 0]
        y = points_xy[:, 1]
        return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))

    def _constrain_fitted_points_gap(
        fitted: np.ndarray,
        reference: np.ndarray,
        occupied: np.ndarray,
        gap_px: float,
    ) -> np.ndarray:
        if fitted.shape[0] == 0 or gap_px <= 0 or (not occupied.any()):
            return fitted

        dist8 = distance_transform_cdt(~occupied, metric='chessboard')
        gap_i = int(np.ceil(float(gap_px)))
        ref = _resample_closed_polyline(reference, fitted.shape[0])
        out = fitted.copy()

        def is_safe(pt_xy: np.ndarray) -> bool:
            x = int(np.clip(np.round(pt_xy[0]), 0, w - 1))
            y = int(np.clip(np.round(pt_xy[1]), 0, h - 1))
            return int(dist8[y, x]) > gap_i

        for i in range(out.shape[0]):
            q = out[i]
            if is_safe(q):
                continue
            p = ref[i]
            best = None
            lo, hi = 0.0, 1.0
            for _ in range(14):
                mid = 0.5 * (lo + hi)
                c = q * (1.0 - mid) + p * mid
                if is_safe(c):
                    best = c
                    hi = mid
                else:
                    lo = mid
            out[i] = best if best is not None else p
        return out

    def _constrain_fitted_points_min_width(
        fitted: np.ndarray,
        reference: np.ndarray,
        src_mask: np.ndarray,
        is_hole: bool | None,
        inset_px: float,
    ) -> np.ndarray:
        if fitted.shape[0] == 0 or inset_px < 0:
            return fitted

        sdf = distance_transform_edt(src_mask) - distance_transform_edt(~src_mask)
        ref = _resample_closed_polyline(reference, fitted.shape[0])
        out = fitted.copy()
        inset = float(max(0.0, inset_px))

        def sdf_val(pt_xy: np.ndarray) -> float:
            x = int(np.clip(np.round(pt_xy[0]), 0, w - 1))
            y = int(np.clip(np.round(pt_xy[1]), 0, h - 1))
            return float(sdf[y, x])

        def is_safe(pt_xy: np.ndarray) -> bool:
            v = sdf_val(pt_xy)
            if is_hole is None:
                return abs(v) <= inset
            if is_hole:
                return v >= -inset
            return v <= inset

        for i in range(out.shape[0]):
            q = out[i]
            if is_safe(q):
                continue
            p = ref[i]
            best = None
            lo, hi = 0.0, 1.0
            for _ in range(16):
                mid = 0.5 * (lo + hi)
                c = q * (1.0 - mid) + p * mid
                if is_safe(c):
                    best = c
                    hi = mid
                else:
                    lo = mid
            out[i] = best if best is not None else p
        return out

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<g fill-rule="evenodd">',
    ]

    svg_occupied = np.zeros((h, w), dtype=bool)
    use_gap = str(stack_mode) == 'gap'

    for layer in layers:
        if len(layer) >= 3:
            mask, color, direct_paths = layer[0], layer[1], layer[2]
        else:
            mask, color = layer[0], layer[1]
            direct_paths = None
        if not mask.any():
            continue

        work = apply_min_gap(mask, svg_occupied, min_gap_px) if use_gap else mask.copy()
        if not work.any():
            continue

        d_parts = []
        if direct_paths is not None:
            d_parts.extend([str(x) for x in direct_paths if str(x).strip()])
        else:
            d_parts.extend(
                _svg_paths_from_mask_sdf(
                    work,
                    spline_smooth=spline_smooth,
                    sample_factor=sample_factor,
                    min_hole_area=min_hole_area,
                    preserve_min_width=preserve_min_width,
                    max_inset_px=max_inset_px,
                    occupied=(svg_occupied if use_gap else None),
                    min_gap_px=(min_gap_px if use_gap else 0.0),
                )
            )

        if not d_parts:
            continue

        use_color = override_color if override_color is not None else color
        rgb = f'rgb({use_color[0]},{use_color[1]},{use_color[2]})'
        opacity_attr = '' if override_opacity is None else f' fill-opacity="{max(0.0, min(1.0, float(override_opacity))):.6f}"'
        lines.append(f'<path d="{" ".join(d_parts)}" fill="{rgb}"{opacity_attr} stroke="none"/>')
        if use_gap:
            svg_occupied |= work

    lines.append('</g>')
    lines.append('</svg>')
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    svg_path.write_text('\n'.join(lines), encoding='utf-8')
    print(f'[OK] wrote {svg_path}')


def main():
    ap = argparse.ArgumentParser(description="Stack colored regions or binary masks into one output.")
    ap.add_argument("inputs", nargs="+", help="Input image files (space-separated)")
    ap.add_argument("--out", required=True, help="Output image path")
    ap.add_argument("--out-svg", default=None, help="Optional SVG output path for vectorized contours")
    ap.add_argument("--svg-color", default="", help="Optional overall SVG fill color override, e.g. '#808080' or '128,128,128'")
    ap.add_argument("--svg-opacity", type=float, default=None, help="Optional overall SVG fill opacity override in [0,1]")
    ap.add_argument("--input-kind", choices=["colored", "mask"], default="colored")

    ap.add_argument("--sat-delta", type=int, default=30)
    ap.add_argument("--min-value", type=int, default=20)
    ap.add_argument("--min-alpha", type=int, default=8)
    ap.add_argument("--mask-white-thresh", type=int, default=200)
    ap.add_argument("--mask-min-island-area", type=int, default=0,
                    help="Remove foreground connected components smaller than this before stacking/vectorization")
    ap.add_argument("--mask-rgb", default="255,255,255", help="Display color for mask input mode")

    ap.add_argument("--min-gap-px", type=float, default=0.0)
    ap.add_argument("--post-place-erode-px", type=int, default=0,
                    help="Erode each part after min-gap placement and before smoothing")
    ap.add_argument("--mode", choices=["rgb", "rgba"], default="rgba")
    ap.add_argument("--combine", action="append", default=[],
                    help="Comma-separated 1-based input indices to merge first, e.g. --combine 1,2")

    ap.add_argument("--smooth-method", choices=["none", "sdf", "spline"], default="spline")
    ap.add_argument("--smooth-sigma", type=float, default=1.0)
    ap.add_argument("--smooth-preserve-area", action="store_true")

    ap.add_argument("--spline-smooth", type=float, default=2.0)
    ap.add_argument("--spline-sample-factor", type=float, default=1.5)
    ap.add_argument("--spline-epsilon", type=float, default=0.8)
    ap.add_argument("--spline-min-hole-area", type=float, default=24.0)
    ap.add_argument("--svg-stack-mode", choices=["auto", "gap", "overlay"], default="auto")
    ap.add_argument("--svg-preserve-min-width", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--svg-max-inset-px", type=float, default=0.75,
                    help="Max inward drift allowed from the original mask boundary during spline fitting")

    args = ap.parse_args()

    paths = [Path(p) for p in args.inputs]
    for p in paths:
        if not p.exists():
            raise FileNotFoundError(p)

    if args.input_kind == "mask":
        first_mask = load_mask_binary(paths[0], white_thresh=int(args.mask_white_thresh))
        h, w = first_mask.shape
        mask_rgb = _parse_svg_color(args.mask_rgb)
        if mask_rgb is None:
            raise ValueError("--mask-rgb must be a valid color")
    else:
        base_rgb, _base_alpha = load_rgba(paths[0])
        h, w = base_rgb.shape[:2]
        mask_rgb = (255, 255, 255)

    for p in paths[1:]:
        if args.input_kind == "mask":
            shape_chk = load_mask_binary(p, white_thresh=int(args.mask_white_thresh)).shape
        else:
            rgb_chk, _alpha_chk = load_rgba(p)
            shape_chk = rgb_chk.shape[:2]
        if tuple(shape_chk) != (h, w):
            raise ValueError(f"Image size mismatch: {p} has {shape_chk}, expected {(h, w)}")

    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    painted = np.zeros((h, w), dtype=bool)
    svg_layers: list[tuple] = []
    grouped_indices = _parse_combine_groups(args.combine, len(paths))
    overlay_masks = args.input_kind == "mask"

    for grp in grouped_indices:
        grp_paths = [paths[i] for i in grp]
        rgb, m0 = _load_group_source(
            grp_paths,
            input_kind=args.input_kind,
            sat_delta=args.sat_delta,
            min_value=args.min_value,
            min_alpha=args.min_alpha,
            mask_white_thresh=int(args.mask_white_thresh),
            mask_rgb=mask_rgb,
            mask_min_island_area=int(args.mask_min_island_area),
        )

        m = m0.copy() if overlay_masks else apply_min_gap(m0, painted, args.min_gap_px)
        m = erode_mask(m, args.post_place_erode_px)
        direct_svg_paths: list[str] | None = None

        if args.smooth_method == "sdf":
            m = smooth_mask_sdf(m, sigma=args.smooth_sigma, preserve_area=args.smooth_preserve_area)
        elif args.smooth_method == "spline":
            m = smooth_mask_spline(
                m,
                spline_smooth=args.spline_smooth,
                sample_factor=args.spline_sample_factor,
                epsilon=args.spline_epsilon,
                min_hole_area=args.spline_min_hole_area,
            )

        if not overlay_masks:
            m = apply_min_gap(m, painted, args.min_gap_px)

        if args.out_svg and args.smooth_method == "spline" and m.any():
            _m_svg, direct_svg_paths = smooth_mask_spline_with_paths(
                m,
                spline_smooth=args.spline_smooth,
                sample_factor=args.spline_sample_factor,
                epsilon=args.spline_epsilon,
                min_hole_area=args.spline_min_hole_area,
                preserve_min_width=bool(args.svg_preserve_min_width),
                max_inset_px=float(args.svg_max_inset_px),
                occupied=(painted if (not overlay_masks and args.min_gap_px > 0) else None),
                min_gap_px=(float(args.min_gap_px) if (not overlay_masks) else 0.0),
            )

        paint_with_nearest_source_color(canvas, m, rgb, m0)
        painted |= m

        if m.any():
            if overlay_masks:
                c = mask_rgb
            else:
                c_arr = canvas[m].mean(axis=0)
                c = (int(round(c_arr[0])), int(round(c_arr[1])), int(round(c_arr[2])))
            if direct_svg_paths is not None:
                svg_layers.append((m.copy(), c, list(direct_svg_paths)))
            else:
                svg_layers.append((m.copy(), c))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.mode == "rgba":
        save_rgba(out, canvas, painted)
    else:
        save_rgb(out, canvas)

    svg_override_color = _parse_svg_color(args.svg_color)
    if args.svg_opacity is not None and not (0.0 <= float(args.svg_opacity) <= 1.0):
        raise ValueError(f"--svg-opacity must be in [0,1], got {args.svg_opacity}")

    svg_stack_mode = str(args.svg_stack_mode)
    if svg_stack_mode == "auto":
        svg_stack_mode = "overlay" if overlay_masks else "gap"

    if args.out_svg:
        export_svg(
            Path(args.out_svg),
            svg_layers,
            w=w,
            h=h,
            spline_smooth=args.spline_smooth,
            sample_factor=args.spline_sample_factor,
            epsilon=args.spline_epsilon,
            min_hole_area=args.spline_min_hole_area,
            min_gap_px=(0.0 if overlay_masks else args.min_gap_px),
            override_color=svg_override_color,
            override_opacity=args.svg_opacity,
            stack_mode=svg_stack_mode,
            preserve_min_width=bool(args.svg_preserve_min_width),
            max_inset_px=float(args.svg_max_inset_px),
        )

    print(f"[OK] wrote {out}")
    print(
        f"  images={len(paths)}, size={w}x{h}, painted_pixels={int(painted.sum())}, "
        f"input_kind={args.input_kind}, svg_stack_mode={svg_stack_mode}, "
        f"min_gap_px={args.min_gap_px}, post_place_erode_px={args.post_place_erode_px}, "
        f"smooth_method={args.smooth_method}, out_svg={args.out_svg}"
    )


if __name__ == "__main__":
    main()
