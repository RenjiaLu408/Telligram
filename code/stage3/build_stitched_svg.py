#!/usr/bin/env python3
import argparse
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.interpolate import splev, splprep
from scipy.ndimage import (
    binary_erosion,
    distance_transform_cdt,
    distance_transform_edt,
    gaussian_filter,
    label,
    zoom,
)
from skimage.measure import approximate_polygon, find_contours


def parse_color(value: str) -> str:
    color = value.strip()
    if not re.fullmatch(r"#[0-9a-fA-F]{6}", color):
        raise ValueError(f"Expected color in #RRGGBB form, got {value!r}")
    return color.lower()


def load_stage2_inputs(
    stage2_dir: Path,
    letter_mask_path: Path | None = None,
    engrave_mask_path: Path | None = None,
):
    region_path = stage2_dir / "8_final_region_labels.npz"
    skeleton_path = stage2_dir / "6_skeleton.npz"
    engrave_path = stage2_dir / "voronoi_safe_band" / "voronoi_stage4_engrave_masks.npz"
    required_paths = [region_path, skeleton_path]
    if letter_mask_path is not None and engrave_mask_path is not None:
        raise ValueError("--letter-mask-npz and --engrave-mask-npz are mutually exclusive")
    selected_engrave_path = engrave_mask_path or engrave_path
    required_paths.append(letter_mask_path if letter_mask_path is not None else selected_engrave_path)
    for path in required_paths:
        if not path.exists():
            raise FileNotFoundError(path)

    with np.load(region_path) as data:
        labels = np.asarray(data["labels"], dtype=np.int32)
    with np.load(skeleton_path, allow_pickle=True) as data:
        letters = str(data["letters"].item())
        edge_start = int(data["edge_start"].item()) if "edge_start" in data else 0
    indices = sorted(int(value) for value in np.unique(labels) if value >= 0)
    if indices and max(indices) >= len(letters):
        raise ValueError(f"Region index exceeds letters={letters!r}: {indices}")
    input_path = letter_mask_path if letter_mask_path is not None else selected_engrave_path
    key_pattern = r"letter_edge_(\d+)" if letter_mask_path is not None else r"engrave_edge_(\d+)"
    with np.load(input_path) as data:
        masks = {
            int(match.group(1)): np.asarray(data[key], dtype=bool)
            for key in data.files
            if (match := re.fullmatch(key_pattern, key))
        }
    missing = [idx for idx in indices if idx not in masks]
    if missing:
        raise ValueError(f"Missing masks for region indices: {missing}")
    if any(masks[idx].shape != labels.shape for idx in indices):
        raise ValueError("Region labels and input masks must have the same shape")
    return labels, masks, letters, edge_start, region_path, input_path


def load_body_mask(path: Path, threshold: int) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(path)
    image = np.asarray(Image.open(path).convert("L"), dtype=np.uint8)
    return image >= int(threshold)


def smooth_engrave_mask(
    mask: np.ndarray,
    region: np.ndarray,
    sigma: float,
    min_area_ratio: float,
    allow_grow: bool,
) -> np.ndarray:
    source = mask & region
    if sigma <= 0 or not np.any(source):
        return source
    signed_distance = distance_transform_edt(source) - distance_transform_edt(~source)
    smoothed = (gaussian_filter(signed_distance.astype(np.float32), sigma=sigma) > 0) & region
    if not allow_grow:
        smoothed &= source
    component_labels, component_count = label(smoothed, structure=np.ones((3, 3), dtype=bool))
    min_area = max(1, int(region.sum() * max(0.0, min_area_ratio)))
    cleaned = np.zeros_like(smoothed)
    for component_idx in range(1, component_count + 1):
        component = component_labels == component_idx
        if int(component.sum()) >= min_area:
            cleaned |= component
    return cleaned


def build_masks(
    labels: np.ndarray,
    engraves: dict[int, np.ndarray],
    body: np.ndarray,
    engrave_smooth_sigma: float,
    engrave_min_area_ratio: float,
    engrave_allow_grow: bool,
):
    if body.shape != labels.shape:
        raise ValueError(f"Body mask shape {body.shape} does not match labels {labels.shape}")
    extended_labels = labels.copy()
    unlabeled_body = body & (extended_labels < 0)
    if np.any(unlabeled_body):
        _, nearest = distance_transform_edt(extended_labels < 0, return_indices=True)
        extended_labels[unlabeled_body] = extended_labels[nearest[0, unlabeled_body], nearest[1, unlabeled_body]]

    letter_masks = {}
    clipped_engraves = {}
    raw_clipped_engraves = {}
    for idx in sorted(engraves):
        region = (extended_labels == idx) & body
        raw_clipped = engraves[idx] & region
        clipped = smooth_engrave_mask(
            raw_clipped,
            region,
            engrave_smooth_sigma,
            engrave_min_area_ratio,
            engrave_allow_grow,
        )
        letter_masks[idx] = region & ~clipped
        clipped_engraves[idx] = clipped
        raw_clipped_engraves[idx] = raw_clipped
    engraved_body = body.copy()
    for clipped in clipped_engraves.values():
        engraved_body &= ~clipped
    return letter_masks, clipped_engraves, raw_clipped_engraves, engraved_body, extended_labels


def build_positive_masks(
    labels: np.ndarray,
    masks: dict[int, np.ndarray],
    body: np.ndarray,
):
    if body.shape != labels.shape:
        raise ValueError(f"Body mask shape {body.shape} does not match labels {labels.shape}")
    letter_masks = {idx: np.asarray(mask, dtype=bool) & body for idx, mask in sorted(masks.items())}
    zeros = {idx: np.zeros_like(body) for idx in letter_masks}
    stitched = np.zeros_like(body)
    for mask in letter_masks.values():
        stitched |= mask
    return letter_masks, zeros, {idx: mask.copy() for idx, mask in zeros.items()}, stitched, labels.copy()


def remove_small_components(mask: np.ndarray, min_area: int) -> tuple[np.ndarray, int, int]:
    component_labels, component_count = label(mask, structure=np.ones((3, 3), dtype=bool))
    cleaned = np.zeros_like(mask)
    removed_components = 0
    removed_pixels = 0
    for component_idx in range(1, component_count + 1):
        component = component_labels == component_idx
        area = int(component.sum())
        if area >= min_area:
            cleaned |= component
        else:
            removed_components += 1
            removed_pixels += area
    return cleaned, removed_components, removed_pixels


def apply_min_gap(mask: np.ndarray, occupied: np.ndarray, gap_px: float) -> np.ndarray:
    if gap_px <= 0 or not np.any(occupied):
        return mask
    distance = distance_transform_cdt(~occupied, metric="chessboard")
    return mask & (distance > int(np.ceil(gap_px)))


def smooth_mask_preserve_area(mask: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0 or not np.any(mask):
        return mask
    signed_distance = distance_transform_edt(mask) - distance_transform_edt(~mask)
    smoothed_distance = gaussian_filter(signed_distance.astype(np.float32), sigma=sigma)
    target_area = int(mask.sum())
    flat = smoothed_distance.ravel()
    threshold = np.partition(flat, flat.size - target_area)[flat.size - target_area]
    return smoothed_distance >= threshold


def enclosed_background_components(mask: np.ndarray) -> list[np.ndarray]:
    background_labels, component_count = label(~mask, structure=np.ones((3, 3), dtype=bool))
    enclosed = []
    height, width = mask.shape
    for component_idx in range(1, component_count + 1):
        component = background_labels == component_idx
        ys, xs = np.where(component)
        if ys.size == 0:
            continue
        if ys.min() == 0 or xs.min() == 0 or ys.max() == height - 1 or xs.max() == width - 1:
            continue
        enclosed.append(component)
    return enclosed


def restore_opened_holes(
    reference: np.ndarray,
    candidate: np.ndarray,
    allowed: np.ndarray,
    guard_px: int,
) -> tuple[np.ndarray, int, int]:
    if guard_px <= 0:
        return candidate, 0, 0
    restored = candidate.copy()
    repaired_holes = 0
    restored_pixels = 0
    for hole in enclosed_background_components(reference):
        needed_repair = False
        for radius in range(1, guard_px + 1):
            background_labels, _ = label(~restored, structure=np.ones((3, 3), dtype=bool))
            touching_labels = np.unique(background_labels[hole & (~restored)])
            touching_labels = touching_labels[touching_labels > 0]
            opened = False
            for component_idx in touching_labels:
                component = background_labels == int(component_idx)
                if (
                    np.any(component[0, :])
                    or np.any(component[-1, :])
                    or np.any(component[:, 0])
                    or np.any(component[:, -1])
                ):
                    opened = True
                    break
            if not opened:
                break
            needed_repair = True
            guard = binary_erosion(
                ~hole,
                structure=np.ones((3, 3), dtype=bool),
                iterations=radius,
                border_value=1,
            )
            guard = (~guard) & (~hole) & allowed
            before = int(restored.sum())
            restored |= guard
            restored_pixels += int(restored.sum()) - before
        else:
            opened = True
        if needed_repair and not opened:
            repaired_holes += 1
    return restored, repaired_holes, restored_pixels


def prepare_letter_layers(
    raw_layers: dict[int, np.ndarray],
    min_gap_px: float,
    post_erode_px: int,
    min_island_area: int,
    min_island_ratio: float,
    smooth_sigma: float,
    hole_guard_px: int,
):
    shape = next(iter(raw_layers.values())).shape
    occupied = np.zeros(shape, dtype=bool)
    prepared = {}
    logs = []
    for idx, raw_mask in sorted(raw_layers.items()):
        area_threshold = max(min_island_area, int(raw_mask.sum() * max(0.0, min_island_ratio)))
        cleaned, removed_components, removed_pixels = remove_small_components(raw_mask, area_threshold)
        allowed = apply_min_gap(cleaned, occupied, min_gap_px)
        placed = allowed.copy()
        if post_erode_px > 0 and np.any(placed):
            placed = binary_erosion(
                placed,
                structure=np.ones((3, 3), dtype=bool),
                iterations=post_erode_px,
                border_value=0,
            )
        placed = smooth_mask_preserve_area(placed, smooth_sigma)
        placed = apply_min_gap(placed, occupied, min_gap_px)
        placed, repaired_holes, restored_hole_pixels = restore_opened_holes(
            allowed,
            placed,
            allowed,
            hole_guard_px,
        )
        placed, removed_after_components, removed_after_pixels = remove_small_components(
            placed, area_threshold
        )
        placed = apply_min_gap(placed, occupied, min_gap_px)
        prepared[idx] = placed
        occupied |= placed
        logs.append(
            {
                "index": idx,
                "source_pixels": int(raw_mask.sum()),
                "final_pixels": int(placed.sum()),
                "min_island_area": area_threshold,
                "removed_components": removed_components + removed_after_components,
                "removed_pixels": removed_pixels + removed_after_pixels,
                "smooth_sigma": float(smooth_sigma),
                "repaired_holes": int(repaired_holes),
                "restored_hole_pixels": int(restored_hole_pixels),
            }
        )
    return prepared, occupied, logs


def fit_closed_contour(points_yx: np.ndarray, smooth: float, sample_factor: float, epsilon: float):
    points = np.asarray(points_yx, dtype=np.float64)
    if points.shape[0] > 1 and np.linalg.norm(points[0] - points[-1]) < 1e-6:
        points = points[:-1]
    if epsilon > 0 and points.shape[0] >= 4:
        points = approximate_polygon(np.vstack([points, points[0]]), tolerance=epsilon)
        if points.shape[0] > 1 and np.linalg.norm(points[0] - points[-1]) < 1e-6:
            points = points[:-1]
    if points.shape[0] < 4:
        return points
    try:
        tck, _ = splprep(
            [points[:, 1], points[:, 0]],
            s=max(0.0, smooth) * points.shape[0],
            per=True,
        )
        sample_count = max(32, int(round(points.shape[0] * max(1.0, sample_factor))))
        x, y = splev(np.linspace(0.0, 1.0, sample_count, endpoint=False), tck)
        return np.stack([y, x], axis=1)
    except Exception:
        return points


def fmt(value: float) -> str:
    return f"{value:.3f}".rstrip("0").rstrip(".")


def contour_to_path(points_yx: np.ndarray) -> str:
    if points_yx.shape[0] < 3:
        return ""
    points_xy = points_yx[:, ::-1]
    commands = [f"M {fmt(points_xy[0, 0])} {fmt(points_xy[0, 1])}"]
    count = points_xy.shape[0]
    for idx in range(count):
        p0 = points_xy[(idx - 1) % count]
        p1 = points_xy[idx]
        p2 = points_xy[(idx + 1) % count]
        p3 = points_xy[(idx + 2) % count]
        control1 = p1 + (p2 - p0) / 6.0
        control2 = p2 - (p3 - p1) / 6.0
        commands.append(
            "C "
            f"{fmt(control1[0])} {fmt(control1[1])} "
            f"{fmt(control2[0])} {fmt(control2[1])} "
            f"{fmt(p2[0])} {fmt(p2[1])}"
        )
    commands.append("Z")
    return " ".join(commands)


def resample_closed(points: np.ndarray, count: int) -> np.ndarray:
    if points.shape[0] <= 1:
        return np.repeat(points[:1], max(1, count), axis=0)
    closed = np.vstack([points, points[:1]])
    segment_lengths = np.linalg.norm(closed[1:] - closed[:-1], axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(segment_lengths)])
    if cumulative[-1] <= 1e-6:
        return np.repeat(points[:1], count, axis=0)
    samples = np.linspace(0.0, cumulative[-1], count, endpoint=False)
    y = np.interp(samples, cumulative, closed[:, 0])
    x = np.interp(samples, cumulative, closed[:, 1])
    return np.stack([y, x], axis=1)


def constrain_to_boundary(
    fitted_yx: np.ndarray,
    reference_yx: np.ndarray,
    signed_distance: np.ndarray,
    max_inset: float,
) -> np.ndarray:
    if max_inset < 0 or fitted_yx.shape[0] == 0:
        return fitted_yx
    height, width = signed_distance.shape
    reference = resample_closed(reference_yx, fitted_yx.shape[0])
    output = fitted_yx.copy()

    def safe(point: np.ndarray) -> bool:
        y = float(np.clip(point[0], 0.0, height - 1.0))
        x = float(np.clip(point[1], 0.0, width - 1.0))
        y0 = int(np.floor(y))
        x0 = int(np.floor(x))
        y1 = min(y0 + 1, height - 1)
        x1 = min(x0 + 1, width - 1)
        wy = y - y0
        wx = x - x0
        value = float(
            signed_distance[y0, x0] * (1.0 - wy) * (1.0 - wx)
            + signed_distance[y0, x1] * (1.0 - wy) * wx
            + signed_distance[y1, x0] * wy * (1.0 - wx)
            + signed_distance[y1, x1] * wy * wx
        )
        return abs(value) <= max_inset

    for idx, point in enumerate(output):
        if safe(point):
            continue
        original = reference[idx]
        best = None
        low, high = 0.0, 1.0
        for _ in range(16):
            ratio = 0.5 * (low + high)
            candidate = point * (1.0 - ratio) + original * ratio
            if safe(candidate):
                best = candidate
                high = ratio
            else:
                low = ratio
        output[idx] = best if best is not None else original
    return output


def polygon_area(points_yx: np.ndarray) -> float:
    y = points_yx[:, 0]
    x = points_yx[:, 1]
    return abs(float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)) * 0.5)


def closed_perimeter(points: np.ndarray) -> float:
    if points.shape[0] < 2:
        return 0.0
    closed = np.vstack([points, points[:1]])
    return float(np.linalg.norm(closed[1:] - closed[:-1], axis=1).sum())


def mask_to_raw_path(mask: np.ndarray, smooth: float, sample_factor: float, epsilon: float) -> str:
    padded = np.pad(mask.astype(np.uint8), 1)
    contours = find_contours(padded, 0.5, fully_connected="high")
    parts = []
    for contour in contours:
        contour = contour - 1.0
        fitted = fit_closed_contour(contour, smooth, sample_factor, epsilon)
        path = contour_to_path(fitted)
        if path:
            parts.append(path)
    return " ".join(parts)


def mask_to_sdf_path(
    mask: np.ndarray,
    smooth: float,
    sample_factor: float,
    sdf_upscale: float,
    max_inset: float,
    min_contour_area: float,
    point_spacing: float,
) -> str:
    padding = 2
    work = np.pad(mask.astype(bool), padding)
    signed_distance = distance_transform_edt(work) - distance_transform_edt(~work)
    scale = max(2.0, float(sdf_upscale))
    upscaled = zoom(signed_distance.astype(np.float32), zoom=scale, order=1)
    contours = find_contours(upscaled, 0.0, fully_connected="high")
    parts = []
    for contour in contours:
        reference = contour / scale
        fitted = fit_closed_contour(
            reference,
            smooth=max(0.0, smooth) * 0.35,
            sample_factor=max(1.5, sample_factor * 1.5),
            epsilon=0.0,
        )
        target_count = max(32, int(np.ceil(closed_perimeter(fitted) / max(0.1, point_spacing))))
        if fitted.shape[0] > target_count:
            fitted = resample_closed(fitted, target_count)
        fitted = constrain_to_boundary(fitted, reference, signed_distance, max_inset)
        fitted -= float(padding)
        if fitted.shape[0] < 3 or polygon_area(fitted) < min_contour_area:
            continue
        path = contour_to_path(fitted)
        if path:
            parts.append(path)
    return " ".join(parts)


def mask_to_path(
    mask: np.ndarray,
    smooth: float,
    sample_factor: float,
    epsilon: float,
    vector_mode: str,
    sdf_upscale: float,
    max_inset: float,
    min_contour_area: float,
    point_spacing: float,
) -> str:
    if vector_mode == "sdf":
        return mask_to_sdf_path(
            mask, smooth, sample_factor, sdf_upscale, max_inset, min_contour_area, point_spacing
        )
    return mask_to_raw_path(mask, smooth, sample_factor, epsilon)


def write_stitched_svg(
    output: Path,
    stitched: np.ndarray,
    color: str,
    smooth: float,
    sample_factor: float,
    epsilon: float,
    vector_mode: str,
    sdf_upscale: float,
    max_inset: float,
    min_contour_area: float,
    point_spacing: float,
):
    height, width = stitched.shape
    path = mask_to_path(
        stitched, smooth, sample_factor, epsilon, vector_mode, sdf_upscale, max_inset, min_contour_area,
        point_spacing,
    )
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<g id="stitched-artwork" fill-rule="evenodd">',
        f'<path id="final-shape" d="{path}" fill="{color}" stroke="none"/>',
        "</g>",
        "</svg>",
    ]
    output.write_text("\n".join(lines), encoding="utf-8")


def write_layered_svg(
    output: Path,
    letter_masks: dict[int, np.ndarray],
    letters: str,
    edge_start: int,
    color: str,
    smooth: float,
    sample_factor: float,
    epsilon: float,
    vector_mode: str,
    sdf_upscale: float,
    max_inset: float,
    min_contour_area: float,
    point_spacing: float,
):
    height, width = next(iter(letter_masks.values())).shape
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<g id="letter-layers" fill-rule="evenodd">',
    ]
    for idx, mask in sorted(letter_masks.items()):
        path = mask_to_path(
            mask, smooth, sample_factor, epsilon, vector_mode, sdf_upscale, max_inset, min_contour_area,
            point_spacing,
        )
        char = letters[idx]
        escaped_char = char.replace("&", "&amp;").replace('"', "&quot;").replace("<", "&lt;")
        lines.append(
            f'<path id="edge-{idx + edge_start:03d}" data-index="{idx}" data-char="{escaped_char}" '
            f'd="{path}" fill="{color}" stroke="none"/>'
        )
    lines.extend(["</g>", "</svg>"])
    output.write_text("\n".join(lines), encoding="utf-8")


def save_mask(path: Path, mask: np.ndarray):
    Image.fromarray(mask.astype(np.uint8) * 255, mode="L").save(path)


def render_svg(svg_path: Path, png_path: Path):
    try:
        import cairosvg
    except ImportError as exc:
        raise RuntimeError("cairosvg is required to render and validate the SVG") from exc
    cairosvg.svg2png(url=str(svg_path), write_to=str(png_path))


def save_white_preview(source: Path, output: Path):
    rgba = Image.open(source).convert("RGBA")
    background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    background.alpha_composite(rgba)
    background.convert("RGB").save(output)


def rendered_foreground(path: Path) -> np.ndarray:
    rgba = np.asarray(Image.open(path).convert("RGBA"), dtype=np.uint8)
    return rgba[..., 3] >= 128


def minimum_pairwise_gap(layers: dict[int, np.ndarray]) -> int | None:
    items = sorted(layers.items())
    minimum = None
    for left_pos, (_, left_mask) in enumerate(items):
        if not np.any(left_mask):
            continue
        distance = distance_transform_cdt(~left_mask, metric="chessboard")
        for _, right_mask in items[left_pos + 1 :]:
            if not np.any(right_mask):
                continue
            pair_gap = int(distance[right_mask].min())
            minimum = pair_gap if minimum is None else min(minimum, pair_gap)
    return minimum


def minimum_component_area(layers: dict[int, np.ndarray]) -> int | None:
    minimum = None
    for mask in layers.values():
        component_labels, component_count = label(mask, structure=np.ones((3, 3), dtype=bool))
        for component_idx in range(1, component_count + 1):
            area = int(np.count_nonzero(component_labels == component_idx))
            minimum = area if minimum is None else min(minimum, area)
    return minimum


def main():
    parser = argparse.ArgumentParser(
        description="Build stitched and editable SVG artwork from Stage2 regions and engraving masks."
    )
    parser.add_argument("--stage2-dir", type=Path, required=True, help="Stage2 output directory")
    parser.add_argument("--out-dir", type=Path, required=True, help="Stage3 output directory")
    parser.add_argument(
        "--letter-mask-npz",
        type=Path,
        default=None,
        help="Positive letter masks keyed as letter_edge_NNN; bypasses Voronoi engraving masks",
    )
    parser.add_argument(
        "--engrave-mask-npz",
        type=Path,
        default=None,
        help="Override the default Stage2 Voronoi engraving-mask NPZ",
    )
    parser.add_argument(
        "--body-mask",
        type=Path,
        default=None,
        help="White-foreground body mask; defaults to Stage2 sdf_upscale_pre/final_mask_constrained.png",
    )
    parser.add_argument("--body-threshold", type=int, default=127)
    parser.add_argument("--color", default="#000000", help="Artwork fill color in #RRGGBB form")
    parser.add_argument("--vector-mode", choices=("sdf", "raw"), default="sdf")
    parser.add_argument("--spline-smooth", type=float, default=2.2)
    parser.add_argument("--spline-sample-factor", type=float, default=1.8)
    parser.add_argument("--spline-epsilon", type=float, default=0.5)
    parser.add_argument("--sdf-upscale", type=float, default=4.0)
    parser.add_argument("--svg-max-inset-px", type=float, default=0.75)
    parser.add_argument("--min-contour-area", type=float, default=4.0)
    parser.add_argument("--svg-point-spacing", type=float, default=0.75)
    parser.add_argument("--engrave-smooth-sigma", type=float, default=4.0)
    parser.add_argument("--engrave-min-area-ratio", type=float, default=0.003)
    parser.add_argument("--engrave-allow-grow", action="store_true")
    parser.add_argument("--min-gap-px", type=float, default=2.0)
    parser.add_argument("--post-place-erode-px", type=int, default=1)
    parser.add_argument("--mask-min-island-area", type=int, default=40)
    parser.add_argument("--mask-min-island-ratio", type=float, default=0.003)
    parser.add_argument("--letter-smooth-sigma", type=float, default=2.2)
    parser.add_argument("--letter-hole-guard-px", type=int, default=3)
    parser.add_argument("--min-svg-iou", type=float, default=0.97)
    args = parser.parse_args()

    color = parse_color(args.color)
    labels, input_masks, letters, edge_start, region_path, input_mask_path = load_stage2_inputs(
        args.stage2_dir,
        args.letter_mask_npz,
        args.engrave_mask_npz,
    )
    body_path = args.body_mask or args.stage2_dir / "sdf_upscale_pre" / "final_mask_constrained.png"
    body = load_body_mask(body_path, args.body_threshold)
    if args.letter_mask_npz is not None:
        (
            letter_masks,
            clipped_engraves,
            raw_clipped_engraves,
            engraved_body,
            extended_labels,
        ) = build_positive_masks(labels, input_masks, body)
    else:
        (
            letter_masks,
            clipped_engraves,
            raw_clipped_engraves,
            engraved_body,
            extended_labels,
        ) = build_masks(
            labels,
            input_masks,
            body,
            args.engrave_smooth_sigma,
            args.engrave_min_area_ratio,
            args.engrave_allow_grow,
        )
    letter_masks, stitched, placement_log = prepare_letter_layers(
        letter_masks,
        args.min_gap_px,
        args.post_place_erode_px,
        args.mask_min_island_area,
        args.mask_min_island_ratio,
        args.letter_smooth_sigma,
        args.letter_hole_guard_px,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    letter_dir = args.out_dir / "letter_masks"
    letter_dir.mkdir(exist_ok=True)
    engrave_dir = args.out_dir / "engrave_masks_smoothed"
    engrave_dir.mkdir(exist_ok=True)

    final_mask_path = args.out_dir / "final_engraved_mask.png"
    engraved_body_path = args.out_dir / "debug_engraved_body_mask.png"
    body_mask_path = args.out_dir / "body_mask.png"
    extended_labels_path = args.out_dir / "extended_region_labels.npz"
    stitched_svg_path = args.out_dir / "final_stitched.svg"
    layered_svg_path = args.out_dir / "final_letter_layers.svg"
    preview_path = args.out_dir / "final_stitched_preview.png"
    white_preview_path = args.out_dir / "final_stitched_preview_white.png"
    layered_preview_path = args.out_dir / "final_letter_layers_preview.png"
    save_mask(final_mask_path, stitched)
    save_mask(engraved_body_path, engraved_body)
    save_mask(body_mask_path, body)
    np.savez_compressed(extended_labels_path, labels=extended_labels.astype(np.int16))
    for idx, mask in sorted(letter_masks.items()):
        save_mask(letter_dir / f"edge_{idx + edge_start:03d}_{letters[idx]}.png", mask)
        save_mask(engrave_dir / f"edge_{idx + edge_start:03d}_{letters[idx]}.png", clipped_engraves[idx])

    write_stitched_svg(
        stitched_svg_path,
        stitched,
        color,
        args.spline_smooth,
        args.spline_sample_factor,
        args.spline_epsilon,
        args.vector_mode,
        args.sdf_upscale,
        args.svg_max_inset_px,
        args.min_contour_area,
        args.svg_point_spacing,
    )
    write_layered_svg(
        layered_svg_path,
        letter_masks,
        letters,
        edge_start,
        color,
        args.spline_smooth,
        args.spline_sample_factor,
        args.spline_epsilon,
        args.vector_mode,
        args.sdf_upscale,
        args.svg_max_inset_px,
        args.min_contour_area,
        args.svg_point_spacing,
    )
    ET.parse(stitched_svg_path)
    ET.parse(layered_svg_path)
    render_svg(stitched_svg_path, preview_path)
    render_svg(layered_svg_path, layered_preview_path)
    save_white_preview(preview_path, white_preview_path)

    rendered = rendered_foreground(preview_path)
    intersection = int(np.count_nonzero(rendered & stitched))
    union = int(np.count_nonzero(rendered | stitched))
    iou = float(intersection / union) if union else 1.0
    layered_rendered = rendered_foreground(layered_preview_path)
    layered_intersection = int(np.count_nonzero(layered_rendered & stitched))
    layered_union = int(np.count_nonzero(layered_rendered | stitched))
    layered_iou = float(layered_intersection / layered_union) if layered_union else 1.0
    overlap = np.zeros(labels.shape, dtype=np.uint16)
    for mask in letter_masks.values():
        overlap += mask.astype(np.uint16)
    overlap_pixels = int(np.count_nonzero(overlap > 1))
    measured_gap = minimum_pairwise_gap(letter_masks)
    smallest_component = minimum_component_area(letter_masks)
    required_gap = int(np.ceil(args.min_gap_px)) + 1 if args.min_gap_px > 0 else 0
    expected_pixels = int(stitched.sum())
    pass_validation = bool(
        letter_masks
        and expected_pixels > 0
        and overlap_pixels == 0
        and (measured_gap is None or measured_gap >= required_gap)
        and (smallest_component is None or smallest_component >= args.mask_min_island_area)
        and iou >= args.min_svg_iou
        and layered_iou >= args.min_svg_iou
    )
    report = {
        "pass": pass_validation,
        "stage2_dir": str(args.stage2_dir.resolve()),
        "inputs": {
            "region_labels": str(region_path.resolve()),
            "engrave_masks": None if args.letter_mask_npz is not None else str(input_mask_path.resolve()),
            "letter_masks": str(input_mask_path.resolve()) if args.letter_mask_npz is not None else None,
            "body_mask": str(body_path.resolve()),
        },
        "letters": letters,
        "letter_count": len(letter_masks),
        "canvas": {"width": int(labels.shape[1]), "height": int(labels.shape[0])},
        "pixels": {
            "region": int(np.count_nonzero(labels >= 0)),
            "body": int(body.sum()),
            "body_reassigned_to_nearest_region": int(np.count_nonzero(body & (labels < 0))),
            "engrave_raw_clipped": int(sum(mask.sum() for mask in raw_clipped_engraves.values())),
            "engrave_smoothed": int(sum(mask.sum() for mask in clipped_engraves.values())),
            "final": expected_pixels,
            "letter_overlap": overlap_pixels,
            "minimum_letter_gap_chebyshev": measured_gap,
            "required_letter_gap_chebyshev": required_gap,
            "minimum_component_area": smallest_component,
        },
        "svg_raster_iou": iou,
        "layered_svg_raster_iou": layered_iou,
        "min_svg_iou": float(args.min_svg_iou),
        "vectorization": {
            "mode": args.vector_mode,
            "spline_smooth": float(args.spline_smooth),
            "sample_factor": float(args.spline_sample_factor),
            "sdf_upscale": float(args.sdf_upscale),
            "max_inset_px": float(args.svg_max_inset_px),
            "min_contour_area": float(args.min_contour_area),
            "point_spacing": float(args.svg_point_spacing),
            "engrave_smooth_sigma": float(args.engrave_smooth_sigma),
            "engrave_min_area_ratio": float(args.engrave_min_area_ratio),
            "engrave_allow_grow": bool(args.engrave_allow_grow),
            "min_gap_px": float(args.min_gap_px),
            "post_place_erode_px": int(args.post_place_erode_px),
            "mask_min_island_area": int(args.mask_min_island_area),
            "mask_min_island_ratio": float(args.mask_min_island_ratio),
            "letter_smooth_sigma": float(args.letter_smooth_sigma),
            "letter_hole_guard_px": int(args.letter_hole_guard_px),
        },
        "letter_placement": placement_log,
        "outputs": {
            "mask": str(final_mask_path.resolve()),
            "debug_engraved_body_mask": str(engraved_body_path.resolve()),
            "body_mask": str(body_mask_path.resolve()),
            "extended_region_labels": str(extended_labels_path.resolve()),
            "stitched_svg": str(stitched_svg_path.resolve()),
            "layered_svg": str(layered_svg_path.resolve()),
            "preview": str(preview_path.resolve()),
            "preview_white": str(white_preview_path.resolve()),
            "layered_preview": str(layered_preview_path.resolve()),
        },
    }
    report_path = args.out_dir / "acceptance.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not pass_validation:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
