#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def normalize_edges(edges: np.ndarray, node_count: int) -> np.ndarray:
    array = np.asarray(edges, dtype=np.int32).reshape(-1, 2)
    valid = (
        (array[:, 0] >= 0)
        & (array[:, 1] >= 0)
        & (array[:, 0] < node_count)
        & (array[:, 1] < node_count)
        & (array[:, 0] != array[:, 1])
    )
    array = array[valid]
    return np.unique(np.sort(array, axis=1), axis=0) if len(array) else array


def graph_adjacency(edges: np.ndarray, node_count: int) -> list[list[int]]:
    adjacency = [[] for _ in range(node_count)]
    for left, right in edges:
        adjacency[int(left)].append(int(right))
        adjacency[int(right)].append(int(left))
    return adjacency


def load_standard_skeleton(std_dir: Path, character: str) -> tuple[np.ndarray, np.ndarray, Path]:
    candidates = []
    for value in (character, character.lower(), character.upper()):
        path = std_dir / f"{value}_outline_binding.npz"
        if path not in candidates:
            candidates.append(path)
    source_path = next((path for path in candidates if path.exists()), None)
    if source_path is None:
        raise FileNotFoundError(f"standard skeleton not found for {character!r} in {std_dir}")
    with np.load(source_path, allow_pickle=True) as data:
        if "joint_xy" not in data or "graph_edges" not in data:
            raise KeyError(f"standard skeleton missing joint_xy/graph_edges: {source_path}")
        points = np.asarray(data["joint_xy"], dtype=np.float64).reshape(-1, 2)
        edges = normalize_edges(data["graph_edges"], len(points))
    return points, edges, source_path


def fit_similarity(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, dict]:
    if source.shape != target.shape or len(source) < 2:
        raise ValueError(f"similarity fit requires corresponding point arrays, got {source.shape} and {target.shape}")
    source_center = np.mean(source, axis=0)
    target_center = np.mean(target, axis=0)
    source_centered = source - source_center
    target_centered = target - target_center
    covariance = source_centered.T @ target_centered
    left, singular_values, right_transpose = np.linalg.svd(covariance)
    rotation = left @ right_transpose
    if float(np.linalg.det(rotation)) < 0.0:
        left[:, -1] *= -1.0
        singular_values[-1] *= -1.0
        rotation = left @ right_transpose
    denominator = float(np.sum(source_centered * source_centered))
    scale = float(np.sum(singular_values) / max(denominator, 1e-12))
    translation = target_center - scale * (source_center @ rotation)
    fitted = scale * (source @ rotation) + translation
    residuals = np.linalg.norm(fitted - target, axis=1)
    angle_degrees = float(np.degrees(np.arctan2(rotation[0, 1], rotation[0, 0])))
    return fitted, {
        "scale": scale,
        "rotation_degrees": angle_degrees,
        "translation": translation.tolist(),
        "rms_error_px": float(np.sqrt(np.mean(residuals * residuals))),
        "max_error_px": float(np.max(residuals)),
    }


def direction_reference_node(node: int, points: np.ndarray, adjacency: list[list[int]]) -> int:
    previous = int(node)
    current = int(adjacency[node][0])
    visited = {int(node)}
    while float(np.linalg.norm(points[node] - points[current])) <= 1e-8:
        visited.add(current)
        candidates = [neighbor for neighbor in adjacency[current] if neighbor not in visited]
        if not candidates:
            break
        previous, current = current, int(candidates[0])
    return current if current != node else previous


def endpoint_ray(
    endpoint: np.ndarray,
    previous: np.ndarray,
    region: np.ndarray,
    outside_padding: float,
) -> tuple[np.ndarray, np.ndarray, bool]:
    direction = np.asarray(endpoint, dtype=np.float64) - np.asarray(previous, dtype=np.float64)
    norm = float(np.linalg.norm(direction))
    if norm <= 1e-8:
        return np.asarray(endpoint, dtype=np.float64), np.zeros(2, dtype=np.float64), False
    direction /= norm
    height, width = region.shape
    max_distance = int(np.ceil(np.hypot(height, width))) + 2
    exit_distance = None
    for distance in range(1, max_distance + 1):
        point = np.asarray(endpoint, dtype=np.float64) + direction * float(distance)
        x = int(round(float(point[0])))
        y = int(round(float(point[1])))
        if x < 0 or x >= width or y < 0 or y >= height or not region[y, x]:
            exit_distance = float(distance)
            break
    if exit_distance is None:
        exit_distance = float(max_distance)
    ray_end = np.asarray(endpoint, dtype=np.float64) + direction * (exit_distance + float(outside_padding))
    ray_end[0] = np.clip(ray_end[0], 0.0, float(width - 1))
    ray_end[1] = np.clip(ray_end[1], 0.0, float(height - 1))
    return ray_end, direction, bool(exit_distance < float(max_distance))


def draw_line_mask(
    shape: tuple[int, int],
    segments: list[tuple[np.ndarray, np.ndarray]],
    width: int,
    round_caps: bool,
) -> np.ndarray:
    image = Image.new("L", (shape[1], shape[0]), 0)
    draw = ImageDraw.Draw(image)
    radius = max(1, int(round(width / 2)))
    for start, end in segments:
        coordinates = (float(start[0]), float(start[1]), float(end[0]), float(end[1]))
        draw.line(coordinates, fill=255, width=int(width))
        if round_caps:
            for point in (start, end):
                draw.ellipse(
                    (
                        float(point[0]) - radius,
                        float(point[1]) - radius,
                        float(point[0]) + radius,
                        float(point[1]) + radius,
                    ),
                    fill=255,
                )
    return np.asarray(image, dtype=np.uint8) > 0


def crop_box(region: np.ndarray, padding: int) -> tuple[int, int, int, int]:
    ys, xs = np.where(region)
    if len(xs) == 0:
        return 0, 0, region.shape[1], region.shape[0]
    return (
        max(0, int(xs.min()) - padding),
        max(0, int(ys.min()) - padding),
        min(region.shape[1], int(xs.max()) + padding + 1),
        min(region.shape[0], int(ys.max()) + padding + 1),
    )


def save_overlay(
    path: Path,
    region: np.ndarray,
    thick_mask: np.ndarray,
    points: np.ndarray,
    edges: np.ndarray,
    fitted_standard_points: np.ndarray,
    standard_edges: np.ndarray,
    rays: list[dict],
    crop_padding: int,
) -> None:
    image = np.full((*region.shape, 3), 255, dtype=np.uint8)
    image[region] = np.array([246, 211, 220], dtype=np.uint8)
    image[thick_mask] = np.array([45, 45, 45], dtype=np.uint8)
    canvas = Image.fromarray(image, mode="RGB")
    draw = ImageDraw.Draw(canvas)
    for left, right in edges:
        draw.line(
            (
                float(points[left, 0]),
                float(points[left, 1]),
                float(points[right, 0]),
                float(points[right, 1]),
            ),
            fill=(255, 40, 125),
            width=2,
        )
    for left, right in standard_edges:
        draw.line(
            (
                float(fitted_standard_points[left, 0]),
                float(fitted_standard_points[left, 1]),
                float(fitted_standard_points[right, 0]),
                float(fitted_standard_points[right, 1]),
            ),
            fill=(20, 205, 95),
            width=3,
        )
    for ray in rays:
        endpoint = np.asarray(ray["endpoint"], dtype=np.float64)
        ray_end = np.asarray(ray["ray_end"], dtype=np.float64)
        draw.line(
            (float(endpoint[0]), float(endpoint[1]), float(ray_end[0]), float(ray_end[1])),
            fill=(0, 170, 235),
            width=3,
        )
        radius = 4
        draw.ellipse(
            (
                float(endpoint[0]) - radius,
                float(endpoint[1]) - radius,
                float(endpoint[0]) + radius,
                float(endpoint[1]) + radius,
            ),
            fill=(255, 210, 0),
            outline=(30, 30, 30),
            width=1,
        )
    canvas.crop(crop_box(region, crop_padding)).save(path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Visualize thickened letter skeletons with an outward ray from every degree-1 graph node."
    )
    parser.add_argument("--skel-npz", type=Path, required=True)
    parser.add_argument("--region-npz", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--std-dir",
        type=Path,
        default=Path("/mnt/d/code/word2vg/pipe/pipeline/ttf2besizer/out_stage_100px_fixed_spur_super_mesh"),
    )
    parser.add_argument("--stroke-width-px", type=int, default=25)
    parser.add_argument("--ray-outside-padding-px", type=float, default=8.0)
    parser.add_argument("--crop-padding-px", type=int, default=20)
    args = parser.parse_args()

    if args.stroke_width_px < 1:
        raise ValueError("--stroke-width-px must be positive")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with np.load(args.region_npz) as data:
        labels = np.asarray(data["labels"], dtype=np.int32)

    thick_masks = {}
    ray_masks = {}
    fitted_standard_skeletons = {}
    reports = []
    with np.load(args.skel_npz, allow_pickle=True) as skeleton:
        source_width = int(np.asarray(skeleton["W"]).item()) if "W" in skeleton else labels.shape[1]
        source_height = int(np.asarray(skeleton["H"]).item()) if "H" in skeleton else labels.shape[0]
        indices = sorted(int(key.rsplit("_", 1)[-1]) for key in skeleton.files if key.startswith("skel_P_edge_"))
        for index in indices:
            points = np.asarray(skeleton[f"skel_P_edge_{index:03d}"], dtype=np.float64).reshape(-1, 2)
            points[:, 0] *= labels.shape[1] / max(1, source_width)
            points[:, 1] *= labels.shape[0] / max(1, source_height)
            edges = normalize_edges(skeleton[f"skel_G_edge_{index:03d}"], len(points))
            character_key = f"skel_char_edge_{index:03d}"
            character = str(np.asarray(skeleton[character_key]).item()) if character_key in skeleton else ""
            region = labels == index
            adjacency = graph_adjacency(edges, len(points))
            standard_points, standard_edges, standard_path = load_standard_skeleton(args.std_dir, character)
            if len(standard_points) != len(points) or not np.array_equal(standard_edges, edges):
                raise ValueError(
                    f"standard/target topology mismatch for {index:03d} {character}: "
                    f"nodes {len(standard_points)} != {len(points)} or edges differ"
                )
            fitted_standard_points, similarity = fit_similarity(standard_points, points)
            standard_adjacency = graph_adjacency(standard_edges, len(standard_points))

            skeleton_segments = [(points[int(left)], points[int(right)]) for left, right in edges]
            ray_segments = []
            ray_records = []
            degree_one_nodes = [node for node, neighbors in enumerate(adjacency) if len(neighbors) == 1]
            for node in degree_one_nodes:
                previous_node = adjacency[node][0]
                reference_node = direction_reference_node(node, fitted_standard_points, standard_adjacency)
                ray_end, direction, reaches_region_exterior = endpoint_ray(
                    points[node],
                    points[node] - (fitted_standard_points[node] - fitted_standard_points[reference_node]),
                    region,
                    args.ray_outside_padding_px,
                )
                ray_segments.append((points[node], ray_end))
                ray_records.append(
                    {
                        "node": int(node),
                        "previous_node": int(previous_node),
                        "direction_reference_node": int(reference_node),
                        "fitted_standard_endpoint": fitted_standard_points[node].tolist(),
                        "fitted_standard_previous": fitted_standard_points[reference_node].tolist(),
                        "endpoint": points[node].tolist(),
                        "direction": direction.tolist(),
                        "ray_end": ray_end.tolist(),
                        "reaches_region_exterior": reaches_region_exterior,
                    }
                )

            skeleton_mask = draw_line_mask(region.shape, skeleton_segments, args.stroke_width_px, round_caps=True)
            ray_mask_unclipped = draw_line_mask(region.shape, ray_segments, args.stroke_width_px, round_caps=False)
            thick_mask = (skeleton_mask | ray_mask_unclipped) & region
            thick_masks[f"thick_edge_{index:03d}"] = thick_mask.astype(np.uint8)
            ray_masks[f"ray_edge_{index:03d}"] = (ray_mask_unclipped & region).astype(np.uint8)
            fitted_standard_skeletons[f"points_edge_{index:03d}"] = fitted_standard_points
            fitted_standard_skeletons[f"edges_edge_{index:03d}"] = standard_edges
            save_overlay(
                args.out_dir / f"{index:03d}_{character}_thick_rays_overlay.png",
                region,
                thick_mask,
                points,
                edges,
                fitted_standard_points,
                standard_edges,
                ray_records,
                args.crop_padding_px,
            )
            Image.fromarray((thick_mask.astype(np.uint8) * 255), mode="L").crop(
                crop_box(region, args.crop_padding_px)
            ).save(args.out_dir / f"{index:03d}_{character}_thick_mask.png")
            reports.append(
                {
                    "index": int(index),
                    "character": character,
                    "node_count": int(len(points)),
                    "edge_count": int(len(edges)),
                    "degree_one_count": int(len(degree_one_nodes)),
                    "ray_count": int(len(ray_records)),
                    "all_degree_one_nodes_have_rays": bool(len(degree_one_nodes) == len(ray_records)),
                    "all_rays_reach_region_exterior": bool(
                        all(ray["reaches_region_exterior"] for ray in ray_records)
                    ),
                    "stroke_width_px": int(args.stroke_width_px),
                    "standard_skeleton": str(standard_path.resolve()),
                    "similarity_transform": similarity,
                    "region_pixels": int(region.sum()),
                    "thick_pixels": int(thick_mask.sum()),
                    "rays": ray_records,
                }
            )

    thick_path = args.out_dir / "thick_skeleton_masks.npz"
    ray_path = args.out_dir / "degree_one_ray_masks.npz"
    fitted_standard_path = args.out_dir / "fitted_standard_skeletons.npz"
    np.savez_compressed(thick_path, **thick_masks)
    np.savez_compressed(ray_path, **ray_masks)
    np.savez_compressed(fitted_standard_path, **fitted_standard_skeletons)
    summary = {
        "pass": bool(
            all(
                report["all_degree_one_nodes_have_rays"] and report["all_rays_reach_region_exterior"]
                for report in reports
            )
        ),
        "thick_mask_npz": str(thick_path.resolve()),
        "ray_mask_npz": str(ray_path.resolve()),
        "fitted_standard_skeleton_npz": str(fitted_standard_path.resolve()),
        "letters": reports,
    }
    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
