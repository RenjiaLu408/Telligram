#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

from render_thick_skeleton_rays import (
    crop_box,
    direction_reference_node,
    draw_line_mask,
    endpoint_ray,
    fit_similarity,
    graph_adjacency,
    load_standard_skeleton,
    normalize_edges,
)


PART_COLORS = np.asarray(
    [
        [239, 83, 80],
        [250, 185, 45],
        [45, 165, 235],
        [55, 195, 115],
        [170, 95, 220],
        [240, 105, 170],
        [55, 195, 195],
        [145, 175, 55],
    ],
    dtype=np.uint8,
)


def build_rays(
    points: np.ndarray,
    edges: np.ndarray,
    fitted_standard_points: np.ndarray,
    standard_edges: np.ndarray,
    region: np.ndarray,
    outside_padding: float,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[dict]]:
    adjacency = graph_adjacency(edges, len(points))
    standard_adjacency = graph_adjacency(standard_edges, len(fitted_standard_points))
    segments = []
    records = []
    for node, neighbors in enumerate(adjacency):
        if len(neighbors) != 1:
            continue
        reference_node = direction_reference_node(node, fitted_standard_points, standard_adjacency)
        direction_vector = fitted_standard_points[node] - fitted_standard_points[reference_node]
        ray_end, direction, reaches_exterior = endpoint_ray(
            points[node],
            points[node] - direction_vector,
            region,
            outside_padding,
        )
        segments.append((points[node], ray_end))
        records.append(
            {
                "node": int(node),
                "direction_reference_node": int(reference_node),
                "direction": direction.tolist(),
                "ray_end": ray_end.tolist(),
                "reaches_region_exterior": bool(reaches_exterior),
            }
        )
    return segments, records


def extract_parts(
    region: np.ndarray,
    partition_barrier: np.ndarray,
    min_part_area: int,
) -> tuple[np.ndarray, list[dict]]:
    raw_labels, raw_count = ndi.label(region & ~partition_barrier, structure=np.ones((3, 3), dtype=bool))
    components = []
    for raw_id in range(1, raw_count + 1):
        mask = raw_labels == raw_id
        area = int(mask.sum())
        if area < min_part_area:
            continue
        ys, xs = np.where(mask)
        components.append(
            {
                "raw_id": int(raw_id),
                "area": area,
                "centroid": [float(np.mean(xs)), float(np.mean(ys))],
            }
        )
    components.sort(key=lambda item: (item["centroid"][1], item["centroid"][0]))
    labels = np.zeros_like(raw_labels, dtype=np.int16)
    for part_id, component in enumerate(components, 1):
        labels[raw_labels == component["raw_id"]] = part_id
        component["part_id"] = int(part_id)
    return labels, components


def classify_parts(
    region: np.ndarray,
    part_labels: np.ndarray,
    parts: list[dict],
    active: bool,
    internal_max_exposure: float,
    arch_max_exposure: float,
) -> None:
    structure = np.ones((3, 3), dtype=bool)
    region_boundary = region & ~ndi.binary_erosion(region, structure=structure)
    region_depth = ndi.distance_transform_edt(region)
    for part in parts:
        mask = part_labels == int(part["part_id"])
        boundary = mask & ~ndi.binary_erosion(mask, structure=structure)
        perimeter_pixels = int(boundary.sum())
        exterior_contact_pixels = int(np.count_nonzero(mask & region_boundary))
        exposure_ratio = float(exterior_contact_pixels) / float(max(1, perimeter_pixels))
        if not active:
            part_class = "ignored"
        elif exposure_ratio <= float(internal_max_exposure):
            part_class = "internal"
        elif exposure_ratio <= float(arch_max_exposure):
            part_class = "arch"
        else:
            part_class = "external"
        part.update(
            {
                "class": part_class,
                "perimeter_pixels": perimeter_pixels,
                "exterior_contact_pixels": exterior_contact_pixels,
                "exposure_ratio": exposure_ratio,
                "max_region_depth_px": float(np.max(region_depth[mask])) if np.any(mask) else 0.0,
                "carve_allowed": bool(part_class in {"internal", "arch"}),
            }
        )


def build_carve_candidates(
    part_labels: np.ndarray,
    parts: list[dict],
    shrink_px: float,
) -> tuple[np.ndarray, dict[int, int]]:
    candidate = np.zeros_like(part_labels, dtype=bool)
    core_areas = {}
    for part in parts:
        if not part["carve_allowed"]:
            continue
        mask = part_labels == int(part["part_id"])
        core = mask & (ndi.distance_transform_edt(mask) >= float(shrink_px))
        candidate |= core
        core_areas[int(part["part_id"])] = int(core.sum())
    return candidate, core_areas


def promote_open_branch_sectors(
    parts: list[dict],
    edges: np.ndarray,
    node_count: int,
) -> None:
    degrees = np.zeros((node_count,), dtype=np.int32)
    for left, right in edges:
        degrees[int(left)] += 1
        degrees[int(right)] += 1
    leaf_nodes = set(np.where(degrees == 1)[0].tolist())
    high_junction_nodes = set(np.where(degrees >= 4)[0].tolist())
    graph_component_count = 0
    adjacency = graph_adjacency(edges, node_count)
    visited = set()
    for node in range(node_count):
        if node in visited or not adjacency[node]:
            continue
        graph_component_count += 1
        queue = [node]
        visited.add(node)
        for current in queue:
            for neighbor in adjacency[current]:
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(neighbor)
    cycle_rank = int(len(edges) - node_count + graph_component_count)
    for part in parts:
        boundary_nodes = set()
        for edge_index in part.get("edge_indices", []):
            boundary_nodes.update(int(value) for value in edges[int(edge_index)])
        leaves = sorted(boundary_nodes & leaf_nodes)
        junctions = sorted(boundary_nodes & high_junction_nodes)
        is_open_branch_sector = bool(cycle_rank == 0 and len(junctions) > 0 and len(leaves) >= 2)
        part.update(
            {
                "boundary_leaf_nodes": leaves,
                "boundary_high_junction_nodes": junctions,
                "open_branch_sector": is_open_branch_sector,
            }
        )
        if part["class"] == "external" and is_open_branch_sector:
            part["class"] = "branch_sector"
            part["carve_allowed"] = True


def sample_label(labels: np.ndarray, point: np.ndarray) -> int:
    x = int(round(float(point[0])))
    y = int(round(float(point[1])))
    if x < 0 or x >= labels.shape[1] or y < 0 or y >= labels.shape[0]:
        return 0
    return int(labels[y, x])


def side_part_at(
    labels: np.ndarray,
    point: np.ndarray,
    normal: np.ndarray,
    sign: float,
    probe_start: float,
    probe_max: float,
) -> int:
    for distance in np.arange(probe_start, probe_max + 0.5, 1.0):
        part_id = sample_label(labels, point + normal * float(sign * distance))
        if part_id > 0:
            return part_id
    return 0


def classify_edge_sides(
    points: np.ndarray,
    edges: np.ndarray,
    part_labels: np.ndarray,
    probe_start: float,
    probe_max: float,
    samples_per_edge: int,
) -> list[dict]:
    records = []
    for edge_index, (left, right) in enumerate(edges):
        start = points[int(left)]
        end = points[int(right)]
        tangent = end - start
        norm = float(np.linalg.norm(tangent))
        if norm <= 1e-8:
            records.append(
                {
                    "edge_index": int(edge_index),
                    "nodes": [int(left), int(right)],
                    "left_part": 0,
                    "right_part": 0,
                    "part_ids": [],
                    "samples": [],
                }
            )
            continue
        normal = np.asarray([-tangent[1], tangent[0]], dtype=np.float64) / norm
        sample_records = []
        left_counts = {}
        right_counts = {}
        count = max(2, int(samples_per_edge))
        for sample_index in range(count):
            t0 = float(sample_index) / float(count)
            t1 = float(sample_index + 1) / float(count)
            midpoint = start * (1.0 - (t0 + t1) * 0.5) + end * ((t0 + t1) * 0.5)
            left_part = side_part_at(part_labels, midpoint, normal, 1.0, probe_start, probe_max)
            right_part = side_part_at(part_labels, midpoint, normal, -1.0, probe_start, probe_max)
            if left_part > 0:
                left_counts[left_part] = left_counts.get(left_part, 0) + 1
            if right_part > 0:
                right_counts[right_part] = right_counts.get(right_part, 0) + 1
            sample_records.append(
                {
                    "t0": t0,
                    "t1": t1,
                    "left_part": int(left_part),
                    "right_part": int(right_part),
                }
            )

        def dominant(counts: dict[int, int]) -> int:
            return max(counts, key=lambda key: (counts[key], -key)) if counts else 0

        records.append(
            {
                "edge_index": int(edge_index),
                "nodes": [int(left), int(right)],
                "left_part": int(dominant(left_counts)),
                "right_part": int(dominant(right_counts)),
                "part_ids": sorted(set(left_counts) | set(right_counts)),
                "samples": sample_records,
            }
        )
    return records


def tint(color: np.ndarray, amount: float = 0.72) -> np.ndarray:
    return np.clip(color.astype(np.float64) * (1.0 - amount) + 255.0 * amount, 0, 255).astype(np.uint8)


def draw_parts_image(
    path: Path,
    region: np.ndarray,
    partition_barrier: np.ndarray,
    part_labels: np.ndarray,
    parts: list[dict],
    crop_padding: int,
) -> None:
    image = np.full((*region.shape, 3), 255, dtype=np.uint8)
    image[region] = np.asarray([246, 211, 220], dtype=np.uint8)
    for part in parts:
        color = PART_COLORS[(part["part_id"] - 1) % len(PART_COLORS)]
        image[part_labels == part["part_id"]] = color
    image[partition_barrier] = np.asarray([30, 30, 30], dtype=np.uint8)
    canvas = Image.fromarray(image, mode="RGB")
    draw = ImageDraw.Draw(canvas)
    for part in parts:
        x, y = part["centroid"]
        draw.text((x - 6, y - 6), f"P{part['part_id']}", fill=(0, 0, 0))
    canvas.crop(crop_box(region, crop_padding)).save(path)


def draw_classification_image(
    path: Path,
    region: np.ndarray,
    partition_barrier: np.ndarray,
    part_labels: np.ndarray,
    parts: list[dict],
    carve_candidate: np.ndarray,
    crop_padding: int,
) -> None:
    class_colors = {
        "external": np.asarray([210, 215, 220], dtype=np.uint8),
        "arch": np.asarray([245, 165, 55], dtype=np.uint8),
        "internal": np.asarray([80, 145, 235], dtype=np.uint8),
        "branch_sector": np.asarray([70, 195, 160], dtype=np.uint8),
        "ignored": np.asarray([235, 215, 220], dtype=np.uint8),
    }
    image = np.full((*region.shape, 3), 255, dtype=np.uint8)
    image[region] = np.asarray([246, 211, 220], dtype=np.uint8)
    for part in parts:
        mask = part_labels == int(part["part_id"])
        image[mask] = class_colors[part["class"]]
    image[carve_candidate] = np.asarray([135, 60, 190], dtype=np.uint8)
    image[partition_barrier] = np.asarray([30, 30, 30], dtype=np.uint8)
    canvas = Image.fromarray(image, mode="RGB")
    draw = ImageDraw.Draw(canvas)
    for part in parts:
        x, y = part["centroid"]
        label = f"P{part['part_id']} {part['class']} {part['exposure_ratio']:.2f}"
        draw.text((x - 12, y - 6), label, fill=(0, 0, 0))
    canvas.crop(crop_box(region, crop_padding)).save(path)


def draw_ownership_overlay(
    path: Path,
    region: np.ndarray,
    thick_mask: np.ndarray,
    part_labels: np.ndarray,
    parts: list[dict],
    target_points: np.ndarray,
    target_edges: np.ndarray,
    fitted_standard_points: np.ndarray,
    edge_records: list[dict],
    rays: list[tuple[np.ndarray, np.ndarray]],
    active: bool,
    band_offset: float,
    band_width: int,
    crop_padding: int,
) -> None:
    image = np.full((*region.shape, 3), 255, dtype=np.uint8)
    image[region] = np.asarray([246, 211, 220], dtype=np.uint8)
    if active:
        for part in parts:
            color = PART_COLORS[(part["part_id"] - 1) % len(PART_COLORS)]
            image[part_labels == part["part_id"]] = tint(color)
    image[thick_mask] = np.asarray([45, 45, 45], dtype=np.uint8)
    canvas = Image.fromarray(image, mode="RGB")
    draw = ImageDraw.Draw(canvas)
    for left, right in target_edges:
        draw.line(
            (
                float(target_points[left, 0]),
                float(target_points[left, 1]),
                float(target_points[right, 0]),
                float(target_points[right, 1]),
            ),
            fill=(255, 35, 125),
            width=2,
        )
    if active:
        for record in edge_records:
            left_node, right_node = record["nodes"]
            start = fitted_standard_points[left_node]
            end = fitted_standard_points[right_node]
            tangent = end - start
            norm = float(np.linalg.norm(tangent))
            if norm <= 1e-8:
                continue
            normal = np.asarray([-tangent[1], tangent[0]], dtype=np.float64) / norm
            for sample in record["samples"]:
                segment_start = start * (1.0 - sample["t0"]) + end * sample["t0"]
                segment_end = start * (1.0 - sample["t1"]) + end * sample["t1"]
                for sign, key in ((1.0, "left_part"), (-1.0, "right_part")):
                    part_id = int(sample[key])
                    if part_id <= 0:
                        continue
                    offset = normal * float(sign * band_offset)
                    color = tuple(int(value) for value in PART_COLORS[(part_id - 1) % len(PART_COLORS)])
                    draw.line(
                        (
                            float(segment_start[0] + offset[0]),
                            float(segment_start[1] + offset[1]),
                            float(segment_end[0] + offset[0]),
                            float(segment_end[1] + offset[1]),
                        ),
                        fill=color,
                        width=int(band_width),
                    )
    for left, right in target_edges:
        draw.line(
            (
                float(fitted_standard_points[left, 0]),
                float(fitted_standard_points[left, 1]),
                float(fitted_standard_points[right, 0]),
                float(fitted_standard_points[right, 1]),
            ),
            fill=(20, 205, 95),
            width=2,
        )
    for start, end in rays:
        draw.line((float(start[0]), float(start[1]), float(end[0]), float(end[1])), fill=(0, 170, 235), width=3)
    canvas.crop(crop_box(region, crop_padding)).save(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Color skeleton sides by the region parts they bound.")
    parser.add_argument("--skel-npz", type=Path, required=True)
    parser.add_argument("--region-npz", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--std-dir",
        type=Path,
        default=Path("/mnt/d/code/word2vg/pipe/pipeline/ttf2besizer/out_stage_100px_fixed_spur_super_mesh"),
    )
    parser.add_argument("--stroke-width-px", type=int, default=25)
    parser.add_argument("--partition-barrier-width-px", type=int, default=3)
    parser.add_argument("--min-part-area-px", type=int, default=64)
    parser.add_argument("--internal-max-exposure", type=float, default=0.05)
    parser.add_argument("--arch-max-exposure", type=float, default=0.35)
    parser.add_argument("--carve-shrink-px", type=float, default=8.0)
    parser.add_argument("--side-probe-max-px", type=float, default=18.0)
    parser.add_argument("--samples-per-edge", type=int, default=8)
    parser.add_argument("--band-offset-px", type=float, default=3.0)
    parser.add_argument("--band-width-px", type=int, default=4)
    parser.add_argument("--ray-outside-padding-px", type=float, default=8.0)
    parser.add_argument("--crop-padding-px", type=int, default=20)
    parser.add_argument("--skip-part-chars", type=str, default="il")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with np.load(args.region_npz) as data:
        labels = np.asarray(data["labels"], dtype=np.int32)

    part_arrays = {}
    part_class_arrays = {}
    carve_candidate_arrays = {}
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
            character = str(np.asarray(skeleton[f"skel_char_edge_{index:03d}"]).item())
            region = labels == index
            standard_points, standard_edges, standard_path = load_standard_skeleton(args.std_dir, character)
            if len(standard_points) != len(points) or not np.array_equal(standard_edges, edges):
                raise ValueError(f"standard/target topology mismatch for {index:03d} {character}")
            fitted_standard_points, similarity = fit_similarity(standard_points, points)
            rays, ray_records = build_rays(
                points,
                edges,
                fitted_standard_points,
                standard_edges,
                region,
                args.ray_outside_padding_px,
            )
            skeleton_segments = [(points[int(left)], points[int(right)]) for left, right in edges]
            partition_barrier = draw_line_mask(
                region.shape,
                skeleton_segments + rays,
                args.partition_barrier_width_px,
                round_caps=False,
            ) & region
            skeleton_thick = draw_line_mask(
                region.shape,
                skeleton_segments,
                args.stroke_width_px,
                round_caps=True,
            )
            rays_thick = draw_line_mask(region.shape, rays, args.stroke_width_px, round_caps=False)
            thick_mask = (skeleton_thick | rays_thick) & region
            part_labels, parts = extract_parts(region, partition_barrier, args.min_part_area_px)
            active = character not in set(args.skip_part_chars)
            classify_parts(
                region,
                part_labels,
                parts,
                active,
                args.internal_max_exposure,
                args.arch_max_exposure,
            )
            probe_start = max(2.0, float(args.partition_barrier_width_px) * 0.5 + 1.0)
            edge_records = classify_edge_sides(
                points,
                edges,
                part_labels,
                probe_start,
                args.side_probe_max_px,
                args.samples_per_edge,
            )
            for part in parts:
                part["edge_indices"] = [
                    int(record["edge_index"])
                    for record in edge_records
                    if int(part["part_id"]) in record["part_ids"]
                ]
            promote_open_branch_sectors(parts, edges, len(points))
            carve_candidate, core_areas = build_carve_candidates(
                part_labels,
                parts,
                args.carve_shrink_px,
            )
            for part in parts:
                part["carve_core_area"] = int(core_areas.get(int(part["part_id"]), 0))
            class_codes = {"ignored": 0, "external": 1, "arch": 2, "internal": 3, "branch_sector": 4}
            part_class_map = np.zeros_like(part_labels, dtype=np.uint8)
            for part in parts:
                part_class_map[part_labels == int(part["part_id"])] = class_codes[part["class"]]
            part_arrays[f"parts_edge_{index:03d}"] = part_labels
            part_class_arrays[f"part_classes_edge_{index:03d}"] = part_class_map
            carve_candidate_arrays[f"carve_candidate_edge_{index:03d}"] = carve_candidate.astype(np.uint8)
            draw_parts_image(
                args.out_dir / f"{index:03d}_{character}_parts.png",
                region,
                partition_barrier,
                part_labels,
                parts,
                args.crop_padding_px,
            )
            draw_classification_image(
                args.out_dir / f"{index:03d}_{character}_part_classes.png",
                region,
                partition_barrier,
                part_labels,
                parts,
                carve_candidate,
                args.crop_padding_px,
            )
            draw_ownership_overlay(
                args.out_dir / f"{index:03d}_{character}_part_skeleton_overlay.png",
                region,
                thick_mask,
                part_labels,
                parts,
                points,
                edges,
                fitted_standard_points,
                edge_records,
                rays,
                active,
                args.band_offset_px,
                args.band_width_px,
                args.crop_padding_px,
            )
            shared_edges = [
                record["edge_index"]
                for record in edge_records
                if record["left_part"] > 0
                and record["right_part"] > 0
                and record["left_part"] != record["right_part"]
            ]
            parts_without_edges = [int(part["part_id"]) for part in parts if not part["edge_indices"]]
            reports.append(
                {
                    "index": int(index),
                    "character": character,
                    "active": bool(active),
                    "part_count": int(len(parts)),
                    "shared_edge_count": int(len(shared_edges)),
                    "shared_edge_indices": [int(value) for value in shared_edges],
                    "parts_without_skeleton_edges": parts_without_edges,
                    "standard_skeleton": str(standard_path.resolve()),
                    "similarity_transform": similarity,
                    "rays": ray_records,
                    "parts": parts,
                    "edges": edge_records,
                }
            )

    part_path = args.out_dir / "part_labels.npz"
    part_class_path = args.out_dir / "part_class_maps.npz"
    carve_candidate_path = args.out_dir / "carve_candidate_masks.npz"
    np.savez_compressed(part_path, **part_arrays)
    np.savez_compressed(part_class_path, **part_class_arrays)
    np.savez_compressed(carve_candidate_path, **carve_candidate_arrays)
    summary = {
        "pass": bool(
            all(
                all(ray["reaches_region_exterior"] for ray in report["rays"])
                and (
                    not report["active"]
                    or (
                        report["part_count"] >= 2
                        and not report["parts_without_skeleton_edges"]
                        and report["shared_edge_count"] > 0
                        and all(
                            (not part["carve_allowed"] and part["carve_core_area"] == 0)
                            or (part["carve_allowed"] and part["carve_core_area"] > 0)
                            for part in report["parts"]
                        )
                    )
                )
                for report in reports
            )
        ),
        "part_labels_npz": str(part_path.resolve()),
        "part_class_maps_npz": str(part_class_path.resolve()),
        "carve_candidate_masks_npz": str(carve_candidate_path.resolve()),
        "classification": {
            "internal_max_exposure": float(args.internal_max_exposure),
            "arch_max_exposure": float(args.arch_max_exposure),
            "carve_shrink_px": float(args.carve_shrink_px),
        },
        "letters": reports,
    }
    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
