#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi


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


def maximal_graph_chains(edges: np.ndarray, node_count: int) -> list[tuple[list[int], bool]]:
    neighbors = [[] for _ in range(node_count)]
    for left, right in edges:
        neighbors[int(left)].append(int(right))
        neighbors[int(right)].append(int(left))
    visited = set()
    chains = []

    def edge_key(left: int, right: int) -> tuple[int, int]:
        return min(left, right), max(left, right)

    for start in range(node_count):
        if len(neighbors[start]) == 2:
            continue
        for neighbor in neighbors[start]:
            if edge_key(start, neighbor) in visited:
                continue
            path = [start, neighbor]
            visited.add(edge_key(start, neighbor))
            previous, current = start, neighbor
            while len(neighbors[current]) == 2:
                next_node = neighbors[current][0] if neighbors[current][1] == previous else neighbors[current][1]
                if edge_key(current, next_node) in visited:
                    break
                path.append(next_node)
                visited.add(edge_key(current, next_node))
                previous, current = current, next_node
            chains.append((path, False))

    for left, right in edges:
        if edge_key(int(left), int(right)) in visited:
            continue
        start = int(left)
        path = [start, int(right)]
        visited.add(edge_key(start, int(right)))
        previous, current = start, int(right)
        while True:
            candidates = [node for node in neighbors[current] if node != previous]
            if not candidates:
                break
            next_node = candidates[0]
            if next_node == start:
                path.append(start)
                visited.add(edge_key(current, next_node))
                break
            if edge_key(current, next_node) in visited:
                break
            path.append(next_node)
            visited.add(edge_key(current, next_node))
            previous, current = current, next_node
        chains.append((path, path[-1] == start))
    return chains


def endpoint_extension(points: np.ndarray, path: list[int], at_start: bool, region: np.ndarray) -> list[tuple[float, float]]:
    endpoint_index = 0 if at_start else len(path) - 1
    direction_step = 1 if at_start else -1
    endpoint = points[path[endpoint_index]]
    neighbor = endpoint
    for offset in range(1, len(path)):
        candidate = points[path[endpoint_index + direction_step * offset]]
        if np.linalg.norm(endpoint - candidate) > 1e-6:
            neighbor = candidate
            break
    direction = endpoint - neighbor
    norm = float(np.linalg.norm(direction))
    if norm <= 1e-6:
        return [tuple(endpoint)]
    direction /= norm
    height, width = region.shape
    extension = [tuple(endpoint)]
    for distance in range(1, int(np.hypot(height, width)) + 2):
        point = endpoint + direction * float(distance)
        extension.append((float(point[0]), float(point[1])))
        x = int(round(float(point[0])))
        y = int(round(float(point[1])))
        if x < 0 or x >= width or y < 0 or y >= height or not region[y, x]:
            break
    return extension


def build_chain_barriers(
    points: np.ndarray,
    edges: np.ndarray,
    region: np.ndarray,
    barrier_width: int,
) -> tuple[np.ndarray, list[tuple[list[int], bool]]]:
    chains = maximal_graph_chains(edges, len(points))
    degree = np.zeros((len(points),), dtype=np.int32)
    for left, right in edges:
        degree[int(left)] += 1
        degree[int(right)] += 1
    labels = np.zeros(region.shape, dtype=np.int16)
    for chain_id, (path, closed) in enumerate(chains, 1):
        image = Image.new("L", (region.shape[1], region.shape[0]), 0)
        draw = ImageDraw.Draw(image)
        draw.line([tuple(points[node]) for node in path], fill=255, width=barrier_width, joint="curve")
        if not closed:
            if degree[path[0]] == 1:
                draw.line(endpoint_extension(points, path, True, region), fill=255, width=barrier_width)
            if degree[path[-1]] == 1:
                draw.line(endpoint_extension(points, path, False, region), fill=255, width=barrier_width)
        chain_mask = (np.asarray(image, dtype=np.uint8) > 0) & region
        labels[chain_mask] = chain_id
    return labels, chains


def mask_boundary(mask: np.ndarray) -> np.ndarray:
    return mask & ~ndi.binary_erosion(mask, structure=np.ones((3, 3), dtype=bool))


def render_opening_segments(
    points: np.ndarray,
    edges: np.ndarray,
    region: np.ndarray,
    barrier_width: int,
    offset_ratio: float,
    min_offset: float,
    max_offset: float,
    engrave_width: int,
    region_boundary_guard: float,
    min_face_area: int,
) -> tuple[np.ndarray, dict, np.ndarray, np.ndarray]:
    chain_labels, chains = build_chain_barriers(points, edges, region, barrier_width)
    barrier = chain_labels > 0
    faces, face_count = ndi.label(region & ~barrier, structure=np.ones((3, 3), dtype=bool))
    region_boundary = mask_boundary(region)
    region_depth = ndi.distance_transform_edt(region)
    distance_to_barrier = ndi.distance_transform_edt(~barrier)
    engraving = np.zeros_like(region)
    selected_faces = np.zeros_like(faces, dtype=np.int16)
    records = []
    selected_id = 0
    single_chain_counter = np.zeros_like(region)
    single_chain_tortuosity = 1.0
    if len(chains) == 1 and not chains[0][1]:
        path_points = points[np.asarray(chains[0][0], dtype=np.int32)]
        path_length = float(np.sum(np.linalg.norm(np.diff(path_points, axis=0), axis=1)))
        chord_length = float(np.linalg.norm(path_points[-1] - path_points[0]))
        single_chain_tortuosity = path_length / max(chord_length, 1e-6)
        if single_chain_tortuosity >= 1.25:
            polygon = Image.new("L", (region.shape[1], region.shape[0]), 0)
            ImageDraw.Draw(polygon).polygon([tuple(point) for point in path_points], fill=255)
            single_chain_counter = (np.asarray(polygon, dtype=np.uint8) > 0) & region
    for face_id in range(1, face_count + 1):
        face = faces == face_id
        area = int(face.sum())
        if area < int(min_face_area):
            continue
        adjacent = ndi.binary_dilation(face, structure=np.ones((3, 3), dtype=bool)) & barrier
        touching_chains = sorted(int(value) for value in np.unique(chain_labels[adjacent]) if value > 0)
        boundary_contact = int(np.count_nonzero(face & region_boundary))
        closed_face = boundary_contact == 0
        face_distances = distance_to_barrier[face]
        max_depth = float(np.max(face_distances)) if face_distances.size else 0.0
        raw_offset = max_depth * float(offset_ratio)
        open_between_chains = (
            boundary_contact > 0
            and len(touching_chains) >= 2
            and raw_offset < float(max_offset)
        )
        counter_overlap = float(np.count_nonzero(face & single_chain_counter)) / float(max(1, area))
        open_single_chain_counter = bool(
            boundary_contact > 0
            and len(touching_chains) == 1
            and single_chain_tortuosity >= 1.25
            and counter_overlap >= 0.50
        )
        open_face = bool(open_between_chains or open_single_chain_counter)
        selected = bool(closed_face or open_face)
        offset = float(np.clip(max_depth * float(offset_ratio), float(min_offset), float(max_offset)))
        centerline_pixels = 0
        if selected:
            core = face & (distance_to_barrier >= offset)
            centerline = mask_boundary(core) & (region_depth > float(region_boundary_guard))
            centerline = ndi.binary_closing(centerline, structure=np.ones((3, 3), dtype=bool), iterations=1)
            if np.any(centerline):
                groove = ndi.binary_dilation(
                    centerline,
                    structure=np.ones((3, 3), dtype=bool),
                    iterations=max(1, int(round(engrave_width / 2))),
                ) & region
                engraving |= groove
                selected_id += 1
                selected_faces[face] = selected_id
                centerline_pixels = int(centerline.sum())
        records.append({
            "face_id": int(face_id),
            "area": area,
            "boundary_contact_pixels": boundary_contact,
            "touching_chain_ids": touching_chains,
            "closed": bool(closed_face),
            "open_between_strokes": bool(open_face),
            "single_chain_tortuosity": float(single_chain_tortuosity),
            "single_chain_counter_overlap": counter_overlap,
            "selected": selected,
            "max_depth": max_depth,
            "offset": offset,
            "centerline_pixels": centerline_pixels,
        })
    return engraving, {
        "chain_count": len(chains),
        "face_count": int(face_count),
        "selected_face_count": int(selected_id),
        "engrave_pixels": int(engraving.sum()),
        "faces": records,
    }, chain_labels, selected_faces


def save_debug(
    path: Path,
    region: np.ndarray,
    points: np.ndarray,
    edges: np.ndarray,
    chain_labels: np.ndarray,
    selected_faces: np.ndarray,
    engraving: np.ndarray,
) -> None:
    image = np.full((*region.shape, 3), 255, dtype=np.uint8)
    image[region] = np.array([246, 211, 220], dtype=np.uint8)
    palette = np.array([[255, 235, 180], [205, 235, 255], [220, 255, 205], [235, 215, 255]], dtype=np.uint8)
    for face_id in range(1, int(selected_faces.max()) + 1):
        image[selected_faces == face_id] = palette[(face_id - 1) % len(palette)]
    image[engraving] = np.array([0, 155, 220], dtype=np.uint8)
    canvas = Image.fromarray(image, mode="RGB")
    draw = ImageDraw.Draw(canvas)
    for left, right in edges:
        draw.line(
            (float(points[left, 0]), float(points[left, 1]), float(points[right, 0]), float(points[right, 1])),
            fill=(0, 0, 0),
            width=2,
        )
    canvas.save(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Engrave only closed counters and open faces bounded by multiple skeleton chains.")
    parser.add_argument("--skel-npz", type=Path, required=True)
    parser.add_argument("--region-npz", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--barrier-width-px", type=int, default=9)
    parser.add_argument("--offset-ratio", type=float, default=0.28)
    parser.add_argument("--min-offset-px", type=float, default=4.0)
    parser.add_argument("--max-offset-px", type=float, default=14.0)
    parser.add_argument("--engrave-width-px", type=int, default=7)
    parser.add_argument("--region-boundary-guard-px", type=float, default=2.5)
    parser.add_argument("--min-face-area", type=int, default=80)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with np.load(args.region_npz) as data:
        labels = np.asarray(data["labels"], dtype=np.int32)
    masks = {}
    reports = []
    with np.load(args.skel_npz, allow_pickle=True) as skeleton:
        source_width = int(np.asarray(skeleton["W"]).item()) if "W" in skeleton else labels.shape[1]
        source_height = int(np.asarray(skeleton["H"]).item()) if "H" in skeleton else labels.shape[0]
        indices = sorted(int(key.rsplit("_", 1)[-1]) for key in skeleton.files if key.startswith("skel_P_edge_"))
        for index in indices:
            point_key = f"skel_P_edge_{index:03d}"
            edge_key = f"skel_G_edge_{index:03d}"
            char_key = f"skel_char_edge_{index:03d}"
            points = np.asarray(skeleton[point_key], dtype=np.float64).reshape(-1, 2)
            points[:, 0] *= labels.shape[1] / max(1, source_width)
            points[:, 1] *= labels.shape[0] / max(1, source_height)
            edges = normalize_edges(skeleton[edge_key], len(points))
            region = labels == index
            character = str(np.asarray(skeleton[char_key]).item()) if char_key in skeleton else ""
            engraving, report, chain_labels, selected_faces = render_opening_segments(
                points,
                edges,
                region,
                args.barrier_width_px,
                args.offset_ratio,
                args.min_offset_px,
                args.max_offset_px,
                args.engrave_width_px,
                args.region_boundary_guard_px,
                args.min_face_area,
            )
            masks[f"engrave_edge_{index:03d}"] = engraving.astype(np.uint8)
            save_debug(
                args.out_dir / f"{index:03d}_{character}_opening_segments.png",
                region,
                points,
                edges,
                chain_labels,
                selected_faces,
                engraving,
            )
            report.update({"index": index, "character": character, "region_pixels": int(region.sum())})
            reports.append(report)
    mask_path = args.out_dir / "skeleton_segment_engrave_masks.npz"
    np.savez_compressed(mask_path, **masks)
    summary = {"mask_npz": str(mask_path.resolve()), "letters": reports}
    (args.out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
