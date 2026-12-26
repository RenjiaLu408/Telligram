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
    return array[valid]


def topology_signature(mask: np.ndarray, min_area: int = 8) -> dict:
    foreground = np.asarray(mask, dtype=bool)
    structure = np.ones((3, 3), dtype=bool)
    labels, component_count = ndi.label(foreground, structure=structure)
    components = 0
    component_areas = []
    for component_id in range(1, component_count + 1):
        area = int(np.count_nonzero(labels == component_id))
        if area >= min_area:
            components += 1
            component_areas.append(area)
    background_labels, background_count = ndi.label(~foreground, structure=structure)
    holes = 0
    hole_areas = []
    height, width = foreground.shape
    for component_id in range(1, background_count + 1):
        component = background_labels == component_id
        ys, xs = np.where(component)
        if ys.size == 0:
            continue
        if ys.min() == 0 or xs.min() == 0 or ys.max() == height - 1 or xs.max() == width - 1:
            continue
        area = int(component.sum())
        if area >= min_area:
            holes += 1
            hole_areas.append(area)
    return {
        "components": int(components),
        "holes": int(holes),
        "component_areas": component_areas,
        "hole_areas": hole_areas,
    }


def smooth_graph_values(values: np.ndarray, edges: np.ndarray, caps: np.ndarray, iterations: int) -> np.ndarray:
    output = np.asarray(values, dtype=np.float64).copy()
    neighbors = [[] for _ in range(len(output))]
    for left, right in edges:
        neighbors[int(left)].append(int(right))
        neighbors[int(right)].append(int(left))
    for _ in range(max(0, int(iterations))):
        updated = output.copy()
        for node, adjacent in enumerate(neighbors):
            if adjacent:
                updated[node] = 0.55 * output[node] + 0.45 * float(np.mean(output[adjacent]))
        output = np.minimum(updated, caps)
    return np.maximum(output, 0.5)


def transformed_binding_points(
    source_joints: np.ndarray,
    target_joints: np.ndarray,
    bind_joint_idx: np.ndarray,
    bind_joint_t: np.ndarray,
    bind_dir: np.ndarray,
    bind_alpha: np.ndarray,
    target_radii: np.ndarray,
) -> np.ndarray:
    pair = np.asarray(bind_joint_idx, dtype=np.int32).reshape(-1, 2)
    blend = np.asarray(bind_joint_t, dtype=np.float64).reshape(-1)
    source_direction = np.asarray(bind_dir, dtype=np.float64).reshape(-1, 2)
    alpha = np.asarray(bind_alpha, dtype=np.float64).reshape(-1)
    source_a = source_joints[pair[:, 0]]
    source_b = source_joints[pair[:, 1]]
    target_a = target_joints[pair[:, 0]]
    target_b = target_joints[pair[:, 1]]
    source_tangent = source_b - source_a
    target_tangent = target_b - target_a
    source_tangent /= np.maximum(np.linalg.norm(source_tangent, axis=1, keepdims=True), 1e-6)
    target_tangent /= np.maximum(np.linalg.norm(target_tangent, axis=1, keepdims=True), 1e-6)
    source_normal = np.stack([-source_tangent[:, 1], source_tangent[:, 0]], axis=1)
    target_normal = np.stack([-target_tangent[:, 1], target_tangent[:, 0]], axis=1)
    tangent_weight = np.sum(source_direction * source_tangent, axis=1)
    normal_weight = np.sum(source_direction * source_normal, axis=1)
    target_direction = tangent_weight[:, None] * target_tangent + normal_weight[:, None] * target_normal
    target_direction /= np.maximum(np.linalg.norm(target_direction, axis=1, keepdims=True), 1e-6)
    center = (1.0 - blend[:, None]) * target_a + blend[:, None] * target_b
    radius = (1.0 - blend) * target_radii[pair[:, 0]] + blend * target_radii[pair[:, 1]]
    return center + target_direction * (alpha * radius)[:, None]


def iter_strokes(strokes) -> list[np.ndarray]:
    raw = np.asarray(strokes)
    if raw.ndim == 2 and raw.shape[1] == 2 and np.issubdtype(raw.dtype, np.integer):
        return [
            np.arange(int(start), int(end), dtype=np.int32)
            for start, end in raw
            if int(end) - int(start) >= 3
        ]
    output = []
    for stroke in np.asarray(strokes, dtype=object):
        indices = np.asarray(stroke, dtype=np.int32).reshape(-1)
        if indices.size >= 3:
            output.append(indices)
    return output


def rasterize_bound_glyph(
    shape: tuple[int, int],
    outline_points: np.ndarray,
    outline_strokes,
    inline_points: np.ndarray,
    inline_strokes,
    supersample: int,
) -> np.ndarray:
    height, width = shape
    scale = max(1, int(supersample))
    image = Image.new("L", (width * scale, height * scale), 0)
    draw = ImageDraw.Draw(image)
    for indices in iter_strokes(outline_strokes):
        points = outline_points[indices] * float(scale)
        draw.polygon([(float(x), float(y)) for x, y in points], fill=255)
    if len(inline_points) > 0:
        for indices in iter_strokes(inline_strokes):
            points = inline_points[indices] * float(scale)
            draw.polygon([(float(x), float(y)) for x, y in points], fill=0)
    if scale > 1:
        image = image.resize((width, height), Image.Resampling.LANCZOS)
    return np.asarray(image, dtype=np.uint8) >= 128


def smooth_mask(mask: np.ndarray, region: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0 or not np.any(mask):
        return mask & region
    signed = ndi.distance_transform_edt(mask) - ndi.distance_transform_edt(~mask)
    return (ndi.gaussian_filter(signed.astype(np.float32), sigma=float(sigma)) >= 0) & region


def fill_small_holes(mask: np.ndarray, max_area: int) -> np.ndarray:
    output = np.asarray(mask, dtype=bool).copy()
    labels, component_count = ndi.label(~output, structure=np.ones((3, 3), dtype=bool))
    height, width = output.shape
    for component_id in range(1, component_count + 1):
        component = labels == component_id
        ys, xs = np.where(component)
        if ys.size == 0:
            continue
        if ys.min() == 0 or xs.min() == 0 or ys.max() == height - 1 or xs.max() == width - 1:
            continue
        if int(component.sum()) <= int(max_area):
            output[component] = True
    return output


def render_letter(
    standard_path: Path,
    target_joints: np.ndarray,
    target_edges: np.ndarray,
    region: np.ndarray,
    target_coverage: float,
    boundary_margin_px: float,
    search_steps: int,
    radius_smooth_iterations: int,
    boundary_smooth_sigma: float,
    supersample: int,
) -> tuple[np.ndarray, dict]:
    with np.load(standard_path, allow_pickle=True) as standard:
        source_joints = np.asarray(standard["joint_xy"], dtype=np.float64).reshape(-1, 2)
        source_radii = np.asarray(standard["joint_r_pix"], dtype=np.float64).reshape(-1)
        source_edges = normalize_edges(standard["graph_edges"], len(source_joints))
        if len(source_joints) != len(target_joints) or source_edges.shape != target_edges.shape:
            raise ValueError(f"Skeleton mismatch for {standard_path.name}")
        expected = topology_signature(np.asarray(standard["glyph_mask_orig"], dtype=bool), min_area=8)
        outline_strokes = standard["outline_strokes"]
        inline_strokes = standard["inline_strokes"]
        outline_binding = (
            np.asarray(standard["outline_bind_joint_idx"], dtype=np.int32),
            np.asarray(standard["outline_bind_joint_t"], dtype=np.float64),
            np.asarray(standard["outline_bind_dir"], dtype=np.float64),
            np.asarray(standard["outline_bind_alpha"], dtype=np.float64),
        )
        inline_binding = (
            np.asarray(standard["inline_bind_joint_idx"], dtype=np.int32),
            np.asarray(standard["inline_bind_joint_t"], dtype=np.float64),
            np.asarray(standard["inline_bind_dir"], dtype=np.float64),
            np.asarray(standard["inline_bind_alpha"], dtype=np.float64),
        )

    height, width = region.shape
    region_distance = ndi.distance_transform_edt(region)
    rounded_x = np.clip(np.rint(target_joints[:, 0]).astype(np.int32), 0, width - 1)
    rounded_y = np.clip(np.rint(target_joints[:, 1]).astype(np.int32), 0, height - 1)
    skeleton_inside_region = region[rounded_y, rounded_x]
    region_clearance = region_distance[region]
    clearance_floor = float(np.quantile(region_clearance, 0.35)) if region_clearance.size else 1.0
    caps = np.maximum(
        clearance_floor,
        region_distance[rounded_y, rounded_x] - float(boundary_margin_px),
    )
    positive_source_radii = source_radii[source_radii > 0]
    source_median = float(np.median(positive_source_radii)) if positive_source_radii.size else 1.0
    radius_profile = np.maximum(0.25, source_radii / max(source_median, 1e-6))
    max_base = float(np.quantile(caps / radius_profile, 0.95)) * 1.35
    bases = np.linspace(max(1.0, max_base / max(4, int(search_steps))), max(1.0, max_base), max(4, int(search_steps)))
    candidates = []
    region_area = max(1, int(region.sum()))
    for base_radius in bases:
        radii = np.minimum(radius_profile * float(base_radius), caps)
        radii = smooth_graph_values(radii, target_edges, caps, radius_smooth_iterations)
        outline_points = transformed_binding_points(
            source_joints,
            target_joints,
            *outline_binding,
            radii,
        )
        inline_points = transformed_binding_points(
            source_joints,
            target_joints,
            *inline_binding,
            radii,
        ) if inline_binding[0].size else np.zeros((0, 2), dtype=np.float64)
        mask = rasterize_bound_glyph(
            region.shape,
            outline_points,
            outline_strokes,
            inline_points,
            inline_strokes,
            supersample,
        )
        mask = smooth_mask(mask & region, region, boundary_smooth_sigma)
        mask = fill_small_holes(mask, max_area=32) & region
        signature = topology_signature(mask, min_area=8)
        coverage = float(mask.sum()) / float(region_area)
        skeleton_coverage = (
            float(np.mean(mask[rounded_y[skeleton_inside_region], rounded_x[skeleton_inside_region]]))
            if np.any(skeleton_inside_region)
            else 0.0
        )
        minimum_skeleton_coverage = 0.80 if expected["components"] > 1 else 0.90
        topology_ok = bool(
            signature["components"] == expected["components"]
            and signature["holes"] == expected["holes"]
            and skeleton_coverage >= minimum_skeleton_coverage
        )
        candidates.append({
            "base_radius": float(base_radius),
            "coverage": coverage,
            "skeleton_coverage": skeleton_coverage,
            "topology_ok": topology_ok,
            "topology": signature,
            "radii": radii,
            "mask": mask,
        })
    valid = [candidate for candidate in candidates if candidate["topology_ok"]]
    pool = valid if valid else candidates
    selected = min(
        pool,
        key=lambda candidate: (
            abs(float(candidate["coverage"]) - float(target_coverage)),
            -float(candidate["coverage"]),
        ),
    )
    report = {
        "pass": bool(selected["topology_ok"]),
        "expected_topology": expected,
        "selected_topology": selected["topology"],
        "selected_base_radius": float(selected["base_radius"]),
        "selected_coverage": float(selected["coverage"]),
        "selected_skeleton_coverage": float(selected["skeleton_coverage"]),
        "radius_min": float(np.min(selected["radii"])),
        "radius_median": float(np.median(selected["radii"])),
        "radius_max": float(np.max(selected["radii"])),
        "target_coverage": float(target_coverage),
        "boundary_margin_px": float(boundary_margin_px),
        "valid_candidate_count": int(len(valid)),
        "candidate_count": int(len(candidates)),
        "scan": [
            {key: value for key, value in candidate.items() if key not in {"mask", "radii"}}
            for candidate in candidates
        ],
    }
    return np.asarray(selected["mask"], dtype=bool), report


def main():
    parser = argparse.ArgumentParser(description="Reconstruct smooth positive glyph masks from bound outlines and mapped skeletons.")
    parser.add_argument("--stage2-dir", type=Path, required=True)
    parser.add_argument("--std-dir", type=Path, default=Path("/mnt/d/code/word2vg/pipe/pipeline/ttf2besizer/out_stage_100px_fixed_spur_super_mesh"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--target-coverage", type=float, default=0.68)
    parser.add_argument("--boundary-margin-px", type=float, default=3.0)
    parser.add_argument("--search-steps", type=int, default=40)
    parser.add_argument("--radius-smooth-iterations", type=int, default=10)
    parser.add_argument("--boundary-smooth-sigma", type=float, default=1.1)
    parser.add_argument("--supersample", type=int, default=3)
    parser.add_argument("--only-idx", type=int, default=None)
    args = parser.parse_args()

    skeleton_path = args.stage2_dir / "6_skeleton.npz"
    region_path = args.stage2_dir / "8_final_region_labels.npz"
    with np.load(region_path) as region_data:
        labels = np.asarray(region_data["labels"], dtype=np.int32)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    masks = {}
    reports = []
    with np.load(skeleton_path, allow_pickle=True) as skeleton_data:
        letters = str(skeleton_data["letters"].item())
        skeleton_width = int(np.asarray(skeleton_data["W"]).item())
        skeleton_height = int(np.asarray(skeleton_data["H"]).item())
        for index, character in enumerate(letters):
            if args.only_idx is not None and index != int(args.only_idx):
                continue
            point_key = f"skel_P_edge_{index:03d}"
            edge_key = f"skel_G_edge_{index:03d}"
            target_joints = np.asarray(skeleton_data[point_key], dtype=np.float64).reshape(-1, 2)
            target_joints[:, 0] *= float(labels.shape[1]) / float(max(1, skeleton_width))
            target_joints[:, 1] *= float(labels.shape[0]) / float(max(1, skeleton_height))
            target_edges = normalize_edges(skeleton_data[edge_key], len(target_joints))
            region = labels == index
            standard_path = args.std_dir / f"{character}_outline_binding.npz"
            mask, report = render_letter(
                standard_path,
                target_joints,
                target_edges,
                region,
                args.target_coverage,
                args.boundary_margin_px,
                args.search_steps,
                args.radius_smooth_iterations,
                args.boundary_smooth_sigma,
                args.supersample,
            )
            masks[f"letter_edge_{index:03d}"] = mask.astype(np.uint8)
            report.update({"index": int(index), "character": character})
            reports.append(report)
            preview = np.full((*labels.shape, 3), 255, dtype=np.uint8)
            preview[region] = np.array([235, 235, 235], dtype=np.uint8)
            preview[mask] = np.array([25, 25, 25], dtype=np.uint8)
            Image.fromarray(preview, mode="RGB").save(args.out_dir / f"{index:03d}_{character}.png")

    mask_path = args.out_dir / "bound_outline_letter_masks.npz"
    np.savez_compressed(mask_path, **masks)
    union = np.zeros(labels.shape, dtype=bool)
    for mask in masks.values():
        union |= np.asarray(mask, dtype=bool)
    union_preview = np.full((*labels.shape, 3), 255, dtype=np.uint8)
    union_preview[union] = np.array([25, 25, 25], dtype=np.uint8)
    Image.fromarray(union_preview, mode="RGB").save(args.out_dir / "all_letters.png")
    summary = {
        "pass": bool(reports and all(report["pass"] for report in reports)),
        "stage2_dir": str(args.stage2_dir.resolve()),
        "mask_npz": str(mask_path.resolve()),
        "letters": reports,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({
        "pass": summary["pass"],
        "mask_npz": summary["mask_npz"],
        "letters": [
            {
                "index": report["index"],
                "character": report["character"],
                "pass": report["pass"],
                "coverage": report["selected_coverage"],
                "topology": report["selected_topology"],
            }
            for report in reports
        ],
    }, indent=2))


if __name__ == "__main__":
    main()
