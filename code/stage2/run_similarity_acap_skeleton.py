#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy.spatial import ConvexHull, QhullError, cKDTree

from graph_acap_fitter import GraphAcapConfig, edge_cross_count, fit_graph_acap, normalize_edges
from release_defaults import SKELETON_FIT_DEFAULTS
from render_thick_skeleton_rays import load_standard_skeleton


COLORS = {
    "stage1": (255, 45, 45),
    "standard": (0, 190, 255),
    "covered": (255, 175, 0),
    "constrained": (210, 60, 255),
    "acap": (40, 220, 90),
    "movement": (255, 190, 0),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fit standard skeletons by regularized affine stretch, then fit Stage-1 skeletons to them with graph ACAP")
    parser.add_argument("input_png", type=Path)
    parser.add_argument("--target-npz", type=Path, required=True)
    parser.add_argument("--std-dir", type=Path, required=True)
    parser.add_argument("--letters", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--target-weight", type=float, default=30.0)
    parser.add_argument("--acap-weight", type=float, default=5.0)
    parser.add_argument("--position-weight", type=float, default=0.05)
    parser.add_argument("--max-step-px", type=float, default=6.0)
    parser.add_argument("--min-local-scale", type=float, default=0.25)
    parser.add_argument("--max-local-scale", type=float, default=4.0)
    parser.add_argument("--salient-weight", type=float, default=250.0)
    parser.add_argument("--affine-regularization", type=float, default=2.0)
    parser.add_argument("--support-coverage", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--support-max-stretch", type=float, default=4.0)
    parser.add_argument("--mask-constrain-target", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--mask-safe-margin-px", type=int, default=2)
    parser.add_argument("--prevent-letter-overlap", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--inter-letter-clearance-px", type=float, default=2.0)
    parser.add_argument("--collision-rounds", type=int, default=40)
    parser.add_argument("--collision-step-px", type=float, default=2.0)
    parser.add_argument("--collision-sample-spacing-px", type=float, default=0.75)
    parser.add_argument("--viz-scale", type=int, default=4)
    parser.set_defaults(**SKELETON_FIT_DEFAULTS)
    return parser.parse_args()


def fit_topology_weighted_similarity(
    source: np.ndarray,
    target: np.ndarray,
    edges: np.ndarray,
    salient_weight: float,
) -> tuple[np.ndarray, dict]:
    degree = np.bincount(edges.reshape(-1), minlength=len(target))
    component_count = 1
    cycle_rank = max(0, len(edges) - len(target) + component_count)
    salient = degree != 2
    use_salient = cycle_rank == 0 and int(np.count_nonzero(salient)) >= 2
    weights = np.ones(len(source), dtype=np.float64)
    if use_salient:
        weights[salient] = max(1.0, float(salient_weight))
    weights /= np.sum(weights)

    source_center = np.sum(source * weights[:, None], axis=0)
    target_center = np.sum(target * weights[:, None], axis=0)
    source_centered = source - source_center
    target_centered = target - target_center
    covariance = (source_centered * weights[:, None]).T @ target_centered
    left, singular_values, right_transpose = np.linalg.svd(covariance)
    rotation = left @ right_transpose
    if float(np.linalg.det(rotation)) < 0.0:
        left[:, -1] *= -1.0
        singular_values[-1] *= -1.0
        rotation = left @ right_transpose
    denominator = float(np.sum(weights[:, None] * source_centered * source_centered))
    scale = float(np.sum(singular_values) / max(denominator, 1e-12))
    translation = target_center - scale * (source_center @ rotation)
    fitted = scale * (source @ rotation) + translation
    residuals = np.linalg.norm(fitted - target, axis=1)
    return fitted, {
        "scale": scale,
        "rotation_degrees": float(np.degrees(np.arctan2(rotation[0, 1], rotation[0, 0]))),
        "translation": translation.tolist(),
        "rms_error_px": float(np.sqrt(np.mean(residuals * residuals))),
        "max_error_px": float(np.max(residuals)),
        "cycle_rank": int(cycle_rank),
        "salient_weighting_used": bool(use_salient),
        "salient_node_ids": np.flatnonzero(salient).astype(int).tolist(),
    }


def fit_topology_weighted_affine(
    source: np.ndarray,
    target: np.ndarray,
    edges: np.ndarray,
    salient_weight: float,
    regularization: float,
) -> tuple[np.ndarray, dict]:
    similarity_points, similarity = fit_topology_weighted_similarity(
        source,
        target,
        edges,
        salient_weight,
    )
    degree = np.bincount(edges.reshape(-1), minlength=len(target))
    use_salient = bool(similarity["salient_weighting_used"])
    weights = np.ones(len(source), dtype=np.float64)
    if use_salient:
        weights[degree != 2] = max(1.0, float(salient_weight))
    weights /= max(float(np.mean(weights)), 1e-12)

    source_center = np.mean(source, axis=0)
    source_radius = float(np.sqrt(np.mean(np.sum((source - source_center) ** 2, axis=1))))
    normalized_source = (source - source_center) / max(source_radius, 1e-12)
    design = np.column_stack([normalized_source, np.ones(len(source))])
    similarity_coefficients = np.linalg.lstsq(design, similarity_points, rcond=None)[0]
    weighted_design = design * np.sqrt(weights)[:, None]
    weighted_target = target * np.sqrt(weights)[:, None]
    ridge = np.diag([max(0.0, float(regularization)), max(0.0, float(regularization)), 0.0])
    coefficients = np.linalg.solve(
        weighted_design.T @ weighted_design + ridge,
        weighted_design.T @ weighted_target + ridge @ similarity_coefficients,
    )
    fitted = design @ coefficients
    linear = coefficients[:2] / max(source_radius, 1e-12)
    translation = coefficients[2] - (source_center / max(source_radius, 1e-12)) @ coefficients[:2]
    left, singular_values, right_transpose = np.linalg.svd(linear)
    rotation = left @ right_transpose
    stretch = right_transpose.T @ np.diag(singular_values) @ right_transpose
    residuals = np.linalg.norm(fitted - target, axis=1)
    return fitted, {
        "linear_matrix": linear.tolist(),
        "translation": translation.tolist(),
        "rotation_matrix": rotation.tolist(),
        "stretch_matrix": stretch.tolist(),
        "principal_stretches": singular_values.tolist(),
        "anisotropy": float(np.max(singular_values) / max(float(np.min(singular_values)), 1e-12)),
        "regularization": float(regularization),
        "rms_error_px": float(np.sqrt(np.mean(residuals * residuals))),
        "max_error_px": float(np.max(residuals)),
        "cycle_rank": int(similarity["cycle_rank"]),
        "salient_weighting_used": use_salient,
        "salient_node_ids": similarity["salient_node_ids"],
        "similarity_prior": similarity,
    }


def _hull_coverage_ratio(hull_points: np.ndarray, query_points: np.ndarray) -> float:
    try:
        hull = ConvexHull(hull_points)
    except QhullError:
        low = np.min(hull_points, axis=0) - 1e-6
        high = np.max(hull_points, axis=0) + 1e-6
        return float(np.mean(np.all((query_points >= low) & (query_points <= high), axis=1)))
    values = query_points @ hull.equations[:, :2].T + hull.equations[:, 2]
    return float(np.mean(np.all(values <= 1e-6, axis=1)))


def enforce_support_coverage(
    fitted: np.ndarray,
    target: np.ndarray,
    max_stretch: float,
) -> tuple[np.ndarray, dict]:
    fitted_min = np.min(fitted, axis=0)
    fitted_max = np.max(fitted, axis=0)
    target_min = np.min(target, axis=0)
    target_max = np.max(target, axis=0)
    fitted_range = np.maximum(fitted_max - fitted_min, 1e-8)
    target_range = target_max - target_min
    axis_stretch = np.clip(target_range / fitted_range, 1.0, max(1.0, float(max_stretch)))
    translation = np.zeros(2, dtype=np.float64)
    for axis in range(2):
        lower = target_max[axis] - axis_stretch[axis] * fitted_max[axis]
        upper = target_min[axis] - axis_stretch[axis] * fitted_min[axis]
        translation[axis] = float(np.clip(0.0, lower, upper)) if lower <= upper else 0.5 * (lower + upper)
    covered = fitted * axis_stretch + translation
    covered_min = np.min(covered, axis=0)
    covered_max = np.max(covered, axis=0)
    tolerance = 1e-6
    before_checks = np.concatenate([fitted_min <= target_min + tolerance, fitted_max >= target_max - tolerance])
    after_checks = np.concatenate([covered_min <= target_min + tolerance, covered_max >= target_max - tolerance])
    return covered, {
        "coverage_before": float(np.mean(before_checks)),
        "coverage_after_axis": float(np.mean(after_checks)),
        "coverage_after": float(np.mean(after_checks)),
        "canvas_axis_stretch": axis_stretch.tolist(),
        "canvas_axis_translation": translation.tolist(),
        "target_bounds": [target_min.tolist(), target_max.tolist()],
        "covered_bounds": [covered_min.tolist(), covered_max.tolist()],
        "hull_coverage_before": _hull_coverage_ratio(fitted, target),
        "hull_coverage_after": _hull_coverage_ratio(covered, target),
    }


def draw_graph(draw: ImageDraw.ImageDraw, points: np.ndarray, edges: np.ndarray, color: tuple[int, int, int], width: int, scale: int) -> None:
    for left, right in edges:
        draw.line(
            (
                float(points[left, 0] * scale),
                float(points[left, 1] * scale),
                float(points[right, 0] * scale),
                float(points[right, 1] * scale),
            ),
            fill=color,
            width=width,
        )
    radius = max(2, width)
    for x, y in points:
        center_x, center_y = float(x * scale), float(y * scale)
        draw.ellipse((center_x - radius, center_y - radius, center_x + radius, center_y + radius), fill=color)


def render_overlay(
    base: Image.Image,
    layers: list[tuple[np.ndarray, np.ndarray, tuple[int, int, int], int]],
    output: Path,
    scale: int,
) -> None:
    image = base.convert("RGB").resize((base.width * scale, base.height * scale), Image.Resampling.NEAREST)
    draw = ImageDraw.Draw(image)
    for points, edges, color, width in layers:
        draw_graph(draw, points, edges, color, width, scale)
    image.save(output)


def render_displacements(
    base: Image.Image,
    originals: list[tuple[np.ndarray, np.ndarray]],
    fitted: list[np.ndarray],
    output: Path,
    scale: int,
) -> None:
    image = base.convert("RGB").resize((base.width * scale, base.height * scale), Image.Resampling.NEAREST)
    draw = ImageDraw.Draw(image)
    for (points, edges), result in zip(originals, fitted):
        for start, end in zip(points, result):
            draw.line((start[0] * scale, start[1] * scale, end[0] * scale, end[1] * scale), fill=COLORS["movement"], width=max(1, scale // 2))
        draw_graph(draw, points, edges, COLORS["stage1"], max(2, scale), scale)
        draw_graph(draw, result, edges, COLORS["acap"], max(2, scale), scale)
    image.save(output)


def point_inside_ratio(points: np.ndarray, foreground: np.ndarray) -> float:
    x = np.clip(np.rint(points[:, 0]).astype(np.int32), 0, foreground.shape[1] - 1)
    y = np.clip(np.rint(points[:, 1]).astype(np.int32), 0, foreground.shape[0] - 1)
    return float(np.mean(foreground[y, x]))


def edge_inside_ratio(points: np.ndarray, edges: np.ndarray, foreground: np.ndarray, samples: int = 9) -> float:
    values = []
    for left, right in edges:
        for alpha in np.linspace(0.0, 1.0, max(2, int(samples))):
            values.append((1.0 - alpha) * points[left] + alpha * points[right])
    if not values:
        return point_inside_ratio(points, foreground)
    return point_inside_ratio(np.asarray(values), foreground)


def constrain_target_to_mask(
    source: np.ndarray,
    target: np.ndarray,
    edges: np.ndarray,
    foreground: np.ndarray,
    path_samples: int = 65,
    smooth_rounds: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    height, width = foreground.shape
    feasible = np.zeros(len(source), dtype=np.float64)
    alpha_values = np.linspace(0.0, 1.0, max(3, int(path_samples)))
    for node, (start, end) in enumerate(zip(source, target)):
        last_alpha = 0.0
        for alpha in alpha_values:
            point = (1.0 - alpha) * start + alpha * end
            x = int(np.clip(round(float(point[0])), 0, width - 1))
            y = int(np.clip(round(float(point[1])), 0, height - 1))
            if not foreground[y, x]:
                break
            last_alpha = float(alpha)
        feasible[node] = last_alpha

    adjacency = [[] for _ in range(len(source))]
    for left, right in edges:
        adjacency[int(left)].append(int(right))
        adjacency[int(right)].append(int(left))
    smoothed = feasible.copy()
    for _ in range(max(0, int(smooth_rounds))):
        proposal = smoothed.copy()
        for node, neighbors in enumerate(adjacency):
            if neighbors:
                local_mean = float(np.mean(smoothed[[node, *neighbors]]))
                proposal[node] = min(feasible[node], local_mean)
        smoothed = proposal
    constrained = source + smoothed[:, None] * (target - source)
    return constrained, smoothed


def sample_graph_segments(
    points: np.ndarray,
    edges: np.ndarray,
    spacing: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    samples = []
    sample_edges = []
    sample_alphas = []
    tangents = []
    for edge_index, (left, right) in enumerate(edges):
        start = points[left]
        end = points[right]
        delta = end - start
        length = float(np.linalg.norm(delta))
        count = max(2, int(np.ceil(length / max(float(spacing), 0.25))) + 1)
        for alpha in np.linspace(0.0, 1.0, count):
            samples.append((1.0 - alpha) * start + alpha * end)
            sample_edges.append(edge_index)
            sample_alphas.append(alpha)
            tangents.append(delta / max(length, 1e-12))
    return (
        np.asarray(samples, dtype=np.float64),
        np.asarray(sample_edges, dtype=np.int32),
        np.asarray(sample_alphas, dtype=np.float64),
        np.asarray(tangents, dtype=np.float64),
    )


def _inter_letter_collision_state(
    point_sets: list[np.ndarray],
    edge_sets: list[np.ndarray],
    clearance: float,
    spacing: float,
    with_forces: bool,
) -> tuple[dict, list[np.ndarray]]:
    sampled = [sample_graph_segments(points, edges, spacing) for points, edges in zip(point_sets, edge_sets)]
    forces = [np.zeros_like(points) for points in point_sets]
    crossing_forces = [np.zeros_like(points) for points in point_sets]
    force_weights = [np.zeros(len(points), dtype=np.float64) for points in point_sets]
    pair_reports = []
    total_penalty = 0.0
    violation_count = 0
    crossing_count = 0
    global_minimum = np.inf

    for first in range(len(point_sets)):
        first_samples, first_sample_edges, first_alphas, first_tangents = sampled[first]
        if not len(first_samples):
            continue
        first_tree = cKDTree(first_samples)
        for second in range(first + 1, len(point_sets)):
            second_samples, second_sample_edges, second_alphas, second_tangents = sampled[second]
            if not len(second_samples):
                continue
            second_tree = cKDTree(second_samples)
            second_distances, second_nearest = second_tree.query(first_samples, k=1)
            first_distances, first_nearest = first_tree.query(second_samples, k=1)
            pairs = {(sample_index, int(other)) for sample_index, other in enumerate(second_nearest)}
            pairs.update((int(other), sample_index) for sample_index, other in enumerate(first_nearest))
            pair_minimum = float(min(np.min(second_distances), np.min(first_distances)))
            global_minimum = min(global_minimum, pair_minimum)
            pair_violations = 0
            pair_penalty = 0.0
            pair_crossings = 0
            center_direction = np.mean(point_sets[first], axis=0) - np.mean(point_sets[second], axis=0)
            center_norm = float(np.linalg.norm(center_direction))
            if center_norm > 1e-8:
                separation_direction = center_direction / center_norm
            else:
                separation_direction = np.asarray([-1.0, 0.0], dtype=np.float64)

            for first_sample, second_sample in pairs:
                difference = first_samples[first_sample] - second_samples[second_sample]
                distance = float(np.linalg.norm(difference))
                if distance >= clearance - 1e-3:
                    continue
                penetration = float(clearance - distance)
                pair_violations += 1
                pair_penalty += penetration * penetration
                if not with_forces:
                    continue
                direction = separation_direction
                if center_norm <= 1e-8:
                    tangent = first_tangents[first_sample] + second_tangents[second_sample]
                    direction = np.asarray([-tangent[1], tangent[0]], dtype=np.float64)
                    if np.linalg.norm(direction) < 1e-8:
                        direction = separation_direction
                    direction /= max(float(np.linalg.norm(direction)), 1e-12)
                correction = 0.5 * penetration * direction
                for glyph, sample_index, sign in (
                    (first, first_sample, 1.0),
                    (second, second_sample, -1.0),
                ):
                    edge_index = (first_sample_edges if glyph == first else second_sample_edges)[sample_index]
                    alpha = (first_alphas if glyph == first else second_alphas)[sample_index]
                    left, right = edge_sets[glyph][edge_index]
                    left_weight = 1.0 - alpha
                    right_weight = alpha
                    forces[glyph][left] += sign * left_weight * correction
                    forces[glyph][right] += sign * right_weight * correction
                    force_weights[glyph][left] += left_weight
                    force_weights[glyph][right] += right_weight

            for first_left, first_right in edge_sets[first]:
                first_start = point_sets[first][first_left]
                first_end = point_sets[first][first_right]
                for second_left, second_right in edge_sets[second]:
                    second_start = point_sets[second][second_left]
                    second_end = point_sets[second][second_right]
                    first_side = np.cross(second_end - second_start, first_start - second_start)
                    first_other_side = np.cross(second_end - second_start, first_end - second_start)
                    second_side = np.cross(first_end - first_start, second_start - first_start)
                    second_other_side = np.cross(first_end - first_start, second_end - first_start)
                    if first_side * first_other_side >= -1e-8 or second_side * second_other_side >= -1e-8:
                        continue
                    pair_crossings += 1
                    if not with_forces:
                        continue
                    second_tangent = second_end - second_start
                    second_normal = np.asarray([-second_tangent[1], second_tangent[0]], dtype=np.float64)
                    second_normal /= max(float(np.linalg.norm(second_normal)), 1e-12)
                    if float(np.dot(second_normal, center_direction)) < 0.0:
                        second_normal *= -1.0
                    first_tangent = first_end - first_start
                    first_normal = np.asarray([-first_tangent[1], first_tangent[0]], dtype=np.float64)
                    first_normal /= max(float(np.linalg.norm(first_normal)), 1e-12)
                    if float(np.dot(first_normal, -center_direction)) < 0.0:
                        first_normal *= -1.0
                    crossing_push = max(float(clearance), 1.0) * 1.5
                    crossing_forces[first][first_left] += crossing_push * second_normal
                    crossing_forces[first][first_right] += crossing_push * second_normal
                    crossing_forces[second][second_left] += crossing_push * first_normal
                    crossing_forces[second][second_right] += crossing_push * first_normal

            violation_count += pair_violations
            crossing_count += pair_crossings
            total_penalty += pair_penalty
            pair_reports.append(
                {
                    "pair": [first, second],
                    "minimum_distance_px": pair_minimum,
                    "violation_count": pair_violations,
                    "crossing_count": pair_crossings,
                    "penalty": pair_penalty,
                }
            )

    if with_forces:
        for glyph in range(len(forces)):
            active = force_weights[glyph] > 0.0
            forces[glyph][active] /= force_weights[glyph][active, None]
            forces[glyph] += crossing_forces[glyph]
    self_crossings = sum(edge_cross_count(points, edges) for points, edges in zip(point_sets, edge_sets))
    return {
        "minimum_distance_px": float(global_minimum if np.isfinite(global_minimum) else np.inf),
        "violation_count": int(violation_count),
        "crossing_count": int(crossing_count),
        "self_crossing_count": int(self_crossings),
        "penalty": float(total_penalty),
        "pairs": pair_reports,
    }, forces


def resolve_inter_letter_collisions(
    point_sets: list[np.ndarray],
    edge_sets: list[np.ndarray],
    foreground: np.ndarray,
    clearance: float,
    spacing: float,
    rounds: int,
    maximum_step: float,
) -> tuple[list[np.ndarray], dict]:
    current = [points.copy() for points in point_sets]
    initial, _ = _inter_letter_collision_state(current, edge_sets, clearance, spacing, False)
    trace = []
    collision_config = GraphAcapConfig(
        iterations=8,
        target_weight=80.0,
        acap_weight=3.0,
        position_weight=0.02,
        max_step_px=max(0.25, float(maximum_step)),
        min_local_scale=0.5,
        max_local_scale=2.0,
    )
    for iteration in range(max(0, int(rounds))):
        state, forces = _inter_letter_collision_state(current, edge_sets, clearance, spacing, True)
        if state["violation_count"] == 0 and state["crossing_count"] == 0 and state["self_crossing_count"] == 0:
            break
        candidates = []
        for points, edges, force in zip(current, edge_sets, forces):
            adjacency = [[] for _ in range(len(points))]
            for left, right in edges:
                adjacency[int(left)].append(int(right))
                adjacency[int(right)].append(int(left))
            smoothed_force = force.copy()
            for node, neighbors in enumerate(adjacency):
                if neighbors and np.linalg.norm(force[node]) > 0.0:
                    smoothed_force[node] = 0.75 * force[node] + 0.25 * np.mean(force[neighbors], axis=0)
            lengths = np.linalg.norm(smoothed_force, axis=1)
            scales = np.minimum(1.0, float(maximum_step) / np.maximum(lengths, 1e-12))
            proposed = points + smoothed_force * scales[:, None]
            constrained, _ = constrain_target_to_mask(points, proposed, edges, foreground, smooth_rounds=1)
            projected, _ = fit_graph_acap(points, edges, constrained, collision_config)
            candidates.append(projected)
        accepted = current
        accepted_state = state
        improved = False
        blend = 1.0
        for _ in range(10):
            trial = [start + blend * (end - start) for start, end in zip(current, candidates)]
            trial_state, _ = _inter_letter_collision_state(trial, edge_sets, clearance, spacing, False)
            improves_crossings = trial_state["crossing_count"] < state["crossing_count"]
            preserves_crossings = trial_state["crossing_count"] == state["crossing_count"]
            preserves_self_crossings = trial_state["self_crossing_count"] <= state["self_crossing_count"]
            improves_penalty = trial_state["penalty"] < state["penalty"] - 1e-9
            escapes_existing_crossing = state["crossing_count"] > 0 and preserves_crossings and blend == 1.0
            if preserves_self_crossings and (
                improves_crossings or escapes_existing_crossing or (preserves_crossings and improves_penalty)
            ):
                accepted = trial
                accepted_state = trial_state
                improved = True
                break
            blend *= 0.5
        current = accepted
        trace.append(
            {
                "iteration": iteration + 1,
                "minimum_distance_px": accepted_state["minimum_distance_px"],
                "violation_count": accepted_state["violation_count"],
                "crossing_count": accepted_state["crossing_count"],
                "self_crossing_count": accepted_state["self_crossing_count"],
                "penalty": accepted_state["penalty"],
                "blend": blend if improved else 0.0,
            }
        )
        if not improved:
            break
    final, _ = _inter_letter_collision_state(current, edge_sets, clearance, spacing, False)
    return current, {"initial": initial, "final": final, "trace": trace}


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with np.load(args.target_npz, allow_pickle=True) as target_metadata:
        canvas_width = int(np.asarray(target_metadata["W"]).item())
        canvas_height = int(np.asarray(target_metadata["H"]).item())
    base = Image.open(args.input_png).convert("L").resize(
        (canvas_width, canvas_height),
        Image.Resampling.BICUBIC,
    )
    foreground = np.asarray(base) < 127
    safe_foreground = ndi.binary_erosion(foreground, iterations=max(0, int(args.mask_safe_margin_px)))
    if not np.any(safe_foreground):
        safe_foreground = foreground
    config = GraphAcapConfig(
        iterations=args.iterations,
        target_weight=args.target_weight,
        acap_weight=args.acap_weight,
        position_weight=args.position_weight,
        max_step_px=args.max_step_px,
        min_local_scale=args.min_local_scale,
        max_local_scale=args.max_local_scale,
    )

    originals = []
    standards = []
    base_affines = []
    constrained_standards = []
    fitted = []
    reports = []
    output_arrays = {"letters": np.asarray(list(args.letters))}
    with np.load(args.target_npz, allow_pickle=True) as target_data:
        for index, character in enumerate(args.letters):
            key = f"{index:03d}"
            stage1_points = np.asarray(target_data[f"skel_P_edge_{key}"], dtype=np.float64).reshape(-1, 2)
            stage1_edges = normalize_edges(target_data[f"skel_G_edge_{key}"], len(stage1_points))
            standard_points, standard_edges, standard_path = load_standard_skeleton(args.std_dir, character)
            if stage1_points.shape != standard_points.shape or not np.array_equal(stage1_edges, standard_edges):
                raise ValueError(f"{character}: standard and Stage-1 graph correspondence differs")
            base_affine_points, similarity = fit_topology_weighted_affine(
                standard_points,
                stage1_points,
                stage1_edges,
                args.salient_weight,
                args.affine_regularization,
            )
            if args.support_coverage:
                similarity_points, support_coverage = enforce_support_coverage(
                    base_affine_points,
                    stage1_points,
                    args.support_max_stretch,
                )
            else:
                similarity_points = base_affine_points.copy()
                support_coverage = {
                    "coverage_before": _hull_coverage_ratio(base_affine_points, stage1_points),
                    "coverage_after_axis": _hull_coverage_ratio(base_affine_points, stage1_points),
                    "coverage_after": _hull_coverage_ratio(base_affine_points, stage1_points),
                    "canvas_axis_stretch": [1.0, 1.0],
                    "canvas_axis_translation": [0.0, 0.0],
                }
            if args.mask_constrain_target:
                constrained_points, constraint_alpha = constrain_target_to_mask(
                    stage1_points,
                    similarity_points,
                    stage1_edges,
                    safe_foreground,
                )
            else:
                constrained_points = similarity_points.copy()
                constraint_alpha = np.ones(len(stage1_points), dtype=np.float64)
            acap_points, acap = fit_graph_acap(stage1_points, stage1_edges, constrained_points, config)
            originals.append((stage1_points, stage1_edges))
            base_affines.append(base_affine_points)
            standards.append(similarity_points)
            constrained_standards.append(constrained_points)
            fitted.append(acap_points)
            target_residual = np.linalg.norm(acap_points - constrained_points, axis=1)
            similarity_residual = np.linalg.norm(acap_points - similarity_points, axis=1)
            movement = np.linalg.norm(acap_points - stage1_points, axis=1)
            reports.append(
                {
                    "index": index,
                    "character": character,
                    "standard_npz": str(standard_path),
                    "affine": similarity,
                    "support_coverage": support_coverage,
                    "acap": acap,
                    "target_rms_px": float(np.sqrt(np.mean(target_residual * target_residual))),
                    "target_max_px": float(np.max(target_residual)),
                    "affine_target_rms_px": float(np.sqrt(np.mean(similarity_residual * similarity_residual))),
                    "constraint_alpha_min": float(np.min(constraint_alpha)),
                    "constraint_alpha_mean": float(np.mean(constraint_alpha)),
                    "movement_rms_px": float(np.sqrt(np.mean(movement * movement))),
                    "movement_max_px": float(np.max(movement)),
                    "inside_ratio_stage1": point_inside_ratio(stage1_points, foreground),
                    "inside_ratio_affine": point_inside_ratio(similarity_points, foreground),
                    "inside_ratio_acap": point_inside_ratio(acap_points, foreground),
                    "edge_inside_ratio_stage1": edge_inside_ratio(stage1_points, stage1_edges, foreground),
                    "edge_inside_ratio_affine": edge_inside_ratio(similarity_points, stage1_edges, foreground),
                    "edge_inside_ratio_constrained": edge_inside_ratio(constrained_points, stage1_edges, foreground),
                    "edge_inside_ratio_acap": edge_inside_ratio(acap_points, stage1_edges, foreground),
                }
            )
            output_arrays[f"original_P_{key}"] = stage1_points.astype(np.float32)
            output_arrays[f"base_affine_P_{key}"] = base_affine_points.astype(np.float32)
            output_arrays[f"affine_P_{key}"] = similarity_points.astype(np.float32)
            output_arrays[f"constrained_affine_P_{key}"] = constrained_points.astype(np.float32)
            output_arrays[f"acap_P_{key}"] = acap_points.astype(np.float32)
            output_arrays[f"G_{key}"] = stage1_edges.astype(np.int32)

    pre_collision_fitted = [points.copy() for points in fitted]
    edge_sets = [edges for _, edges in originals]
    if args.prevent_letter_overlap:
        fitted, collision_report = resolve_inter_letter_collisions(
            fitted,
            edge_sets,
            safe_foreground,
            max(0.0, float(args.inter_letter_clearance_px)),
            max(0.25, float(args.collision_sample_spacing_px)),
            args.collision_rounds,
            max(0.25, float(args.collision_step_px)),
        )
    else:
        collision_state, _ = _inter_letter_collision_state(
            fitted,
            edge_sets,
            max(0.0, float(args.inter_letter_clearance_px)),
            max(0.25, float(args.collision_sample_spacing_px)),
            False,
        )
        collision_report = {"initial": collision_state, "final": collision_state, "trace": []}
    for index, (points, edges) in enumerate(zip(fitted, edge_sets)):
        key = f"{index:03d}"
        output_arrays[f"acap_P_{key}"] = points.astype(np.float32)
        reports[index]["inside_ratio_acap"] = point_inside_ratio(points, foreground)
        reports[index]["edge_inside_ratio_acap"] = edge_inside_ratio(points, edges, foreground)
    for report in reports:
        index = report["index"]
        report["inter_letter_collision"] = {
            "initial_pairs": [row for row in collision_report["initial"]["pairs"] if index in row["pair"]],
            "final_pairs": [row for row in collision_report["final"]["pairs"] if index in row["pair"]],
        }

    stage1_layers = [(points, edges, COLORS["stage1"], max(2, args.viz_scale)) for points, edges in originals]
    similarity_layers = stage1_layers + [
        (points, edges, COLORS["standard"], max(2, args.viz_scale))
        for points, (_, edges) in zip(base_affines, originals)
    ]
    covered_layers = stage1_layers + [
        (points, edges, COLORS["covered"], max(2, args.viz_scale))
        for points, (_, edges) in zip(standards, originals)
    ]
    support_layers = [
        (points, edges, COLORS["standard"], max(2, args.viz_scale))
        for points, (_, edges) in zip(base_affines, originals)
    ] + [
        (points, edges, COLORS["covered"], max(2, args.viz_scale))
        for points, (_, edges) in zip(standards, originals)
    ]
    constrained_layers = [
        (points, edges, COLORS["standard"], max(3, args.viz_scale + 1))
        for points, (_, edges) in zip(standards, originals)
    ] + [
        (points, edges, COLORS["constrained"], max(2, args.viz_scale))
        for points, (_, edges) in zip(constrained_standards, originals)
    ]
    acap_layers = [
        (points, edges, COLORS["constrained"], max(3, args.viz_scale + 1))
        for points, (_, edges) in zip(constrained_standards, originals)
    ] + [
        (points, edges, COLORS["acap"], max(2, args.viz_scale))
        for points, (_, edges) in zip(fitted, originals)
    ]
    final_layers = [
        (points, edges, COLORS["acap"], max(2, args.viz_scale))
        for points, (_, edges) in zip(fitted, originals)
    ]
    letter_palette = [
        (0, 190, 255),
        (255, 90, 60),
        (75, 220, 95),
        (190, 80, 255),
        (255, 185, 0),
        (30, 210, 190),
    ]
    final_letter_layers = [
        (points, edges, letter_palette[index % len(letter_palette)], max(2, args.viz_scale))
        for index, (points, (_, edges)) in enumerate(zip(fitted, originals))
    ]
    pre_collision_layers = [
        (points, edges, COLORS["covered"], max(2, args.viz_scale))
        for points, (_, edges) in zip(pre_collision_fitted, originals)
    ]
    three_way_layers = similarity_layers + final_layers

    render_overlay(base, stage1_layers, args.out_dir / "0_stage1_messy_overlay.png", args.viz_scale)
    render_overlay(base, similarity_layers, args.out_dir / "1_base_affine_standard_overlay.png", args.viz_scale)
    render_overlay(base, support_layers, args.out_dir / "2_support_coverage_delta.png", args.viz_scale)
    render_overlay(base, covered_layers, args.out_dir / "3_support_covered_affine_overlay.png", args.viz_scale)
    render_overlay(base, constrained_layers, args.out_dir / "4_mask_constrained_affine_overlay.png", args.viz_scale)
    render_overlay(base, acap_layers, args.out_dir / "5_acap_target_overlay.png", args.viz_scale)
    render_displacements(base, originals, fitted, args.out_dir / "6_acap_displacements.png", args.viz_scale)
    render_overlay(base, pre_collision_layers, args.out_dir / "7_pre_collision_acap_on_mask.png", args.viz_scale)
    render_overlay(base, final_layers, args.out_dir / "7_final_acap_on_mask.png", args.viz_scale)
    render_overlay(base, final_letter_layers, args.out_dir / "7b_final_acap_by_letter.png", args.viz_scale)
    render_overlay(base, three_way_layers, args.out_dir / "8_three_way_overlay.png", args.viz_scale)
    np.savez_compressed(args.out_dir / "acap_skeleton.npz", **output_arrays)
    (args.out_dir / "report.json").write_text(
        json.dumps(
            {
                "config": vars(config),
                "collision_config": {
                    "enabled": args.prevent_letter_overlap,
                    "clearance_px": args.inter_letter_clearance_px,
                    "rounds": args.collision_rounds,
                    "step_px": args.collision_step_px,
                    "sample_spacing_px": args.collision_sample_spacing_px,
                },
                "collision": collision_report,
                "letters": args.letters,
                "report": reports,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[done] {args.out_dir}")


if __name__ == "__main__":
    main()
