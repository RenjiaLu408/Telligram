#!/usr/bin/env python3
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree


@dataclass
class GraphArapConfig:
    iterations: int = 18
    samples_per_edge: int = 5
    data_weight: float = 2.0
    landmark_weight: float = 12.0
    correspondence_weight: float = 1.0
    arap_weight: float = 20.0
    laplacian_weight: float = 1.5
    position_weight: float = 0.02
    max_step_px: float = 8.0
    trim_quantile: float = 0.90
    inside_margin_px: float = 0.75
    allow_reflection: bool = False
    angle_step_deg: float = 15.0


def _valid_edges(edges: Iterable[Sequence[int]], n: int) -> List[Tuple[int, int]]:
    out: List[Tuple[int, int]] = []
    seen = set()
    for edge in edges:
        if len(edge) < 2:
            continue
        a, b = int(edge[0]), int(edge[1])
        if not (0 <= a < n and 0 <= b < n) or a == b:
            continue
        key = (min(a, b), max(a, b))
        if key not in seen:
            seen.add(key)
            out.append((a, b))
    return out


def _degrees(n: int, edges: Sequence[Tuple[int, int]]) -> np.ndarray:
    degree = np.zeros(n, dtype=np.int32)
    for a, b in edges:
        degree[a] += 1
        degree[b] += 1
    return degree


def sample_graph(
    points: np.ndarray,
    edges: Iterable[Sequence[int]],
    samples_per_edge: int = 5,
) -> Tuple[np.ndarray, np.ndarray]:
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    valid_edges = _valid_edges(edges, len(points))
    rows: List[np.ndarray] = []
    weights: List[np.ndarray] = []
    count = max(2, int(samples_per_edge))
    for a, b in valid_edges:
        for alpha in np.linspace(0.0, 1.0, count, endpoint=True):
            row = np.zeros(len(points), dtype=np.float64)
            row[a] = 1.0 - alpha
            row[b] = alpha
            rows.append((1.0 - alpha) * points[a] + alpha * points[b])
            weights.append(row)
    if not rows:
        return points.copy(), np.eye(len(points), dtype=np.float64)
    return np.asarray(rows, dtype=np.float64), np.asarray(weights, dtype=np.float64)


def _chamfer(points_a: np.ndarray, points_b: np.ndarray) -> float:
    if len(points_a) == 0 or len(points_b) == 0:
        return float("inf")
    tree_a = cKDTree(points_a)
    tree_b = cKDTree(points_b)
    da = tree_b.query(points_a, k=1)[0]
    db = tree_a.query(points_b, k=1)[0]
    return float(np.mean(da * da) + np.mean(db * db))


def _similarity_hypotheses(
    source: np.ndarray,
    target: np.ndarray,
    angle_step_deg: float,
    allow_reflection: bool,
) -> List[np.ndarray]:
    source = np.asarray(source, dtype=np.float64).reshape(-1, 2)
    target = np.asarray(target, dtype=np.float64).reshape(-1, 2)
    source_center = np.mean(source, axis=0)
    target_center = np.mean(target, axis=0)
    source_zero = source - source_center
    target_zero = target - target_center
    source_radius = float(np.sqrt(np.mean(np.sum(source_zero * source_zero, axis=1))))
    target_radius = float(np.sqrt(np.mean(np.sum(target_zero * target_zero, axis=1))))
    scale = target_radius / max(source_radius, 1e-8)
    step = max(2.0, float(angle_step_deg))
    hypotheses: List[np.ndarray] = []
    reflections = (1.0, -1.0) if allow_reflection else (1.0,)
    for reflection in reflections:
        reflected = source_zero.copy()
        reflected[:, 0] *= reflection
        for angle_deg in np.arange(-180.0, 180.0, step):
            angle = np.deg2rad(angle_deg)
            cosine, sine = float(np.cos(angle)), float(np.sin(angle))
            rotation = np.array([[cosine, -sine], [sine, cosine]], dtype=np.float64)
            hypotheses.append(reflected @ rotation.T * scale + target_center)
    return hypotheses


def _initial_similarity(
    source: np.ndarray,
    source_edges: Sequence[Tuple[int, int]],
    target_samples: np.ndarray,
    config: GraphArapConfig,
) -> np.ndarray:
    best_points = np.asarray(source, dtype=np.float64).reshape(-1, 2).copy()
    best_score = float("inf")
    for candidate in _similarity_hypotheses(
        source,
        target_samples,
        angle_step_deg=config.angle_step_deg,
        allow_reflection=config.allow_reflection,
    ):
        candidate_samples, _ = sample_graph(candidate, source_edges, config.samples_per_edge)
        score = _chamfer(candidate_samples, target_samples)
        if score < best_score:
            best_score = score
            best_points = candidate
    return best_points


def _topology_compatible(
    source_count: int,
    source_edges: Sequence[Tuple[int, int]],
    target_count: int,
    target_edges: Sequence[Tuple[int, int]],
) -> bool:
    if source_count != target_count or source_count == 0:
        return False
    source_set = {(min(a, b), max(a, b)) for a, b in source_edges}
    target_set = {(min(a, b), max(a, b)) for a, b in target_edges}
    if not source_set or not target_set:
        return False
    overlap = len(source_set & target_set) / max(len(source_set), len(target_set))
    return overlap >= 0.90


def _correspondence_similarity(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    source_center = np.mean(source, axis=0)
    target_center = np.mean(target, axis=0)
    source_zero = source - source_center
    target_zero = target - target_center
    covariance = source_zero.T @ target_zero
    left, _, right_t = np.linalg.svd(covariance)
    rotation = right_t.T @ left.T
    if np.linalg.det(rotation) < 0:
        right_t[-1, :] *= -1.0
        rotation = right_t.T @ left.T
    rotated = source_zero @ rotation.T
    scale = float(np.sum(rotated * target_zero) / max(np.sum(rotated * rotated), 1e-8))
    scale = max(scale, 1e-6)
    return rotated * scale + target_center


def _landmark_matches(
    current: np.ndarray,
    source_edges: Sequence[Tuple[int, int]],
    target: np.ndarray,
    target_edges: Sequence[Tuple[int, int]],
) -> List[Tuple[int, int]]:
    source_degree = _degrees(len(current), source_edges)
    target_degree = _degrees(len(target), target_edges)
    matches: List[Tuple[int, int]] = []
    used_source = set()
    used_target = set()
    for predicate in (
        lambda degree: degree >= 3,
        lambda degree: degree == 1,
        lambda degree: degree == 2,
    ):
        source_ids = np.where(predicate(source_degree))[0]
        target_ids = np.where(predicate(target_degree))[0]
        source_ids = np.asarray([idx for idx in source_ids if int(idx) not in used_source], dtype=np.int32)
        target_ids = np.asarray([idx for idx in target_ids if int(idx) not in used_target], dtype=np.int32)
        if len(source_ids) == 0 or len(target_ids) == 0:
            continue
        delta = current[source_ids][:, None, :] - target[target_ids][None, :, :]
        cost = np.sum(delta * delta, axis=2)
        rows, cols = linear_sum_assignment(cost)
        for row, col in zip(rows, cols):
            source_idx = int(source_ids[row])
            target_idx = int(target_ids[col])
            matches.append((source_idx, target_idx))
            used_source.add(source_idx)
            used_target.add(target_idx)
    return matches


def _adjacency(n: int, edges: Sequence[Tuple[int, int]]) -> List[List[int]]:
    neighbors: List[List[int]] = [[] for _ in range(n)]
    for a, b in edges:
        neighbors[a].append(b)
        neighbors[b].append(a)
    return neighbors


def _local_rotations(
    reference: np.ndarray,
    current: np.ndarray,
    neighbors: Sequence[Sequence[int]],
) -> List[np.ndarray]:
    rotations: List[np.ndarray] = []
    identity = np.eye(2, dtype=np.float64)
    for i, adjacent in enumerate(neighbors):
        if not adjacent:
            rotations.append(identity.copy())
            continue
        covariance = np.zeros((2, 2), dtype=np.float64)
        for j in adjacent:
            reference_edge = reference[i] - reference[j]
            current_edge = current[i] - current[j]
            covariance += np.outer(current_edge, reference_edge)
        try:
            left, _, right_t = np.linalg.svd(covariance)
            rotation = left @ right_t
            if np.linalg.det(rotation) < 0:
                left[:, -1] *= -1.0
                rotation = left @ right_t
        except np.linalg.LinAlgError:
            rotation = identity.copy()
        rotations.append(rotation)
    return rotations


def _append_row(rows: List[np.ndarray], rhs: List[np.ndarray], row: np.ndarray, value: np.ndarray, weight: float) -> None:
    scale = float(np.sqrt(max(weight, 0.0)))
    if scale <= 0.0:
        return
    rows.append(np.asarray(row, dtype=np.float64) * scale)
    rhs.append(np.asarray(value, dtype=np.float64) * scale)


def _inside_projection(points: np.ndarray, inside_mask: Optional[np.ndarray], margin_px: float) -> np.ndarray:
    if inside_mask is None:
        return points
    inside = np.asarray(inside_mask, dtype=bool)
    if inside.ndim != 2 or not np.any(inside):
        return points
    safe = inside.copy()
    erosion = int(max(0, round(float(margin_px))))
    if erosion > 0:
        eroded = ndi.binary_erosion(safe, iterations=erosion)
        if np.any(eroded):
            safe = eroded
    _, indices = ndi.distance_transform_edt(~safe, return_indices=True)
    height, width = safe.shape
    output = np.asarray(points, dtype=np.float64).copy()
    for index, point in enumerate(output):
        x = int(np.clip(round(point[0]), 0, width - 1))
        y = int(np.clip(round(point[1]), 0, height - 1))
        if safe[y, x]:
            continue
        output[index, 0] = float(indices[1, y, x])
        output[index, 1] = float(indices[0, y, x])
    return output


def _segment_cross(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> bool:
    def orient(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> float:
        return float(np.cross(q - p, r - p))

    ab_c = orient(a, b, c)
    ab_d = orient(a, b, d)
    cd_a = orient(c, d, a)
    cd_b = orient(c, d, b)
    return ab_c * ab_d < -1e-8 and cd_a * cd_b < -1e-8


def edge_cross_count(points: np.ndarray, edges: Iterable[Sequence[int]]) -> int:
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    valid_edges = _valid_edges(edges, len(points))
    count = 0
    for edge_index, (a, b) in enumerate(valid_edges):
        for c, d in valid_edges[edge_index + 1 :]:
            if len({a, b, c, d}) < 4:
                continue
            if _segment_cross(points[a], points[b], points[c], points[d]):
                count += 1
    return count


def evaluate_graph_fit(
    points: np.ndarray,
    edges: Iterable[Sequence[int]],
    target_points: np.ndarray,
    target_edges: Iterable[Sequence[int]],
    reference_points: Optional[np.ndarray] = None,
    inside_mask: Optional[np.ndarray] = None,
    samples_per_edge: int = 7,
) -> Dict[str, float]:
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    target_points = np.asarray(target_points, dtype=np.float64).reshape(-1, 2)
    valid_edges = _valid_edges(edges, len(points))
    valid_target_edges = _valid_edges(target_edges, len(target_points))
    source_samples, _ = sample_graph(points, valid_edges, samples_per_edge)
    target_samples, _ = sample_graph(target_points, valid_target_edges, samples_per_edge)
    if len(target_samples) == 0:
        target_samples = target_points.copy()
    bbox = np.ptp(target_samples, axis=0) if len(target_samples) else np.ones(2)
    diagonal = max(1.0, float(np.hypot(bbox[0], bbox[1])))
    chamfer = float(np.sqrt(max(_chamfer(source_samples, target_samples), 0.0)) / diagonal)
    crossings = int(edge_cross_count(points, valid_edges))

    outside_ratio = 0.0
    if inside_mask is not None and len(source_samples) > 0:
        inside = np.asarray(inside_mask, dtype=bool)
        height, width = inside.shape
        xs = np.clip(np.rint(source_samples[:, 0]).astype(np.int32), 0, width - 1)
        ys = np.clip(np.rint(source_samples[:, 1]).astype(np.int32), 0, height - 1)
        outside_ratio = float(np.mean(~inside[ys, xs]))

    edge_log_std = 0.0
    edge_log_max = 0.0
    if reference_points is not None and len(valid_edges) > 0:
        reference = np.asarray(reference_points, dtype=np.float64).reshape(-1, 2)
        ratios = []
        for a, b in valid_edges:
            base_length = float(np.linalg.norm(reference[a] - reference[b]))
            fit_length = float(np.linalg.norm(points[a] - points[b]))
            if base_length > 1e-8 and fit_length > 1e-8:
                ratios.append(np.log(fit_length / base_length))
        if ratios:
            ratios_array = np.asarray(ratios, dtype=np.float64)
            ratios_array -= np.median(ratios_array)
            edge_log_std = float(np.std(ratios_array))
            edge_log_max = float(np.max(np.abs(ratios_array)))

    score = (
        chamfer
        + 3.0 * outside_ratio
        + 0.25 * edge_log_std
        + 0.05 * edge_log_max
        + 2.0 * float(crossings)
    )
    return {
        "score": float(score),
        "chamfer_normalized": chamfer,
        "outside_ratio": outside_ratio,
        "edge_log_ratio_std": edge_log_std,
        "edge_log_ratio_max": edge_log_max,
        "crossings": float(crossings),
        "cycle_rank": float(max(0, len(valid_edges) - len(points) + _component_count(len(points), valid_edges))),
    }


def _component_count(n: int, edges: Sequence[Tuple[int, int]]) -> int:
    if n == 0:
        return 0
    parent = list(range(n))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for a, b in edges:
        root_a, root_b = find(a), find(b)
        if root_a != root_b:
            parent[root_b] = root_a
    return len({find(index) for index in range(n)})


def fit_graph_arap(
    source_points: np.ndarray,
    source_edges: Iterable[Sequence[int]],
    target_points: np.ndarray,
    target_edges: Iterable[Sequence[int]],
    inside_mask: Optional[np.ndarray] = None,
    config: Optional[GraphArapConfig] = None,
) -> Tuple[np.ndarray, Dict[str, object]]:
    config = config or GraphArapConfig()
    source = np.asarray(source_points, dtype=np.float64).reshape(-1, 2)
    target = np.asarray(target_points, dtype=np.float64).reshape(-1, 2)
    edges = _valid_edges(source_edges, len(source))
    target_edges_valid = _valid_edges(target_edges, len(target))
    if len(source) == 0 or len(target) == 0:
        return source.copy(), {"ok": False, "reason": "empty_input"}

    target_samples, _ = sample_graph(target, target_edges_valid, config.samples_per_edge)
    if len(target_samples) == 0:
        target_samples = target.copy()
    topology_compatible = _topology_compatible(len(source), edges, len(target), target_edges_valid)
    if topology_compatible:
        current = _correspondence_similarity(source, target)
    else:
        current = _initial_similarity(source, edges, target_samples, config)
    reference = current.copy()
    neighbors = _adjacency(len(source), edges)
    sample_points, sample_matrix = sample_graph(current, edges, config.samples_per_edge)
    if sample_matrix.shape[1] != len(source):
        sample_matrix = np.eye(len(source), dtype=np.float64)
    target_tree = cKDTree(target_samples)
    landmarks = _landmark_matches(current, edges, target, target_edges_valid)
    trace: List[Dict[str, float]] = []
    previous_score = float("inf")

    for iteration in range(max(1, int(config.iterations))):
        sample_points = sample_matrix @ current
        distances, nearest_ids = target_tree.query(sample_points, k=1)
        cutoff = float(np.quantile(distances, np.clip(config.trim_quantile, 0.5, 1.0))) if len(distances) else 0.0
        robust_scale = max(cutoff, 1e-6)
        data_weights = 1.0 / (1.0 + (distances / robust_scale) ** 2)
        rotations = _local_rotations(reference, current, neighbors)
        rows: List[np.ndarray] = []
        rhs: List[np.ndarray] = []

        for sample_index, row in enumerate(sample_matrix):
            weight = config.data_weight * float(data_weights[sample_index])
            _append_row(rows, rhs, row, target_samples[int(nearest_ids[sample_index])], weight)

        for source_idx, target_idx in landmarks:
            row = np.zeros(len(source), dtype=np.float64)
            row[source_idx] = 1.0
            _append_row(rows, rhs, row, target[target_idx], config.landmark_weight)

        if topology_compatible:
            for node in range(len(source)):
                row = np.zeros(len(source), dtype=np.float64)
                row[node] = 1.0
                _append_row(rows, rhs, row, target[node], config.correspondence_weight)

        for a, b in edges:
            row = np.zeros(len(source), dtype=np.float64)
            row[a] = 1.0
            row[b] = -1.0
            reference_edge = reference[a] - reference[b]
            desired = 0.5 * (rotations[a] + rotations[b]) @ reference_edge
            _append_row(rows, rhs, row, desired, config.arap_weight)

        for node, adjacent in enumerate(neighbors):
            if not adjacent:
                continue
            row = np.zeros(len(source), dtype=np.float64)
            row[node] = 1.0
            for neighbor in adjacent:
                row[neighbor] -= 1.0 / len(adjacent)
            reference_laplacian = row @ reference
            desired_laplacian = rotations[node] @ reference_laplacian
            _append_row(rows, rhs, row, desired_laplacian, config.laplacian_weight)

        for node in range(len(source)):
            row = np.zeros(len(source), dtype=np.float64)
            row[node] = 1.0
            _append_row(rows, rhs, row, reference[node], config.position_weight)

        matrix = np.asarray(rows, dtype=np.float64)
        values = np.asarray(rhs, dtype=np.float64)
        solved_x = np.linalg.lstsq(matrix, values[:, 0], rcond=None)[0]
        solved_y = np.linalg.lstsq(matrix, values[:, 1], rcond=None)[0]
        candidate = np.stack([solved_x, solved_y], axis=1)
        displacement = candidate - current
        norms = np.linalg.norm(displacement, axis=1)
        scale = np.minimum(1.0, float(config.max_step_px) / np.maximum(norms, 1e-8))
        candidate = current + displacement * scale[:, None]
        current_crossings = edge_cross_count(current, edges)
        accepted = None
        blend = 1.0
        for _ in range(10):
            trial = current + blend * (candidate - current)
            trial = _inside_projection(trial, inside_mask, config.inside_margin_px)
            if edge_cross_count(trial, edges) <= current_crossings:
                accepted = trial
                break
            blend *= 0.5
        candidate = current.copy() if accepted is None else accepted

        metrics = evaluate_graph_fit(
            candidate,
            edges,
            target,
            target_edges_valid,
            reference_points=reference,
            inside_mask=inside_mask,
            samples_per_edge=config.samples_per_edge,
        )
        metrics["iteration"] = float(iteration + 1)
        trace.append(metrics)
        current = candidate
        current_score = float(metrics["score"])
        if abs(previous_score - current_score) < 1e-6:
            break
        previous_score = current_score

    final_metrics = evaluate_graph_fit(
        current,
        edges,
        target,
        target_edges_valid,
        reference_points=reference,
        inside_mask=inside_mask,
        samples_per_edge=max(config.samples_per_edge, 7),
    )
    return current, {
        "ok": True,
        "reason": "converged",
        "iterations": len(trace),
        "landmark_count": len(landmarks),
        "topology_correspondence": bool(topology_compatible),
        "metrics": final_metrics,
        "trace": trace,
    }
