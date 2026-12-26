#!/usr/bin/env python3
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np


@dataclass
class GraphAcapConfig:
    iterations: int = 30
    target_weight: float = 12.0
    acap_weight: float = 8.0
    position_weight: float = 0.05
    max_step_px: float = 6.0
    min_local_scale: float = 0.25
    max_local_scale: float = 4.0


def normalize_edges(edges: Iterable[Sequence[int]], node_count: int) -> np.ndarray:
    array = np.asarray(list(edges), dtype=np.int32).reshape(-1, 2)
    if len(array) == 0:
        return array
    valid = (
        (array[:, 0] >= 0)
        & (array[:, 1] >= 0)
        & (array[:, 0] < node_count)
        & (array[:, 1] < node_count)
        & (array[:, 0] != array[:, 1])
    )
    return np.unique(np.sort(array[valid], axis=1), axis=0)


def edge_cross_count(points: np.ndarray, edges: np.ndarray) -> int:
    def orientation(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
        value = np.cross(b - a, c - a)
        return float(value)

    count = 0
    for edge_index, (left, right) in enumerate(edges):
        for other_left, other_right in edges[edge_index + 1 :]:
            if len({int(left), int(right), int(other_left), int(other_right)}) < 4:
                continue
            first = orientation(points[left], points[right], points[other_left])
            second = orientation(points[left], points[right], points[other_right])
            third = orientation(points[other_left], points[other_right], points[left])
            fourth = orientation(points[other_left], points[other_right], points[right])
            if first * second < -1e-8 and third * fourth < -1e-8:
                count += 1
    return count


def _adjacency(node_count: int, edges: np.ndarray) -> list[list[int]]:
    neighbors = [[] for _ in range(node_count)]
    for left, right in edges:
        neighbors[int(left)].append(int(right))
        neighbors[int(right)].append(int(left))
    return neighbors


def _local_similarities(
    reference: np.ndarray,
    current: np.ndarray,
    adjacency: list[list[int]],
    minimum_scale: float,
    maximum_scale: float,
) -> tuple[list[np.ndarray], np.ndarray]:
    transforms: list[np.ndarray] = []
    scales = np.ones(len(reference), dtype=np.float64)
    identity = np.eye(2, dtype=np.float64)
    for node, neighbors in enumerate(adjacency):
        if not neighbors:
            transforms.append(identity.copy())
            continue
        covariance = np.zeros((2, 2), dtype=np.float64)
        denominator = 0.0
        for neighbor in neighbors:
            reference_edge = reference[node] - reference[neighbor]
            current_edge = current[node] - current[neighbor]
            covariance += np.outer(current_edge, reference_edge)
            denominator += float(np.dot(reference_edge, reference_edge))
        try:
            left, singular_values, right_transpose = np.linalg.svd(covariance)
            rotation = left @ right_transpose
            if float(np.linalg.det(rotation)) < 0.0:
                left[:, -1] *= -1.0
                singular_values[-1] *= -1.0
                rotation = left @ right_transpose
            scale = float(np.sum(singular_values) / max(denominator, 1e-12))
            scale = float(np.clip(scale, minimum_scale, maximum_scale))
        except np.linalg.LinAlgError:
            rotation = identity.copy()
            scale = 1.0
        transforms.append(rotation * scale)
        scales[node] = scale
    return transforms, scales


def fit_graph_acap(
    source_points: np.ndarray,
    edges: Iterable[Sequence[int]],
    target_points: np.ndarray,
    config: GraphAcapConfig | None = None,
) -> tuple[np.ndarray, dict]:
    config = config or GraphAcapConfig()
    source = np.asarray(source_points, dtype=np.float64).reshape(-1, 2)
    target = np.asarray(target_points, dtype=np.float64).reshape(-1, 2)
    if source.shape != target.shape or len(source) == 0:
        raise ValueError(f"ACAP requires corresponding non-empty point arrays, got {source.shape} and {target.shape}")
    valid_edges = normalize_edges(edges, len(source))
    adjacency = _adjacency(len(source), valid_edges)
    current = source.copy()
    initial_crossings = edge_cross_count(current, valid_edges)
    trace = []

    for iteration in range(max(1, int(config.iterations))):
        transforms, local_scales = _local_similarities(
            source,
            current,
            adjacency,
            float(config.min_local_scale),
            float(config.max_local_scale),
        )
        rows = []
        values = []

        target_scale = np.sqrt(max(float(config.target_weight), 0.0))
        if target_scale > 0.0:
            for node in range(len(source)):
                row = np.zeros(len(source), dtype=np.float64)
                row[node] = target_scale
                rows.append(row)
                values.append(target[node] * target_scale)

        acap_scale = np.sqrt(max(float(config.acap_weight), 0.0))
        if acap_scale > 0.0:
            for left, right in valid_edges:
                row = np.zeros(len(source), dtype=np.float64)
                row[left] = acap_scale
                row[right] = -acap_scale
                reference_edge = source[left] - source[right]
                desired_edge = 0.5 * (transforms[left] + transforms[right]) @ reference_edge
                rows.append(row)
                values.append(desired_edge * acap_scale)

        position_scale = np.sqrt(max(float(config.position_weight), 0.0))
        if position_scale > 0.0:
            for node in range(len(source)):
                row = np.zeros(len(source), dtype=np.float64)
                row[node] = position_scale
                rows.append(row)
                values.append(source[node] * position_scale)

        matrix = np.asarray(rows, dtype=np.float64)
        right_hand_side = np.asarray(values, dtype=np.float64)
        candidate = np.stack(
            [
                np.linalg.lstsq(matrix, right_hand_side[:, axis], rcond=None)[0]
                for axis in range(2)
            ],
            axis=1,
        )
        displacement = candidate - current
        lengths = np.linalg.norm(displacement, axis=1)
        step_scale = np.minimum(1.0, float(config.max_step_px) / np.maximum(lengths, 1e-12))
        candidate = current + displacement * step_scale[:, None]

        accepted = current
        blend = 1.0
        current_crossings = edge_cross_count(current, valid_edges)
        for _ in range(10):
            trial = current + blend * (candidate - current)
            if edge_cross_count(trial, valid_edges) <= current_crossings:
                accepted = trial
                break
            blend *= 0.5
        current = accepted

        residuals = np.linalg.norm(current - target, axis=1)
        movement = np.linalg.norm(current - source, axis=1)
        trace.append(
            {
                "iteration": int(iteration + 1),
                "target_rms_px": float(np.sqrt(np.mean(residuals * residuals))),
                "target_max_px": float(np.max(residuals)),
                "movement_rms_px": float(np.sqrt(np.mean(movement * movement))),
                "local_scale_min": float(np.min(local_scales)),
                "local_scale_max": float(np.max(local_scales)),
                "crossings": int(edge_cross_count(current, valid_edges)),
            }
        )
        if len(trace) > 1 and abs(trace[-2]["target_rms_px"] - trace[-1]["target_rms_px"]) < 1e-5:
            break

    return current, {
        "iterations": len(trace),
        "initial_crossings": int(initial_crossings),
        "final_crossings": int(edge_cross_count(current, valid_edges)),
        "trace": trace,
    }
