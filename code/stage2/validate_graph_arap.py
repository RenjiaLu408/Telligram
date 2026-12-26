#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi
from skimage.draw import line

from graph_arap_fitter import GraphArapConfig, evaluate_graph_fit, fit_graph_arap
from run_upscale_hull_align_auto import find_std_npz, iter_edges_from_strokes, map_by_hull_tps


def _mask_from_graph(points: np.ndarray, edges: Iterable[Sequence[int]], size: int = 256, radius: int = 10) -> np.ndarray:
    mask = np.zeros((size, size), dtype=bool)
    for a, b in edges:
        pa, pb = points[int(a)], points[int(b)]
        rows, cols = line(
            int(np.clip(round(pa[1]), 0, size - 1)),
            int(np.clip(round(pa[0]), 0, size - 1)),
            int(np.clip(round(pb[1]), 0, size - 1)),
            int(np.clip(round(pb[0]), 0, size - 1)),
        )
        mask[rows, cols] = True
    return ndi.binary_dilation(mask, iterations=max(1, int(radius)))


def _deform(points: np.ndarray, angle_deg: float, scale: Tuple[float, float], bend: float, offset: Tuple[float, float]) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    centered = points - np.mean(points, axis=0)
    centered[:, 0] *= float(scale[0])
    centered[:, 1] *= float(scale[1])
    angle = np.deg2rad(float(angle_deg))
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    output = centered @ rotation.T
    span = max(1.0, float(np.ptp(output[:, 0])))
    output[:, 1] += float(bend) * ((output[:, 0] - np.mean(output[:, 0])) / span) ** 2 * span
    output += np.asarray(offset, dtype=np.float64)
    return output


def _synthetic_cases() -> List[Tuple[str, np.ndarray, List[Tuple[int, int]]]]:
    return [
        (
            "open_chain",
            np.array([[20, 20], [45, 15], [70, 30], [95, 20], [120, 45]], dtype=np.float64),
            [(0, 1), (1, 2), (2, 3), (3, 4)],
        ),
        (
            "junction",
            np.array([[64, 64], [35, 25], [93, 25], [30, 100], [100, 100], [64, 125]], dtype=np.float64),
            [(0, 1), (0, 2), (0, 3), (0, 4), (0, 5)],
        ),
        (
            "cycle_tail",
            np.array([[35, 40], [70, 25], [105, 40], [110, 80], [70, 100], [30, 80], [70, 125]], dtype=np.float64),
            [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (4, 6)],
        ),
    ]


def validate_synthetic() -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    transforms = [(28.0, (1.30, 0.78), 0.22), (-42.0, (0.72, 1.35), -0.18)]
    config = GraphArapConfig(iterations=24, angle_step_deg=10.0, allow_reflection=False)
    for name, source, edges in _synthetic_cases():
        for variant, (angle, scale, bend) in enumerate(transforms):
            target = _deform(source, angle, scale, bend, (128.0, 112.0))
            mask = _mask_from_graph(target, edges, radius=12)
            fitted, info = fit_graph_arap(source, edges, target, edges, mask, config)
            legacy, _, _ = map_by_hull_tps(source, target, src_edges=edges, tgt_edges=edges)
            graph_metrics = evaluate_graph_fit(fitted, edges, target, edges, source, mask)
            legacy_metrics = evaluate_graph_fit(legacy, edges, target, edges, source, mask)
            passed = bool(
                np.isfinite(fitted).all()
                and graph_metrics["crossings"] == 0
                and graph_metrics["outside_ratio"] <= 0.01
                and graph_metrics["chamfer_normalized"] <= 0.12
                and graph_metrics["score"] <= legacy_metrics["score"] * 1.20 + 1e-8
            )
            rows.append({
                "case": name,
                "variant": variant,
                "passed": passed,
                "graph": graph_metrics,
                "legacy": legacy_metrics,
                "iterations": int(info.get("iterations", 0)),
            })
    return rows


def _load_standard(std_dir: Path, char: str) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
    path = find_std_npz(std_dir, char)
    if path is None:
        raise FileNotFoundError(char)
    with np.load(path, allow_pickle=True) as data:
        if "joint_xy" in data.files and "graph_edges" in data.files:
            points = np.asarray(data["joint_xy"], dtype=np.float64).reshape(-1, 2)
            edges = [(int(a), int(b)) for a, b in np.asarray(data["graph_edges"]).reshape(-1, 2)]
        else:
            points = np.asarray(data["skel_xy"], dtype=np.float64).reshape(-1, 2)
            edges = iter_edges_from_strokes(data["skel_strokes"], len(points))
    return points, edges


def validate_real(target_npz: Path, std_dir: Path, limit: int = 24) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    with np.load(target_npz, allow_pickle=True) as data:
        chars = [str(value) for value in np.asarray(data["chars"]).reshape(-1)] if "chars" in data.files else []
        point_keys = sorted(key for key in data.files if key.startswith("skel_P_edge_"))[: max(1, int(limit))]
        for point_key in point_keys:
            suffix = point_key.rsplit("_", 1)[-1]
            edge_key = f"skel_G_edge_{suffix}"
            char_key = f"skel_char_edge_{suffix}"
            slot = int(suffix)
            if edge_key not in data.files or (char_key not in data.files and slot >= len(chars)):
                continue
            char = str(np.asarray(data[char_key]).item()) if char_key in data.files else chars[slot]
            target = np.asarray(data[point_key], dtype=np.float64).reshape(-1, 2)
            target_edges = [(int(a), int(b)) for a, b in np.asarray(data[edge_key]).reshape(-1, 2)]
            try:
                source, source_edges = _load_standard(std_dir, char)
            except (FileNotFoundError, KeyError):
                continue
            fitted, info = fit_graph_arap(source, source_edges, target, target_edges)
            legacy, _, _ = map_by_hull_tps(source, target, src_edges=source_edges, tgt_edges=target_edges)
            graph_metrics = evaluate_graph_fit(fitted, source_edges, target, target_edges, source)
            legacy_metrics = evaluate_graph_fit(legacy, source_edges, target, target_edges, source)
            selected_name = "graph_arap" if graph_metrics["score"] <= legacy_metrics["score"] else "legacy"
            selected_metrics = graph_metrics if selected_name == "graph_arap" else legacy_metrics
            passed = bool(
                np.isfinite(fitted).all()
                and selected_metrics["crossings"] == 0
                and selected_metrics["score"] <= legacy_metrics["score"] + 1e-8
            )
            rows.append({
                "slot": slot,
                "char": char,
                "passed": passed,
                "graph": graph_metrics,
                "legacy": legacy_metrics,
                "selected_by_auto": selected_name,
                "auto": selected_metrics,
                "iterations": int(info.get("iterations", 0)),
            })
    return rows


def summarize(rows: List[Dict[str, object]]) -> Dict[str, object]:
    graph_scores = [float(row["graph"]["score"]) for row in rows]
    legacy_scores = [float(row["legacy"]["score"]) for row in rows]
    return {
        "count": len(rows),
        "passed": sum(bool(row["passed"]) for row in rows),
        "pass_rate": float(np.mean([bool(row["passed"]) for row in rows])) if rows else 0.0,
        "graph_score_mean": float(np.mean(graph_scores)) if graph_scores else None,
        "legacy_score_mean": float(np.mean(legacy_scores)) if legacy_scores else None,
        "graph_better_or_equal": sum(graph <= legacy for graph, legacy in zip(graph_scores, legacy_scores)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-npz", type=Path, default=None)
    parser.add_argument(
        "--std-dir",
        type=Path,
        default=Path("/mnt/d/code/word2vg/pipe/pipeline/ttf2besizer/out_stage_100px_fixed_spur_super_mesh"),
    )
    parser.add_argument("--real-limit", type=int, default=24)
    parser.add_argument("--out-json", type=Path, default=Path("graph_arap_acceptance.json"))
    args = parser.parse_args()

    synthetic_rows = validate_synthetic()
    real_rows = validate_real(args.target_npz, args.std_dir, args.real_limit) if args.target_npz else []
    report = {
        "synthetic": {"summary": summarize(synthetic_rows), "rows": synthetic_rows},
        "real": {"summary": summarize(real_rows), "rows": real_rows},
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"synthetic": report["synthetic"]["summary"], "real": report["real"]["summary"]}, indent=2))
    if report["synthetic"]["summary"]["pass_rate"] < 1.0:
        raise SystemExit(1)
    if real_rows and report["real"]["summary"]["pass_rate"] < 0.80:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
