#!/usr/bin/env python3
import argparse
import heapq
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from release_defaults import VORONOI_DEFAULTS

try:
    from scipy import ndimage as ndi
except Exception:
    ndi = None

try:
    from scipy.spatial import cKDTree
except Exception:
    cKDTree = None

try:
    from skimage.morphology import skeletonize as skimage_skeletonize
except Exception:
    skimage_skeletonize = None

try:
    import torch
except Exception:
    torch = None


def _ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


_DISK_STRUCTURE_CACHE: dict[int, np.ndarray] = {}


def _disk_structure(r: int) -> np.ndarray:
    r = int(max(0, r))
    cached = _DISK_STRUCTURE_CACHE.get(r)
    if cached is not None:
        return cached
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    st = ((xx * xx + yy * yy) <= (r * r)).astype(bool)
    _DISK_STRUCTURE_CACHE[r] = st
    return st


def _mask_fg_auto(gray_u8: np.ndarray, thresh: int = 127) -> np.ndarray:
    g = gray_u8.astype(np.float32)
    h, w = g.shape
    corners = np.array([g[0, 0], g[0, w - 1], g[h - 1, 0], g[h - 1, w - 1]], dtype=np.float32)
    bg_white = float(corners.mean()) >= 127.5
    return g < float(thresh) if bg_white else g > float(thresh)


def _norm_edges(E: np.ndarray, n: int) -> np.ndarray:
    E = np.asarray(E, np.int32).reshape(-1, 2)
    ok = (E[:, 0] >= 0) & (E[:, 1] >= 0) & (E[:, 0] < n) & (E[:, 1] < n) & (E[:, 0] != E[:, 1])
    E = E[ok]
    if E.size == 0:
        return np.zeros((0, 2), np.int32)
    return np.unique(np.sort(E, axis=1), axis=0)


def _drop_isolated_nodes(P: np.ndarray, E: np.ndarray) -> tuple:
    P = np.asarray(P, dtype=np.float64).reshape(-1, 2)
    E = _norm_edges(np.asarray(E, dtype=np.int32), P.shape[0])
    if P.shape[0] == 0 or E.shape[0] == 0:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0, 2), dtype=np.int32)
    used = np.zeros((P.shape[0],), dtype=bool)
    used[E.reshape(-1)] = True
    if np.all(used):
        return P, E
    remap = np.full((P.shape[0],), -1, dtype=np.int32)
    keep_idx = np.where(used)[0]
    remap[keep_idx] = np.arange(keep_idx.shape[0], dtype=np.int32)
    P2 = P[keep_idx]
    E2 = remap[E]
    E2 = _norm_edges(E2, P2.shape[0])
    return P2, E2



def _extract_indices(z) -> list:
    idxs = []
    for k in z.files:
        if k.startswith("skel_P_edge_"):
            try:
                idxs.append(int(k.split("_")[-1]))
            except Exception:
                pass
    return sorted(set(idxs))


def _find_std_npz(std_dir: Path, ch: str):
    if (not ch) or (std_dir is None):
        return None
    cands = [ch, ch.lower(), ch.upper()]
    seen = set()
    for cc in cands:
        if cc in seen:
            continue
        seen.add(cc)
        p = std_dir / f"{cc}_outline_binding.npz"
        if p.exists():
            return p
        alt = sorted(std_dir.glob(f"{cc}*.npz"))
        if len(alt) > 0:
            return alt[0]
    return None


def _iter_edges_from_strokes(strokes, n):
    out = []
    try:
        arr = np.asarray(strokes, dtype=object)
    except Exception:
        arr = strokes
    for st in arr:
        try:
            ids = [int(x) for x in np.asarray(st).reshape(-1).tolist()]
        except Exception:
            continue
        ids = [i for i in ids if 0 <= i < int(n)]
        for a, b in zip(ids[:-1], ids[1:]):
            if a != b:
                out.append((int(a), int(b)))
    return out


def _load_std_skeleton(std_dir: Path, ch: str, flip_y: bool = False):
    p = _find_std_npz(std_dir, ch)
    if p is None:
        return None, None, None
    z = np.load(p, allow_pickle=True)
    if 'joint_xy' in z.files and 'graph_edges' in z.files:
        P = np.asarray(z['joint_xy'], dtype=np.float64).reshape(-1, 2)
        E = _norm_edges(np.asarray(z['graph_edges'], dtype=np.int32), P.shape[0])
    elif 'skel_xy' in z.files:
        P = np.asarray(z['skel_xy'], dtype=np.float64).reshape(-1, 2)
        if 'skel_strokes' in z.files:
            E = _norm_edges(np.asarray(_iter_edges_from_strokes(z['skel_strokes'], len(P)), dtype=np.int32), P.shape[0])
        else:
            E = np.zeros((0, 2), np.int32)
    else:
        return None, None, str(p)

    P, E = _drop_isolated_nodes(P, E)
    if len(P) > 0 and bool(flip_y):
        # Optional y-axis flip for std sets stored in y-up coordinates.
        P = P.copy()
        P[:, 1] = -P[:, 1]
    return P, E, str(p)


def _majority_region_id(region_labels: np.ndarray, P: np.ndarray) -> int:
    h, w = region_labels.shape
    if len(P) == 0:
        return -1
    xi = np.clip(np.round(P[:, 0]).astype(np.int32), 0, w - 1)
    yi = np.clip(np.round(P[:, 1]).astype(np.int32), 0, h - 1)
    vals = region_labels[yi, xi]
    vals = vals[vals >= 0]
    if vals.size == 0:
        return -1
    u, c = np.unique(vals, return_counts=True)
    return int(u[np.argmax(c)])


def _load_region_label_meta_from_summary(region_path: Path) -> dict:
    summary_path = region_path.parent / 'summary.json'
    if not summary_path.exists():
        return {}
    try:
        js = json.loads(summary_path.read_text(encoding='utf-8'))
    except Exception:
        return {}
    report = js.get('report', [])
    if not isinstance(report, list):
        return {}
    out = {}
    for label_id, rec in enumerate(report):
        if not isinstance(rec, dict):
            continue
        idx = rec.get('target_letter_index', None)
        ch = rec.get('char', '')
        try:
            idx = int(idx)
        except Exception:
            continue
        out[int(label_id)] = {
            'target_letter_index': int(idx),
            'char': str(ch),
        }
    return out


def _region_id_from_meta(label_meta: dict, idx: int, letter_ch: str) -> int:
    idx = int(idx)
    ch = str(letter_ch)
    exact = [rid for rid, meta in label_meta.items() if int(meta.get('target_letter_index', -999999)) == idx]
    if len(exact) == 1:
        return int(exact[0])
    if len(exact) > 1:
        ch_match = [rid for rid in exact if str(label_meta[rid].get('char', '')) == ch]
        if len(ch_match) == 1:
            return int(ch_match[0])
    return -1


def _binary_boundary(mask: np.ndarray) -> np.ndarray:
    m = mask.astype(bool)
    if not np.any(m):
        return m
    p = np.pad(m, ((1, 1), (1, 1)), mode="constant", constant_values=False)
    er = (
        p[1:-1, 1:-1]
        & p[:-2, 1:-1]
        & p[2:, 1:-1]
        & p[1:-1, :-2]
        & p[1:-1, 2:]
        & p[:-2, :-2]
        & p[:-2, 2:]
        & p[2:, :-2]
        & p[2:, 2:]
    )
    return m & (~er)


def _dilate(mask: np.ndarray, r: int) -> np.ndarray:
    if r <= 0:
        return np.asarray(mask, dtype=bool).copy()
    m = np.asarray(mask, dtype=bool)
    if not np.any(m):
        return np.zeros_like(m, dtype=bool)
    if ndi is not None:
        return ndi.distance_transform_edt(~m) <= float(r)
    h, w = m.shape
    out = np.zeros_like(m, dtype=bool)
    ys, xs = np.where(m)
    offsets = np.argwhere(_disk_structure(int(r))) - int(r)
    for dy, dx in offsets.tolist():
        yy = ys + int(dy)
        xx = xs + int(dx)
        ok = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
        out[yy[ok], xx[ok]] = True
    return out


def _skeleton_tangent_map(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = np.asarray(mask, dtype=bool)
    h, w = m.shape
    ty = np.zeros((h, w), dtype=np.float32)
    tx = np.zeros((h, w), dtype=np.float32)
    ys, xs = np.where(m)
    for y, x in zip(ys.tolist(), xs.tolist()):
        nbs = _neighbor_list_8(m, y, x)
        if len(nbs) == 0:
            continue
        if len(nbs) == 1:
            dy = float(nbs[0][0] - y)
            dx = float(nbs[0][1] - x)
        else:
            pts = [(y, x)] + [(int(py), int(px)) for py, px in nbs]
            best = None
            best_d2 = -1.0
            for i in range(len(pts)):
                for j in range(i + 1, len(pts)):
                    dy0 = float(pts[j][0] - pts[i][0])
                    dx0 = float(pts[j][1] - pts[i][1])
                    d2 = dy0 * dy0 + dx0 * dx0
                    if d2 > best_d2:
                        best_d2 = d2
                        best = (dy0, dx0)
            if best is None:
                continue
            dy, dx = best
        n = float(np.hypot(dy, dx))
        if n <= 1e-6:
            continue
        ty[y, x] = float(dy / n)
        tx[y, x] = float(dx / n)
    return ty, tx


def _adaptive_protect_band_mask(
    skel_mask: np.ndarray,
    region_mask: np.ndarray,
    local_scale: float,
    tangent_scale: float = 1.0,
    normal_scale: float = 1.0,
    tangent_map: tuple[np.ndarray, np.ndarray] | None = None,
    min_radius_px: float = 1.0,
) -> np.ndarray:
    sk = np.asarray(skel_mask, dtype=bool)
    region = np.asarray(region_mask, dtype=bool)
    if (not np.any(sk)) or (not np.any(region)):
        return np.zeros_like(region, dtype=bool)
    if ndi is None:
        region_dt = _dilate(region, 0).astype(np.float32)
        rr = max(0, int(round(float(np.max(region_dt)) * float(local_scale))))
        return _dilate(sk, rr) & region

    region_dt = ndi.distance_transform_edt(region).astype(np.float32)
    local_r = np.zeros_like(region_dt, dtype=np.float32)
    local_r[sk] = np.maximum(float(min_radius_px), region_dt[sk] * float(local_scale))

    dist_to_skel, (iy, ix) = ndi.distance_transform_edt(~sk, return_indices=True)
    base_r = local_r[iy, ix]
    if tangent_map is None or (abs(float(tangent_scale) - 1.0) < 1e-6 and abs(float(normal_scale) - 1.0) < 1e-6):
        return (dist_to_skel <= base_r) & region

    ty_map, tx_map = tangent_map
    ty = ty_map[iy, ix].astype(np.float32)
    tx = tx_map[iy, ix].astype(np.float32)
    yy, xx = np.mgrid[0:region.shape[0], 0:region.shape[1]]
    dy = yy.astype(np.float32) - iy.astype(np.float32)
    dx = xx.astype(np.float32) - ix.astype(np.float32)
    along = np.abs(dy * ty + dx * tx)
    ny = -tx
    nx = ty
    across = np.abs(dy * ny + dx * nx)
    rt = np.maximum(float(min_radius_px), base_r * float(max(1e-3, tangent_scale)))
    rn = np.maximum(float(min_radius_px), base_r * float(max(1e-3, normal_scale)))
    ell = (along / rt) ** 2 + (across / rn) ** 2
    return (ell <= 1.0) & region


def _sample_mask_nearest(mask: np.ndarray, y: float, x: float) -> bool:
    h, w = mask.shape
    iy = int(np.clip(round(float(y)), 0, h - 1))
    ix = int(np.clip(round(float(x)), 0, w - 1))
    return bool(mask[iy, ix])


def _bilateral_halfwidth_map(skel_mask: np.ndarray, region_mask: np.ndarray, tangent_map: tuple[np.ndarray, np.ndarray] | None = None) -> np.ndarray:
    sk = np.asarray(skel_mask, dtype=bool)
    region = np.asarray(region_mask, dtype=bool)
    out = np.zeros(region.shape, dtype=np.float32)
    if (not np.any(sk)) or (not np.any(region)):
        return out
    if tangent_map is None:
        tangent_map = _skeleton_tangent_map(sk)
    ty_map, tx_map = tangent_map
    region_dt = ndi.distance_transform_edt(region).astype(np.float32) if ndi is not None else np.zeros(region.shape, dtype=np.float32)
    h, w = region.shape
    max_steps = max(h, w) * 2
    step = 0.5
    ys, xs = np.where(sk)
    for y, x in zip(ys.tolist(), xs.tolist()):
        ty = float(ty_map[y, x]); tx = float(tx_map[y, x])
        if abs(ty) + abs(tx) <= 1e-6:
            out[y, x] = max(1.0, float(region_dt[y, x]) if ndi is not None else 1.0)
            continue
        ny = -tx
        nx = ty
        nrm = float(np.hypot(ny, nx))
        if nrm <= 1e-6:
            out[y, x] = max(1.0, float(region_dt[y, x]) if ndi is not None else 1.0)
            continue
        ny /= nrm
        nx /= nrm

        def march(sign: float) -> float:
            dist = 0.0
            last_inside = 0.0
            for _ in range(max_steps):
                dist += step
                yy = float(y) + sign * ny * dist
                xx = float(x) + sign * nx * dist
                if yy < 0 or yy >= h or xx < 0 or xx >= w:
                    break
                if not _sample_mask_nearest(region, yy, xx):
                    break
                last_inside = dist
            return float(last_inside)

        dpos = march(+1.0)
        dneg = march(-1.0)
        halfw = 0.5 * (dpos + dneg)
        if ndi is not None:
            halfw = max(halfw, float(region_dt[y, x]))
        out[y, x] = max(1.0, float(halfw))
    return out


def _protect_band_from_local_radius_map(skel_mask: np.ndarray, region_mask: np.ndarray, local_radius_map: np.ndarray, scale: float) -> np.ndarray:
    sk = np.asarray(skel_mask, dtype=bool)
    region = np.asarray(region_mask, dtype=bool)
    if (not np.any(sk)) or (not np.any(region)):
        return np.zeros_like(region, dtype=bool)
    if ndi is None:
        rr = max(0, int(round(float(np.max(local_radius_map[sk])) * float(scale)))) if np.any(sk) else 0
        return _dilate(sk, rr) & region
    local_r = np.zeros(region.shape, dtype=np.float32)
    local_r[sk] = np.maximum(1.0, np.asarray(local_radius_map, dtype=np.float32)[sk] * float(scale))
    dist_to_skel, (iy, ix) = ndi.distance_transform_edt(~sk, return_indices=True)
    base_r = local_r[iy, ix]
    return (dist_to_skel <= base_r) & region


def _transfer_local_radius_map(
    source_points: np.ndarray,
    target_points: np.ndarray,
    edges: np.ndarray,
    source_radius_map: np.ndarray,
    target_skeleton: np.ndarray,
) -> np.ndarray:
    target_radius_map = np.zeros_like(np.asarray(source_radius_map, dtype=np.float32))
    height, width = target_radius_map.shape
    for left, right in _norm_edges(edges, len(source_points)):
        source_left = np.asarray(source_points[int(left)], dtype=np.float64)
        source_right = np.asarray(source_points[int(right)], dtype=np.float64)
        target_left = np.asarray(target_points[int(left)], dtype=np.float64)
        target_right = np.asarray(target_points[int(right)], dtype=np.float64)
        sample_count = max(2, int(np.ceil(np.linalg.norm(target_right - target_left) / 0.5)) + 1)
        for blend in np.linspace(0.0, 1.0, sample_count):
            source = (1.0 - blend) * source_left + blend * source_right
            target = (1.0 - blend) * target_left + blend * target_right
            source_x = int(np.clip(round(float(source[0])), 0, width - 1))
            source_y = int(np.clip(round(float(source[1])), 0, height - 1))
            target_x = int(np.clip(round(float(target[0])), 0, width - 1))
            target_y = int(np.clip(round(float(target[1])), 0, height - 1))
            target_radius_map[target_y, target_x] = max(
                target_radius_map[target_y, target_x],
                float(source_radius_map[source_y, source_x]),
            )
    seeded = target_radius_map > 0
    target_skeleton = np.asarray(target_skeleton, dtype=bool)
    if np.any(seeded):
        _, (nearest_y, nearest_x) = ndi.distance_transform_edt(~seeded, return_indices=True)
        target_radius_map[target_skeleton] = target_radius_map[nearest_y[target_skeleton], nearest_x[target_skeleton]]
    return target_radius_map


def _graph_topology_signature(E: np.ndarray, n: int) -> dict:
    E = _norm_edges(E, n)
    used = np.zeros((int(n),), dtype=bool)
    if len(E) > 0:
        used[E.reshape(-1)] = True
    adj = [[] for _ in range(int(n))]
    for a, b in E.tolist():
        adj[int(a)].append(int(b))
        adj[int(b)].append(int(a))
    seen = np.zeros((int(n),), dtype=bool)
    components = 0
    for start in np.where(used)[0].tolist():
        if seen[start]:
            continue
        components += 1
        stack = [int(start)]
        seen[start] = True
        while stack:
            cur = stack.pop()
            for nxt in adj[cur]:
                if not seen[nxt]:
                    seen[nxt] = True
                    stack.append(int(nxt))
    used_count = int(np.count_nonzero(used))
    cycle_rank = max(0, int(len(E)) - used_count + int(components))
    degrees = np.asarray([len(v) for v in adj], dtype=np.int32)
    return {
        "components": int(components),
        "cycles": int(cycle_rank),
        "endpoints": int(np.count_nonzero(degrees == 1)),
        "junctions": int(np.count_nonzero(degrees >= 3)),
    }


def _mask_topology_signature(
    mask: np.ndarray,
    min_hole_area: int | None = None,
    min_component_area: int | None = None,
) -> dict:
    m = np.asarray(mask, dtype=bool)
    if not np.any(m):
        return {"components": 0, "holes": 0, "hole_areas": []}
    mask_pixels = int(np.count_nonzero(m))
    if ndi is not None:
        cl, component_count_raw = ndi.label(m, structure=ndi.generate_binary_structure(2, 2))
        component_areas = [int(np.count_nonzero(cl == cid)) for cid in range(1, int(component_count_raw) + 1)]
        holes = ndi.binary_fill_holes(m) & (~m)
        hl, nh = ndi.label(holes, structure=ndi.generate_binary_structure(2, 2))
        areas = [int(np.count_nonzero(hl == hid)) for hid in range(1, int(nh) + 1)]
    else:
        cl, component_count_raw = _connected_components_8(m)
        component_areas = [int(np.count_nonzero(cl == cid)) for cid in range(int(component_count_raw))]
        areas = []
    if min_component_area is None:
        min_component_area = max(16, int(round(float(mask_pixels) * 0.005)))
    if min_hole_area is None:
        min_hole_area = max(8, int(round(float(mask_pixels) * 0.002)))
    kept_components = [area for area in component_areas if area >= int(min_component_area)]
    kept_areas = [area for area in areas if area >= int(min_hole_area)]
    return {
        "components": int(len(kept_components)),
        "components_raw": int(component_count_raw),
        "component_areas": sorted(component_areas, reverse=True),
        "min_component_area": int(min_component_area),
        "holes": int(len(kept_areas)),
        "hole_areas": kept_areas,
        "min_hole_area": int(min_hole_area),
    }


def _node_hop_matrix(E: np.ndarray, n: int) -> np.ndarray:
    adj = [[] for _ in range(int(n))]
    for a, b in _norm_edges(E, n).tolist():
        adj[int(a)].append(int(b))
        adj[int(b)].append(int(a))
    inf = int(n) + 1
    hops = np.full((int(n), int(n)), inf, dtype=np.int32)
    for start in range(int(n)):
        hops[start, start] = 0
        queue = [int(start)]
        head = 0
        while head < len(queue):
            cur = queue[head]
            head += 1
            next_hop = int(hops[start, cur]) + 1
            for nxt in adj[cur]:
                if next_hop < int(hops[start, nxt]):
                    hops[start, nxt] = next_hop
                    queue.append(int(nxt))
    return hops


def _dense_graph_samples(Ps: np.ndarray, E: np.ndarray, step_px: float = 0.75) -> tuple[np.ndarray, np.ndarray]:
    points = []
    edge_ids = []
    step_px = max(0.25, float(step_px))
    for edge_id, (a, b) in enumerate(np.asarray(E, dtype=np.int32).reshape(-1, 2).tolist()):
        p0 = np.asarray(Ps[int(a)], dtype=np.float64)
        p1 = np.asarray(Ps[int(b)], dtype=np.float64)
        count = max(2, int(np.ceil(float(np.linalg.norm(p1 - p0)) / step_px)) + 1)
        for t in np.linspace(0.0, 1.0, count, endpoint=True):
            points.append((1.0 - float(t)) * p0 + float(t) * p1)
            edge_ids.append(int(edge_id))
    return np.asarray(points, dtype=np.float64), np.asarray(edge_ids, dtype=np.int32)


def _voronoi_safe_radius_cap(
    Ps: np.ndarray,
    E: np.ndarray,
    skel_mask: np.ndarray,
    region_mask: np.ndarray,
    nonlocal_hops: int,
    boundary_margin_ratio: float,
    branch_gap_ratio: float,
) -> tuple[np.ndarray, dict]:
    sk = np.asarray(skel_mask, dtype=bool)
    region = np.asarray(region_mask, dtype=bool)
    region_dt = ndi.distance_transform_edt(region).astype(np.float32)
    samples, sample_edge_ids = _dense_graph_samples(Ps, E)
    hop = _node_hop_matrix(E, len(Ps))
    edges = np.asarray(E, dtype=np.int32).reshape(-1, 2)
    edge_local = np.zeros((len(edges), len(edges)), dtype=bool)
    for edge_a, (a0, a1) in enumerate(edges.tolist()):
        for edge_b, (b0, b1) in enumerate(edges.tolist()):
            min_hop = min(int(hop[a0, b0]), int(hop[a0, b1]), int(hop[a1, b0]), int(hop[a1, b1]))
            edge_local[edge_a, edge_b] = min_hop <= int(nonlocal_hops)

    nearest_nonlocal = np.full((len(samples),), np.inf, dtype=np.float64)
    if len(samples) > 0:
        delta = samples[:, None, :] - samples[None, :, :]
        distances = np.sqrt(np.sum(delta * delta, axis=2))
        local_pairs = edge_local[sample_edge_ids[:, None], sample_edge_ids[None, :]]
        distances[local_pairs] = np.inf
        nearest_nonlocal = np.min(distances, axis=1)

    ys, xs = np.where(sk)
    radius_cap = np.zeros(region.shape, dtype=np.float32)
    if len(xs) == 0 or len(samples) == 0:
        return radius_cap, {"sample_count": int(len(samples)), "finite_collision_samples": 0}
    skel_points = np.stack([xs.astype(np.float64), ys.astype(np.float64)], axis=1)
    if cKDTree is not None:
        _, nearest_idx = cKDTree(samples).query(skel_points, k=1)
    else:
        nearest_idx = np.argmin(np.sum((skel_points[:, None, :] - samples[None, :, :]) ** 2, axis=2), axis=1)
    collision_distance = nearest_nonlocal[np.asarray(nearest_idx, dtype=np.int64)]
    boundary_distance = region_dt[ys, xs].astype(np.float64)
    boundary_margin = np.maximum(1.0, boundary_distance * float(boundary_margin_ratio))
    boundary_cap = np.maximum(0.0, boundary_distance - boundary_margin)
    collision_cap = np.full_like(boundary_cap, np.inf)
    finite = np.isfinite(collision_distance)
    collision_cap[finite] = 0.5 * np.maximum(0.0, 1.0 - float(branch_gap_ratio)) * collision_distance[finite]
    cap = collision_cap
    radius_cap[ys, xs] = cap.astype(np.float32)
    finite_cap = cap[np.isfinite(cap)]
    return radius_cap, {
        "sample_count": int(len(samples)),
        "finite_collision_samples": int(np.count_nonzero(np.isfinite(nearest_nonlocal))),
        "boundary_clearance_q10": float(np.quantile(boundary_distance, 0.10)),
        "boundary_clearance_q50": float(np.quantile(boundary_distance, 0.50)),
        "boundary_limited": False,
        "radius_cap_q10": float(np.quantile(finite_cap, 0.10)) if finite_cap.size else None,
        "radius_cap_q50": float(np.quantile(finite_cap, 0.50)) if finite_cap.size else None,
    }


def _auto_voronoi_safe_band(
    Ps: np.ndarray,
    E: np.ndarray,
    skel_mask: np.ndarray,
    region_mask: np.ndarray,
    alpha_min: float,
    alpha_max: float,
    alpha_step: float,
    sweetspot: float,
    robust_delta: float,
    nonlocal_hops: int,
    boundary_margin_ratio: float,
    branch_gap_ratio: float,
    min_radius_px: float,
    smooth_sigma: float,
) -> tuple[np.ndarray, np.ndarray, dict]:
    sk = np.asarray(skel_mask, dtype=bool)
    region = np.asarray(region_mask, dtype=bool)
    graph_sig = _graph_topology_signature(E, len(Ps))
    region_dt = ndi.distance_transform_edt(region).astype(np.float32)
    radius_cap, cap_info = _voronoi_safe_radius_cap(
        Ps, E, sk, region,
        nonlocal_hops=int(nonlocal_hops),
        boundary_margin_ratio=float(boundary_margin_ratio),
        branch_gap_ratio=float(branch_gap_ratio),
    )
    expected_components = int(graph_sig["components"])
    expected_holes = int(graph_sig["cycles"])
    skel_count = max(1, int(np.count_nonzero(sk)))
    dist_to_skel, (nearest_y, nearest_x) = ndi.distance_transform_edt(~sk, return_indices=True)
    skeleton_clearance = region_dt[sk]
    clearance_floor = float(np.quantile(skeleton_clearance, 0.25)) if skeleton_clearance.size else 0.0

    def evaluate(alpha: float) -> tuple[np.ndarray, np.ndarray, dict]:
        desired = np.maximum(float(min_radius_px), np.maximum(region_dt, clearance_floor) * float(alpha))
        local_radius = np.zeros(region.shape, dtype=np.float32)
        local_radius[sk] = np.minimum(desired[sk], radius_cap[sk])
        nearest_radius = local_radius[nearest_y, nearest_x]
        band = dist_to_skel <= nearest_radius
        if float(smooth_sigma) > 0.0:
            signed_distance = ndi.distance_transform_edt(band) - ndi.distance_transform_edt(~band)
            band = ndi.gaussian_filter(signed_distance.astype(np.float32), sigma=float(smooth_sigma)) >= 0.0
            band |= sk
        mask_sig = _mask_topology_signature(band)
        coverage = float(np.count_nonzero(band & sk)) / float(skel_count)
        radius_values = local_radius[sk]
        radius_q05 = float(np.quantile(radius_values, 0.05)) if radius_values.size else 0.0
        radius_q50 = float(np.quantile(radius_values, 0.50)) if radius_values.size else 0.0
        valid = (
            coverage >= 0.98
            and radius_q05 >= 0.95 * float(min_radius_px)
            and int(mask_sig["components"]) == expected_components
            and int(mask_sig["holes"]) == expected_holes
        )
        metrics = {
            "alpha": float(alpha),
            "valid": bool(valid),
            "skeleton_coverage": float(coverage),
            "radius_q05": radius_q05,
            "radius_q50": radius_q50,
            "band_pixels": int(np.count_nonzero(band)),
            "mask_topology": mask_sig,
        }
        return band, local_radius, metrics

    lo = min(float(alpha_min), float(alpha_max))
    hi = max(float(alpha_min), float(alpha_max))
    step = max(1e-3, float(alpha_step))
    alphas = np.arange(lo, hi + 0.5 * step, step, dtype=np.float64)
    scans = []
    bands = []
    radii = []
    for alpha in alphas.tolist():
        band, local_radius, metrics = evaluate(float(alpha))
        bands.append(band)
        radii.append(local_radius)
        scans.append(metrics)

    runs = []
    start = None
    for pos, metrics in enumerate(scans + [{"valid": False}]):
        if bool(metrics["valid"]) and start is None:
            start = pos
        elif (not bool(metrics["valid"])) and start is not None:
            runs.append((int(start), int(pos - 1)))
            start = None
    if runs:
        run_start, run_end = max(runs, key=lambda pair: (pair[1] - pair[0], scans[pair[1]]["radius_q50"]))
        fraction = float(np.clip(sweetspot, 0.0, 1.0))
        selected_pos = int(round(run_start + fraction * (run_end - run_start)))
    else:
        selected_pos = min(
            range(len(scans)),
            key=lambda pos: (
                abs(int(scans[pos]["mask_topology"]["components"]) - expected_components)
                + abs(int(scans[pos]["mask_topology"]["holes"]) - expected_holes),
                -float(scans[pos]["skeleton_coverage"]),
                -float(scans[pos]["radius_q50"]),
            ),
        )
        run_start = selected_pos
        run_end = selected_pos

    selected_alpha = float(scans[selected_pos]["alpha"])
    low_band, _, low_metrics = evaluate(max(lo, selected_alpha - float(robust_delta)))
    high_band, _, high_metrics = evaluate(min(hi, selected_alpha + float(robust_delta)))
    del low_band, high_band
    robust_pass = bool(scans[selected_pos]["valid"] and low_metrics["valid"] and high_metrics["valid"])
    report = {
        "mode": "voronoi_safe",
        "pass": robust_pass,
        "graph_topology": graph_sig,
        "safe_alpha_interval": [float(scans[run_start]["alpha"]), float(scans[run_end]["alpha"])],
        "selected_alpha": selected_alpha,
        "selected": scans[selected_pos],
        "robust_checks": {
            "delta": float(robust_delta),
            "low": low_metrics,
            "high": high_metrics,
        },
        "radius_cap": cap_info,
        "clearance_floor_q25": float(clearance_floor),
        "smooth_sigma": float(smooth_sigma),
        "scan": scans,
    }
    return bands[selected_pos], radii[selected_pos], report


def _keep_components_with_centerline(mask: np.ndarray, centerline_mask: np.ndarray) -> tuple[np.ndarray, dict]:
    source = np.asarray(mask, dtype=bool)
    centerline = np.asarray(centerline_mask, dtype=bool) & source
    if ndi is not None:
        labels, component_count = ndi.label(source, structure=ndi.generate_binary_structure(2, 2))
        kept_ids = np.unique(labels[centerline])
        kept_ids = kept_ids[kept_ids > 0]
        kept = np.isin(labels, kept_ids) if kept_ids.size > 0 else np.zeros_like(source, dtype=bool)
    else:
        labels, component_count = _connected_components_8(source)
        kept_ids = np.unique(labels[centerline])
        kept_ids = kept_ids[kept_ids >= 0]
        kept = np.isin(labels, kept_ids) & source if kept_ids.size > 0 else np.zeros_like(source, dtype=bool)
    kept_component_count = int(len(kept_ids))
    return kept, {
        "source_components": int(component_count),
        "kept_components": kept_component_count,
        "dropped_components": int(component_count) - kept_component_count,
        "source_pixels": int(np.count_nonzero(source)),
        "kept_pixels": int(np.count_nonzero(kept)),
        "dropped_pixels": int(np.count_nonzero(source & (~kept))),
        "centerline_seed_pixels": int(np.count_nonzero(centerline)),
    }


def _split_centerline_by_boundary_contact(
    centerline_mask: np.ndarray,
    region_mask: np.ndarray,
    boundary_contact_min_pixels: int,
    boundary_contact_min_ratio: float,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    centerline = np.asarray(centerline_mask, dtype=bool)
    region = np.asarray(region_mask, dtype=bool)
    boundary_near = _dilate(_binary_boundary(region), 1)
    labels, component_count = _connected_components_8(centerline)
    open_mask = np.zeros_like(centerline)
    internal_mask = np.zeros_like(centerline)
    records = []
    for component_id in range(int(component_count)):
        component = labels == component_id
        pixels = int(np.count_nonzero(component))
        boundary_contact_pixels = int(np.count_nonzero(component & boundary_near))
        boundary_contact_threshold = max(
            int(boundary_contact_min_pixels),
            int(np.ceil(float(pixels) * max(0.0, float(boundary_contact_min_ratio)))),
        )
        is_open = bool(boundary_contact_pixels >= boundary_contact_threshold)
        if is_open:
            open_mask |= component
        else:
            internal_mask |= component
        records.append({
            "component_id": int(component_id),
            "pixels": pixels,
            "boundary_contact_pixels": boundary_contact_pixels,
            "boundary_contact_threshold": boundary_contact_threshold,
            "open": is_open,
        })
    return open_mask, internal_mask, records


def _filter_centerline_components_by_support(
    centerline_mask: np.ndarray,
    region_mask: np.ndarray,
    required_open_components: int,
    required_internal_components: int,
    min_pixels: int,
    min_ratio: float,
    boundary_contact_min_pixels: int,
    boundary_contact_min_ratio: float,
) -> tuple[np.ndarray, dict]:
    centerline = np.asarray(centerline_mask, dtype=bool)
    region = np.asarray(region_mask, dtype=bool)
    labels, component_count = _connected_components_8(centerline)
    _, _, records = _split_centerline_by_boundary_contact(
        centerline,
        region,
        boundary_contact_min_pixels,
        boundary_contact_min_ratio,
    )

    open_records = [record for record in records if record["open"]]
    internal_records = [record for record in records if not record["open"]]
    largest = max([int(record["pixels"]) for record in records] or [0])
    threshold = max(int(min_pixels), int(np.ceil(float(largest) * max(0.0, float(min_ratio)))))
    kept_ids = {
        int(record["component_id"])
        for record in records
        if int(record["pixels"]) >= threshold
    }

    supported_ids = {
        int(record["component_id"])
        for record in records
        if int(record["pixels"]) >= threshold
    }
    if int(required_open_components) <= 0:
        kept_ids.difference_update(int(record["component_id"]) for record in open_records)
    else:
        strongest_open = sorted(
            (record for record in open_records if int(record["component_id"]) in supported_ids),
            key=lambda record: int(record["pixels"]),
            reverse=True,
        )
        kept_ids.update(
            int(record["component_id"])
            for record in strongest_open[: int(required_open_components)]
        )
    strongest_internal = sorted(
        (record for record in internal_records if int(record["component_id"]) in supported_ids),
        key=lambda record: int(record["pixels"]),
        reverse=True,
    )
    kept_ids.update(
        int(record["component_id"])
        for record in strongest_internal[: int(required_internal_components)]
    )

    filtered = np.isin(labels, sorted(kept_ids)) & centerline if kept_ids else np.zeros_like(centerline)
    for record in records:
        record["kept"] = bool(int(record["component_id"]) in kept_ids)
    return filtered, {
        "pass": bool(
            sum(bool(record["kept"] and record["open"]) for record in records) >= int(required_open_components)
            and sum(bool(record["kept"] and not record["open"]) for record in records) >= int(required_internal_components)
        ),
        "threshold_pixels": int(threshold),
        "min_pixels": int(min_pixels),
        "min_ratio": float(min_ratio),
        "boundary_contact_min_pixels": int(boundary_contact_min_pixels),
        "boundary_contact_min_ratio": float(boundary_contact_min_ratio),
        "required_open_components": int(required_open_components),
        "required_internal_components": int(required_internal_components),
        "source_components": int(component_count),
        "kept_components": int(len(kept_ids)),
        "dropped_components": int(component_count) - int(len(kept_ids)),
        "source_pixels": int(np.count_nonzero(centerline)),
        "kept_pixels": int(np.count_nonzero(filtered)),
        "components": records,
    }


def _auto_voronoi_engrave_width(
    line_mask: np.ndarray,
    region_mask: np.ndarray,
    protect_mask: np.ndarray,
    target_area_ratio: float,
    area_tolerance: float,
    min_radius_px: int,
    max_radius_px: int,
    internal_line_mask: np.ndarray | None = None,
    internal_boundary_guard_px: int = 0,
) -> tuple[np.ndarray, dict]:
    lines = np.asarray(line_mask, dtype=bool)
    region = np.asarray(region_mask, dtype=bool)
    protect = np.asarray(protect_mask, dtype=bool)
    region_pixels = max(1, int(np.count_nonzero(region)))
    internal_lines = np.zeros_like(lines)
    if internal_line_mask is not None:
        internal_lines = np.asarray(internal_line_mask, dtype=bool) & lines
    open_lines = lines & (~internal_lines)
    guard_px = max(0, int(internal_boundary_guard_px))
    internal_allowed = region.copy()
    if guard_px > 0:
        internal_allowed = ndi.distance_transform_edt(region) > float(guard_px)
    internal_lines &= internal_allowed
    effective_lines = open_lines | internal_lines
    distance_to_open = ndi.distance_transform_edt(~open_lines) if np.any(open_lines) else None
    distance_to_internal = ndi.distance_transform_edt(~internal_lines) if np.any(internal_lines) else None
    scans = []
    masks = []
    lo = max(0, int(min_radius_px))
    hi = max(lo, int(max_radius_px))
    target = float(np.clip(target_area_ratio, 0.0, 1.0))
    tolerance = max(0.0, float(area_tolerance))
    centerline_seeds = effective_lines & region & (~protect)
    for radius in range(lo, hi + 1):
        raw_engrave = np.zeros_like(region)
        if distance_to_open is not None:
            raw_engrave |= (distance_to_open <= float(radius)) & region
        if distance_to_internal is not None:
            raw_engrave |= (distance_to_internal <= float(radius)) & internal_allowed
        raw_engrave &= ~protect
        engrave, centerline_filter = _keep_components_with_centerline(raw_engrave, centerline_seeds)
        _, boundary_info = _engraving_connection_info(engrave, region)
        area_ratio = float(np.count_nonzero(engrave)) / float(region_pixels)
        scans.append({
            "radius_px": int(radius),
            "engrave_pixels": int(np.count_nonzero(engrave)),
            "area_ratio": area_ratio,
            "target_error": abs(area_ratio - target),
            "boundary_connected_components": int(boundary_info["open_components"]),
            "internal_components": int(boundary_info["internal_components"]),
            "centerline_component_filter": centerline_filter,
        })
        masks.append(engrave)
    in_band = [
        pos for pos, rec in enumerate(scans)
        if target - tolerance <= float(rec["area_ratio"]) <= target + tolerance
        and int(rec["boundary_connected_components"]) > 0
    ]
    if in_band:
        selected_pos = min(in_band, key=lambda pos: (float(scans[pos]["target_error"]), int(scans[pos]["radius_px"])))
    else:
        open_positions = [pos for pos, rec in enumerate(scans) if int(rec["boundary_connected_components"]) > 0]
        candidates = open_positions if open_positions else list(range(len(scans)))
        selected_pos = min(candidates, key=lambda pos: (float(scans[pos]["target_error"]), int(scans[pos]["radius_px"])))
    selected = scans[selected_pos]
    report = {
        "mode": "auto_area_ratio",
        "pass": bool(
            int(selected["engrave_pixels"]) > 0
            and float(selected["area_ratio"]) >= max(0.0, target - tolerance)
        ),
        "target_area_ratio": target,
        "area_tolerance": tolerance,
        "selected_radius_px": int(selected["radius_px"]),
        "selected_area_ratio": float(selected["area_ratio"]),
        "internal_boundary_guard_px": int(guard_px),
        "scan": scans,
    }
    return masks[selected_pos], report


def _engraving_connection_info(mask: np.ndarray, region_mask: np.ndarray) -> tuple[np.ndarray, dict]:
    engraving = np.asarray(mask, dtype=bool)
    region = np.asarray(region_mask, dtype=bool)
    boundary_near = _dilate(_binary_boundary(region), 1)
    if ndi is not None:
        labels, component_count = ndi.label(engraving, structure=ndi.generate_binary_structure(2, 2))
        kept_ids = np.unique(labels[engraving & boundary_near])
        kept_ids = kept_ids[kept_ids > 0]
        open_components = int(len(kept_ids))
        internal_components = int(component_count) - open_components
    else:
        labels, component_count = _connected_components_8(engraving)
        open_components = 0
        internal_components = 0
        for component_id in range(int(component_count)):
            component = labels == int(component_id)
            if np.any(component & boundary_near):
                open_components += 1
            else:
                internal_components += 1
    return engraving.copy(), {
        "pass": bool(np.any(engraving) and open_components > 0),
        "source_components": int(component_count),
        "open_components": int(open_components),
        "internal_components": int(internal_components),
        "has_external_connection": bool(open_components > 0),
    }


def _legacy_compensated_band_mask(
    skel_mask: np.ndarray,
    region_mask: np.ndarray,
    base_radius_px: float,
    tangent_map: tuple[np.ndarray, np.ndarray] | None = None,
    comp_ratio: float = 0.35,
    smooth_sigma: float = 3.0,
    cap_ratio: float = 1.25,
) -> np.ndarray:
    sk = np.asarray(skel_mask, dtype=bool)
    region = np.asarray(region_mask, dtype=bool)
    if (not np.any(sk)) or (not np.any(region)):
        return np.zeros_like(region, dtype=bool)
    base_r = float(max(1.0, base_radius_px))
    local_halfw = _bilateral_halfwidth_map(sk, region, tangent_map=tangent_map)
    local_r = np.zeros(region.shape, dtype=np.float32)
    local_r[sk] = np.maximum(base_r, local_halfw[sk])
    mixed_r = np.zeros(region.shape, dtype=np.float32)
    mixed_r[sk] = base_r + float(max(0.0, comp_ratio)) * (local_r[sk] - base_r)
    cap_r = float(max(base_r, base_r * max(1.0, cap_ratio)))
    mixed_r[sk] = np.minimum(mixed_r[sk], cap_r)
    if ndi is not None and smooth_sigma > 0:
        num = gaussian_filter((mixed_r * sk.astype(np.float32)), sigma=float(smooth_sigma))
        den = gaussian_filter(sk.astype(np.float32), sigma=float(smooth_sigma))
        smoothed = np.zeros_like(mixed_r, dtype=np.float32)
        ok = den > 1e-6
        smoothed[ok] = num[ok] / den[ok]
        mixed_r[sk] = np.maximum(base_r, np.minimum(smoothed[sk], cap_r))
    return _protect_band_from_local_radius_map(sk, region, mixed_r, scale=1.0)


def _nearest_owner_indices(
    qx: np.ndarray,
    qy: np.ndarray,
    pts: np.ndarray,
    chunk: int,
    backend: str = "auto",
) -> np.ndarray:
    qx = np.asarray(qx, dtype=np.float32).reshape(-1)
    qy = np.asarray(qy, dtype=np.float32).reshape(-1)
    pts = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
    if qx.size == 0 or pts.shape[0] == 0:
        return np.zeros((qx.size,), dtype=np.int32)

    use_backend = str(backend).strip().lower()
    if use_backend not in {"auto", "numpy", "scipy", "torch"}:
        use_backend = "auto"

    if use_backend in {"auto", "torch"} and torch is not None and bool(torch.cuda.is_available()):
        device = torch.device("cuda")
        pts_t = torch.as_tensor(pts, dtype=torch.float32, device=device)
        owner = np.empty((qx.shape[0],), dtype=np.int32)
        for i0 in range(0, qx.shape[0], chunk):
            i1 = min(qx.shape[0], i0 + chunk)
            q_t = torch.stack(
                [
                    torch.as_tensor(qx[i0:i1], dtype=torch.float32, device=device),
                    torch.as_tensor(qy[i0:i1], dtype=torch.float32, device=device),
                ],
                dim=1,
            )
            d2 = torch.sum((q_t[:, None, :] - pts_t[None, :, :]) ** 2, dim=2)
            owner[i0:i1] = torch.argmin(d2, dim=1).to(torch.int32).cpu().numpy()
        return owner

    if use_backend in {"auto", "scipy"} and cKDTree is not None:
        tree = cKDTree(pts)
        _, owner = tree.query(np.column_stack([qx, qy]), workers=-1)
        return np.asarray(owner, dtype=np.int32)

    owner = np.empty((qx.shape[0],), dtype=np.int32)
    for i0 in range(0, qx.shape[0], chunk):
        i1 = min(qx.shape[0], i0 + chunk)
        dx = qx[i0:i1][:, None] - pts[None, :, 0]
        dy = qy[i0:i1][:, None] - pts[None, :, 1]
        d2 = dx * dx + dy * dy
        owner[i0:i1] = np.argmin(d2, axis=1).astype(np.int32)
    return owner


def _estimate_fill_radius_99(skel_mask: np.ndarray, region_mask: np.ndarray) -> int:
    region = np.asarray(region_mask, dtype=bool)
    skel = np.asarray(skel_mask, dtype=bool)
    denom = int(np.sum(region))
    if denom <= 0:
        return 0
    if not np.any(skel):
        return 0

    # Find the minimal integer radius such that dilated skeleton covers >99% of region.
    target = 0.99
    lo, hi = 0, 1
    max_r = int(max(region.shape))

    def _cov(r: int) -> float:
        d = _dilate(skel, int(r))
        return float(np.sum(d & region)) / float(denom)

    while hi < max_r and _cov(hi) < target:
        hi *= 2
    hi = min(hi, max_r)
    if _cov(hi) < target:
        return hi

    while lo < hi:
        mid = (lo + hi) // 2
        if _cov(mid) >= target:
            hi = mid
        else:
            lo = mid + 1
    return int(lo)


def _make_palette(n: int) -> np.ndarray:
    if n <= 0:
        return np.zeros((0, 3), dtype=np.uint8)
    xs = np.arange(n, dtype=np.float32)
    r = (127.5 * (1 + np.sin(0.47 * xs + 0.0))).astype(np.uint8)
    g = (127.5 * (1 + np.sin(0.47 * xs + 2.1))).astype(np.uint8)
    b = (127.5 * (1 + np.sin(0.47 * xs + 4.2))).astype(np.uint8)
    return np.stack([r, g, b], axis=1)


def _blend_on_white(rgb: tuple[int, int, int], alpha: float) -> np.ndarray:
    a = float(max(0.0, min(1.0, alpha)))
    base = np.asarray(rgb, dtype=np.float32).reshape(1, 1, 3)
    white = np.full((1, 1, 3), 255.0, dtype=np.float32)
    out = white * (1.0 - a) + base * a
    return np.round(out[0, 0]).astype(np.uint8)


def _owner_adjacency(owner_img: np.ndarray, region_img: np.ndarray) -> dict[int, set[int]]:
    owner_img = np.asarray(owner_img, dtype=np.int32)
    region_img = np.asarray(region_img, dtype=bool)
    owners = sorted(int(v) for v in np.unique(owner_img[region_img & (owner_img >= 0)]))
    adj = {oid: set() for oid in owners}

    a = owner_img[:, :-1]
    b = owner_img[:, 1:]
    ok = region_img[:, :-1] & region_img[:, 1:] & (a >= 0) & (b >= 0) & (a != b)
    ys, xs = np.where(ok)
    for y, x in zip(ys.tolist(), xs.tolist()):
        i = int(a[y, x])
        j = int(b[y, x])
        adj.setdefault(i, set()).add(j)
        adj.setdefault(j, set()).add(i)

    a = owner_img[:-1, :]
    b = owner_img[1:, :]
    ok = region_img[:-1, :] & region_img[1:, :] & (a >= 0) & (b >= 0) & (a != b)
    ys, xs = np.where(ok)
    for y, x in zip(ys.tolist(), xs.tolist()):
        i = int(a[y, x])
        j = int(b[y, x])
        adj.setdefault(i, set()).add(j)
        adj.setdefault(j, set()).add(i)

    return adj


def _owner_alpha_map(owner_img: np.ndarray, region_img: np.ndarray, alpha_levels: list[float]) -> dict[int, float]:
    levels = [float(max(0.0, min(1.0, a))) for a in alpha_levels]
    if len(levels) == 0:
        levels = [0.5]
    adj = _owner_adjacency(owner_img, region_img)
    order = sorted(adj.keys(), key=lambda k: (-len(adj[k]), int(k)))
    out = {}
    for oid in order:
        used = {out[nbr] for nbr in adj[oid] if nbr in out}
        chosen = None
        for alpha in levels:
            if alpha not in used:
                chosen = alpha
                break
        if chosen is None:
            chosen = levels[int(oid) % len(levels)]
        out[int(oid)] = float(chosen)
    return out


def _letter_bbox(region: np.ndarray, P: np.ndarray) -> tuple:
    ys, xs = np.where(region)
    if xs.size == 0:
        x0 = int(np.floor(np.min(P[:, 0])))
        x1 = int(np.ceil(np.max(P[:, 0])))
        y0 = int(np.floor(np.min(P[:, 1])))
        y1 = int(np.ceil(np.max(P[:, 1])))
    else:
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        x0 = min(x0, int(np.floor(np.min(P[:, 0]))))
        x1 = max(x1, int(np.ceil(np.max(P[:, 0]))))
        y0 = min(y0, int(np.floor(np.min(P[:, 1]))))
        y1 = max(y1, int(np.ceil(np.max(P[:, 1]))))
    return x0, y0, x1, y1


def _layout_transform(region: np.ndarray, P: np.ndarray, out_wh: int, pad: int):
    x0, y0, x1, y1 = _letter_bbox(region, P)
    bw = max(1, x1 - x0 + 1)
    bh = max(1, y1 - y0 + 1)
    inner = max(1, out_wh - 2 * pad)
    s = min(inner / bw, inner / bh)
    tx = (out_wh - bw * s) * 0.5 - x0 * s
    ty = (out_wh - bh * s) * 0.5 - y0 * s
    return s, tx, ty


def _scale_points_about_centroid(
    points: np.ndarray,
    scale: float,
    edges: np.ndarray | None = None,
    endpoint_anchor_hops: int = 0,
) -> np.ndarray:
    output = np.asarray(points, dtype=np.float64).copy()
    if len(output) == 0:
        return output
    factor = float(scale)
    if factor <= 0.0:
        raise ValueError(f"skeleton center scale must be positive, got {factor}")
    center = np.mean(output, axis=0, keepdims=True)
    local_scale = np.full((len(output),), factor, dtype=np.float64)
    anchor_hops = max(0, int(endpoint_anchor_hops))
    if anchor_hops > 0 and edges is not None:
        graph_edges = _norm_edges(np.asarray(edges, dtype=np.int32), len(output))
        degree = np.zeros((len(output),), dtype=np.int32)
        neighbors = [[] for _ in range(len(output))]
        for left, right in graph_edges:
            degree[int(left)] += 1
            degree[int(right)] += 1
            neighbors[int(left)].append(int(right))
            neighbors[int(right)].append(int(left))
        distance = np.full((len(output),), anchor_hops + 1, dtype=np.int32)
        queue = [int(node) for node in np.where(degree == 1)[0]]
        for node in queue:
            distance[node] = 0
        for node in queue:
            next_distance = int(distance[node]) + 1
            if next_distance > anchor_hops:
                continue
            for neighbor in neighbors[node]:
                if next_distance < int(distance[neighbor]):
                    distance[neighbor] = next_distance
                    queue.append(neighbor)
        blend = np.clip(distance.astype(np.float64) / float(anchor_hops), 0.0, 1.0)
        local_scale = 1.0 - (1.0 - factor) * blend
    return center + (output - center) * local_scale[:, None]


def _render_centered_region_skeleton(
    region: np.ndarray,
    P: np.ndarray,
    E: np.ndarray,
    out_wh: int,
    pad: int,
    region_color: tuple[int, int, int],
    skel_color: tuple[int, int, int],
    skeleton_center_scale: float = 1.0,
    skeleton_endpoint_anchor_hops: int = 0,
) -> Image.Image:
    s, tx, ty = _layout_transform(region, P, out_wh, pad)
    out = np.full((out_wh, out_wh, 3), 255, dtype=np.uint8)
    bnd = _binary_boundary(region)
    ys, xs = np.where(bnd)
    if xs.size > 0:
        xsd = np.clip(np.round(xs * s + tx).astype(np.int32), 0, out_wh - 1)
        ysd = np.clip(np.round(ys * s + ty).astype(np.int32), 0, out_wh - 1)
        out[ysd, xsd] = np.asarray(region_color, dtype=np.uint8)
    img = Image.fromarray(out, mode="RGB")
    dr = ImageDraw.Draw(img)
    Ps = P.copy()
    Ps[:, 0] = Ps[:, 0] * s + tx
    Ps[:, 1] = Ps[:, 1] * s + ty
    Ps = _scale_points_about_centroid(Ps, skeleton_center_scale, E, skeleton_endpoint_anchor_hops)
    for a, b in E:
        dr.line((float(Ps[a, 0]), float(Ps[a, 1]), float(Ps[b, 0]), float(Ps[b, 1])), fill=skel_color, width=2)
    for i in range(Ps.shape[0]):
        x, y = float(Ps[i, 0]), float(Ps[i, 1])
        dr.ellipse((x - 2, y - 2, x + 2, y + 2), fill=skel_color)
    return img


def _render_voronoi_dense(
    region: np.ndarray,
    P: np.ndarray,
    E: np.ndarray,
    out_wh: int,
    pad: int,
    chunk: int,
    backend: str = 'auto',
    region_color: tuple[int, int, int] = (229, 112, 138),
    skel_color: tuple[int, int, int] = (0, 0, 0),
    alpha_levels: list[float] | None = None,
) -> tuple:
    s, tx, ty = _layout_transform(region, P, out_wh, pad)
    yy, xx = np.mgrid[0:out_wh, 0:out_wh]
    src_x = np.round((xx.astype(np.float32) - tx) / max(s, 1e-8)).astype(np.int32)
    src_y = np.round((yy.astype(np.float32) - ty) / max(s, 1e-8)).astype(np.int32)
    inb = (src_x >= 0) & (src_x < region.shape[1]) & (src_y >= 0) & (src_y < region.shape[0])
    region_img = np.zeros((out_wh, out_wh), dtype=bool)
    region_img[inb] = region[src_y[inb], src_x[inb]]

    Ps = P.copy()
    Ps[:, 0] = Ps[:, 0] * s + tx
    Ps[:, 1] = Ps[:, 1] * s + ty

    owner_img = np.full((out_wh, out_wh), -1, dtype=np.int32)
    ys, xs = np.where(region_img)
    if xs.size > 0:
        qx = xs.astype(np.float32)
        qy = ys.astype(np.float32)
        pts = Ps.astype(np.float32)
        owner = _nearest_owner_indices(qx=qx, qy=qy, pts=pts, chunk=chunk, backend=backend)
        owner_img[ys, xs] = owner

    out = np.full((out_wh, out_wh, 3), 255, dtype=np.uint8)
    valid = owner_img >= 0
    alpha_map = _owner_alpha_map(owner_img, region_img, alpha_levels or [0.22, 0.36, 0.50, 0.64, 0.78, 0.90])
    for oid, alpha in alpha_map.items():
        cell = valid & (owner_img == int(oid))
        if np.any(cell):
            out[cell] = _blend_on_white(region_color, alpha)
    out[_binary_boundary(region_img)] = np.asarray(region_color, dtype=np.uint8)

    img2 = Image.fromarray(out, mode="RGB")
    dr = ImageDraw.Draw(img2)
    for a, b in E:
        dr.line((float(Ps[a, 0]), float(Ps[a, 1]), float(Ps[b, 0]), float(Ps[b, 1])), fill=skel_color, width=1)
    for i in range(Ps.shape[0]):
        x, y = float(Ps[i, 0]), float(Ps[i, 1])
        dr.ellipse((x - 1, y - 1, x + 1, y + 1), fill=skel_color)

    return img2, owner_img, region_img, Ps




def _render_voronoi_on_canvas_region(
    region_img: np.ndarray,
    Ps: np.ndarray,
    E: np.ndarray,
    chunk: int,
    backend: str = 'auto',
    region_color: tuple[int, int, int] = (229, 112, 138),
    skel_color: tuple[int, int, int] = (0, 0, 0),
    alpha_levels: list[float] | None = None,
) -> tuple:
    out_wh = int(region_img.shape[0])
    owner_img = np.full(region_img.shape, -1, dtype=np.int32)
    ys, xs = np.where(region_img)
    if xs.size > 0 and len(Ps) > 0:
        qx = xs.astype(np.float32)
        qy = ys.astype(np.float32)
        pts = np.asarray(Ps, dtype=np.float32)
        owner = np.empty((qx.shape[0],), dtype=np.int32)
        for i0 in range(0, qx.shape[0], chunk):
            i1 = min(qx.shape[0], i0 + chunk)
            dx = qx[i0:i1][:, None] - pts[None, :, 0]
            dy = qy[i0:i1][:, None] - pts[None, :, 1]
            d2 = dx * dx + dy * dy
            owner[i0:i1] = np.argmin(d2, axis=1).astype(np.int32)
        owner_img[ys, xs] = owner

    out = np.full((out_wh, out_wh, 3), 255, dtype=np.uint8)
    valid = owner_img >= 0
    alpha_map = _owner_alpha_map(owner_img, region_img, alpha_levels or [0.22, 0.36, 0.50, 0.64, 0.78, 0.90])
    for oid, alpha in alpha_map.items():
        cell = valid & (owner_img == int(oid))
        if np.any(cell):
            out[cell] = _blend_on_white(region_color, alpha)
    out[_binary_boundary(region_img)] = np.asarray(region_color, dtype=np.uint8)

    img = Image.fromarray(out, mode="RGB")
    dr = ImageDraw.Draw(img)
    for a, b in E:
        dr.line((float(Ps[a, 0]), float(Ps[a, 1]), float(Ps[b, 0]), float(Ps[b, 1])), fill=skel_color, width=1)
    for i in range(Ps.shape[0]):
        x, y = float(Ps[i, 0]), float(Ps[i, 1])
        dr.ellipse((x - 1, y - 1, x + 1, y + 1), fill=skel_color)
    return img, owner_img


def _circle_region_from_points(Ps: np.ndarray, out_wh: int, scale: float, pad_px: float) -> np.ndarray:
    m = np.zeros((out_wh, out_wh), dtype=bool)
    if len(Ps) == 0:
        return m
    c = np.mean(Ps, axis=0)
    r0 = float(np.max(np.sqrt(np.sum((Ps - c[None, :]) ** 2, axis=1))))
    r = max(1.0, float(r0) * float(scale) + float(pad_px))
    yy, xx = np.mgrid[0:out_wh, 0:out_wh]
    m = ((xx - float(c[0])) ** 2 + (yy - float(c[1])) ** 2) <= (r * r)
    return m

def _voronoi_boundary_mask(owner_img: np.ndarray, region_img: np.ndarray) -> np.ndarray:
    b = np.zeros_like(region_img, dtype=bool)
    a = owner_img[:, :-1]
    c = owner_img[:, 1:]
    ok = region_img[:, :-1] & region_img[:, 1:] & (a >= 0) & (c >= 0) & (a != c)
    b[:, :-1] |= ok
    b[:, 1:] |= ok
    a = owner_img[:-1, :]
    c = owner_img[1:, :]
    ok = region_img[:-1, :] & region_img[1:, :] & (a >= 0) & (c >= 0) & (a != c)
    b[:-1, :] |= ok
    b[1:, :] |= ok
    return b


def _skeleton_mask(Ps: np.ndarray, E: np.ndarray, out_wh: int, line_w: int = 1, node_r: int = 1) -> np.ndarray:
    im = Image.new("L", (out_wh, out_wh), 0)
    dr = ImageDraw.Draw(im)
    for a, b in E:
        dr.line((float(Ps[a, 0]), float(Ps[a, 1]), float(Ps[b, 0]), float(Ps[b, 1])), fill=255, width=int(line_w))
    for i in range(Ps.shape[0]):
        x, y = float(Ps[i, 0]), float(Ps[i, 1])
        r = int(node_r)
        dr.ellipse((x - r, y - r, x + r, y + r), fill=255)
    return np.asarray(im, dtype=np.uint8) > 0


def _connected_components_4(mask: np.ndarray) -> tuple:
    h, w = mask.shape
    lbl = np.full((h, w), -1, dtype=np.int32)
    cid = 0
    ys, xs = np.where(mask)
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if lbl[y0, x0] >= 0:
            continue
        qy = [y0]
        qx = [x0]
        lbl[y0, x0] = cid
        head = 0
        while head < len(qy):
            y = qy[head]
            x = qx[head]
            head += 1
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if ny < 0 or ny >= h or nx < 0 or nx >= w:
                    continue
                if (not mask[ny, nx]) or (lbl[ny, nx] >= 0):
                    continue
                lbl[ny, nx] = cid
                qy.append(ny)
                qx.append(nx)
        cid += 1
    return lbl, cid


def _connected_components_8(mask: np.ndarray) -> tuple:
    h, w = mask.shape
    lbl = np.full((h, w), -1, dtype=np.int32)
    cid = 0
    ys, xs = np.where(mask)
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if lbl[y0, x0] >= 0:
            continue
        qy = [y0]
        qx = [x0]
        lbl[y0, x0] = cid
        head = 0
        while head < len(qy):
            y = qy[head]
            x = qx[head]
            head += 1
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    ny, nx = y + dy, x + dx
                    if ny < 0 or ny >= h or nx < 0 or nx >= w:
                        continue
                    if (not mask[ny, nx]) or (lbl[ny, nx] >= 0):
                        continue
                    lbl[ny, nx] = cid
                    qy.append(ny)
                    qx.append(nx)
        cid += 1
    return lbl, cid


def _branchless_mainline_mask(
    mask: np.ndarray,
    boundary_mask: np.ndarray | None = None,
    boundary_radius: int = 2,
    clearance_reference_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    raw_source = np.asarray(mask, dtype=bool)
    source = skimage_skeletonize(raw_source) if skimage_skeletonize is not None else raw_source
    clearance_map = None
    if clearance_reference_mask is not None and ndi is not None:
        clearance_map = ndi.distance_transform_edt(~np.asarray(clearance_reference_mask, dtype=bool))
    if boundary_mask is None:
        boundary_near = np.zeros_like(source, dtype=bool)
    else:
        boundary_near = _dilate(np.asarray(boundary_mask, dtype=bool), max(0, int(boundary_radius)))
    labels, component_count = _connected_components_8(source)
    output = np.zeros_like(source, dtype=bool)
    component_reports = []

    def build_adjacency(coords: np.ndarray) -> list[list[int]]:
        lookup = {(int(y), int(x)): pos for pos, (y, x) in enumerate(coords.tolist())}
        adjacency = [[] for _ in range(len(coords))]
        for pos, (y, x) in enumerate(coords.tolist()):
            y = int(y)
            x = int(x)
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    nxt = lookup.get((y + dy, x + dx))
                    if nxt is None:
                        continue
                    if dy != 0 and dx != 0:
                        if (y, x + dx) in lookup or (y + dy, x) in lookup:
                            continue
                    adjacency[pos].append(int(nxt))
        return adjacency

    def shortest_paths(adjacency: list[list[int]], start: int) -> tuple[np.ndarray, np.ndarray]:
        distance = np.full((len(adjacency),), -1, dtype=np.int32)
        previous = np.full((len(adjacency),), -1, dtype=np.int32)
        queue = [int(start)]
        distance[int(start)] = 0
        head = 0
        while head < len(queue):
            cur = queue[head]
            head += 1
            for nxt in adjacency[cur]:
                if int(distance[nxt]) >= 0:
                    continue
                distance[nxt] = int(distance[cur]) + 1
                previous[nxt] = int(cur)
                queue.append(int(nxt))
        return distance, previous

    total_junctions_before = 0
    total_junctions_after = 0
    for component_id in range(int(component_count)):
        coords = np.argwhere(labels == component_id)
        if len(coords) == 0:
            continue
        adjacency = build_adjacency(coords)
        degrees = np.asarray([len(neighbors) for neighbors in adjacency], dtype=np.int32)
        endpoints = np.where(degrees <= 1)[0].tolist()
        boundary_nodes = [
            pos for pos, (y, x) in enumerate(coords.tolist())
            if bool(boundary_near[int(y), int(x)])
        ]
        terminals = sorted(set(endpoints + boundary_nodes))
        junctions_before = int(np.count_nonzero(degrees > 2))
        total_junctions_before += junctions_before

        if len(coords) <= 2:
            path = list(range(len(coords)))
        elif len(terminals) >= 2:
            candidates = []
            for start in terminals:
                distances, previous = shortest_paths(adjacency, int(start))
                for end in terminals:
                    distance = int(distances[int(end)])
                    if distance < 0 or int(start) == int(end):
                        continue
                    boundary_hits = int(start in boundary_nodes) + int(end in boundary_nodes)
                    candidate_path = []
                    candidate_cur = int(end)
                    while candidate_cur >= 0:
                        candidate_path.append(candidate_cur)
                        candidate_cur = int(previous[candidate_cur])
                    candidate_path.reverse()
                    candidate_coords = coords[np.asarray(candidate_path, dtype=np.int32)]
                    arc_length = float(_path_length_px([tuple(point) for point in candidate_coords.tolist()]))
                    chord_length = float(np.linalg.norm(candidate_coords[-1].astype(np.float64) - candidate_coords[0].astype(np.float64)))
                    straightness = chord_length / max(arc_length, 1e-6)
                    bend_q95 = 0.0
                    bend_peak = 0.0
                    if len(candidate_coords) >= 9 and ndi is not None:
                        smooth_coords = np.column_stack([
                            ndi.gaussian_filter1d(candidate_coords[:, 0].astype(np.float64), sigma=4.0, mode="nearest"),
                            ndi.gaussian_filter1d(candidate_coords[:, 1].astype(np.float64), sigma=4.0, mode="nearest"),
                        ])
                        tangent_window = min(8, max(2, len(candidate_coords) // 10))
                        before = smooth_coords[tangent_window:-tangent_window] - smooth_coords[:-2 * tangent_window]
                        after = smooth_coords[2 * tangent_window:] - smooth_coords[tangent_window:-tangent_window]
                        norms = np.linalg.norm(before, axis=1) * np.linalg.norm(after, axis=1)
                        valid_turns = norms > 1e-6
                        if np.any(valid_turns):
                            cosine = np.clip(
                                np.sum(before[valid_turns] * after[valid_turns], axis=1) / norms[valid_turns],
                                -1.0,
                                1.0,
                            )
                            bend_angles = np.arccos(cosine)
                            bend_q95 = float(np.quantile(bend_angles, 0.95))
                            bend_peak = float(np.max(bend_angles))
                    clearance_q20 = 0.0
                    if clearance_map is not None:
                        clearance_q20 = float(np.quantile(clearance_map[candidate_coords[:, 0], candidate_coords[:, 1]], 0.20))
                    candidates.append((int(distance), int(boundary_hits), float(straightness), float(bend_peak), float(bend_q95), float(clearance_q20), int(end), previous))
            max_distance = max(candidate[0] for candidate in candidates)
            boundary_distance_floor = int(np.floor(float(max_distance) * 0.90))
            boundary_candidates = [
                candidate for candidate in candidates
                if candidate[1] > 0 and candidate[0] >= boundary_distance_floor
            ]
            candidate_pool = boundary_candidates if boundary_candidates else candidates
            near_longest_floor = int(np.floor(float(max(candidate[0] for candidate in candidate_pool)) * 0.70))
            near_longest_candidates = [candidate for candidate in candidate_pool if candidate[0] >= near_longest_floor]
            min_bend_peak = min(candidate[3] for candidate in near_longest_candidates)
            smooth_candidates = [candidate for candidate in near_longest_candidates if candidate[3] <= min_bend_peak + 0.15]
            _, _, selected_straightness, selected_bend_peak, selected_bend_q95, selected_clearance_q20, best_end, best_previous = max(
                smooth_candidates,
                key=lambda candidate: (candidate[5], -candidate[3], -candidate[4], candidate[0], candidate[2], candidate[1]),
            )
            path = []
            cur = int(best_end)
            while cur >= 0:
                path.append(cur)
                cur = int(best_previous[cur])
            path.reverse()
        else:
            distances0, _ = shortest_paths(adjacency, 0)
            start = int(np.argmax(distances0))
            distances1, previous = shortest_paths(adjacency, start)
            end = int(np.argmax(distances1))
            path = []
            cur = end
            while cur >= 0:
                path.append(cur)
                cur = int(previous[cur])
            path.reverse()

        path_coords = coords[np.asarray(path, dtype=np.int32)]
        output[path_coords[:, 0], path_coords[:, 1]] = True
        path_adjacency = build_adjacency(path_coords)
        junctions_after = int(sum(1 for neighbors in path_adjacency if len(neighbors) > 2))
        boundary_path_pixels = int(sum(1 for y, x in path_coords.tolist() if bool(boundary_near[int(y), int(x)])))
        total_junctions_after += junctions_after
        component_reports.append({
            "component_id": int(component_id),
            "source_pixels": int(len(coords)),
            "path_pixels": int(len(path_coords)),
            "endpoint_count_before": int(len(endpoints)),
            "boundary_node_count_before": int(len(boundary_nodes)),
            "boundary_path_pixels_after": boundary_path_pixels,
            "junction_pixels_before": junctions_before,
            "junction_pixels_after": junctions_after,
            "selected_straightness": float(selected_straightness) if len(terminals) >= 2 and len(coords) > 2 else None,
            "selected_bend_peak": float(selected_bend_peak) if len(terminals) >= 2 and len(coords) > 2 else None,
            "selected_bend_q95": float(selected_bend_q95) if len(terminals) >= 2 and len(coords) > 2 else None,
            "selected_clearance_q20": float(selected_clearance_q20) if len(terminals) >= 2 and len(coords) > 2 else None,
        })

    return output, {
        "pass": bool(total_junctions_after == 0),
        "component_count": int(component_count),
        "raw_source_pixels": int(np.count_nonzero(raw_source)),
        "source_pixels": int(np.count_nonzero(source)),
        "path_pixels": int(np.count_nonzero(output)),
        "junction_pixels_before": int(total_junctions_before),
        "junction_pixels_after": int(total_junctions_after),
        "components": component_reports,
    }


def _path_turn_sum(path: list[tuple[int, int]]) -> float:
    if len(path) <= 2:
        return 0.0
    total = 0.0
    prev_ang = None
    for (y0, x0), (y1, x1) in zip(path[:-1], path[1:]):
        ang = float(np.arctan2(float(y1 - y0), float(x1 - x0)))
        if prev_ang is not None:
            delta = ang - prev_ang
            while delta <= -np.pi:
                delta += 2.0 * np.pi
            while delta > np.pi:
                delta -= 2.0 * np.pi
            total += abs(delta)
        prev_ang = ang
    return total


def _truncate_path_on_sharp_turn(path: list[tuple[int, int]], max_turn_deg: float = 55.0) -> list[tuple[int, int]]:
    if len(path) <= 2:
        return path
    max_turn = float(max_turn_deg) * np.pi / 180.0
    prev_ang = None
    for i, ((y0, x0), (y1, x1)) in enumerate(zip(path[:-1], path[1:]), start=1):
        ang = float(np.arctan2(float(y1 - y0), float(x1 - x0)))
        if prev_ang is not None:
            delta = ang - prev_ang
            while delta <= -np.pi:
                delta += 2.0 * np.pi
            while delta > np.pi:
                delta -= 2.0 * np.pi
            if abs(delta) >= max_turn:
                return path[:i]
        prev_ang = ang
    return path


def _truncate_path_on_sharp_turn_with_info(path: list[tuple[int, int]], max_turn_deg: float = 55.0) -> tuple[list[tuple[int, int]], dict]:
    info = {
        "truncated": False,
        "turn_deg": 0.0,
        "turn_index": -1,
        "orig_len": int(len(path)),
        "new_len": int(len(path)),
    }
    if len(path) <= 2:
        return path, info
    max_turn = float(max_turn_deg) * np.pi / 180.0
    prev_ang = None
    for i, ((y0, x0), (y1, x1)) in enumerate(zip(path[:-1], path[1:]), start=1):
        ang = float(np.arctan2(float(y1 - y0), float(x1 - x0)))
        if prev_ang is not None:
            delta = ang - prev_ang
            while delta <= -np.pi:
                delta += 2.0 * np.pi
            while delta > np.pi:
                delta -= 2.0 * np.pi
            if abs(delta) >= max_turn:
                out = path[:i]
                info["truncated"] = True
                info["turn_deg"] = float(abs(delta) * 180.0 / np.pi)
                info["turn_index"] = int(i)
                info["new_len"] = int(len(out))
                return out, info
        prev_ang = ang
    return path, info


def _greedy_directional_path(
    cm: np.ndarray,
    anchor_points: list[tuple[int, int]] | None = None,
    max_turn_deg: float = 55.0,
) -> tuple[list[tuple[int, int]], dict]:
    pts = [(int(y), int(x)) for y, x in zip(*np.where(cm))]
    if len(pts) == 0:
        return [], {"reason": "empty", "start": None, "turn_deg": 0.0, "steps": 0}
    pt_set = set(pts)
    deg = {p: len(_neighbor_list_8(cm, p[0], p[1])) for p in pts}
    terminals = [p for p in pts if deg[p] == 1]
    anchors = []
    if anchor_points is not None:
        for p in anchor_points:
            q = (int(p[0]), int(p[1]))
            if q in pt_set and q not in anchors:
                anchors.append(q)
    starts = [p for p in anchors if deg.get(p, 0) <= 2]
    if len(starts) == 0:
        starts = [p for p in terminals if p in anchors] if len(anchors) > 0 else terminals
    if len(starts) == 0:
        starts = anchors if len(anchors) > 0 else [pts[0]]

    max_turn = float(max_turn_deg) * np.pi / 180.0
    best_path = []
    best_info = {"reason": "none", "start": None, "turn_deg": 0.0, "steps": 0}

    for start in starts:
        nbs0 = _neighbor_list_8(cm, start[0], start[1])
        if len(nbs0) == 0:
            cand_paths = [[start]]
        else:
            cand_paths = []
            for first in nbs0:
                path = [start, first]
                prev = start
                cur = first
                prev_ang = float(np.arctan2(float(cur[0] - prev[0]), float(cur[1] - prev[1])))
                stop_reason = "terminal"
                stop_turn_deg = 0.0
                while True:
                    nbs = [p for p in _neighbor_list_8(cm, cur[0], cur[1]) if p != prev and p not in path]
                    if len(nbs) == 0:
                        stop_reason = "terminal"
                        break
                    cand = []
                    for nb in nbs:
                        ang = float(np.arctan2(float(nb[0] - cur[0]), float(nb[1] - cur[1])))
                        delta = ang - prev_ang
                        while delta <= -np.pi:
                            delta += 2.0 * np.pi
                        while delta > np.pi:
                            delta -= 2.0 * np.pi
                        cand.append((abs(delta), nb, ang))
                    cand.sort(key=lambda x: x[0])
                    best_delta, best_nb, best_ang = cand[0]
                    if best_delta >= max_turn:
                        stop_reason = "sharp_turn"
                        stop_turn_deg = float(best_delta * 180.0 / np.pi)
                        break
                    path.append(best_nb)
                    prev, cur = cur, best_nb
                    prev_ang = best_ang
                    if deg.get(cur, 0) == 1:
                        stop_reason = "terminal"
                        break
                info = {
                    "reason": stop_reason,
                    "start": start,
                    "turn_deg": stop_turn_deg,
                    "steps": len(path),
                }
                cand_paths.append((path, info))
        for item in cand_paths:
            if isinstance(item, list):
                path = item
                info = {"reason": "isolated", "start": start, "turn_deg": 0.0, "steps": len(path)}
            else:
                path, info = item
            if len(path) > len(best_path):
                best_path = path
                best_info = info
    return best_path, best_info


def _region_center_distance(region_mask: np.ndarray | None, shape: tuple[int, int]) -> np.ndarray:
    if region_mask is not None:
        region_bool = np.asarray(region_mask, dtype=bool)
        if ndi is not None:
            return ndi.distance_transform_edt(region_bool)
        else:
            return region_bool.astype(np.float32)
    return np.zeros(shape, dtype=np.float32)


def _best_component_path(
    cm: np.ndarray,
    center_dist: np.ndarray,
    prefer_straight: bool = False,
    anchor_points: list[tuple[int, int]] | None = None,
) -> tuple[list[tuple[int, int]], dict]:
    pts = [(int(y), int(x)) for y, x in zip(*np.where(cm))]
    if len(pts) == 0:
        return [], {"score": None, "fallback_score": None, "start": None, "end": None, "used_anchors": bool(anchor_points)}
    segs = _branchless_segments(cm)
    candidate_pts = []
    max_seg_len = 0.0
    for seg in segs:
        path = seg.get("path", [])
        if len(path) == 0:
            continue
        max_seg_len = max(max_seg_len, float(seg.get("length", _path_length_px(path))))
        p0 = (int(path[0][0]), int(path[0][1]))
        p1 = (int(path[-1][0]), int(path[-1][1]))
        if p0 not in candidate_pts:
            candidate_pts.append(p0)
        if p1 not in candidate_pts:
            candidate_pts.append(p1)
    if len(candidate_pts) < 2:
        return pts, {"score": None, "fallback_score": None, "start": None, "end": None, "used_anchors": bool(anchor_points)}
    if anchor_points is not None:
        anchor_set = { (int(p[0]), int(p[1])) for p in anchor_points }
        start_pts = [p for p in candidate_pts if p in anchor_set]
        if len(start_pts) == 0:
            start_pts = candidate_pts
    else:
        start_pts = candidate_pts
    ys, xs = np.where(cm)
    bbox_h = int(np.max(ys) - np.min(ys) + 1)
    bbox_w = int(np.max(xs) - np.min(xs) + 1)
    min_len_px = max(4.0, 0.35 * float(max(bbox_h, bbox_w)), 0.8 * max_seg_len)
    adj = {p: _neighbor_list_8(cm, p[0], p[1]) for p in pts}
    max_center = float(np.max(center_dist[cm])) if np.any(cm) else 0.0
    best_path = []
    best_score = None
    best_start = None
    best_end = None
    fallback_path = []
    fallback_score = None
    fallback_start = None
    fallback_end = None

    for start in start_pts:
        dist = {start: 0.0}
        parent = {start: None}
        heap = [(0.0, start)]
        while heap:
            cur_cost, cur = heapq.heappop(heap)
            if cur_cost != dist.get(cur, None):
                continue
            cy, cx = cur
            for nb in adj[cur]:
                ny, nx = nb
                step_len = float(np.hypot(float(ny - cy), float(nx - cx)))
                edge_center = 0.5 * (float(center_dist[cy, cx]) + float(center_dist[ny, nx]))
                center_penalty = max(0.0, max_center - edge_center)
                new_cost = cur_cost + step_len + 0.35 * center_penalty
                if new_cost < dist.get(nb, float("inf")):
                    dist[nb] = new_cost
                    parent[nb] = cur
                    heapq.heappush(heap, (new_cost, nb))

        for end in candidate_pts:
            if end == start or end not in dist:
                continue
            path = []
            cur = end
            while cur is not None:
                path.append(cur)
                cur = parent.get(cur)
            path.reverse()
            if len(path) <= 1:
                continue
            plen = _path_length_px(path)
            chord = float(np.hypot(float(end[0] - start[0]), float(end[1] - start[1])))
            straightness = chord / max(plen, 1e-6)
            verticality = abs(float(end[0] - start[0])) / max(1.0, abs(float(end[0] - start[0])) + abs(float(end[1] - start[1])))
            center_vals = [float(center_dist[y, x]) for y, x in path]
            mean_center = float(np.mean(center_vals)) if len(center_vals) > 0 else 0.0
            max_path_center = float(np.max(center_vals)) if len(center_vals) > 0 else 0.0
            turn_sum = _path_turn_sum(path)
            score = (
                7.0 * mean_center +
                2.0 * max_path_center +
                0.04 * min(plen, 120.0)
            )
            if prefer_straight:
                score += (
                    4.0 * straightness +
                    5.0 * verticality * straightness -
                    1.25 * turn_sum
                )
            if fallback_score is None or score > fallback_score:
                fallback_score = score
                fallback_path = path
                fallback_start = start
                fallback_end = end
            if plen < float(min_len_px):
                continue
            if best_score is None or score > best_score:
                best_score = score
                best_path = path
                best_start = start
                best_end = end
    use_best = len(best_path) > 0
    chosen = best_path if use_best else fallback_path
    return chosen, {
        "score": float(best_score) if best_score is not None else None,
        "fallback_score": float(fallback_score) if fallback_score is not None else None,
        "start": best_start if use_best else fallback_start,
        "end": best_end if use_best else fallback_end,
        "used_anchors": bool(anchor_points),
    }


def _component_mainline_mask(
    comp_mask: np.ndarray,
    region_mask: np.ndarray | None = None,
    prefer_straight: bool = False,
    debug_log: list[str] | None = None,
) -> np.ndarray:
    out = np.zeros_like(comp_mask, dtype=bool)
    lbl, ncomp = _connected_components_4(comp_mask)
    center_dist = _region_center_distance(region_mask, comp_mask.shape)

    for cid in range(ncomp):
        cm = (lbl == cid)
        ys, xs = np.where(cm)
        if xs.size == 0:
            continue
        if xs.size <= 2:
            out[ys, xs] = True
            continue

        best_path, best_info = _best_component_path(cm, center_dist=center_dist, prefer_straight=prefer_straight)
        if prefer_straight:
            best_path, trunc_info = _truncate_path_on_sharp_turn_with_info(best_path)
        else:
            trunc_info = {"truncated": False, "turn_deg": 0.0, "turn_index": -1, "orig_len": len(best_path), "new_len": len(best_path)}
        if debug_log is not None:
            debug_log.append(
                f"stage7 component={cid} pixels={int(xs.size)} score={best_info.get('score')} "
                f"fallback_score={best_info.get('fallback_score')} start={best_info.get('start')} end={best_info.get('end')} "
                f"prefer_straight={int(prefer_straight)} truncated={int(bool(trunc_info.get('truncated')))} "
                f"turn_deg={float(trunc_info.get('turn_deg', 0.0)):.1f} path_len={int(trunc_info.get('new_len', len(best_path)))}"
            )
        if len(best_path) == 0:
            continue
        for y, x in best_path:
            out[y, x] = True

    return out




def _neighbor_list_8(mask: np.ndarray, y: int, x: int) -> list:
    h, w = mask.shape
    out = []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and mask[ny, nx]:
                out.append((ny, nx))
    return out


def _path_length_px(path: list) -> float:
    if len(path) <= 1:
        return float(len(path))
    total = 0.0
    for (y0, x0), (y1, x1) in zip(path[:-1], path[1:]):
        total += float(np.hypot(float(y1 - y0), float(x1 - x0)))
    return total


def _branchless_segments(comp_mask: np.ndarray) -> list:
    pts = list(zip(*np.where(comp_mask)))
    if len(pts) == 0:
        return []

    deg = {p: len(_neighbor_list_8(comp_mask, p[0], p[1])) for p in pts}
    critical = {p for p, d in deg.items() if d != 2}
    visited_edges = set()
    segments = []

    def _edge_key(a, b):
        return (a, b) if a <= b else (b, a)

    def _trace(start, nxt):
        path = [start, nxt]
        prev = start
        cur = nxt
        visited_edges.add(_edge_key(start, nxt))
        while True:
            if cur in critical:
                break
            nbs = [p for p in _neighbor_list_8(comp_mask, cur[0], cur[1]) if p != prev]
            if len(nbs) != 1:
                break
            nxt2 = nbs[0]
            ek = _edge_key(cur, nxt2)
            if ek in visited_edges:
                break
            path.append(nxt2)
            visited_edges.add(ek)
            prev, cur = cur, nxt2
        return path

    for start in sorted(critical):
        for nxt in _neighbor_list_8(comp_mask, start[0], start[1]):
            ek = _edge_key(start, nxt)
            if ek in visited_edges:
                continue
            path = _trace(start, nxt)
            seg_mask = np.zeros_like(comp_mask, dtype=bool)
            for y, x in path:
                seg_mask[y, x] = True
            segments.append({"mask": seg_mask, "path": path, "length": _path_length_px(path)})

    remaining = []
    for p in pts:
        for nb in _neighbor_list_8(comp_mask, p[0], p[1]):
            ek = _edge_key(p, nb)
            if ek not in visited_edges:
                remaining.append(ek)

    while remaining:
        a, b = remaining.pop()
        if a == b or a not in deg or b not in deg:
            continue
        ek0 = _edge_key(a, b)
        if ek0 in visited_edges:
            continue
        path = [a, b]
        visited_edges.add(ek0)
        prev = a
        cur = b
        while True:
            nbs = [p for p in _neighbor_list_8(comp_mask, cur[0], cur[1]) if p != prev]
            if len(nbs) != 1:
                break
            nxt = nbs[0]
            ek = _edge_key(cur, nxt)
            if ek in visited_edges:
                break
            path.append(nxt)
            visited_edges.add(ek)
            prev, cur = cur, nxt
            if cur == a:
                break
        seg_mask = np.zeros_like(comp_mask, dtype=bool)
        for y, x in path:
            seg_mask[y, x] = True
        segments.append({"mask": seg_mask, "path": path, "length": _path_length_px(path)})
        remaining = [ek for ek in remaining if ek not in visited_edges]

    return segments


def _point_near_mask(mask: np.ndarray, pt: tuple, r: int = 1) -> bool:
    y, x = int(pt[0]), int(pt[1])
    h, w = mask.shape
    y0 = max(0, y - int(r))
    y1 = min(h, y + int(r) + 1)
    x0 = max(0, x - int(r))
    x1 = min(w, x + int(r) + 1)
    return bool(np.any(mask[y0:y1, x0:x1]))


def _segment_boundary_end_count(seg: dict, region_boundary: np.ndarray) -> int:
    path = seg.get("path", [])
    if len(path) == 0:
        return 0
    if len(path) == 1:
        return int(_point_near_mask(region_boundary, path[0], r=1))
    c0 = int(_point_near_mask(region_boundary, path[0], r=1))
    c1 = int(_point_near_mask(region_boundary, path[-1], r=1))
    return c0 + c1



def _segment_boundary_anchor_points(seg: dict, region_boundary: np.ndarray) -> list:
    path = seg.get("path", [])
    out = []
    if len(path) == 0:
        return out
    if _point_near_mask(region_boundary, path[0], r=1):
        out.append((int(path[0][0]), int(path[0][1])))
    if len(path) > 1 and _point_near_mask(region_boundary, path[-1], r=1):
        p = (int(path[-1][0]), int(path[-1][1]))
        if p not in out:
            out.append(p)
    return out


def _longest_path_mask(comp_mask: np.ndarray, anchor_points: list | None = None) -> np.ndarray:
    pts = list(zip(*np.where(comp_mask)))
    out = np.zeros_like(comp_mask, dtype=bool)
    if len(pts) == 0:
        return out

    pts = [(int(y), int(x)) for y, x in pts]
    pt_set = set(pts)
    adj = {p: _neighbor_list_8(comp_mask, p[0], p[1]) for p in pts}
    deg = {p: len(adj[p]) for p in pts}
    terminals = [p for p in pts if deg[p] == 1]

    anchors = []
    if anchor_points is not None:
        for p in anchor_points:
            q = (int(p[0]), int(p[1]))
            if q in pt_set and q not in anchors:
                anchors.append(q)

    starts = anchors if len(anchors) > 0 else (terminals if len(terminals) > 0 else [pts[0]])
    ends = pts

    best_path = []
    best_len = -1.0
    best_pix = -1

    for start in starts:
        q = [start]
        head = 0
        parent = {start: None}
        dist = {start: 0.0}
        while head < len(q):
            cur = q[head]
            head += 1
            cy, cx = cur
            for nb in adj[cur]:
                if nb in dist:
                    continue
                ny, nx = nb
                dist[nb] = dist[cur] + float(np.hypot(float(ny - cy), float(nx - cx)))
                parent[nb] = cur
                q.append(nb)

        for end in ends:
            if end not in dist:
                continue
            cur = end
            path_pts = []
            while cur is not None:
                path_pts.append(cur)
                cur = parent[cur]
            path_pts.reverse()
            plen = float(dist[end])
            ppix = len(path_pts)
            if plen > best_len or (plen == best_len and ppix > best_pix):
                best_len = plen
                best_pix = ppix
                best_path = path_pts

    for y, x in best_path:
        out[y, x] = True
    return out



def _extract_region_line_segments(sel_mask: np.ndarray, pair_masks: dict) -> list:
    segs = []
    for key, pm in pair_masks.items():
        inter = np.asarray(sel_mask, dtype=bool) & np.asarray(pm, dtype=bool)
        lbl, ncomp = _connected_components_4(inter)
        for cid in range(ncomp):
            cm = (lbl == cid)
            if not np.any(cm):
                continue
            segs.append({"mask": cm, "pair_key": key})
    return segs


def _endpoint_owner_ids(owner_img: np.ndarray, region_img: np.ndarray, endpoint_mask: np.ndarray) -> list[int]:
    endpoint_mask = np.asarray(endpoint_mask, dtype=bool)
    valid = endpoint_mask & np.asarray(region_img, dtype=bool) & (np.asarray(owner_img, dtype=np.int32) >= 0)
    if not np.any(valid):
        return []
    return sorted(int(v) for v in np.unique(np.asarray(owner_img, dtype=np.int32)[valid]))


def _extract_endpoint_region_line_segments(pair_masks: dict, endpoint_owner_ids: list[int]) -> list:
    segs = []
    endpoint_owner_set = set(int(v) for v in endpoint_owner_ids)
    if len(endpoint_owner_set) == 0:
        return segs
    for key, pm in pair_masks.items():
        if int(key[0]) not in endpoint_owner_set and int(key[1]) not in endpoint_owner_set:
            continue
        inter = np.asarray(pm, dtype=bool)
        lbl, ncomp = _connected_components_4(inter)
        for cid in range(ncomp):
            cm = (lbl == cid)
            if not np.any(cm):
                continue
            segs.append({"mask": cm, "pair_key": key})
    return segs


def _segment_list_union_mask(segs: list, shape: tuple) -> np.ndarray:
    out = np.zeros(shape, dtype=bool)
    for info in segs:
        out |= np.asarray(info["mask"], dtype=bool)
    return out


def _pair_topology_source_masks(pair_masks: dict, cycle_node_mask: np.ndarray, shape: tuple) -> tuple[np.ndarray, np.ndarray]:
    cycle_mask = np.zeros(shape, dtype=bool)
    open_mask = np.zeros(shape, dtype=bool)
    cyc = np.asarray(cycle_node_mask, dtype=bool).reshape(-1)
    for key, pm in pair_masks.items():
        a = int(key[0]); b = int(key[1])
        is_cycle_pair = (
            0 <= a < len(cyc) and 0 <= b < len(cyc) and bool(cyc[a]) and bool(cyc[b])
        )
        if is_cycle_pair:
            cycle_mask |= np.asarray(pm, dtype=bool)
        else:
            open_mask |= np.asarray(pm, dtype=bool)
    return cycle_mask, open_mask


def _component_pair_topology_scores(cm: np.ndarray, pair_masks: dict, cycle_node_mask: np.ndarray) -> tuple[float, float]:
    cycle_score = 0.0
    open_score = 0.0
    cyc = np.asarray(cycle_node_mask, dtype=bool).reshape(-1)
    for key, pm in pair_masks.items():
        inter = np.asarray(cm, dtype=bool) & np.asarray(pm, dtype=bool)
        w = float(np.count_nonzero(inter))
        if w <= 0.0:
            continue
        a = int(key[0]); b = int(key[1])
        is_cycle_pair = (
            0 <= a < len(cyc) and 0 <= b < len(cyc) and bool(cyc[a]) and bool(cyc[b])
        )
        if is_cycle_pair:
            cycle_score += w
        else:
            open_score += w
    return cycle_score, open_score


def _region_segment_hits_any(seg_mask: np.ndarray, ref_segs: list) -> bool:
    seg_mask = np.asarray(seg_mask, dtype=bool)
    for info in ref_segs:
        if np.any(seg_mask & np.asarray(info["mask"], dtype=bool)):
            return True
    return False


def _filter_branchless_segments_by_region_count(
    sel_mask: np.ndarray,
    pair_masks: dict,
    cycle_node_mask: np.ndarray | None = None,
    min_region_segments_to_keep: int = 3,
    endpoint_region_segs: list | None = None,
    debug_log: list[str] | None = None,
) -> tuple:
    keep = np.zeros_like(sel_mask, dtype=bool)
    branchless = _branchless_segments(sel_mask)
    debug = []
    endpoint_region_segs = endpoint_region_segs or []
    for idx, seg in enumerate(branchless):
        region_segs = _extract_region_line_segments(seg["mask"], pair_masks)
        count = len(region_segs)
        cycle_score = 0.0
        open_score = 0.0
        is_cycle_source = False
        if cycle_node_mask is not None:
            cycle_score, open_score = _component_pair_topology_scores(
                np.asarray(seg["mask"], dtype=bool),
                pair_masks,
                cycle_node_mask,
            )
            is_cycle_source = cycle_score > open_score
        endpoint_hit_count = 0
        if len(endpoint_region_segs) > 0:
            endpoint_hit_count = sum(
                1 for rseg in region_segs
                if _region_segment_hits_any(rseg["mask"], endpoint_region_segs)
            )
        endpoint_hit_masks = []
        if len(endpoint_region_segs) > 0:
            for rseg in region_segs:
                if _region_segment_hits_any(rseg["mask"], endpoint_region_segs):
                    endpoint_hit_masks.append(np.asarray(rseg["mask"], dtype=bool))
        endpoint_filter_ok = is_cycle_source or (len(endpoint_region_segs) == 0) or (endpoint_hit_count > 0)
        debug.append({
            "mask": seg["mask"],
            "region_segment_count": int(count),
            "endpoint_region_segment_count": int(endpoint_hit_count),
            "endpoint_region_filter_ok": bool(endpoint_filter_ok),
            "is_cycle_source": bool(is_cycle_source),
            "cycle_score": float(cycle_score),
            "open_score": float(open_score),
            "endpoint_hit_region_masks": endpoint_hit_masks,
            "branchless_index": int(idx),
        })
        if debug_log is not None:
            debug_log.append(
                f"stage9_filter branchless={idx} regions={int(count)} endpoint_hits={int(endpoint_hit_count)} "
                f"is_cycle={int(is_cycle_source)} cycle_score={float(cycle_score):.1f} open_score={float(open_score):.1f} "
                f"endpoint_ok={int(endpoint_filter_ok)} kept={int(count >= int(min_region_segments_to_keep) and endpoint_filter_ok)}"
            )
        if count >= int(min_region_segments_to_keep) and endpoint_filter_ok:
            keep |= seg["mask"]
    return keep, branchless, debug


def _ensure_hole_branchless_segments(
    keep_mask: np.ndarray,
    branchless: list,
    skeleton_mask: np.ndarray,
) -> np.ndarray:
    out = np.asarray(keep_mask, dtype=bool).copy()
    hole_masks = [np.asarray(hm, dtype=bool) for hm in _closed_skeleton_hole_components(np.asarray(skeleton_mask, dtype=bool))]
    if len(hole_masks) == 0 or len(branchless) == 0:
        return out
    for hm in hole_masks:
        hole_probe = _dilate(np.asarray(hm, dtype=bool), 1)
        if np.any(out & hole_probe):
            continue
        best_seg = None
        best_score = (-1, -1.0)
        for seg in branchless:
            seg_mask = np.asarray(seg["mask"], dtype=bool)
            overlap = int(np.sum(seg_mask & hole_probe))
            if overlap <= 0:
                continue
            score = (overlap, float(seg.get("length", 0.0)))
            if score > best_score:
                best_score = score
                best_seg = seg
        if best_seg is not None:
            out |= np.asarray(best_seg["mask"], dtype=bool)
    return out


def _find_nearby_white_label_pos(seg_mask: np.ndarray, white_mask: np.ndarray) -> tuple:
    ys, xs = np.where(seg_mask)
    if xs.size == 0:
        return 4, 4
    cy = int(round(float(np.mean(ys))))
    cx = int(round(float(np.mean(xs))))
    h, w = seg_mask.shape
    for r in range(6, max(h, w), 4):
        y0 = max(0, cy - r)
        y1 = min(h, cy + r + 1)
        x0 = max(0, cx - r)
        x1 = min(w, cx + r + 1)
        yy, xx = np.where(white_mask[y0:y1, x0:x1])
        if xx.size > 0:
            yy = yy + y0
            xx = xx + x0
            d2 = (yy - cy) * (yy - cy) + (xx - cx) * (xx - cx)
            k = int(np.argmin(d2))
            return int(xx[k]), int(yy[k])
    return int(np.clip(cx + 6, 0, w - 1)), int(np.clip(cy - 6, 0, h - 1))


def _render_region_segment_count_debug(
    base_mask: np.ndarray,
    region_segs: list,
    branchless_debug: list,
    filtered_mask: np.ndarray,
    skeleton_mask: np.ndarray | None = None,
    skel_color: tuple[int, int, int] = (0, 0, 0),
) -> Image.Image:
    img = _render_segment_debug(base_mask, region_segs, skeleton_mask=skeleton_mask, skel_color=skel_color)
    out = np.asarray(img, dtype=np.uint8).copy()
    img = Image.fromarray(out, mode="RGB")
    dr = ImageDraw.Draw(img)
    white_mask = ~np.asarray(base_mask, dtype=bool)
    if skeleton_mask is not None:
        white_mask &= (~np.asarray(skeleton_mask, dtype=bool))
    for info in branchless_debug:
        seg_mask = np.asarray(info["mask"], dtype=bool) & np.asarray(filtered_mask, dtype=bool)
        if not np.any(seg_mask):
            continue
        x, y = _find_nearby_white_label_pos(seg_mask, white_mask)
        label = str(int(info.get("region_segment_count", 0)))
        dr.text((x, y), label, fill=(0, 0, 0))
    return img


def _render_endpoint_hit_count_debug(
    base_img: Image.Image,
    branchless_debug: list,
    skeleton_mask: np.ndarray | None = None,
    skel_color: tuple[int, int, int] = (0, 0, 0),
) -> Image.Image:
    out = np.asarray(base_img.convert("RGB"), dtype=np.uint8).copy()
    if skeleton_mask is not None:
        out[np.asarray(skeleton_mask, dtype=bool)] = np.asarray(skel_color, dtype=np.uint8)
    img = Image.fromarray(out, mode="RGB")
    dr = ImageDraw.Draw(img)
    white_mask = np.all(out >= 245, axis=2)
    if skeleton_mask is not None:
        white_mask &= (~np.asarray(skeleton_mask, dtype=bool))
    for info in branchless_debug:
        seg_mask = np.asarray(info["mask"], dtype=bool)
        if not np.any(seg_mask):
            continue
        x, y = _find_nearby_white_label_pos(seg_mask, white_mask)
        label = str(int(info.get("endpoint_region_segment_count", 0)))
        dr.text((x, y), label, fill=(0, 0, 0))
    return img


def _render_endpoint_hit_segments_debug(
    base_mask: np.ndarray,
    branchless_debug: list,
    skeleton_mask: np.ndarray | None = None,
    skel_color: tuple[int, int, int] = (0, 0, 0),
) -> Image.Image:
    h, w = base_mask.shape
    out = np.full((h, w, 3), 255, dtype=np.uint8)
    out[np.asarray(base_mask, dtype=bool)] = np.array([210, 210, 210], dtype=np.uint8)
    palette = _make_palette(max(1, len(branchless_debug)))
    for idx, info in enumerate(branchless_debug):
        hit_masks = info.get("endpoint_hit_region_masks", [])
        if len(hit_masks) == 0:
            continue
        color = palette[idx % len(palette)]
        for hm in hit_masks:
            out[np.asarray(hm, dtype=bool)] = color
    if skeleton_mask is not None:
        out[np.asarray(skeleton_mask, dtype=bool)] = np.asarray(skel_color, dtype=np.uint8)
    img = Image.fromarray(out, mode="RGB")
    dr = ImageDraw.Draw(img)
    white_mask = ~np.asarray(base_mask, dtype=bool)
    if skeleton_mask is not None:
        white_mask &= (~np.asarray(skeleton_mask, dtype=bool))
    for idx, info in enumerate(branchless_debug):
        hit_masks = info.get("endpoint_hit_region_masks", [])
        if len(hit_masks) == 0:
            continue
        hit_union = np.zeros((h, w), dtype=bool)
        for hm in hit_masks:
            hit_union |= np.asarray(hm, dtype=bool)
        x, y = _find_nearby_white_label_pos(np.asarray(info["mask"], dtype=bool), white_mask)
        dr.text((x, y), str(int(info.get("branchless_index", idx))), fill=(0, 0, 0))
    return img



def _render_segment_debug(
    base_mask: np.ndarray,
    segs: list,
    skeleton_mask: np.ndarray | None = None,
    skel_color: tuple[int, int, int] = (0, 0, 0),
) -> Image.Image:
    h, w = base_mask.shape
    out = np.full((h, w, 3), 255, dtype=np.uint8)
    out[base_mask] = np.array([210, 210, 210], dtype=np.uint8)
    palette = _make_palette(max(1, len(segs)))
    for idx, seg in enumerate(segs):
        color = palette[idx % len(palette)]
        out[seg["mask"]] = color
    if skeleton_mask is not None:
        out[np.asarray(skeleton_mask, dtype=bool)] = np.asarray(skel_color, dtype=np.uint8)
    return Image.fromarray(out, mode="RGB")


def _hex_rgb(rgb: tuple[int, int, int]) -> str:
    return '#%02x%02x%02x' % (int(rgb[0]), int(rgb[1]), int(rgb[2]))


def _parse_rgb(spec: str) -> tuple[int, int, int]:
    t = str(spec).strip().lower().replace('#', '')
    named = {
        'red': (220, 20, 60),
        'green': (0, 180, 80),
        'blue': (30, 144, 255),
        'yellow': (255, 200, 40),
        'orange': (255, 140, 0),
        'purple': (148, 0, 211),
        'gray': (150, 150, 150),
        'grey': (150, 150, 150),
        'white': (245, 245, 245),
        'black': (20, 20, 20),
    }
    if t in named:
        return named[t]
    if ',' in t:
        ps = [x.strip() for x in t.split(',')]
        if len(ps) == 3:
            vals = [int(float(x)) for x in ps]
            return (max(0, min(255, vals[0])), max(0, min(255, vals[1])), max(0, min(255, vals[2])))
    if len(t) == 3 and all(ch in '0123456789abcdef' for ch in t):
        t = ''.join([ch * 2 for ch in t])
    if len(t) == 6 and all(ch in '0123456789abcdef' for ch in t):
        return (int(t[0:2], 16), int(t[2:4], 16), int(t[4:6], 16))
    raise ValueError(f'invalid color: {spec!r}')


def _mask_to_svg_path_list(mask: np.ndarray) -> list[str]:
    m = (np.asarray(mask, dtype=bool).astype(np.uint8) * 255)
    if m.size == 0 or np.max(m) == 0:
        return []
    try:
        import cv2
        contours, _hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        out = []
        for cnt in contours:
            pts = np.asarray(cnt, dtype=np.float32).reshape(-1, 2)
            if pts.shape[0] < 3:
                continue
            cmd = [f'M {pts[0,0]:.3f} {pts[0,1]:.3f}']
            for p in pts[1:]:
                cmd.append(f'L {p[0]:.3f} {p[1]:.3f}')
            cmd.append('Z')
            out.append(' '.join(cmd))
        return out
    except Exception:
        try:
            from skimage.measure import find_contours
            contours = find_contours(m.astype(np.float32), 0.5)
            out = []
            for cnt in contours:
                if cnt.shape[0] < 3:
                    continue
                cmd = [f'M {cnt[0,1]:.3f} {cnt[0,0]:.3f}']
                for p in cnt[1:]:
                    cmd.append(f'L {p[1]:.3f} {p[0]:.3f}')
                cmd.append('Z')
                out.append(' '.join(cmd))
            return out
        except Exception:
            return []


def _polyline_path_d_from_yx(path_yx: list[tuple[int, int]]) -> str:
    if not path_yx:
        return ''
    cmd = [f'M {float(path_yx[0][1]):.3f} {float(path_yx[0][0]):.3f}']
    for y, x in path_yx[1:]:
        cmd.append(f'L {float(x):.3f} {float(y):.3f}')
    return ' '.join(cmd)


def _render_9c_svg(
    out_svg: Path,
    *,
    canvas_wh: int,
    owner_img: np.ndarray,
    region_img: np.ndarray,
    Ps_canvas: np.ndarray,
    E: np.ndarray,
    keep9: np.ndarray,
    letter_skel_color: tuple[int, int, int],
    letter_skel_width: float,
    voronoi_region_color: tuple[int, int, int],
    voronoi_alpha_min: float,
    voronoi_alpha_max: float,
    keep9_color: tuple[int, int, int],
    keep9_width: float,
) -> None:
    valid = (np.asarray(owner_img, dtype=np.int32) >= 0) & np.asarray(region_img, dtype=bool)
    owner_ids = sorted(int(v) for v in np.unique(owner_img[valid])) if np.any(valid) else []
    a_min = float(max(0.0, min(1.0, voronoi_alpha_min)))
    a_max = float(max(a_min + 1e-3, min(1.0, voronoi_alpha_max)))
    alpha_levels = np.linspace(a_min, a_max, num=6, dtype=np.float32).tolist()
    owner_alpha = _owner_alpha_map(owner_img, region_img, alpha_levels)

    lines = []
    lines.append('<?xml version="1.0" encoding="UTF-8"?>')
    lines.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{int(canvas_wh)}" height="{int(canvas_wh)}" viewBox="0 0 {int(canvas_wh)} {int(canvas_wh)}">')

    fill_hex = _hex_rgb(voronoi_region_color)
    for oid in owner_ids:
        cell = (np.asarray(owner_img, dtype=np.int32) == int(oid)) & np.asarray(region_img, dtype=bool)
        for d in _mask_to_svg_path_list(cell):
            alpha = float(owner_alpha.get(int(oid), a_max))
            lines.append(f'<path d="{d}" fill="{fill_hex}" fill-opacity="{alpha:.4f}" fill-rule="evenodd" stroke="none"/>')

    letter_hex = _hex_rgb(letter_skel_color)
    for a, b in np.asarray(E, dtype=np.int32).reshape(-1, 2):
        if a < 0 or b < 0 or a >= Ps_canvas.shape[0] or b >= Ps_canvas.shape[0] or a == b:
            continue
        x1 = float(Ps_canvas[a, 0]); y1 = float(Ps_canvas[a, 1])
        x2 = float(Ps_canvas[b, 0]); y2 = float(Ps_canvas[b, 1])
        lines.append(f'<line x1="{x1:.3f}" y1="{y1:.3f}" x2="{x2:.3f}" y2="{y2:.3f}" stroke="{letter_hex}" stroke-width="{float(letter_skel_width):.3f}" stroke-linecap="round" stroke-linejoin="round"/>')

    keep_hex = _hex_rgb(keep9_color)
    for seg in _branchless_segments(np.asarray(keep9, dtype=bool)):
        d = _polyline_path_d_from_yx(seg.get('path', []))
        if not d:
            continue
        lines.append(f'<path d="{d}" fill="none" stroke="{keep_hex}" stroke-width="{float(keep9_width):.3f}" stroke-linecap="round" stroke-linejoin="round"/>')

    lines.append('</svg>')
    out_svg.write_text('\n'.join(lines), encoding='utf-8')



def _prune_region_skeleton_clusters(
    comp_mask: np.ndarray,
    region_boundary: np.ndarray,
    pair_masks: dict,
    cycle_node_mask: np.ndarray,
    region_mask: np.ndarray | None = None,
    prefer_straight: bool = False,
    short_len_px: float = 12.0,
    debug_log: list[str] | None = None,
) -> np.ndarray:
    out = np.zeros_like(comp_mask, dtype=bool)
    lbl, ncomp = _connected_components_4(comp_mask)
    center_dist = _region_center_distance(region_mask, comp_mask.shape)
    for cid in range(ncomp):
        cm = lbl == cid
        if not np.any(cm):
            continue

        cycle_score, open_score = _component_pair_topology_scores(cm, pair_masks, cycle_node_mask)
        use_open_rule = open_score >= cycle_score
        if debug_log is not None:
            debug_log.append(
                f"stage9_raw component={cid} cycle_score={float(cycle_score):.1f} open_score={float(open_score):.1f} "
                f"rule={'open' if use_open_rule else 'cycle'} prefer_straight={int(prefer_straight)}"
            )

        segs = _branchless_segments(cm)
        if len(segs) == 0:
            continue

        if use_open_rule:
            anchor_points = []
            for seg in segs:
                for p in _segment_boundary_anchor_points(seg, region_boundary):
                    if p not in anchor_points:
                        anchor_points.append(p)
            if prefer_straight:
                best_path, greedy_info = _greedy_directional_path(
                    cm,
                    anchor_points=anchor_points if len(anchor_points) > 0 else None,
                )
                if debug_log is not None:
                    debug_log.append(
                        f"stage9_raw component={cid} open_greedy anchors={len(anchor_points)} start={greedy_info.get('start')} "
                        f"stop_reason={greedy_info.get('reason')} turn_deg={float(greedy_info.get('turn_deg', 0.0)):.1f} "
                        f"path_len={int(greedy_info.get('steps', len(best_path)))}"
                    )
                if len(best_path) > 0:
                    for y, x in best_path:
                        out[y, x] = True
                    continue
            if len(anchor_points) > 0:
                keep = _longest_path_mask(cm, anchor_points=anchor_points)
            else:
                keep = _longest_path_mask(cm, anchor_points=None)
            if debug_log is not None:
                debug_log.append(
                    f"stage9_raw component={cid} open_longest anchors={len(anchor_points)} kept_pixels={int(np.count_nonzero(keep))}"
                )
            if np.any(keep):
                out |= keep
            continue

        best_path, best_info = _best_component_path(cm, center_dist=center_dist, prefer_straight=prefer_straight)
        if prefer_straight:
            best_path, trunc_info = _truncate_path_on_sharp_turn_with_info(best_path)
        else:
            trunc_info = {"truncated": False, "turn_deg": 0.0, "new_len": len(best_path)}
        if debug_log is not None:
            debug_log.append(
                f"stage9_raw component={cid} cycle_center score={best_info.get('score')} fallback_score={best_info.get('fallback_score')} "
                f"start={best_info.get('start')} end={best_info.get('end')} truncated={int(bool(trunc_info.get('truncated')))} "
                f"turn_deg={float(trunc_info.get('turn_deg', 0.0)):.1f} path_len={int(trunc_info.get('new_len', len(best_path)))}"
            )
        if len(best_path) == 0:
            continue
        for y, x in best_path:
            out[y, x] = True
    return out



def _pixel_degree_map_8(mask: np.ndarray) -> np.ndarray:
    m = np.asarray(mask, dtype=bool)
    h, w = m.shape
    deg = np.zeros((h, w), dtype=np.int32)
    ys, xs = np.where(m)
    for y, x in zip(ys.tolist(), xs.tolist()):
        d = 0
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w and m[ny, nx]:
                    d += 1
        deg[y, x] = d
    return deg



def _pixel_endpoint_mask(mask: np.ndarray) -> np.ndarray:
    m = np.asarray(mask, dtype=bool)
    return _pixel_degree_map_8(m) == 1



def _graph_endpoint_indices(E: np.ndarray, n: int) -> np.ndarray:
    deg = np.zeros((int(n),), dtype=np.int32)
    for a, b in np.asarray(E, dtype=np.int32).reshape(-1, 2):
        a = int(a); b = int(b)
        if 0 <= a < n and 0 <= b < n and a != b:
            deg[a] += 1
            deg[b] += 1
    return np.where(deg == 1)[0]


def _graph_endpoint_indices_walked_inside_region(Ps: np.ndarray, E: np.ndarray, region_img: np.ndarray | None = None) -> np.ndarray:
    Ps = np.asarray(Ps, dtype=np.float64).reshape(-1, 2)
    if len(Ps) == 0:
        return np.zeros((0,), dtype=np.int32)
    eps = _graph_endpoint_indices(E, len(Ps))
    if region_img is None or len(eps) == 0:
        return eps
    h, w = np.asarray(region_img, dtype=bool).shape
    region = np.asarray(region_img, dtype=bool)
    adj = _build_node_adjacency(E, len(Ps))

    def _inside_idx(i: int) -> bool:
        x = int(np.clip(round(float(Ps[int(i), 0])), 0, w - 1))
        y = int(np.clip(round(float(Ps[int(i), 1])), 0, h - 1))
        return bool(region[y, x])

    keep = []
    for ep in eps.tolist():
        cur = int(ep)
        chain = [cur]
        if not _inside_idx(cur):
            prev = -1
            walked = {cur}
            while True:
                nxts = [int(v) for v in adj[cur] if int(v) != int(prev)]
                if len(nxts) != 1:
                    break
                nxt = int(nxts[0])
                if nxt in walked:
                    break
                chain.append(nxt)
                prev, cur = cur, nxt
                walked.add(cur)
                if _inside_idx(cur):
                    break
                if len(adj[cur]) != 2:
                    break
        if any(_inside_idx(v) for v in chain):
            keep.extend(int(v) for v in chain)
    if len(keep) == 0:
        return np.zeros((0,), dtype=np.int32)
    return np.asarray(sorted(set(keep)), dtype=np.int32)


def _graph_endpoint_canvas_mask(Ps: np.ndarray, E: np.ndarray, shape: tuple, r: int = 3, region_img: np.ndarray | None = None) -> np.ndarray:
    h, w = int(shape[0]), int(shape[1])
    out = np.zeros((h, w), dtype=bool)
    if len(Ps) == 0:
        return out
    eps = _graph_endpoint_indices_walked_inside_region(Ps, E, region_img=region_img)
    for i in eps.tolist():
        x = int(np.clip(round(float(Ps[int(i), 0])), 0, w - 1))
        y = int(np.clip(round(float(Ps[int(i), 1])), 0, h - 1))
        y0 = max(0, y - int(r)); y1 = min(h, y + int(r) + 1)
        x0 = max(0, x - int(r)); x1 = min(w, x + int(r) + 1)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        out[y0:y1, x0:x1] |= ((xx - x) ** 2 + (yy - y) ** 2) <= int(r) * int(r)
    return out & np.asarray(region_img, dtype=bool) if region_img is not None else out


def _hole_components(mask: np.ndarray) -> list:
    m = np.asarray(mask, dtype=bool)
    comp = ~m
    lbl, ncomp = _connected_components_4(comp)
    holes = []
    h, w = m.shape
    for cid in range(ncomp):
        cm = (lbl == cid)
        if not np.any(cm):
            continue
        ys, xs = np.where(cm)
        if np.any(ys == 0) or np.any(ys == h - 1) or np.any(xs == 0) or np.any(xs == w - 1):
            continue
        holes.append(cm)
    return holes


def _closed_skeleton_hole_components(mask: np.ndarray) -> list:
    m = np.asarray(mask, dtype=bool)
    holes = _hole_components(m)
    if len(holes) == 0:
        return []

    closed_holes = []
    for hm in holes:
        # Only accept holes whose surrounding skeleton pixels form one closed
        # skeleton cycle. A hole-adjacent pixel component without graph degree 2
        # everywhere is not treated as a ring.
        ring = _dilate(np.asarray(hm, dtype=bool), 1) & m
        if not np.any(ring):
            continue
        if _is_single_pixel_cycle(ring):
            closed_holes.append(np.asarray(hm, dtype=bool))
    return closed_holes



def _is_single_pixel_cycle(mask: np.ndarray) -> bool:
    m = np.asarray(mask, dtype=bool)
    if int(np.sum(m)) < 3:
        return False
    lbl, ncomp = _connected_components_8(m)
    if int(ncomp) != 1:
        return False
    deg = _pixel_degree_map_8(m)
    vals = deg[m]
    if vals.size == 0:
        return False
    return bool(np.all(vals == 2))


def _zhang_suen_thinning(mask: np.ndarray, max_iters: int = 256) -> np.ndarray:
    m = np.asarray(mask, dtype=bool).copy()
    h, w = m.shape
    if h < 3 or w < 3:
        return m
    for _ in range(int(max_iters)):
        changed = False
        for phase in (0, 1):
            to_del = []
            ys, xs = np.where(m)
            for y, x in zip(ys.tolist(), xs.tolist()):
                if y <= 0 or y >= h - 1 or x <= 0 or x >= w - 1:
                    continue
                p2 = m[y - 1, x]
                p3 = m[y - 1, x + 1]
                p4 = m[y, x + 1]
                p5 = m[y + 1, x + 1]
                p6 = m[y + 1, x]
                p7 = m[y + 1, x - 1]
                p8 = m[y, x - 1]
                p9 = m[y - 1, x - 1]
                nb = [p2, p3, p4, p5, p6, p7, p8, p9]
                n = sum(int(v) for v in nb)
                if n < 2 or n > 6:
                    continue
                seq = nb + [p2]
                s = 0
                for a, b in zip(seq[:-1], seq[1:]):
                    if (not a) and b:
                        s += 1
                if s != 1:
                    continue
                if phase == 0:
                    if p2 and p4 and p6:
                        continue
                    if p4 and p6 and p8:
                        continue
                else:
                    if p2 and p4 and p8:
                        continue
                    if p2 and p6 and p8:
                        continue
                to_del.append((y, x))
            if to_del:
                changed = True
                for y, x in to_del:
                    m[y, x] = False
        if not changed:
            break
    return m


def _region_skeleton_endpoint_mask(region_mask: np.ndarray) -> np.ndarray:
    sk = _zhang_suen_thinning(np.asarray(region_mask, dtype=bool))
    return _pixel_endpoint_mask(sk)


def _detect_letter_skeleton_thickest_losses(Ps: np.ndarray, E: np.ndarray, skel_mask: np.ndarray, thick_mask: np.ndarray, region_mask: np.ndarray) -> tuple:
    endpoint_mask = _graph_endpoint_canvas_mask(Ps, E, skel_mask.shape, r=3, region_img=region_mask)
    region_endpoint_mask = _dilate(_region_skeleton_endpoint_mask(region_mask), 4)
    erased_endpoints = endpoint_mask & (~region_endpoint_mask)

    cycle_mask = _graph_cycle_canvas_mask(Ps, E, skel_mask.shape)
    thin_mask = _dilate(np.asarray(cycle_mask, dtype=bool), 1) & np.asarray(region_mask, dtype=bool)
    thin_holes = _closed_skeleton_hole_components(thin_mask)
    region_hole_union = np.zeros_like(region_mask, dtype=bool)
    for hm in _hole_components(region_mask):
        region_hole_union |= hm

    erased_holes = np.zeros_like(region_mask, dtype=bool)
    for hm in thin_holes:
        if not np.any(hm & region_hole_union):
            erased_holes |= hm
    return erased_endpoints, erased_holes


def _render_letter_skeleton_thickest_losses(base_img: Image.Image, thick_mask: np.ndarray, erased_endpoints: np.ndarray, erased_holes: np.ndarray) -> Image.Image:
    out = np.asarray(base_img.convert("RGB"), dtype=np.uint8).copy()
    out[np.asarray(thick_mask, dtype=bool)] = np.array([210, 210, 210], dtype=np.uint8)
    out[np.asarray(erased_holes, dtype=bool)] = np.array([0, 160, 255], dtype=np.uint8)
    img = Image.fromarray(out, mode="RGB")
    dr = ImageDraw.Draw(img)
    ys, xs = np.where(np.asarray(erased_endpoints, dtype=bool))
    for y, x in zip(ys.tolist(), xs.tolist()):
        dr.ellipse((x - 3, y - 3, x + 3, y + 3), fill=(255, 0, 0))
    return img



def _build_node_adjacency(E: np.ndarray, n: int):
    adj = [[] for _ in range(int(n))]
    for a, b in np.asarray(E, dtype=np.int32).reshape(-1, 2):
        a = int(a); b = int(b)
        if 0 <= a < n and 0 <= b < n and a != b:
            adj[a].append(b)
            adj[b].append(a)
    return adj



def _graph_cycle_node_mask(E: np.ndarray, n: int) -> np.ndarray:
    adj = _build_node_adjacency(E, n)
    deg = np.asarray([len(v) for v in adj], dtype=np.int32)
    alive = np.ones((int(n),), dtype=bool)
    q = [int(i) for i in range(int(n)) if int(deg[i]) <= 1]
    head = 0
    while head < len(q):
        u = int(q[head])
        head += 1
        if not alive[u]:
            continue
        alive[u] = False
        for v in adj[u]:
            v = int(v)
            if not alive[v]:
                continue
            deg[v] -= 1
            if int(deg[v]) == 1:
                q.append(v)
    return alive



def _graph_cycle_canvas_mask(Ps: np.ndarray, E: np.ndarray, shape: tuple, line_w: int = 1, node_r: int = 1) -> np.ndarray:
    Ps = np.asarray(Ps, dtype=np.float64).reshape(-1, 2)
    E = np.asarray(E, dtype=np.int32).reshape(-1, 2)
    if len(Ps) == 0 or len(E) == 0:
        return np.zeros(shape, dtype=bool)
    keep_nodes = _graph_cycle_node_mask(E, len(Ps))
    if not np.any(keep_nodes):
        return np.zeros(shape, dtype=bool)
    cycle_edges = []
    for a, b in E.tolist():
        a = int(a)
        b = int(b)
        if 0 <= a < len(Ps) and 0 <= b < len(Ps) and keep_nodes[a] and keep_nodes[b]:
            cycle_edges.append((a, b))
    if len(cycle_edges) == 0:
        return np.zeros(shape, dtype=bool)
    cycle_edges = np.asarray(cycle_edges, dtype=np.int32)
    return _skeleton_mask(Ps, cycle_edges, out_wh=int(shape[0]), line_w=int(line_w), node_r=int(node_r))


def _pair_graph_signature(Ps: np.ndarray, E: np.ndarray, a: int, b: int):
    n = int(len(Ps))
    if not (0 <= int(a) < n and 0 <= int(b) < n):
        return None
    a = int(a); b = int(b)
    if a == b:
        return None

    adj = _build_node_adjacency(E, n)
    deg_a = int(len(adj[a]))
    deg_b = int(len(adj[b]))

    # unweighted shortest-hop distance on skeleton graph
    q = [a]
    head = 0
    dist = {a: 0}
    while head < len(q):
        u = q[head]
        head += 1
        if u == b:
            break
        for v in adj[u]:
            if v in dist:
                continue
            dist[v] = int(dist[u]) + 1
            q.append(v)
    hop = int(dist[b]) if b in dist else 9999

    edge_lens = []
    for u, v in np.asarray(E, dtype=np.int32).reshape(-1, 2):
        u = int(u); v = int(v)
        if 0 <= u < n and 0 <= v < n and u != v:
            edge_lens.append(float(np.linalg.norm(Ps[u] - Ps[v])))
    med_len = float(np.median(edge_lens)) if len(edge_lens) > 0 else 1.0
    med_len = max(1e-6, med_len)

    eu = float(np.linalg.norm(Ps[a] - Ps[b])) / med_len
    sig = (min(deg_a, deg_b), max(deg_a, deg_b), float(hop), float(eu))
    return sig


def _sig_match(sig, sig_list, hop_tol=2.0, eu_tol=2.5):
    if sig is None:
        return False
    d0, d1, h0, e0 = sig
    for (x0, x1, h1, e1) in sig_list:
        if int(d0) != int(x0) or int(d1) != int(x1):
            continue
        if abs(float(h0) - float(h1)) <= float(hop_tol) and abs(float(e0) - float(e1)) <= float(eu_tol):
            return True
    return False

def _pair_boundary_segments(owner_img: np.ndarray, region_img: np.ndarray):
    pair_masks = {}

    a = owner_img[:, :-1]
    c = owner_img[:, 1:]
    ok = region_img[:, :-1] & region_img[:, 1:] & (a >= 0) & (c >= 0) & (a != c)
    ys, xs = np.where(ok)
    for y, x in zip(ys.tolist(), xs.tolist()):
        i = int(a[y, x]); j = int(c[y, x])
        key = (i, j) if i < j else (j, i)
        if key not in pair_masks:
            pair_masks[key] = np.zeros_like(region_img, dtype=bool)
        pair_masks[key][y, x] = True
        pair_masks[key][y, x + 1] = True

    a = owner_img[:-1, :]
    c = owner_img[1:, :]
    ok = region_img[:-1, :] & region_img[1:, :] & (a >= 0) & (c >= 0) & (a != c)
    ys, xs = np.where(ok)
    for y, x in zip(ys.tolist(), xs.tolist()):
        i = int(a[y, x]); j = int(c[y, x])
        key = (i, j) if i < j else (j, i)
        if key not in pair_masks:
            pair_masks[key] = np.zeros_like(region_img, dtype=bool)
        pair_masks[key][y, x] = True
        pair_masks[key][y + 1, x] = True

    return pair_masks


def _render_boundary_on_base(base_img: Image.Image, boundary_mask: np.ndarray, boundary_color: tuple[int, int, int]) -> Image.Image:
    out = np.asarray(base_img.convert("RGB"), dtype=np.uint8).copy()
    out[boundary_mask] = np.asarray(boundary_color, dtype=np.uint8)
    return Image.fromarray(out, mode="RGB")


def _render_pair_topology_debug(
    base_img: Image.Image,
    cycle_mask: np.ndarray,
    open_mask: np.ndarray,
    skeleton_mask: np.ndarray | None = None,
    cycle_color: tuple[int, int, int] = (40, 170, 40),
    open_color: tuple[int, int, int] = (255, 140, 0),
    overlap_color: tuple[int, int, int] = (0, 170, 255),
    skel_color: tuple[int, int, int] = (0, 0, 0),
) -> Image.Image:
    out = np.asarray(base_img.convert("RGB"), dtype=np.uint8).copy()
    cyc = np.asarray(cycle_mask, dtype=bool)
    opn = np.asarray(open_mask, dtype=bool)
    only_cycle = cyc & (~opn)
    only_open = opn & (~cyc)
    overlap = cyc & opn
    out[only_cycle] = np.asarray(cycle_color, dtype=np.uint8)
    out[only_open] = np.asarray(open_color, dtype=np.uint8)
    out[overlap] = np.asarray(overlap_color, dtype=np.uint8)
    if skeleton_mask is not None:
        out[np.asarray(skeleton_mask, dtype=bool)] = np.asarray(skel_color, dtype=np.uint8)
    return Image.fromarray(out, mode="RGB")


def _convex_hull_xy(xs: np.ndarray, ys: np.ndarray):
    pts = [(int(x), int(y)) for x, y in zip(xs.tolist(), ys.tolist())]
    if len(pts) <= 1:
        return pts
    pts = sorted(set(pts))
    if len(pts) <= 1:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)

    upper = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)

    return lower[:-1] + upper[:-1]


def _component_hulls_mask(comp_mask: np.ndarray) -> np.ndarray:
    hull_mask = np.zeros_like(comp_mask, dtype=bool)
    lbl, ncomp = _connected_components_4(comp_mask)
    for cid in range(ncomp):
        cm = lbl == cid
        ys, xs = np.where(cm)
        if xs.size == 0:
            continue
        hull = _convex_hull_xy(xs, ys)
        if len(hull) >= 3:
            im = Image.new("L", (comp_mask.shape[1], comp_mask.shape[0]), 0)
            dr = ImageDraw.Draw(im)
            dr.polygon(hull, fill=255)
            hull_mask |= (np.asarray(im, dtype=np.uint8) > 0)
        else:
            hull_mask[ys, xs] = True
    return hull_mask


def _render_component_hulls_gray(base_img: Image.Image, comp_mask: np.ndarray) -> Image.Image:
    out = base_img.convert("RGB")
    hm = _component_hulls_mask(comp_mask)
    out_np = np.asarray(out, dtype=np.uint8).copy()
    out_np[hm] = np.array([160, 160, 160], dtype=np.uint8)
    return Image.fromarray(out_np, mode="RGB")


def _project_canvas_mask_to_source(canvas_mask: np.ndarray, src_h: int, src_w: int, s: float, tx: float, ty: float) -> np.ndarray:
    yy, xx = np.mgrid[0:src_h, 0:src_w]
    cx = np.round(xx.astype(np.float32) * float(s) + float(tx)).astype(np.int32)
    cy = np.round(yy.astype(np.float32) * float(s) + float(ty)).astype(np.int32)
    out = np.zeros((src_h, src_w), dtype=bool)
    h2, w2 = canvas_mask.shape
    inb = (cx >= 0) & (cx < w2) & (cy >= 0) & (cy < h2)
    out[inb] = canvas_mask[cy[inb], cx[inb]]
    return out


def _load_r_cache(cache_path: Path) -> dict:
    if not cache_path.exists():
        return {}
    try:
        return json.loads(cache_path.read_text())
    except Exception:
        return {}


def _save_r_cache(cache_path: Path, cache: dict):
    try:
        cache_path.write_text(json.dumps(cache, ensure_ascii=True, indent=2, sort_keys=True))
    except Exception:
        pass


def _write_case_debug_log(log_path: Path, lines: list[str]):
    try:
        log_path.write_text('\n'.join(str(x) for x in lines) + '\n', encoding='utf-8')
    except Exception:
        pass


def _progress(msg: str):
    print(msg, flush=True)


def _get_cached_fill_r(cache: dict, idx: int, stage: str):
    key = f"{int(idx):03d}:{stage}"
    val = cache.get(key, None)
    if val is None:
        return None
    try:
        return int(val)
    except Exception:
        return None


def _set_cached_fill_r(cache: dict, idx: int, stage: str, r: int):
    cache[f"{int(idx):03d}:{stage}"] = int(r)



def parse_args():
    ap = argparse.ArgumentParser(description="Load skeleton+region and render per-letter views.")
    ap.add_argument("--mask", required=True, type=str)
    ap.add_argument("--skel-npz", required=True, type=str)
    ap.add_argument("--region-npz", required=True, type=str, help="expects key: labels")
    ap.add_argument("--out-dir", required=True, type=str)
    ap.add_argument("--bg-thresh", type=int, default=127)
    ap.add_argument("--canvas", type=int, default=512)
    ap.add_argument("--pad", type=int, default=24)
    ap.add_argument("--voronoi-chunk", type=int, default=65536)
    ap.add_argument("--voronoi-backend", type=str, default="auto", choices=["auto", "numpy", "scipy", "torch"], help="Nearest-site backend for Voronoi ownership. auto prefers torch/CUDA, then scipy cKDTree, then numpy.")
    ap.add_argument("--skel-dilate-px", type=int, default=2)
    ap.add_argument("--skel-dialate-r", type=float, default=None, help="If set, auto-compute R where dilated skeleton covers >99%% of region, then use dilate_px=round(R*ratio).")
    ap.add_argument("--skeleton-center-scale", type=float, default=1.0, help="Scale only the protect-band skeleton about its centroid; Voronoi sites remain unchanged so open engravings retain their exits.")
    ap.add_argument("--skeleton-endpoint-anchor-hops", type=int, default=0, help="Optionally keep graph endpoints fixed and blend protect-skeleton scaling over this many graph hops; zero applies uniform scaling.")
    ap.add_argument("--protect-band-mode", type=str, default="legacy", choices=["legacy", "adaptive", "voronoi_safe"])
    ap.add_argument("--legacy-bilateral-width", action=argparse.BooleanOptionalAction, default=False, help="In legacy protect-band mode, use bilateral normal width to build skel_d instead of a single global radius.")
    ap.add_argument("--legacy-bilateral-comp-ratio", type=float, default=0.35, help="Compensation strength in legacy bilateral mode: 0 keeps pure global thickness, 1 fully follows bilateral width.")
    ap.add_argument("--legacy-bilateral-cap-ratio", type=float, default=1.25, help="Upper cap relative to global radius in legacy bilateral mode.")
    ap.add_argument("--protect-band-local-scale", type=float, default=0.25, help="Adaptive mode base local radius scale against region EDT on skeleton.")
    ap.add_argument("--protect-band-cycle-scale", type=float, default=0.85, help="Extra scale multiplier for cycle-derived skeleton protection in adaptive mode.")
    ap.add_argument("--protect-band-open-scale", type=float, default=1.0, help="Extra scale multiplier for open-derived skeleton protection in adaptive mode.")
    ap.add_argument("--protect-band-straight-tangent-scale", type=float, default=0.55, help="Adaptive mode tangent-axis scale for n/u-like straight-open protection.")
    ap.add_argument("--protect-band-straight-normal-scale", type=float, default=1.15, help="Adaptive mode normal-axis scale for n/u-like straight-open protection.")
    ap.add_argument("--protect-band-alpha-min", type=float, default=0.12, help="Voronoi-safe mode lower local-clearance fraction.")
    ap.add_argument("--protect-band-alpha-max", type=float, default=0.90, help="Voronoi-safe mode upper local-clearance fraction.")
    ap.add_argument("--protect-band-alpha-step", type=float, default=0.01, help="Voronoi-safe mode alpha scan step.")
    ap.add_argument("--protect-band-sweetspot", type=float, default=0.80, help="Position inside the widest approximately topology-stable alpha interval.")
    ap.add_argument("--protect-band-robust-delta", type=float, default=0.05, help="Require topology stability at selected alpha plus/minus this amount.")
    ap.add_argument("--protect-band-nonlocal-hops", type=int, default=3, help="Graph-hop neighborhood ignored when finding competing branches.")
    ap.add_argument("--protect-band-boundary-margin-ratio", type=float, default=0.05, help="Fraction of local boundary clearance reserved as margin.")
    ap.add_argument("--protect-band-branch-gap-ratio", type=float, default=0.10, help="Fraction of nonlocal branch distance reserved as an open gap.")
    ap.add_argument("--protect-band-min-radius-px", type=float, default=1.5, help="Minimum readable groove radius on the per-letter canvas.")
    ap.add_argument("--protect-band-smooth-sigma", type=float, default=2.0, help="Signed-distance smoothing sigma for the final protect-band boundary.")
    ap.add_argument("--voronoi-engrave-radius-px", type=int, default=0, help="Manual dilation radius for stage-4 Voronoi lines. Zero enables automatic width search.")
    ap.add_argument("--voronoi-engrave-target-area-ratio", type=float, default=0.20, help="Automatic engraving target as a fraction of the letter region area.")
    ap.add_argument("--voronoi-engrave-area-tolerance", type=float, default=0.02, help="Accepted deviation around the automatic engraving area target.")
    ap.add_argument("--voronoi-engrave-min-radius-px", type=int, default=2)
    ap.add_argument("--voronoi-engrave-max-radius-px", type=int, default=128)
    ap.add_argument("--engrave-centerline-min-component-px", type=int, default=8, help="Discard tiny stage-4 centerline components before thickening.")
    ap.add_argument("--engrave-centerline-min-component-ratio", type=float, default=0.08, help="Minimum centerline component length relative to the largest component.")
    ap.add_argument("--engrave-open-boundary-min-px", type=int, default=3, help="Minimum centerline pixels contacting the region boundary before a component is treated as an intentional open exit.")
    ap.add_argument("--engrave-open-boundary-min-ratio", type=float, default=0.02, help="Minimum boundary-contact ratio before a centerline component is treated as an intentional open exit.")
    ap.add_argument("--voronoi-engrave-internal-boundary-guard-px", type=float, default=6.0, help="Minimum source-image boundary thickness retained around internal engraving components.")
    ap.add_argument("--protect-band-only", action=argparse.BooleanOptionalAction, default=False, help="Export protect bands and thickened stage-4 Voronoi engraving masks without running legacy stages 5-10.")
    ap.add_argument("--protect-keep5-mode", type=str, default="legacy", choices=["legacy", "soft"], help="Filtering mode for stage-5 Voronoi components.")
    ap.add_argument("--protect-keep5-boundary-hit-max-ratio", type=float, default=0.08)
    ap.add_argument("--protect-keep5-outside-min-ratio", type=float, default=0.15)
    ap.add_argument("--region10-dilate-px", type=int, default=None, help="Optional manual dilation px for 10_png gray region. Overrides region10_dilate_r if set.")
    ap.add_argument("--region10-dilate-r", type=float, default=None, help="Optional ratio against auto-computed/used R for 10_png gray region thickness. Ignored if region10_dilate_px is set.")
    ap.add_argument("--region10-cut-mode", type=str, default="legacy", choices=["legacy", "soft"], help="How stage-10 removes area near protected skeleton.")
    ap.add_argument("--region10-clear-local-scale", type=float, default=1.0, help="Adaptive mode extra scale for stage-10 skeleton clearance band.")
    ap.add_argument("--std-dir", type=str, default="/mnt/d/code/word2vg/pipe/pipeline/ttf2besizer/out_stage_100px_fixed_spur_super_mesh", help="Directory containing standard *_outline_binding.npz files")
    ap.add_argument("--debug0-circle-scale", type=float, default=1.12, help="Circle radius scale over std skeleton circumradius for 0_debug")
    ap.add_argument("--debug0-circle-pad-px", type=float, default=6.0, help="Extra pixels added to circle radius for 0_debug")
    ap.add_argument("--std-flip-y", action=argparse.BooleanOptionalAction, default=False, help="Flip y for standard skeleton coordinates before 0_debug rendering")
    ap.add_argument("--render-9c-svg", action=argparse.BooleanOptionalAction, default=True, help="Also render an SVG companion for 9c.")
    ap.add_argument("--only-idx", type=int, default=None, help="Only render one skeleton entry index, e.g. 3 for skel_*_edge_003.")
    ap.add_argument("--only-char", type=str, default=None, help="Only render entries whose skel_char_edge matches this character.")
    ap.add_argument("--voronoi-region-color", type=str, default="#E5708A")
    ap.add_argument("--skel-color", type=str, default="#000000")
    ap.add_argument("--svg-letter-skeleton-color", type=str, default=None)
    ap.add_argument("--svg-letter-skeleton-width", type=float, default=20.0)
    ap.add_argument("--svg-voronoi-region-color", type=str, default=None)
    ap.add_argument("--svg-voronoi-alpha-min", type=float, default=0.08)
    ap.add_argument("--svg-voronoi-alpha-max", type=float, default=0.90)
    ap.add_argument("--svg-keep9-color", type=str, default="#50A1B6")
    ap.add_argument("--svg-keep9-width", type=float, default=4.0)
    ap.set_defaults(**VORONOI_DEFAULTS)
    return ap.parse_args()


def main():
    args = parse_args()

    mask_path = Path(args.mask).resolve()
    skel_path = Path(args.skel_npz).resolve()
    region_path = Path(args.region_npz).resolve()
    out_dir = Path(args.out_dir).resolve()
    _ensure_dir(out_dir)
    r_cache_path = out_dir / "r_cache.json"
    r_cache = _load_r_cache(r_cache_path)
    forbid_masks = {}
    region10_masks = {}
    protect_band_masks = {}
    engrave_masks = {}
    protect_band_reports = []
    std_dir = Path(args.std_dir).resolve()
    if not std_dir.exists():
        std_dir = None

    voronoi_region_color = _parse_rgb(args.voronoi_region_color)
    skel_color = _parse_rgb(args.skel_color)
    svg_letter_skeleton_color = _parse_rgb(args.svg_letter_skeleton_color or args.skel_color)
    svg_voronoi_region_color = _parse_rgb(args.svg_voronoi_region_color or args.voronoi_region_color)
    svg_keep9_color = _parse_rgb(args.svg_keep9_color)

    m_u8 = np.asarray(Image.open(mask_path).convert("L"), dtype=np.uint8)
    H, W = m_u8.shape
    fg = _mask_fg_auto(m_u8, thresh=int(args.bg_thresh))

    rz = np.load(region_path, allow_pickle=True)
    if "labels" not in rz.files:
        raise KeyError("region npz missing labels")
    region_labels = np.asarray(rz["labels"], dtype=np.int32)
    if region_labels.shape != (H, W):
        region_labels = np.array(
            Image.fromarray((region_labels.astype(np.int32) + 1).astype(np.uint16), mode="I;16").resize((W, H), Image.Resampling.NEAREST),
            dtype=np.uint16,
        ).astype(np.int32) - 1
    region_label_meta = _load_region_label_meta_from_summary(region_path)

    z = np.load(skel_path, allow_pickle=True)
    W0 = int(np.array(z["W"]).item()) if "W" in z.files else W
    H0 = int(np.array(z["H"]).item()) if "H" in z.files else H

    idxs = _extract_indices(z)
    if args.only_idx is not None:
        idxs = [idx for idx in idxs if int(idx) == int(args.only_idx)]
    rendered_count = 0
    for idx in idxs:
        pk = f"skel_P_edge_{idx:03d}"
        gk = f"skel_G_edge_{idx:03d}"
        ck = f"skel_char_edge_{idx:03d}"
        if pk not in z.files or gk not in z.files:
            continue

        P = np.asarray(z[pk], np.float64).reshape(-1, 2)
        E = _norm_edges(np.asarray(z[gk], np.int32), P.shape[0])
        P, E = _drop_isolated_nodes(P, E)
        if P.shape[0] == 0 or E.shape[0] == 0:
            continue

        letter_ch = ""
        if ck in z.files:
            try:
                letter_ch = str(np.array(z[ck]).item())
            except Exception:
                letter_ch = ""
        if args.only_char is not None and letter_ch != str(args.only_char):
            continue

        Ps = P.copy()
        Ps[:, 0] *= float(W) / float(max(1, W0))
        Ps[:, 1] *= float(H) / float(max(1, H0))

        rid = _region_id_from_meta(region_label_meta, idx, letter_ch)
        if rid < 0:
            rid = _majority_region_id(region_labels, Ps)
        if rid < 0:
            continue
        region = (region_labels == rid) & fg
        if np.sum(region) == 0:
            continue

        safe_ch = letter_ch if letter_ch else "unk"
        ldir = out_dir / f"{idx:03d}_{safe_ch}"
        _ensure_dir(ldir)
        case_log = [
            f"idx={idx:03d} char={safe_ch} region_id={rid} prefer_straight={int(str(letter_ch).lower() in {'n', 'u'})}",
            f"protect_band_mode={args.protect_band_mode} legacy_bilateral_width={int(bool(args.legacy_bilateral_width))} "
            f"protect_keep5_mode={args.protect_keep5_mode} region10_cut_mode={args.region10_cut_mode} "
            f"skeleton_center_scale={float(args.skeleton_center_scale):.4f} "
            f"skeleton_endpoint_anchor_hops={int(args.skeleton_endpoint_anchor_hops)}",
        ]
        _progress(f"[case] idx={idx:03d} ch={safe_ch} out={ldir}")

        # 0_debug: build Voronoi in a slightly enlarged circumcircle of standard-letter skeleton,
        # then keep only boundaries that do not cross dilated skeleton boundary (same criterion as 5_).
        Pstd, Estd, std_npz_path = _load_std_skeleton(std_dir, letter_ch, flip_y=bool(args.std_flip_y))
        if Pstd is None or Estd is None or len(Pstd) == 0 or len(Estd) == 0:
            Pdbg = Ps.copy()
            Edbg = E.copy()
        else:
            Edbg = _norm_edges(np.asarray(Estd, dtype=np.int32), len(Pstd))
            Pdbg = Pstd.copy()

        std_pair_keys = set()
        if len(Pdbg) > 0 and len(Edbg) > 0:
            _progress(f"[stage] idx={idx:03d} ch={safe_ch} stage=0_debug start")
            x0 = float(np.min(Pdbg[:, 0])); x1 = float(np.max(Pdbg[:, 0]))
            y0 = float(np.min(Pdbg[:, 1])); y1 = float(np.max(Pdbg[:, 1]))
            bw = max(1e-6, x1 - x0)
            bh = max(1e-6, y1 - y0)
            inner = max(1.0, float(args.canvas - 2 * args.pad))
            s0 = min(inner / bw, inner / bh)
            tx0 = (float(args.canvas) - bw * s0) * 0.5 - x0 * s0
            ty0 = (float(args.canvas) - bh * s0) * 0.5 - y0 * s0
            Pdbg_canvas = Pdbg.copy()
            Pdbg_canvas[:, 0] = Pdbg_canvas[:, 0] * s0 + tx0
            Pdbg_canvas[:, 1] = Pdbg_canvas[:, 1] * s0 + ty0

            region0 = _circle_region_from_points(Pdbg_canvas, int(args.canvas), float(args.debug0_circle_scale), float(args.debug0_circle_pad_px))
            img0_base, owner0 = _render_voronoi_on_canvas_region(
                region_img=region0,
                Ps=Pdbg_canvas,
                E=Edbg,
                chunk=max(4096, int(args.voronoi_chunk)),
                backend=str(args.voronoi_backend),
                region_color=voronoi_region_color,
                skel_color=skel_color,
            )
            pair0 = _pair_boundary_segments(owner0, region0)
            sk0 = _skeleton_mask(Pdbg_canvas, Edbg, out_wh=int(args.canvas), line_w=1, node_r=1)
            if args.skel_dialate_r is None:
                dilate_px0 = max(0, int(args.skel_dilate_px))
            else:
                r0 = _get_cached_fill_r(r_cache, idx, "0_debug")
                if r0 is None:
                    print(f"[log] idx={idx:03d} ch={safe_ch} stage=0_debug start_compute_R")
                    r0 = _estimate_fill_radius_99(sk0, region0)
                    _set_cached_fill_r(r_cache, idx, "0_debug", r0)
                    _save_r_cache(r_cache_path, r_cache)
                else:
                    print(f"[log] idx={idx:03d} ch={safe_ch} stage=0_debug use_cached_R={r0}")
                dilate_px0 = max(0, int(round(float(r0) * float(args.skel_dialate_r))))
                print(f"[log] idx={idx:03d} ch={safe_ch} stage=0_debug R={r0} ratio={args.skel_dialate_r} dilate_px={dilate_px0}")
            sk0_d = _dilate(sk0, dilate_px0)
            sk0_d_bnd = _binary_boundary(sk0_d)
            keep0 = np.zeros_like(region0, dtype=bool)
            for key0, pm in pair0.items():
                lbl0, ncomp0 = _connected_components_4(pm)
                kept_this_pair = False
                for cid0 in range(ncomp0):
                    cm0 = lbl0 == cid0
                    if np.any(cm0 & sk0_d_bnd):
                        continue
                    if not np.any(cm0 & (~sk0_d)):
                        continue
                    keep0 |= cm0
                    kept_this_pair = True
                if kept_this_pair:
                    std_pair_keys.add((int(min(key0[0], key0[1])), int(max(key0[0], key0[1]))))
            img0 = _render_boundary_on_base(base_img=img0_base, boundary_mask=keep0, boundary_color=voronoi_region_color)
            img0_np = np.asarray(img0.convert("RGB"), dtype=np.uint8).copy()
            img0_np[sk0_d] = np.asarray(skel_color, dtype=np.uint8)
            Image.fromarray(img0_np, mode="RGB").save(ldir / "0_debug_std_circle_voronoi_no_skeleton_cross.png")
            _progress(f"[stage] idx={idx:03d} ch={safe_ch} stage=0_debug done std_pairs={len(std_pair_keys)}")

        _progress(f"[stage] idx={idx:03d} ch={safe_ch} stage=1 start")
        img1 = _render_centered_region_skeleton(
            region=region,
            P=Ps,
            E=E,
            out_wh=int(args.canvas),
            pad=int(args.pad),
            region_color=voronoi_region_color,
            skel_color=skel_color,
            skeleton_center_scale=float(args.skeleton_center_scale),
            skeleton_endpoint_anchor_hops=int(args.skeleton_endpoint_anchor_hops),
        )
        img1.save(ldir / "1_center_region_skeleton.png")
        _progress(f"[stage] idx={idx:03d} ch={safe_ch} stage=1 done")

        _progress(f"[stage] idx={idx:03d} ch={safe_ch} stage=2 start")
        img2, owner_img, region_img, Ps_canvas = _render_voronoi_dense(
            region=region,
            P=Ps,
            E=E,
            out_wh=int(args.canvas),
            pad=int(args.pad),
            chunk=max(4096, int(args.voronoi_chunk)),
            backend=str(args.voronoi_backend),
            region_color=voronoi_region_color,
            skel_color=skel_color,
        )
        Ps_protect_canvas = _scale_points_about_centroid(
            Ps_canvas,
            float(args.skeleton_center_scale),
            E,
            int(args.skeleton_endpoint_anchor_hops),
        )
        img2.save(ldir / "2_voronoi_region_by_skeleton_points.png")
        _progress(f"[stage] idx={idx:03d} ch={safe_ch} stage=2 done")

        _progress(f"[stage] idx={idx:03d} ch={safe_ch} stage=3 start")
        boundary_all = _voronoi_boundary_mask(owner_img, region_img)
        img3 = _render_boundary_on_base(base_img=img2, boundary_mask=boundary_all, boundary_color=voronoi_region_color)
        img3.save(ldir / "3_voronoi_boundaries_red_1px.png")

        endpoint_mask3 = _graph_endpoint_canvas_mask(Ps_canvas, E, region_img.shape, r=6, region_img=region_img)

        pair_masks = _pair_boundary_segments(owner_img, region_img)
        endpoint_owner_ids3 = _endpoint_owner_ids(owner_img, region_img, endpoint_mask3)
        endpoint_region_segs3 = _extract_endpoint_region_line_segments(pair_masks, endpoint_owner_ids3)
        boundary3b = _segment_list_union_mask(endpoint_region_segs3, region_img.shape)
        img3b = _render_boundary_on_base(base_img=img2, boundary_mask=boundary3b, boundary_color=voronoi_region_color)
        img3b.save(ldir / "3b_voronoi_endpoint_region_boundary_segments.png")
        _progress(f"[stage] idx={idx:03d} ch={safe_ch} stage=3 done endpoint_owner_ids={len(endpoint_owner_ids3)}")

        _progress(f"[stage] idx={idx:03d} ch={safe_ch} stage=4_5 prep start")
        reference_skel = _skeleton_mask(Ps_canvas, E, out_wh=int(args.canvas), line_w=1, node_r=1)
        skel = _skeleton_mask(Ps_protect_canvas, E, out_wh=int(args.canvas), line_w=1, node_r=1)
        keep4 = np.zeros_like(boundary_all, dtype=bool)
        for pm in pair_masks.values():
            lbl, ncomp = _connected_components_4(pm)
            for cid in range(ncomp):
                cm = lbl == cid
                if np.any(cm & skel):
                    continue
                keep4 |= cm
        img4 = _render_boundary_on_base(base_img=img2, boundary_mask=keep4, boundary_color=voronoi_region_color)
        img4.save(ldir / "4_voronoi_boundaries_no_skeleton_cross.png")
        engrave_centerline, branchless_report = _branchless_mainline_mask(
            keep4,
            boundary_mask=_binary_boundary(region_img),
            boundary_radius=2,
            clearance_reference_mask=skel,
        )
        img4b_raw = _render_boundary_on_base(base_img=img2, boundary_mask=engrave_centerline, boundary_color=voronoi_region_color)
        img4b_raw.save(ldir / "4b0_voronoi_branchless_mainlines_unfiltered.png")
        graph_topology = _graph_topology_signature(E, len(Ps_canvas))
        required_internal_components = int(graph_topology["cycles"])
        required_open_components = 0 if (
            int(graph_topology["cycles"]) > 0 and int(graph_topology["endpoints"]) == 0
        ) else 1
        engrave_centerline, centerline_support_report = _filter_centerline_components_by_support(
            engrave_centerline,
            region_img,
            required_open_components=required_open_components,
            required_internal_components=required_internal_components,
            min_pixels=int(args.engrave_centerline_min_component_px),
            min_ratio=float(args.engrave_centerline_min_component_ratio),
            boundary_contact_min_pixels=int(args.engrave_open_boundary_min_px),
            boundary_contact_min_ratio=float(args.engrave_open_boundary_min_ratio),
        )
        open_engrave_centerline, internal_engrave_centerline, classified_centerline_components = _split_centerline_by_boundary_contact(
            engrave_centerline,
            region_img,
            int(args.engrave_open_boundary_min_px),
            float(args.engrave_open_boundary_min_ratio),
        )
        if required_internal_components <= 0:
            open_engrave_centerline = engrave_centerline.copy()
            internal_engrave_centerline = np.zeros_like(engrave_centerline)
            for component_record in classified_centerline_components:
                component_record["open"] = True
                component_record["classification_override"] = "acyclic_letter"
        img4b = _render_boundary_on_base(base_img=img2, boundary_mask=engrave_centerline, boundary_color=voronoi_region_color)
        img4b.save(ldir / "4b_voronoi_branchless_mainlines.png")

        if args.skel_dialate_r is None:
            dilate_px = max(0, int(args.skel_dilate_px))
            r = int(dilate_px)
        else:
            r = _get_cached_fill_r(r_cache, idx, "main")
            if r is None:
                print(f"[log] idx={idx:03d} ch={safe_ch} stage=main start_compute_R")
                r = _estimate_fill_radius_99(skel, region_img)
                _set_cached_fill_r(r_cache, idx, "main", r)
                _save_r_cache(r_cache_path, r_cache)
            else:
                print(f"[log] idx={idx:03d} ch={safe_ch} stage=main use_cached_R={r}")
            dilate_px = max(0, int(round(float(r) * float(args.skel_dialate_r))))
            print(f"[log] idx={idx:03d} ch={safe_ch} stage=main R={r} ratio={args.skel_dialate_r} dilate_px={dilate_px}")
        prefer_straight_mainline = str(letter_ch).lower() in {"n", "u"}
        cycle_node_mask = _graph_cycle_node_mask(E, len(Ps_canvas))
        cycle_skel = _graph_cycle_canvas_mask(Ps_protect_canvas, E, skel.shape)
        open_skel = np.asarray(skel, dtype=bool) & (~np.asarray(cycle_skel, dtype=bool))
        safe_band_report = None
        safe_radius_map = None
        if str(args.protect_band_mode) == "voronoi_safe":
            if ndi is None:
                raise RuntimeError("--protect-band-mode voronoi_safe requires scipy.ndimage")
            reference_band, reference_radius_map, safe_band_report = _auto_voronoi_safe_band(
                Ps_canvas,
                E,
                reference_skel,
                region_img,
                alpha_min=float(args.protect_band_alpha_min),
                alpha_max=float(args.protect_band_alpha_max),
                alpha_step=float(args.protect_band_alpha_step),
                sweetspot=float(args.protect_band_sweetspot),
                robust_delta=float(args.protect_band_robust_delta),
                nonlocal_hops=int(args.protect_band_nonlocal_hops),
                boundary_margin_ratio=float(args.protect_band_boundary_margin_ratio),
                branch_gap_ratio=float(args.protect_band_branch_gap_ratio),
                min_radius_px=float(args.protect_band_min_radius_px),
                smooth_sigma=float(args.protect_band_smooth_sigma),
            )
            if abs(float(args.skeleton_center_scale) - 1.0) < 1e-9:
                skel_d = reference_band
                safe_radius_map = reference_radius_map
            else:
                safe_radius_map = _transfer_local_radius_map(
                    Ps_canvas,
                    Ps_protect_canvas,
                    E,
                    reference_radius_map,
                    skel,
                )
                graph_topology = _graph_topology_signature(E, len(Ps_protect_canvas))
                candidate_scales = sorted(
                    np.arange(0.50, 1.251, 0.05).tolist(),
                    key=lambda value: (abs(float(value) - 1.0), float(value)),
                )
                selected_transfer_scale = 1.0
                skel_d = None
                moved_topology = None
                for transfer_scale in candidate_scales:
                    candidate_band = _protect_band_from_local_radius_map(
                        skel,
                        region_img,
                        safe_radius_map,
                        scale=float(transfer_scale),
                    )
                    if float(args.protect_band_smooth_sigma) > 0.0:
                        signed_distance = ndi.distance_transform_edt(candidate_band) - ndi.distance_transform_edt(~candidate_band)
                        candidate_band = ndi.gaussian_filter(
                            signed_distance.astype(np.float32),
                            sigma=float(args.protect_band_smooth_sigma),
                        ) >= 0.0
                        candidate_band = (candidate_band | skel) & region_img
                    candidate_topology = _mask_topology_signature(candidate_band)
                    if (
                        int(candidate_topology["components"]) == int(graph_topology["components"])
                        and int(candidate_topology["holes"]) == int(graph_topology["cycles"])
                    ):
                        selected_transfer_scale = float(transfer_scale)
                        skel_d = candidate_band
                        moved_topology = candidate_topology
                        break
                if skel_d is None:
                    selected_transfer_scale = 1.0
                    skel_d = _protect_band_from_local_radius_map(skel, region_img, safe_radius_map, scale=1.0)
                    moved_topology = _mask_topology_signature(skel_d)
                safe_band_report["radius_transfer"] = {
                    "mode": "freeze_reference_radii",
                    "skeleton_center_scale": float(args.skeleton_center_scale),
                    "selected_radius_scale": float(selected_transfer_scale),
                    "reference_band_pixels": int(np.count_nonzero(reference_band)),
                    "transferred_band_pixels": int(np.count_nonzero(skel_d)),
                    "reference_radius_q50": float(np.quantile(reference_radius_map[reference_skel], 0.50)),
                    "transferred_radius_q50": float(np.quantile(safe_radius_map[skel], 0.50)),
                    "transferred_topology": moved_topology,
                }
            cycle_skel_d = _protect_band_from_local_radius_map(
                cycle_skel,
                region_img,
                safe_radius_map,
                scale=1.0,
            )
            selected_radii = safe_radius_map[skel]
            if selected_radii.size > 0:
                dilate_px = max(1, int(round(float(np.quantile(selected_radii, 0.50)))))
            safe_band_report.update({
                "idx": int(idx),
                "char": str(letter_ch),
                "region_id": int(rid),
                "canvas": int(args.canvas),
                "effective_median_radius_px": int(dilate_px),
            })
            source_scale, _, _ = _layout_transform(region, Ps, int(args.canvas), int(args.pad))
            internal_boundary_guard_px = max(
                0,
                int(np.ceil(float(args.voronoi_engrave_internal_boundary_guard_px) * float(source_scale))),
            )
            internal_allowed = region_img.copy()
            if internal_boundary_guard_px > 0:
                internal_allowed = ndi.distance_transform_edt(region_img) > float(internal_boundary_guard_px)
            internal_engrave_centerline &= internal_allowed
            engrave_centerline = open_engrave_centerline | internal_engrave_centerline
            if int(args.voronoi_engrave_radius_px) > 0:
                engrave_radius_px = int(args.voronoi_engrave_radius_px)
                raw_engrave_mask = _dilate(open_engrave_centerline, engrave_radius_px) & region_img
                raw_engrave_mask |= _dilate(internal_engrave_centerline, engrave_radius_px) & internal_allowed
                raw_engrave_mask &= ~skel_d
                engrave_mask, centerline_filter = _keep_components_with_centerline(
                    raw_engrave_mask,
                    engrave_centerline & region_img & (~skel_d),
                )
                engrave_search = {
                    "mode": "manual",
                    "pass": bool(np.any(engrave_mask)),
                    "selected_radius_px": int(engrave_radius_px),
                    "selected_area_ratio": float(np.count_nonzero(engrave_mask)) / float(max(1, np.count_nonzero(region_img))),
                    "centerline_component_filter": centerline_filter,
                }
            else:
                engrave_mask, engrave_search = _auto_voronoi_engrave_width(
                    engrave_centerline,
                    region_img,
                    skel_d,
                    target_area_ratio=float(args.voronoi_engrave_target_area_ratio),
                    area_tolerance=float(args.voronoi_engrave_area_tolerance),
                    min_radius_px=int(args.voronoi_engrave_min_radius_px),
                    max_radius_px=int(args.voronoi_engrave_max_radius_px),
                    internal_line_mask=internal_engrave_centerline,
                    internal_boundary_guard_px=internal_boundary_guard_px,
                )
                engrave_radius_px = int(engrave_search["selected_radius_px"])
            _, centerline_connection_report = _engraving_connection_info(engrave_centerline, region_img)
            _, open_connection_report = _engraving_connection_info(engrave_mask, region_img)
            centerline_connection_report["required_internal_components"] = required_internal_components
            centerline_connection_report["required_open_components"] = required_open_components
            centerline_connection_report["pass"] = bool(
                int(centerline_connection_report["internal_components"]) >= required_internal_components
                and int(centerline_connection_report["open_components"]) >= required_open_components
            )
            open_connection_report["required_open_components"] = required_open_components
            open_connection_report["pass"] = bool(
                int(open_connection_report["open_components"]) >= required_open_components
            )
            safe_band_report["engraving"] = {
                "source": "stage4_voronoi_boundaries",
                "engrave_radius_px": int(engrave_radius_px),
                "centerline_pixels": int(np.count_nonzero(keep4)),
                "branchless_centerline_pixels": int(np.count_nonzero(engrave_centerline)),
                "engrave_pixels": int(np.count_nonzero(engrave_mask)),
                "protect_band_overlap_pixels": int(np.count_nonzero(engrave_mask & skel_d)),
                "skeleton_overlap_pixels": int(np.count_nonzero(engrave_mask & skel)),
                "width_search": engrave_search,
                "branch_pruning": branchless_report,
                "centerline_support_filter": centerline_support_report,
                "classified_centerline_components": classified_centerline_components,
                "internal_boundary_guard_source_px": float(args.voronoi_engrave_internal_boundary_guard_px),
                "internal_boundary_guard_canvas_px": int(internal_boundary_guard_px),
                "centerline_connection": centerline_connection_report,
                "open_connection": open_connection_report,
            }
            protect_band_reports.append(safe_band_report)
            (ldir / "12_voronoi_safe_report.json").write_text(
                json.dumps(safe_band_report, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            safe_debug = np.full((int(args.canvas), int(args.canvas), 3), 255, dtype=np.uint8)
            safe_debug[region_img] = np.array([225, 225, 225], dtype=np.uint8)
            safe_debug[skel_d] = np.array([0, 0, 0], dtype=np.uint8)
            safe_debug[skel] = np.array([255, 0, 80], dtype=np.uint8)
            Image.fromarray(safe_debug, mode="RGB").save(ldir / "12_voronoi_safe_protect_band.png")
            engrave_overlay = np.full((int(args.canvas), int(args.canvas), 3), 255, dtype=np.uint8)
            engrave_overlay[region_img] = np.array([242, 215, 221], dtype=np.uint8)
            engrave_overlay[engrave_mask] = np.array([255, 0, 0], dtype=np.uint8)
            engrave_overlay[skel] = np.array([0, 0, 0], dtype=np.uint8)
            Image.fromarray(engrave_overlay, mode="RGB").save(ldir / "12b_stage4_red_lines_thickened.png")
            engraved = np.full((int(args.canvas), int(args.canvas), 3), 255, dtype=np.uint8)
            engraved[region_img] = np.array([30, 30, 30], dtype=np.uint8)
            engraved[engrave_mask] = np.array([255, 255, 255], dtype=np.uint8)
            Image.fromarray(engraved, mode="RGB").save(ldir / "13_direct_engrave_preview.png")
            case_log.append(
                f"voronoi_safe pass={int(bool(safe_band_report['pass']))} "
                f"alpha={float(safe_band_report['selected_alpha']):.3f} "
                f"interval={safe_band_report['safe_alpha_interval']} median_r={int(dilate_px)}"
            )
            if bool(args.protect_band_only):
                s, tx, ty = _layout_transform(region, Ps, int(args.canvas), int(args.pad))
                protect_band_src = _project_canvas_mask_to_source(skel_d, H, W, s, tx, ty)
                protect_band_masks[f"protect_band_edge_{idx:03d}"] = protect_band_src.astype(np.uint8)
                engrave_src = _project_canvas_mask_to_source(engrave_mask, H, W, s, tx, ty)
                engrave_masks[f"engrave_edge_{idx:03d}"] = engrave_src.astype(np.uint8)
                _write_case_debug_log(ldir / "debug_log.txt", case_log)
                _progress(f"[case] idx={idx:03d} ch={safe_ch} protect-band-only done")
                rendered_count += 1
                continue
        elif str(args.protect_band_mode) == "adaptive":
            cycle_band = _adaptive_protect_band_mask(
                cycle_skel,
                region_img,
                local_scale=float(args.protect_band_local_scale) * float(args.protect_band_cycle_scale),
            )
            open_tangent = _skeleton_tangent_map(open_skel) if np.any(open_skel) else None
            if prefer_straight_mainline:
                open_band = _adaptive_protect_band_mask(
                    open_skel,
                    region_img,
                    local_scale=float(args.protect_band_local_scale) * float(args.protect_band_open_scale),
                    tangent_scale=float(args.protect_band_straight_tangent_scale),
                    normal_scale=float(args.protect_band_straight_normal_scale),
                    tangent_map=open_tangent,
                )
            else:
                open_band = _adaptive_protect_band_mask(
                    open_skel,
                    region_img,
                    local_scale=float(args.protect_band_local_scale) * float(args.protect_band_open_scale),
                )
            skel_d = (cycle_band | open_band) & region_img
            cycle_skel_d = cycle_band & region_img
        else:
            if bool(args.legacy_bilateral_width) and args.skel_dialate_r is not None:
                tangent_all = _skeleton_tangent_map(skel)
                skel_d = _legacy_compensated_band_mask(
                    skel,
                    region_img,
                    base_radius_px=float(dilate_px),
                    tangent_map=tangent_all,
                    comp_ratio=float(args.legacy_bilateral_comp_ratio),
                    cap_ratio=float(args.legacy_bilateral_cap_ratio),
                )
                tangent_cycle = _skeleton_tangent_map(cycle_skel) if np.any(cycle_skel) else tangent_all
                cycle_skel_d = _legacy_compensated_band_mask(
                    cycle_skel,
                    region_img,
                    base_radius_px=float(dilate_px),
                    tangent_map=tangent_cycle,
                    comp_ratio=float(args.legacy_bilateral_comp_ratio),
                    cap_ratio=float(args.legacy_bilateral_cap_ratio),
                )
                case_log.append(
                    f"legacy_bilateral_comp base_radius={float(dilate_px):.2f} comp_ratio={float(args.legacy_bilateral_comp_ratio):.2f} "
                    f"cap_ratio={float(args.legacy_bilateral_cap_ratio):.2f}"
                )
            else:
                skel_d = _dilate(skel, dilate_px)
                cycle_skel_d = _dilate(cycle_skel, dilate_px) & region_img
        skel_d_bnd = _binary_boundary(skel_d)
        erased_endpoints11, erased_holes11 = _detect_letter_skeleton_thickest_losses(Ps_protect_canvas, E, skel, skel_d, region_img)
        img11 = _render_letter_skeleton_thickest_losses(img1, skel_d, erased_endpoints11, erased_holes11)
        img11.save(ldir / "11_letter_skeleton_thickest_losses.png")
        keep5 = np.zeros_like(boundary_all, dtype=bool)
        for pm in pair_masks.values():
            lbl, ncomp = _connected_components_4(pm)
            for cid in range(ncomp):
                cm = lbl == cid
                if str(args.protect_keep5_mode) == "soft":
                    denom = max(1, int(np.count_nonzero(cm)))
                    boundary_hit_ratio = float(np.count_nonzero(cm & skel_d_bnd)) / float(denom)
                    outside_ratio = float(np.count_nonzero(cm & (~skel_d))) / float(denom)
                    if boundary_hit_ratio > float(args.protect_keep5_boundary_hit_max_ratio):
                        continue
                    if outside_ratio < float(args.protect_keep5_outside_min_ratio):
                        continue
                else:
                    if np.any(cm & skel_d_bnd):
                        continue
                    if not np.any(cm & (~skel_d)):
                        continue
                keep5 |= cm
        img5 = _render_boundary_on_base(base_img=img2, boundary_mask=keep5, boundary_color=voronoi_region_color)
        img5_np = np.asarray(img5.convert("RGB"), dtype=np.uint8).copy()
        img5_np[skel_d] = np.asarray(skel_color, dtype=np.uint8)
        Image.fromarray(img5_np, mode="RGB").save(ldir / "5_voronoi_boundaries_no_dilated_skeleton_boundary_cross.png")
        _progress(f"[stage] idx={idx:03d} ch={safe_ch} stage=5 done keep4_pixels={int(np.count_nonzero(keep4))} keep5_pixels={int(np.count_nonzero(keep5))}")

        _progress(f"[stage] idx={idx:03d} ch={safe_ch} stage=7 start prefer_straight={int(prefer_straight_mainline)}")
        line7 = _component_mainline_mask(keep5, region_mask=region_img, prefer_straight=prefer_straight_mainline, debug_log=case_log)
        img7_np = np.asarray(img5.convert("RGB"), dtype=np.uint8).copy()
        img7_np[line7] = np.asarray(skel_color, dtype=np.uint8)
        Image.fromarray(img7_np, mode="RGB").save(ldir / "7_voronoi_branches_pruned_to_single_line.png")
        _progress(f"[stage] idx={idx:03d} ch={safe_ch} stage=7 done line7_pixels={int(np.count_nonzero(line7))}")

        _progress(f"[stage] idx={idx:03d} ch={safe_ch} stage=8a_9 start")
        region_bnd = _binary_boundary(region_img)
        topo_cycle_mask, topo_open_mask = _pair_topology_source_masks(pair_masks, cycle_node_mask, region_img.shape)
        img8a = _render_pair_topology_debug(
            img2,
            cycle_mask=topo_cycle_mask,
            open_mask=topo_open_mask,
            skeleton_mask=skel_d,
            skel_color=skel_color,
        )
        img8a.save(ldir / "8a_voronoi_pair_topology_cycle_vs_open.png")
        keep9_raw = _prune_region_skeleton_clusters(
            keep5,
            region_bnd,
            pair_masks,
            cycle_node_mask,
            region_mask=region_img,
            prefer_straight=prefer_straight_mainline,
            debug_log=case_log,
        )
        endpoint_mask9 = _graph_endpoint_canvas_mask(Ps_canvas, E, keep9_raw.shape, r=6, region_img=region_img)
        endpoint_owner_ids9 = _endpoint_owner_ids(owner_img, region_img, endpoint_mask9)
        endpoint_region_segs9 = _extract_endpoint_region_line_segments(pair_masks, endpoint_owner_ids9)
        keep9, seg9_branchless, seg9_branchless_debug = _filter_branchless_segments_by_region_count(
            keep9_raw,
            pair_masks,
            cycle_node_mask=cycle_node_mask,
            min_region_segments_to_keep=3,
            endpoint_region_segs=endpoint_region_segs9,
            debug_log=case_log,
        )
        keep9 = _ensure_hole_branchless_segments(keep9, seg9_branchless, cycle_skel_d)
        case_log.append(
            f"stage9_summary keep5_pixels={int(np.count_nonzero(keep5))} keep9_raw_pixels={int(np.count_nonzero(keep9_raw))} "
            f"keep9_pixels={int(np.count_nonzero(keep9))} endpoint_region_seg_count={int(len(endpoint_region_segs9))}"
        )
        img9_np = np.full((int(args.canvas), int(args.canvas), 3), 255, dtype=np.uint8)
        img9_np[keep5] = np.array([160, 160, 160], dtype=np.uint8)
        img9_np[keep9] = np.asarray(voronoi_region_color, dtype=np.uint8)
        img9_np[skel_d] = np.asarray(skel_color, dtype=np.uint8)
        Image.fromarray(img9_np, mode="RGB").save(ldir / "9_voronoi_clusters_pruned_with_boundary_rule.png")

        img9_branchless = _render_segment_debug(keep5, seg9_branchless_debug, skeleton_mask=skel_d, skel_color=skel_color)
        img9_branchless.save(ldir / "9b_voronoi_chain_branchless_segments_debug.png")

        seg9 = _extract_region_line_segments(keep9, pair_masks)
        img9_seg = _render_region_segment_count_debug(
            keep5,
            seg9,
            seg9_branchless_debug,
            keep9,
            skeleton_mask=skel_d,
            skel_color=skel_color,
        )
        img9_seg.save(ldir / "9c_voronoi_chain_region_segments_debug.png")

        img9d = _render_endpoint_hit_count_debug(img2, seg9_branchless_debug, skeleton_mask=skel_d, skel_color=skel_color)
        img9d.save(ldir / "9d_voronoi_chain_endpoint_hit_count_debug.png")

        img9e = _render_endpoint_hit_segments_debug(keep5, seg9_branchless_debug, skeleton_mask=skel_d, skel_color=skel_color)
        img9e.save(ldir / "9e_voronoi_chain_endpoint_hit_segments_debug.png")
        _progress(
            f"[stage] idx={idx:03d} ch={safe_ch} stage=9 done keep9_raw_pixels={int(np.count_nonzero(keep9_raw))} "
            f"keep9_pixels={int(np.count_nonzero(keep9))} branchless={len(seg9_branchless_debug)}"
        )
        if bool(args.render_9c_svg):
            _progress(f"[stage] idx={idx:03d} ch={safe_ch} stage=9c_svg start")
            _render_9c_svg(
                ldir / "9c_voronoi_chain_region_segments_debug.svg",
                canvas_wh=int(args.canvas),
                owner_img=owner_img,
                region_img=region_img,
                Ps_canvas=Ps_protect_canvas,
                E=E,
                keep9=keep9,
                letter_skel_color=svg_letter_skeleton_color,
                letter_skel_width=float(args.svg_letter_skeleton_width),
                voronoi_region_color=svg_voronoi_region_color,
                voronoi_alpha_min=float(args.svg_voronoi_alpha_min),
                voronoi_alpha_max=float(args.svg_voronoi_alpha_max),
                keep9_color=svg_keep9_color,
                keep9_width=float(args.svg_keep9_width),
            )
            _progress(f"[stage] idx={idx:03d} ch={safe_ch} stage=9c_svg done")

        _progress(f"[stage] idx={idx:03d} ch={safe_ch} stage=10 start")
        region10_dilate_px = int(dilate_px)
        if args.region10_dilate_px is not None:
            region10_dilate_px = max(0, int(args.region10_dilate_px))
        elif args.region10_dilate_r is not None:
            if args.skel_dialate_r is None:
                region10_dilate_px = max(0, int(round(float(dilate_px) * float(args.region10_dilate_r))))
            else:
                region10_dilate_px = max(0, int(round(float(r) * float(args.region10_dilate_r))))

        keep9_d = _dilate(keep9, region10_dilate_px) & region_img
        if str(args.region10_cut_mode) == "soft" and str(args.protect_band_mode) == "adaptive":
            cycle_clear = _adaptive_protect_band_mask(
                cycle_skel,
                region_img,
                local_scale=float(args.protect_band_local_scale) * float(args.protect_band_cycle_scale) * float(args.region10_clear_local_scale),
            )
            open_tangent = _skeleton_tangent_map(open_skel) if np.any(open_skel) else None
            if prefer_straight_mainline:
                open_clear = _adaptive_protect_band_mask(
                    open_skel,
                    region_img,
                    local_scale=float(args.protect_band_local_scale) * float(args.protect_band_open_scale) * float(args.region10_clear_local_scale),
                    tangent_scale=float(args.protect_band_straight_tangent_scale),
                    normal_scale=float(args.protect_band_straight_normal_scale),
                    tangent_map=open_tangent,
                )
            else:
                open_clear = _adaptive_protect_band_mask(
                    open_skel,
                    region_img,
                    local_scale=float(args.protect_band_local_scale) * float(args.protect_band_open_scale) * float(args.region10_clear_local_scale),
                )
            clear_mask = (cycle_clear | open_clear) & region_img
            region10_mask = keep9_d & (~clear_mask)
        else:
            region10_mask = keep9_d & (~skel_d)
        case_log.append(
            f"stage10 region10_dilate_px={int(region10_dilate_px)} keep9_d_pixels={int(np.count_nonzero(keep9_d))} "
            f"region10_pixels={int(np.count_nonzero(region10_mask))} skel_d_pixels={int(np.count_nonzero(skel_d))}"
        )
        if str(letter_ch).lower() == 'w' and (not np.any(region10_mask)):
            keep9b = _segment_list_union_mask(seg9_branchless, keep9.shape)
            if np.any(keep9b):
                keep9b_d = _dilate(keep9b, region10_dilate_px) & region_img
                region10_mask = keep9b_d & (~skel_d)
                print(f"[log] idx={idx:03d} ch={safe_ch} stage=10 fallback_to_9b=1")
        img10_np = np.asarray(img5.convert("RGB"), dtype=np.uint8).copy()
        img10_np[region10_mask] = np.array([160, 160, 160], dtype=np.uint8)
        Image.fromarray(img10_np, mode="RGB").save(ldir / "10_dilated_remaining_skeleton_region_gray.png")
        _progress(f"[stage] idx={idx:03d} ch={safe_ch} stage=10 done region10_pixels={int(np.count_nonzero(region10_mask))}")

        # 8_: replay only the Voronoi pair-keys that appear in std template (0_debug).
        keep8 = np.zeros_like(boundary_all, dtype=bool)
        for keym, pm in pair_masks.items():
            km = (int(min(keym[0], keym[1])), int(max(keym[0], keym[1])))
            if km not in std_pair_keys:
                continue
            lblm, ncompm = _connected_components_4(pm)
            for cidm in range(ncompm):
                cm = lblm == cidm
                if np.any(cm & skel_d_bnd):
                    continue
                if not np.any(cm & (~skel_d)):
                    continue
                keep8 |= cm
        img8_np = np.asarray(img5.convert("RGB"), dtype=np.uint8).copy()
        # dim all keep5 lines first
        img8_np[keep5] = np.array([160, 160, 160], dtype=np.uint8)
        # highlight template-present subset
        img8_np[keep8] = np.asarray(voronoi_region_color, dtype=np.uint8)
        img8_np[skel_d] = np.asarray(skel_color, dtype=np.uint8)
        Image.fromarray(img8_np, mode="RGB").save(ldir / "8_voronoi_lines_present_in_std_template.png")

        hull_mask = _component_hulls_mask(keep5)
        hull_mask = hull_mask & (~skel_d)

        img6_np = np.asarray(img5.convert("RGB"), dtype=np.uint8).copy()
        img6_np[hull_mask] = np.array([160, 160, 160], dtype=np.uint8)
        Image.fromarray(img6_np, mode="RGB").save(ldir / "6_convex_hulls_of_red_segments_gray.png")

        s, tx, ty = _layout_transform(region, Ps, int(args.canvas), int(args.pad))
        hull_mask_src = _project_canvas_mask_to_source(hull_mask, H, W, s, tx, ty)
        forbid_masks[f"forbid_edge_{idx:03d}"] = hull_mask_src.astype(np.uint8)
        region10_mask_src = _project_canvas_mask_to_source(region10_mask, H, W, s, tx, ty)
        region10_masks[f"region10_edge_{idx:03d}"] = region10_mask_src.astype(np.uint8)
        if str(args.protect_band_mode) == "voronoi_safe":
            protect_band_src = _project_canvas_mask_to_source(skel_d, H, W, s, tx, ty)
            protect_band_masks[f"protect_band_edge_{idx:03d}"] = protect_band_src.astype(np.uint8)
            engrave_src = _project_canvas_mask_to_source(engrave_mask, H, W, s, tx, ty)
            engrave_masks[f"engrave_edge_{idx:03d}"] = engrave_src.astype(np.uint8)
        _write_case_debug_log(ldir / "debug_log.txt", case_log)
        _progress(f"[case] idx={idx:03d} ch={safe_ch} done")
        rendered_count += 1

    forbid_npz = out_dir / "forbid_hulls_masks.npz"
    if len(forbid_masks) > 0:
        np.savez_compressed(forbid_npz, **forbid_masks)
        print(f"[done] forbid_npz={forbid_npz}")
    if rendered_count == 0:
        suffix = []
        if args.only_idx is not None:
            suffix.append(f"only_idx={int(args.only_idx):03d}")
        if args.only_char is not None:
            suffix.append(f"only_char={args.only_char}")
        extra = " " + " ".join(suffix) if len(suffix) > 0 else ""
        print(f"[warn] no glyph rendered{extra}")

    region10_npz = out_dir / "region10_dilated_remaining_skeleton_masks.npz"
    if len(region10_masks) > 0:
        np.savez_compressed(region10_npz, **region10_masks)
        print(f"[done] region10_npz={region10_npz}")
    if len(protect_band_masks) > 0:
        protect_band_npz = out_dir / "voronoi_safe_protect_band_masks.npz"
        engrave_npz = out_dir / "voronoi_stage4_engrave_masks.npz"
        np.savez_compressed(protect_band_npz, **protect_band_masks)
        np.savez_compressed(engrave_npz, **engrave_masks)
        report_by_idx = {int(rec["idx"]): rec for rec in protect_band_reports}
        source_union = np.zeros((H, W), dtype=bool)
        source_overlap_pixels = 0
        source_validation_pass = True
        for key, mask_u8 in protect_band_masks.items():
            idx = int(key.rsplit("_", 1)[-1])
            rec = report_by_idx[idx]
            source_mask = np.asarray(mask_u8, dtype=bool)
            source_region = region_labels == int(rec["region_id"])
            effective_source_mask = source_mask & source_region
            overlap_pixels = int(np.count_nonzero(source_union & effective_source_mask))
            source_union |= effective_source_mask
            source_overlap_pixels += overlap_pixels
            outside_region_pixels = int(np.count_nonzero(source_mask & (~source_region)))
            source_topology = _mask_topology_signature(source_mask)
            expected = rec["graph_topology"]
            source_pass = bool(
                int(source_topology["components"]) == int(expected["components"])
                and int(source_topology["holes"]) == int(expected["cycles"])
            )
            rec["source_export"] = {
                "pass": source_pass,
                "pixels": int(np.count_nonzero(source_mask)),
                "overlap_pixels": overlap_pixels,
                "outside_region_pixels": outside_region_pixels,
                "topology": source_topology,
            }
            source_validation_pass = bool(source_validation_pass and source_pass)
        engrave_union = np.zeros((H, W), dtype=bool)
        engrave_overlap_pixels = 0
        engrave_validation_pass = True
        for key, mask_u8 in engrave_masks.items():
            idx = int(key.rsplit("_", 1)[-1])
            rec = report_by_idx[idx]
            engrave_mask_src = np.asarray(mask_u8, dtype=bool)
            protect_mask_src = np.asarray(protect_band_masks[f"protect_band_edge_{idx:03d}"], dtype=bool)
            overlap_pixels = int(np.count_nonzero(engrave_union & engrave_mask_src))
            engrave_union |= engrave_mask_src
            engrave_overlap_pixels += overlap_pixels
            outside_region_pixels = int(np.count_nonzero(engrave_mask_src & (region_labels != int(rec["region_id"]))))
            protect_overlap_pixels = int(np.count_nonzero(engrave_mask_src & protect_mask_src))
            source_region = region_labels == int(rec["region_id"])
            source_region_boundary = _dilate(_binary_boundary(source_region), 1)
            source_labels, source_component_count = _connected_components_8(engrave_mask_src)
            closed_component_count = 0
            for component_id in range(int(source_component_count)):
                if not np.any((source_labels == int(component_id)) & source_region_boundary):
                    closed_component_count += 1
            open_component_count = int(source_component_count) - int(closed_component_count)
            engrave_pass = bool(
                np.any(engrave_mask_src)
                and overlap_pixels == 0
                and outside_region_pixels == 0
                and protect_overlap_pixels == 0
                and open_component_count >= int(
                    rec.get("engraving", {}).get("open_connection", {}).get("required_open_components", 1)
                )
            )
            rec["engrave_source_export"] = {
                "pass": engrave_pass,
                "pixels": int(np.count_nonzero(engrave_mask_src)),
                "overlap_pixels": overlap_pixels,
                "outside_region_pixels": outside_region_pixels,
                "protect_band_overlap_pixels": protect_overlap_pixels,
                "component_count": int(source_component_count),
                "open_component_count": int(open_component_count),
                "closed_component_count": int(closed_component_count),
            }
            engrave_validation_pass = bool(engrave_validation_pass and engrave_pass)
        protect_summary = {
            "mode": "voronoi_safe",
            "pass": bool(
                len(protect_band_reports) > 0
                and all(bool(rec.get("pass", False)) for rec in protect_band_reports)
                and all(bool(rec.get("engraving", {}).get("width_search", {}).get("pass", False)) for rec in protect_band_reports)
                and all(bool(rec.get("engraving", {}).get("branch_pruning", {}).get("pass", False)) for rec in protect_band_reports)
                and all(bool(rec.get("engraving", {}).get("centerline_connection", {}).get("pass", False)) for rec in protect_band_reports)
                and all(bool(rec.get("engraving", {}).get("open_connection", {}).get("pass", False)) for rec in protect_band_reports)
                and source_validation_pass
                and engrave_validation_pass
            ),
            "letter_count": int(len(protect_band_reports)),
            "source_overlap_pixels": int(source_overlap_pixels),
            "source_validation_pass": bool(source_validation_pass),
            "engrave_overlap_pixels": int(engrave_overlap_pixels),
            "engrave_validation_pass": bool(engrave_validation_pass),
            "letters": protect_band_reports,
            "protect_band_npz": str(protect_band_npz),
            "engrave_npz": str(engrave_npz),
        }
        (out_dir / "voronoi_safe_summary.json").write_text(
            json.dumps(protect_summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"[done] protect_band_npz={protect_band_npz}")
        print(f"[done] engrave_npz={engrave_npz} pass={int(protect_summary['pass'])}")
    print(f"[done] out_dir={out_dir}")


if __name__ == "__main__":
    main()
