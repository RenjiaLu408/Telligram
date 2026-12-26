#!/usr/bin/env python3
import argparse
import json
import shutil
import sys
import math
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, ImageDraw
from scipy import ndimage as ndi


def parse_args():
    ap = argparse.ArgumentParser(description='Guarded erosion for all letters from mask+skel+region labels npz.')
    ap.add_argument('--mask', required=True, type=str)
    ap.add_argument('--skel-npz', required=True, type=str)
    ap.add_argument('--region-npz', required=True, type=str, help='expects key: labels')
    ap.add_argument('--forbid-mask-npz', type=str, default='', help='optional npz from render_letter_region_voronoi.py, keys like forbid_edge_000; nonzero means erase/forbid fill')
    ap.add_argument('--forbid-only-idx', type=str, default='', help='optional comma list of edge indices to apply forbid mask, e.g. 3,7,12')
    ap.add_argument('--only-no-region', action=argparse.BooleanOptionalAction, default=False,
                    help='When forbid mask is enabled, keep each disconnected forbid region only if current dilated letter fill covers at least 90% of that region.')
    ap.add_argument('--export-rx-guarded', action=argparse.BooleanOptionalAction, default=True, help='export ranked guarded outputs (rX_...). set --no-export-rx-guarded to disable')
    ap.add_argument('--out-dir', required=True, type=str)
    ap.add_argument('--clean', action='store_true',
                    help='clear --out-dir before running; abort if any .py file exists inside it')
    ap.add_argument('--t-list', type=str, default='1,2,3,4,5,6,7,8,9,10,12,14')
    ap.add_argument('--shrink-list', type=str, default='1.0,0.9,0.8,0.7,0.6,0.5,0.4,0.3,0.2,0.1')
    ap.add_argument('--shrink-range', nargs=3, type=float, action='append', default=None, metavar=('START', 'END', 'STEP'),
                    help='Repeatable shrink range group. Each group is a closed interval [START, END] sampled every STEP. STEP should be positive; direction is inferred from START/END.')
    ap.add_argument('--topk', type=int, default=5)
    ap.add_argument('--min-removed-ratio', type=float, default=0.005,
                    help='Top-k only from candidates with removed_ratio >= this threshold; fallback to all if none.')
    ap.add_argument('--include-pure-shrink', action=argparse.BooleanOptionalAction, default=True,
                    help='Include pure distance-threshold shrink candidates in joint ranking.')
    ap.add_argument('--pure-shrink-mode', type=str, default='edt', choices=['edt', 'radius_field', 'sdf'],
                    help='Pure-shrink candidate generator: edt=distance-threshold on skeleton EDT; radius_field=continuous radius-field rendering with scaled per-node radii.')
    ap.add_argument('--sdf-topology-limit-enable', action=argparse.BooleanOptionalAction, default=True,
                    help='In pure sdf mode, auto-grow from shrink=0.1 until topology is about to change; export max-safe thick result.')
    ap.add_argument('--sdf-topology-max-shrink', type=float, default=6.0,
                    help='Upper bound of shrink factor when searching topology-safe thickening in sdf mode.')
    ap.add_argument('--sdf-topology-step', type=float, default=0.05,
                    help='Step of shrink factor when searching topology-safe thickening in sdf mode.')
    ap.add_argument('--tangent-extend-enable', action=argparse.BooleanOptionalAction, default=False,
                    help='In pure radius_field mode, extend endpoint branches along tangent before region clipping.')
    ap.add_argument('--tangent-extend-scale', type=float, default=1.2,
                    help='Endpoint tangent extension length multiplier against local radius in pure radius_field mode.')
    ap.add_argument('--tangent-extend-max-px', type=float, default=6.0,
                    help='Absolute cap (px, base grid) for endpoint tangent extension length.')
    ap.add_argument('--topology-guard-enable', action=argparse.BooleanOptionalAction, default=False,
                    help='In pure radius_field mode, force-preserve endpoint seeds to avoid branch wipe-out.')
    ap.add_argument('--keep-r-ratio', type=float, default=0.28)
    ap.add_argument('--anchor-r', type=float, default=1.2)
    ap.add_argument('--endpoint-json', type=str, default='', help='optional endpoint summary json with endpoint_xy_target')
    ap.add_argument('--endpoint-erode-r', type=float, default=10.0)
    ap.add_argument('--endpoint-shrink-enable', action=argparse.BooleanOptionalAction, default=True,
                    help='Iteratively shrink endpoint-neighborhood radii to avoid sticky endpoint fusion.')
    ap.add_argument('--endpoint-shrink-max-iters', type=int, default=20)
    ap.add_argument('--endpoint-shrink-far-hops', type=int, default=10,
                    help='Legacy absolute hop threshold fallback.')
    ap.add_argument('--endpoint-shrink-far-ratio', type=float, default=0.55,
                    help='Graph-distance ratio threshold in [0,1]. far if D(i,j)/D_max >= this value.')
    ap.add_argument('--endpoint-shrink-near-ratio', type=float, default=0.95)
    ap.add_argument('--endpoint-shrink-neighbor-hops', type=int, default=3)
    ap.add_argument('--endpoint-shrink-alpha', type=float, default=0.18)
    ap.add_argument('--junction-taper-enable', action=argparse.BooleanOptionalAction, default=False,
                    help='Enable branch-aware radius taper: keep smaller radius near junctions then gradually increase toward endpoints.')
    ap.add_argument('--junction-taper-cap-ratio', type=float, default=0.55,
                    help='Radius cap ratio at/near junctions when junction taper is enabled.')
    ap.add_argument('--junction-taper-gamma', type=float, default=1.8,
                    help='Growth curve exponent from junction to endpoint. >1 means slower growth near junction.')
    ap.add_argument('--junction-taper-min-radius', type=float, default=0.25,
                    help='Minimum allowed node radius after junction taper.')
    ap.add_argument('--hollow-fix-enable', action=argparse.BooleanOptionalAction, default=True,
                    help='Detect enclosed hollow and open a smooth channel by structured erosion.')
    ap.add_argument('--hollow-min-area', type=int, default=24)
    ap.add_argument('--hollow-max-holes', type=int, default=2)
    ap.add_argument('--hollow-channel-radius', type=int, default=1)
    ap.add_argument('--hollow-radius-iters', type=int, default=10)
    ap.add_argument('--hollow-radius-neighbor-hops', type=int, default=4)
    ap.add_argument('--hollow-radius-alpha', type=float, default=0.28)
    ap.add_argument('--endpoint-sep-iters', type=int, default=12,
                    help='Extra iterations for explicit endpoint overlap separation on base grid.')
    ap.add_argument('--endpoint-sep-alpha', type=float, default=0.22)
    ap.add_argument('--bg-thresh', type=int, default=127)
    ap.add_argument('--use-ocr-score', action=argparse.BooleanOptionalAction, default=True,
                    help='Use OCR semantic probability in ranking.')
    ap.add_argument('--ocr-weight-path', type=str,
                    default='/mnt/d/code/word2vg/saved_models/OCR/TPS-ResNet-BiLSTM-Attn-case-sensitive.pth')
    ap.add_argument('--ocr-score-weight', type=float, default=2.0,
                    help='Weight of OCR probability term in final score.')
    ap.add_argument('--ocr-device', type=str, default='cpu',
                    help='OCR inference device, e.g. cpu / cuda:0')
    ap.add_argument('--aggressive-axis-fit-enable', action=argparse.BooleanOptionalAction, default=False,
                    help='Aggressive fallback: for non i/l letters, try one-axis skeleton scaling to maximize fit in region.')
    ap.add_argument('--aggressive-axis-fit-exempt', type=str, default='i,l',
                    help='Comma-separated letters exempt from aggressive one-axis fitting.')
    ap.add_argument('--aggressive-axis-fit-max', type=float, default=1.9,
                    help='Max one-axis scale factor for aggressive fitting (>=1 only).')
    ap.add_argument('--aggressive-axis-fit-steps', type=int, default=12,
                    help='Number of factors sampled in [1.0, aggressive-axis-fit-max].')
    ap.add_argument('--aggressive-axis-fit-outside-penalty', type=float, default=0.65,
                    help='Penalty for foreground leaked outside region when selecting aggressive axis fit.')
    ap.add_argument('--convex-hull-fit-enable', action=argparse.BooleanOptionalAction, default=False,
                    help='Enable convex-hull one-way scaling/stretching fit in region.')
    ap.add_argument('--convex-hull-fit-exempt', type=str, default='i,l',
                    help='Comma-separated letters exempt from convex hull fitting.')
    ap.add_argument('--convex-hull-fit-max-x', type=float, default=1.9,
                    help='Max x stretch factor for convex hull fit (>=1 only).')
    ap.add_argument('--convex-hull-fit-max-y', type=float, default=1.9,
                    help='Max y stretch factor for convex hull fit (>=1 only).')
    ap.add_argument('--convex-hull-fit-steps-x', type=int, default=8,
                    help='Grid steps for x factor in [1, max-x].')
    ap.add_argument('--convex-hull-fit-steps-y', type=int, default=8,
                    help='Grid steps for y factor in [1, max-y].')
    ap.add_argument('--convex-hull-fit-outside-penalty', type=float, default=0.65,
                    help='Penalty for leaked pixels outside region when selecting convex hull fit.')
    ap.add_argument('--convex-hull-fit-allow-biaxial', action=argparse.BooleanOptionalAction, default=True,
                    help='Allow simultaneous x/y stretching in convex hull fit. If disabled, only one axis can exceed 1.')
    ap.add_argument('--long-chain-viz-enable', action=argparse.BooleanOptionalAction, default=False,
                    help='Export 0_xxx side-by-side long-chain visualization for each letter.')
    ap.add_argument('--long-chain-ratio-thr', type=float, default=0.35,
                    help='Mark chain as long if chain_len / total_edge_len >= this threshold.')
    ap.add_argument('--long-chain-min-len-px', type=float, default=14.0,
                    help='Absolute length threshold (in output-canvas pixels) for long chain highlighting.')
    return ap.parse_args()


def _format_shrink_tag(sh):
    s = f'{float(sh):.6f}'.rstrip('0')
    if s.endswith('.'):
        s += '0'
    return s.replace('-', 'm').replace('.', 'p')


def _expand_shrink_range(start, end, step):
    start = float(start)
    end = float(end)
    step = abs(float(step))
    if step <= 0.0:
        raise ValueError(f'shrink range step must be > 0, got {step}')

    direction = 1.0 if end >= start else -1.0
    step_signed = direction * step
    vals = []
    cur = start
    tol = max(1e-9, step * 1e-6)
    if direction > 0:
        while cur <= end + tol:
            vals.append(float(cur))
            cur += step_signed
    else:
        while cur >= end - tol:
            vals.append(float(cur))
            cur += step_signed

    if not vals or abs(vals[-1] - end) > tol:
        vals.append(float(end))
    return vals


def _collect_shrink_values(args):
    groups = []
    if args.shrink_range:
        groups = [(float(a), float(b), float(c)) for a, b, c in args.shrink_range]
    else:
        groups = [
            (1.0, 0.1, 0.1),
            (0.01, 0.09, 0.01),
            (1.1, 2.0, 0.1),
        ]

    vals = []
    seen = set()
    for start, end, step in groups:
        for v in _expand_shrink_range(start, end, step):
            if v <= 0.0:
                continue
            key = round(float(v), 8)
            if key in seen:
                continue
            seen.add(key)
            vals.append(float(v))
    return groups, vals


def _ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def _clean_out_dir(p: Path):
    if not p.exists():
        return
    if not p.is_dir():
        raise RuntimeError(f'--out-dir is not a directory: {p}')

    py_files = sorted(x for x in p.rglob('*.py') if x.is_file())
    if py_files:
        raise RuntimeError(f'refuse to clean --out-dir because python file exists: {py_files[0]}')

    for child in p.iterdir():
        if child.is_dir():
            shutil.rmtree(child)
        else:
            child.unlink()


def _to_jsonable(x):
    if isinstance(x, dict):
        return {str(k): _to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_to_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return [_to_jsonable(v) for v in x.tolist()]
    if isinstance(x, np.generic):
        return x.item()
    return x


def norm_edges(E, n):
    E = np.asarray(E, np.int32).reshape(-1, 2)
    ok = (E[:, 0] >= 0) & (E[:, 1] >= 0) & (E[:, 0] < n) & (E[:, 1] < n) & (E[:, 0] != E[:, 1])
    E = E[ok]
    if E.size == 0:
        return np.zeros((0, 2), np.int32)
    return np.unique(np.sort(E, axis=1), axis=0)


def _render_radius_field(P, E, R, H, W, min_radius=0.25):
    m = np.zeros((H, W), bool)
    R = np.maximum(np.asarray(R, dtype=np.float64), float(min_radius))
    if H <= 0 or W <= 0:
        return m
    for i in range(P.shape[0]):
        x, y = float(P[i, 0]), float(P[i, 1])
        r = float(R[i])
        if not (np.isfinite(x) and np.isfinite(y) and np.isfinite(r)):
            continue
        if r < 0.0:
            continue
        x0 = max(0, int(np.floor(x - r - 1)))
        x1 = min(W - 1, int(np.ceil(x + r + 1)))
        y0 = max(0, int(np.floor(y - r - 1)))
        y1 = min(H - 1, int(np.ceil(y + r + 1)))
        if x0 > x1 or y0 > y1:
            continue
        yy, xx = np.mgrid[y0:y1 + 1, x0:x1 + 1]
        m[y0:y1 + 1, x0:x1 + 1] |= ((xx - x) ** 2 + (yy - y) ** 2) <= r * r

    for a, b in E:
        ax, ay = float(P[a, 0]), float(P[a, 1])
        bx, by = float(P[b, 0]), float(P[b, 1])
        ra, rb = float(R[a]), float(R[b])
        if not (np.isfinite(ax) and np.isfinite(ay) and np.isfinite(bx) and np.isfinite(by) and np.isfinite(ra) and np.isfinite(rb)):
            continue
        rmax = max(ra, rb)
        if rmax < 0.0:
            continue
        x0 = max(0, int(np.floor(min(ax, bx) - rmax - 1)))
        x1 = min(W - 1, int(np.ceil(max(ax, bx) + rmax + 1)))
        y0 = max(0, int(np.floor(min(ay, by) - rmax - 1)))
        y1 = min(H - 1, int(np.ceil(max(ay, by) + rmax + 1)))
        if x0 > x1 or y0 > y1:
            continue
        yy, xx = np.mgrid[y0:y1 + 1, x0:x1 + 1]
        vx, vy = bx - ax, by - ay
        vv = vx * vx + vy * vy
        if vv < 1e-10:
            hit = ((xx - ax) ** 2 + (yy - ay) ** 2) <= rmax * rmax
        else:
            t = ((xx - ax) * vx + (yy - ay) * vy) / vv
            t = np.clip(t, 0, 1)
            px = ax + t * vx
            py = ay + t * vy
            rt = ra + t * (rb - ra)
            hit = ((xx - px) ** 2 + (yy - py) ** 2) <= rt * rt
        m[y0:y1 + 1, x0:x1 + 1] |= hit
    return m


def render(P, E, R, H, W):
    return _render_radius_field(P, E, R, H, W, min_radius=0.25)


def _filter_forbid_mask_by_fill(forbid_mask, fill_mask, region_mask, keep_ratio=0.90, cover_dilate_px=1):
    forbid_mask = np.asarray(forbid_mask, dtype=bool) & np.asarray(region_mask, dtype=bool)
    if not np.any(forbid_mask):
        return np.zeros_like(forbid_mask, dtype=bool), []
    fill_mask = np.asarray(fill_mask, dtype=bool) & np.asarray(region_mask, dtype=bool)
    keep_ratio = float(np.clip(keep_ratio, 0.0, 1.0))
    if int(cover_dilate_px) > 0:
        fill_mask = ndi.binary_dilation(
            fill_mask,
            structure=ndi.generate_binary_structure(2, 2),
            iterations=int(cover_dilate_px),
        ) & np.asarray(region_mask, dtype=bool)
    lbl, nc = ndi.label(forbid_mask, structure=ndi.generate_binary_structure(2, 2))
    out = np.zeros_like(forbid_mask, dtype=bool)
    logs = []
    for c in range(1, int(nc) + 1):
        comp = (lbl == c)
        denom = int(np.sum(comp))
        if denom <= 0:
            continue
        covered = int(np.sum(comp & fill_mask))
        ratio = float(covered) / float(denom)
        keep = bool(ratio >= keep_ratio)
        ys, xs = np.where(comp)
        logs.append({
            'component_id': int(c),
            'area_px': int(denom),
            'covered_px': int(covered),
            'coverage_ratio': float(ratio),
            'keep': bool(keep),
            'bbox_xyxy': [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
        })
        if keep:
            out |= comp
    return out, logs


def _compute_forbid_coverage_for_candidate(raw_forbid_mask, fill_mask, region_mask, idx, letter_ch, source_key, tag, only_no_region, keep_ratio=0.90, cover_dilate_px=1):
    raw_forbid_mask = np.asarray(raw_forbid_mask, dtype=bool) & np.asarray(region_mask, dtype=bool)
    if not np.any(raw_forbid_mask):
        return np.zeros_like(raw_forbid_mask, dtype=bool), {
            'idx': int(idx),
            'char': letter_ch,
            'tag': str(tag),
            'source_key': str(source_key),
            'enabled': bool(only_no_region),
            'keep_ratio_threshold': float(keep_ratio),
            'cover_dilate_px': int(cover_dilate_px),
            'selected_component_count': 0,
            'kept_component_count': 0,
            'components': [],
        }
    if bool(only_no_region):
        sel_mask, comps = _filter_forbid_mask_by_fill(raw_forbid_mask, fill_mask, region_mask, keep_ratio=keep_ratio, cover_dilate_px=cover_dilate_px)
    else:
        lbl, nc = ndi.label(raw_forbid_mask, structure=ndi.generate_binary_structure(2, 2))
        sel_mask = raw_forbid_mask.copy()
        comps = []
        for c in range(1, int(nc) + 1):
            comp = (lbl == c)
            ys, xs = np.where(comp)
            if xs.size == 0:
                continue
            comps.append({
                'component_id': int(c),
                'area_px': int(np.sum(comp)),
                'covered_px': int(np.sum(comp)),
                'coverage_ratio': 1.0,
                'keep': True,
                'bbox_xyxy': [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
            })
    log = {
        'idx': int(idx),
        'char': letter_ch,
        'tag': str(tag),
        'source_key': str(source_key),
        'enabled': bool(only_no_region),
        'keep_ratio_threshold': float(keep_ratio),
        'cover_dilate_px': int(cover_dilate_px),
        'selected_component_count': int(len(comps)),
        'kept_component_count': int(sum(1 for x in comps if bool(x.get('keep', False)))),
        'components': comps,
    }
    return sel_mask, log


def _endpoint_indices(n, E):
    deg = np.zeros((int(n),), dtype=np.int32)
    for a, b in E:
        a = int(a); b = int(b)
        if 0 <= a < n and 0 <= b < n and a != b:
            deg[a] += 1
            deg[b] += 1
    return np.where(deg == 1)[0]


def _tangent_extension_mask(P, E, R, H, W, sh, scale=1.2, max_px=6.0):
    n = len(P)
    if n <= 1:
        return np.zeros((H, W), dtype=bool)
    adj = [[] for _ in range(n)]
    for a, b in E:
        a = int(a); b = int(b)
        if 0 <= a < n and 0 <= b < n and a != b:
            adj[a].append(b)
            adj[b].append(a)
    out = np.zeros((H, W), dtype=bool)
    eps = _endpoint_indices(n, E)
    for i in eps:
        if len(adj[int(i)]) != 1:
            continue
        j = int(adj[int(i)][0])
        pi = np.asarray(P[int(i)], dtype=np.float64)
        pj = np.asarray(P[j], dtype=np.float64)
        v = pi - pj
        nv = float(np.linalg.norm(v))
        if nv < 1e-9:
            continue
        u = v / nv
        ri = float(np.asarray(R, dtype=np.float64)[int(i)])
        ext = float(min(max_px, max(0.0, scale) * max(0.0, float(sh)) * max(0.0, ri)))
        if ext <= 1e-6:
            continue
        p1 = pi + ext * u
        rr = max(0.0, float(sh) * ri)
        seg = _render_radius_field(np.asarray([pi, p1], dtype=np.float64), [(0, 1)], np.asarray([rr, rr], dtype=np.float64), H, W, min_radius=0.0)
        out |= seg
    return out


def _endpoint_seed_mask(P, E, H0, W0, H, W):
    out = np.zeros((H, W), dtype=bool)
    sx = float(W) / max(1.0, float(W0))
    sy = float(H) / max(1.0, float(H0))
    eps = _endpoint_indices(len(P), E)
    for i in eps:
        x = int(np.clip(round(float(P[int(i), 0]) * sx), 0, W - 1))
        y = int(np.clip(round(float(P[int(i), 1]) * sy), 0, H - 1))
        out[y, x] = True
    return out

def _pure_shrink_mask(P, E, R, region, endpoint_erode_mask, H0, W0, H, W, sh, mode, dist=None, skel=None, q=None, sdf=None,
                      tangent_extend_enable=False, tangent_extend_scale=1.2, tangent_extend_max_px=6.0,
                      topology_guard_enable=False):
    if str(mode) == 'radius_field':
        M0 = _render_radius_field(P, E, np.asarray(R, dtype=np.float64) * float(sh), H0, W0, min_radius=0.0)
        if bool(tangent_extend_enable):
            M0 |= _tangent_extension_mask(P, E, R, H0, W0, sh=float(sh), scale=float(tangent_extend_scale), max_px=float(tangent_extend_max_px))
        M = np.asarray(Image.fromarray((M0.astype(np.uint8) * 255), 'L').resize((W, H), Image.Resampling.BILINEAR), np.uint8) > 127
        cand = region & M
        if bool(topology_guard_enable):
            seed = _endpoint_seed_mask(P, E, H0, W0, H, W)
            cand |= (region & seed)
    elif str(mode) == 'sdf':
        # Fixed baseline as requested: treat shrink=0.1 shape as the canonical topology,
        # then offset its signed distance iso-contour for shrink/thick variants.
        if sdf is None:
            cand = region.copy()
        else:
            qv = max(1e-6, float(q if q is not None else 1e-6))
            tau = float(1.0 - float(sh)) * qv
            cand = region & (sdf >= tau)
    else:
        qv = max(1e-6, float(q if q is not None else 1e-6))
        keep = region & (dist <= float(sh) * qv)
        keep |= (region & skel)
        cand = keep
    cand = cand & (~endpoint_erode_mask)
    return cand


def iou(a, b):
    inter = np.sum(a & b)
    uni = np.sum(a | b)
    return float(inter) / max(float(uni), 1.0)

def _topology_signature(mask, min_area=8):
    m = np.asarray(mask, dtype=bool)
    lbl, nc = ndi.label(m)
    comps = 0
    for c in range(1, int(nc) + 1):
        if int(np.sum(lbl == c)) >= int(min_area):
            comps += 1
    holes = ndi.binary_fill_holes(m) & (~m)
    hl, nh = ndi.label(holes)
    hole_count = 0
    for c in range(1, int(nh) + 1):
        if int(np.sum(hl == c)) >= int(min_area):
            hole_count += 1
    return (int(comps), int(hole_count))


def _search_scale_for_region(P, E, R0, region, H0, W0, H, W,
                             scale_init=0.5, scale_max=6.0, grow=1.08,
                             max_it=160, patience=12, eps=1e-4):
    scale = float(scale_init)
    best_cov = -1.0
    best_iou = 0.0
    best_scale = scale
    best_out_ratio = 1.0
    stall = 0
    region_px = max(float(np.sum(region)), 1.0)

    for _ in range(int(max_it)):
        R = np.clip(R0 * scale, 0.25, 220.0)
        M0 = render(P, E, R, H0, W0)
        M = np.asarray(Image.fromarray((M0.astype(np.uint8) * 255), 'L').resize((W, H), Image.Resampling.BILINEAR), np.uint8) > 127
        inter = np.sum(M & region)
        uni = np.sum(M | region)
        m_px = max(float(np.sum(M)), 1.0)
        cov = float(inter) / region_px
        iou_cur = float(inter) / max(float(uni), 1.0)
        out_ratio = float(np.sum(M & (~region))) / m_px

        if cov > best_cov + eps:
            best_cov = cov
            best_iou = iou_cur
            best_scale = scale
            best_out_ratio = out_ratio
            stall = 0
        else:
            stall += 1

        if cov >= 0.9999:
            best_scale = scale
            best_out_ratio = out_ratio
            break
        if stall >= int(patience) or scale >= float(scale_max):
            break
        scale = min(scale * float(grow), float(scale_max))

    return best_scale, best_cov, best_iou, best_out_ratio


def _axis_scale_points(P, axis='x', factor=1.0):
    Q = P.copy()
    if Q.shape[0] == 0:
        return Q
    cx = float(np.mean(Q[:, 0]))
    cy = float(np.mean(Q[:, 1]))
    if axis == 'x':
        Q[:, 0] = cx + (Q[:, 0] - cx) * float(factor)
    else:
        Q[:, 1] = cy + (Q[:, 1] - cy) * float(factor)
    return Q


def _convex_hull_indices(P):
    n = int(P.shape[0])
    if n <= 1:
        return np.arange(n, dtype=np.int32)
    pts = [(float(P[i,0]), float(P[i,1]), i) for i in range(n)]
    pts.sort(key=lambda t: (t[0], t[1], t[2]))

    def cross(o, a, b):
        return (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0])

    lower = []
    for t in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], t) <= 0:
            lower.pop()
        lower.append(t)

    upper = []
    for t in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], t) <= 0:
            upper.pop()
        upper.append(t)

    hull = lower[:-1] + upper[:-1]
    if not hull:
        return np.arange(n, dtype=np.int32)
    idx = [int(t[2]) for t in hull]
    return np.asarray(sorted(set(idx)), dtype=np.int32)


def _hull_center(P):
    idx = _convex_hull_indices(P)
    if idx.size == 0:
        return float(np.mean(P[:,0])), float(np.mean(P[:,1]))
    H = P[idx]
    return float(np.mean(H[:,0])), float(np.mean(H[:,1]))


def _hull_stretch_points(P, fx=1.0, fy=1.0):
    Q = P.copy()
    if Q.shape[0] == 0:
        return Q
    cx, cy = _hull_center(Q)
    Q[:,0] = cx + (Q[:,0]-cx)*float(fx)
    Q[:,1] = cy + (Q[:,1]-cy)*float(fy)
    return Q


def _build_adj_from_edges(n, E):
    adj = [[] for _ in range(int(n))]
    for a, b in E:
        a = int(a); b = int(b)
        if 0 <= a < n and 0 <= b < n and a != b:
            adj[a].append(b)
            adj[b].append(a)
    return adj


def _extract_degree2_chains(P, E):
    n = int(P.shape[0])
    adj = _build_adj_from_edges(n, E)
    deg = np.array([len(v) for v in adj], dtype=np.int32)

    edge_seen = set()
    chains = []

    def edge_key(u, v):
        return (u, v) if u < v else (v, u)

    starts = [i for i in range(n) if deg[i] != 2]
    for s0 in starts:
        for nb in adj[s0]:
            ek = edge_key(s0, nb)
            if ek in edge_seen:
                continue
            path = [s0, nb]
            edge_seen.add(ek)
            prev, cur = s0, nb
            while deg[cur] == 2:
                nxts = [x for x in adj[cur] if x != prev]
                if not nxts:
                    break
                nxt = nxts[0]
                ek2 = edge_key(cur, nxt)
                if ek2 in edge_seen:
                    break
                path.append(nxt)
                edge_seen.add(ek2)
                prev, cur = cur, nxt
            chains.append(path)

    for u in range(n):
        for v in adj[u]:
            ek = edge_key(u, v)
            if ek in edge_seen:
                continue
            path = [u, v]
            edge_seen.add(ek)
            prev, cur = u, v
            while True:
                nxts = [x for x in adj[cur] if x != prev]
                if not nxts:
                    break
                nxt = nxts[0]
                ek2 = edge_key(cur, nxt)
                if ek2 in edge_seen:
                    break
                path.append(nxt)
                edge_seen.add(ek2)
                prev, cur = cur, nxt
            chains.append(path)

    out = []
    total_len = 0.0
    for path in chains:
        if len(path) < 2:
            continue
        ln = 0.0
        edges = []
        for i in range(len(path) - 1):
            a = int(path[i]); b = int(path[i + 1])
            ln += float(np.linalg.norm(P[a] - P[b]))
            edges.append((a, b) if a < b else (b, a))
        total_len += ln
        out.append({'path': path, 'len': ln, 'edges': edges})
    return out, float(total_len)


def _draw_graph_overlay(base_rgb, Pxy, E, edge_color=(255, 64, 64), node_color=(255, 64, 64),
                        edge_width=2, node_r=2, highlight_edges=None, highlight_nodes=None,
                        highlight_edge_color=(255, 220, 0), highlight_node_color=(255, 220, 0)):
    img = Image.fromarray(base_rgb.astype(np.uint8), mode='RGB')
    dr = ImageDraw.Draw(img)

    for a, b in E:
        ax, ay = float(Pxy[a, 0]), float(Pxy[a, 1])
        bx, by = float(Pxy[b, 0]), float(Pxy[b, 1])
        dr.line((ax, ay, bx, by), fill=tuple(edge_color), width=int(edge_width))

    for i in range(Pxy.shape[0]):
        x, y = float(Pxy[i, 0]), float(Pxy[i, 1])
        r = int(node_r)
        dr.ellipse((x - r, y - r, x + r, y + r), fill=tuple(node_color))

    if highlight_edges:
        for a, b in highlight_edges:
            ax, ay = float(Pxy[a, 0]), float(Pxy[a, 1])
            bx, by = float(Pxy[b, 0]), float(Pxy[b, 1])
            dr.line((ax, ay, bx, by), fill=tuple(highlight_edge_color), width=max(2, int(edge_width) + 1))

    if highlight_nodes:
        for i in highlight_nodes:
            x, y = float(Pxy[int(i), 0]), float(Pxy[int(i), 1])
            r = max(2, int(node_r) + 1)
            dr.ellipse((x - r, y - r, x + r, y + r), fill=tuple(highlight_node_color))

    return np.asarray(img, dtype=np.uint8)


def _export_long_chain_viz(bg_rgb, Pxy, E, out_png, ratio_thr=0.35, min_len_px=14.0):
    chains, total_len = _extract_degree2_chains(Pxy, E)
    long_edges = set()
    long_nodes = set()
    thr = max(float(min_len_px), float(ratio_thr) * max(total_len, 1e-6))

    for ch in chains:
        if float(ch['len']) >= thr:
            for e in ch['edges']:
                long_edges.add((int(e[0]), int(e[1])))
            for v in ch['path']:
                long_nodes.add(int(v))

    left = _draw_graph_overlay(bg_rgb, Pxy, E)
    right = _draw_graph_overlay(
        bg_rgb, Pxy, E,
        highlight_edges=sorted(long_edges),
        highlight_nodes=sorted(long_nodes),
    )
    canvas = np.concatenate([left, right], axis=1)
    Image.fromarray(canvas, mode='RGB').save(out_png)
    return {
        'total_edge_len': float(total_len),
        'long_chain_threshold': float(thr),
        'long_chain_edges': int(len(long_edges)),
        'long_chain_nodes': int(len(long_nodes)),
    }


def prep_for_ocr(mask_bool):
    ys, xs = np.where(mask_bool)
    if len(xs) == 0:
        canvas = Image.new('L', (100, 32), 255)
    else:
        y0, y1 = ys.min(), ys.max()
        x0, x1 = xs.min(), xs.max()
        pad = 4
        y0 = max(0, y0 - pad)
        y1 = min(mask_bool.shape[0] - 1, y1 + pad)
        x0 = max(0, x0 - pad)
        x1 = min(mask_bool.shape[1] - 1, x1 + pad)
        crop = (mask_bool[y0:y1+1, x0:x1+1].astype(np.uint8) * 255)
        pil = Image.fromarray(255 - crop, 'L')
        canvas = Image.new('L', (100, 32), 255)
        pil = ImageOps.contain(pil, (96, 28), method=Image.Resampling.BILINEAR)
        ox = (100 - pil.size[0]) // 2
        oy = (32 - pil.size[1]) // 2
        canvas.paste(pil, (ox, oy))
    return canvas


def shrink_component(comp, ratio):
    ys, xs = np.where(comp)
    if len(xs) == 0:
        return comp
    y0, y1 = ys.min(), ys.max()
    x0, x1 = xs.min(), xs.max()
    sub = comp[y0:y1 + 1, x0:x1 + 1]
    h, w = sub.shape
    nh = max(1, int(round(h * ratio)))
    nw = max(1, int(round(w * ratio)))
    pim = Image.fromarray((sub.astype(np.uint8) * 255), 'L')
    sim = np.array(pim.resize((nw, nh), Image.Resampling.NEAREST)) > 0
    out = np.zeros_like(sub, bool)
    oy = (h - nh) // 2
    ox = (w - nw) // 2
    out[oy:oy + nh, ox:ox + nw] = sim
    full = np.zeros_like(comp, bool)
    full[y0:y1 + 1, x0:x1 + 1] = out
    return full


def shrink_overlap(mask, ratio):
    if ratio >= 0.999:
        return mask.copy()
    lbl, nc = ndi.label(mask)
    out = np.zeros_like(mask, bool)
    for c in range(1, nc + 1):
        out |= shrink_component(lbl == c, ratio)
    return out


def _i_graph_parts(Ps_full, E_full):
    """Return (dot_ids, stem_ids) from skeleton graph parts: fewer points=dot, more=stem."""
    if Ps_full is None or E_full is None:
        return None, None
    P = np.asarray(Ps_full, dtype=np.float64).reshape(-1, 2)
    E = np.asarray(E_full, dtype=np.int32).reshape(-1, 2)
    n = int(P.shape[0])
    if n < 2 or E.size == 0:
        return None, None
    adj = [[] for _ in range(n)]
    for a, b in E:
        a = int(a)
        b = int(b)
        if 0 <= a < n and 0 <= b < n and a != b:
            adj[a].append(b)
            adj[b].append(a)
    vis = np.zeros((n,), dtype=bool)
    comps = []
    for s in range(n):
        if vis[s]:
            continue
        st = [s]
        vis[s] = True
        cc = []
        while st:
            u = st.pop()
            cc.append(u)
            for v in adj[u]:
                if not vis[v]:
                    vis[v] = True
                    st.append(v)
        comps.append(cc)
    if len(comps) < 2:
        return None, None
    comps = sorted(comps, key=lambda c: len(c), reverse=True)
    stem_ids = comps[0]
    dot_ids = comps[-1]
    return dot_ids, stem_ids


def _postprocess_letter_i(mask, Ps_full=None, E_full=None, min_gap_px=2.0, toward_erode_px=3.0, return_lock=False):
    """Place 2-part i by virtual split: long part first, then short part eroded toward long.

    Returns:
      - mask only (default)
      - (mask, lock_mask, info) when return_lock=True
    """
    if not np.any(mask):
        if return_lock:
            z = np.zeros_like(mask, dtype=bool)
            return mask, z, {'ok': False, 'reason': 'empty_mask'}
        return mask

    dot_ids, stem_ids = _i_graph_parts(Ps_full, E_full)
    if dot_ids is None or stem_ids is None:
        if return_lock:
            z = np.zeros_like(mask, dtype=bool)
            return mask, z, {'ok': False, 'reason': 'split_fail'}
        return mask

    H, W = mask.shape
    P = np.asarray(Ps_full, dtype=np.float64).reshape(-1, 2)
    dot_seed = np.zeros((H, W), dtype=bool)
    stem_seed = np.zeros((H, W), dtype=bool)
    for i in dot_ids:
        x = int(np.clip(np.rint(P[i, 0]), 0, W - 1)); y = int(np.clip(np.rint(P[i, 1]), 0, H - 1))
        dot_seed[y, x] = True
    for i in stem_ids:
        x = int(np.clip(np.rint(P[i, 0]), 0, W - 1)); y = int(np.clip(np.rint(P[i, 1]), 0, H - 1))
        stem_seed[y, x] = True
    if (not np.any(dot_seed)) or (not np.any(stem_seed)):
        if return_lock:
            z = np.zeros_like(mask, dtype=bool)
            return mask, z, {'ok': False, 'reason': 'seed_fail'}
        return mask

    # 1) split by nearest virtual skeleton side
    d_dot = ndi.distance_transform_edt(~dot_seed).astype(np.float32)
    d_stem = ndi.distance_transform_edt(~stem_seed).astype(np.float32)
    part_a = mask & (d_stem <= d_dot)
    part_b = mask & (~part_a)
    if (not np.any(part_a)) or (not np.any(part_b)):
        if return_lock:
            z = np.zeros_like(mask, dtype=bool)
            return mask, z, {'ok': False, 'reason': 'part_empty'}
        return mask

    # 2) detect long/short segment
    if int(np.sum(part_a)) >= int(np.sum(part_b)):
        long_part, short_part = part_a, part_b
        long_name, short_name = 'stem_like', 'dot_like'
    else:
        long_part, short_part = part_b, part_a
        long_name, short_name = 'dot_like', 'stem_like'

    # 3) place long first; short is directionally eroded from the side facing long.
    # pick the short boundary point closest to long, then carve inward within short by toward_erode_px.
    cut = np.zeros_like(short_part, dtype=bool)
    erode_r = float(max(0.0, toward_erode_px))
    if erode_r > 1e-6:
        short_er1 = ndi.binary_erosion(short_part, iterations=1)
        short_bnd = short_part & (~short_er1)
        if np.any(short_bnd):
            d_to_long = ndi.distance_transform_edt(~long_part).astype(np.float32)
            ys, xs = np.where(short_bnd)
            if len(xs) > 0:
                j = int(np.argmin(d_to_long[ys, xs]))
                y0 = int(ys[j]); x0 = int(xs[j])
                yy, xx = np.mgrid[0:H, 0:W]
                near_seed = ((xx - x0) ** 2 + (yy - y0) ** 2) <= (erode_r * erode_r)
                cut = short_part & near_seed
    short_adj = short_part & (~cut)

    # keep short alive if over-eroded; but avoid full rollback, just limit cut size.
    min_keep = max(3, int(0.15 * np.sum(short_part)))
    if int(np.sum(short_adj)) < min_keep and np.any(cut):
        # keep nearest-cut pixels only up to removable budget
        rem_budget = max(0, int(np.sum(short_part)) - min_keep)
        if rem_budget <= 0:
            cut = np.zeros_like(short_part, dtype=bool)
            short_adj = short_part.copy()
        else:
            d_to_long = ndi.distance_transform_edt(~long_part).astype(np.float32)
            ys, xs = np.where(cut)
            order = np.argsort(d_to_long[ys, xs])
            keep_idx = order[:rem_budget]
            cut2 = np.zeros_like(short_part, dtype=bool)
            cut2[ys[keep_idx], xs[keep_idx]] = True
            cut = cut2
            short_adj = short_part & (~cut)

    placed = long_part | short_adj

    # optional extra anti-touch gap
    if float(min_gap_px) > 0.0:
        dist_occ = ndi.distance_transform_edt(~long_part).astype(np.float32)
        short_gap = short_adj & (dist_occ > float(min_gap_px))
        if int(np.sum(short_gap)) >= max(3, int(0.35 * np.sum(short_adj))):
            placed = long_part | short_gap
            cut = cut | (short_adj & (~short_gap))

    lock_mask = ndi.binary_dilation(cut, iterations=1) if np.any(cut) else np.zeros_like(mask, dtype=bool)
    info = {
        'ok': True,
        'long_part': str(long_name),
        'short_part': str(short_name),
        'long_px': int(np.sum(long_part)),
        'short_px': int(np.sum(short_part)),
        'short_removed_px': int(np.sum(cut)),
        'toward_erode_px': float(toward_erode_px),
        'lock_px': int(np.sum(lock_mask)),
    }
    if return_lock:
        return placed, lock_mask, info
    return placed


def all_pairs_hops(adj):
    n = len(adj)
    D = np.full((n, n), 10 ** 9, np.int32)
    for s in range(n):
        D[s, s] = 0
        q = deque([s])
        while q:
            u = q.popleft()
            for v in adj[u]:
                if D[s, v] > D[s, u] + 1:
                    D[s, v] = D[s, u] + 1
                    q.append(v)
    return D


def _junction_taper_radii(P, E, R, cap_ratio=0.55, gamma=1.8, min_radius=0.25, region_base=None):
    """Branch-ownership constrained radii projection with power-style partition.

    The partition is computed inside region_base, and node radii are hard-capped by
    the local in-cell clearance so branches cannot cross ownership boundaries.
    """
    n = int(P.shape[0])
    Rc = np.asarray(R, dtype=np.float64).copy()
    power_owner = None
    if n <= 1:
        return Rc, {'enabled': True, 'changed': False, 'junctions': 0, 'endpoints': 0, 'branches': 0, 'conflicts_resolved': 0}, power_owner

    adj = [[] for _ in range(n)]
    for a, b in E:
        a = int(a)
        b = int(b)
        if 0 <= a < n and 0 <= b < n and a != b:
            w = float(np.linalg.norm(P[a] - P[b]))
            w = max(1e-6, w)
            adj[a].append((b, w))
            adj[b].append((a, w))

    deg = np.array([len(x) for x in adj], dtype=np.int32)
    junctions = np.where(deg >= 3)[0].tolist()
    endpoints = np.where(deg == 1)[0].tolist()
    critical = set(junctions + endpoints)
    if len(critical) == 0:
        return Rc, {'enabled': True, 'changed': False, 'junctions': 0, 'endpoints': 0, 'branches': 0, 'conflicts_resolved': 0}, power_owner

    branches = []
    used_oriented = set()
    for c in sorted(critical):
        for nb, _ in adj[c]:
            key = (int(c), int(nb))
            if key in used_oriented:
                continue
            path = [int(c), int(nb)]
            prev, cur = int(c), int(nb)
            used_oriented.add((prev, cur))
            while cur not in critical and deg[cur] == 2:
                nxts = [v for (v, _w) in adj[cur] if v != prev]
                if not nxts:
                    break
                nxt = int(nxts[0])
                if (cur, nxt) in used_oriented:
                    break
                path.append(nxt)
                used_oriented.add((cur, nxt))
                prev, cur = cur, nxt
            if len(path) >= 2:
                branches.append(path)

    if len(branches) == 0:
        return Rc, {'enabled': True, 'changed': False, 'junctions': int(len(junctions)), 'endpoints': int(len(endpoints)), 'branches': 0, 'conflicts_resolved': 0}, power_owner

    node_branches = [[] for _ in range(n)]
    for bi, path in enumerate(branches):
        for u in path:
            node_branches[int(u)].append(int(bi))

    owner_node = np.full((n,), -1, dtype=np.int32)
    for i in range(n):
        bs = node_branches[i]
        if len(bs) == 1:
            owner_node[i] = int(bs[0])
        elif len(bs) > 1 and i in endpoints:
            owner_node[i] = int(bs[0])

    b_len = np.zeros((len(branches),), dtype=np.float64)
    for bi, path in enumerate(branches):
        L = 0.0
        for k in range(len(path) - 1):
            a = int(path[k]); b = int(path[k + 1])
            L += float(np.linalg.norm(P[a] - P[b]))
        b_len[bi] = max(1e-6, L)

    cap = float(np.clip(cap_ratio, 0.05, 1.0))
    g = float(max(0.2, gamma))
    rmin = float(max(0.05, min_radius))

    for bi, path in enumerate(branches):
        p0 = int(path[0]); p1 = int(path[-1])
        start_is_j = (p0 in junctions)
        end_is_j = (p1 in junctions)
        if start_is_j == end_is_j:
            continue
        if end_is_j and (not start_is_j):
            path = list(reversed(path))
        seg = np.zeros((len(path),), dtype=np.float64)
        for k in range(1, len(path)):
            a = int(path[k - 1]); b = int(path[k])
            seg[k] = seg[k - 1] + float(np.linalg.norm(P[a] - P[b]))
        L = max(1e-6, float(seg[-1]))
        t = np.clip(seg / L, 0.0, 1.0)
        fac = cap + (1.0 - cap) * np.power(t, g)
        for k, u in enumerate(path):
            Rc[u] = max(rmin, min(Rc[u], float(Rc[u] * fac[k])))

    # Power-style pixel partition inside region and hard radius cap by in-cell clearance.
    if region_base is not None and np.any(region_base):
        H0, W0 = region_base.shape
        cost_stack = []
        for bi, path in enumerate(branches):
            seed = np.zeros((H0, W0), dtype=bool)
            for k, u in enumerate(path):
                x = int(np.clip(np.rint(P[int(u), 0]), 0, W0 - 1))
                y = int(np.clip(np.rint(P[int(u), 1]), 0, H0 - 1))
                seed[y, x] = True
                if k + 1 < len(path):
                    v = int(path[k + 1])
                    x2 = int(np.clip(np.rint(P[v, 0]), 0, W0 - 1))
                    y2 = int(np.clip(np.rint(P[v, 1]), 0, H0 - 1))
                    steps = max(abs(x2 - x), abs(y2 - y), 1)
                    xs = np.linspace(x, x2, steps + 1)
                    ys = np.linspace(y, y2, steps + 1)
                    xi = np.clip(np.rint(xs).astype(np.int32), 0, W0 - 1)
                    yi = np.clip(np.rint(ys).astype(np.int32), 0, H0 - 1)
                    seed[yi, xi] = True
            if not np.any(seed):
                c = np.full((H0, W0), 1e9, dtype=np.float32)
            else:
                c = ndi.distance_transform_edt(~seed).astype(np.float32)
            c[~region_base] = 1e9
            cost_stack.append(c)
        C = np.stack(cost_stack, axis=0)
        power_owner = np.argmin(C, axis=0).astype(np.int32)
        power_owner[~region_base] = -1

        for i in range(n):
            x = int(np.clip(np.rint(P[i, 0]), 0, W0 - 1))
            y = int(np.clip(np.rint(P[i, 1]), 0, H0 - 1))
            bi = int(power_owner[y, x]) if power_owner[y, x] >= 0 else int(owner_node[i])
            if bi < 0 or bi >= len(branches):
                continue
            cell = (power_owner == bi)
            if not cell[y, x]:
                continue
            dcell = ndi.distance_transform_edt(cell).astype(np.float32)
            rcap = float(max(rmin, dcell[y, x] - 0.75))
            Rc[i] = min(Rc[i], rcap)
            owner_node[i] = bi

    margin = 0.35
    conflicts_resolved = 0
    for _it in range(4):
        local_changed = False
        for i in range(n):
            oi = int(owner_node[i])
            if oi < 0:
                continue
            for j in range(i + 1, n):
                oj = int(owner_node[j])
                if oj < 0 or oi == oj:
                    continue
                d = float(np.linalg.norm(P[i] - P[j]))
                limit = max(0.0, d - margin)
                ssum = float(Rc[i] + Rc[j])
                if ssum <= limit + 1e-9:
                    continue
                over = ssum - limit
                wi = 1.0 / b_len[oi]
                wj = 1.0 / b_len[oj]
                si = over * (wj / max(wi + wj, 1e-9))
                sj = over * (wi / max(wi + wj, 1e-9))
                ni = max(rmin, Rc[i] - si)
                nj = max(rmin, Rc[j] - sj)
                if abs(ni - Rc[i]) > 1e-7 or abs(nj - Rc[j]) > 1e-7:
                    Rc[i] = ni
                    Rc[j] = nj
                    local_changed = True
                    conflicts_resolved += 1
        if not local_changed:
            break

    changed = bool(np.max(np.abs(Rc - np.asarray(R, dtype=np.float64))) > 1e-6)
    return Rc, {
        'enabled': True,
        'changed': changed,
        'junctions': int(len(junctions)),
        'endpoints': int(len(endpoints)),
        'branches': int(len(branches)),
        'conflicts_resolved': int(conflicts_resolved),
        'cap_ratio': float(cap),
        'gamma': float(g),
        'min_radius': float(rmin),
    }, power_owner


def _smooth_endpoint_radius_shrink(P, E, R, D,
                                   max_iters=20,
                                   far_hops=10,
                                   far_ratio=0.55,
                                   near_ratio=0.95,
                                   neighbor_hops=3,
                                   alpha=0.18):
    """Reduce sticky endpoint fusions by shrinking endpoint-local radii smoothly.

    A sticky endpoint means: endpoint i is geometrically close to node j while graph-hop distance is far.
    """
    n = P.shape[0]
    if n == 0:
        return R.copy(), {'enabled': True, 'iters': 0, 'hits': 0, 'changed': False}

    adj = [[] for _ in range(n)]
    for a, b in E:
        adj[int(a)].append(int(b))
        adj[int(b)].append(int(a))
    deg = np.array([len(x) for x in adj], np.int32)
    ends = np.where(deg == 1)[0].tolist()
    if len(ends) == 0:
        return R.copy(), {'enabled': True, 'iters': 0, 'hits': 0, 'changed': False}

    # normalized graph distance reference (finite max hop)
    finite = D[D < 10**9]
    dmax = int(finite.max()) if finite.size > 0 else 1
    dmax = max(1, dmax)

    Rc = np.asarray(R, dtype=np.float64).copy()
    total_hits = 0
    changed = False

    for it in range(max(1, int(max_iters))):
        local_hits = []
        for i in ends:
            pi = P[i]
            ri = float(max(Rc[i], 0.25))
            best = None
            for j in range(n):
                if j == i:
                    continue
                dij = int(D[i, j])
                if dij >= 10**9:
                    continue
                # far-by-ratio first; fallback to absolute hops for compatibility
                far_ok = (float(dij) / float(dmax) >= float(far_ratio)) or (dij > int(far_hops))
                if not far_ok:
                    continue
                pj = P[j]
                rj = float(max(Rc[j], 0.25))
                d = float(np.linalg.norm(pj - pi))
                reach = ri + rj
                if reach <= 1e-6:
                    continue
                if d < float(near_ratio) * reach:
                    sev = (float(near_ratio) * reach - d) / max(float(near_ratio) * reach, 1e-6)
                    if best is None or sev > best[0]:
                        best = (sev, j)
            if best is not None:
                local_hits.append((i, best[1], float(best[0])))

        if not local_hits:
            return Rc, {'enabled': True, 'iters': it, 'hits': total_hits, 'changed': changed}

        total_hits += len(local_hits)
        Rc_new = Rc.copy()
        for i, _j, sev in local_hits:
            sev = float(np.clip(sev, 0.0, 1.0))
            for k in range(n):
                hop = int(D[i, k])
                if hop < 0 or hop > int(neighbor_hops):
                    continue
                w = math.exp(-float(hop) / 1.25)
                fac = 1.0 - float(alpha) * sev * w
                fac = float(np.clip(fac, 0.70, 1.0))
                Rc_new[k] = max(0.25, Rc_new[k] * fac)

        if np.max(np.abs(Rc_new - Rc)) < 1e-4:
            Rc = Rc_new
            changed = changed or (len(local_hits) > 0)
            return Rc, {'enabled': True, 'iters': it + 1, 'hits': total_hits, 'changed': changed}

        changed = changed or (np.max(np.abs(Rc_new - Rc)) > 1e-6)
        Rc = Rc_new

    return Rc, {'enabled': True, 'iters': int(max_iters), 'hits': total_hits, 'changed': changed}





def _dijkstra_path_on_mask(cost, valid_mask, starts, goals):
    import heapq
    H, W = valid_mask.shape
    inf = 1e30
    dist = np.full((H, W), inf, dtype=np.float64)
    prev_y = np.full((H, W), -1, dtype=np.int32)
    prev_x = np.full((H, W), -1, dtype=np.int32)
    goal_mask = np.zeros((H, W), dtype=bool)
    for y, x in goals:
        if 0 <= y < H and 0 <= x < W:
            goal_mask[y, x] = True

    pq = []
    for y, x in starts:
        if 0 <= y < H and 0 <= x < W and valid_mask[y, x]:
            dist[y, x] = float(cost[y, x])
            heapq.heappush(pq, (dist[y, x], int(y), int(x)))

    nbr = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    end = None
    while pq:
        d, y, x = heapq.heappop(pq)
        if d != dist[y, x]:
            continue
        if goal_mask[y, x]:
            end = (y, x)
            break
        for dy, dx in nbr:
            ny, nx = y + dy, x + dx
            if ny < 0 or ny >= H or nx < 0 or nx >= W:
                continue
            if not valid_mask[ny, nx]:
                continue
            nd = d + float(cost[ny, nx])
            if nd < dist[ny, nx]:
                dist[ny, nx] = nd
                prev_y[ny, nx] = y
                prev_x[ny, nx] = x
                heapq.heappush(pq, (nd, ny, nx))

    if end is None:
        return []
    y, x = end
    path = []
    while y >= 0 and x >= 0:
        path.append((y, x))
        py, px = int(prev_y[y, x]), int(prev_x[y, x])
        if py < 0 or px < 0:
            break
        y, x = py, px
    path.reverse()
    return path


def _fix_hollow_channel(cand, region, min_hole_area=24, max_holes=2, channel_radius=1):
    # disabled: user requested radius-only opening, no direct pixel carving
    return cand, {'holes': 0, 'opened': 0}

def build_keep_mask(P, E, R, H0, W0, H, W, keep_r_ratio, anchor_r):
    keep = np.zeros((H0, W0), dtype=bool)
    Rt = np.maximum(0.35, float(keep_r_ratio) * R)

    for i in range(P.shape[0]):
        x, y, r = float(P[i, 0]), float(P[i, 1]), float(Rt[i])
        if not (np.isfinite(x) and np.isfinite(y) and np.isfinite(r)):
            continue
        x0 = max(0, int(np.floor(x - r - 1)))
        x1 = min(W0 - 1, int(np.ceil(x + r + 1)))
        y0 = max(0, int(np.floor(y - r - 1)))
        y1 = min(H0 - 1, int(np.ceil(y + r + 1)))
        if x0 > x1 or y0 > y1:
            continue
        yy, xx = np.mgrid[y0:y1 + 1, x0:x1 + 1]
        keep[y0:y1 + 1, x0:x1 + 1] |= ((xx - x) ** 2 + (yy - y) ** 2) <= r * r

    for a, b in E:
        ax, ay = float(P[a, 0]), float(P[a, 1])
        bx, by = float(P[b, 0]), float(P[b, 1])
        ra, rb = float(Rt[a]), float(Rt[b])
        if not (np.isfinite(ax) and np.isfinite(ay) and np.isfinite(bx) and np.isfinite(by) and np.isfinite(ra) and np.isfinite(rb)):
            continue
        rmax = max(ra, rb)
        x0 = max(0, int(np.floor(min(ax, bx) - rmax - 1)))
        x1 = min(W0 - 1, int(np.ceil(max(ax, bx) + rmax + 1)))
        y0 = max(0, int(np.floor(min(ay, by) - rmax - 1)))
        y1 = min(H0 - 1, int(np.ceil(max(ay, by) + rmax + 1)))
        if x0 > x1 or y0 > y1:
            continue
        yy, xx = np.mgrid[y0:y1 + 1, x0:x1 + 1]
        vx, vy = bx - ax, by - ay
        vv = vx * vx + vy * vy
        if vv < 1e-10:
            hit = ((xx - ax) ** 2 + (yy - ay) ** 2) <= rmax * rmax
        else:
            t = ((xx - ax) * vx + (yy - ay) * vy) / vv
            t = np.clip(t, 0, 1)
            px = ax + t * vx
            py = ay + t * vy
            rt = ra + t * (rb - ra)
            hit = ((xx - px) ** 2 + (yy - py) ** 2) <= rt * rt
        keep[y0:y1 + 1, x0:x1 + 1] |= hit

    adj = [[] for _ in range(P.shape[0])]
    for a, b in E:
        adj[a].append(b)
        adj[b].append(a)
    deg = np.array([len(x) for x in adj], np.int32)
    anchors = np.where((deg == 1) | (deg >= 3))[0]
    for i in anchors:
        x, y = float(P[i, 0]), float(P[i, 1])
        r = float(anchor_r)
        if not (np.isfinite(x) and np.isfinite(y) and np.isfinite(r)):
            continue
        x0 = max(0, int(np.floor(x - r - 1)))
        x1 = min(W0 - 1, int(np.ceil(x + r + 1)))
        y0 = max(0, int(np.floor(y - r - 1)))
        y1 = min(H0 - 1, int(np.ceil(y + r + 1)))
        if x0 > x1 or y0 > y1:
            continue
        yy, xx = np.mgrid[y0:y1 + 1, x0:x1 + 1]
        keep[y0:y1 + 1, x0:x1 + 1] |= ((xx - x) ** 2 + (yy - y) ** 2) <= r * r

    keep_up = np.asarray(Image.fromarray((keep.astype(np.uint8) * 255), 'L').resize((W, H), Image.Resampling.NEAREST), np.uint8) > 0
    return keep_up


def build_endpoint_erode_mask(H, W, W0, H0, endpoint_json, endpoint_erode_r):
    m = np.zeros((H, W), dtype=bool)
    if not endpoint_json:
        return m
    p = Path(endpoint_json)
    if not p.exists():
        return m
    try:
        d = json.loads(p.read_text(encoding='utf-8'))
        pts = d.get('endpoint_xy_target', [])
    except Exception:
        pts = []

    for q in pts:
        try:
            x = float(q['x']) * float(W) / float(max(1, W0))
            y = float(q['y']) * float(H) / float(max(1, H0))
        except Exception:
            continue
        r = float(endpoint_erode_r)
        if not (np.isfinite(x) and np.isfinite(y) and np.isfinite(r)):
            continue
        x0 = max(0, int(np.floor(x - r - 1)))
        x1 = min(W - 1, int(np.ceil(x + r + 1)))
        y0 = max(0, int(np.floor(y - r - 1)))
        y1 = min(H - 1, int(np.ceil(y + r + 1)))
        if x0 > x1 or y0 > y1:
            continue
        yy, xx = np.mgrid[y0:y1 + 1, x0:x1 + 1]
        m[y0:y1 + 1, x0:x1 + 1] |= ((xx - x) ** 2 + (yy - y) ** 2) <= r * r
    return m




def _has_large_hollow(cand, region, min_hole_area=24):
    void = region & (~cand)
    lbl, nc = ndi.label(void, structure=ndi.generate_binary_structure(2, 2))
    if nc == 0:
        return False
    reg_boundary = region & ndi.binary_dilation(~region, structure=ndi.generate_binary_structure(2, 2))
    for c in range(1, nc + 1):
        cm = (lbl == c)
        if int(cm.sum()) < int(min_hole_area):
            continue
        if np.any(cm & reg_boundary):
            continue
        return True
    return False



def _enforce_endpoint_separation_base(P, E, R, D, region_base,
                                      far_ratio=0.55, far_hops=10,
                                      iters=12, alpha=0.22,
                                      neighbor_hops=4):
    """Explicitly separate sticky endpoint-vs-far-node overlaps by radius smoothing.

    Detect overlap directly on base grid region (not just geometric proximity), then
    reduce endpoint-neighborhood radii smoothly until overlap disappears or max iters.
    """
    n = P.shape[0]
    if n == 0:
        return R.copy(), {'iters': 0, 'hits': 0, 'changed': False}

    adj = [[] for _ in range(n)]
    for a, b in E:
        adj[int(a)].append(int(b)); adj[int(b)].append(int(a))
    deg = np.array([len(x) for x in adj], np.int32)
    ends = np.where(deg == 1)[0].tolist()
    if not ends:
        return R.copy(), {'iters': 0, 'hits': 0, 'changed': False}

    finite = D[D < 10**9]
    dmax = int(finite.max()) if finite.size > 0 else 1
    dmax = max(1, dmax)

    Rc = np.asarray(R, dtype=np.float64).copy()
    total_hits = 0
    changed = False
    H0, W0 = region_base.shape

    for it in range(max(1, int(iters))):
        hits = []
        for i in ends:
            xi, yi, ri = float(P[i, 0]), float(P[i, 1]), float(max(Rc[i], 0.25))
            for j in range(n):
                if j == i:
                    continue
                dij = int(D[i, j])
                if dij >= 10**9:
                    continue
                far_ok = (float(dij) / float(dmax) >= float(far_ratio)) or (dij > int(far_hops))
                if not far_ok:
                    continue
                xj, yj, rj = float(P[j, 0]), float(P[j, 1]), float(max(Rc[j], 0.25))
                # quick bbox reject
                x0 = max(0, int(np.floor(min(xi-ri, xj-rj) - 1)))
                x1 = min(W0 - 1, int(np.ceil(max(xi+ri, xj+rj) + 1)))
                y0 = max(0, int(np.floor(min(yi-ri, yj-rj) - 1)))
                y1 = min(H0 - 1, int(np.ceil(max(yi+ri, yj+rj) + 1)))
                if x0 > x1 or y0 > y1:
                    continue
                yy, xx = np.mgrid[y0:y1+1, x0:x1+1]
                m1 = ((xx-xi)**2 + (yy-yi)**2) <= ri*ri
                m2 = ((xx-xj)**2 + (yy-yj)**2) <= rj*rj
                ov = m1 & m2 & region_base[y0:y1+1, x0:x1+1]
                ov_px = int(ov.sum())
                if ov_px > 0:
                    sev = min(1.0, ov_px / 24.0)
                    hits.append((i, j, sev))

        if not hits:
            return Rc, {'iters': it, 'hits': total_hits, 'changed': changed}

        total_hits += len(hits)
        Rc_new = Rc.copy()
        for i, _j, sev in hits:
            sev = float(np.clip(sev, 0.0, 1.0))
            for k in range(n):
                hop = int(D[i, k])
                if hop < 0 or hop > int(neighbor_hops):
                    continue
                w = math.exp(-float(hop)/1.2)
                fac = 1.0 - float(alpha) * sev * w
                fac = float(np.clip(fac, 0.68, 1.0))
                Rc_new[k] = max(0.25, Rc_new[k] * fac)

        if np.max(np.abs(Rc_new - Rc)) < 1e-4:
            Rc = Rc_new
            changed = changed or (len(hits) > 0)
            return Rc, {'iters': it+1, 'hits': total_hits, 'changed': changed}

        changed = changed or (np.max(np.abs(Rc_new - Rc)) > 1e-6)
        Rc = Rc_new

    return Rc, {'iters': int(iters), 'hits': total_hits, 'changed': changed}

def _mask_fg_auto(gray_u8, thresh=127):
    g = gray_u8.astype(np.float32)
    H, W = g.shape
    corners = np.array([g[0, 0], g[0, W - 1], g[H - 1, 0], g[H - 1, W - 1]], dtype=np.float32)
    bg_white = float(corners.mean()) >= 127.5
    if bg_white:
        return g < float(thresh)
    return g > float(thresh)


def _majority_region_id(region_labels, P):
    H, W = region_labels.shape
    if len(P) == 0:
        return -1
    xi = np.clip(np.round(P[:, 0]).astype(np.int32), 0, W - 1)
    yi = np.clip(np.round(P[:, 1]).astype(np.int32), 0, H - 1)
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



def _load_ocr_model(weight_path, device='cpu'):
    try:
        import torch  # type: ignore
        repo = Path('/mnt/d/code/word2vg/pipe/pipeline/ttf2besizer')
        sys.path.insert(0, str(repo))
        from clova_ocrnet_wrapper import build_clova_ocr_model, CASE_SENSITIVE_ALPHABET  # type: ignore
        net = build_clova_ocr_model(
            alphabet=CASE_SENSITIVE_ALPHABET,
            weight_path=str(weight_path),
            device=str(device),
            imgH=32,
            imgW=100,
            batch_max_length=25,
        )
        # force model/device alignment to requested device
        try:
            import torch  # type: ignore
            dev = torch.device(str(device))
            net.model = net.model.to(dev)
        except Exception:
            pass
        try:
            if hasattr(net, 'device'):
                net.device = str(device)
        except Exception:
            pass
        net.model.eval()
        return net, torch
    except Exception:
        return None, None


def _ocr_prob_char(net, torch_mod, mask_bool, ch):
    if net is None or torch_mod is None or (not ch):
        return 0.0
    x = np.array(prep_for_ocr(mask_bool)).astype(np.float32) / 255.0
    x = torch_mod.from_numpy(1.0 - x).unsqueeze(0).unsqueeze(0)
    try:
        dev = next(net.model.parameters()).device
        x = x.to(dev)
    except Exception:
        x = x.cpu()
    with torch_mod.no_grad():
        loss, _ = net.forward_train(x, [ch])
    return float(math.exp(-float(loss.detach().cpu())))

def _extract_indices(z):
    idxs = []
    for k in z.files:
        if k.startswith('skel_P_edge_'):
            try:
                idxs.append(int(k.split('_')[-1]))
            except Exception:
                pass
    return sorted(set(idxs))


def main():
    args = parse_args()
    mask_path = Path(args.mask).resolve()
    skel_path = Path(args.skel_npz).resolve()
    region_path = Path(args.region_npz).resolve()
    out_dir = Path(args.out_dir).resolve()
    if args.clean:
        _clean_out_dir(out_dir)
    _ensure_dir(out_dir)
    _ensure_dir(out_dir / 'letters')
    _ensure_dir(out_dir / 'powers')

    T_LIST = [int(x.strip()) for x in args.t_list.split(',') if x.strip()]
    shrink_ranges, SHRINKS_ALL = _collect_shrink_values(args)
    SHRINKS_GUARDED = [x for x in SHRINKS_ALL if 0.0 < x <= 1.0]
    if not SHRINKS_GUARDED:
        legacy_shrinks = [float(x.strip()) for x in args.shrink_list.split(',') if x.strip()]
        SHRINKS_GUARDED = [x for x in legacy_shrinks if 0.0 < x <= 1.0]
        if not SHRINKS_GUARDED:
            raise ValueError('no guarded shrink values in (0, 1]; provide --shrink-range or --shrink-list')

    m_u8 = np.asarray(Image.open(mask_path).convert('L'), dtype=np.uint8)
    H, W = m_u8.shape
    fg = _mask_fg_auto(m_u8, thresh=int(args.bg_thresh))

    rz = np.load(region_path, allow_pickle=True)
    if 'labels' not in rz.files:
        raise KeyError('region npz missing labels')
    region_labels = np.asarray(rz['labels'], dtype=np.int32)
    if region_labels.shape != (H, W):
        region_labels = np.array(
            Image.fromarray((region_labels.astype(np.int32) + 1).astype(np.uint16), mode='I;16').resize((W, H), Image.Resampling.NEAREST),
            dtype=np.uint16,
        ).astype(np.int32) - 1
    region_label_meta = _load_region_label_meta_from_summary(region_path)

    forbid_npz = None
    if str(getattr(args, 'forbid_mask_npz', '')).strip():
        fpath = Path(args.forbid_mask_npz).resolve()
        if fpath.exists():
            forbid_npz = np.load(fpath, allow_pickle=True)

    forbid_only_set = None
    if str(getattr(args, 'forbid_only_idx', '')).strip():
        vals = [v.strip() for v in str(args.forbid_only_idx).split(',') if v.strip()]
        tmp = set()
        for v in vals:
            try:
                tmp.add(int(v))
            except Exception:
                pass
        forbid_only_set = tmp

    z = np.load(skel_path, allow_pickle=True)
    W0 = int(np.array(z['W']).item()) if 'W' in z.files else W
    H0 = int(np.array(z['H']).item()) if 'H' in z.files else H

    idxs = _extract_indices(z)
    summary = {
        'mask': str(mask_path),
        'skel_npz': str(skel_path),
        'region_npz': str(region_path),
        'canvas': [W, H],
        'base_canvas': [W0, H0],
        't_list': T_LIST,
        'shrink_ranges': [[float(a), float(b), float(c)] for a, b, c in shrink_ranges],
        'shrink_list_all': SHRINKS_ALL,
        'shrink_list_guarded': SHRINKS_GUARDED,
        'letters': [],
    }

    ocr_net = None
    torch_mod = None
    if bool(args.use_ocr_score):
        ocr_net, torch_mod = _load_ocr_model(args.ocr_weight_path, device=args.ocr_device)
    summary['ocr'] = {
        'enabled': bool(args.use_ocr_score),
        'loaded': bool(ocr_net is not None),
        'weight_path': str(args.ocr_weight_path),
        'ocr_score_weight': float(args.ocr_score_weight),
        'device': str(args.ocr_device),
    }

    bg = np.stack([m_u8, m_u8, m_u8], axis=-1).astype(np.float32)

    for idx in idxs:
        pk = f'skel_P_edge_{idx:03d}'
        gk = f'skel_G_edge_{idx:03d}'
        rk = f'skel_R_edge_{idx:03d}'
        ck = f'skel_char_edge_{idx:03d}'

        if pk not in z.files or gk not in z.files:
            continue
        P = np.asarray(z[pk], np.float64).reshape(-1, 2)
        E = norm_edges(np.asarray(z[gk], np.int32), P.shape[0])
        if P.shape[0] == 0 or E.shape[0] == 0:
            continue

        if rk in z.files:
            R0 = np.asarray(z[rk], np.float64).reshape(-1)
            if R0.size != P.shape[0]:
                if R0.size <= 1:
                    R0 = np.ones((P.shape[0],), np.float64)
                else:
                    R0 = np.interp(np.linspace(0, 1, P.shape[0]), np.linspace(0, 1, R0.size), R0)
        else:
            R0 = np.ones((P.shape[0],), np.float64)

        letter_ch = ''
        if ck in z.files:
            try:
                letter_ch = str(np.array(z[ck]).item())
            except Exception:
                letter_ch = ''

        # choose this letter region by explicit label->letter-index mapping when available; fallback to majority vote.
        Ps = P.copy()
        Ps[:, 0] *= float(W) / float(max(1, W0))
        Ps[:, 1] *= float(H) / float(max(1, H0))
        rid = _region_id_from_meta(region_label_meta, idx, letter_ch)
        if rid < 0:
            rid = _majority_region_id(region_labels, Ps)
        region = (region_labels == rid) & fg
        if np.sum(region) == 0:
            continue

        region_base = np.asarray(Image.fromarray((region.astype(np.uint8) * 255), 'L').resize((W0, H0), Image.Resampling.NEAREST), np.uint8) > 0

        raw_forbid_mask = np.zeros((H, W), dtype=bool)
        forbid_source_key = ''
        allow_forbid_this_idx = (forbid_only_set is None) or (int(idx) in forbid_only_set)
        if allow_forbid_this_idx and (forbid_npz is not None):
            forbid_keys = [f'forbid_edge_{idx:03d}', f'region10_edge_{idx:03d}']
            for fk in forbid_keys:
                if fk not in forbid_npz.files:
                    continue
                fm = np.asarray(forbid_npz[fk])
                if fm.ndim < 2:
                    continue
                fm = (fm > 0).astype(np.uint8) * 255
                if fm.shape != (H, W):
                    fm = np.asarray(Image.fromarray(fm, 'L').resize((W, H), Image.Resampling.NEAREST), np.uint8)
                raw_forbid_mask = (fm > 0)
                forbid_source_key = str(fk)
                break


        # scale search by region coverage
        SCALE_MAX = 6.0
        GROW = 1.08
        MAX_IT = 160
        PATIENCE = 12
        EPS = 1e-4

        P_fit = P.copy()
        fit_mode = 'none'
        fit_axis = 'none'
        fit_factor = 1.0
        exempt = {x.strip().lower() for x in str(args.aggressive_axis_fit_exempt).split(',') if x.strip()}
        ch_low = letter_ch.lower() if letter_ch else ''

        best_scale, best_cov, best_iou, best_out = _search_scale_for_region(
            P_fit, E, R0, region, H0, W0, H, W,
            scale_init=0.5, scale_max=SCALE_MAX, grow=GROW,
            max_it=MAX_IT, patience=PATIENCE, eps=EPS,
        )
        best_score = float(best_cov - 0.65 * best_out)

        if bool(args.aggressive_axis_fit_enable) and ch_low and (ch_low not in exempt):
            fmax = max(1.0, float(args.aggressive_axis_fit_max))
            steps = max(1, int(args.aggressive_axis_fit_steps))
            factors = np.linspace(1.0, fmax, steps)
            penalty = float(args.aggressive_axis_fit_outside_penalty)
            best_score = float(best_cov - penalty * best_out)

            for ax in ('x', 'y'):
                for f in factors:
                    if float(f) <= 1.0 + 1e-9:
                        continue
                    Pc = _axis_scale_points(P_fit, axis=ax, factor=float(f))
                    cs, cc, ci, co = _search_scale_for_region(Pc, E, R0, region, H0, W0, H, W,
                                                              scale_init=0.5, scale_max=SCALE_MAX, grow=GROW,
                                                              max_it=MAX_IT, patience=PATIENCE, eps=EPS)
                    sc = float(cc - penalty * co)
                    if sc > best_score + 1e-6:
                        best_score = sc
                        P_fit, best_scale, best_cov, best_iou, best_out = Pc, cs, cc, ci, co
                        fit_mode = 'aggressive_axis'
                        fit_axis = str(ax)
                        fit_factor = float(f)

        hull_exempt = {x.strip().lower() for x in str(args.convex_hull_fit_exempt).split(',') if x.strip()}
        if bool(args.convex_hull_fit_enable) and ch_low and (ch_low not in hull_exempt):
            fxs = np.linspace(1.0, max(1.0, float(args.convex_hull_fit_max_x)), max(1, int(args.convex_hull_fit_steps_x)))
            fys = np.linspace(1.0, max(1.0, float(args.convex_hull_fit_max_y)), max(1, int(args.convex_hull_fit_steps_y)))
            pen_h = float(args.convex_hull_fit_outside_penalty)
            allow_bi = bool(args.convex_hull_fit_allow_biaxial)
            best_score_h = float(best_cov - pen_h * best_out)

            for fx in fxs:
                for fy in fys:
                    fx = float(fx); fy = float(fy)
                    if fx <= 1.0 + 1e-9 and fy <= 1.0 + 1e-9:
                        continue
                    if (not allow_bi) and (fx > 1.0 + 1e-9) and (fy > 1.0 + 1e-9):
                        continue
                    Pc = _hull_stretch_points(P_fit, fx=fx, fy=fy)
                    cs, cc, ci, co = _search_scale_for_region(Pc, E, R0, region, H0, W0, H, W,
                                                              scale_init=0.5, scale_max=SCALE_MAX, grow=GROW,
                                                              max_it=MAX_IT, patience=PATIENCE, eps=EPS)
                    sc = float(cc - pen_h * co)
                    if sc > best_score_h + 1e-6:
                        best_score_h = sc
                        P_fit, best_scale, best_cov, best_iou, best_out = Pc, cs, cc, ci, co
                        fit_mode = 'convex_hull'
                        if fx > 1.0 + 1e-9 and fy > 1.0 + 1e-9:
                            fit_axis = 'xy'
                        elif fx > 1.0 + 1e-9:
                            fit_axis = 'x'
                        else:
                            fit_axis = 'y'
                        fit_factor = max(fx, fy)

        P = P_fit
        Ps = P.copy()
        Ps[:, 0] *= float(W) / float(max(1, W0))
        Ps[:, 1] *= float(H) / float(max(1, H0))
        R = np.clip(R0 * best_scale, 0.25, 220.0)
        junction_taper_info = {'enabled': bool(args.junction_taper_enable), 'changed': False, 'junctions': 0, 'endpoints': 0}
        power_owner = None
        if bool(args.junction_taper_enable):
            R, junction_taper_info, power_owner = _junction_taper_radii(
                P, E, R,
                cap_ratio=float(args.junction_taper_cap_ratio),
                gamma=float(args.junction_taper_gamma),
                min_radius=float(args.junction_taper_min_radius),
                region_base=region_base,
            )

        keep_mask = build_keep_mask(
            P, E, R, H0, W0, H, W,
            keep_r_ratio=float(args.keep_r_ratio),
            anchor_r=float(args.anchor_r),
        )

        endpoint_base_mask = build_endpoint_erode_mask(
            H, W, W0, H0,
            endpoint_json=args.endpoint_json,
            endpoint_erode_r=float(args.endpoint_erode_r),
        )
        forbid_logs_by_tag = {}

        # graph-distance-based overlap
        adj = [[] for _ in range(P.shape[0])]
        for a, b in E:
            adj[a].append(int(b))
            adj[b].append(int(a))
        D = all_pairs_hops(adj)

        endpoint_shrink_info = {'enabled': bool(args.endpoint_shrink_enable), 'iters': 0, 'hits': 0, 'changed': False}
        if bool(args.endpoint_shrink_enable):
            R, endpoint_shrink_info = _smooth_endpoint_radius_shrink(
                P, E, R, D,
                max_iters=int(args.endpoint_shrink_max_iters),
                far_hops=int(args.endpoint_shrink_far_hops),
                far_ratio=float(args.endpoint_shrink_far_ratio),
                near_ratio=float(args.endpoint_shrink_near_ratio),
                neighbor_hops=int(args.endpoint_shrink_neighbor_hops),
                alpha=float(args.endpoint_shrink_alpha),
            )
            # keep_mask should reflect updated radii after endpoint shrink
            keep_mask = build_keep_mask(
                P, E, R, H0, W0, H, W,
                keep_r_ratio=float(args.keep_r_ratio),
                anchor_r=float(args.anchor_r),
            )

        # explicit endpoint-vs-far overlap separation on base grid
        R, endpoint_sep_info = _enforce_endpoint_separation_base(
            P, E, R, D, region_base,
            far_ratio=float(args.endpoint_shrink_far_ratio),
            far_hops=int(args.endpoint_shrink_far_hops),
            iters=int(args.endpoint_sep_iters),
            alpha=float(args.endpoint_sep_alpha),
            neighbor_hops=max(int(args.endpoint_shrink_neighbor_hops), 4),
        )
        if bool(endpoint_sep_info.get('changed', False)):
            keep_mask = build_keep_mask(
                P, E, R, H0, W0, H, W,
                keep_r_ratio=float(args.keep_r_ratio),
                anchor_r=float(args.anchor_r),
            )

        export_rx_guarded = bool(getattr(args, 'export_rx_guarded', True))
        ov_by_T = {}
        pairs_by_T = {}
        for T in (T_LIST if export_rx_guarded else []):
            ov = np.zeros((H0, W0), dtype=bool)
            pairs = 0
            for i in range(P.shape[0]):
                xi, yi, ri = float(P[i, 0]), float(P[i, 1]), float(R[i])
                for j in range(i + 1, P.shape[0]):
                    if D[i, j] >= 10 ** 9 or D[i, j] <= T:
                        continue
                    xj, yj, rj = float(P[j, 0]), float(P[j, 1]), float(R[j])
                    if np.hypot(xi - xj, yi - yj) >= (ri + rj):
                        continue
                    if not (np.isfinite(xi) and np.isfinite(yi) and np.isfinite(ri) and np.isfinite(xj) and np.isfinite(yj) and np.isfinite(rj)):
                        continue
                    x0 = max(0, int(np.floor(min(xi - ri, xj - rj) - 1)))
                    x1 = min(W0 - 1, int(np.ceil(max(xi + ri, xj + rj) + 1)))
                    y0 = max(0, int(np.floor(min(yi - ri, yj - rj) - 1)))
                    y1 = min(H0 - 1, int(np.ceil(max(yi + ri, yj + rj) + 1)))
                    if x0 > x1 or y0 > y1:
                        continue
                    yy, xx = np.mgrid[y0:y1 + 1, x0:x1 + 1]
                    m1 = ((xx - xi) ** 2 + (yy - yi) ** 2) <= ri * ri
                    m2 = ((xx - xj) ** 2 + (yy - yj) ** 2) <= rj * rj
                    rg = region_base[y0:y1 + 1, x0:x1 + 1]
                    o = (m1 & rg) & (m2 & rg)
                    if o.sum() == 0:
                        continue
                    ov[y0:y1 + 1, x0:x1 + 1] |= o
                    pairs += 1
            ov_by_T[T] = np.asarray(Image.fromarray((ov.astype(np.uint8) * 255), 'L').resize((W, H), Image.Resampling.NEAREST), np.uint8) > 0
            pairs_by_T[T] = pairs

        # hollow-fix (radius-only): if enclosed hollow appears, smoothly reduce endpoint-neighborhood radii
        if bool(args.hollow_fix_enable) and export_rx_guarded and len(T_LIST) > 0:
            T0 = int(min(T_LIST))
            ov0 = ov_by_T[T0]
            cand_probe = region & (~(shrink_overlap(ov0, 1.0) & (~keep_mask)))
            cand_probe = cand_probe & (~endpoint_erode_mask)
            if _has_large_hollow(cand_probe, region, min_hole_area=int(args.hollow_min_area)):
                R2, hollow_shrink_info = _smooth_endpoint_radius_shrink(
                    P, E, R, D,
                    max_iters=int(args.hollow_radius_iters),
                    far_hops=int(args.endpoint_shrink_far_hops),
                    near_ratio=float(args.endpoint_shrink_near_ratio),
                    neighbor_hops=int(args.hollow_radius_neighbor_hops),
                    alpha=float(args.hollow_radius_alpha),
                )
                if bool(hollow_shrink_info.get('changed', False)):
                    R = R2
                    keep_mask = build_keep_mask(
                        P, E, R, H0, W0, H, W,
                        keep_r_ratio=float(args.keep_r_ratio),
                        anchor_r=float(args.anchor_r),
                    )
                    # rebuild overlap maps with updated radii
                    ov_by_T = {}
                    pairs_by_T = {}
                    for T in (T_LIST if export_rx_guarded else []):
                        ov = np.zeros((H0, W0), dtype=bool)
                        pairs = 0
                        for i in range(P.shape[0]):
                            xi, yi, ri = float(P[i, 0]), float(P[i, 1]), float(R[i])
                            for j in range(i + 1, P.shape[0]):
                                if D[i, j] >= 10 ** 9 or D[i, j] <= T:
                                    continue
                                xj, yj, rj = float(P[j, 0]), float(P[j, 1]), float(R[j])
                                if np.hypot(xi - xj, yi - yj) >= (ri + rj):
                                    continue
                                if not (np.isfinite(xi) and np.isfinite(yi) and np.isfinite(ri) and np.isfinite(xj) and np.isfinite(yj) and np.isfinite(rj)):
                                    continue
                                x0 = max(0, int(np.floor(min(xi - ri, xj - rj) - 1)))
                                x1 = min(W0 - 1, int(np.ceil(max(xi + ri, xj + rj) + 1)))
                                y0 = max(0, int(np.floor(min(yi - ri, yj - rj) - 1)))
                                y1 = min(H0 - 1, int(np.ceil(max(yi + ri, yj + rj) + 1)))
                                if x0 > x1 or y0 > y1:
                                    continue
                                yy, xx = np.mgrid[y0:y1 + 1, x0:x1 + 1]
                                m1 = ((xx - xi) ** 2 + (yy - yi) ** 2) <= ri * ri
                                m2 = ((xx - xj) ** 2 + (yy - yj) ** 2) <= rj * rj
                                rg = region_base[y0:y1 + 1, x0:x1 + 1]
                                o = (m1 & rg) & (m2 & rg)
                                if o.sum() == 0:
                                    continue
                                ov[y0:y1 + 1, x0:x1 + 1] |= o
                                pairs += 1
                        ov_by_T[T] = np.asarray(Image.fromarray((ov.astype(np.uint8) * 255), 'L').resize((W, H), Image.Resampling.NEAREST), np.uint8) > 0
                        pairs_by_T[T] = pairs
            else:
                hollow_shrink_info = {'enabled': True, 'iters': 0, 'hits': 0, 'changed': False}
        else:
            hollow_shrink_info = {'enabled': bool(args.hollow_fix_enable), 'iters': 0, 'hits': 0, 'changed': False}


        rows = []
        # guarded candidates
        for T in (T_LIST if export_rx_guarded else []):
            ov = ov_by_T[T]
            for sh in SHRINKS_GUARDED:
                ovs = shrink_overlap(ov, sh)
                del_safe = ovs & (~keep_mask)
                cand = region & (~del_safe)
                cand = cand & (~endpoint_erode_mask)
                # hollow fix is handled by radius-only pre-adjustment
                rem_ratio = float(np.sum(del_safe)) / max(float(np.sum(region)), 1.0)
                iou_cur = iou(cand, region)
                ocr_ch = letter_ch if letter_ch else ''
                p_ocr = _ocr_prob_char(ocr_net, torch_mod, cand, ocr_ch) if bool(args.use_ocr_score) else 0.0
                score = float(iou_cur + 0.12 * math.log1p(max(0.0, pairs_by_T[T])) + 0.35 * rem_ratio + float(args.ocr_score_weight) * p_ocr)
                rows.append({
                    'mode': 'guarded',
                    'T': int(T),
                    'shrink': float(sh),
                    'iou': float(iou_cur),
                    'pairs': int(pairs_by_T[T]),
                    'removed_ratio': float(rem_ratio),
                    'p_ocr': float(p_ocr),
                    'score': float(score),
                })

        # pure shrink candidates
        if bool(args.include_pure_shrink) and export_rx_guarded:
            pure_mode = str(getattr(args, 'pure_shrink_mode', 'edt'))
            skel = None
            dist = None
            q = None
            sdf = None
            if pure_mode == 'edt':
                M0 = render(P, E, np.maximum(R, 0.8), H0, W0)
                skel = np.asarray(Image.fromarray((M0.astype(np.uint8) * 255), 'L').resize((W, H), Image.Resampling.NEAREST), np.uint8) > 0
                dist = ndi.distance_transform_edt(~skel).astype(np.float32)
                dv = dist[region]
                if dv.size == 0:
                    dist = None
                else:
                    q = max(1e-6, float(np.percentile(dv, 95.0)))
            elif pure_mode == 'sdf':
                sh_base = 0.1
                M0_base = _render_radius_field(P, E, np.asarray(R, dtype=np.float64) * float(sh_base), H0, W0, min_radius=0.0)
                M_base = np.asarray(Image.fromarray((M0_base.astype(np.uint8) * 255), 'L').resize((W, H), Image.Resampling.BILINEAR), np.uint8) > 127
                in_d = ndi.distance_transform_edt(M_base).astype(np.float32)
                out_d = ndi.distance_transform_edt(~M_base).astype(np.float32)
                sdf = in_d - out_d
                dv = in_d[M_base & region]
                q = max(1e-6, float(np.percentile(dv, 90.0))) if dv.size > 0 else 1.0

            if (pure_mode == 'radius_field') or (pure_mode == 'sdf') or (dist is not None):
                for sh in SHRINKS_GUARDED:
                    cand = _pure_shrink_mask(P, E, R, region, endpoint_erode_mask, H0, W0, H, W, sh, pure_mode, dist=dist, skel=skel, q=q, sdf=sdf, tangent_extend_enable=bool(args.tangent_extend_enable), tangent_extend_scale=float(args.tangent_extend_scale), tangent_extend_max_px=float(args.tangent_extend_max_px), topology_guard_enable=bool(args.topology_guard_enable))
                    rem_ratio = 1.0 - float(np.sum(cand)) / max(float(np.sum(region)), 1.0)
                    rem_ratio = float(np.clip(rem_ratio, 0.0, 1.0))
                    iou_cur = iou(cand, region)
                    ocr_ch = letter_ch if letter_ch else ''
                    p_ocr = _ocr_prob_char(ocr_net, torch_mod, cand, ocr_ch) if bool(args.use_ocr_score) else 0.0
                    score = float(iou_cur + 0.20 * rem_ratio + 0.02 + float(args.ocr_score_weight) * p_ocr)
                    rows.append({
                        'mode': 'pure',
                        'T': -1,
                        'shrink': float(sh),
                        'iou': float(iou_cur),
                        'pairs': 0,
                        'removed_ratio': float(rem_ratio),
                        'p_ocr': float(p_ocr),
                        'score': float(score),
                    })

        rows_sorted = sorted(rows, key=lambda r: (r['score'], r['iou']), reverse=True)

        min_rr = max(0.0, float(args.min_removed_ratio))
        rows_nontrivial = [r for r in rows_sorted if float(r.get('removed_ratio', 0.0)) >= min_rr]
        if rows_nontrivial:
            topk = rows_nontrivial[:max(1, int(args.topk))]
        else:
            topk = rows_sorted[:max(1, int(args.topk))]
        letter_tag = f'edge_{idx:03d}' + (f'_{letter_ch}' if letter_ch else '')
        ldir = out_dir / 'letters' / letter_tag
        _ensure_dir(ldir)
        pdir = out_dir / 'powers'
        if bool(args.junction_taper_enable) and (power_owner is not None):
            K = int(np.max(power_owner)) + 1 if np.any(power_owner >= 0) else 0
            pal = np.array([
                [0, 0, 0], [230, 57, 70], [29, 185, 84], [66, 135, 245], [245, 158, 11],
                [168, 85, 247], [20, 184, 166], [244, 114, 182], [132, 204, 22], [251, 146, 60],
                [14, 165, 233], [163, 230, 53],
            ], dtype=np.uint8)
            owner_vis = np.zeros((H0, W0, 3), dtype=np.uint8)
            if K > 0:
                for bi in range(K):
                    m = (power_owner == bi)
                    owner_vis[m] = pal[1 + (bi % (len(pal) - 1))]
            owner_vis[~region_base] = np.array([0, 0, 0], dtype=np.uint8)
            Image.fromarray(owner_vis, mode='RGB').resize((W, H), Image.Resampling.NEAREST).save(pdir / f'{letter_tag}_owner_map.png')
            ov = bg.copy()
            mreg = np.asarray(Image.fromarray((region_base.astype(np.uint8) * 255), 'L').resize((W, H), Image.Resampling.NEAREST), np.uint8) > 0
            own_h = np.asarray(Image.fromarray(owner_vis, mode='RGB').resize((W, H), Image.Resampling.NEAREST), np.uint8)
            ov[mreg] = np.clip(0.50 * ov[mreg] + 0.50 * own_h[mreg].astype(np.float32), 0, 255)
            Image.fromarray(np.clip(ov, 0, 255).astype(np.uint8), mode='RGB').save(pdir / f'{letter_tag}_owner_overlay.png')

        long_chain_info = {'enabled': False, 'short_circuited': True}

        for rank, r in enumerate(topk, 1):
            tag = f'r{rank}_{r.get("mode","guarded")}_T_{r["T"]}_sh_{_format_shrink_tag(r["shrink"])}'
            if r.get('mode','guarded') == 'pure':
                pure_mode = str(getattr(args, 'pure_shrink_mode', 'edt'))
                if pure_mode == 'edt':
                    M0 = render(P, E, np.maximum(R, 0.8), H0, W0)
                    skel = np.asarray(Image.fromarray((M0.astype(np.uint8) * 255), 'L').resize((W, H), Image.Resampling.NEAREST), np.uint8) > 0
                    dist = ndi.distance_transform_edt(~skel).astype(np.float32)
                    q = max(1e-6, float(np.percentile(dist[region], 95.0))) if np.any(region) else 1e-6
                    sdf = None
                elif pure_mode == 'sdf':
                    sh_base = 0.1
                    M0_base = _render_radius_field(P, E, np.asarray(R, dtype=np.float64) * float(sh_base), H0, W0, min_radius=0.0)
                    M_base = np.asarray(Image.fromarray((M0_base.astype(np.uint8) * 255), 'L').resize((W, H), Image.Resampling.BILINEAR), np.uint8) > 127
                    in_d = ndi.distance_transform_edt(M_base).astype(np.float32)
                    out_d = ndi.distance_transform_edt(~M_base).astype(np.float32)
                    sdf = in_d - out_d
                    dv = in_d[M_base & region]
                    q = max(1e-6, float(np.percentile(dv, 90.0))) if dv.size > 0 else 1.0
                    skel, dist = None, None
                else:
                    skel, dist, q, sdf = None, None, None, None
                cand_pre = _pure_shrink_mask(P, E, R, region, endpoint_base_mask, H0, W0, H, W, float(r['shrink']), pure_mode, dist=dist, skel=skel, q=q, sdf=sdf, tangent_extend_enable=bool(args.tangent_extend_enable), tangent_extend_scale=float(args.tangent_extend_scale), tangent_extend_max_px=float(args.tangent_extend_max_px), topology_guard_enable=bool(args.topology_guard_enable))
                del_safe_base = region & (~cand_pre)
            else:
                ov = ov_by_T[int(r['T'])]
                ovs = shrink_overlap(ov, float(r['shrink']))
                del_safe = ovs & (~keep_mask)
                cand_pre = region & (~del_safe)
                cand_pre = cand_pre & (~endpoint_base_mask)
                del_safe_base = region & (~cand_pre)

            result_forbid_mask, result_forbid_log = _compute_forbid_coverage_for_candidate(
                raw_forbid_mask=raw_forbid_mask,
                fill_mask=cand_pre,
                region_mask=region,
                idx=idx,
                letter_ch=letter_ch,
                source_key=forbid_source_key,
                tag=tag,
                only_no_region=bool(getattr(args, 'only_no_region', False)),
                keep_ratio=0.90,
                cover_dilate_px=1,
            )
            endpoint_erode_mask = endpoint_base_mask | result_forbid_mask
            cand = cand_pre & (~result_forbid_mask)
            del_safe = region & (~cand)

            i_lock_mask = np.zeros_like(cand, dtype=bool)
            if letter_ch == 'i':
                cand, i_lock_mask, _iinfo = _postprocess_letter_i(cand, Ps_full=Ps, E_full=E, min_gap_px=2.0, toward_erode_px=3.0, return_lock=True)
                cand = cand & region & (~endpoint_erode_mask)
                i_lock_mask = i_lock_mask & region & (~endpoint_erode_mask)

            out = bg.copy()
            out[cand] = np.clip(0.58 * out[cand] + 0.42 * np.array([255, 95, 95], np.float32), 0, 255)
            out[del_safe] = np.array([255, 30, 30], np.float32)
            out[keep_mask] = np.clip(0.6 * out[keep_mask] + 0.4 * np.array([80, 180, 255], np.float32), 0, 255)
            out[endpoint_erode_mask] = np.array([255, 255, 0], np.float32)
            forbid_logs_by_tag[tag] = result_forbid_log
            Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).save(ldir / f'{tag}_overlay.png')
            out_red = bg.copy()
            out_red[cand] = np.clip(0.55 * out_red[cand] + 0.45 * np.array([255, 0, 0], np.float32), 0, 255)
            if letter_ch == 'i' and np.any(i_lock_mask):
                out_red[i_lock_mask] = np.array([0, 255, 255], np.float32)
            Image.fromarray(np.clip(out_red, 0, 255).astype(np.uint8)).save(ldir / f'{tag}_overlay_red.png')
            Image.fromarray((cand.astype(np.uint8) * 255), mode='L').save(ldir / f'{tag}_mask.png')
            prep_for_ocr(cand).save(ldir / f'{tag}_ocr.png')

        if np.any(region):
            pure_mode = str(getattr(args, 'pure_shrink_mode', 'edt'))
            skel_pure = None
            dist_pure = None
            q_pure = None
            sdf_pure = None
            if pure_mode == 'edt':
                M0_pure = render(P, E, np.maximum(R, 0.8), H0, W0)
                skel_pure = np.asarray(Image.fromarray((M0_pure.astype(np.uint8) * 255), 'L').resize((W, H), Image.Resampling.NEAREST), np.uint8) > 0
                dist_pure = ndi.distance_transform_edt(~skel_pure).astype(np.float32)
                q_pure = max(1e-6, float(np.percentile(dist_pure[region], 95.0)))
            elif pure_mode == 'sdf':
                sh_base = 0.1
                M0_base = _render_radius_field(P, E, np.asarray(R, dtype=np.float64) * float(sh_base), H0, W0, min_radius=0.0)
                M_base = np.asarray(Image.fromarray((M0_base.astype(np.uint8) * 255), 'L').resize((W, H), Image.Resampling.BILINEAR), np.uint8) > 127
                in_d = ndi.distance_transform_edt(M_base).astype(np.float32)
                out_d = ndi.distance_transform_edt(~M_base).astype(np.float32)
                sdf_pure = in_d - out_d
                dv = in_d[M_base & region]
                q_pure = max(1e-6, float(np.percentile(dv, 90.0))) if dv.size > 0 else 1.0

            for sh in SHRINKS_ALL:
                sh_tag = _format_shrink_tag(sh)
                tag = f'pure_T_-1_sh_{sh_tag}'
                cand_pre = _pure_shrink_mask(P, E, R, region, endpoint_base_mask, H0, W0, H, W, sh, pure_mode, dist=dist_pure, skel=skel_pure, q=q_pure, sdf=sdf_pure, tangent_extend_enable=bool(args.tangent_extend_enable), tangent_extend_scale=float(args.tangent_extend_scale), tangent_extend_max_px=float(args.tangent_extend_max_px), topology_guard_enable=bool(args.topology_guard_enable))
                result_forbid_mask, result_forbid_log = _compute_forbid_coverage_for_candidate(
                    raw_forbid_mask=raw_forbid_mask,
                    fill_mask=cand_pre,
                    region_mask=region,
                    idx=idx,
                    letter_ch=letter_ch,
                    source_key=forbid_source_key,
                    tag=tag,
                    only_no_region=bool(getattr(args, 'only_no_region', False)),
                    keep_ratio=0.90,
                    cover_dilate_px=1,
                )
                endpoint_erode_mask = endpoint_base_mask | result_forbid_mask
                cand = cand_pre & (~result_forbid_mask)
                i_lock_mask = np.zeros_like(cand, dtype=bool)
                if letter_ch == 'i':
                    cand, i_lock_mask, _iinfo = _postprocess_letter_i(cand, Ps_full=Ps, E_full=E, min_gap_px=2.0, toward_erode_px=3.0, return_lock=True)
                    cand = cand & region & (~endpoint_erode_mask)
                i_lock_mask = i_lock_mask & region & (~endpoint_erode_mask)
                del_safe = region & (~cand)
                forbid_logs_by_tag[tag] = result_forbid_log

                out = bg.copy()
                out[cand] = np.clip(0.58 * out[cand] + 0.42 * np.array([255, 95, 95], np.float32), 0, 255)
                out[del_safe] = np.array([255, 30, 30], np.float32)
                out[keep_mask] = np.clip(0.6 * out[keep_mask] + 0.4 * np.array([80, 180, 255], np.float32), 0, 255)
                out[endpoint_erode_mask] = np.array([255, 255, 0], np.float32)

                sh_tag = _format_shrink_tag(sh)
                tag = f'pure_T_-1_sh_{sh_tag}'
                Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).save(ldir / f'{tag}_overlay.png')
                out_red = bg.copy()
                out_red[cand] = np.clip(0.55 * out_red[cand] + 0.45 * np.array([255, 0, 0], np.float32), 0, 255)
                if letter_ch == 'i' and np.any(i_lock_mask):
                    out_red[i_lock_mask] = np.array([0, 255, 255], np.float32)
                Image.fromarray(np.clip(out_red, 0, 255).astype(np.uint8)).save(ldir / f'shrink_{sh_tag}_overlay.png')
                Image.fromarray(np.clip(out_red, 0, 255).astype(np.uint8)).save(ldir / f'sh_{sh_tag}_overlay.png')
                Image.fromarray(np.clip(out_red, 0, 255).astype(np.uint8)).save(ldir / f'{tag}_overlay_red.png')
                Image.fromarray((cand.astype(np.uint8) * 255), mode='L').save(ldir / f'{tag}_mask.png')
                prep_for_ocr(cand).save(ldir / f'{tag}_ocr.png')

            if pure_mode == 'sdf' and bool(getattr(args, 'sdf_topology_limit_enable', True)):
                base_cand = _pure_shrink_mask(
                    P, E, R, region, endpoint_erode_mask, H0, W0, H, W,
                    0.1, pure_mode, dist=dist_pure, skel=skel_pure, q=q_pure, sdf=sdf_pure,
                    tangent_extend_enable=bool(args.tangent_extend_enable),
                    tangent_extend_scale=float(args.tangent_extend_scale),
                    tangent_extend_max_px=float(args.tangent_extend_max_px),
                    topology_guard_enable=bool(args.topology_guard_enable),
                )
                if letter_ch == 'i':
                    base_cand = _postprocess_letter_i(base_cand, Ps_full=Ps, E_full=E, min_gap_px=2.0, toward_erode_px=3.0, return_lock=False)
                    base_cand = base_cand & region & (~endpoint_erode_mask)
                sig0 = _topology_signature(base_cand, min_area=8)

                sh = 1.0
                step = max(1e-3, float(getattr(args, 'sdf_topology_step', 0.05)))
                sh_max = max(1.0, float(getattr(args, 'sdf_topology_max_shrink', 6.0)))
                best_sh = 1.0
                best_cand = _pure_shrink_mask(
                    P, E, R, region, endpoint_erode_mask, H0, W0, H, W,
                    best_sh, pure_mode, dist=dist_pure, skel=skel_pure, q=q_pure, sdf=sdf_pure,
                    tangent_extend_enable=bool(args.tangent_extend_enable),
                    tangent_extend_scale=float(args.tangent_extend_scale),
                    tangent_extend_max_px=float(args.tangent_extend_max_px),
                    topology_guard_enable=bool(args.topology_guard_enable),
                )
                if letter_ch == 'i':
                    best_cand = _postprocess_letter_i(best_cand, Ps_full=Ps, E_full=E, min_gap_px=2.0, toward_erode_px=3.0, return_lock=False)
                    best_cand = best_cand & region & (~endpoint_erode_mask)

                while sh + step <= sh_max + 1e-9:
                    sh = sh + step
                    cand_t = _pure_shrink_mask(
                        P, E, R, region, endpoint_erode_mask, H0, W0, H, W,
                        sh, pure_mode, dist=dist_pure, skel=skel_pure, q=q_pure, sdf=sdf_pure,
                        tangent_extend_enable=bool(args.tangent_extend_enable),
                        tangent_extend_scale=float(args.tangent_extend_scale),
                        tangent_extend_max_px=float(args.tangent_extend_max_px),
                        topology_guard_enable=bool(args.topology_guard_enable),
                    )
                    if letter_ch == 'i':
                        cand_t = _postprocess_letter_i(cand_t, Ps_full=Ps, E_full=E, min_gap_px=2.0, toward_erode_px=3.0, return_lock=False)
                        cand_t = cand_t & region & (~endpoint_erode_mask)
                    sig_t = _topology_signature(cand_t, min_area=8)
                    if sig_t != sig0:
                        break
                    best_sh = sh
                    best_cand = cand_t

                out_lim = bg.copy()
                out_lim[best_cand] = np.clip(0.55 * out_lim[best_cand] + 0.45 * np.array([255, 0, 0], np.float32), 0, 255)
                Image.fromarray(np.clip(out_lim, 0, 255).astype(np.uint8)).save(ldir / 'sdf_topology_limit_overlay.png')
                Image.fromarray((best_cand.astype(np.uint8) * 255), mode='L').save(ldir / 'sdf_topology_limit_mask.png')
                (ldir / 'sdf_topology_limit.json').write_text(json.dumps(_to_jsonable({
                    'base_signature': sig0,
                    'best_safe_shrink': float(best_sh),
                    'step': float(step),
                    'max_shrink': float(sh_max),
                }), indent=2), encoding='utf-8')

        (ldir / 'summary_topk.json').write_text(json.dumps(_to_jsonable({
            'idx': int(idx),
            'char': letter_ch,
            'region_id': int(rid),
            'scale_selected': float(best_scale),
            'fit_mode': str(fit_mode),
            'fit_axis': str(fit_axis),
            'fit_factor': float(fit_factor),
            'long_chain_viz': long_chain_info,
            'best_coverage': float(best_cov),
            'iou_at_best_coverage': float(best_iou),
            'keep_r_ratio': float(args.keep_r_ratio),
            'anchor_r': float(args.anchor_r),
            'endpoint_erode_r': float(args.endpoint_erode_r),
            'junction_taper': junction_taper_info,
            'endpoint_shrink': dict(endpoint_shrink_info, far_ratio=float(args.endpoint_shrink_far_ratio), far_hops=int(args.endpoint_shrink_far_hops)),
            'endpoint_separation': endpoint_sep_info,
            'topk': topk,
            'min_removed_ratio': float(args.min_removed_ratio),
            'include_pure_shrink': bool(args.include_pure_shrink),
            'pure_shrink_mode': str(args.pure_shrink_mode),
            'junction_taper_enable': bool(args.junction_taper_enable),
            'junction_taper_cap_ratio': float(args.junction_taper_cap_ratio),
            'junction_taper_gamma': float(args.junction_taper_gamma),
            'junction_taper_min_radius': float(args.junction_taper_min_radius),
            'tangent_extend_enable': bool(args.tangent_extend_enable),
            'tangent_extend_scale': float(args.tangent_extend_scale),
            'tangent_extend_max_px': float(args.tangent_extend_max_px),
            'topology_guard_enable': bool(args.topology_guard_enable),
        }), indent=2), encoding='utf-8')
        (ldir / 'all_scores.json').write_text(json.dumps(_to_jsonable(rows_sorted), indent=2), encoding='utf-8')
        if len(forbid_logs_by_tag) > 0:
            (ldir / 'forbid_coverage_by_tag.json').write_text(json.dumps(_to_jsonable(forbid_logs_by_tag), indent=2), encoding='utf-8')
            for _tag, _log in forbid_logs_by_tag.items():
                (ldir / f'{_tag}_forbid_coverage.json').write_text(json.dumps(_to_jsonable(_log), indent=2), encoding='utf-8')

        summary['letters'].append({
            'idx': int(idx),
            'char': letter_ch,
            'region_id': int(rid),
            'dir': str(ldir),
            'topk_count': int(len(topk)),
        })

    sp = out_dir / 'summary.json'
    sp.write_text(json.dumps(_to_jsonable(summary), indent=2), encoding='utf-8')
    print('[done]', sp)


if __name__ == '__main__':
    main()
