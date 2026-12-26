#!/usr/bin/env python3
import argparse
import json
import subprocess
import sys
import re
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy.interpolate import Rbf
from scipy import ndimage as ndi
from scipy.interpolate import splprep, splev
from skimage import measure, draw as skdraw
from graph_arap_fitter import GraphArapConfig, evaluate_graph_fit, fit_graph_arap
from release_defaults import LEGACY_HULL_SHARED_DEFAULTS


def cross(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def convex_hull_idx(pts):
    if len(pts) <= 1:
        return list(range(len(pts)))
    order = sorted(range(len(pts)), key=lambda i: (pts[i, 0], pts[i, 1]))
    lo = []
    for i in order:
        while len(lo) >= 2 and cross(pts[lo[-2]], pts[lo[-1]], pts[i]) <= 1e-9:
            lo.pop()
        lo.append(i)
    up = []
    for i in reversed(order):
        while len(up) >= 2 and cross(pts[up[-2]], pts[up[-1]], pts[i]) <= 1e-9:
            up.pop()
        up.append(i)
    hull = lo[:-1] + up[:-1]
    out = []
    seen = set()
    for i in hull:
        if i not in seen:
            out.append(i)
            seen.add(i)
    return out


def ray_tmax(c, u, poly):
    best = None
    ux, uy = u
    for i in range(len(poly)):
        a = poly[i]
        b = poly[(i + 1) % len(poly)]
        vx, vy = b[0] - a[0], b[1] - a[1]
        det = ux * (-vy) - uy * (-vx)
        if abs(det) < 1e-9:
            continue
        rx, ry = a[0] - c[0], a[1] - c[1]
        t = (rx * (-vy) - ry * (-vx)) / det
        s = (ux * ry - uy * rx) / det
        if t >= 0 and -1e-7 <= s <= 1 + 1e-7:
            if best is None or t < best:
                best = t
    return best


def _resample_closed_poly(poly, n):
    poly=np.asarray(poly,float)
    if len(poly)==0:
        return np.zeros((0,2),float)
    if len(poly)==1:
        return np.repeat(poly,n,axis=0)
    seg=[]
    for i in range(len(poly)):
        a=poly[i]; b=poly[(i+1)%len(poly)]
        seg.append(np.hypot(*(b-a)))
    seg=np.asarray(seg,float)
    per=float(seg.sum())
    if per<1e-9:
        return np.repeat(poly[:1],n,axis=0)
    cum=np.concatenate([[0.0], np.cumsum(seg)])
    ts=np.linspace(0.0, per, n, endpoint=False)
    out=[]
    for t in ts:
        i=int(np.searchsorted(cum, t, side='right')-1)
        i=max(0,min(i,len(poly)-1))
        l=seg[i]
        if l<1e-12:
            out.append(poly[i]); continue
        u=(t-cum[i])/l
        a=poly[i]; b=poly[(i+1)%len(poly)]
        out.append((1-u)*a+u*b)
    return np.asarray(out,float)


def _cyclic_best_shift(A,B):
    # A,B: (n,2)
    n=len(A)
    best=0; bestv=None
    for k in range(n):
        Bb=np.roll(B,k,axis=0)
        v=float(np.mean(np.sum((A-Bb)**2,axis=1)))
        if bestv is None or v<bestv:
            bestv=v; best=k
    return best


def _cyclic_best_alignment(A, B):
    A = np.asarray(A, dtype=np.float64).reshape(-1, 2)
    B = np.asarray(B, dtype=np.float64).reshape(-1, 2)
    best = None
    for reversed_order, candidate in ((False, B), (True, B[::-1])):
        shift = _cyclic_best_shift(A, candidate)
        aligned = np.roll(candidate, shift, axis=0)
        cost = float(np.mean(np.sum((A - aligned) ** 2, axis=1)))
        if best is None or cost < best['cost']:
            best = {
                'points': aligned,
                'shift': int(shift),
                'reversed': bool(reversed_order),
                'cost': cost,
            }
    return best


def _nearest_sqdist(A, B):
    """Return per-point nearest squared distance from A to B."""
    # A:(na,2), B:(nb,2)
    if len(A) == 0 or len(B) == 0:
        return np.full((len(A),), np.inf, dtype=np.float64)
    d2 = np.sum((A[:, None, :] - B[None, :, :]) ** 2, axis=2)
    return np.min(d2, axis=1)


def _chamfer_cost(A, B):
    """Symmetric euclidean fitting cost (squared)."""
    da = _nearest_sqdist(A, B)
    db = _nearest_sqdist(B, A)
    return float(np.mean(da) + np.mean(db))


def _edge_cross_count(P, edges):
    P = np.asarray(P, dtype=np.float64).reshape(-1, 2)
    E = [(int(a), int(b)) for a, b in edges if 0 <= int(a) < len(P) and 0 <= int(b) < len(P) and int(a) != int(b)]
    n = len(E)
    if n <= 1:
        return 0
    c = 0
    for i in range(n):
        a, b = E[i]
        A = P[a]; B = P[b]
        for j in range(i + 1, n):
            u, v = E[j]
            if len({a, b, u, v}) < 4:
                continue
            C = P[u]; D = P[v]
            if _seg_cross(A, B, C, D):
                c += 1
    return int(c)


def _hull_auto_pick(mapped_rad, mapped_tps, tgt_fit, edges, cross_w=250.0):
    rad = np.asarray(mapped_rad, dtype=np.float64).reshape(-1, 2)
    tps = np.asarray(mapped_tps, dtype=np.float64).reshape(-1, 2)
    T = np.asarray(tgt_fit, dtype=np.float64).reshape(-1, 2)

    s_rad = float(_chamfer_cost(rad, T))
    s_tps = float(_chamfer_cost(tps, T))
    c_rad = int(_edge_cross_count(rad, edges)) if len(rad) > 0 else 0
    c_tps = int(_edge_cross_count(tps, edges)) if len(tps) > 0 else 0

    S_rad = float(s_rad + float(cross_w) * float(c_rad))
    S_tps = float(s_tps + float(cross_w) * float(c_tps))

    if S_rad <= S_tps:
        return rad, 'radial', {'radial': {'score': S_rad, 'chamfer': s_rad, 'cross': c_rad}, 'tps': {'score': S_tps, 'chamfer': s_tps, 'cross': c_tps}}
    return tps, 'tps', {'radial': {'score': S_rad, 'chamfer': s_rad, 'cross': c_rad}, 'tps': {'score': S_tps, 'chamfer': s_tps, 'cross': c_tps}}


def _concave_outline_from_skeleton_graph(P, edges, pad=6, dilate_iter=2, close_iter=1, simplify_tol=1.5):
    P = np.asarray(P, dtype=np.float64).reshape(-1, 2)
    E = [(int(a), int(b)) for a, b in edges if 0 <= int(a) < len(P) and 0 <= int(b) < len(P) and int(a) != int(b)]
    if len(P) < 2:
        return np.zeros((0, 2), dtype=np.float64), {'ok': False, 'reason': 'too_few_points'}

    x0 = float(np.min(P[:, 0]))
    y0 = float(np.min(P[:, 1]))
    x1 = float(np.max(P[:, 0]))
    y1 = float(np.max(P[:, 1]))
    W = int(max(8, np.ceil(x1 - x0 + 1 + 2 * pad)))
    H = int(max(8, np.ceil(y1 - y0 + 1 + 2 * pad)))

    X = np.zeros((H, W), dtype=bool)
    offs = np.array([x0 - pad, y0 - pad], dtype=np.float64)

    for a, b in E:
        pa = P[a] - offs
        pb = P[b] - offs
        rr, cc = skdraw.line(int(round(pa[1])), int(round(pa[0])), int(round(pb[1])), int(round(pb[0])))
        rr = np.clip(rr, 0, H - 1)
        cc = np.clip(cc, 0, W - 1)
        X[rr, cc] = True

    for q in P:
        qi = q - offs
        x = int(np.clip(round(qi[0]), 0, W - 1))
        y = int(np.clip(round(qi[1]), 0, H - 1))
        X[y, x] = True

    if not np.any(X):
        return np.zeros((0, 2), dtype=np.float64), {'ok': False, 'reason': 'empty_raster'}

    X = ndi.binary_dilation(X, iterations=max(1, int(dilate_iter)))
    X = ndi.binary_closing(X, iterations=max(0, int(close_iter)))
    X = ndi.binary_fill_holes(X)

    conts = measure.find_contours(X.astype(np.uint8), level=0.5)
    if len(conts) == 0:
        return np.zeros((0, 2), dtype=np.float64), {'ok': False, 'reason': 'no_contour'}

    c = max(conts, key=lambda z: float(len(z)))
    # contour is (row, col)
    poly = np.stack([c[:, 1], c[:, 0]], axis=1)
    poly = measure.approximate_polygon(poly, tolerance=float(max(0.1, simplify_tol)))

    if len(poly) >= 2 and np.linalg.norm(poly[0] - poly[-1]) < 1e-6:
        poly = poly[:-1]
    if len(poly) < 3:
        return np.zeros((0, 2), dtype=np.float64), {'ok': False, 'reason': 'degenerate_poly'}

    poly[:, 0] += offs[0]
    poly[:, 1] += offs[1]
    return np.asarray(poly, dtype=np.float64), {'ok': True, 'verts': int(len(poly)), 'raster_size': [int(W), int(H)]}


def _export_concave_outline_debug_png(out_png, pts, edges, poly):
    P = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    E = [(int(a), int(b)) for a, b in edges if 0 <= int(a) < len(P) and 0 <= int(b) < len(P) and int(a) != int(b)]
    H = 360
    W = 260
    im = Image.new('RGB', (W, H), (10, 10, 12))
    dr = ImageDraw.Draw(im)

    if len(P) > 0:
        x0, y0 = np.min(P[:, 0]), np.min(P[:, 1])
        x1, y1 = np.max(P[:, 0]), np.max(P[:, 1])
    else:
        x0 = y0 = 0.0; x1 = y1 = 1.0
    bw = max(1e-6, float(x1 - x0))
    bh = max(1e-6, float(y1 - y0))
    s = 0.86 * min((W - 20) / bw, (H - 20) / bh)
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)

    def T(q):
        x = (q[0] - cx) * s + W * 0.5
        y = (q[1] - cy) * s + H * 0.5
        return float(x), float(y)

    for a, b in E:
        dr.line([T(P[a]), T(P[b])], fill=(210, 210, 215), width=3)

    poly = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
    if len(poly) >= 3:
        hp = [T(q) for q in poly]
        dr.line(hp + [hp[0]], fill=(80, 220, 255), width=4)

    im.save(out_png)


def _map_points_to_poly_boundary_by_centroid_rays(P, poly, centroid=None):
    P = np.asarray(P, dtype=np.float64).reshape(-1, 2)
    poly = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
    if len(P) == 0 or len(poly) < 3:
        return P.copy()

    if centroid is None:
        c = np.mean(P, axis=0)
    else:
        c = np.asarray(centroid, dtype=np.float64).reshape(2,)

    n = len(poly)
    Q = P.copy()
    eps = 1e-8
    for i, q in enumerate(P):
        v = q - c
        nv = float(np.hypot(v[0], v[1]))
        if nv < eps:
            continue
        u = v / nv

        best_t = None
        for k in range(n):
            a = poly[k]
            b = poly[(k + 1) % n]
            e = b - a
            # Solve c + t u = a + s e, with t>=0 and s in [0,1]
            den = float(u[0] * e[1] - u[1] * e[0])
            if abs(den) < 1e-10:
                continue
            w = a - c
            t = float((w[0] * e[1] - w[1] * e[0]) / den)
            s_par = float((w[0] * u[1] - w[1] * u[0]) / den)
            if t >= 0.0 and -1e-6 <= s_par <= 1.0 + 1e-6:
                if (best_t is None) or (t < best_t):
                    best_t = t

        if best_t is None:
            continue
        Q[i] = c + best_t * u
    return Q


def _project_outside_nodes_to_poly_boundary(P, poly):
    P = np.asarray(P, dtype=np.float64).reshape(-1, 2)
    poly = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
    if len(P) == 0 or len(poly) < 3:
        return P.copy()

    x0 = float(min(np.min(P[:, 0]), np.min(poly[:, 0])))
    y0 = float(min(np.min(P[:, 1]), np.min(poly[:, 1])))
    x1 = float(max(np.max(P[:, 0]), np.max(poly[:, 0])))
    y1 = float(max(np.max(P[:, 1]), np.max(poly[:, 1])))
    pad = 8
    W = int(max(8, np.ceil(x1 - x0 + 1 + 2 * pad)))
    H = int(max(8, np.ceil(y1 - y0 + 1 + 2 * pad)))
    offs = np.array([x0 - pad, y0 - pad], dtype=np.float64)

    im = Image.new('L', (W, H), 0)
    dr = ImageDraw.Draw(im)
    hp = [tuple((q - offs).tolist()) for q in poly]
    dr.polygon(hp, fill=255)
    mk = np.asarray(im, dtype=np.uint8) > 0
    if not np.any(mk):
        return P.copy()

    bnd = mk & ndi.binary_dilation(~mk, iterations=1)
    if not np.any(bnd):
        bnd = mk.copy()
    _d, idx = ndi.distance_transform_edt(~bnd, return_indices=True)

    Q = P.copy()
    for i, q in enumerate(P):
        qq = q - offs
        xi = int(np.clip(round(qq[0]), 0, W - 1))
        yi = int(np.clip(round(qq[1]), 0, H - 1))
        if mk[yi, xi]:
            continue
        yy = int(idx[0, yi, xi]); xx = int(idx[1, yi, xi])
        Q[i, 0] = float(xx + offs[0])
        Q[i, 1] = float(yy + offs[1])
    return Q


def _export_concave_outline_6panel_png(out_png, stdP, stdE, noisyP, noisyE, poly_c, fit3, fit4, fit5):
    stdP = np.asarray(stdP, dtype=np.float64).reshape(-1, 2)
    noisyP = np.asarray(noisyP, dtype=np.float64).reshape(-1, 2)
    poly_c = np.asarray(poly_c, dtype=np.float64).reshape(-1, 2)
    fit3 = np.asarray(fit3, dtype=np.float64).reshape(-1, 2)
    fit4 = np.asarray(fit4, dtype=np.float64).reshape(-1, 2)
    fit5 = np.asarray(fit5, dtype=np.float64).reshape(-1, 2)
    stdE = [(int(a), int(b)) for a, b in stdE if 0 <= int(a) < len(stdP) and 0 <= int(b) < len(stdP) and int(a) != int(b)]
    noisyE = [(int(a), int(b)) for a, b in noisyE if 0 <= int(a) < len(noisyP) and 0 <= int(b) < len(noisyP) and int(a) != int(b)]

    panels = 6
    PW, PH = 280, 300
    M = 10
    W = panels * PW + (panels + 1) * M
    H = PH + 2 * M
    im = Image.new('RGB', (W, H), (8, 10, 14))
    dr = ImageDraw.Draw(im)

    for i in range(1, panels):
        x = i * (PW + M)
        dr.line([(x, M), (x, H - M)], fill=(40, 45, 55), width=1)

    def make_transform(arrs, ox):
        arrs = [np.asarray(a, dtype=np.float64).reshape(-1, 2) for a in arrs if a is not None and len(np.asarray(a).reshape(-1, 2)) > 0]
        if len(arrs) == 0:
            def T0(q):
                return float(ox + PW * 0.5), float(M + PH * 0.5)
            return T0
        U = np.concatenate(arrs, axis=0)
        x0, y0 = np.min(U[:, 0]), np.min(U[:, 1])
        x1, y1 = np.max(U[:, 0]), np.max(U[:, 1])
        bw = max(1e-6, float(x1 - x0))
        bh = max(1e-6, float(y1 - y0))
        sc = 0.84 * min((PW - 20) / bw, (PH - 20) / bh)
        cx = 0.5 * (x0 + x1)
        cy = 0.5 * (y0 + y1)
        def T(q):
            x = (q[0] - cx) * sc + ox + PW * 0.5
            y = (q[1] - cy) * sc + M + PH * 0.5
            return float(x), float(y)
        return T

    def draw_graph(P, E, color, T, width=3, dots=True):
        P = np.asarray(P, dtype=np.float64).reshape(-1, 2)
        if len(P) == 0:
            return
        for a, b in E:
            dr.line([T(P[a]), T(P[b])], fill=color, width=width)
        if dots:
            for q in P:
                x, y = T(q)
                r = 2.2
                dr.ellipse((x-r, y-r, x+r, y+r), fill=color)

    def draw_poly(poly, color, T, width=4):
        poly = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
        if len(poly) < 3:
            return
        hp = [T(q) for q in poly]
        dr.line(hp + [hp[0]], fill=color, width=width)

    # panel 1
    ox = M
    T1 = make_transform([stdP], ox)
    draw_graph(stdP, stdE, (255, 185, 90), T1)

    # panel 2
    ox += PW + M
    T2 = make_transform([noisyP, poly_c], ox)
    draw_graph(noisyP, noisyE, (215, 215, 220), T2)
    draw_poly(poly_c, (80, 220, 255), T2)

    # panel 3
    ox += PW + M
    T3 = make_transform([fit3], ox)
    draw_graph(fit3, stdE, (255, 220, 80), T3)

    # panel 4
    ox += PW + M
    T4 = make_transform([fit4], ox)
    draw_graph(fit4, stdE, (255, 95, 105), T4)

    # panel 5
    ox += PW + M
    T5 = make_transform([fit5], ox)
    draw_graph(fit5, stdE, (120, 255, 160), T5)

    # panel 6: overlay uses shared transform among overlay participants
    ox += PW + M
    T6 = make_transform([poly_c, fit3, fit4, fit5], ox)
    draw_poly(poly_c, (80, 220, 255), T6, width=3)
    draw_graph(fit3, stdE, (255, 220, 80), T6, width=2, dots=False)
    draw_graph(fit4, stdE, (255, 95, 105), T6, width=2, dots=False)
    draw_graph(fit5, stdE, (120, 255, 160), T6, width=2, dots=False)

    im.save(out_png)


def _prealign_src_by_rotscale(src, tgt, max_scale=3.0, angle_step_deg=5.0):
    """Rotation probing + euclidean fit (no PCA).

    Search theta over fixed grid; for each theta estimate isotropic scale by RMS radius,
    then evaluate symmetric nearest-neighbor euclidean (Chamfer) cost.
    """
    S = np.asarray(src, dtype=np.float64).reshape(-1, 2)
    T = np.asarray(tgt, dtype=np.float64).reshape(-1, 2)
    if len(S) == 0 or len(T) == 0:
        return S.copy(), {'theta_deg': 0.0, 'scale': 1.0, 'used': False, 'fit_cost': 0.0}

    cs = np.mean(S, axis=0)
    ct = np.mean(T, axis=0)
    Sc = S - cs[None, :]

    # precompute target centered once
    Tc = T - ct[None, :]

    step = float(max(0.5, angle_step_deg))
    thetas = np.deg2rad(np.arange(-180.0, 180.0, step, dtype=np.float64))

    best = None
    smax = float(max(1.0, max_scale))

    for th in thetas:
        c = float(np.cos(th)); sn = float(np.sin(th))
        R = np.array([[c, -sn], [sn, c]], dtype=np.float64)
        Xr = Sc @ R.T

        # isotropic scale by RMS radius after rotation
        rs = np.sqrt(np.sum(Xr * Xr, axis=1))
        rt = np.sqrt(np.sum(Tc * Tc, axis=1))
        s0 = float(np.mean(rt)) / max(1e-6, float(np.mean(rs)))
        s0 = float(np.clip(s0, 1.0 / smax, smax))

        X = Xr * s0 + ct[None, :]
        cst = _chamfer_cost(X, T)
        if best is None or cst < best['cost']:
            best = {'theta': float(th), 'scale': float(s0), 'cost': float(cst), 'X': X}

    if best is None:
        return S.copy(), {'theta_deg': 0.0, 'scale': 1.0, 'used': False, 'fit_cost': 0.0}

    return best['X'], {
        'theta_deg': float(best['theta'] * 180.0 / np.pi),
        'scale': float(best['scale']),
        'used': True,
        'fit_cost': float(best['cost']),
    }


def _ray_first_hit_t(c, u, poly):
    poly = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
    if len(poly) < 3:
        return None
    best = None
    n = len(poly)
    for i in range(n):
        a = poly[i]
        b = poly[(i + 1) % n]
        e = b - a
        den = float(u[0] * e[1] - u[1] * e[0])
        if abs(den) < 1e-10:
            continue
        w = a - c
        t = float((w[0] * e[1] - w[1] * e[0]) / den)
        s_par = float((w[0] * u[1] - w[1] * u[0]) / den)
        if t >= 0.0 and -1e-6 <= s_par <= 1.0 + 1e-6:
            if (best is None) or (t < best):
                best = t
    return best


def map_by_hull_centroid_rays(src, tgt, use_concave=False, src_edges=None, tgt_edges=None):
    src = np.asarray(src, dtype=np.float64).reshape(-1, 2)
    tgt = np.asarray(tgt, dtype=np.float64).reshape(-1, 2)
    if bool(use_concave) and (src_edges is not None) and (tgt_edges is not None):
        poly_s, _ = _concave_outline_from_skeleton_graph(src, src_edges)
        poly_t, _ = _concave_outline_from_skeleton_graph(tgt, tgt_edges)
        if len(poly_s) < 3 or len(poly_t) < 3:
            hi_s = convex_hull_idx(src)
            hi_t = convex_hull_idx(tgt)
            poly_s = np.asarray(src[hi_s], float)
            poly_t = np.asarray(tgt[hi_t], float)
    else:
        hi_s = convex_hull_idx(src)
        hi_t = convex_hull_idx(tgt)
        poly_s = np.asarray(src[hi_s], float)
        poly_t = np.asarray(tgt[hi_t], float)

    if len(poly_s) < 3 or len(poly_t) < 3:
        return map_by_hull(src, tgt)

    cs = np.mean(poly_s, axis=0)
    ct = np.mean(poly_t, axis=0)
    out = np.zeros_like(src)
    fallback = 0
    for i, q in enumerate(src):
        v = q - cs
        r = float(np.hypot(v[0], v[1]))
        if r < 1e-8:
            out[i] = ct
            continue
        u = v / r
        ts = _ray_first_hit_t(cs, u, poly_s)
        tt = _ray_first_hit_t(ct, u, poly_t)
        if ts is None or tt is None or ts < 1e-8:
            out[i] = ct + v
            fallback += 1
        else:
            out[i] = ct + u * (r / ts) * tt
    return out, poly_t, fallback


def map_by_hull_tps(src, tgt, use_concave=False, src_edges=None, tgt_edges=None):
    if bool(use_concave) and (src_edges is not None) and (tgt_edges is not None):
        poly_s, info_s = _concave_outline_from_skeleton_graph(src, src_edges)
        poly_t, info_t = _concave_outline_from_skeleton_graph(tgt, tgt_edges)
        if len(poly_s) < 3 or len(poly_t) < 3:
            hi_s = convex_hull_idx(src)
            hi_t = convex_hull_idx(tgt)
            poly_s = np.asarray(src[hi_s], float)
            poly_t = np.asarray(tgt[hi_t], float)
    else:
        hi_s=convex_hull_idx(src)
        hi_t=convex_hull_idx(tgt)
        poly_s=np.asarray(src[hi_s],float)
        poly_t=np.asarray(tgt[hi_t],float)
    m=max(24, len(poly_s), len(poly_t))
    ps=_resample_closed_poly(poly_s,m)
    pt=_resample_closed_poly(poly_t,m)
    alignment = _cyclic_best_alignment(ps, pt)
    pt = alignment['points']

    # stabilize with centroid anchor
    cs=ps.mean(axis=0); ct=pt.mean(axis=0)
    X=np.concatenate([ps[:,0], [cs[0]]])
    Y=np.concatenate([ps[:,1], [cs[1]]])
    U=np.concatenate([pt[:,0], [ct[0]]])
    V=np.concatenate([pt[:,1], [ct[1]]])

    try:
        fx=Rbf(X,Y,U,function='thin_plate',smooth=1e-3)
        fy=Rbf(X,Y,V,function='thin_plate',smooth=1e-3)
        out=np.stack([fx(src[:,0],src[:,1]), fy(src[:,0],src[:,1])],axis=1)
        return out, poly_t, 0
    except Exception:
        return map_by_hull(src,tgt)


def map_by_hull(src, tgt):
    hi_s = convex_hull_idx(src)
    hi_t = convex_hull_idx(tgt)
    poly_s = src[hi_s]
    poly_t = tgt[hi_t]
    cs = poly_s.mean(axis=0)
    ct = poly_t.mean(axis=0)
    out = np.zeros_like(src)
    fallback = 0
    for i, p in enumerate(src):
        v = p - cs
        r = float(np.hypot(v[0], v[1]))
        if r < 1e-8:
            out[i] = ct
            continue
        u = v / r
        ts = ray_tmax(cs, u, poly_s)
        tt = ray_tmax(ct, u, poly_t)
        if ts is None or tt is None or ts < 1e-8:
            out[i] = ct + v
            fallback += 1
        else:
            out[i] = ct + u * (r / ts) * tt
    return out, poly_t, fallback


def iter_edges_from_strokes(strokes, npts):
    edges = []
    st = np.asarray(strokes, dtype=np.int32).reshape(-1, 2)
    for a, b in st:
        a = int(a)
        b = int(b)
        if a < 0 or b < 0 or a >= npts or b >= npts:
            continue
        if b > a + 1:
            # treat as [start,end) polyline range
            for i in range(a, b - 1):
                edges.append((i, i + 1))
        elif a > b + 1:
            # descending range
            for i in range(a, b, -1):
                edges.append((i, i - 1))
        else:
            edges.append((a, b))
    if not edges and len(st) > 0:
        # fallback direct pairs
        for a, b in st:
            a = int(a)
            b = int(b)
            if 0 <= a < npts and 0 <= b < npts:
                edges.append((a, b))
    # unique undirected
    uniq = []
    seen = set()
    for a, b in edges:
        key = (a, b) if a <= b else (b, a)
        if key not in seen and a != b:
            seen.add(key)
            uniq.append((a, b))
    return uniq


def _graph_degrees(n, edges):
    d=np.zeros((n,),dtype=np.int32)
    for a,b in edges:
        if 0<=a<n and 0<=b<n and a!=b:
            d[a]+=1; d[b]+=1
    return d


def _affine_from_3(src3, dst3):
    # solve [x y 1] * A^T = [u v]
    M=np.hstack([np.asarray(src3,float), np.ones((3,1),float)])
    U=np.asarray(dst3,float)
    try:
        A=np.linalg.solve(M, U)  # (3,2)
        return A
    except np.linalg.LinAlgError:
        return None


def _apply_affine(P, A):
    M=np.hstack([np.asarray(P,float), np.ones((len(P),1),float)])
    return M @ A


def _endpoint_anchor_warp(src, src_edges, tgt, tgt_edges):
    n1=len(src); n2=len(tgt)
    if n1==0 or n2==0:
        return None
    d1=_graph_degrees(n1,src_edges)
    d2=_graph_degrees(n2,tgt_edges)
    ep1=np.where(d1==1)[0]
    ep2=np.where(d2==1)[0]
    if len(ep1)!=3 or len(ep2)!=3:
        return None

    b1=np.where(d1>=3)[0]
    b2=np.where(d2>=3)[0]
    c1=src[b1[0]] if len(b1)>0 else src[ep1].mean(axis=0)
    c2=tgt[b2[0]] if len(b2)>0 else tgt[ep2].mean(axis=0)

    def sort_eps(P, eps, c):
        ang=[]
        for i in eps:
            v=P[i]-c
            ang.append((float(np.arctan2(v[1],v[0])), int(i)))
        ang.sort(key=lambda x:x[0])
        return [i for _,i in ang]

    sidx=sort_eps(src, ep1, c1)
    tidx=sort_eps(tgt, ep2, c2)
    A=_affine_from_3(src[sidx], tgt[tidx])
    if A is None:
        return None
    return _apply_affine(src, A)


def _render_skeleton_mask(P, E, W=160, H=64, line_w=3):
    m = np.zeros((H, W), dtype=np.uint8)
    P = np.asarray(P, dtype=np.float64).reshape(-1, 2)
    if len(P) == 0:
        return m
    xs = P[:, 0]
    ys = P[:, 1]
    x0, x1 = float(np.min(xs)), float(np.max(xs))
    y0, y1 = float(np.min(ys)), float(np.max(ys))
    bw = max(1e-6, x1 - x0)
    bh = max(1e-6, y1 - y0)
    s = min((W - 8) / bw, (H - 8) / bh)
    X = np.zeros_like(P)
    X[:, 0] = (P[:, 0] - x0) * s + 4
    X[:, 1] = (P[:, 1] - y0) * s + 4
    im = Image.new("L", (W, H), 0)
    dr = ImageDraw.Draw(im)
    for a, b in E:
        a = int(a)
        b = int(b)
        if 0 <= a < len(X) and 0 <= b < len(X) and a != b:
            dr.line([(float(X[a, 0]), float(X[a, 1])), (float(X[b, 0]), float(X[b, 1]))], fill=255, width=max(1, int(line_w)))
    m = np.array(im, dtype=np.uint8)
    return m


def _load_trocr_encoder(trocr_path: str, device: str = "cpu"):
    try:
        import torch
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    except Exception:
        return None
    try:
        proc = TrOCRProcessor.from_pretrained(str(trocr_path))
        model = VisionEncoderDecoderModel.from_pretrained(str(trocr_path))
        model.eval()
        dev = torch.device(device)
        model.to(dev)
        return {"torch": torch, "processor": proc, "model": model, "device": dev}
    except Exception:
        return None


def _trocr_feat(enc, mask_u8):
    torch = enc["torch"]
    proc = enc["processor"]
    model = enc["model"]
    dev = enc["device"]
    img = Image.fromarray(mask_u8, mode="L").convert("RGB")
    with torch.no_grad():
        px = proc(images=img, return_tensors="pt").pixel_values.to(dev)
        out = model.encoder(pixel_values=px)
        h = out.last_hidden_state.mean(dim=1)
        h = h / (h.norm(dim=1, keepdim=True) + 1e-8)
    return h[0]


def _refine_e_by_trocr_feature(mapped, edges, ref_src, ref_edges, trocr_enc, iters=2, step_px=2.0):
    if trocr_enc is None:
        return mapped
    P = np.asarray(mapped, dtype=np.float64).reshape(-1, 2).copy()
    E = np.asarray(edges, dtype=np.int32).reshape(-1, 2)
    if len(P) < 4 or len(E) == 0:
        return P
    deg = _graph_degrees(len(P), E)
    joints = np.where(deg >= 3)[0].tolist()
    if not joints:
        return P
    cand_nodes = sorted(joints, key=lambda i: float(P[i, 0]), reverse=True)[:2]

    # reference feature from standard e skeleton
    ref_mask = _render_skeleton_mask(ref_src, ref_edges)
    f_ref = _trocr_feat(trocr_enc, ref_mask)
    torch = trocr_enc["torch"]

    adj = [[] for _ in range(len(P))]
    for a, b in E:
        a = int(a); b = int(b)
        if 0 <= a < len(P) and 0 <= b < len(P) and a != b:
            adj[a].append(b); adj[b].append(a)

    def score(curP):
        m = _render_skeleton_mask(curP, E)
        f = _trocr_feat(trocr_enc, m)
        return float(torch.dot(f_ref, f).item())

    bestP = P.copy()
    bestS = score(bestP)

    for _ in range(max(1, int(iters))):
        improved = False
        for j in cand_nodes:
            nbr = adj[j]
            if len(nbr) == 0:
                continue
            # local tangent from node to mean neighbor direction
            v = np.mean(P[nbr] - P[j][None, :], axis=0)
            nv = float(np.linalg.norm(v))
            if nv < 1e-6:
                continue
            v = v / nv
            # try moving opposite to downward trend and both directions
            dirs = [np.array([0.0, -1.0]), -v, v]
            base = bestP.copy()
            local_bestS = bestS
            local_bestP = base
            for d in dirs:
                nd = float(np.linalg.norm(d))
                if nd < 1e-6:
                    continue
                d = d / nd
                for k in (-1.0, -0.5, 0.5, 1.0):
                    cand = base.copy()
                    cand[j] = cand[j] + d * (float(step_px) * k)
                    s = score(cand)
                    if s > local_bestS:
                        local_bestS = s
                        local_bestP = cand
            if local_bestS > bestS + 1e-5:
                bestS = local_bestS
                bestP = local_bestP
                improved = True
        if not improved:
            break
    return bestP


def _refine_e_raise_connection(mapped, edges):
    """Post-hull refine for letter e: lift right-side joint upward to separate hook/loop."""
    P = np.asarray(mapped, dtype=np.float64).reshape(-1, 2).copy()
    E = np.asarray(edges, dtype=np.int32).reshape(-1, 2)
    n = int(P.shape[0])
    if n < 4 or E.size == 0:
        return P

    deg = _graph_degrees(n, E)
    joints = np.where(deg >= 3)[0]
    if joints.size == 0:
        return P

    # Rightmost junction is usually the problematic connection in "e".
    j = int(joints[np.argmax(P[joints, 0])])
    nbrs = []
    for a, b in E:
        a = int(a)
        b = int(b)
        if a == j:
            nbrs.append(b)
        elif b == j:
            nbrs.append(a)
    nbrs = sorted(set([k for k in nbrs if 0 <= k < n]))
    if len(nbrs) < 2:
        return P

    y_n = P[nbrs, 1]
    up = int(nbrs[int(np.argmin(y_n))])
    dn = int(nbrs[int(np.argmax(y_n))])
    gap = float(P[dn, 1] - P[up, 1])

    h = float(max(2.0, np.max(P[:, 1]) - np.min(P[:, 1])))
    target_gap = max(6.0, 0.24 * h)
    need = float(target_gap - gap)
    if need <= 0.5:
        return P
    dy = min(need, 0.18 * h)  # conservative cap

    # Lift a local upper-side neighborhood around the junction.
    adj = [[] for _ in range(n)]
    for a, b in E:
        a = int(a)
        b = int(b)
        if 0 <= a < n and 0 <= b < n and a != b:
            adj[a].append(b)
            adj[b].append(a)

    # BFS from junction, but do not flow into the lower-hook branch root.
    dist = {j: 0}
    q = [j]
    while q:
        u = q.pop(0)
        d = dist[u]
        if d >= 2:
            continue
        for v in adj[u]:
            if u == j and v == dn:
                continue
            if v not in dist:
                dist[v] = d + 1
                q.append(v)

    # Decayed lifting to avoid sharp kink.
    for i, d in dist.items():
        w = 1.0 if d == 0 else (0.65 if d == 1 else 0.35)
        P[i, 1] -= dy * w
    return P


def _endpoints_from_edges(n, edges):
    deg=np.zeros((n,),dtype=np.int32)
    for a,b in edges:
        if 0<=a<n and 0<=b<n and a!=b:
            deg[a]+=1;deg[b]+=1
    return np.where(deg==1)[0].tolist(), deg


def _incident_nodes(n, edges):
    adj=[set() for _ in range(n)]
    for a,b in edges:
        if 0 <= a < n and 0 <= b < n and a != b:
            adj[a].add(b)
            adj[b].add(a)
    return adj


def _ray_segment_hit(p, d, a, b):
    # ray: p + t d, t>=0 ; segment: a + u(b-a), u in [0,1]
    r = np.asarray(d, dtype=np.float64)
    s = np.asarray(b, dtype=np.float64) - np.asarray(a, dtype=np.float64)
    qmp = np.asarray(a, dtype=np.float64) - np.asarray(p, dtype=np.float64)
    rxs = float(r[0] * s[1] - r[1] * s[0])
    eps = 1e-9
    if abs(rxs) < eps:
        return False, None, None
    t = float((qmp[0] * s[1] - qmp[1] * s[0]) / rxs)
    u = float((qmp[0] * r[1] - qmp[1] * r[0]) / rxs)
    if t >= -eps and -eps <= u <= 1.0 + eps:
        pt = np.asarray(p, dtype=np.float64) + t * r
        return True, max(0.0, t), pt
    return False, None, None


def _endpoint_tangent(p0, p1):
    # tangent uses A->B where A is neighbor, B is endpoint
    t = np.asarray(p0, dtype=np.float64) - np.asarray(p1, dtype=np.float64)
    nt = float(np.linalg.norm(t))
    if nt < 1e-9:
        return None
    return t / nt


def _point_in_poly_strict(pt, poly):
    # boundary is treated as outside for blocking logic
    x, y = float(pt[0]), float(pt[1])
    n = len(poly)
    if n < 3:
        return False
    eps = 1e-9
    for i in range(n):
        a = np.asarray(poly[i], dtype=np.float64)
        b = np.asarray(poly[(i + 1) % n], dtype=np.float64)
        if _seg_cross(a, b, np.array([x, y], dtype=np.float64), np.array([x + 1e-12, y + 1e-12], dtype=np.float64)):
            # quick boundary probe; if very close to an edge, consider non-strict
            ab = b - a
            ap = np.array([x, y], dtype=np.float64) - a
            lab2 = float(np.dot(ab, ab))
            if lab2 > eps:
                t = float(np.clip(np.dot(ap, ab) / lab2, 0.0, 1.0))
                q = a + t * ab
                if float(np.linalg.norm(q - np.array([x, y], dtype=np.float64))) < 1e-6:
                    return False
    return _point_in_poly(pt, poly)


def _seg_strict_cross(a,b,c,d):
    # strict crossing only; touching/collinear-contact is allowed
    def orient(p,q,r):
        return (q[0]-p[0])*(r[1]-p[1])-(q[1]-p[1])*(r[0]-p[0])
    o1=orient(a,b,c); o2=orient(a,b,d); o3=orient(c,d,a); o4=orient(c,d,b)
    return (o1*o2<0.0) and (o3*o4<0.0)

def _blocked_by_other_hull_with_escape(p0, target, other_hulls):
    # return (blocked, info)
    p0 = np.asarray(p0, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    for hidx, Hraw in enumerate(other_hulls):
        if isinstance(Hraw, dict):
            H = np.asarray(Hraw.get('hull', np.zeros((0,2),dtype=np.float64)), dtype=np.float64).reshape(-1,2)
            hchar = str(Hraw.get('char', '?'))
            htidx = int(Hraw.get('target_letter_index', -1))
        else:
            H = np.asarray(Hraw, dtype=np.float64).reshape(-1, 2)
            hchar = '?'
            htidx = -1
        if len(H) < 3:
            continue
        in0 = _point_in_poly_strict(p0, H)
        in1 = _point_in_poly_strict(target, H)
        if in0 and (not in1):
            continue
        if in1:
            return True, {'other_hull_index': int(hidx), 'other_char': hchar, 'other_target_letter_index': htidx, 'mode': 'target_inside', 'edge_index': -1}
        m = len(H)
        for i in range(m):
            a = H[i]
            b = H[(i + 1) % m]
            if _seg_strict_cross(p0, target, a, b):
                return True, {
                    'other_hull_index': int(hidx),
                    'other_char': hchar, 'other_target_letter_index': htidx, 'mode': 'strict_cross',
                    'edge_index': int(i),
                    'edge_a': a.astype(float).tolist(),
                    'edge_b': b.astype(float).tolist(),
                }
    return False, None


def _segment_cross_self_except_incident(P, edges, a, b, ignore_nodes):
    pa = np.asarray(a, dtype=np.float64)
    pb = np.asarray(b, dtype=np.float64)
    for u, v in edges:
        if u in ignore_nodes or v in ignore_nodes:
            continue
        c = P[u]
        d = P[v]
        if _seg_cross(pa, pb, c, d):
            return True
    return False


def _poly_edge_extension_hits_self(P, edges, h0, h1, ext_len, ignore_nodes):
    e = np.asarray(h1, dtype=np.float64) - np.asarray(h0, dtype=np.float64)
    ne = float(np.linalg.norm(e))
    if ne < 1e-9 or ext_len <= 0.0:
        return False
    u = e / ne
    p2 = np.asarray(h1, dtype=np.float64) + float(ext_len) * u
    return _segment_cross_self_except_incident(P, edges, h1, p2, ignore_nodes)


def _attach_endpoints_to_hull_corner(
    P,
    edges,
    hull,
    other_hulls,
    max_stretch_ratio=2.0,
    ext_check_px=10.0,
):
    X = np.asarray(P, dtype=np.float64).copy()
    H = np.asarray(hull, dtype=np.float64).reshape(-1, 2)
    debug = []
    if len(X) < 2 or len(edges) == 0 or len(H) < 3:
        return X, 0, debug

    eps = 1e-6
    adj = _incident_nodes(len(X), edges)
    endpoints, _ = _endpoints_from_edges(len(X), edges)
    moved = 0

    for eidx in endpoints:
        rec = {
            'endpoint_idx': int(eidx),
            'status': 'rejected',
            'reason': 'unknown',
            'p0': X[eidx].astype(float).tolist(),
        }
        if len(adj[eidx]) != 1:
            rec['reason'] = 'not_single_chain_endpoint'
            debug.append(rec)
            continue
        pidx = next(iter(adj[eidx]))
        p0 = X[eidx]
        p1 = X[pidx]
        rec['parent_idx'] = int(pidx)

        t = _endpoint_tangent(p0, p1)
        if t is None:
            rec['reason'] = 'degenerate_tangent'
            debug.append(rec)
            continue
        rec['tangent'] = t.astype(float).tolist()

        # choose a hull edge whose direction aligns with tangent
        best = None
        best_hi = -1
        for hi in range(len(H)):
            a = H[hi]
            b = H[(hi + 1) % len(H)]
            e = b - a
            ne = float(np.linalg.norm(e))
            if ne < 1e-9:
                continue
            u = e / ne
            align = float(abs(np.dot(u, t)))
            # distance from endpoint to segment
            ap = p0 - a
            tt = float(np.clip(np.dot(ap, e) / max(ne * ne, 1e-12), 0.0, 1.0))
            q = a + tt * e
            d = float(np.linalg.norm(q - p0))
            score = align - 0.01 * d
            if best is None or score > best['score']:
                best = {'score': score, 'a': a, 'b': b, 'u': u, 'dist': d}
                best_hi = hi
        if best is None:
            rec['reason'] = 'no_hull_edge_for_tangent'
            rec['status'] = 'no_candidate'
            debug.append(rec)
            continue

        rec['hit_edge_index'] = int(best_hi)
        rec['edge_align'] = float(abs(np.dot(best['u'], t)))

        # move along hull edge direction to its forward corner wrt tangent
        if float(np.dot(best['u'], t)) >= 0.0:
            target = best['b']
            edge_start, edge_end = best['a'], best['b']
        else:
            target = best['a']
            edge_start, edge_end = best['b'], best['a']
        rec['target_corner'] = target.astype(float).tolist()

        blocked, blk = _blocked_by_other_hull_with_escape(p0, target, other_hulls)
        if blocked:
            rec['reason'] = 'blocked_by_other_hull'
            if blk is not None:
                rec['blocker'] = blk
            debug.append(rec)
            continue

        old_len = float(np.linalg.norm(p0 - p1))
        new_len = float(np.linalg.norm(target - p1))
        rec['old_len'] = old_len
        rec['new_len'] = new_len
        rec['stretch_ratio'] = float(new_len / max(old_len, eps))
        if old_len > eps and new_len > float(max_stretch_ratio) * old_len:
            rec['reason'] = 'stretch_limit'
            debug.append(rec)
            continue

        ignore = {eidx, pidx}
        if _segment_cross_self_except_incident(X, edges, p1, target, ignore):
            rec['reason'] = 'self_cross_on_pull'
            debug.append(rec)
            continue

        if _poly_edge_extension_hits_self(X, edges, edge_start, edge_end, float(ext_check_px), ignore):
            rec['reason'] = 'self_hit_on_hull_extension'
            debug.append(rec)
            continue

        X[eidx] = target
        moved += 1
        rec['status'] = 'accepted'
        rec['reason'] = 'ok'
        debug.append(rec)
    return X, moved, debug



def _point_in_poly(pt, poly):
    x,y=float(pt[0]),float(pt[1])
    inside=False
    n=len(poly)
    if n<3:
        return False
    j=n-1
    for i in range(n):
        xi,yi=float(poly[i][0]),float(poly[i][1])
        xj,yj=float(poly[j][0]),float(poly[j][1])
        inter=((yi>y)!=(yj>y)) and (x < (xj-xi)*(y-yi)/max(1e-12,(yj-yi)) + xi)
        if inter:
            inside=not inside
        j=i
    return inside


def _source_oriented_axis(P, edges):
    P = np.asarray(P, dtype=np.float64).reshape(-1, 2)
    n = len(P)
    if n == 0:
        return None
    E = np.asarray(edges, dtype=np.int32).reshape(-1, 2) if len(edges) > 0 else np.zeros((0, 2), dtype=np.int32)
    if len(E) > 0:
        deg = _graph_degrees(n, E)
        ends = np.where(deg == 1)[0].tolist()
        if len(ends) >= 2:
            e_sorted = sorted(ends, key=lambda i: float(P[i, 1]))
            a = int(e_sorted[0]); b = int(e_sorted[-1])
            return P[a].copy(), P[b].copy()
    c = np.mean(P, axis=0)
    X = P - c[None, :]
    C = X.T @ X
    try:
        w, v = np.linalg.eigh(C)
        d = v[:, int(np.argmax(w))]
    except Exception:
        d = np.array([0.0, 1.0], dtype=np.float64)
    d = d / max(1e-8, float(np.linalg.norm(d)))
    t = X @ d
    p0 = c + float(np.min(t)) * d
    p1 = c + float(np.max(t)) * d
    return (p0, p1) if p0[1] <= p1[1] else (p1, p0)


def _target_centerline_candidates_from_hull(H):
    H = np.asarray(H, dtype=np.float64).reshape(-1, 2)
    cands = []
    if len(H) == 4:
        cands.append((H[0], H[2]))
        cands.append((H[1], H[3]))
    elif len(H) == 3:
        for i in range(3):
            a = H[i]
            b = H[(i + 1) % 3]
            c = H[(i + 2) % 3]
            cands.append((a, 0.5 * (b + c)))
    return cands


def _reduce_hull_auto_tri_or_quad(H, tgt_pts):
    """Auto-reduce hull to triangle or quadrilateral by taper along principal axis.
    If one end is much narrower -> triangle, else quadrilateral.
    """
    H = np.asarray(H, dtype=np.float64).reshape(-1, 2)
    P = np.asarray(tgt_pts, dtype=np.float64).reshape(-1, 2)
    if len(P) < 3:
        return H

    def _clean_hull_vertices(poly):
        """Merge short edges and near-flat turns before reducing to tri/quad.
        This prevents deleting meaningful corners by direct point picking.
        """
        X = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
        if len(X) < 4:
            return X
        # scale-aware thresholds
        edge_lens = np.linalg.norm(np.roll(X, -1, axis=0) - X, axis=1)
        med_len = float(np.median(edge_lens)) if len(edge_lens) > 0 else 1.0
        short_thr = max(1e-6, 0.33 * med_len)
        tiny_thr = max(1e-6, 0.12 * med_len)
        # near-straight continuation: small turning angle between consecutive edges
        flat_cos_thr = float(np.cos(np.deg2rad(15.0)))

        keep = [True] * len(X)
        # iterative pruning to stabilize neighborhood geometry
        for _ in range(3):
            n = len(X)
            if n < 4:
                break
            drop = set()
            for i in range(n):
                i0 = (i - 1) % n
                i1 = i
                i2 = (i + 1) % n
                a = X[i1] - X[i0]
                b = X[i2] - X[i1]
                la = float(np.linalg.norm(a))
                lb = float(np.linalg.norm(b))
                if la < 1e-9 or lb < 1e-9:
                    drop.add(i1)
                    continue
                # turning angle at i1
                ca = float(np.clip(np.dot(a, b) / (la * lb), -1.0, 1.0))
                # always merge ultra-short kinks (digitization duplicates)
                if min(la, lb) <= tiny_thr:
                    drop.add(i1)
                    continue
                # merge if short local edge and almost straight continuation
                if (min(la, lb) <= short_thr) and (ca >= flat_cos_thr):
                    drop.add(i1)
            if not drop:
                break
            X = np.asarray([X[i] for i in range(len(X)) if i not in drop], dtype=np.float64)
        return X

    H = _clean_hull_vertices(H)
    if len(H) < 3:
        H = np.asarray(P[convex_hull_idx(P)], dtype=np.float64).reshape(-1, 2)
    if len(H) < 3:
        return H
    # Use cleaned hull vertices as the decision set for reduction.
    Q = np.asarray(H, dtype=np.float64).reshape(-1, 2)

    ctr = np.mean(Q, axis=0)
    X = Q - ctr[None, :]
    C = X.T @ X
    try:
        w, v = np.linalg.eigh(C)
        u = v[:, int(np.argmax(w))]
    except Exception:
        u = np.array([1.0, 0.0], dtype=np.float64)
    u = u / max(1e-8, float(np.linalg.norm(u)))
    n = np.array([-u[1], u[0]], dtype=np.float64)

    t = X @ u
    s = X @ n
    tmin, tmax = float(np.min(t)), float(np.max(t))
    span = max(1e-6, tmax - tmin)
    band = 0.18 * span

    end_lo = np.where(t <= tmin + band)[0]
    end_hi = np.where(t >= tmax - band)[0]
    if len(end_lo) < 2:
        end_lo = np.argsort(t)[: max(2, len(Q) // 3)]
    if len(end_hi) < 2:
        end_hi = np.argsort(t)[-max(2, len(Q) // 3):]

    w_lo = float(np.max(s[end_lo]) - np.min(s[end_lo])) if len(end_lo) > 0 else 0.0
    w_hi = float(np.max(s[end_hi]) - np.min(s[end_hi])) if len(end_hi) > 0 else 0.0
    w_big = max(1e-6, max(w_lo, w_hi))
    taper = min(w_lo, w_hi) / w_big

    # Triangle when one end clearly tapered.
    if taper < 0.60:
        narrow_is_lo = (w_lo <= w_hi)
        narrow_idx = end_lo if narrow_is_lo else end_hi
        wide_idx = end_hi if narrow_is_lo else end_lo
        if len(narrow_idx) == 0 or len(wide_idx) < 2:
            return Q
        apex = int(narrow_idx[int(np.argmin(np.abs(s[narrow_idx])) )])
        b1 = int(wide_idx[int(np.argmin(s[wide_idx]))])
        b2 = int(wide_idx[int(np.argmax(s[wide_idx]))])
        tri = np.asarray([Q[apex], Q[b1], Q[b2]], dtype=np.float64)
        # dedup safeguard
        out = []
        for q in tri:
            if all(np.linalg.norm(q - r) > 1e-6 for r in out):
                out.append(q)
        if len(out) >= 3:
            return np.asarray(out, dtype=np.float64)

    # Quadrilateral fallback: PCA oriented bbox.
    p0 = t
    p1 = s
    a0, b0 = float(np.min(p0)), float(np.max(p0))
    a1, b1 = float(np.min(p1)), float(np.max(p1))
    corners_local = np.array([[a0, a1], [b0, a1], [b0, b1], [a0, b1]], dtype=np.float64)
    quad = ctr[None, :] + corners_local[:, 0:1] * u[None, :] + corners_local[:, 1:2] * n[None, :]
    return quad


def _map_by_oriented_axis(src, axis_src, axis_tgt):
    P = np.asarray(src, dtype=np.float64).reshape(-1, 2)
    s0, s1 = np.asarray(axis_src[0], np.float64), np.asarray(axis_src[1], np.float64)
    t0, t1 = np.asarray(axis_tgt[0], np.float64), np.asarray(axis_tgt[1], np.float64)
    vs = s1 - s0
    vt = t1 - t0
    ns = float(np.linalg.norm(vs))
    nt = float(np.linalg.norm(vt))
    if ns < 1e-8 or nt < 1e-8:
        return P.copy(), 1e9
    us = vs / ns
    ut = vt / nt
    ang = float(np.arctan2(us[0] * ut[1] - us[1] * ut[0], us[0] * ut[0] + us[1] * ut[1]))
    ca, sa = float(np.cos(ang)), float(np.sin(ang))
    R = np.array([[ca, -sa], [sa, ca]], dtype=np.float64)
    scale = nt / ns
    cs = 0.5 * (s0 + s1)
    ct = 0.5 * (t0 + t1)
    X = (P - cs[None, :]) @ R.T
    X = X * scale + ct[None, :]
    return X, abs(ang)


def _axis_map_il_hull_centerline(src, src_edges, tgt, own_hull=None):
    src = np.asarray(src, dtype=np.float64).reshape(-1, 2)
    tgt = np.asarray(tgt, dtype=np.float64).reshape(-1, 2)
    if len(src) == 0 or len(tgt) == 0:
        return None
    if own_hull is None:
        hi = convex_hull_idx(tgt)
        H = tgt[hi] if len(hi) >= 3 else np.zeros((0, 2), dtype=np.float64)
    else:
        H = np.asarray(own_hull, dtype=np.float64).reshape(-1, 2)
    H = _reduce_hull_auto_tri_or_quad(H, tgt)
    cands = _target_centerline_candidates_from_hull(H)
    if len(cands) == 0:
        return None
    axis_src = _source_oriented_axis(src, src_edges)
    if axis_src is None:
        return None
    best = None
    for a, b in cands:
        for t0, t1 in ((a, b), (b, a)):
            X, rot_abs = _map_by_oriented_axis(src, axis_src, (t0, t1))
            if best is None or rot_abs < best[0]:
                best = (rot_abs, X)
    return best[1] if best is not None else None


def _fit_points_to_panel(P, size=320, pad=24):
    P = np.asarray(P, dtype=np.float64).reshape(-1, 2)
    if len(P) == 0:
        return P
    x0, y0 = np.min(P, axis=0)
    x1, y1 = np.max(P, axis=0)
    w = max(1e-6, x1 - x0)
    h = max(1e-6, y1 - y0)
    s = min((size - 2 * pad) / w, (size - 2 * pad) / h)
    Q = np.zeros_like(P)
    Q[:, 0] = (P[:, 0] - x0) * s
    Q[:, 1] = (P[:, 1] - y0) * s
    qw, qh = np.max(Q[:, 0]), np.max(Q[:, 1])
    Q[:, 0] += 0.5 * (size - qw)
    Q[:, 1] += 0.5 * (size - qh)
    return Q


def _draw_polyline_closed(dr, P, color, width):
    if len(P) < 2:
        return
    xy = [(float(x), float(y)) for x, y in P]
    dr.line(xy + [xy[0]], fill=color, width=width)


def _draw_skeleton(dr, P, E, color, width):
    for a, b in E:
        a = int(a); b = int(b)
        if 0 <= a < len(P) and 0 <= b < len(P) and a != b:
            dr.line([(float(P[a, 0]), float(P[a, 1])), (float(P[b, 0]), float(P[b, 1]))], fill=color, width=width)


def _extract_leaf_chains(P, E):
    n = int(len(P))
    adj = [[] for _ in range(n)]
    for a, b in E:
        a = int(a); b = int(b)
        if 0 <= a < n and 0 <= b < n and a != b:
            adj[a].append(b)
            adj[b].append(a)
    deg = np.array([len(v) for v in adj], dtype=np.int32)

    def ekey(u, v):
        return (u, v) if u < v else (v, u)

    seen = set()
    chains = []

    # only start from true endpoints: this excludes closed loops / dense core blobs
    endpoints = [i for i in range(n) if deg[i] == 1]
    for s0 in endpoints:
        if deg[s0] != 1:
            continue
        nb = adj[s0][0]
        e0 = ekey(s0, nb)
        if e0 in seen:
            continue

        path = [s0, nb]
        seen.add(e0)
        prev, cur = s0, nb
        while deg[cur] == 2:
            nxts = [x for x in adj[cur] if x != prev]
            if not nxts:
                break
            nxt = nxts[0]
            e1 = ekey(cur, nxt)
            if e1 in seen:
                break
            path.append(nxt)
            seen.add(e1)
            prev, cur = cur, nxt

        # must terminate at non-degree2 node (branch or endpoint)
        if len(path) >= 2:
            ln = 0.0
            edges = []
            for i in range(len(path) - 1):
                a = int(path[i]); b = int(path[i + 1])
                ln += float(np.linalg.norm(P[a] - P[b]))
                edges.append((a, b) if a < b else (b, a))
            chains.append({'path': path, 'len': ln, 'edges': edges})

    total = float(np.sum([c['len'] for c in chains])) if chains else 0.0
    return chains, total


def _chain_shape_features(P, path):
    Q = np.asarray([P[int(i)] for i in path], dtype=np.float64)
    if len(Q) < 2:
        return {'straightness': 0.0, 'elongation': 0.0, 'chord': 0.0}
    chord = float(np.linalg.norm(Q[-1] - Q[0]))
    arc = 0.0
    for i in range(len(Q) - 1):
        arc += float(np.linalg.norm(Q[i + 1] - Q[i]))
    straightness = float(chord / max(arc, 1e-6))
    dx = float(np.max(Q[:, 0]) - np.min(Q[:, 0]))
    dy = float(np.max(Q[:, 1]) - np.min(Q[:, 1]))
    long_ax = max(dx, dy)
    short_ax = max(min(dx, dy), 1e-6)
    elong = float(long_ax / short_ax)
    return {'straightness': straightness, 'elongation': elong, 'chord': chord}


def _weighted_adj(P, E):
    n = int(len(P))
    adj = [[] for _ in range(n)]
    for a, b in E:
        a = int(a); b = int(b)
        if 0 <= a < n and 0 <= b < n and a != b:
            w = float(np.linalg.norm(P[a] - P[b]))
            adj[a].append((b, w))
            adj[b].append((a, w))
    return adj


def _farthest_node(start, nodes_set, adj):
    import heapq
    INF = 1e30
    dist = {u: INF for u in nodes_set}
    dist[start] = 0.0
    pq = [(0.0, start)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        for v, w in adj[u]:
            if v not in dist:
                continue
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                heapq.heappush(pq, (nd, v))
    far = start
    best = -1.0
    for u, d in dist.items():
        if d < INF and d > best:
            best = d; far = u
    return far, max(0.0, best)


def _graph_component_stats_weighted(P, E):
    n = int(len(P))
    if n == 0 or len(E) == 0:
        return {'lcc_len': 0.0, 'diam': 0.0}
    adj_u = [[] for _ in range(n)]
    total_edge_len = 0.0
    for a, b in E:
        a = int(a); b = int(b)
        if 0 <= a < n and 0 <= b < n and a != b:
            adj_u[a].append(b); adj_u[b].append(a)
            total_edge_len += float(np.linalg.norm(P[a] - P[b]))

    vis = np.zeros((n,), dtype=bool)
    comps = []
    for s0 in range(n):
        if vis[s0] or len(adj_u[s0]) == 0:
            continue
        st=[s0]; vis[s0]=True; cc=[]
        while st:
            u=st.pop(); cc.append(u)
            for v in adj_u[u]:
                if not vis[v]: vis[v]=True; st.append(v)
        comps.append(cc)

    if not comps:
        return {'lcc_len': 0.0, 'diam': 0.0}

    # component edge length
    best_cc = None
    best_len = -1.0
    for cc in comps:
        cset = set(cc)
        lsum = 0.0
        for a, b in E:
            if int(a) in cset and int(b) in cset:
                lsum += float(np.linalg.norm(P[int(a)] - P[int(b)]))
        if lsum > best_len:
            best_len = lsum
            best_cc = cset

    adj_w = _weighted_adj(P, E)
    seed = next(iter(best_cc))
    u, _ = _farthest_node(seed, best_cc, adj_w)
    v, diam = _farthest_node(u, best_cc, adj_w)
    return {'lcc_len': float(max(0.0, best_len)), 'diam': float(max(0.0, diam))}


def _chain_thickness_core_metrics(P, path, inside_mask):
    H, W = inside_mask.shape
    dist = ndi.distance_transform_edt(inside_mask).astype(np.float64)
    ids = [int(i) for i in path]
    xi = np.clip(np.rint(P[ids, 0]).astype(np.int32), 0, W - 1)
    yi = np.clip(np.rint(P[ids, 1]).astype(np.int32), 0, H - 1)
    dv = dist[yi, xi]
    if dv.size == 0:
        return {'thickness_contrast': 1.0, 'core_intrusion': 0.0}

    chain_th = float(np.median(dv))
    root_idx = int(ids[-1])
    rx = int(np.clip(round(float(P[root_idx, 0])), 0, W - 1))
    ry = int(np.clip(round(float(P[root_idx, 1])), 0, H - 1))
    y0 = max(0, ry - 2); y1 = min(H - 1, ry + 2)
    x0 = max(0, rx - 2); x1 = min(W - 1, rx + 2)
    root_th = float(np.median(dist[y0:y1+1, x0:x1+1]))
    thickness_contrast = float(root_th / max(chain_th, 1e-6))

    fg_vals = dist[inside_mask]
    core_thr = float(np.percentile(fg_vals, 70.0)) if fg_vals.size > 0 else 1e9
    core_intrusion = float(np.mean(dv >= core_thr)) if dv.size > 0 else 0.0
    return {
        'thickness_contrast': thickness_contrast,
        'core_intrusion': core_intrusion,
    }


def _draw_skeleton_with_nodes(dr, P, E, color, width, node_r=2):
    _draw_skeleton(dr, P, E, color, width)
    for i in range(len(P)):
        x, y = float(P[i, 0]), float(P[i, 1])
        dr.ellipse((x-node_r, y-node_r, x+node_r, y+node_r), fill=color)




def _fit_points_to_panel_centered(P, panel=220, pad=16):
    P = np.asarray(P, dtype=np.float64).reshape(-1, 2)
    if len(P) == 0:
        return P.copy()
    mn = np.min(P, axis=0)
    mx = np.max(P, axis=0)
    sz = np.maximum(mx - mn, 1e-9)
    s = float(min((panel - 2 * pad) / sz[0], (panel - 2 * pad) / sz[1]))
    Q = (P - mn[None, :]) * s
    bb = np.max(Q, axis=0) - np.min(Q, axis=0)
    off = np.array([(panel - bb[0]) * 0.5, (panel - bb[1]) * 0.5], dtype=np.float64)
    Q = Q + off[None, :]
    return Q




def _offset_points(P, dx=0.0, dy=0.0):
    P = np.asarray(P, dtype=np.float64).reshape(-1, 2)
    if len(P) == 0:
        return P.copy()
    Q = P.copy()
    Q[:, 0] += float(dx)
    Q[:, 1] += float(dy)
    return Q


def _export_hull_fit_montage(out_png, noisyP, noisyE, hullP, stdP, stdE, mapped_radP, mapped_tpsP, panel=220):
    noisyP = np.asarray(noisyP, dtype=np.float64).reshape(-1, 2)
    hullP = np.asarray(hullP, dtype=np.float64).reshape(-1, 2)
    stdP = np.asarray(stdP, dtype=np.float64).reshape(-1, 2)
    mapped_radP = np.asarray(mapped_radP, dtype=np.float64).reshape(-1, 2)
    mapped_tpsP = np.asarray(mapped_tpsP, dtype=np.float64).reshape(-1, 2)
    noisyE = [(int(a), int(b)) for a, b in noisyE if 0 <= int(a) < len(noisyP) and 0 <= int(b) < len(noisyP) and int(a) != int(b)]
    stdE = [(int(a), int(b)) for a, b in stdE if 0 <= int(a) < len(stdP) and 0 <= int(b) < len(stdP) and int(a) != int(b)]

    W = panel * 5
    H = panel
    im = Image.new('RGB', (W, H), (18, 18, 18))
    dr = ImageDraw.Draw(im)

    for k in (1, 2, 3, 4):
        x = k * panel
        dr.line([(x, 0), (x, H)], fill=(45, 45, 45), width=1)

    P1 = _offset_points(_fit_points_to_panel_centered(noisyP, panel=panel, pad=18), dx=0 * panel, dy=0.0)
    _draw_skeleton_with_nodes(dr, P1, noisyE, color=(210, 210, 210), width=2, node_r=2)

    P2 = _offset_points(_fit_points_to_panel_centered(hullP, panel=panel, pad=18), dx=1 * panel, dy=0.0)
    if len(P2) >= 2:
        hp = [(float(x), float(y)) for x, y in P2]
        if len(hp) >= 3:
            dr.line(hp + [hp[0]], fill=(255, 180, 40), width=3)
        else:
            dr.line(hp, fill=(255, 180, 40), width=3)

    P3 = _offset_points(_fit_points_to_panel_centered(stdP, panel=panel, pad=18), dx=2 * panel, dy=0.0)
    _draw_skeleton_with_nodes(dr, P3, stdE, color=(170, 210, 255), width=2, node_r=2)

    P4 = _offset_points(_fit_points_to_panel_centered(mapped_radP, panel=panel, pad=18), dx=3 * panel, dy=0.0)
    _draw_skeleton_with_nodes(dr, P4, stdE, color=(255, 215, 80), width=2, node_r=2)

    P5 = _offset_points(_fit_points_to_panel_centered(mapped_tpsP, panel=panel, pad=18), dx=4 * panel, dy=0.0)
    _draw_skeleton_with_nodes(dr, P5, stdE, color=(255, 90, 90), width=2, node_r=2)

    im.save(out_png)


def _anisotropic_scale_about_center(P, cx, cy, sx, sy):
    Q = np.asarray(P, dtype=np.float64).copy().reshape(-1, 2)
    if len(Q) == 0:
        return Q
    Q[:, 0] = cx + (Q[:, 0] - cx) * float(sx)
    Q[:, 1] = cy + (Q[:, 1] - cy) * float(sy)
    return Q


def _anisotropic_scale_about_anchor(P, ax, ay, sx, sy):
    Q = np.asarray(P, dtype=np.float64).copy().reshape(-1, 2)
    if len(Q) == 0:
        return Q
    Q[:, 0] = ax + (Q[:, 0] - ax) * float(sx)
    Q[:, 1] = ay + (Q[:, 1] - ay) * float(sy)
    return Q


def _skeleton_inside_region(P, E, region_labels, inside_mask, region_idx):
    H, W = region_labels.shape
    P = np.asarray(P, dtype=np.float64).reshape(-1, 2)
    if len(P) == 0:
        return False

    def _pt_ok(x, y):
        xi = int(np.clip(round(float(x)), 0, W - 1))
        yi = int(np.clip(round(float(y)), 0, H - 1))
        return bool(inside_mask[yi, xi]) and int(region_labels[yi, xi]) == int(region_idx)

    for x, y in P:
        if not _pt_ok(x, y):
            return False

    for a, b in E:
        a = int(a); b = int(b)
        if not (0 <= a < len(P) and 0 <= b < len(P)) or a == b:
            continue
        p0 = P[a]; p1 = P[b]
        seg_len = float(np.linalg.norm(p1 - p0))
        n = max(2, int(np.ceil(seg_len * 1.5)) + 1)
        ts = np.linspace(0.0, 1.0, n)
        for t in ts:
            x = float(p0[0] * (1.0 - t) + p1[0] * t)
            y = float(p0[1] * (1.0 - t) + p1[1] * t)
            if not _pt_ok(x, y):
                return False
    return True




def _solve_region_fill_stretch(P, E, region_labels, inside_mask, region_idx, rounds=4, bin_steps=28, allow_one_sided=True):
    P = np.asarray(P, dtype=np.float64).reshape(-1, 2)
    if len(P) == 0:
        return P.copy(), {'ok': False, 'reason': 'empty_skeleton', 'sx': 1.0, 'sy': 1.0}

    own = (np.asarray(region_labels) == int(region_idx)) & np.asarray(inside_mask, dtype=bool)
    ys, xs = np.where(own)
    if len(xs) < 8:
        return P.copy(), {'ok': False, 'reason': 'region_too_small', 'sx': 1.0, 'sy': 1.0}

    if not _skeleton_inside_region(P, E, region_labels, inside_mask, region_idx):
        return P.copy(), {'ok': False, 'reason': 'base_not_inside_region', 'sx': 1.0, 'sy': 1.0}

    min_rx = float(np.min(xs)); max_rx = float(np.max(xs))
    min_ry = float(np.min(ys)); max_ry = float(np.max(ys))

    min_px = float(np.min(P[:, 0])); max_px = float(np.max(P[:, 0]))
    min_py = float(np.min(P[:, 1])); max_py = float(np.max(P[:, 1]))
    cx = float(np.mean(P[:, 0])); cy = float(np.mean(P[:, 1]))

    anchors_x = [('center', cx)]
    anchors_y = [('center', cy)]
    if bool(allow_one_sided):
        anchors_x += [('left', min_px), ('right', max_px)]
        anchors_y += [('top', min_py), ('bottom', max_py)]

    def _x_hi(ax):
        if abs(ax - min_px) < 1e-6:  # left anchored, expand to right
            denom = max(max_px - ax, 1e-6)
            avail = max_rx - ax
        elif abs(ax - max_px) < 1e-6:  # right anchored, expand to left
            denom = max(ax - min_px, 1e-6)
            avail = ax - min_rx
        else:  # center style
            denom = max(max(abs(max_px - ax), abs(min_px - ax)), 1e-6)
            avail = max(ax - min_rx, max_rx - ax)
        return max(1.0, float(avail) / float(denom)) * 1.1

    def _y_hi(ay):
        if abs(ay - min_py) < 1e-6:  # top anchored, expand downward
            denom = max(max_py - ay, 1e-6)
            avail = max_ry - ay
        elif abs(ay - max_py) < 1e-6:  # bottom anchored, expand upward
            denom = max(ay - min_py, 1e-6)
            avail = ay - min_ry
        else:  # center style
            denom = max(max(abs(max_py - ay), abs(min_py - ay)), 1e-6)
            avail = max(ay - min_ry, max_ry - ay)
        return max(1.0, float(avail) / float(denom)) * 1.1

    best = None
    for x_mode, ax in anchors_x:
        for y_mode, ay in anchors_y:
            sx_hi = _x_hi(ax)
            sy_hi = _y_hi(ay)
            sx = 1.0
            sy = 1.0

            for _ in range(max(1, int(rounds))):
                lo, hi = sx, sx_hi
                for _ in range(max(8, int(bin_steps))):
                    mid = 0.5 * (lo + hi)
                    Q = _anisotropic_scale_about_anchor(P, ax, ay, mid, sy)
                    if _skeleton_inside_region(Q, E, region_labels, inside_mask, region_idx):
                        lo = mid
                    else:
                        hi = mid
                sx = lo

                lo, hi = sy, sy_hi
                for _ in range(max(8, int(bin_steps))):
                    mid = 0.5 * (lo + hi)
                    Q = _anisotropic_scale_about_anchor(P, ax, ay, sx, mid)
                    if _skeleton_inside_region(Q, E, region_labels, inside_mask, region_idx):
                        lo = mid
                    else:
                        hi = mid
                sy = lo

            Q = _anisotropic_scale_about_anchor(P, ax, ay, sx, sy)
            gain = float(max(sx, 1.0) * max(sy, 1.0))
            rec = {
                'Q': Q,
                'sx': float(sx),
                'sy': float(sy),
                'ax': float(ax),
                'ay': float(ay),
                'x_mode': x_mode,
                'y_mode': y_mode,
                'gain': gain,
            }
            if (best is None) or (rec['gain'] > best['gain'] + 1e-9):
                best = rec

    if best is None:
        return P.copy(), {'ok': False, 'reason': 'solver_failed', 'sx': 1.0, 'sy': 1.0}

    return best['Q'], {
        'ok': True,
        'reason': 'ok',
        'sx': float(best['sx']),
        'sy': float(best['sy']),
        'center': [float(best['ax']), float(best['ay'])],
        'anchor_mode': {'x': str(best['x_mode']), 'y': str(best['y_mode'])},
    }


def _sample_graph_points(P, E, step=0.65):
    P = np.asarray(P, dtype=np.float64).reshape(-1, 2)
    samples = [P] if len(P) > 0 else []
    for a, b in E:
        a = int(a); b = int(b)
        if not (0 <= a < len(P) and 0 <= b < len(P)) or a == b:
            continue
        p0 = P[a]; p1 = P[b]
        seg_len = float(np.linalg.norm(p1 - p0))
        count = max(2, int(np.ceil(seg_len / max(float(step), 0.25))) + 1)
        t = np.linspace(0.0, 1.0, count, dtype=np.float64)[:, None]
        samples.append((1.0 - t) * p0[None, :] + t * p1[None, :])
    if not samples:
        return np.zeros((0, 2), dtype=np.float64)
    return np.concatenate(samples, axis=0)


def _mask_axis_bounds(mask, rows=True):
    mask = np.asarray(mask, dtype=bool)
    count = mask.shape[0] if rows else mask.shape[1]
    low = np.full(count, np.nan, dtype=np.float64)
    high = np.full(count, np.nan, dtype=np.float64)
    for index in range(count):
        coordinates = np.flatnonzero(mask[index, :] if rows else mask[:, index])
        if len(coordinates) > 0:
            low[index] = float(coordinates[0])
            high[index] = float(coordinates[-1])
    valid = np.flatnonzero(np.isfinite(low))
    if len(valid) == 0:
        return np.zeros(count, dtype=np.float64), np.zeros(count, dtype=np.float64)
    grid = np.arange(count, dtype=np.float64)
    return np.interp(grid, valid, low[valid]), np.interp(grid, valid, high[valid])


def _graph_is_unbranched_open_chain(P, E):
    if len(P) == 0 or len(E) == 0:
        return True
    degree = np.zeros(len(P), dtype=np.int32)
    valid_edges = 0
    for a, b in E:
        a = int(a); b = int(b)
        if 0 <= a < len(P) and 0 <= b < len(P) and a != b:
            degree[a] += 1
            degree[b] += 1
            valid_edges += 1
    return bool(np.max(degree, initial=0) <= 2 and valid_edges < len(P))


def _elastic_dual_axis_reoccupy(P, E, own, target_coverage=0.76, coverage_floor=0.64, strength=0.85):
    P = np.asarray(P, dtype=np.float64).reshape(-1, 2)
    ys, xs = np.where(own)
    if len(P) == 0 or len(xs) < 8 or _graph_is_unbranched_open_chain(P, E):
        return P.copy(), {'applied': False, 'reason': 'ineligible_topology'}

    region_span = np.maximum(
        np.array([np.ptp(xs), np.ptp(ys)], dtype=np.float64),
        1.0,
    )
    initial_span = np.ptp(P, axis=0)
    initial_coverage = initial_span / region_span
    row_low, row_high = _mask_axis_bounds(own, rows=True)
    col_low, col_high = _mask_axis_bounds(own, rows=False)
    height, width = own.shape
    Q = P.copy()
    axis_strengths = np.zeros(2, dtype=np.float64)

    for axis in range(2):
        if initial_span[axis] < 1.5 or initial_coverage[axis] >= float(target_coverage):
            continue
        if initial_coverage[axis] < float(coverage_floor):
            axis_strengths[axis] = float(strength)

    if not np.any(axis_strengths > 1e-6):
        return P.copy(), {
            'applied': False,
            'reason': 'already_in_sweet_spot',
            'coverage_before': initial_coverage.tolist(),
            'coverage_after': initial_coverage.tolist(),
            'axis_strengths': axis_strengths.tolist(),
        }

    center = 0.5 * (np.min(Q, axis=0) + np.max(Q, axis=0))
    half_span = np.maximum(0.5 * np.ptp(Q, axis=0), 0.5)
    center_shift_cap = max(1.0, 0.08 * float(np.hypot(region_span[0], region_span[1])))
    if axis_strengths[0] > 0.0:
        row = np.clip(np.rint(Q[:, 1]).astype(np.int32), 0, height - 1)
        normalized = np.clip((Q[:, 0] - center[0]) / half_span[0], -1.0, 1.0)
        row_center = np.clip(0.5 * (row_low[row] + row_high[row]), center[0] - center_shift_cap, center[0] + center_shift_cap)
        destination = row_center
        destination += normalized * 0.5 * (row_high[row] - row_low[row]) * float(target_coverage)
        Q[:, 0] = (1.0 - axis_strengths[0]) * Q[:, 0] + axis_strengths[0] * destination

    center = 0.5 * (np.min(Q, axis=0) + np.max(Q, axis=0))
    half_span = np.maximum(0.5 * np.ptp(Q, axis=0), 0.5)
    if axis_strengths[1] > 0.0:
        column = np.clip(np.rint(Q[:, 0]).astype(np.int32), 0, width - 1)
        normalized = np.clip((Q[:, 1] - center[1]) / half_span[1], -1.0, 1.0)
        column_center = np.clip(0.5 * (col_low[column] + col_high[column]), center[1] - center_shift_cap, center[1] + center_shift_cap)
        destination = column_center
        destination += normalized * 0.5 * (col_high[column] - col_low[column]) * float(target_coverage)
        Q[:, 1] = (1.0 - axis_strengths[1]) * Q[:, 1] + axis_strengths[1] * destination

    Q, projection = _strict_project_until_inside(Q, E, own, max_iter=200)
    final_coverage = np.ptp(Q, axis=0) / region_span
    before_deficit = float(np.sum(np.maximum(float(target_coverage) - initial_coverage, 0.0) ** 2))
    after_deficit = float(np.sum(np.maximum(float(target_coverage) - final_coverage, 0.0) ** 2))
    area_ratio = float(np.prod(np.maximum(np.ptp(Q, axis=0), 1e-6)) / np.prod(np.maximum(initial_span, 1e-6)))
    accepted = bool(projection.get('converged', False) and after_deficit < before_deficit - 1e-6 and area_ratio >= 0.98)
    return (Q if accepted else P.copy()), {
        'applied': accepted,
        'reason': 'dual_axis_elastic' if accepted else 'candidate_rejected',
        'coverage_before': initial_coverage.tolist(),
        'coverage_after': (final_coverage if accepted else initial_coverage).tolist(),
        'axis_strengths': axis_strengths.tolist(),
        'center_shift_cap': float(center_shift_cap),
        'area_ratio': area_ratio if accepted else 1.0,
        'projection': projection,
    }


def _solve_pure_hull_reoccupy(
    P,
    E,
    region_labels,
    inside_mask,
    region_idx,
    min_scale=0.65,
    max_scale=2.5,
    max_anisotropy=1.8,
    max_shear=0.45,
    target_coverage=0.76,
    coverage_floor=0.64,
    elastic_strength=0.85,
):
    P = np.asarray(P, dtype=np.float64).reshape(-1, 2)
    own = (np.asarray(region_labels) == int(region_idx)) & np.asarray(inside_mask, dtype=bool)
    ys, xs = np.where(own)
    if len(P) == 0:
        return P.copy(), {'ok': False, 'reason': 'empty_skeleton'}
    if len(xs) < 8:
        return P.copy(), {'ok': False, 'reason': 'region_too_small'}

    samples = _sample_graph_points(P, E)
    if len(samples) == 0:
        return P.copy(), {'ok': False, 'reason': 'empty_samples'}

    source_center = 0.5 * (np.min(P, axis=0) + np.max(P, axis=0))
    p_span = np.maximum(np.ptp(samples, axis=0), 0.5)
    region_span = np.array([
        max(1.0, float(np.max(xs) - np.min(xs))),
        max(1.0, float(np.max(ys) - np.min(ys))),
    ], dtype=np.float64)
    scale_hi = np.minimum(float(max_scale), 1.08 * region_span / p_span)
    scale_hi = np.maximum(scale_hi, float(min_scale))

    def _scale_grid(hi):
        values = np.linspace(float(min_scale), float(hi), 15, dtype=np.float64)
        values = np.concatenate([values, np.array([1.0, float(hi)], dtype=np.float64)])
        return np.unique(np.clip(values, float(min_scale), float(max_scale)))

    sx_values = _scale_grid(scale_hi[0])
    sy_values = _scale_grid(scale_hi[1])
    combinations = []
    shear_values = np.linspace(-float(max_shear), float(max_shear), 7, dtype=np.float64)
    if not np.any(np.isclose(shear_values, 0.0)):
        shear_values = np.concatenate([shear_values, np.array([0.0], dtype=np.float64)])
    for scale_x in sx_values:
        for scale_y in sy_values:
            anisotropy = max(scale_x / max(scale_y, 1e-9), scale_y / max(scale_x, 1e-9))
            if anisotropy > float(max_anisotropy) + 1e-9:
                continue
            for shear in shear_values:
                scale_score = (
                    np.log(max(scale_x * scale_y, 1e-9))
                    - 0.22 * abs(np.log(max(scale_x / scale_y, 1e-9)))
                    - 0.18 * abs(float(shear))
                )
                combinations.append((float(scale_score), float(scale_x), float(scale_y), float(shear)))
    combinations.sort(reverse=True)

    candidate_centers = np.stack([xs, ys], axis=1).astype(np.int32)
    region_center = np.array([float(np.mean(xs)), float(np.mean(ys))], dtype=np.float64)
    region_diag = max(float(np.hypot(region_span[0], region_span[1])), 1.0)
    height, width = own.shape
    best = None

    for scale_score, scale_x, scale_y, shear in combinations:
        offsets = samples - source_center[None, :]
        offsets[:, 0] = offsets[:, 0] * scale_x + shear * offsets[:, 1] * scale_y
        offsets[:, 1] *= scale_y
        offsets = np.unique(np.rint(offsets).astype(np.int32), axis=0)

        valid = np.ones(len(candidate_centers), dtype=bool)
        for offset_x, offset_y in offsets:
            if not np.any(valid):
                break
            indices = np.flatnonzero(valid)
            xx = candidate_centers[indices, 0] + int(offset_x)
            yy = candidate_centers[indices, 1] + int(offset_y)
            in_bounds = (xx >= 0) & (xx < width) & (yy >= 0) & (yy < height)
            keep = np.zeros(len(indices), dtype=bool)
            if np.any(in_bounds):
                keep[in_bounds] = own[yy[in_bounds], xx[in_bounds]]
            valid[indices[~keep]] = False
        if not np.any(valid):
            continue

        feasible = candidate_centers[valid].astype(np.float64)
        shift_from_source = np.linalg.norm(feasible - source_center[None, :], axis=1) / region_diag
        shift_from_region = np.linalg.norm(feasible - region_center[None, :], axis=1) / region_diag
        center_cost = 0.18 * shift_from_source + 0.06 * shift_from_region
        chosen = int(np.argmin(center_cost))
        target_center = feasible[chosen]
        score = float(scale_score - center_cost[chosen])
        if best is None or score > best['score']:
            Q = P - source_center[None, :]
            Q[:, 0] = Q[:, 0] * scale_x + shear * Q[:, 1] * scale_y
            Q[:, 1] *= scale_y
            Q += target_center[None, :]
            best = {
                'Q': Q,
                'score': score,
                'sx': scale_x,
                'sy': scale_y,
                'shear': shear,
                'target_center': target_center,
                'center_shift': float(np.linalg.norm(target_center - source_center)),
            }

    if best is None:
        return P.copy(), {'ok': False, 'reason': 'no_feasible_similarity'}

    Q = best['Q']
    if not _skeleton_inside_region(Q, E, region_labels, inside_mask, region_idx):
        return P.copy(), {'ok': False, 'reason': 'verification_failed'}

    Q, elastic = _elastic_dual_axis_reoccupy(
        Q,
        E,
        own,
        target_coverage=float(target_coverage),
        coverage_floor=float(coverage_floor),
        strength=float(elastic_strength),
    )

    base_inside = _skeleton_inside_region(P, E, region_labels, inside_mask, region_idx)
    base_area = max(float(np.ptp(P[:, 0]) * np.ptp(P[:, 1])), 1e-6)
    result_area = max(float(np.ptp(Q[:, 0]) * np.ptp(Q[:, 1])), 1e-6)
    if base_inside and result_area <= base_area * 1.02:
        return P.copy(), {
            'ok': True,
            'reason': 'kept_base_no_material_gain',
            'sx': 1.0,
            'sy': 1.0,
            'area_gain': 1.0,
            'base_inside': True,
            'elastic': elastic,
        }

    return Q, {
        'ok': True,
        'reason': 'reoccupied',
        'sx': float(best['sx']),
        'sy': float(best['sy']),
        'shear': float(best['shear']),
        'area_gain': float(result_area / base_area),
        'base_inside': bool(base_inside),
        'center_shift_ds': float(best['center_shift']),
        'target_center_ds': [float(best['target_center'][0]), float(best['target_center'][1])],
        'elastic': elastic,
    }


def _axis_scale_about_anchor(P, anchor, axis_u, s_axis):
    P = np.asarray(P, dtype=np.float64).reshape(-1, 2)
    a = np.asarray(anchor, dtype=np.float64).reshape(2)
    u = np.asarray(axis_u, dtype=np.float64).reshape(2)
    nu = float(np.linalg.norm(u))
    if nu < 1e-12:
        return P.copy()
    u = u / nu
    d = P - a[None, :]
    t = np.sum(d * u[None, :], axis=1)
    n = d - t[:, None] * u[None, :]
    return a[None, :] + (float(s_axis) * t)[:, None] * u[None, :] + n


def _solve_region_fill_stretch_axis_locked(P, E, region_labels, inside_mask, region_idx, axis_u, rounds=4, bin_steps=28, allow_one_sided=True):
    P = np.asarray(P, dtype=np.float64).reshape(-1, 2)
    if len(P) == 0:
        return P.copy(), {'ok': False, 'reason': 'empty_skeleton', 's_axis': 1.0}
    u = np.asarray(axis_u, dtype=np.float64).reshape(2)
    nu = float(np.linalg.norm(u))
    if nu < 1e-12:
        return P.copy(), {'ok': False, 'reason': 'axis_invalid', 's_axis': 1.0}
    u = u / nu

    own = (np.asarray(region_labels) == int(region_idx)) & np.asarray(inside_mask, dtype=bool)
    ys, xs = np.where(own)
    if len(xs) < 8:
        return P.copy(), {'ok': False, 'reason': 'region_too_small', 's_axis': 1.0}

    if not _skeleton_inside_region(P, E, region_labels, inside_mask, region_idx):
        return P.copy(), {'ok': False, 'reason': 'base_not_inside_region', 's_axis': 1.0}

    pts_region = np.stack([xs.astype(np.float64), ys.astype(np.float64)], axis=1)
    t_reg = pts_region @ u
    reg_lo = float(np.min(t_reg))
    reg_hi = float(np.max(t_reg))

    t_p = P @ u
    p_lo = float(np.min(t_p))
    p_hi = float(np.max(t_p))
    c = np.mean(P, axis=0)
    t_c = float(np.dot(c, u))

    anchors = [('center', t_c)]
    if bool(allow_one_sided):
        anchors += [('start', p_lo), ('end', p_hi)]

    def _s_hi(t_anchor):
        if abs(t_anchor - p_lo) < 1e-6:
            denom = max(p_hi - t_anchor, 1e-6)
            avail = reg_hi - t_anchor
        elif abs(t_anchor - p_hi) < 1e-6:
            denom = max(t_anchor - p_lo, 1e-6)
            avail = t_anchor - reg_lo
        else:
            denom = max(max(abs(p_hi - t_anchor), abs(p_lo - t_anchor)), 1e-6)
            avail = max(t_anchor - reg_lo, reg_hi - t_anchor)
        return max(1.0, float(avail) / float(denom)) * 1.1

    best = None
    for mode, t_anchor in anchors:
        anchor = u * float(t_anchor)
        s_hi = _s_hi(t_anchor)
        s_axis = 1.0
        for _ in range(max(1, int(rounds))):
            lo, hi = s_axis, s_hi
            for _ in range(max(8, int(bin_steps))):
                mid = 0.5 * (lo + hi)
                Q = _axis_scale_about_anchor(P, anchor, u, mid)
                if _skeleton_inside_region(Q, E, region_labels, inside_mask, region_idx):
                    lo = mid
                else:
                    hi = mid
            s_axis = lo

        Q = _axis_scale_about_anchor(P, anchor, u, s_axis)
        rec = {
            'Q': Q,
            's_axis': float(s_axis),
            'anchor': anchor.copy(),
            'anchor_mode': str(mode),
            'gain': float(max(s_axis, 1.0)),
        }
        if (best is None) or (rec['gain'] > best['gain'] + 1e-9):
            best = rec

    if best is None:
        return P.copy(), {'ok': False, 'reason': 'solver_failed', 's_axis': 1.0}

    return best['Q'], {
        'ok': True,
        'reason': 'ok_axis_locked',
        's_axis': float(best['s_axis']),
        'center': [float(best['anchor'][0]), float(best['anchor'][1])],
        'anchor_mode': {'axis': str(best['anchor_mode'])},
        'axis_locked': True,
    }

def _export_long_chain_pair(out_path, bg_rgb, P, E, ratio_thr=0.35, min_len_px=14.0,
                            min_straightness=0.45, min_elongation=1.6,
                            max_lcc_drop=0.08, max_diam_drop=0.10,
                            min_thickness_contrast=1.12, max_core_intrusion=0.35,
                            short_len_px=8.0):
    chains, _total_len_unused = _extract_leaf_chains(P, E)
    leaf_lens = np.asarray([float(c['len']) for c in chains], dtype=np.float64) if chains else np.zeros((0,), dtype=np.float64)
    median_leaf_len = float(np.median(leaf_lens)) if leaf_lens.size > 0 else 0.0
    thr = max(float(min_len_px), float(ratio_thr) * max(median_leaf_len, 1e-6))

    inside_mask = _build_inside_mask(bg_rgb, 127)
    base_stats = _graph_component_stats_weighted(P, E)
    base_lcc = max(base_stats['lcc_len'], 1e-6)
    base_diam = max(base_stats['diam'], 1e-6)

    hi_edges = set()
    hi_nodes = set()
    reason_counts = {
        'len_gate': 0,
        'straightness': 0,
        'elongation': 0,
        'structure_drop': 0,
        'thickness_contrast': 0,
        'core_intrusion': 0,
        'accepted': 0,
    }
    chain_debug = []

    E_list = [(int(a), int(b)) for a, b in E]
    for ci, ch in enumerate(chains):
        feat = _chain_shape_features(P, ch['path'])
        ln = float(ch['len'])
        rec = {
            'chain_id': int(ci),
            'len': float(ln),
            'path_nodes': int(len(ch['path'])),
            'straightness': float(feat.get('straightness', 0.0)),
            'elongation': float(feat.get('elongation', 0.0)),
            'accepted': False,
            'reject_reason': '',
        }

        is_short_spike = (ln >= float(short_len_px) and
                          feat['straightness'] >= 0.82 and
                          feat['elongation'] >= max(2.0, float(min_elongation) + 0.2))
        rec['short_spike_exception'] = bool(is_short_spike)

        if ln < thr and not is_short_spike:
            reason_counts['len_gate'] += 1
            rec['reject_reason'] = 'len_gate'
            chain_debug.append(rec)
            continue

        if feat['straightness'] < float(min_straightness):
            reason_counts['straightness'] += 1
            rec['reject_reason'] = 'straightness'
            chain_debug.append(rec)
            continue

        if feat['elongation'] < float(min_elongation):
            reason_counts['elongation'] += 1
            rec['reject_reason'] = 'elongation'
            chain_debug.append(rec)
            continue

        rem = set((int(a), int(b)) if int(a) < int(b) else (int(b), int(a)) for a, b in ch['edges'])
        E2 = []
        for a, b in E_list:
            ek = (a, b) if a < b else (b, a)
            if ek in rem:
                continue
            E2.append((a, b))
        st2 = _graph_component_stats_weighted(P, E2)
        lcc_ratio = float(st2['lcc_len'] / base_lcc)
        diam_ratio = float(st2['diam'] / base_diam)
        lcc_drop = 1.0 - lcc_ratio
        diam_drop = 1.0 - diam_ratio
        rec['lcc_drop'] = float(lcc_drop)
        rec['diam_drop'] = float(diam_drop)
        if lcc_drop > float(max_lcc_drop) or diam_drop > float(max_diam_drop):
            reason_counts['structure_drop'] += 1
            rec['reject_reason'] = 'structure_drop'
            chain_debug.append(rec)
            continue

        cm = _chain_thickness_core_metrics(P, ch['path'], inside_mask)
        rec['thickness_contrast'] = float(cm.get('thickness_contrast', 1.0))
        rec['core_intrusion'] = float(cm.get('core_intrusion', 0.0))
        if cm['thickness_contrast'] < float(min_thickness_contrast):
            reason_counts['thickness_contrast'] += 1
            rec['reject_reason'] = 'thickness_contrast'
            chain_debug.append(rec)
            continue
        if cm['core_intrusion'] > float(max_core_intrusion):
            reason_counts['core_intrusion'] += 1
            rec['reject_reason'] = 'core_intrusion'
            chain_debug.append(rec)
            continue

        for e in ch['edges']:
            hi_edges.add((int(e[0]), int(e[1])))
        for v in ch['path']:
            hi_nodes.add(int(v))
        reason_counts['accepted'] += 1
        rec['accepted'] = True
        rec['reject_reason'] = ''
        chain_debug.append(rec)

    H, W = bg_rgb.shape[:2]
    left = Image.fromarray(bg_rgb.astype(np.uint8), mode='RGB')
    right = Image.fromarray(bg_rgb.astype(np.uint8), mode='RGB')
    dl = ImageDraw.Draw(left)
    dr = ImageDraw.Draw(right)

    _draw_skeleton_with_nodes(dl, P, E, (255, 80, 80), 3, node_r=2)
    _draw_skeleton_with_nodes(dr, P, E, (255, 80, 80), 3, node_r=2)
    for a, b in sorted(hi_edges):
        dr.line([(float(P[a, 0]), float(P[a, 1])), (float(P[b, 0]), float(P[b, 1]))], fill=(255, 220, 0), width=4)
    for i in sorted(hi_nodes):
        x, y = float(P[i, 0]), float(P[i, 1])
        dr.ellipse((x - 3, y - 3, x + 3, y + 3), fill=(255, 220, 0))

    canvas = Image.new('RGB', (W * 2, H), (0, 0, 0))
    canvas.paste(left, (0, 0))
    canvas.paste(right, (W, 0))
    canvas.save(out_path)
    return {
        'leaf_count': int(len(chains)),
        'median_leaf_len': float(median_leaf_len),
        'threshold': float(thr),
        'long_chain_edges': int(len(hi_edges)),
        'long_chain_nodes': int(len(hi_nodes)),
        'min_straightness': float(min_straightness),
        'min_elongation': float(min_elongation),
        'max_lcc_drop': float(max_lcc_drop),
        'max_diam_drop': float(max_diam_drop),
        'min_thickness_contrast': float(min_thickness_contrast),
        'max_core_intrusion': float(max_core_intrusion),
        'short_len_px': float(short_len_px),
        'reason_counts': reason_counts,
        'chain_debug': chain_debug,
    }


def _save_il_triptych_debug(out_path, ch, P_tgt, E_tgt, H_raw, H_red, P_mapped, E_src, panel=320):
    all_pts = [np.asarray(P_tgt, np.float64).reshape(-1, 2),
               np.asarray(H_raw, np.float64).reshape(-1, 2),
               np.asarray(H_red, np.float64).reshape(-1, 2),
               np.asarray(P_mapped, np.float64).reshape(-1, 2)]
    all_pts = [p for p in all_pts if len(p) > 0]
    if not all_pts:
        return
    F_all = _fit_points_to_panel(np.vstack(all_pts), size=int(panel))
    n0 = len(P_tgt); n1 = len(H_raw); n2 = len(H_red); n3 = len(P_mapped)
    a = 0
    P0 = F_all[a:a+n0]; a += n0
    H0 = F_all[a:a+n1]; a += n1
    H1 = F_all[a:a+n2]; a += n2
    Pm = F_all[a:a+n3]
    W = int(panel) * 3
    H = int(panel)
    im = Image.new('RGB', (W, H), (0, 0, 0))
    dr = ImageDraw.Draw(im)
    off = 0
    _draw_skeleton(dr, P0 + np.array([off, 0.0]), E_tgt, (150, 150, 150), 3)
    _draw_polyline_closed(dr, H0 + np.array([off, 0.0]), (255, 80, 80), 4)
    dr.text((10 + off, 10), f'{ch} raw hull ({len(H_raw)})', fill=(220, 220, 220))
    off = int(panel)
    _draw_skeleton(dr, P0 + np.array([off, 0.0]), E_tgt, (150, 150, 150), 3)
    _draw_polyline_closed(dr, H1 + np.array([off, 0.0]), (80, 220, 120), 4)
    dr.text((10 + off, 10), f'{ch} reduced hull ({len(H_red)})', fill=(220, 220, 220))
    off = int(panel) * 2
    _draw_skeleton(dr, Pm + np.array([off, 0.0]), E_src, (255, 80, 180), 3)
    dr.text((10 + off, 10), f'{ch} placed skeleton', fill=(220, 220, 220))
    Image.fromarray(np.asarray(im, np.uint8)).save(out_path)








def _make_stroke_mask(pts, edges, W, H, line_w=2):
    im = Image.new('L', (W, H), 0)
    dr = ImageDraw.Draw(im)
    for a,b in edges:
        pa=(float(pts[a,0]), float(pts[a,1]))
        pb=(float(pts[b,0]), float(pts[b,1]))
        dr.line([pa,pb], fill=255, width=max(1,int(line_w)))
    return np.asarray(im,dtype=np.uint8) > 0


def _count_on_mask(P, edges, mask):
    if mask is None:
        return 0
    H,W=mask.shape
    c=0
    for q in P:
        x=int(np.clip(round(float(q[0])),0,W-1)); y=int(np.clip(round(float(q[1])),0,H-1))
        if mask[y,x]: c+=1
    for a,b in edges:
        pa=P[a]; pb=P[b]
        for t in (0.15,0.30,0.45,0.60,0.75,0.90):
            q=(1.0-t)*pa+t*pb
            x=int(np.clip(round(float(q[0])),0,W-1)); y=int(np.clip(round(float(q[1])),0,H-1))
            if mask[y,x]: c+=2
    return c

def _make_enclosed_domain(pts, edges, W, H, line_w=2):
    # rasterize one letter skeleton; enclosed domain = holes inside its strokes
    im = Image.new('L', (W, H), 0)
    dr = ImageDraw.Draw(im)
    for a,b in edges:
        pa = (float(pts[a,0]), float(pts[a,1]))
        pb = (float(pts[b,0]), float(pts[b,1]))
        dr.line([pa,pb], fill=255, width=max(1,int(line_w)))
    arr = np.asarray(im, dtype=np.uint8) > 0
    # enclosed means region enclosed by strokes; remove stroke pixels themselves
    fill = ndi.binary_fill_holes(arr)
    enclosed = np.logical_and(fill, np.logical_not(arr))
    return enclosed


def _count_inside_domains(P, edges, domains):
    if not domains:
        return 0
    H,W = domains[0].shape
    c=0
    # points
    for q in P:
        x=int(np.clip(round(float(q[0])),0,W-1)); y=int(np.clip(round(float(q[1])),0,H-1))
        for dm in domains:
            if dm[y,x]:
                c+=1
                break
    # edge samples
    for a,b in edges:
        pa=P[a]; pb=P[b]
        for t in (0.2,0.4,0.6,0.8):
            q=(1.0-t)*pa+t*pb
            x=int(np.clip(round(float(q[0])),0,W-1)); y=int(np.clip(round(float(q[1])),0,H-1))
            for dm in domains:
                if dm[y,x]:
                    c+=2
                    break
    return c

def _seg_cross(a,b,c,d):
    def orient(p,q,r):
        return (q[0]-p[0])*(r[1]-p[1])-(q[1]-p[1])*(r[0]-p[0])
    def onseg(p,q,r):
        return min(p[0],q[0])-1e-9<=r[0]<=max(p[0],q[0])+1e-9 and min(p[1],q[1])-1e-9<=r[1]<=max(p[1],q[1])+1e-9
    o1=orient(a,b,c); o2=orient(a,b,d); o3=orient(c,d,a); o4=orient(c,d,b)
    if (o1*o2<0) and (o3*o4<0):
        return True
    if abs(o1)<=1e-9 and onseg(a,b,c): return True
    if abs(o2)<=1e-9 and onseg(a,b,d): return True
    if abs(o3)<=1e-9 and onseg(c,d,a): return True
    if abs(o4)<=1e-9 and onseg(c,d,b): return True
    return False




def _seg_intersection_point(a,b,c,d):
    # returns (hit, point)
    ax,ay=float(a[0]),float(a[1]); bx,by=float(b[0]),float(b[1])
    cx,cy=float(c[0]),float(c[1]); dx,dy=float(d[0]),float(d[1])
    r=np.array([bx-ax, by-ay],dtype=np.float64)
    s=np.array([dx-cx, dy-cy],dtype=np.float64)
    rxs=float(r[0]*s[1]-r[1]*s[0])
    qmp=np.array([cx-ax, cy-ay],dtype=np.float64)
    qmpxr=float(qmp[0]*r[1]-qmp[1]*r[0])
    eps=1e-9
    if abs(rxs)<eps and abs(qmpxr)<eps:
        # collinear: use overlap midpoint if any
        rr=float(r[0]*r[0]+r[1]*r[1])
        if rr<eps:
            return False, None
        t0=float(((cx-ax)*r[0]+(cy-ay)*r[1])/rr)
        t1=float(((dx-ax)*r[0]+(dy-ay)*r[1])/rr)
        lo=max(0.0,min(t0,t1)); hi=min(1.0,max(t0,t1))
        if hi+eps<lo:
            return False, None
        tm=0.5*(lo+hi)
        return True, np.array([ax+tm*r[0], ay+tm*r[1]],dtype=np.float64)
    if abs(rxs)<eps:
        return False, None
    t=float((qmp[0]*s[1]-qmp[1]*s[0])/rxs)
    u=float((qmp[0]*r[1]-qmp[1]*r[0])/rxs)
    if -eps<=t<=1.0+eps and -eps<=u<=1.0+eps:
        return True, np.array([ax+t*r[0], ay+t*r[1]],dtype=np.float64)
    return False, None


def _collect_cross_letter_intersections(items, use_projected=True):
    out=[]
    n=len(items)
    for i in range(n):
        Pi=items[i]['mapped_projected'] if use_projected and ('mapped_projected' in items[i]) else items[i]['mapped']
        Ei=items[i]['edges_projected'] if use_projected and ('edges_projected' in items[i]) else items[i]['edges']
        ci=items[i].get('char','?')
        for j in range(i+1,n):
            Pj=items[j]['mapped_projected'] if use_projected and ('mapped_projected' in items[j]) else items[j]['mapped']
            Ej=items[j]['edges_projected'] if use_projected and ('edges_projected' in items[j]) else items[j]['edges']
            cj=items[j].get('char','?')
            for ei,(a,b) in enumerate(Ei):
                pa=Pi[a]; pb=Pi[b]
                for ej,(c,d) in enumerate(Ej):
                    pc=Pj[c]; pd=Pj[d]
                    hit,p=_seg_intersection_point(pa,pb,pc,pd)
                    if hit and p is not None:
                        out.append({
                            'i':i,'j':j,'char_i':ci,'char_j':cj,
                            'ei':ei,'ej':ej,
                            'p':p,
                            'seg_i':(pa,pb),
                            'seg_j':(pc,pd),
                        })
    return out

def _build_cross_side_rules(items, use_projected=True):
    """Build local left/right ownership hints around cross-letter intersections.

    Rules are descriptive outputs for stage-3 diagnostics and do not mutate geometry.
    """
    hits = _collect_cross_letter_intersections(items, use_projected=use_projected)
    rules = []
    for h in hits:
        try:
            pa, pb = h.get('seg_i', (None, None))
            pc, pd = h.get('seg_j', (None, None))
            if pa is None or pb is None or pc is None or pd is None:
                continue
            pa = np.asarray(pa, dtype=np.float64).reshape(2,)
            pb = np.asarray(pb, dtype=np.float64).reshape(2,)
            pc = np.asarray(pc, dtype=np.float64).reshape(2,)
            pd = np.asarray(pd, dtype=np.float64).reshape(2,)
            p = np.asarray(h.get('p', (0.0, 0.0)), dtype=np.float64).reshape(2,)

            mi = 0.5 * (pa + pb)
            mj = 0.5 * (pc + pd)
            v = mj - mi
            nv = float(np.hypot(v[0], v[1]))
            if nv < 1e-6:
                continue
            nvec = v / nv

            rules.append({
                'i': int(h.get('i', -1)),
                'j': int(h.get('j', -1)),
                'char_i': str(h.get('char_i', '?')),
                'char_j': str(h.get('char_j', '?')),
                'p': [float(p[0]), float(p[1])],
                # side(x)<=0 => i-side ; side(x)>0 => j-side
                'normal_i_to_j': [float(nvec[0]), float(nvec[1])],
                'seg_i': [[float(pa[0]), float(pa[1])], [float(pb[0]), float(pb[1])]],
                'seg_j': [[float(pc[0]), float(pc[1])], [float(pd[0]), float(pd[1])]],
            })
        except Exception:
            continue
    return rules


def _build_cross_side_bias_overlay_from_rules(rules, W, H, mask_fg=None, radius_px=10.0):
    if mask_fg is None:
        mask_fg = np.ones((H, W), dtype=bool)
    else:
        mask_fg = np.asarray(mask_fg, dtype=bool)

    out = np.zeros((H, W, 3), dtype=np.uint8)
    if not rules:
        return out

    YY, XX = np.indices((H, W), dtype=np.float32)
    r2 = float(max(2.0, radius_px)) ** 2

    for r in rules:
        try:
            p = np.asarray(r.get('p', [0.0, 0.0]), dtype=np.float64).reshape(2,)
            n = np.asarray(r.get('normal_i_to_j', [1.0, 0.0]), dtype=np.float64).reshape(2,)
            nn = float(np.hypot(n[0], n[1]))
            if nn < 1e-8:
                continue
            n = n / nn

            dx = XX - float(p[0])
            dy = YY - float(p[1])
            roi = (dx * dx + dy * dy <= r2) & mask_fg
            if not np.any(roi):
                continue

            side = dx * float(n[0]) + dy * float(n[1])
            m_i = roi & (side <= 0.0)
            m_j = roi & (side > 0.0)

            # i-side red, j-side cyan, center yellow
            out[m_i] = np.array([255, 70, 70], dtype=np.uint8)
            out[m_j] = np.array([70, 230, 255], dtype=np.uint8)

            x = int(round(float(p[0]))); y = int(round(float(p[1])))
            if 0 <= x < W and 0 <= y < H:
                out[max(0, y-1):min(H, y+2), max(0, x-1):min(W, x+2)] = np.array([255, 255, 0], dtype=np.uint8)
        except Exception:
            continue

    return out


def _has_poly_intersection(P, edges, other_polys):
    if not other_polys:
        return False
    for poly in other_polys:
        m=len(poly)
        if m<3:
            continue
        # any endpoint inside polygon
        for q in P:
            if _point_in_poly(q, poly):
                return True
        # segment vs polygon edges
        for a,b in edges:
            pa=P[a]; pb=P[b]
            for i in range(m):
                c=poly[i]; d=poly[(i+1)%m]
                if _seg_cross(pa,pb,c,d):
                    return True
    return False

def _count_intrusion(P, edges, other_polys):
    if not other_polys:
        return 0
    c=0
    for q in P:
        for poly in other_polys:
            if _point_in_poly(q, poly):
                c+=1
                break
    # sample edge midpoints for thin crossings
    for a,b in edges:
        m=(P[a]+P[b])*0.5
        for poly in other_polys:
            if _point_in_poly(m, poly):
                c+=2
                break
    return c

def _farthest_pair(P):
    if len(P)<2:
        return (0,0)
    best=(0,1); bv=-1.0
    for i in range(len(P)):
        d=((P[i+1:]-P[i])**2).sum(axis=1)
        if len(d)==0: continue
        j=i+1+int(np.argmax(d))
        v=float(np.max(d))
        if v>bv:
            bv=v; best=(i,j)
    return best


def _force_vertical_i(P, tgt, tgt_edges):
    Q=np.asarray(P, dtype=np.float64).copy()
    if len(Q)==0:
        return Q
    tep,_=_endpoints_from_edges(len(tgt), tgt_edges)
    if len(tep)>=2:
        ep=tgt[np.asarray(tep,dtype=np.int32)]
        a,b=_farthest_pair(ep)
        e0,e1=int(tep[a]),int(tep[b])
    else:
        e0,e1=_farthest_pair(tgt)
    pA=tgt[e0]; pB=tgt[e1]
    head_t = pA.copy() if ((pA[1] < pB[1]) or (abs(float(pA[1]-pB[1]))<1e-9 and pA[0] <= pB[0])) else pB.copy()
    Q[:,0]=head_t[0]
    return Q


def _axis_map_il(src, src_edges, tgt, tgt_edges, own_hull=None, other_hulls=None, other_domains=None, other_stroke_mask=None):
    # i/l hinge mapping: keep head endpoint fixed, rotate tail direction to avoid intrusion
    tep,_=_endpoints_from_edges(len(tgt), tgt_edges)
    if len(tep)>=2:
        ep=tgt[np.asarray(tep,dtype=np.int32)]
        a,b=_farthest_pair(ep)
        e0,e1=int(tep[a]),int(tep[b])
    else:
        e0,e1=_farthest_pair(tgt)

    # choose head/tail by geometry in noisy target (head: higher point)
    pA=tgt[e0]; pB=tgt[e1]
    if (pA[1] < pB[1]) or (abs(float(pA[1]-pB[1]))<1e-9 and pA[0] <= pB[0]):
        head_t, tail_t = pA.copy(), pB.copy()
    else:
        head_t, tail_t = pB.copy(), pA.copy()

    v0=tail_t-head_t
    nv0=float(np.linalg.norm(v0))
    if nv0<1e-9:
        return None
    d0=v0/nv0

    if own_hull is None:
        hi=convex_hull_idx(tgt)
        H=tgt[hi] if len(hi)>0 else tgt
    else:
        H=np.asarray(own_hull,dtype=np.float64)
    if len(H)<2:
        return None

    # source endpoints with consistent head->tail parameterization
    sep,_=_endpoints_from_edges(len(src), src_edges)
    if len(sep)>=2:
        esp=src[np.asarray(sep,dtype=np.int32)]
        a,b=_farthest_pair(esp)
        sA,sB=int(sep[a]),int(sep[b])
    else:
        sA,sB=_farthest_pair(src)

    psA=src[sA]; psB=src[sB]
    if (psA[1] < psB[1]) or (abs(float(psA[1]-psB[1]))<1e-9 and psA[0] <= psB[0]):
        sh, st = sA, sB
    else:
        sh, st = sB, sA

    u=src[st]-src[sh]
    nu=float(np.linalg.norm(u))
    if nu<1e-9:
        return None
    ud=u/nu
    t=src@ud
    t0=float(src[sh]@ud); t1=float(src[st]@ud)
    lo=min(t0,t1); hi=max(t0,t1)
    den=max(1e-9,hi-lo)
    sparam=np.clip((t-lo)/den,0.0,1.0)

    n=np.array([-ud[1],ud[0]],dtype=np.float64)
    lat=(src-src[sh])@n
    lat_scale=0.05

    def build_with_tail(tail):
        head=head_t
        if float(np.linalg.norm(tail-head))<1e-6:
            return None
        nd=np.array([-(tail-head)[1], (tail-head)[0]],dtype=np.float64)
        ndn=float(np.linalg.norm(nd))
        if ndn>1e-9:
            nd/=ndn
        return (1.0-sparam)[:,None]*head[None,:] + sparam[:,None]*tail[None,:] + (lat_scale*lat)[:,None]*nd[None,:]

    # base from direction ray
    tmax0=ray_tmax(head_t, d0, H)
    if tmax0 is not None and tmax0>1e-6:
        tail0=head_t + tmax0*d0
    else:
        proj=H@d0
        tail0=H[int(np.argmax(proj))]

    other_hulls = other_hulls or []
    other_domains = other_domains or []
    base=build_with_tail(tail0)
    if base is None:
        return None
    if (len(other_domains)==0) and (other_stroke_mask is None):
        return base

    # sample tail by sliding along hull boundary (instead of pure angle rotation)
    Hs=_resample_closed_poly(H, 160)
    if len(Hs)<8:
        return base
    d2=((Hs-tail0[None,:])**2).sum(axis=1)
    i0=int(np.argmin(d2))

    best=base
    base_dom=_count_inside_domains(base, src_edges, other_domains)
    base_ov=_count_on_mask(base, src_edges, other_stroke_mask)
    v0=tail0-head_t
    best_score=base_dom*1e7 + base_ov*1e5

    n=len(Hs)
    # offsets correspond to moving one endpoint along hull boundary
    for off in range(-45, 46):
        j=(i0+off) % n
        tail=Hs[j]
        cand=build_with_tail(tail)
        if cand is None:
            continue
        dom=_count_inside_domains(cand, src_edges, other_domains)
        ov=_count_on_mask(cand, src_edges, other_stroke_mask)

        # angle delta relative to original axis, as tie-breaker only
        v=tail-head_t
        nv=float(np.linalg.norm(v)); nv0=float(np.linalg.norm(v0))
        if nv<1e-9 or nv0<1e-9:
            dang=180.0
        else:
            cs=float(np.clip(np.dot(v,v0)/(nv*nv0), -1.0, 1.0))
            dang=float(np.degrees(np.arccos(cs)))

        score=dom*1e7 + ov*1e5 + 0.10*dang + 0.02*abs(off)
        if score < best_score:
            best, best_score = cand, score

    return best


def find_target_npz(input_png: Path):
    step_hint = _extract_step_from_name(input_png.stem)
    if step_hint is not None:
        step2_name = f'pre_topo_last_input_{step_hint:04d}.npz'
        # Prefer exact same-step skeleton cache derived from input sem_xxxx.png.
        # This prevents accidental fallback to another step (e.g. 2000) by mtime.
        for root in [input_png.parent, input_png.parent.parent, input_png.parent.parent.parent]:
            if not root.exists():
                continue
            cand = root / 'step2_cache' / step2_name
            if cand.is_file():
                return cand

    cands = []
    search_roots = [input_png.parent, input_png.parent.parent, input_png.parent.parent.parent]
    pats = [
        'pre_topo*.npz',
        '*m3topo*.npz',
        '*mask_repaired*.npz',
        '*topo*.npz',
    ]
    for root in search_roots:
        if not root.exists():
            continue
        for p in pats:
            cands.extend(root.glob(p))
        cands.extend(root.glob('step2_cache/*.npz'))
    cands = [p for p in cands if p.is_file()]
    if not cands:
        return None
    # prioritize names
    def score(p: Path):
        n = p.name
        s = 0
        if n.startswith('topo_recovered_'):
            s += 6
        if 'pre_topo' in n:
            s += 5
        if 'm3topo' in n:
            s += 3
        if 'mask_repaired' in n:
            s += 2
        if n.startswith('target_cloud_'):
            s -= 4
        return (s, p.stat().st_mtime)
    cands.sort(key=score, reverse=True)
    return cands[0]


def find_std_npz(std_dir: Path, ch: str):
    p = std_dir / f'{ch}_outline_binding.npz'
    if p.exists():
        return p
    # fallback by startswith
    alt = sorted(std_dir.glob(f'{ch}*.npz'))
    return alt[0] if alt else None


def _extract_step_from_name(name: str):
    ms = re.findall(r'(\d+)', str(name))
    return int(ms[-1]) if ms else None


def _recover_topo_from_target_cloud(target_cloud_npz: Path):
    """Run recover script for one folder, return recovered path if created."""
    if not target_cloud_npz.exists():
        return None
    step = _extract_step_from_name(target_cloud_npz.stem)
    recovered = target_cloud_npz.parent / target_cloud_npz.name.replace('target_cloud_', 'topo_recovered_')
    if recovered.exists():
        return recovered

    script = Path(__file__).resolve().parent / 'recover_topo_from_target_cloud.py'
    if not script.exists():
        return None
    cmd = ['python', str(script), str(target_cloud_npz.parent)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        return None
    if recovered.exists():
        return recovered

    # fallback strict-name lookup by step token
    if step is not None:
        cand = target_cloud_npz.parent / f'topo_recovered_{step:04d}.npz'
        if cand.exists():
            return cand
    return None


def resolve_target_npz(target_npz_arg: str, input_png: Path):
    """Resolve target npz with fallback chain:
    topo_xxxx -> topo_recovered_xxxx -> target_cloud_xxxx (auto-recover).
    """
    explicit = bool(target_npz_arg)
    if explicit:
        p = Path(target_npz_arg).resolve()
        step = _extract_step_from_name(p.stem)
        if p.exists():
            if p.name.startswith('target_cloud_'):
                rec = _recover_topo_from_target_cloud(p)
                return rec if rec is not None else p
            return p

        # explicit path missing: try sibling fallbacks with same step token
        parent = p.parent
        if step is not None:
            cand_topo_rec = parent / f'topo_recovered_{step:04d}.npz'
            if cand_topo_rec.exists():
                return cand_topo_rec
            cand_tc = parent / f'target_cloud_{step:04d}.npz'
            if cand_tc.exists():
                rec = _recover_topo_from_target_cloud(cand_tc)
                return rec if rec is not None else cand_tc
        return None

    # auto-discover
    p = find_target_npz(input_png)
    if p is None:
        return None
    if p.name.startswith('target_cloud_'):
        rec = _recover_topo_from_target_cloud(p)
        return rec if rec is not None else p
    return p




def run_sdf_upscale_preprocess(input_png: Path, out_dir: Path, iters: int = 0, work_res: int = 0):
    script_dir = Path(__file__).resolve().parent
    script_candidates = [
        script_dir / 'upscale_sdf' / 'upscale_sdf_constrained.py',
        script_dir.parent.parent / 'upscale_sdf' / 'upscale_sdf_constrained.py',
    ]
    script = next((candidate for candidate in script_candidates if candidate.exists()), None)
    if script is None:
        checked = ', '.join(str(candidate) for candidate in script_candidates)
        raise FileNotFoundError(f'sdf upscale script not found; checked: {checked}')

    sdf_dir = out_dir / 'sdf_upscale_pre'
    sdf_dir.mkdir(parents=True, exist_ok=True)
    for stale_name in ('input_mask_bin.png', 'input_mask_gray.png'):
        stale_path = sdf_dir / stale_name
        if stale_path.exists():
            stale_path.unlink()

    # Force SDF-upscale subprocess to run in wordvg env (cv2 available, much faster).
    cmd = [
        'conda', 'run', '-n', 'wordvg', 'python',
        str(script),
        '--input', str(input_png),
        '--out_dir', str(sdf_dir),
        '--input_mask_mode', 'gray',
        '--sem_mode', 'mask',
        '--iters', str(max(0, int(iters))),
        '--dump_prior_stages',
    ]
    if int(work_res) > 0:
        cmd.extend(['--work_res', str(int(work_res))])

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout or '').strip()
        raise RuntimeError(f'sdf-upscale failed: {msg[-2000:]}')

    cands = [
        sdf_dir / 'prior_stages' / '6_final_threshold_mask.png',
        sdf_dir / 'final_mask_constrained.png',
    ]
    out_mask = None
    for c in cands:
        if c.exists():
            out_mask = c
            break
    if out_mask is None:
        raise FileNotFoundError('sdf-upscale succeeded but no output mask found')

    mask_image = Image.open(out_mask).convert('L')
    mask_array = np.asarray(mask_image, dtype=np.uint8)
    source_array = np.asarray(Image.open(input_png).convert('L'), dtype=np.uint8)
    source_dark_ratio = float(np.mean(source_array < 127))
    output_dark_ratio = float(np.mean(mask_array < 127))
    if abs((1.0 - output_dark_ratio) - source_dark_ratio) < abs(output_dark_ratio - source_dark_ratio):
        normalized_mask = sdf_dir / 'final_mask_dark_foreground.png'
        Image.fromarray(255 - mask_array, mode='L').save(normalized_mask)
        out_mask = normalized_mask

    return out_mask, sdf_dir, proc.stdout


def prepare_input_mask(input_png: Path, out_dir: Path, width: int, height: int, thresh: int, content_scale: float):
    rgb = np.asarray(Image.open(input_png).convert('RGB'), dtype=np.uint8)
    gray = np.asarray(Image.fromarray(rgb, mode='RGB').convert('L'), dtype=np.uint8)
    chroma = rgb.max(axis=2).astype(np.int16) - rgb.min(axis=2).astype(np.int16)
    gray = gray.copy()
    gray[chroma > 32] = 255
    base = Image.fromarray(gray, mode='L').resize((int(width), int(height)), Image.Resampling.BICUBIC)
    scale = max(1e-3, float(content_scale))
    scaled_width = max(1, int(round(float(width) * scale)))
    scaled_height = max(1, int(round(float(height) * scale)))
    scaled = np.asarray(base.resize((scaled_width, scaled_height), Image.Resampling.BICUBIC), dtype=np.uint8)
    placed = np.full((int(height), int(width)), 255, dtype=np.uint8)
    src_x0 = max(0, (scaled_width - int(width)) // 2)
    src_y0 = max(0, (scaled_height - int(height)) // 2)
    dst_x0 = max(0, (int(width) - scaled_width) // 2)
    dst_y0 = max(0, (int(height) - scaled_height) // 2)
    copy_width = min(int(width) - dst_x0, scaled_width - src_x0)
    copy_height = min(int(height) - dst_y0, scaled_height - src_y0)
    if copy_width > 0 and copy_height > 0:
        placed[dst_y0:dst_y0 + copy_height, dst_x0:dst_x0 + copy_width] = scaled[
            src_y0:src_y0 + copy_height, src_x0:src_x0 + copy_width
        ]
    output_path = out_dir / '0_prepared_input_mask.png'
    Image.fromarray(placed, mode='L').save(output_path)
    return output_path


def parse_args():
    ap = argparse.ArgumentParser(description='One-shot upscale + hull-align standard skeletons onto target NPZ points')
    ap.add_argument('input_png', type=str, help='Input PNG (mask or skeleton overlay)')
    ap.add_argument('--target-npz', type=str, default='', help='Optional explicit target npz; default auto-discover')
    ap.add_argument('--std-dir', type=str,
                    default='/mnt/d/code/word2vg/pipe/pipeline/ttf2besizer/out_stage_100px_fixed_spur_super_mesh',
                    help='Directory containing standard *_outline_binding.npz files')
    ap.add_argument('--letters', type=str, default='came', help='Letters to map (order must match target edge index order)')
    ap.add_argument('--out-dir', type=str, default='', help='Optional output directory')
    ap.add_argument('--edge-start', type=int, default=0, help='Start edge index in target npz for first letter in --letters')
    ap.add_argument('--passthrough-letters', type=str, default='', help='Selector for passthrough slots: letters, offsets (e.g. 2 or 1-3), absolute edge idx with @ (e.g. @7 or @7-@9).')
    ap.add_argument('--concave-tps-letters', type=str, default='', help='Selector for concave-outline TPS mapping. Supports letters, offsets, and @absolute indices.')
    ap.add_argument('--mvc', type=str, default='', help='Selector for MVC mapping slots. Supports letters, offsets, and @absolute indices.')
    ap.add_argument('--point-step', type=int, default=1, help='Draw every Nth mapped point')
    ap.add_argument('--line-width', type=int, default=2)
    ap.add_argument('--zoom', type=float, default=1.0,
                    help='Skeleton zoom factor around canvas center. e.g. --zoom 0.75 shrinks skeleton rendering to 75%%.')
    ap.add_argument('--mask-thresh', type=int, default=127, help='Foreground threshold (0-255) for inside-mask extraction')
    ap.add_argument('--mask-content-scale', type=float, default=1.0,
                    help='Centered scale applied to the extracted mask foreground; use 1.25 to undo a 0.8 source-mask scale.')
    ap.add_argument('--project-iters', type=int, default=60, help='Iterations for graph projection into mask')
    ap.add_argument('--project-mode', type=str, default='legacy',
                    choices=['legacy', 'chain_push_rigid'],
                    help='Stage-2 projection mode: legacy keeps original pipeline; chain_push_rigid pushes outside edge-chains inward first, then falls back to legacy if needed.')
    ap.add_argument('--closed-loop-boundary-reroute', action=argparse.BooleanOptionalAction, default=False,
                    help='If enabled, for closed-loop components replace mask-outside edge segments with sampled mask-boundary arcs before legacy stage-2 projection.')
    ap.add_argument('--closed-loop-reroute-post-resample', action=argparse.BooleanOptionalAction, default=True,
                    help='Post-resample rerouted boundary arcs automatically by replaced-node count; use --no-closed-loop-reroute-post-resample to disable.')
    ap.add_argument('--closed-loop-reroute-score-by-outside-fit', action=argparse.BooleanOptionalAction, default=False,
                    help='When rerouting closed-loop outside branches, score the two contour arcs by proximity to the outside component instead of using only the shorter contour arc.')
    ap.add_argument('--reverse-min-bad-edges', type=int, default=6, help='Trigger reverse-restore only if post-ARAP bad edges exceed this count')
    ap.add_argument('--reverse-min-bad-ratio', type=float, default=0.12, help='Trigger reverse-restore only if post-ARAP bad-edge ratio exceeds this')
    ap.add_argument('--sdf-upscale-first', action=argparse.BooleanOptionalAction, default=True,
                    help='Run non-VSD sdf-upscale preprocessing before the main pipeline.')
    ap.add_argument('--sdf-upscale-iters', type=int, default=0, help='Iterations for sdf-upscale preprocess.')
    ap.add_argument('--sdf-work-res', type=int, default=0, help='Optional work resolution for sdf-upscale preprocess (0=full).')
    ap.add_argument('--region-hires-downsample', type=int, default=1,
                    help='Compute region map on downsampled high-res grid for speed (>=1), then upsample back.')
    ap.add_argument('--pure-hull-reoccupy', action=argparse.BooleanOptionalAction, default=True,
                    help='After the pure-hull partition, translate and expand each skeleton inside its original hull territory.')
    ap.add_argument('--pure-hull-reoccupy-min-scale', type=float, default=0.65,
                    help='Minimum per-axis scale allowed while recovering a skeleton that initially falls outside its territory.')
    ap.add_argument('--pure-hull-reoccupy-max-scale', type=float, default=2.5,
                    help='Maximum per-axis scale during pure-hull territory reoccupation.')
    ap.add_argument('--pure-hull-reoccupy-max-anisotropy', type=float, default=1.8,
                    help='Maximum ratio between the two reoccupation axis scales.')
    ap.add_argument('--pure-hull-reoccupy-max-shear', type=float, default=0.45,
                    help='Maximum horizontal shear used to follow bent or slanted hull territories.')
    ap.add_argument('--pure-hull-reoccupy-target-coverage', type=float, default=0.76,
                    help='Per-axis territory coverage target for the dual-axis elastic pass.')
    ap.add_argument('--pure-hull-reoccupy-coverage-floor', type=float, default=0.64,
                    help='Coverage below this value receives the full elastic correction strength.')
    ap.add_argument('--pure-hull-reoccupy-elastic-strength', type=float, default=0.85,
                    help='Maximum blend strength of the dual-axis local-width correction.')
    ap.add_argument('--final-skeleton-source', type=str, default='pure_hull_reoccupy',
                    choices=['pure_hull_reoccupy', 'region_fill'],
                    help='Final skeleton geometry source: stable stage-3d reoccupation or legacy stage-6 region fill/resample.')
    ap.add_argument('--nested', action=argparse.BooleanOptionalAction, default=False,
                    help='Use 3c nested/penetration-corrected region labels as the input of downstream region/bezier-boundary optimization.')
    ap.add_argument('--region-flow-source', type=str, default='pure_hull',
                    choices=['pure_hull', 'reclaimed', 'rendered'],
                    help='Initial Stage-6 partition: exact 3c pure-hull labels, corrected 3c reclaimed labels, or a new skeleton-distance rendering.')
    ap.add_argument('--region-refine-pure-hull', action=argparse.BooleanOptionalAction, default=False,
                    help='Allow thin-branch pruning and conflict relabeling to modify pure-hull/reclaimed Stage-6 inputs.')
    ap.add_argument('--region-prune-thin-branches', action=argparse.BooleanOptionalAction, default=True,
                    help='Reassign unreachable thin branches after region map partition.')
    ap.add_argument('--region-prune-radius-scale', type=float, default=1.0,
                    help='Scale factor on per-letter reference disk thickness for thin-branch pruning.')
    ap.add_argument('--region-prune-spike-sdf-frac', type=float, default=0.6,
                    help='Only pixels with region SDF <= frac * reference radius are treated as spike candidates.')
    ap.add_argument('--region-prune-reach-scale', type=float, default=0.65,
                    help='Reachability radius scale for spike candidates; smaller means more aggressive spike removal.')
    ap.add_argument('--region-prune-competitor-margin', type=float, default=0.75,
                    help='If another region skeleton is this many pixels closer in spike area, reassign to that region.')
    ap.add_argument('--region-skel-priority-fix', action=argparse.BooleanOptionalAction, default=True,
                    help='Apply skeleton-priority correction even in single-hull areas.')
    ap.add_argument('--region-skel-priority-margin', type=float, default=1.2,
                    help='Reassign when another skeleton is closer by at least this margin (px).')
    ap.add_argument('--region-skel-priority-near-scale', type=float, default=1.0,
                    help='Require winner distance < near_scale * winner reference radius.')
    ap.add_argument('--hull-rotfit-prealign', action=argparse.BooleanOptionalAction, default=False,
                    help='Pre-align source skeleton to target by rotation+scale point-cloud fit before hull mapping.')
    ap.add_argument('--hull-rotfit-max-scale', type=float, default=3.0,
                    help='Clamp for pre-align scale ratio to avoid extreme stretching.')
    ap.add_argument('--hull-rotfit-angle-step-deg', type=float, default=5.0,
                    help='Angle probe step in degrees for rotfit search.')
    ap.add_argument('--hull-hybrid', nargs='?', const='__all__', default='',
                    help='Hull hybrid mode. No value: use legacy hybrid (radial then TPS refine). With letters (e.g. --hull-hybrid e or --hull-hybrid eil): those letters use pure radial fit, others stay pure TPS.')
    ap.add_argument('--hull-auto-select', action=argparse.BooleanOptionalAction, default=False,
                    help='Auto-select per-letter mapping between pure TPS and pure radial by geometric score.')
    ap.add_argument('--fit-mode', type=str, default='legacy', choices=['legacy', 'graph_arap', 'auto'],
                    help='Initial skeleton fitting: legacy hull/TPS, graph_arap topology-preserving graph registration, or auto quality selection.')
    ap.add_argument('--graph-arap-iters', type=int, default=18)
    ap.add_argument('--graph-arap-samples-per-edge', type=int, default=5)
    ap.add_argument('--graph-arap-data-weight', type=float, default=2.0)
    ap.add_argument('--graph-arap-landmark-weight', type=float, default=12.0)
    ap.add_argument('--graph-arap-correspondence-weight', type=float, default=1.0)
    ap.add_argument('--graph-arap-rigidity-weight', type=float, default=20.0)
    ap.add_argument('--graph-arap-laplacian-weight', type=float, default=1.5)
    ap.add_argument('--graph-arap-position-weight', type=float, default=0.02)
    ap.add_argument('--graph-arap-max-step-px', type=float, default=8.0)
    ap.add_argument('--graph-arap-trim-quantile', type=float, default=0.90)
    ap.add_argument('--graph-arap-inside-margin-px', type=float, default=0.75)
    ap.add_argument('--graph-arap-angle-step-deg', type=float, default=15.0)
    ap.add_argument('--graph-arap-allow-reflection', action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument('--endpoint-hull-corner-attach', action=argparse.BooleanOptionalAction, default=False,
                    help='If enabled, endpoint of single-chain may be snapped to a convex-hull corner when outward-normal ray is feasible.')
    ap.add_argument('--endpoint-hull-corner-max-stretch-ratio', type=float, default=2.0,
                    help='Max allowed endpoint neighbor-edge stretch ratio for hull-corner snapping.')
    ap.add_argument('--endpoint-hull-corner-ext-check-px', type=float, default=10.0,
                    help='Extension length (px) for self-hit check along hull edge direction.')
    ap.add_argument('--trim-outside-single-chain', action=argparse.BooleanOptionalAction, default=False,
                    help='Before stage-2 projection, trim mask-outside endpoint-side single-chain tails while preserving core topology.')
    ap.add_argument('--drop-outside-single-chain-no-head', nargs='?', const='__all__', default='',
                    help='Before stage-2 projection, directly delete mask-outside single-chain components that do not reach any degree>2 head. Pass letters/indices to enable selectively; no value means all letters.')
    ap.add_argument('--tail_detect', type=str, default='',
                    help='Letters to apply external tail-trim fitting on (e.g. h or came). Uses --tail-detect-payload suggestions.')
    ap.add_argument('--tail-detect-payload', type=str, default='',
                    help='JSON payload from region_partition_from_skeleton_mask.py containing per-edge cut-edge suggestions.')
    ap.add_argument('--il-region-line-place', action=argparse.BooleanOptionalAction, default=True,
                    help='Defer i/l placement until region map is built, then fit a representative line inside each i/l region.')
    ap.add_argument('--il-region-line-max-angle-deg', type=float, default=30.0,
                    help='Max allowed direction deviation from original i/l skeleton when fitting region representative line.')
    ap.add_argument('--long-chain-viz-enable', action=argparse.BooleanOptionalAction, default=True,
                    help='Export 0_xxx side-by-side long-chain visualization for input target skeletons.')
    ap.add_argument('--long-chain-ratio-thr', type=float, default=0.35,
                    help='Median-based scale q: long if chain_len >= max(min_len_px, q * median_leaf_len).')
    ap.add_argument('--long-chain-min-len-px', type=float, default=14.0,
                    help='Absolute length threshold for long-chain highlighting in output pixels.')
    ap.add_argument('--long-chain-min-straightness', type=float, default=0.45,
                    help='Minimum chord/arc ratio for leaf-chain to be considered long-chain.')
    ap.add_argument('--long-chain-min-elongation', type=float, default=1.6,
                    help='Minimum bbox elongation (long_axis/short_axis) for leaf-chain filtering.')
    ap.add_argument('--long-chain-max-lcc-drop', type=float, default=0.08,
                    help='Reject chain if removing it drops largest-component edge-length ratio by more than this.')
    ap.add_argument('--long-chain-max-diam-drop', type=float, default=0.10,
                    help='Reject chain if removing it drops weighted graph diameter ratio by more than this.')
    ap.add_argument('--long-chain-min-thickness-contrast', type=float, default=1.12,
                    help='Require root_thickness / chain_thickness >= this to mark chain as protrusion.')
    ap.add_argument('--long-chain-max-core-intrusion', type=float, default=0.35,
                    help='Max fraction of chain points lying in high-EDT core area.')
    ap.add_argument('--long-chain-short-len-px', type=float, default=8.0,
                    help='Allow shorter endpoint spikes if they are very straight/elongated.')
    ap.add_argument('--e-trocr-refine', action=argparse.BooleanOptionalAction, default=False,
                    help='Refine letter e after hull mapping using TrOCR encoder feature similarity.')
    ap.add_argument('--e-trocr-path', type=str, default='',
                    help='Local TrOCR model path for --e-trocr-refine.')
    ap.add_argument('--e-trocr-device', type=str, default='cpu',
                    help='Device for TrOCR refine, e.g. cpu/cuda:0')
    ap.add_argument('--e-trocr-iters', type=int, default=2)
    ap.add_argument('--e-trocr-step-px', type=float, default=2.0)
    ap.set_defaults(**LEGACY_HULL_SHARED_DEFAULTS)
    return ap.parse_args()


def _build_inside_mask(rgb, thresh):
    gray = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)
    H, W = gray.shape
    chroma = np.max(rgb, axis=2).astype(np.int16) - np.min(rgb, axis=2).astype(np.int16)
    neutral = chroma <= 32
    band_width = max(1, min(H, W) // 16)
    border_band = np.zeros((H, W), dtype=bool)
    border_band[:band_width, :] = True
    border_band[-band_width:, :] = True
    border_band[:, :band_width] = True
    border_band[:, -band_width:] = True
    background_samples = gray[border_band & neutral]
    if background_samples.size == 0:
        background_samples = gray[neutral]
    bg_is_white = float(np.median(background_samples)) >= 127.5 if background_samples.size else True
    # Auto polarity: background is corner color (black/white), foreground is the opposite.
    if bg_is_white:
        return neutral & (gray < float(thresh))
    return neutral & (gray > float(thresh))


def _nearest_inside_lookup(inside):
    inside = np.asarray(inside, dtype=bool)
    # Global rule: project to nearest inside-boundary point first, avoid deep-center jumps.
    nbr = np.ones((3, 3), dtype=bool)
    boundary = inside & ndi.binary_dilation(~inside, structure=nbr)
    target = boundary if np.any(boundary) else inside
    dist, idx = ndi.distance_transform_edt(~target, return_indices=True)
    return dist, idx


def _clamp_xy(P, W, H):
    Q = P.copy()
    Q[:, 0] = np.clip(Q[:, 0], 0, W - 1)
    Q[:, 1] = np.clip(Q[:, 1], 0, H - 1)
    return Q


def _inside_at_xy(P, inside):
    H, W = inside.shape
    xi = np.clip(np.round(P[:, 0]).astype(int), 0, W - 1)
    yi = np.clip(np.round(P[:, 1]).astype(int), 0, H - 1)
    return inside[yi, xi]


def _nearest_inside_point(x, y, idx, W, H):
    xi = int(np.clip(round(x), 0, W - 1))
    yi = int(np.clip(round(y), 0, H - 1))
    ny = float(idx[0, yi, xi])
    nx = float(idx[1, yi, xi])
    return np.array([nx, ny], dtype=np.float64)


def _move_toward(q, target, max_step=1.5):
    q = np.asarray(q, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    d = target - q
    n = float(np.linalg.norm(d))
    if n <= max_step or n < 1e-9:
        return target.copy()
    return q + (d / n) * float(max_step)


def _project_graph_inside(P, edges, inside, n_iter=60):
    if len(P) == 0 or len(edges) == 0:
        return P
    H, W = inside.shape
    P0 = P.copy()
    L0 = np.array([max(1e-6, np.linalg.norm(P0[a] - P0[b])) for a, b in edges], dtype=np.float64)
    _, idx = _nearest_inside_lookup(inside)
    n = len(P)
    adj = [[] for _ in range(n)]
    for ei, (a, b) in enumerate(edges):
        adj[a].append((b, ei))
        adj[b].append((a, ei))

    X = P.copy()
    for _ in range(max(1, int(n_iter))):
        F = np.zeros_like(X, dtype=np.float64)

        in_pt = _inside_at_xy(X, inside)
        for i in range(n):
            if not in_pt[i]:
                q = _nearest_inside_point(X[i, 0], X[i, 1], idx, W, H)
                F[i] += 0.65 * (q - X[i])

        ts = (0.25, 0.5, 0.75)
        for a, b in edges:
            pa = X[a]
            pb = X[b]
            for t in ts:
                q = (1.0 - t) * pa + t * pb
                xj = int(np.clip(round(q[0]), 0, W - 1))
                yj = int(np.clip(round(q[1]), 0, H - 1))
                if not inside[yj, xj]:
                    qi = _nearest_inside_point(q[0], q[1], idx, W, H)
                    d = qi - q
                    F[a] += 0.28 * (1.0 - t) * d
                    F[b] += 0.28 * t * d

        for ei, (a, b) in enumerate(edges):
            v = X[b] - X[a]
            l = float(np.linalg.norm(v))
            if l < 1e-6:
                continue
            u = v / l
            dl = L0[ei] - l
            ff = 0.22 * dl * u
            F[a] -= ff
            F[b] += ff

        for i in range(n):
            if not adj[i]:
                continue
            nei = np.array([X[j] for j, _ in adj[i]], dtype=np.float64)
            mean_nei = nei.mean(axis=0)
            F[i] += 0.10 * (mean_nei - X[i])

        X = _clamp_xy(X + 0.85 * F, W, H)

    return X


def _count_crossing_edges(P, edges, inside, W, H):
    bad = 0
    for a, b in edges:
        pa = P[a]
        pb = P[b]
        is_bad = False
        for t in np.linspace(0.05,0.95,19):
            q = (1.0 - t) * pa + t * pb
            xj = int(np.clip(round(q[0]), 0, W - 1))
            yj = int(np.clip(round(q[1]), 0, H - 1))
            if not inside[yj, xj]:
                is_bad = True
                break
        if is_bad:
            bad += 1
    return bad


def _densify_graph(P, edges, step=2.0):
    P=np.asarray(P,float)
    if len(P)==0:
        return np.zeros((0,2),float), []
    dpts=[]
    dedges=[]
    for a,b in edges:
        pa=P[a]; pb=P[b]
        L=float(np.linalg.norm(pb-pa))
        n=max(1,int(np.ceil(L/max(1e-6,step))))
        base=len(dpts)
        for i in range(n+1):
            t=i/float(n)
            dpts.append((1-t)*pa+t*pb)
            if i>0:
                dedges.append((base+i-1, base+i))
    if not dpts:
        return P.copy(), edges.copy()
    return np.asarray(dpts,float), dedges


def _nearest_points(src, tgt):
    # src:(N,2) tgt:(M,2)
    if len(src)==0 or len(tgt)==0:
        return np.zeros((len(src),2),float)
    out=np.zeros_like(src)
    bs=1024
    for i in range(0,len(src),bs):
        B=src[i:i+bs]
        d=((B[:,None,:]-tgt[None,:,:])**2).sum(axis=2)
        j=np.argmin(d,axis=1)
        out[i:i+bs]=tgt[j]
    return out


def _fallback_reverse_restore(initP, initE, targetP, inside, n_iter=80, W=0, H=0, idx=None):
    # optimize dense initial skeleton toward dense target while always projected in-mask
    X,E=_densify_graph(initP, initE, step=2.0)
    T,_=_densify_graph(targetP, initE, step=2.0)
    if len(X)==0:
        return X,E,{'triggered':False,'cost_trace':[],'final_cost':0.0,'iters':0}
    Hm,Wm=inside.shape
    W = W or Wm; H = H or Hm
    _,nn_idx=_nearest_inside_lookup(inside)

    L0=np.array([max(1e-6,np.linalg.norm(X[a]-X[b])) for a,b in E],float) if E else np.zeros((0,),float)
    trace=[]
    lr=0.9
    for it in range(max(1,int(n_iter))):
        F=np.zeros_like(X)
        # attraction to target dense points
        Q=_nearest_points(X,T)
        F += 0.40*(Q-X)

        # outside pull
        in_pt=_inside_at_xy(X,inside)
        for i in range(len(X)):
            if not in_pt[i]:
                q=_nearest_inside_point(X[i,0],X[i,1],nn_idx,W,H)
                F[i]+=0.75*(q-X[i])

        # edge-mid outside pull + length preserve
        for ei,(a,b) in enumerate(E):
            pa=X[a]; pb=X[b]
            for t in (0.25,0.5,0.75):
                q=(1-t)*pa+t*pb
                xj=int(np.clip(round(q[0]),0,W-1)); yj=int(np.clip(round(q[1]),0,H-1))
                if not inside[yj,xj]:
                    qi=_nearest_inside_point(q[0],q[1],nn_idx,W,H)
                    d=qi-q
                    F[a]+=0.22*(1-t)*d
                    F[b]+=0.22*t*d
            v=pb-pa
            l=float(np.linalg.norm(v))
            if l>1e-6:
                u=v/l; dl=L0[ei]-l
                ff=0.20*dl*u
                F[a]-=ff; F[b]+=ff

        # smooth
        # cheap laplacian via incident average
        deg=np.zeros((len(X),),float)
        acc=np.zeros_like(X)
        for a,b in E:
            acc[a]+=X[b]; acc[b]+=X[a]
            deg[a]+=1; deg[b]+=1
        m=deg>0
        F[m]+=0.10*(acc[m]/deg[m,None]-X[m])

        X = _clamp_xy(X + lr*F, W, H)
        # hard project any outside points
        in_pt=_inside_at_xy(X,inside)
        for i in np.where(~in_pt)[0]:
            X[i]=_nearest_inside_point(X[i,0],X[i,1],nn_idx,W,H)

        # cost/log
        Q=_nearest_points(X,T)
        c_att=float(np.mean(np.sqrt(((X-Q)**2).sum(axis=1))))
        bad=_count_crossing_edges(X,E,inside,W,H)
        out=int((~_inside_at_xy(X,inside)).sum())
        c= c_att + 0.8*bad + 0.2*out
        trace.append({'iter':it,'cost':c,'att':c_att,'outside_pts':out,'crossing_edges':int(bad)})
        if bad==0 and out==0 and it>8:
            break
        lr*=0.985

    info={'triggered':True,'cost_trace':trace,'final_cost':(trace[-1]['cost'] if trace else 0.0),'iters':len(trace)}
    return X,E,info


def _project_graph_inside_laplacian(P, edges, inside, n_iter=80):
    if len(P)==0 or len(edges)==0:
        return P
    H,W=inside.shape
    _,idx=_nearest_inside_lookup(inside)
    X=P.copy().astype(np.float64)

    n=len(X)
    adj=[[] for _ in range(n)]
    for a,b in edges:
        adj[a].append(b); adj[b].append(a)

    # build Laplacian once
    L=np.zeros((n,n),dtype=np.float64)
    for i in range(n):
        di=len(adj[i])
        if di==0:
            L[i,i]=1.0
            continue
        L[i,i]=float(di)
        for j in adj[i]:
            L[i,j]-=1.0

    I=np.eye(n,dtype=np.float64)
    lam=1.5

    for _ in range(max(1,int(n_iter))):
        # anchors from violations (point + edge-mid samples)
        anchor_pos={}  # idx -> pos
        in_pt=_inside_at_xy(X,inside)
        for i in np.where(~in_pt)[0]:
            anchor_pos[int(i)] = _nearest_inside_point(X[i,0],X[i,1],idx,W,H)

        for a,b in edges:
            pa=X[a]; pb=X[b]
            for t in np.linspace(0.1,0.9,9):
                q=(1.0-t)*pa+t*pb
                xj=int(np.clip(round(q[0]),0,W-1)); yj=int(np.clip(round(q[1]),0,H-1))
                if not inside[yj,xj]:
                    qi=_nearest_inside_point(q[0],q[1],idx,W,H)
                    da=(1.0-t)*(qi-q)
                    db=t*(qi-q)
                    ai=int(a); bi=int(b)
                    anchor_pos[ai] = X[ai] + 0.9*da if ai not in anchor_pos else 0.5*(anchor_pos[ai] + (X[ai] + 0.9*da))
                    anchor_pos[bi] = X[bi] + 0.9*db if bi not in anchor_pos else 0.5*(anchor_pos[bi] + (X[bi] + 0.9*db))

        if not anchor_pos:
            break

        A = lam*L + 0.05*I
        bx = 0.05*X[:,0].copy()
        by = 0.05*X[:,1].copy()

        # hard anchors via row overwrite
        for i,pos in anchor_pos.items():
            A[i,:]=0.0
            A[i,i]=1.0
            bx[i]=pos[0]
            by[i]=pos[1]

        try:
            nx=np.linalg.solve(A,bx)
            ny=np.linalg.solve(A,by)
            X=np.stack([nx,ny],axis=1)
        except np.linalg.LinAlgError:
            # fallback jacobi-like step
            X2=X.copy()
            for i in range(n):
                if i in anchor_pos:
                    X2[i]=anchor_pos[i]
                elif adj[i]:
                    X2[i]=0.7*np.mean(X[adj[i]],axis=0)+0.3*X[i]
            X=X2

        X=_clamp_xy(X,W,H)

    return X


def _nearest_project_then_smooth(P, edges, inside, proj_iters=12, smooth_iters=10):
    if len(P)==0:
        return P
    H,W=inside.shape
    _,idx=_nearest_inside_lookup(inside)
    X=P.copy().astype(np.float64)

    # 1) nearest-domain projection (points + edge samples)
    for _ in range(max(1,int(proj_iters))):
        moved=False
        in_pt=_inside_at_xy(X,inside)
        for i in np.where(~in_pt)[0]:
            q=_nearest_inside_point(X[i,0],X[i,1],idx,W,H)
            if np.linalg.norm(q-X[i])>1e-6:
                X[i]=q; moved=True

        for a,b in edges:
            pa=X[a]; pb=X[b]
            for t in np.linspace(0.1,0.9,9):
                q=(1-t)*pa+t*pb
                xj=int(np.clip(round(q[0]),0,W-1)); yj=int(np.clip(round(q[1]),0,H-1))
                if not inside[yj,xj]:
                    qi=_nearest_inside_point(q[0],q[1],idx,W,H)
                    d=qi-q
                    X[a]+=0.55*(1-t)*d
                    X[b]+=0.55*t*d
                    moved=True
        X=_clamp_xy(X,W,H)
        if not moved:
            break

    # 2) smoothing (Taubin-like: smooth then slight inflate), each pass reproject violations
    n=len(X)
    adj=[[] for _ in range(n)]
    for a,b in edges:
        adj[a].append(b); adj[b].append(a)

    def lap_step(Y, alpha):
        Z=Y.copy()
        for i in range(n):
            if not adj[i]:
                continue
            m=np.mean(Y[adj[i]],axis=0)
            Z[i]=Y[i]+alpha*(m-Y[i])
        return Z

    for _ in range(max(1,int(smooth_iters))):
        X=lap_step(X, 0.25)
        X=lap_step(X,-0.22)
        X=_clamp_xy(X,W,H)
        in_pt=_inside_at_xy(X,inside)
        for i in np.where(~in_pt)[0]:
            X[i]=_nearest_inside_point(X[i,0],X[i,1],idx,W,H)

    return X


def _edge_outside_flags(P, edges, inside, W, H):
    flags=[]
    for a,b in edges:
        pa=P[a]; pb=P[b]
        bad=False
        for t in np.linspace(0.1,0.9,9):
            q=(1.0-t)*pa+t*pb
            xj=int(np.clip(round(q[0]),0,W-1)); yj=int(np.clip(round(q[1]),0,H-1))
            if not inside[yj,xj]:
                bad=True; break
        flags.append(bad)
    return flags


def _build_edge_adjacency(edges):
    m=len(edges)
    v2e={}
    for i,(a,b) in enumerate(edges):
        v2e.setdefault(int(a),[]).append(i)
        v2e.setdefault(int(b),[]).append(i)
    adj=[set() for _ in range(m)]
    for lst in v2e.values():
        for i in lst:
            for j in lst:
                if i!=j: adj[i].add(j)
    return adj


def _connected_components_edge(mask_flags, edge_adj):
    n=len(mask_flags)
    vis=[False]*n
    comps=[]
    for i in range(n):
        if vis[i] or (not mask_flags[i]):
            continue
        st=[i]; vis[i]=True; cc=[i]
        while st:
            u=st.pop()
            for v in edge_adj[u]:
                if (not vis[v]) and mask_flags[v]:
                    vis[v]=True; st.append(v); cc.append(v)
        comps.append(cc)
    return comps


def _chain_nodes_from_edges(comp_edges, edges):
    nodes=set()
    for ei in comp_edges:
        a,b=edges[ei]; nodes.add(int(a)); nodes.add(int(b))
    return sorted(nodes)


def _chain_push_direction(P, comp_edges, edges, inside, idx, W, H):
    vecs=[]
    for ei in comp_edges:
        a,b=edges[ei]
        pa=P[a]; pb=P[b]
        for t in np.linspace(0.1,0.9,9):
            q=(1.0-t)*pa+t*pb
            xj=int(np.clip(round(q[0]),0,W-1)); yj=int(np.clip(round(q[1]),0,H-1))
            if not inside[yj,xj]:
                qi=_nearest_inside_point(q[0],q[1],idx,W,H)
                d=qi-q
                if np.linalg.norm(d)>1e-6:
                    vecs.append(d)
    if not vecs:
        return np.zeros((2,),float)
    v=np.mean(np.asarray(vecs,float),axis=0)
    n=float(np.linalg.norm(v))
    return v/n if n>1e-9 else v


def _outside_measure(P, edges, inside, W, H):
    out=int((~_inside_at_xy(P,inside)).sum())
    bad=_count_crossing_edges(P,edges,inside,W,H)
    return out,bad


def _push_outside_chains_inside(P, edges, inside, max_outer_iters=40):
    if len(P)==0 or len(edges)==0:
        return P
    H,W=inside.shape
    _,idx=_nearest_inside_lookup(inside)
    X=P.copy().astype(np.float64)

    edge_adj=_build_edge_adjacency(edges)

    for _ in range(max_outer_iters):
        flags=_edge_outside_flags(X, edges, inside, W, H)
        comps=_connected_components_edge(flags, edge_adj)
        out,bad=_outside_measure(X,edges,inside,W,H)
        if out==0 and bad==0:
            break
        if not comps and out>0:
            # only isolated outside points
            in_pt=_inside_at_xy(X,inside)
            for i in np.where(~in_pt)[0]:
                X[i]=_nearest_inside_point(X[i,0],X[i,1],idx,W,H)
            continue

        improved=False
        for cc in comps:
            nodes=_chain_nodes_from_edges(cc,edges)
            if not nodes:
                continue
            dirv=_chain_push_direction(X,cc,edges,inside,idx,W,H)
            if np.linalg.norm(dirv)<1e-9:
                continue
            base_out,base_bad=_outside_measure(X,edges,inside,W,H)
            alpha=1.5
            accepted=False
            for _ls in range(8):
                Y=X.copy()
                for ni in nodes:
                    Y[ni]=Y[ni]+alpha*dirv
                Y=_clamp_xy(Y,W,H)
                # mild tangential smoothing on moved nodes
                moved=set(nodes)
                for ni in list(moved):
                    neis=[]
                    for a,b in edges:
                        if a==ni: neis.append(b)
                        elif b==ni: neis.append(a)
                    if neis:
                        m=np.mean(Y[neis],axis=0)
                        # move only partially to keep shape
                        Y[ni]=0.85*Y[ni]+0.15*m
                # hard reproject moved outside points
                in_pt=_inside_at_xy(Y,inside)
                for ni in moved:
                    if not in_pt[ni]:
                        Y[ni]=_nearest_inside_point(Y[ni,0],Y[ni,1],idx,W,H)
                o2,b2=_outside_measure(Y,edges,inside,W,H)
                if (b2<base_bad) or (b2==base_bad and o2<base_out):
                    X=Y; accepted=True; improved=True; break
                alpha*=0.5
            if not accepted:
                # fallback local nearest for nodes in this chain
                for ni in nodes:
                    xj=int(np.clip(round(X[ni,0]),0,W-1)); yj=int(np.clip(round(X[ni,1]),0,H-1)
)
                    if not inside[yj,xj]:
                        X[ni]=_nearest_inside_point(X[ni,0],X[ni,1],idx,W,H)
        if not improved:
            # no chain improved, do one global strict pass
            X,_=_strict_project_until_inside(X,edges,inside,max_iter=8)
            o3,b3=_outside_measure(X,edges,inside,W,H)
            if o3==0 and b3==0:
                break
    return X



def _push_outside_chains_inside_rigid(P, edges, inside, max_outer_iters=40):
    """Push each outside-edge connected component inward by near-rigid translation.

    This mode avoids early per-node nearest snapping so chain topology/spacing is
    preserved as much as possible. It only optimizes outside/crossing counts.
    """
    if len(P) == 0 or len(edges) == 0:
        return P
    H, W = inside.shape
    _, idx = _nearest_inside_lookup(inside)
    X = P.copy().astype(np.float64)
    edge_adj = _build_edge_adjacency(edges)

    for _ in range(max_outer_iters):
        base_out, base_bad = _outside_measure(X, edges, inside, W, H)
        if base_out == 0 and base_bad == 0:
            break
        flags = _edge_outside_flags(X, edges, inside, W, H)
        comps = _connected_components_edge(flags, edge_adj)
        if not comps:
            break

        improved_any = False
        for cc in comps:
            nodes = _chain_nodes_from_edges(cc, edges)
            if not nodes:
                continue
            dirv = _chain_push_direction(X, cc, edges, inside, idx, W, H)
            nrm = float(np.linalg.norm(dirv))
            if nrm < 1e-9:
                continue
            dirv = dirv / nrm

            best_X = None
            best_out, best_bad = base_out, base_bad
            alpha = 2.0
            for _ls in range(10):
                Y = X.copy()
                for ni in nodes:
                    Y[ni] = Y[ni] + alpha * dirv
                Y = _clamp_xy(Y, W, H)
                o2, b2 = _outside_measure(Y, edges, inside, W, H)
                if (b2 < best_bad) or (b2 == best_bad and o2 < best_out):
                    best_X = Y
                    best_out, best_bad = o2, b2
                    break
                alpha *= 0.5

            if best_X is not None:
                X = best_X
                base_out, base_bad = best_out, best_bad
                improved_any = True

        if not improved_any:
            break

    return X

def _strict_project_until_inside(P, edges, inside, max_iter=120):
    if len(P)==0:
        return P, {'iters':0,'outside':0,'crossing':0,'converged':True}
    H,W=inside.shape
    _,idx=_nearest_inside_lookup(inside)
    X=P.copy()
    for it in range(max(1,int(max_iter))):
        outside_idx=np.where(~_inside_at_xy(X,inside))[0]
        for i in outside_idx:
            qi=_nearest_inside_point(X[i,0],X[i,1],idx,W,H)
            X[i]=_move_toward(X[i], qi, max_step=1.5)

        bad_edges=[]
        for ei,(a,b) in enumerate(edges):
            pa=X[a]; pb=X[b]
            worst=None; bestd=-1.0
            sample_count = max(33, int(np.ceil(float(np.linalg.norm(pb - pa)) * 4.0)) + 1)
            for t in np.linspace(0.0, 1.0, sample_count):
                q=(1.0-t)*pa+t*pb
                xj=int(np.clip(round(q[0]),0,W-1)); yj=int(np.clip(round(q[1]),0,H-1))
                if not inside[yj,xj]:
                    qi=_nearest_inside_point(q[0],q[1],idx,W,H)
                    d=float(np.linalg.norm(qi-q))
                    if d>bestd:
                        bestd=d; worst=(t,qi,q)
            if worst is not None:
                bad_edges.append((a,b,worst[0],worst[1],worst[2]))

        if not bad_edges and len(outside_idx)==0:
            return X, {'iters':it+1,'outside':0,'crossing':0,'converged':True}

        # strong correction on offending edges
        for a,b,t,qi,q in bad_edges:
            d=qi-q
            dn=float(np.linalg.norm(d))
            if dn > 1.8 and dn > 1e-9:
                d = d * (1.8 / dn)
            X[a]+=0.9*(1.0-t)*d
            X[b]+=0.9*t*d

        # light length regularization to avoid collapse
        for a,b in edges:
            v=X[b]-X[a]
            l=float(np.linalg.norm(v))
            if l<1e-6: continue
            # keep small minimum separation
            if l<0.8:
                u=v/l; dd=(0.8-l)
                X[a]-=0.3*dd*u
                X[b]+=0.3*dd*u

        X=_clamp_xy(X,W,H)

    out=int((~_inside_at_xy(X,inside)).sum())
    bad=_count_crossing_edges(X,edges,inside,W,H)
    return X, {'iters':max_iter,'outside':out,'crossing':bad,'converged':(out==0 and bad==0)}


def _similarity_fit_inside_mask(P, edges, inside, min_scale=0.92, max_shift=4.0, shift_step=0.5):
    P = np.asarray(P, dtype=np.float64).reshape(-1, 2)
    if len(P) == 0:
        return P.copy(), {'converged': True, 'outside': 0, 'crossing': 0, 'iters': 0, 'scale': 1.0, 'shift': [0.0, 0.0], 'reason': 'empty'}
    samples = _sample_graph_points(P, edges, step=0.25)
    center = 0.5 * (np.min(P, axis=0) + np.max(P, axis=0))
    height, width = inside.shape
    shift_values = np.arange(-float(max_shift), float(max_shift) + 0.5 * float(shift_step), float(shift_step))
    shifts = [(float(dx), float(dy)) for dy in shift_values for dx in shift_values]
    shifts.sort(key=lambda value: (value[0] * value[0] + value[1] * value[1], abs(value[1]), abs(value[0])))
    scales = np.linspace(1.0, float(min_scale), 17, dtype=np.float64)

    for scale in scales:
        sample_scaled = center[None, :] + float(scale) * (samples - center[None, :])
        for shift_x, shift_y in shifts:
            candidate = sample_scaled + np.array([shift_x, shift_y], dtype=np.float64)[None, :]
            xx = np.rint(candidate[:, 0]).astype(np.int32)
            yy = np.rint(candidate[:, 1]).astype(np.int32)
            valid = (xx >= 0) & (xx < width) & (yy >= 0) & (yy < height)
            if not np.all(valid) or not np.all(inside[yy, xx]):
                continue
            Q = center[None, :] + float(scale) * (P - center[None, :])
            Q += np.array([shift_x, shift_y], dtype=np.float64)[None, :]
            return Q, {
                'converged': True,
                'outside': 0,
                'crossing': 0,
                'iters': 0,
                'scale': float(scale),
                'shift': [float(shift_x), float(shift_y)],
                'reason': 'similarity_fit',
            }

    Q, fallback = _strict_project_until_inside(P, edges, inside, max_iter=200)
    return Q, {
        **fallback,
        'scale': 1.0,
        'shift': [0.0, 0.0],
        'reason': 'strict_projection_fallback',
    }


def _project_edges_polyline_inside(P, edges, inside, step=1.5):
    H,W=inside.shape
    _,idx=_nearest_inside_lookup(inside)
    pts=[]; eds=[]
    for a,b in edges:
        pa=P[a]; pb=P[b]
        L=float(np.linalg.norm(pb-pa))
        n=max(1,int(np.ceil(L/max(1e-6,step))))
        base=len(pts)
        prev=None
        for i in range(n+1):
            t=i/float(n)
            q=(1-t)*pa+t*pb
            xj=int(np.clip(round(q[0]),0,W-1)); yj=int(np.clip(round(q[1]),0,H-1))
            if not inside[yj,xj]:
                q=_nearest_inside_point(q[0],q[1],idx,W,H)
            pts.append(q)
            if prev is not None:
                eds.append((prev, base+i))
            prev=base+i
    if not pts:
        return P, edges
    return np.asarray(pts,float), eds


def _principal_axis(P):
    P = np.asarray(P, dtype=np.float64).reshape(-1, 2)
    if len(P) < 2:
        return None, None
    c = np.mean(P, axis=0)
    X = P - c[None, :]
    C = X.T @ X
    try:
        w, v = np.linalg.eigh(C)
        d = v[:, int(np.argmax(w))]
    except Exception:
        return c, None
    n = float(np.linalg.norm(d))
    if n < 1e-9:
        return c, None
    return c, (d / n)


def _endpoints_axis(P, edges):
    P = np.asarray(P, dtype=np.float64).reshape(-1, 2)
    if len(P) < 2:
        return None
    E = [(int(a), int(b)) for a, b in edges if 0 <= int(a) < len(P) and 0 <= int(b) < len(P) and int(a) != int(b)]
    if len(E) > 0:
        ep, _ = _endpoints_from_edges(len(P), E)
        if len(ep) >= 2:
            pts = P[np.asarray(ep, dtype=np.int32)]
            a, b = _farthest_pair(pts)
            p0 = pts[int(a)]
            p1 = pts[int(b)]
            v = p1 - p0
            nv = float(np.linalg.norm(v))
            if nv > 1e-9:
                return p0, p1, v / nv
    c, d = _principal_axis(P)
    if c is None or d is None:
        return None
    t = (P - c[None, :]) @ d
    p0 = c + float(np.min(t)) * d
    p1 = c + float(np.max(t)) * d
    return p0, p1, d


def _rotate_vec(v, ang):
    c = float(np.cos(ang))
    s = float(np.sin(ang))
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]], dtype=np.float64)


def _fit_il_line_from_region(region_labels, inside_mask, region_idx, ref_P, ref_edges, max_angle_deg=30.0):
    ref_P = np.asarray(ref_P, dtype=np.float64).reshape(-1, 2)
    if len(ref_P) == 0:
        return None, {'ok': False, 'reason': 'empty_ref'}
    mk = (np.asarray(region_labels) == int(region_idx)) & np.asarray(inside_mask, dtype=bool)
    ys, xs = np.where(mk)
    if len(xs) < 8:
        return None, {'ok': False, 'reason': 'region_too_small', 'pixels': int(len(xs))}

    pts = np.stack([xs.astype(np.float64), ys.astype(np.float64)], axis=1)
    c_reg, d_reg = _principal_axis(pts)
    if c_reg is None or d_reg is None:
        return None, {'ok': False, 'reason': 'region_axis_fail'}

    ax = _endpoints_axis(ref_P, ref_edges)
    if ax is None:
        return None, {'ok': False, 'reason': 'ref_axis_fail'}
    _r0, _r1, d_ref = ax

    if float(np.dot(d_ref, d_reg)) < 0.0:
        d_reg = -d_reg

    cs = float(np.clip(np.dot(d_ref, d_reg), -1.0, 1.0))
    ang = float(np.arccos(cs))
    crossz = float(d_ref[0] * d_reg[1] - d_ref[1] * d_reg[0])
    sign = 1.0 if crossz >= 0.0 else -1.0
    lim = float(np.deg2rad(max(0.0, max_angle_deg)))
    if ang > lim:
        d_use = _rotate_vec(d_ref, sign * lim)
        d_use = d_use / max(1e-9, float(np.linalg.norm(d_use)))
        used_angle_deg = float(max_angle_deg)
        clamped = True
    else:
        d_use = d_reg
        used_angle_deg = float(np.degrees(ang))
        clamped = False

    t_reg = (pts - c_reg[None, :]) @ d_use
    lo = float(np.percentile(t_reg, 2.0))
    hi = float(np.percentile(t_reg, 98.0))
    L = max(6.0, hi - lo)
    p0 = c_reg - 0.5 * L * d_use
    p1 = c_reg + 0.5 * L * d_use

    comp = mk
    _, idx = ndi.distance_transform_edt(~comp, return_indices=True)
    Hm, Wm = comp.shape
    def _snap(q):
        xj = int(np.clip(round(float(q[0])), 0, Wm - 1))
        yj = int(np.clip(round(float(q[1])), 0, Hm - 1))
        ny = int(idx[0, yj, xj]); nx = int(idx[1, yj, xj])
        return np.array([float(nx), float(ny)], dtype=np.float64)
    p0 = _snap(p0)
    p1 = _snap(p1)

    v = p1 - p0
    nv = float(np.linalg.norm(v))
    if nv < 1e-6:
        return None, {'ok': False, 'reason': 'degenerate_line'}
    u = v / nv

    tref = ref_P @ d_ref
    t0 = float(np.min(tref)); t1 = float(np.max(tref))
    den = max(1e-9, t1 - t0)
    s = np.clip((tref - t0) / den, 0.0, 1.0)
    P_new = p0[None, :] + s[:, None] * (p1 - p0)[None, :]

    return P_new, {
        'ok': True,
        'pixels': int(len(xs)),
        'angle_to_ref_deg': float(used_angle_deg),
        'angle_clamped': bool(clamped),
        'line_length_px': float(np.linalg.norm(p1 - p0)),
    }




def _largest_component_nodes(n, edges):
    n = int(n)
    if n <= 0:
        return np.zeros((0,), dtype=np.int32)
    adj = [[] for _ in range(n)]
    for a, b in edges:
        a = int(a); b = int(b)
        if 0 <= a < n and 0 <= b < n and a != b:
            adj[a].append(b)
            adj[b].append(a)
    vis = np.zeros((n,), dtype=bool)
    best = []
    for i in range(n):
        if vis[i]:
            continue
        st = [i]
        vis[i] = True
        cc = [i]
        while st:
            u = st.pop()
            for v in adj[u]:
                if not vis[v]:
                    vis[v] = True
                    st.append(v)
                    cc.append(v)
        if len(cc) > len(best):
            best = cc
    return np.asarray(sorted(best), dtype=np.int32)


def _fit_i_virtual_from_region(region_labels, inside_mask, region_idx, line_ref_P, line_ref_edges, virt_ref_P, virt_ref_edges, virt_ref_strokes=None, max_angle_deg=30.0, keep_ref_direction=False):
    """Place i as a single line first, then re-sample virtual i skeleton by original ratio."""
    P_line = np.asarray(line_ref_P, dtype=np.float64).reshape(-1, 2)
    E_line = [(int(a), int(b)) for a, b in line_ref_edges if 0 <= int(a) < len(P_line) and 0 <= int(b) < len(P_line) and int(a) != int(b)]
    P_virt = np.asarray(virt_ref_P, dtype=np.float64).reshape(-1, 2)
    E_virt = [(int(a), int(b)) for a, b in virt_ref_edges if 0 <= int(a) < len(P_virt) and 0 <= int(b) < len(P_virt) and int(a) != int(b)]

    if len(P_virt) == 0:
        return None, {'ok': False, 'reason': 'empty_virtual_ref'}

    # For i: prefer stroke segmentation (virtual head stroke is typically the one touching index 0);
    # then place stem as a single l-like line.
    P_stem = None
    E_stem = None
    if virt_ref_strokes is not None:
        st = np.asarray(virt_ref_strokes, dtype=np.int32).reshape(-1, 2)
        cand = []
        for a, b in st:
            a = int(a); b = int(b)
            if 0 <= a < len(P_virt) and 0 <= b <= len(P_virt) and b > a:
                cand.append((a, b))
        if len(cand) >= 1:
            # stem stroke: prefer non-zero-start longest stroke; fallback longest stroke.
            non_zero = [ab for ab in cand if ab[0] != 0]
            pool = non_zero if len(non_zero) > 0 else cand
            sa, sb = max(pool, key=lambda ab: (ab[1] - ab[0]))
            P_stem = P_virt[sa:sb].copy()
            E_stem = [(i, i + 1) for i in range(max(0, len(P_stem) - 1))]

    if P_stem is None or len(P_stem) < 2:
        stem_nodes = _largest_component_nodes(len(P_line), E_line if len(E_line) > 0 else E_virt)
        if len(stem_nodes) >= 2:
            inv = {int(o): i for i, o in enumerate(stem_nodes.tolist())}
            P_stem = P_line[stem_nodes]
            E_stem = [(inv[int(a)], inv[int(b)]) for a, b in (E_line if len(E_line) > 0 else E_virt) if int(a) in inv and int(b) in inv and int(a) != int(b)]
        else:
            P_stem = P_line if len(P_line) > 0 else P_virt
            E_stem = E_line if len(E_line) > 0 else E_virt

    ang_lim = 0.0 if bool(keep_ref_direction) else float(max_angle_deg)
    P_stem_new, fit = _fit_il_line_from_region(region_labels, inside_mask, region_idx, P_stem, E_stem, max_angle_deg=ang_lim)
    if P_stem_new is None or len(P_stem_new) == 0:
        return None, fit

    # target line endpoints from fitted stem
    mn = np.argmin(P_stem_new[:, 1]); mx = np.argmax(P_stem_new[:, 1])
    p0 = P_stem_new[int(mn)].astype(np.float64)
    p1 = P_stem_new[int(mx)].astype(np.float64)
    v = p1 - p0
    nv = float(np.linalg.norm(v))
    if nv < 1e-6:
        return None, {'ok': False, 'reason': 'degenerate_fitted_line'}

    # source axis from stem reference, then map FULL virtual-i points by projected ratio.
    ax = _endpoints_axis(P_stem, E_stem)
    if ax is None:
        ax = _endpoints_axis(P_virt, E_virt)
    if ax is None:
        return None, {'ok': False, 'reason': 'virtual_ref_axis_fail'}
    _a0, _a1, d_ref = ax

    t_all = P_virt @ d_ref
    t0 = float(np.min(t_all)); t1 = float(np.max(t_all))
    den = max(1e-9, t1 - t0)
    s = np.clip((t_all - t0) / den, 0.0, 1.0)
    P_new = p0[None, :] + s[:, None] * (p1 - p0)[None, :]

    info = dict(fit)
    info['virtual_rebuild'] = True
    info['virtual_ref_points'] = int(len(P_virt))
    info['line_ref_points'] = int(len(P_stem))
    return P_new, info


def _resample_i_virtual_on_line(P_line, virt_ref_P, virt_ref_edges):
    P_line = np.asarray(P_line, dtype=np.float64).reshape(-1, 2)
    V = np.asarray(virt_ref_P, dtype=np.float64).reshape(-1, 2)
    E = [(int(a), int(b)) for a, b in virt_ref_edges if 0 <= int(a) < len(V) and 0 <= int(b) < len(V) and int(a) != int(b)]
    if len(P_line) < 2 or len(V) == 0:
        return None
    ax_line = _endpoints_axis(P_line, [(i, i+1) for i in range(len(P_line)-1)])
    ax_ref = _endpoints_axis(V, E if len(E) > 0 else [(i, i+1) for i in range(max(0, len(V)-1))])
    if ax_line is None or ax_ref is None:
        return None
    p0, p1, _ = ax_line
    _r0, _r1, dref = ax_ref
    t = V @ dref
    t0 = float(np.min(t)); t1 = float(np.max(t)); den = max(1e-9, t1 - t0)
    s = np.clip((t - t0) / den, 0.0, 1.0)
    return p0[None, :] + s[:, None] * (p1 - p0)[None, :]






def _resample_i_from_reference_spacing(P_cur, E_cur, P_ref, E_ref, return_debug=False):
    """Rebuild i by mapping reference arc-length profile onto current 6h stem polyline.

    Curve-to-curve resampling (not axis projection): both source and target use
    stem graph paths + cumulative arc length parameterization.
    """
    import heapq

    P_cur = np.asarray(P_cur, dtype=np.float64).reshape(-1, 2)
    P_ref = np.asarray(P_ref, dtype=np.float64).reshape(-1, 2)
    E_cur = [(int(a), int(b)) for a, b in E_cur if 0 <= int(a) < len(P_cur) and 0 <= int(b) < len(P_cur) and int(a) != int(b)]
    E_ref = [(int(a), int(b)) for a, b in E_ref if 0 <= int(a) < len(P_ref) and 0 <= int(b) < len(P_ref) and int(a) != int(b)]
    if len(P_cur) < 2 or len(P_ref) < 2:
        return (None, {'ok': False, 'reason': 'too_few_points'}) if return_debug else None

    def _dijkstra_path(P, E, keep_nodes):
        keep = set(int(x) for x in keep_nodes)
        adj = {u: [] for u in keep}
        for a, b in E:
            if a in keep and b in keep:
                w = float(np.linalg.norm(P[a] - P[b]))
                adj[a].append((b, w))
                adj[b].append((a, w))
        if not adj:
            return []
        # endpoints preference
        deg1 = [u for u in adj if len(adj[u]) == 1]
        nodes = list(adj.keys())
        src = int(deg1[0]) if deg1 else int(nodes[0])

        def _dij(s):
            dist = {u: float('inf') for u in adj}
            prev = {u: None for u in adj}
            dist[s] = 0.0
            h = [(0.0, s)]
            while h:
                d, u = heapq.heappop(h)
                if d != dist[u]:
                    continue
                for v, w in adj[u]:
                    nd = d + w
                    if nd < dist[v]:
                        dist[v] = nd
                        prev[v] = u
                        heapq.heappush(h, (nd, v))
            far = max(dist.keys(), key=lambda x: dist[x])
            return far, dist, prev

        a, _, _ = _dij(src)
        b, dist_a, prev_a = _dij(a)

        path = []
        cur = b
        while cur is not None:
            path.append(cur)
            cur = prev_a[cur]
        path = list(reversed(path))
        return path

    stem_cur = _largest_component_nodes(len(P_cur), E_cur if len(E_cur) > 0 else E_ref)
    stem_ref = _largest_component_nodes(len(P_ref), E_ref if len(E_ref) > 0 else E_cur)
    if len(stem_cur) < 2:
        stem_cur = np.arange(len(P_cur), dtype=np.int32)
    if len(stem_ref) < 2:
        stem_ref = np.arange(len(P_ref), dtype=np.int32)

    path_cur = _dijkstra_path(P_cur, E_cur if len(E_cur) > 0 else [(i, i+1) for i in range(len(P_cur)-1)], stem_cur)
    path_ref = _dijkstra_path(P_ref, E_ref if len(E_ref) > 0 else [(i, i+1) for i in range(len(P_ref)-1)], stem_ref)
    if len(path_cur) < 2 or len(path_ref) < 2:
        return (None, {'ok': False, 'reason': 'stem_path_fail'}) if return_debug else None

    poly_cur = P_cur[np.asarray(path_cur, dtype=np.int32)]
    seg_cur = np.linalg.norm(poly_cur[1:] - poly_cur[:-1], axis=1)
    cum_cur = np.concatenate([[0.0], np.cumsum(seg_cur)])
    L_cur = float(cum_cur[-1])
    if L_cur < 1e-9:
        return (None, {'ok': False, 'reason': 'zero_cur_length'}) if return_debug else None

    poly_ref = P_ref[np.asarray(path_ref, dtype=np.int32)]
    seg_ref = np.linalg.norm(poly_ref[1:] - poly_ref[:-1], axis=1)
    cum_ref = np.concatenate([[0.0], np.cumsum(seg_ref)])
    L_ref = float(cum_ref[-1])
    if L_ref < 1e-9:
        return (None, {'ok': False, 'reason': 'zero_ref_length'}) if return_debug else None

    # reference s-profile: project each reference point to nearest point on reference stem polyline
    def _point_s_on_polyline(q, poly, seg, cum, L):
        best_d2 = None
        best_t = 0.0
        q = np.asarray(q, dtype=np.float64)
        for i in range(len(seg)):
            a = poly[i]; b = poly[i+1]
            v = b - a
            vv = float(np.dot(v, v))
            if vv < 1e-12:
                t = 0.0
                p = a
            else:
                t = float(np.clip(np.dot(q - a, v) / vv, 0.0, 1.0))
                p = a + t * v
            d2 = float(np.sum((q - p) ** 2))
            if best_d2 is None or d2 < best_d2:
                best_d2 = d2
                best_t = (cum[i] + t * seg[i]) / max(L, 1e-9)
        return float(np.clip(best_t, 0.0, 1.0))

    s_all = np.array([_point_s_on_polyline(q, poly_ref, seg_ref, cum_ref, L_ref) for q in P_ref], dtype=np.float64)

    def _sample_on_polyline(svals, poly, seg, cum, L):
        tvals = np.clip(np.asarray(svals, dtype=np.float64), 0.0, 1.0) * L
        out = np.zeros((len(tvals), 2), dtype=np.float64)
        for i, tv in enumerate(tvals):
            j = int(np.searchsorted(cum, tv, side='right') - 1)
            j = max(0, min(j, len(seg)-1))
            lj = float(seg[j])
            if lj < 1e-12:
                out[i] = poly[j]
            else:
                u = float((tv - cum[j]) / lj)
                out[i] = (1.0 - u) * poly[j] + u * poly[j+1]
        return out

    P_new = _sample_on_polyline(s_all, poly_cur, seg_cur, cum_cur, L_cur)

    dbg = {
        'ok': True,
        'method': 'curve_to_curve_arclen',
        'stem_cur_points': int(len(stem_cur)),
        'stem_ref_points': int(len(stem_ref)),
        'stem_path_nodes': int(len(path_cur)),
        'stem_path_length': float(L_cur),
        'ref_path_nodes': int(len(path_ref)),
        'ref_path_length': float(L_ref),
        'ref_s_min': float(np.min(s_all)) if len(s_all) > 0 else 0.0,
        'ref_s_max': float(np.max(s_all)) if len(s_all) > 0 else 0.0,
        'orientation_flipped': False,
    }
    return (P_new, dbg) if return_debug else P_new


def _load_tail_detect_payload(payload_path):
    if not payload_path:
        return {}
    p = Path(payload_path)
    if (not p.exists()) or (not p.is_file()):
        return {}
    try:
        obj = json.loads(p.read_text(encoding='utf-8'))
    except Exception:
        return {}
    out = {}
    for rec in obj.get('letters', []):
        try:
            idx = int(rec.get('edge_idx', -1))
        except Exception:
            continue
        if idx < 0:
            continue
        ces = []
        for e in rec.get('cut_edges', []):
            if isinstance(e, (list, tuple)) and len(e) == 2:
                a = int(e[0]); b = int(e[1])
                if a == b:
                    continue
                ces.append((a, b) if a < b else (b, a))
        out[idx] = {
            'single_chain_candidate': bool(rec.get('single_chain_candidate', False)),
            'cut_edges': sorted(set(ces)),
            'tail_node_ids': [int(v) for v in rec.get('tail_node_ids', []) if isinstance(v, (int,float))],
            'source': str(payload_path),
        }
    return out


def _apply_tail_cut_edges_for_fit(P, edges, cut_edges, tail_node_ids=None):
    """Hide tail subgraph for fitting and keep exact restore blob in original coordinates."""
    X = np.asarray(P, dtype=np.float64).reshape(-1, 2)
    n = int(len(X))
    E0 = [(int(a), int(b)) for a, b in edges if 0 <= int(a) < n and 0 <= int(b) < n and int(a) != int(b)]
    tail_node_ids = [int(v) for v in (tail_node_ids or []) if 0 <= int(v) < n]
    if n == 0 or len(E0) == 0 or (len(cut_edges) == 0 and len(tail_node_ids) == 0):
        return X.copy(), E0, {'applied': False, 'removed_edges': 0, 'removed_nodes': 0, 'restore': {'components': []}}

    tail_set = set(tail_node_ids)
    if len(tail_set) == 0:
        rem = set((int(a), int(b)) if int(a) < int(b) else (int(b), int(a)) for a, b in cut_edges)
        # fallback: derive tail side as non-largest component after cut
        E1 = []
        for a, b in E0:
            ek = (a,b) if a<b else (b,a)
            if ek in rem: continue
            E1.append((a,b))
        adj=[[] for _ in range(n)]
        for a,b in E1:
            adj[a].append(b); adj[b].append(a)
        vis=np.zeros((n,),dtype=bool); comps=[]
        for i in range(n):
            if vis[i] or len(adj[i])==0: continue
            st=[i]; vis[i]=True; cc=[]
            while st:
                u=st.pop(); cc.append(u)
                for v in adj[u]:
                    if not vis[v]: vis[v]=True; st.append(v)
            comps.append(cc)
        if len(comps)>=2:
            keep=set(max(comps,key=len))
            tail_set=set([i for i in range(n) if i not in keep and len(adj[i])>0])

    if len(tail_set)==0:
        return X.copy(), E0, {'applied': False, 'removed_edges': 0, 'removed_nodes': 0, 'restore': {'components': []}}

    keep_nodes=[i for i in range(n) if i not in tail_set]
    keep_set=set(keep_nodes)
    if len(keep_nodes)<2:
        return X.copy(), E0, {'applied': False, 'removed_edges': 0, 'removed_nodes': 0, 'restore': {'components': []}}

    old2new=-np.ones((n,),dtype=np.int32)
    old2new[np.asarray(keep_nodes,dtype=np.int32)] = np.arange(len(keep_nodes),dtype=np.int32)
    P2=X[np.asarray(keep_nodes,dtype=np.int32)].copy()
    E2=[]
    for a,b in E0:
        if a in keep_set and b in keep_set:
            na=int(old2new[a]); nb=int(old2new[b])
            if na!=nb: E2.append((na,nb))

    # build tail components in old index space
    t_adj={u:[] for u in tail_set}
    for a,b in E0:
        if a in tail_set and b in tail_set:
            t_adj[a].append(b); t_adj[b].append(a)
    vis=set(); comps=[]
    for u0 in list(tail_set):
        if u0 in vis: continue
        st=[u0]; vis.add(u0); cc=[]
        while st:
            u=st.pop(); cc.append(u)
            for v in t_adj.get(u,[]):
                if v not in vis: vis.add(v); st.append(v)
        comps.append(cc)

    restore_components=[]
    for cc in comps:
        cset=set(cc)
        old2loc={old:i for i,old in enumerate(cc)}
        pts=X[np.asarray(cc,dtype=np.int32)].copy()
        edges_loc=[]
        for a,b in E0:
            if a in cset and b in cset:
                la=int(old2loc[a]); lb=int(old2loc[b])
                if la!=lb: edges_loc.append((la,lb))
        bridges=[]
        for a,b in E0:
            if a in keep_set and b in cset:
                bridges.append((int(a), int(old2loc[b])))
            elif b in keep_set and a in cset:
                bridges.append((int(b), int(old2loc[a])))
        restore_components.append({'points': pts, 'edges': edges_loc, 'bridges': bridges})

    return P2, E2, {
        'applied': True,
        'removed_edges': int(max(0, len(E0)-len(E2))),
        'removed_nodes': int(len(tail_set)),
        'restore': {'components': restore_components},
    }


def _reattach_tail_restore_to_mapped(P, edges, restore_blob, return_debug=False):
    """Restore cut tail components at original coordinates and reconnect to nearest endpoints."""
    X = np.asarray(P, dtype=np.float64).reshape(-1, 2).copy()
    E = [(int(a), int(b)) for a, b in edges if int(a) != int(b)]
    comps = (restore_blob or {}).get('components', []) if isinstance(restore_blob, dict) else []

    dbg = {'restored_points': [], 'bridge_edges': []}
    if len(comps) == 0:
        return (X, E, dbg) if return_debug else (X, E)

    for comp in comps:
        pts = np.asarray(comp.get('points', np.zeros((0, 2))), dtype=np.float64).reshape(-1, 2)
        ce = [(int(a), int(b)) for a, b in comp.get('edges', []) if int(a) != int(b)]
        bridges = [(int(a), int(b)) for a, b in comp.get('bridges', [])]
        if len(pts) == 0:
            continue

        # choose tail-side anchor local node from stored bridges (fallback to nearest tail endpoint)
        if len(bridges) > 0:
            anchor_local = int(bridges[0][1])
        else:
            deg_tail = np.zeros((len(pts),), dtype=np.int32)
            for a, b in ce:
                if 0 <= a < len(pts) and 0 <= b < len(pts):
                    deg_tail[a] += 1; deg_tail[b] += 1
            tail_end = np.where(deg_tail <= 1)[0]
            anchor_local = int(tail_end[0]) if len(tail_end) > 0 else 0
        anchor_local = max(0, min(anchor_local, len(pts) - 1))
        anchor_xy = pts[anchor_local]

        # compute endpoints on current keep graph (before adding this tail)
        deg_keep = np.zeros((len(X),), dtype=np.int32)
        for a, b in E:
            if 0 <= a < len(X) and 0 <= b < len(X):
                deg_keep[a] += 1; deg_keep[b] += 1
        keep_end = np.where(deg_keep <= 1)[0]
        if len(keep_end) == 0:
            keep_end = np.arange(len(X), dtype=np.int32)

        # connect to nearest *legal* keep endpoint.
        # Legal: bridge segment must not cross existing keep skeleton edges (except edges incident to endpoint).
        ke = np.asarray(keep_end, dtype=np.int32)
        d2 = np.sum((X[ke] - anchor_xy[None, :]) ** 2, axis=1)
        ord_idx = np.argsort(d2)

        keep_anchor = None
        for oi in ord_idx.tolist():
            cand = int(ke[int(oi)])
            a = X[cand]
            b = anchor_xy
            ok = True
            for u, v in E:
                if cand == int(u) or cand == int(v):
                    continue
                if not (0 <= int(u) < len(X) and 0 <= int(v) < len(X)):
                    continue
                c = X[int(u)]
                d = X[int(v)]
                if _seg_cross(a, b, c, d):
                    ok = False
                    break
            if ok:
                keep_anchor = cand
                break

        # If all endpoints would require crossing through own skeleton, drop this tail component.
        if keep_anchor is None:
            continue

        base = len(X)
        X = np.vstack([X, pts])
        for a, b in ce:
            E.append((base + int(a), base + int(b)))
            dbg['restored_points'].append(base + int(a))
            dbg['restored_points'].append(base + int(b))

        E.append((keep_anchor, base + anchor_local))
        dbg['bridge_edges'].append((keep_anchor, base + anchor_local))
        dbg['restored_points'].append(base + anchor_local)

    # dedup edges
    uniq = {}
    for a, b in E:
        if a == b:
            continue
        u, v = (a, b) if a < b else (b, a)
        uniq[(u, v)] = (u, v)
    E2 = [uniq[k] for k in sorted(uniq.keys())]

    dbg['restored_points'] = sorted(set(int(v) for v in dbg['restored_points']))
    return (X, E2, dbg) if return_debug else (X, E2)


def _trim_outside_leaf_chains(P, edges, inside):
    """Trim only mask-outside leaf chains (endpoint-side) before stage-2 projection.

    This removes outside dangling single-chain tails while keeping branch/cycle core.
    """
    X = np.asarray(P, dtype=np.float64).reshape(-1, 2)
    n = int(len(X))
    E0 = [(int(a), int(b)) for a, b in edges if 0 <= int(a) < n and 0 <= int(b) < n and int(a) != int(b)]
    if n == 0 or len(E0) == 0:
        return X.copy(), E0, {'enabled': True, 'trimmed': False, 'removed_nodes': 0, 'removed_edges': 0}

    inside_node = _inside_at_xy(X, inside)
    active = np.ones((n,), dtype=bool)
    E = E0
    removed_nodes = 0

    while True:
        deg = np.zeros((n,), dtype=np.int32)
        for a, b in E:
            if active[a] and active[b]:
                deg[a] += 1
                deg[b] += 1
        rem = np.where(active & (~inside_node) & (deg <= 1))[0]
        if rem.size == 0:
            break
        active[rem] = False
        removed_nodes += int(rem.size)

    E2 = [(a, b) for a, b in E if active[a] and active[b]]
    deg2 = np.zeros((n,), dtype=np.int32)
    for a, b in E2:
        deg2[a] += 1
        deg2[b] += 1

    keep = np.where(active & ((deg2 > 0) | inside_node))[0]
    if keep.size == 0:
        return X.copy(), E0, {'enabled': True, 'trimmed': False, 'removed_nodes': 0, 'removed_edges': 0}
    if keep.size == n and len(E2) == len(E0):
        return X.copy(), E0, {'enabled': True, 'trimmed': False, 'removed_nodes': 0, 'removed_edges': 0}

    old2new = -np.ones((n,), dtype=np.int32)
    old2new[keep] = np.arange(len(keep), dtype=np.int32)
    P2 = X[keep].copy()
    E3 = []
    for a, b in E2:
        na = int(old2new[a]); nb = int(old2new[b])
        if na >= 0 and nb >= 0 and na != nb:
            E3.append((na, nb))

    return P2, E3, {
        'enabled': True,
        'trimmed': True,
        'removed_nodes': int(n - len(keep)),
        'removed_edges': int(max(0, len(E0) - len(E3))),
    }



def _drop_outside_single_chain_no_head(P, edges, inside, outline_mask=None, outline_thr=0.7):
    """Trim outside leaf chains when they enter mask before reaching any branch node."""
    X = np.asarray(P, dtype=np.float64).reshape(-1, 2)
    n = int(len(X))
    E0 = [(int(a), int(b)) for a, b in edges if 0 <= int(a) < n and 0 <= int(b) < n and int(a) != int(b)]
    dbg = {
        'enabled': True,
        'applied': False,
        'removed_nodes': 0,
        'removed_edges': 0,
        'removed_components': [],
        'leaf_evaluations': [],
        'reason': '',
    }
    if n == 0 or len(E0) == 0:
        dbg['reason'] = 'empty_graph'
        return X.copy(), E0, dbg

    inside_node = _inside_at_xy(X, inside)
    deg_all = np.zeros((n,), dtype=np.int32)
    nbrs = {i: [] for i in range(n)}
    for a, b in E0:
        deg_all[a] += 1
        deg_all[b] += 1
        nbrs[a].append(int(b))
        nbrs[b].append(int(a))

    leaves = [int(i) for i in range(n) if int(deg_all[i]) == 1]
    dbg['leaf_count'] = int(len(leaves))
    if len(leaves) == 0:
        dbg['reason'] = 'no_leaf_nodes'
        return X.copy(), E0, dbg

    drop_nodes = set()
    seen_leaf_paths = set()
    for leaf in leaves:
        rec = {
            'leaf_node_id': int(leaf),
            'leaf_xy': [float(X[leaf, 0]), float(X[leaf, 1])],
            'leaf_is_inside_mask': bool(inside_node[leaf]),
            'leaf_degree': int(deg_all[leaf]),
            'decision': 'skip',
            'reason': '',
            'stop_node_id': int(leaf),
            'stop_node_degree': int(deg_all[leaf]),
            'stop_node_is_inside_mask': bool(inside_node[leaf]),
            'traversed_node_ids': [int(leaf)],
            'traversed_node_is_inside_mask': [bool(inside_node[leaf])],
            'removed_node_ids': [],
        }
        if bool(inside_node[leaf]):
            rec['reason'] = 'leaf_inside_mask'
            dbg['leaf_evaluations'].append(rec)
            continue
        if leaf in seen_leaf_paths:
            rec['reason'] = 'leaf_already_covered_by_previous_path'
            dbg['leaf_evaluations'].append(rec)
            continue
        path = [int(leaf)]
        seen_leaf_paths.add(int(leaf))
        prev = -1
        cur = int(leaf)
        stop_reason = 'dead_end'
        stop_node = int(leaf)
        trim_nodes = []

        while True:
            nxts = [int(v) for v in nbrs.get(cur, []) if int(v) != int(prev)]
            if len(nxts) == 0:
                stop_reason = 'dead_end'
                stop_node = int(cur)
                break
            if len(nxts) > 1:
                stop_reason = 'multiple_forward_neighbors_before_head'
                stop_node = int(cur)
                break
            nxt = int(nxts[0])
            prev, cur = cur, nxt
            path.append(int(cur))
            seen_leaf_paths.add(int(cur))

            if bool(inside_node[cur]):
                stop_reason = 'entered_mask_first'
                stop_node = int(cur)
                trim_nodes = [int(v) for v in path[:-1] if not bool(inside_node[int(v)])]
                break
            if int(deg_all[cur]) >= 3:
                stop_reason = 'hit_head_first'
                stop_node = int(cur)
                break
            if int(deg_all[cur]) <= 1:
                stop_reason = 'hit_other_leaf'
                stop_node = int(cur)
                break

        rec['stop_node_id'] = int(stop_node)
        rec['stop_node_degree'] = int(deg_all[stop_node])
        rec['stop_node_is_inside_mask'] = bool(inside_node[stop_node])
        rec['traversed_node_ids'] = [int(v) for v in path]
        rec['traversed_node_is_inside_mask'] = [bool(inside_node[int(v)]) for v in path]
        rec['removed_node_ids'] = [int(v) for v in trim_nodes]
        if len(trim_nodes) > 0:
            rec['decision'] = 'trim'
            rec['reason'] = str(stop_reason)
            drop_nodes.update(trim_nodes)
            dbg['removed_components'].append({
                'leaf_node_id': int(leaf),
                'stop_node_id': int(stop_node),
                'stop_reason': str(stop_reason),
                'traversed_node_ids': [int(v) for v in path],
                'removed_node_ids': [int(v) for v in trim_nodes],
            })
        else:
            rec['reason'] = str(stop_reason)
        dbg['leaf_evaluations'].append(rec)

    if not drop_nodes:
        dbg['reason'] = 'no_leaf_chain_entered_mask_before_head'
        return X.copy(), E0, dbg

    active = np.ones((n,), dtype=bool)
    active[np.asarray(sorted(drop_nodes), dtype=np.int32)] = False
    E2 = [(a, b) for a, b in E0 if active[a] and active[b]]
    deg2 = np.zeros((n,), dtype=np.int32)
    for a, b in E2:
        deg2[a] += 1
        deg2[b] += 1
    keep = np.where(active & ((deg2 > 0) | inside_node))[0]
    if keep.size == 0:
        dbg['reason'] = 'would_remove_entire_graph'
        return X.copy(), E0, dbg
    if keep.size == n and len(E2) == len(E0):
        dbg['reason'] = 'no_effect'
        return X.copy(), E0, dbg

    old2new = -np.ones((n,), dtype=np.int32)
    old2new[keep] = np.arange(len(keep), dtype=np.int32)
    P2 = X[keep].copy()
    E3 = []
    for a, b in E2:
        na = int(old2new[a]); nb = int(old2new[b])
        if na >= 0 and nb >= 0 and na != nb:
            E3.append((na, nb))

    dbg['applied'] = True
    dbg['removed_nodes'] = int(n - len(keep))
    dbg['removed_edges'] = int(max(0, len(E0) - len(E3)))
    return P2, E3, dbg



def _poly_mask(poly, W, H):
    if poly is None or len(poly) < 3:
        return np.zeros((H, W), dtype=bool)
    im = Image.new('L', (W, H), 0)
    dr = ImageDraw.Draw(im)
    dr.polygon([(float(x), float(y)) for x, y in poly], fill=255)
    return np.asarray(im, dtype=np.uint8) > 0




def _remove_enclosed_region_islands(labels, mask_fg, max_iter=64, mapped_items=None, line_w=2):
    labels = labels.copy()
    H, W = labels.shape
    mask_fg = np.asarray(mask_fg, dtype=bool)
    line_w = max(1, int(line_w))

    # Optional per-label skeleton anchors: if an enclosed component still carries its
    # own skeleton support, keep it and do not relabel as island.
    own_skel_masks = None
    if mapped_items is not None:
        own_skel_masks = {}
        for k, it in enumerate(mapped_items):
            P = np.asarray(
                it.get('mapped_6i', it.get('mapped_6h', it.get('mapped_projected', it.get('mapped', np.zeros((0, 2)))))),
                dtype=np.float64,
            ).reshape(-1, 2)
            E = it.get('edges_projected', it.get('edges', []))
            if len(P) <= 0:
                own_skel_masks[k] = np.zeros((H, W), dtype=bool)
                continue
            own_skel_masks[k] = _make_stroke_mask(P, E, W, H, line_w=line_w)

    # mask boundary pixels: foreground pixels adjacent to background are mask boundary.
    # Components touching this boundary are not enclosed islands.
    nbr8 = ndi.generate_binary_structure(2, 2)
    boundary = mask_fg & ndi.binary_dilation(~mask_fg, structure=nbr8)


    for _ in range(max_iter):
        changed = False
        fg_labels = labels[mask_fg]
        if fg_labels.size == 0:
            break
        uniq = np.unique(fg_labels)

        for lb in uniq:
            comp = (labels == int(lb)) & mask_fg
            if not np.any(comp):
                continue
            cc, ncc = ndi.label(comp, structure=nbr8)
            for cid in range(1, ncc + 1):
                cm = (cc == cid)
                if not np.any(cm):
                    continue
                # touching mask boundary => not enclosed island
                if np.any(cm & boundary):
                    continue

                # Skeleton-anchor guard: keep component if it contains its own skeleton.
                if own_skel_masks is not None:
                    sk_self = own_skel_masks.get(int(lb), None)
                    if sk_self is not None and np.any(cm & sk_self):
                        continue

                # choose surrounding owner by most shared boundary contacts
                dil = ndi.binary_dilation(cm, structure=nbr8)
                ring = dil & mask_fg & (~cm)
                neigh = labels[ring]
                if neigh.size == 0:
                    continue
                vals, cnts = np.unique(neigh, return_counts=True)
                keep = vals >= 0
                if not np.any(keep):
                    continue
                vals = vals[keep]
                cnts = cnts[keep]
                owner = int(vals[np.argmax(cnts)])
                if owner == int(lb):
                    continue
                labels[cm] = owner
                changed = True

        if not changed:
            break

    return labels


def _compute_region_skeleton_distance_stack(mapped_items, W, H, line_w=2):
    n = len(mapped_items)
    D = np.full((max(1, n), H, W), np.float32(1e6), dtype=np.float32)
    if n <= 0:
        return D[:0]
    for k, it in enumerate(mapped_items):
        P = np.asarray(it.get('mapped_6i', it.get('mapped_6h', it.get('mapped_projected', it.get('mapped', np.zeros((0, 2)))))), dtype=np.float64).reshape(-1, 2)
        E = it.get('edges_projected', it.get('edges', []))
        sm = _make_stroke_mask(P, E, W, H, line_w=max(1, int(line_w))) if len(P) > 0 else np.zeros((H, W), dtype=bool)
        if np.any(sm):
            D[k] = ndi.distance_transform_edt(~sm).astype(np.float32)
    return D


def _collect_enclosed_components(labels, mask_fg):
    labels = np.asarray(labels)
    mask_fg = np.asarray(mask_fg, dtype=bool)
    nbr8 = ndi.generate_binary_structure(2, 2)
    boundary = mask_fg & ndi.binary_dilation(~mask_fg, structure=nbr8)
    comps = []
    uniq = np.unique(labels[mask_fg])
    uniq = uniq[uniq >= 0]
    for lb in uniq.tolist():
        m = (labels == int(lb)) & mask_fg
        cc, ncc = ndi.label(m, structure=nbr8)
        for cid in range(1, int(ncc) + 1):
            cm = (cc == cid)
            if not np.any(cm):
                continue
            if np.any(cm & boundary):
                continue
            comps.append((int(lb), cm))
    return comps


def _topology_purify_labels_by_skeleton(labels, mapped_items, mask_fg, line_w=2, max_iter=8, min_area=6, debug_log=None):
    """Resolve nested/mutual enclaves by component-level reassignment with skeleton affinity."""
    labels = np.asarray(labels, dtype=np.int16).copy()
    mask_fg = np.asarray(mask_fg, dtype=bool)
    H, W = labels.shape
    n = len(mapped_items)
    if n <= 1:
        out_log = {'enabled': False, 'reason': 'single_region', 'iterations': 0, 'changed_pixels': 0, 'enclave_components_seen': 0}
        return labels, np.zeros((H, W), dtype=bool), np.zeros((H, W), dtype=bool), out_log

    D = _compute_region_skeleton_distance_stack(mapped_items, W, H, line_w=line_w)
    changed_total = np.zeros((H, W), dtype=bool)
    enclave_seen = np.zeros((H, W), dtype=bool)
    iter_logs = []
    nbr8 = ndi.generate_binary_structure(2, 2)
    cleaned = 0

    for itn in range(int(max(1, max_iter))):
        changed = False
        moved_px = 0
        enclaves = _collect_enclosed_components(labels, mask_fg)
        if not enclaves:
            iter_logs.append({'iter': int(itn), 'enclave_components': 0, 'moved_pixels': 0})
            break
        iter_logs.append({'iter': int(itn), 'enclave_components': int(len(enclaves)), 'moved_pixels': 0})

        for lb, cm in enclaves:
            area = int(np.sum(cm))
            if area < int(max(1, min_area)):
                continue
            enclave_seen |= cm

            dil = ndi.binary_dilation(cm, structure=nbr8)
            ring = dil & mask_fg & (~cm)
            neigh = labels[ring]
            neigh = neigh[neigh >= 0]
            if neigh.size == 0:
                continue
            vals, cnts = np.unique(neigh, return_counts=True)
            cand = [int(v) for v in vals.tolist() if int(v) != int(lb) and 0 <= int(v) < n]
            if not cand:
                continue

            ys, xs = np.where(cm)
            d_cur = D[int(lb), ys, xs] if 0 <= int(lb) < n else np.full((len(ys),), 1e6, dtype=np.float32)
            best_lb = None
            best_sc = -1e18
            for t in cand:
                bcnt = float(cnts[np.where(vals == t)[0][0]]) if np.any(vals == t) else 0.0
                d_t = D[int(t), ys, xs]
                sk_gain = float(np.mean(d_cur - d_t))
                sc = 1.0 * bcnt + 2.2 * sk_gain
                if sc > best_sc:
                    best_sc = sc
                    best_lb = int(t)
            if best_lb is None:
                continue
            if best_lb == int(lb):
                continue
            labels[cm] = np.int16(best_lb)
            changed_total |= cm
            moved_px += area
            changed = True
            cleaned += 1

        iter_logs[-1]['moved_pixels'] = int(moved_px)
        if not changed:
            break

    out_log = {
        'enabled': True,
        'iterations': int(len(iter_logs)),
        'changed_pixels': int(np.sum(changed_total)),
        'enclave_components_seen_pixels': int(np.sum(enclave_seen)),
        'components_reassigned': int(cleaned),
        'iter_logs': iter_logs,
    }
    if isinstance(debug_log, dict):
        debug_log['topology_purify'] = out_log
    return labels, changed_total, enclave_seen, out_log


def _geodesic_distance_on_mask(mask_fg, seed_mask):
    """Fast masked distance: no cross-mask-component shortcuts.

    Component-constrained EDT approximation of geodesic distance.
    Much faster than Python Dijkstra while still forbidding travel across
    disconnected mask foreground components.
    """
    mask_fg = np.asarray(mask_fg, dtype=bool)
    seed_mask = np.asarray(seed_mask, dtype=bool) & mask_fg
    H, W = mask_fg.shape
    inf = np.float32(1e9)
    dist = np.full((H, W), inf, dtype=np.float32)

    if not np.any(seed_mask):
        return dist

    nbr8 = ndi.generate_binary_structure(2, 2)
    cc, ncc = ndi.label(mask_fg, structure=nbr8)
    if ncc <= 0:
        return dist

    for cid in range(1, ncc + 1):
        comp = (cc == cid)
        if not np.any(comp):
            continue
        seeds = seed_mask & comp
        if not np.any(seeds):
            continue

        ys, xs = np.where(comp)
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1

        comp_l = comp[y0:y1, x0:x1]
        seed_l = seeds[y0:y1, x0:x1]

        d_l = ndi.distance_transform_edt(~seed_l).astype(np.float32)
        d_l[~comp_l] = inf

        cur = dist[y0:y1, x0:x1]
        dist[y0:y1, x0:x1] = np.minimum(cur, d_l)

    return dist



def _smooth_region_seams_cubic(labels, mask_fg, min_comp=24):
    """Rebuild region seams from cubic-smoothed contours, then relabel components.

    This suppresses staircase seams from pixel argmax and keeps seams as smooth curves.
    """
    labels = labels.copy()
    mask_fg = np.asarray(mask_fg, dtype=bool)
    H, W = labels.shape

    # boundary: label changes inside mask
    b = np.zeros((H, W), dtype=bool)
    # 4-neighborhood label transition
    b[1:, :] |= mask_fg[1:, :] & mask_fg[:-1, :] & (labels[1:, :] != labels[:-1, :])
    b[:-1, :] |= mask_fg[:-1, :] & mask_fg[1:, :] & (labels[:-1, :] != labels[1:, :])
    b[:, 1:] |= mask_fg[:, 1:] & mask_fg[:, :-1] & (labels[:, 1:] != labels[:, :-1])
    b[:, :-1] |= mask_fg[:, :-1] & mask_fg[:, 1:] & (labels[:, :-1] != labels[:, 1:])

    cc, ncc = ndi.label(b, structure=ndi.generate_binary_structure(2, 2))
    seam = np.zeros((H, W), dtype=bool)

    for cid in range(1, ncc + 1):
        comp = (cc == cid)
        if int(comp.sum()) < min_comp:
            seam |= comp
            continue

        conts = measure.find_contours(comp.astype(np.float32), 0.5)
        if not conts:
            seam |= comp
            continue

        for cont in conts:
            if len(cont) < 8:
                yy = np.clip(np.round(cont[:, 0]).astype(int), 0, H - 1)
                xx = np.clip(np.round(cont[:, 1]).astype(int), 0, W - 1)
                seam[yy, xx] = True
                continue

            y = cont[:, 0]
            x = cont[:, 1]
            closed = (np.hypot(y[0] - y[-1], x[0] - x[-1]) <= 2.5)
            k = 3 if len(cont) >= 12 else 2
            try:
                tck, u = splprep([x, y], s=max(6.0, 0.9 * len(cont)), k=k, per=closed)
                n_samp = max(48, int(len(cont) * 1.8))
                uu = np.linspace(0.0, 1.0, n_samp)
                xs, ys = splev(uu, tck)
            except Exception:
                xs, ys = x, y

            xi = np.clip(np.round(np.asarray(xs)).astype(int), 0, W - 1)
            yi = np.clip(np.round(np.asarray(ys)).astype(int), 0, H - 1)
            seam[yi, xi] = True
            for i in range(len(xi) - 1):
                rr, cc2 = skdraw.line(yi[i], xi[i], yi[i + 1], xi[i + 1])
                seam[rr, cc2] = True

    seam &= mask_fg
    seam = ndi.binary_dilation(seam, iterations=1)

    # Conservative update: only smooth labels inside a narrow seam band.
    # Keep interior region labels unchanged to avoid collapse into 1-2 classes.
    out = labels.copy()
    seam_band = ndi.binary_dilation(seam, iterations=1) & mask_fg
    if not np.any(seam_band):
        return out

    uniq = np.unique(out[mask_fg])
    uniq = uniq[uniq >= 0]
    if uniq.size <= 1:
        return out

    kernel = np.array([[1,1,1],[1,2,1],[1,1,1]], dtype=np.int32)
    for _ in range(4):
        scores = []
        for lb in uniq.tolist():
            m = (out == int(lb)).astype(np.int32)
            scores.append(ndi.convolve(m, kernel, mode='nearest'))
        S = np.stack(scores, axis=0)
        pick = np.argmax(S, axis=0)
        cand = uniq[pick]
        out[seam_band] = cand[seam_band]

    return out

def _estimate_letter_disk_radius_px(item, default_r=2.0):
    """Estimate reference disk thickness from std npz and mapped scale."""
    try:
        stdp = str(item.get('std_npz', '') or '')
        if stdp:
            zp = Path(stdp)
            if zp.exists():
                z = np.load(zp, allow_pickle=True)
                if 'joint_r_pix' in z.files:
                    r = np.asarray(z['joint_r_pix'], dtype=np.float32).reshape(-1)
                    r = r[np.isfinite(r) & (r > 0.0)]
                    if r.size > 0:
                        r0 = float(np.median(r))
                        if 'joint_xy' in z.files and 'graph_edges' in z.files:
                            Ps = np.asarray(z['joint_xy'], dtype=np.float64).reshape(-1, 2)
                            Es = np.asarray(z['graph_edges'], dtype=np.int32).reshape(-1, 2)
                            Pm = np.asarray(item.get('mapped_projected', item.get('mapped', np.zeros((0, 2)))), dtype=np.float64).reshape(-1, 2)
                            Em = np.asarray(item.get('edges_projected', item.get('edges', [])), dtype=np.int32).reshape(-1, 2)
                            def med_edge_len(P,E):
                                if len(P)==0 or len(E)==0:
                                    return None
                                vv=[]
                                n=len(P)
                                for a,b in E:
                                    if 0<=int(a)<n and 0<=int(b)<n and int(a)!=int(b):
                                        vv.append(float(np.linalg.norm(P[int(a)]-P[int(b)])))
                                if not vv:
                                    return None
                                return float(np.median(np.asarray(vv, dtype=np.float64)))
                            ls = med_edge_len(Ps, Es)
                            lm = med_edge_len(Pm, Em)
                            if ls is not None and lm is not None and ls > 1e-6:
                                r0 = r0 * max(0.25, min(8.0, lm / ls))
                        return max(0.5, r0)
    except Exception:
        pass
    return float(max(0.5, default_r))


def _reassign_to_nearest_other_region(labels, mask_fg, bad_mask):
    labels = labels.copy()
    mask_fg = np.asarray(mask_fg, dtype=bool)
    bad = np.asarray(bad_mask, dtype=bool) & mask_fg
    if not np.any(bad):
        return labels, 0
    keep = mask_fg & (~bad) & (labels >= 0)
    if not np.any(keep):
        return labels, 0
    # nearest kept pixel for each bad pixel
    _, idx = ndi.distance_transform_edt(~keep, return_indices=True)
    ys, xs = np.where(bad)
    ny = idx[0, ys, xs]
    nx = idx[1, ys, xs]
    labels[ys, xs] = labels[ny, nx]
    return labels, int(len(ys))


def _compute_spike_candidate_mask(labels, mapped_items, mask_fg, line_w=2, radius_scale=1.0, spike_sdf_frac=0.6):
    """Union spike-candidate mask from per-region SDF (same source as 6b).

    Key fix: suppress region seams; keep only outer-branch thin parts.
    """
    labels = np.asarray(labels)
    mask_fg = np.asarray(mask_fg, dtype=bool)
    H, W = labels.shape
    out = np.zeros((H, W), dtype=bool)
    n = len(mapped_items)
    frac = float(np.clip(spike_sdf_frac, 0.05, 2.0))

    # seam between regions (exclude from spike candidates)
    seam = np.zeros((H, W), dtype=bool)
    seam[1:, :] |= mask_fg[1:, :] & mask_fg[:-1, :] & (labels[1:, :] != labels[:-1, :])
    seam[:-1, :] |= mask_fg[:-1, :] & mask_fg[1:, :] & (labels[:-1, :] != labels[1:, :])
    seam[:, 1:] |= mask_fg[:, 1:] & mask_fg[:, :-1] & (labels[:, 1:] != labels[:, :-1])
    seam[:, :-1] |= mask_fg[:, :-1] & mask_fg[:, 1:] & (labels[:, :-1] != labels[:, 1:])
    seam = ndi.binary_dilation(seam, iterations=2)

    for k in range(n):
        own = (labels == int(k)) & mask_fg
        if not np.any(own):
            continue
        r_ref = _estimate_letter_disk_radius_px(mapped_items[k], default_r=max(1.0, float(line_w)))
        r_ref = float(max(0.5, r_ref * max(0.05, float(radius_scale))))

        # per-region SDF (same as 6b local field)
        sdf_region = ndi.distance_transform_edt(own).astype(np.float32)
        low = own & (sdf_region <= float(frac * r_ref)) & (~seam)
        if not np.any(low):
            continue

        cc, ncc = ndi.label(low, structure=ndi.generate_binary_structure(2, 2))
        for cid in range(1, int(ncc) + 1):
            cm = (cc == cid)
            if int(np.sum(cm)) < 24:
                continue
            # outward spike should touch mask outer boundary
            touch_outer = np.any(ndi.binary_dilation(cm, iterations=1) & (~mask_fg))
            if touch_outer:
                out |= cm
    return out


def _prune_unreachable_thin_branches(labels, mapped_items, W, H, mask_fg, line_w=2, radius_scale=1.0, spike_sdf_frac=0.6, reach_scale=0.65):
    """Remove unreachable *spike* pixels only.

    Step-1: spike candidates by region SDF (thin part near region boundary).
    Step-2: among candidates, remove pixels not covered by a tighter skeleton reach radius.
    """
    labels = labels.copy()
    mask_fg = np.asarray(mask_fg, dtype=bool)
    n = len(mapped_items)
    if n <= 1:
        return labels, {'removed_pixels': 0, 'per_region_removed': {}}

    removed_total = 0
    per = {}
    frac = float(np.clip(spike_sdf_frac, 0.05, 2.0))

    for k, it in enumerate(mapped_items):
        own = (labels == int(k)) & mask_fg
        if not np.any(own):
            per[str(k)] = 0
            continue

        P = np.asarray(it.get('mapped_projected', it.get('mapped', np.zeros((0, 2)))), dtype=np.float64).reshape(-1, 2)
        E = it.get('edges_projected', it.get('edges', []))
        sk = _make_stroke_mask(P, E, W, H, line_w=max(1, int(line_w)))
        sk &= mask_fg
        if not np.any(sk):
            per[str(k)] = 0
            continue

        r_ref = _estimate_letter_disk_radius_px(it, default_r=max(1.0, float(line_w)))
        r_ref = float(max(0.5, r_ref * max(0.05, float(radius_scale))))

        # per-region SDF (same source as 6b), with seam suppression
        sdf_region = ndi.distance_transform_edt(own).astype(np.float32)
        seam = np.zeros((H, W), dtype=bool)
        seam[1:, :] |= mask_fg[1:, :] & mask_fg[:-1, :] & (labels[1:, :] != labels[:-1, :])
        seam[:-1, :] |= mask_fg[:-1, :] & mask_fg[1:, :] & (labels[:-1, :] != labels[1:, :])
        seam[:, 1:] |= mask_fg[:, 1:] & mask_fg[:, :-1] & (labels[:, 1:] != labels[:, :-1])
        seam[:, :-1] |= mask_fg[:, :-1] & mask_fg[:, 1:] & (labels[:, :-1] != labels[:, 1:])
        seam = ndi.binary_dilation(seam, iterations=2)

        low = own & (sdf_region <= float(frac * r_ref)) & (~seam)
        if not np.any(low):
            per[str(k)] = 0
            continue

        spike_cand = np.zeros_like(low)
        cc, ncc = ndi.label(low, structure=ndi.generate_binary_structure(2, 2))
        for cid in range(1, int(ncc) + 1):
            cm = (cc == cid)
            if int(np.sum(cm)) < 24:
                continue
            touch_outer = np.any(ndi.binary_dilation(cm, iterations=1) & (~mask_fg))
            if touch_outer:
                spike_cand |= cm
        if not np.any(spike_cand):
            per[str(k)] = 0
            continue

        # skeleton reachability by reference disks
        d = ndi.distance_transform_edt(~sk).astype(np.float32)
        r_reach = float(max(0.25, min(1.5, float(reach_scale))) * r_ref)
        reachable = (d <= r_reach) & mask_fg

        bad = spike_cand & (~reachable)
        if not np.any(bad):
            per[str(k)] = 0
            continue

        labels, moved = _reassign_to_nearest_other_region(labels, mask_fg, bad)
        removed_total += int(moved)
        per[str(k)] = int(moved)

    return labels, {'removed_pixels': int(removed_total), 'per_region_removed': per}


def _assign_overlap_by_hulllocal_polyline_distance(labels, overlap_mask, hull_masks, mapped_items):
    """For each overlap pixel, only compare letters whose hull covers that pixel.

    Assignment rule:
      argmin_k d(pixel, skeleton_polyline_k), k in {letters whose hull contains pixel}
    using stage-2 skeleton polylines (mapped_projected + edges_projected).
    """
    labels = labels.copy()
    ov = np.asarray(overlap_mask, dtype=bool)
    ys, xs = np.where(ov)
    m = int(len(ys))
    n = int(len(mapped_items))
    if m <= 0 or n <= 1:
        return labels, 0

    pts = np.stack([xs.astype(np.float64), ys.astype(np.float64)], axis=1)  # (m,2)

    # precompute distance-to-polyline for each letter on overlap pixels
    D = np.full((n, m), np.inf, dtype=np.float64)
    for k, it in enumerate(mapped_items):
        P = np.asarray(it.get('mapped_projected', it.get('mapped', np.zeros((0, 2)))), dtype=np.float64).reshape(-1, 2)
        E = np.asarray(it.get('edges_projected', it.get('edges', [])), dtype=np.int32).reshape(-1, 2)
        if len(P) == 0 or len(E) == 0:
            continue
        nP = int(len(P))
        d2k = np.full((m,), np.inf, dtype=np.float64)
        for ab in E:
            a = int(ab[0]); b = int(ab[1])
            if not (0 <= a < nP and 0 <= b < nP) or a == b:
                continue
            A = P[a]; B = P[b]
            V = B - A
            vv = float(V[0] * V[0] + V[1] * V[1])
            if vv <= 1e-12:
                q = pts - A[None, :]
                d2 = np.sum(q * q, axis=1)
            else:
                W = pts - A[None, :]
                t = np.clip((W @ V) / vv, 0.0, 1.0)
                Q = A[None, :] + t[:, None] * V[None, :]
                U = pts - Q
                d2 = np.sum(U * U, axis=1)
            d2k = np.minimum(d2k, d2)
        D[k] = np.sqrt(d2k)

    # hull membership matrix on overlap pixels: M[k,i] == pixel i in hull k
    M = np.zeros((n, m), dtype=bool)
    for k in range(n):
        hm = np.asarray(hull_masks[k], dtype=bool)
        M[k] = hm[ys, xs]

    before = labels[ys, xs].copy()
    out = before.copy()

    for i in range(m):
        cand = np.where(M[:, i])[0]
        if cand.size == 0:
            continue
        di = D[cand, i]
        j = int(cand[int(np.argmin(di))])
        out[i] = np.int16(j)

    labels[ys, xs] = out
    changed = int(np.sum(before != out))
    return labels, changed


def _skeleton_priority_fix(labels, mapped_items, mask_fg, line_w=2, margin=1.2, near_scale=1.0):
    """Correct single-hull misassignment by nearest skeleton polyline dominance.

    Returns: new_labels, changed_mask(bool), changed_count
    """
    labels = labels.copy()
    mask_fg = np.asarray(mask_fg, dtype=bool)
    H, W = labels.shape
    n = len(mapped_items)
    if n <= 1:
        return labels, np.zeros_like(mask_fg), 0

    ys, xs = np.where(mask_fg & (labels >= 0))
    m = len(ys)
    if m == 0:
        return labels, np.zeros_like(mask_fg), 0
    pts = np.stack([xs.astype(np.float64), ys.astype(np.float64)], axis=1)

    # distance to each skeleton polyline
    D = np.full((n, m), np.inf, dtype=np.float64)
    r_ref = np.full((n,), 1.0, dtype=np.float64)
    for k, it in enumerate(mapped_items):
        r_ref[k] = float(max(0.5, _estimate_letter_disk_radius_px(it, default_r=max(1.0, float(line_w)))))
        P = np.asarray(it.get('mapped_projected', it.get('mapped', np.zeros((0,2)))), dtype=np.float64).reshape(-1,2)
        E = np.asarray(it.get('edges_projected', it.get('edges', [])), dtype=np.int32).reshape(-1,2)
        if len(P)==0 or len(E)==0:
            continue
        nP=len(P)
        d2k=np.full((m,), np.inf, dtype=np.float64)
        for ab in E:
            a=int(ab[0]); b=int(ab[1])
            if not (0<=a<nP and 0<=b<nP) or a==b:
                continue
            A=P[a]; B=P[b]; V=B-A
            vv=float(V[0]*V[0]+V[1]*V[1])
            if vv<=1e-12:
                q=pts-A[None,:]
                d2=np.sum(q*q,axis=1)
            else:
                Wv=pts-A[None,:]
                t=np.clip((Wv@V)/vv,0.0,1.0)
                Q=A[None,:]+t[:,None]*V[None,:]
                U=pts-Q
                d2=np.sum(U*U,axis=1)
            d2k=np.minimum(d2k,d2)
        D[k]=np.sqrt(d2k)

    cur = labels[ys, xs].astype(np.int32)
    idx_ar = np.arange(m)
    d_cur = D[cur, idx_ar]
    win = np.argmin(D, axis=0).astype(np.int32)
    d_win = D[win, idx_ar]

    margin = float(max(0.0, margin))
    near_scale = float(max(0.1, near_scale))
    near_thr = near_scale * r_ref[win]

    good = (win != cur) & np.isfinite(d_win) & np.isfinite(d_cur) & ((d_cur - d_win) >= margin) & (d_win <= near_thr)

    changed_mask = np.zeros_like(mask_fg)
    if np.any(good):
        yy = ys[good]; xx = xs[good]
        labels[yy, xx] = win[good].astype(np.int16)
        changed_mask[yy, xx] = True
    return labels, changed_mask, int(np.sum(good))


def _compute_hull_overlap_mask(mapped_items, W, H, mask_fg):
    """Overlap pixels covered by at least two hulls (inside mask only)."""
    n = len(mapped_items)
    if n <= 1:
        return np.zeros((H, W), dtype=bool)
    hull_masks = []
    for k, it in enumerate(mapped_items):
        P = np.asarray(it.get('mapped_projected', it.get('mapped', np.zeros((0, 2)))), dtype=np.float64).reshape(-1, 2)
        hull_ref = np.asarray(it.get('hull_t', np.zeros((0, 2), dtype=np.float64)), dtype=np.float64).reshape(-1, 2)
        if len(hull_ref) < 3:
            hi = convex_hull_idx(P) if len(P) >= 3 else []
            hull_ref = P[hi] if len(hi) >= 3 else np.zeros((0, 2), dtype=np.float64)
        hull_masks.append(_poly_mask(hull_ref, W, H))
    hsum = np.sum(np.stack([hm.astype(np.uint8) for hm in hull_masks], axis=0), axis=0)
    return (hsum >= 2) & np.asarray(mask_fg, dtype=bool)


def _render_region_map(mapped_items, W, H, mask_fg=None, line_w=2, debug_log=None):
    n = len(mapped_items)
    if n <= 0:
        labels = np.zeros((H, W), dtype=np.int16)
        vis = np.zeros((H, W, 3), dtype=np.uint8)
        return labels, vis

    if mask_fg is None:
        mask_fg = np.ones((H, W), dtype=bool)
    else:
        mask_fg = np.asarray(mask_fg, dtype=bool)
        if mask_fg.shape != (H, W):
            raise ValueError('mask_fg shape mismatch')

    hull_masks = []
    near_hull_masks = []
    skel_masks = []
    near_skel_masks = []
    dists = []
    protected_any = np.zeros((H, W), dtype=bool)

    for it in mapped_items:
        # final repaired skeleton
        P = np.asarray(it.get('mapped_6h', it.get('mapped_projected', it['mapped'])), dtype=np.float64).reshape(-1, 2)
        E = it.get('edges_projected', it['edges'])
        # initial noisy/stage1 skeleton
        P0 = np.asarray(it.get('mapped', P), dtype=np.float64).reshape(-1, 2)
        E0 = it.get('edges', E)

        # Hull reference must come from early/noisy target hull, not later regularized skeleton.
        hull_ref = np.asarray(it.get('hull_t', np.zeros((0, 2), dtype=np.float64)), dtype=np.float64).reshape(-1, 2)
        if len(hull_ref) < 3:
            hi = convex_hull_idx(P) if len(P) >= 3 else []
            hull_ref = P[hi] if len(hi) >= 3 else np.zeros((0, 2), dtype=np.float64)
        hmask = _poly_mask(hull_ref, W, H)
        near_h = ndi.binary_dilation(hmask, iterations=8)

        smask = _make_stroke_mask(P, E, W, H, line_w=max(2, int(line_w))) if len(P) > 0 else np.zeros((H, W), dtype=bool)
        smask0 = _make_stroke_mask(P0, E0, W, H, line_w=max(2, int(line_w))) if len(P0) > 0 else np.zeros((H, W), dtype=bool)
        near_s = ndi.binary_dilation(smask, iterations=3)

        # Protected zone from both initial and repaired skeletons.
        protected_any |= ndi.binary_dilation(smask | smask0, iterations=2)

        # Keep original behavior by default; geodesic variant is short-circuited.
        if False:
            dist = _geodesic_distance_on_mask(mask_fg, smask).astype(np.float32)
        else:
            dist = ndi.distance_transform_edt(~smask).astype(np.float32)

        hull_masks.append(hmask)
        near_hull_masks.append(near_h)
        skel_masks.append(smask)
        near_skel_masks.append(near_s)
        dists.append(dist)

    scores = np.zeros((n, H, W), dtype=np.float32)
    for i in range(n):
        # smooth base field from skeleton distance -> naturally curved boundaries
        scores[i] = -0.13 * dists[i]
        scores[i] += near_hull_masks[i].astype(np.float32) * 1.4
        scores[i] += hull_masks[i].astype(np.float32) * 2.2

    any_other_near_skel = []
    for i in range(n):
        m = np.zeros((H, W), dtype=bool)
        for j in range(n):
            if j == i:
                continue
            m |= near_skel_masks[j]
        any_other_near_skel.append(m)

    # Rule 1: inside/near own hull and no other skeleton -> own region preference
    for i in range(n):
        exclusive = near_hull_masks[i] & (~any_other_near_skel[i])
        scores[i][exclusive] += 2.4

    # Rule 2: inside/near hull i and near skeleton j -> bias to j
    for i in range(n):
        own_zone = near_hull_masks[i]
        for j in range(n):
            if j == i:
                continue
            conflict = own_zone & near_skel_masks[j]
            if np.any(conflict):
                scores[j][conflict] += 3.4
                scores[i][conflict] -= 1.6

    # Rule 3 (hull overlap) resolved by final score competition; smooth score fields to avoid coastline seams
    for i in range(n):
        scores[i] = ndi.gaussian_filter(scores[i], sigma=2.2)

    labels = np.argmax(scores, axis=0).astype(np.int16)
    if isinstance(debug_log, dict):
        debug_log['initial_assigned_fg_pixels'] = int(np.sum(labels >= 0))

    # Hard rule: overlap pixels are assigned by nearest skeleton polyline,
    # but only among letters whose hulls contain that pixel.
    if len(hull_masks) > 1:
        hsum = np.sum(np.stack([hm.astype(np.uint8) for hm in hull_masks], axis=0), axis=0)
        overlap = (hsum >= 2) & mask_fg
        if np.any(overlap):
            labels, changed = _assign_overlap_by_hulllocal_polyline_distance(
                labels, overlap, hull_masks, mapped_items
            )
            if isinstance(debug_log, dict):
                debug_log['overlap_pixels'] = int(np.sum(overlap))
                debug_log['overlap_reassigned_pixels'] = int(changed)

    # one pass majority smoothing on label boundaries to keep seams simple/curvy
    before_median = labels.copy()
    onehot = np.stack([(labels == i).astype(np.uint8) for i in range(n)], axis=0)
    for i in range(n):
        onehot[i] = ndi.median_filter(onehot[i], size=5)
    labels = np.argmax(onehot, axis=0).astype(np.int16)
    if isinstance(debug_log, dict):
        debug_log['median_changed_pixels'] = int(np.sum(labels != before_median))

    # Only partition mask foreground; outside is background/unassigned.
    labels[~mask_fg] = -1

    # Rebuild seams with cubic-smoothed curves to avoid pixel-level staircase boundaries.
    before_cubic = labels.copy()
    labels = _smooth_region_seams_cubic(labels, mask_fg, min_comp=24)
    if isinstance(debug_log, dict):
        debug_log['cubic_seam_changed_pixels'] = int(np.sum(labels != before_cubic))

    # Hard constraint: forbid one region being enclosed by another inside mask.
    before_island = labels.copy()
    labels = _remove_enclosed_region_islands(labels, mask_fg, max_iter=96, mapped_items=mapped_items, line_w=max(1, int(line_w)))
    if isinstance(debug_log, dict):
        debug_log['enclosed_island_changed_pixels'] = int(np.sum(labels != before_island))

    palette = np.array([
        [230, 57, 70], [29, 53, 87], [69, 123, 157], [42, 157, 143],
        [233, 196, 106], [244, 162, 97], [231, 111, 81], [17, 138, 178],
        [85, 107, 47], [123, 44, 191], [181, 23, 158], [106, 76, 147],
    ], dtype=np.uint8)
    vis = np.zeros((H, W, 3), dtype=np.uint8)
    inside_labels = labels >= 0
    vis[inside_labels] = palette[labels[inside_labels] % len(palette)]
    return labels, vis


def _optimize_region_labels_conflict(labels, mapped_items_region, mask_fg, line_w=2, conflict_margin_px=2.4,
                                     near_dist_px=7.5, hotspot_radius_px=22.0):
    """Resolve crossing/overlap ambiguity by conflict-band relabel + seed connectivity cleanup.

    Conflict is restricted to true overlap hotspots, not all normal seams.
    """
    L = np.asarray(labels, dtype=np.int16).copy()
    mask_fg = np.asarray(mask_fg, dtype=bool)
    H, W = L.shape
    n = len(mapped_items_region)
    if n <= 1:
        return L, np.zeros((H, W), dtype=bool), {'enabled': False, 'reason': 'single_region'}

    # per-region skeleton distance field
    D = np.full((n, H, W), np.float32(1e6), dtype=np.float32)
    for k, it in enumerate(mapped_items_region):
        P = np.asarray(it.get('mapped_6h', it.get('mapped_projected', it.get('mapped', np.zeros((0, 2))))), dtype=np.float64).reshape(-1, 2)
        E = it.get('edges_projected', it.get('edges', []))
        sm = _make_stroke_mask(P, E, W, H, line_w=max(2, int(line_w))) if len(P) > 0 else np.zeros((H, W), dtype=bool)
        if np.any(sm):
            D[k] = ndi.distance_transform_edt(~sm).astype(np.float32)

    # base ambiguity: top2 distances close
    ord_idx = np.argsort(D, axis=0)
    d0 = np.take_along_axis(D, ord_idx[0:1], axis=0)[0]
    d1 = np.take_along_axis(D, ord_idx[1:2], axis=0)[0]
    amb = mask_fg & np.isfinite(d0) & np.isfinite(d1) & ((d1 - d0) <= float(conflict_margin_px))

    # near-field gate: both best and second-best skeleton must be spatially near
    near = (d0 <= float(near_dist_px)) & (d1 <= float(near_dist_px))

    # hotspot gate from true cross-letter segment intersections
    hot = np.zeros((H, W), dtype=bool)
    inter_pts = []
    for i in range(n):
        Pi = np.asarray(mapped_items_region[i].get('mapped_6h', mapped_items_region[i].get('mapped_projected', mapped_items_region[i].get('mapped', np.zeros((0, 2))))), dtype=np.float64).reshape(-1, 2)
        Ei = mapped_items_region[i].get('edges_projected', mapped_items_region[i].get('edges', []))
        for j in range(i + 1, n):
            Pj = np.asarray(mapped_items_region[j].get('mapped_6h', mapped_items_region[j].get('mapped_projected', mapped_items_region[j].get('mapped', np.zeros((0, 2))))), dtype=np.float64).reshape(-1, 2)
            Ej = mapped_items_region[j].get('edges_projected', mapped_items_region[j].get('edges', []))
            for a,b in Ei:
                a=int(a); b=int(b)
                if not (0 <= a < len(Pi) and 0 <= b < len(Pi) and a!=b):
                    continue
                A=Pi[a]; B=Pi[b]
                for c,d in Ej:
                    c=int(c); d=int(d)
                    if not (0 <= c < len(Pj) and 0 <= d < len(Pj) and c!=d):
                        continue
                    C=Pj[c]; Dd=Pj[d]
                    if _seg_cross(A,B,C,Dd):
                        inter_pts.append(((A+B+C+Dd) * 0.25))
    if len(inter_pts) > 0:
        rr = float(max(4.0, hotspot_radius_px))
        yy, xx = np.mgrid[0:H, 0:W]
        for pxy in inter_pts:
            cx = float(pxy[0]); cy = float(pxy[1])
            hot |= ((xx - cx) * (xx - cx) + (yy - cy) * (yy - cy)) <= (rr * rr)
        hot = ndi.binary_dilation(hot, iterations=1)
    else:
        # no crossings found: keep conflict very local
        hot = ndi.binary_dilation(near, iterations=1)

    conflict = amb & near & hot & mask_fg
    conflict = ndi.binary_dilation(conflict, iterations=1) & mask_fg

    # seeds: non-conflict interior of current labels (eroded for stability)
    seeds = []
    for k in range(n):
        mk = (L == int(k)) & mask_fg & (~conflict)
        mk = ndi.binary_erosion(mk, iterations=1)
        if not np.any(mk):
            mk = (L == int(k)) & mask_fg & (~conflict)
        seeds.append(mk)

    # relabel only conflict pixels by nearest seed distance; keep non-conflict fixed
    out = L.copy()
    changed1 = 0
    if np.any(conflict):
        Sd = np.full((n, H, W), np.float32(1e6), dtype=np.float32)
        for k in range(n):
            if np.any(seeds[k]):
                Sd[k] = ndi.distance_transform_edt(~seeds[k]).astype(np.float32)
            else:
                Sd[k] = D[k]
        pick = np.argmin(Sd, axis=0).astype(np.int16)
        old = out[conflict].copy()
        out[conflict] = pick[conflict]
        changed1 = int(np.sum(old != out[conflict]))

    # connectivity constraint: each label keeps only components connected to its seeds.
    changed2 = 0
    for k in range(n):
        mk = (out == int(k)) & mask_fg
        if not np.any(mk):
            continue
        cc, ncc = ndi.label(mk, structure=ndi.generate_binary_structure(2, 2))
        if ncc <= 1:
            continue
        keep_ids = set()
        if np.any(seeds[k]):
            sid = np.unique(cc[seeds[k] & mk])
            keep_ids = set(int(v) for v in sid.tolist() if int(v) > 0)
        if not keep_ids:
            areas = ndi.sum(mk.astype(np.int32), cc, index=np.arange(1, ncc + 1))
            keep_ids = {int(np.argmax(areas)) + 1}

        for cid in range(1, ncc + 1):
            if cid in keep_ids:
                continue
            comp = (cc == cid)
            if not np.any(comp):
                continue
            ring = ndi.binary_dilation(comp, iterations=1) & (~comp) & mask_fg
            nbr = out[ring]
            nbr = nbr[(nbr >= 0) & (nbr != int(k))]
            if nbr.size == 0:
                continue
            vals, cnt = np.unique(nbr, return_counts=True)
            to_lb = int(vals[np.argmax(cnt)])
            out[comp] = np.int16(to_lb)
            changed2 += int(np.sum(comp))

    out[~mask_fg] = -1
    log = {
        'enabled': True,
        'conflict_pixels': int(np.sum(conflict)),
        'amb_pixels': int(np.sum(amb)),
        'near_pixels': int(np.sum(near & mask_fg)),
        'hotspot_pixels': int(np.sum(hot & mask_fg)),
        'intersection_count': int(len(inter_pts)),
        'relabel_conflict_changed': int(changed1),
        'relabel_disconnected_changed': int(changed2),
        'total_changed': int(np.sum((out != L) & mask_fg)),
        'conflict_margin_px': float(conflict_margin_px),
        'near_dist_px': float(near_dist_px),
        'hotspot_radius_px': float(hotspot_radius_px),
    }
    return out.astype(np.int16), conflict, log


def _render_final_region_map_from_6i(mapped_items, W, H, mask_fg=None, line_w=2, debug_log=None, base_labels=None, conflict_mask=None, return_debug_maps=False):
    """Hard-constrained cubic boundary fitting between region pairs (no global re-seg)."""
    if base_labels is None:
        items_6i = []
        for it in mapped_items:
            jt = dict(it)
            P6i = np.asarray(
                it.get('mapped_6i', it.get('mapped_6h', it.get('mapped_projected', it.get('mapped', np.zeros((0, 2)))))),
                dtype=np.float64
            ).reshape(-1, 2)
            jt['mapped_6h'] = P6i.copy()
            jt['mapped_projected'] = P6i.copy()
            items_6i.append(jt)
        labels0, _ = _render_region_map(items_6i, W, H, mask_fg=mask_fg, line_w=line_w, debug_log=debug_log)
    else:
        labels0 = np.asarray(base_labels, dtype=np.int16).copy()

    if mask_fg is None:
        mask_fg_b = np.ones((H, W), dtype=bool)
    else:
        mask_fg_b = np.asarray(mask_fg, dtype=bool)

    labels0[~mask_fg_b] = -1
    labels = labels0.copy()
    uniq = sorted(int(v) for v in np.unique(labels0) if v >= 0)

    if conflict_mask is None:
        cm = mask_fg_b.copy()
        cm_src = 'all'
    else:
        cm = np.asarray(conflict_mask, dtype=bool)
        if cm.shape != (H, W):
            cm = np.zeros((H, W), dtype=bool)
        cm &= mask_fg_b
        cm = ndi.binary_dilation(cm, iterations=2) & mask_fg_b
        cm_src = 'conflict_only'

    def _neighbors8(y, x):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                yy = y + dy
                xx = x + dx
                if 0 <= yy < H and 0 <= xx < W:
                    yield yy, xx

    def _ordered_chain_from_mask(comp):
        ys, xs = np.where(comp)
        if len(ys) <= 2:
            return np.c_[xs.astype(np.float64), ys.astype(np.float64)]
        pix = set((int(y), int(x)) for y, x in zip(ys.tolist(), xs.tolist()))
        adj = {p: [] for p in pix}
        for p in pix:
            y, x = p
            for q in _neighbors8(y, x):
                if q in pix:
                    adj[p].append(q)
        deg1 = [p for p in pix if len(adj[p]) == 1]
        if len(deg1) >= 1:
            start = deg1[0]
        else:
            # closed-ish component: pick top-most as deterministic start
            start = min(pix)

        chain = [start]
        prev = None
        cur = start
        visited = {start}
        for _ in range(len(pix) * 2):
            nxts = [q for q in adj[cur] if q != prev and q not in visited]
            if len(nxts) == 0:
                nxts = [q for q in adj[cur] if q != prev]
            if len(nxts) == 0:
                break
            # prefer forward continuity
            if prev is None or len(nxts) == 1:
                nxt = nxts[0]
            else:
                vx = float(cur[1] - prev[1]); vy = float(cur[0] - prev[0])
                best = None; best_sc = -1e9
                for q in nxts:
                    wx = float(q[1] - cur[1]); wy = float(q[0] - cur[0])
                    sc = vx * wx + vy * wy
                    if sc > best_sc:
                        best_sc = sc; best = q
                nxt = best
            prev, cur = cur, nxt
            chain.append(cur)
            visited.add(cur)
            if cur == start and len(chain) > 8:
                break
        arr = np.array([[float(x), float(y)] for y, x in chain], dtype=np.float64)
        return arr

    fit_segments = 0
    changed_px = 0

    if len(uniq) > 1:
        for ai in range(len(uniq)):
            i = int(uniq[ai])
            for bi in range(ai + 1, len(uniq)):
                j = int(uniq[bi])
                pair = ((labels == i) | (labels == j)) & mask_fg_b
                if int(np.sum(pair)) < 30:
                    continue
                # freeze non-conflict boundaries: only process pair segments near conflict gate
                if not np.any(pair & cm):
                    continue

                li = (labels == i)
                lj = (labels == j)
                b = np.zeros((H, W), dtype=bool)
                # boundary where i touches j
                m1 = li[:-1, :] & lj[1:, :]
                m2 = lj[:-1, :] & li[1:, :]
                b[:-1, :] |= m1 | m2
                b[1:, :]  |= m1 | m2
                m3 = li[:, :-1] & lj[:, 1:]
                m4 = lj[:, :-1] & li[:, 1:]
                b[:, :-1] |= m3 | m4
                b[:, 1:]  |= m3 | m4
                b &= pair
                if int(np.sum(b)) < 8:
                    continue

                cc, ncc = ndi.label(b, structure=ndi.generate_binary_structure(2, 2))
                seam_line = np.zeros((H, W), dtype=bool)

                for cid in range(1, ncc + 1):
                    comp = (cc == cid)
                    npx = int(np.sum(comp))
                    if npx < 8:
                        continue

                    # Clean split-line fitting:
                    # fit one monotone curve in component PCA coordinates, instead of tracing noisy branches.
                    ys0, xs0 = np.where(comp)
                    pts = np.c_[xs0.astype(np.float64), ys0.astype(np.float64)]
                    if len(pts) < 8:
                        seam_line[ys0, xs0] = True
                        continue
                    c0 = np.mean(pts, axis=0)
                    X = pts - c0[None, :]
                    cov = np.cov(X.T)
                    try:
                        w, V = np.linalg.eigh(cov)
                        v = V[:, int(np.argmax(w))]
                    except Exception:
                        v = np.array([1.0, 0.0], dtype=np.float64)
                    vn = np.array([-v[1], v[0]], dtype=np.float64)

                    tvals = X @ v
                    uvals = X @ vn
                    if np.max(tvals) - np.min(tvals) < 2.0:
                        seam_line[ys0, xs0] = True
                        continue

                    ord_idx = np.argsort(tvals)
                    ts = tvals[ord_idx]
                    us = uvals[ord_idx]

                    nb = int(np.clip(len(ts) // 6, 10, 56))
                    edges = np.linspace(ts[0], ts[-1], nb + 1)
                    t_kn = []
                    u_kn = []
                    for bi in range(nb):
                        m = (ts >= edges[bi]) & (ts <= edges[bi + 1] if bi == nb - 1 else ts < edges[bi + 1])
                        if not np.any(m):
                            continue
                        t_kn.append(float(np.median(ts[m])))
                        u_kn.append(float(np.median(us[m])))
                    if len(t_kn) < 4:
                        seam_line[ys0, xs0] = True
                        continue
                    t_kn = np.asarray(t_kn, dtype=np.float64)
                    u_kn = np.asarray(u_kn, dtype=np.float64)
                    u_kn = ndi.gaussian_filter1d(u_kn, sigma=1.0, mode='nearest')

                    kdeg = 3 if len(t_kn) >= 6 else 2
                    try:
                        tck, _ = splprep([t_kn, u_kn], s=max(1.5, 0.08 * len(t_kn)), k=kdeg, per=False)
                        uu = np.linspace(0.0, 1.0, max(40, int(len(t_kn) * 6)))
                        tt, uu2 = splev(uu, tck)
                        tt = np.asarray(tt, dtype=np.float64)
                        uu2 = np.asarray(uu2, dtype=np.float64)
                    except Exception:
                        tt, uu2 = t_kn, u_kn

                    P = c0[None, :] + tt[:, None] * v[None, :] + uu2[:, None] * vn[None, :]
                    xi = np.clip(np.round(P[:, 0]).astype(np.int32), 0, W - 1)
                    yi = np.clip(np.round(P[:, 1]).astype(np.int32), 0, H - 1)
                    seam_line[yi, xi] = True
                    for t in range(len(xi) - 1):
                        rr, cc2 = skdraw.line(int(yi[t]), int(xi[t]), int(yi[t + 1]), int(xi[t + 1]))
                        seam_line[rr, cc2] = True
                    fit_segments += 1

                if not np.any(seam_line):
                    continue

                seam_line = ndi.binary_dilation(seam_line, iterations=1) & pair
                seam_band = ndi.binary_dilation(seam_line, iterations=2) & pair
                seam_band &= cm
                if not np.any(seam_band):
                    continue

                seed_i = ((labels == i) & pair & (~seam_band))
                seed_j = ((labels == j) & pair & (~seam_band))
                if not np.any(seed_i):
                    seed_i = ((labels == i) & pair)
                if not np.any(seed_j):
                    seed_j = ((labels == j) & pair)
                if (not np.any(seed_i)) or (not np.any(seed_j)):
                    continue

                di = ndi.distance_transform_edt(~seed_i).astype(np.float32)
                dj = ndi.distance_transform_edt(~seed_j).astype(np.float32)

                out_local = labels.copy()
                take_i = seam_band & (di <= dj)
                take_j = seam_band & (~take_i)
                out_local[take_i] = np.int16(i)
                out_local[take_j] = np.int16(j)

                ch = int(np.sum(out_local != labels))
                labels = out_local
                changed_px += ch

        # tiny island cleanup (strictly tiny)
        relabeled = 0
        for k in uniq:
            m = (labels == int(k)) & mask_fg_b
            cc, ncc = ndi.label(m, structure=ndi.generate_binary_structure(2, 2))
            if ncc <= 1:
                continue
            for cid in range(1, ncc + 1):
                comp = (cc == cid)
                a = int(np.sum(comp))
                if a >= 16:
                    continue
                ring = ndi.binary_dilation(comp, iterations=1) & (~comp) & mask_fg_b
                nbr = labels[ring]
                nbr = nbr[nbr >= 0]
                if nbr.size == 0:
                    continue
                vals, cnt = np.unique(nbr, return_counts=True)
                to_lb = int(vals[np.argmax(cnt)])
                if to_lb != int(k):
                    labels[comp] = np.int16(to_lb)
                    relabeled += a
    else:
        relabeled = 0

    # Topology purification from skeleton affinity: resolve mutual/nested enclaves globally.
    before_topo = labels.copy()
    labels, topo_changed_mask, topo_enclave_mask, topo_log = _topology_purify_labels_by_skeleton(
        labels,
        mapped_items,
        mask_fg_b,
        line_w=max(1, int(line_w)),
        max_iter=10,
        min_area=6,
        debug_log=debug_log,
    )

    # Hard cleanup: remove enclosed tiny islands / bubbles created by seam rewrite.
    before_cleanup = labels.copy()
    labels = _remove_enclosed_region_islands(labels, mask_fg_b, max_iter=256, mapped_items=mapped_items, line_w=max(1, int(line_w)))

    # Majority vote on narrow boundary band to absorb residual 1-2px bubbles.
    bd = np.zeros((H, W), dtype=bool)
    bd[1:, :] |= mask_fg_b[1:, :] & mask_fg_b[:-1, :] & (labels[1:, :] != labels[:-1, :])
    bd[:-1, :] |= mask_fg_b[:-1, :] & mask_fg_b[1:, :] & (labels[:-1, :] != labels[1:, :])
    bd[:, 1:] |= mask_fg_b[:, 1:] & mask_fg_b[:, :-1] & (labels[:, 1:] != labels[:, :-1])
    bd[:, :-1] |= mask_fg_b[:, :-1] & mask_fg_b[:, 1:] & (labels[:, :-1] != labels[:, 1:])
    band = ndi.binary_dilation(bd, iterations=1) & mask_fg_b
    if np.any(band):
        uniq2 = np.unique(labels[mask_fg_b])
        uniq2 = uniq2[uniq2 >= 0]
        if uniq2.size > 1:
            kernel = np.array([[1,1,1],[1,2,1],[1,1,1]], dtype=np.int32)
            scores = []
            for lb in uniq2.tolist():
                m = (labels == int(lb)).astype(np.int32)
                scores.append(ndi.convolve(m, kernel, mode='nearest'))
            S = np.stack(scores, axis=0)
            pick = np.argmax(S, axis=0)
            cand = uniq2[pick]
            labels[band] = cand[band].astype(np.int16)

    labels[~mask_fg_b] = -1

    if isinstance(debug_log, dict):
        debug_log['final_mode'] = 'hard_pairwise_cubic_chain'
        debug_log['final_conflict_gate_mode'] = cm_src
        debug_log['final_conflict_gate_pixels'] = int(np.sum(cm))
        debug_log['final_pairwise_fit_segments'] = int(fit_segments)
        debug_log['final_changed_pixels'] = int(np.sum(labels != labels0))
        debug_log['final_incremental_changed_pixels'] = int(changed_px)
        debug_log['final_small_island_reassigned_px'] = int(relabeled)
        debug_log['final_topology_changed_pixels'] = int(np.sum(labels != before_topo))
        debug_log['final_cleanup_changed_pixels'] = int(np.sum(labels != before_cleanup))
        debug_log['final_topology_enclave_pixels'] = int(np.sum(topo_enclave_mask))
        debug_log['final_topology_reassigned_pixels'] = int(np.sum(topo_changed_mask))

    palette = np.array([
        [230, 57, 70], [29, 53, 87], [69, 123, 157], [42, 157, 143],
        [233, 196, 106], [244, 162, 97], [231, 111, 81], [17, 138, 178],
        [85, 107, 47], [123, 44, 191], [181, 23, 158], [106, 76, 147],
    ], dtype=np.uint8)
    vis = np.zeros((H, W, 3), dtype=np.uint8)
    inside_labels = labels >= 0
    vis[inside_labels] = palette[labels[inside_labels] % len(palette)]
    if bool(return_debug_maps):
        dbg = {
            'topology_enclave_mask': topo_enclave_mask.astype(bool),
            'topology_reassigned_mask': topo_changed_mask.astype(bool),
            'topology_changed_any': ((labels != labels0) & mask_fg_b),
            'topology_log': topo_log,
        }
        return labels, vis, dbg
    return labels, vis


def _scale_points_about_center(P, cx, cy, s):
    Q = np.asarray(P, dtype=np.float64).reshape(-1, 2).copy()
    if len(Q) == 0:
        return Q
    ss = float(s)
    Q[:, 0] = (Q[:, 0] - float(cx)) * ss + float(cx)
    Q[:, 1] = (Q[:, 1] - float(cy)) * ss + float(cy)
    return Q


def _apply_skeleton_zoom_to_items(mapped_items, zoom, W, H):
    z = float(zoom)
    if (not np.isfinite(z)) or z <= 0:
        raise ValueError(f'zoom must be > 0, got {zoom}')
    if abs(z - 1.0) < 1e-9:
        return
    cx = 0.5 * float(W)
    cy = 0.5 * float(H)
    keys = ('mapped', 'mapped_rad', 'mapped_projected', 'mapped_6h', 'mapped_6i', 'hull_t')
    for it in mapped_items:
        for k in keys:
            if (k in it) and (it[k] is not None):
                it[k] = _scale_points_about_center(it[k], cx, cy, z)


def _scale_mapped_items(mapped_items, sx, sy):
    out = []
    for it in mapped_items:
        jt = dict(it)
        for k in ('mapped', 'mapped_projected', 'hull_t', 'tgt_pts'):
            if k in jt and jt[k] is not None:
                P = np.asarray(jt[k], dtype=np.float64).reshape(-1, 2).copy()
                if len(P) > 0:
                    P[:, 0] *= float(sx)
                    P[:, 1] *= float(sy)
                jt[k] = P
        out.append(jt)
    return out


def _parse_letter_or_index_spec(spec, letters, edge_start=0):
    s = str(spec or "").strip()
    off = set()
    abs_idx = set()
    letter_set = set()
    if not s:
        return off, abs_idx, letter_set

    toks = [t.strip() for t in s.replace(";", ",").split(",") if t.strip()]
    for tok in toks:
        t = tok.replace(" ", "")
        if not t:
            continue

        if t.startswith("@"):
            u = t[1:]
            if "-" in u:
                a, b = u.split("-", 1)
                a = a.lstrip("@")
                b = b.lstrip("@")
                if a.isdigit() and b.isdigit():
                    aa = int(a)
                    bb = int(b)
                    lo, hi = (aa, bb) if aa <= bb else (bb, aa)
                    for v in range(lo, hi + 1):
                        abs_idx.add(int(v))
                continue
            if u.isdigit():
                abs_idx.add(int(u))
            continue

        if "-" in t and t.replace("-", "").isdigit():
            a, b = t.split("-", 1)
            if a.isdigit() and b.isdigit():
                aa = int(a)
                bb = int(b)
                lo, hi = (aa, bb) if aa <= bb else (bb, aa)
                for v in range(lo, hi + 1):
                    off.add(int(v))
                continue

        if t.isdigit():
            off.add(int(t))
            continue

        for ch in t:
            if ch.isalpha():
                letter_set.add(ch.lower())

    return off, abs_idx, letter_set


def _slot_selected(off_cur, idx_cur, ch_cur, off_set, abs_set, letter_set):
    if int(off_cur) in off_set:
        return True
    if int(idx_cur) in abs_set:
        return True
    if str(ch_cur).lower() in letter_set:
        return True
    return False


def _fit_straight_bisector_from_two_masks(mask_i, mask_j, support_mask):
    mi = np.asarray(mask_i, dtype=bool) & np.asarray(support_mask, dtype=bool)
    mj = np.asarray(mask_j, dtype=bool) & np.asarray(support_mask, dtype=bool)
    yi, xi = np.where(mi)
    yj, xj = np.where(mj)
    if len(xi) < 3 or len(xj) < 3:
        return None
    ci = np.array([float(np.mean(xi)), float(np.mean(yi))], dtype=np.float64)
    cj = np.array([float(np.mean(xj)), float(np.mean(yj))], dtype=np.float64)
    v = cj - ci
    nv = float(np.linalg.norm(v))
    if nv < 1e-8:
        return None
    u = v / nv
    m = 0.5 * (ci + cj)
    return m, u, ci, cj


def _split_pair_mask_by_straight_bisector(pair_mask, m, u):
    H, W = pair_mask.shape
    YY, XX = np.indices((H, W), dtype=np.float64)
    side = (XX - float(m[0])) * float(u[0]) + (YY - float(m[1])) * float(u[1])
    left = np.asarray(pair_mask, dtype=bool) & (side <= 0.0)
    right = np.asarray(pair_mask, dtype=bool) & (~left)
    return left, right, side



def _graph_components_nodes(n_nodes, edges):
    adj = [[] for _ in range(n_nodes)]
    for a, b in edges:
        a = int(a); b = int(b)
        if 0 <= a < n_nodes and 0 <= b < n_nodes and a != b:
            adj[a].append(b)
            adj[b].append(a)
    vis = np.zeros((n_nodes,), dtype=bool)
    comps = []
    for s in range(n_nodes):
        if vis[s] or len(adj[s]) == 0:
            continue
        q = [s]
        vis[s] = True
        out = []
        while q:
            u = q.pop()
            out.append(u)
            for v in adj[u]:
                if not vis[v]:
                    vis[v] = True
                    q.append(v)
        comps.append(out)
    return comps, adj


def _edge_outside_by_sampling(P, edges, inside, n_samples=13, margin_px=0.35, outline_mask=None, outline_thr=0.7):
    H, W = inside.shape
    ts = np.linspace(0.0, 1.0, max(2, int(n_samples)))
    flags = np.zeros((len(edges),), dtype=bool)

    use_outline = outline_mask is not None
    if use_outline:
        om = np.asarray(outline_mask, dtype=np.float32)
        if om.ndim == 3:
            om = om[..., 0]
        if om.shape != inside.shape:
            use_outline = False
    if not use_outline:
        din = ndi.distance_transform_edt(np.asarray(inside, dtype=bool))
        dout = ndi.distance_transform_edt(~np.asarray(inside, dtype=bool))
        signed = din - dout
        thr = -float(max(0.0, margin_px))

    for ei, (a, b) in enumerate(edges):
        pa = P[int(a)]
        pb = P[int(b)]
        hit = False
        min_s = 1e9
        for t in ts:
            q = (1.0 - t) * pa + t * pb
            xj = int(np.clip(round(q[0]), 0, W - 1))
            yj = int(np.clip(round(q[1]), 0, H - 1))
            if use_outline:
                if float(om[yj, xj]) > float(outline_thr):
                    hit = True
                    break
            else:
                sv = float(signed[yj, xj])
                if sv < min_s:
                    min_s = sv
        if use_outline:
            flags[ei] = bool(hit)
        else:
            flags[ei] = bool(min_s < thr)
    return flags


def _polyline_length(X):
    X = np.asarray(X, dtype=np.float64).reshape(-1, 2)
    if len(X) < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(X[1:] - X[:-1], axis=1)))


def _resample_polyline_open(X, step=1.5):
    X = np.asarray(X, dtype=np.float64).reshape(-1, 2)
    if len(X) <= 1:
        return X.copy()
    seg = np.linalg.norm(X[1:] - X[:-1], axis=1)
    L = float(np.sum(seg))
    if L < 1e-9:
        return np.asarray([X[0], X[-1]], dtype=np.float64)
    n = max(2, int(np.ceil(L / max(1e-6, float(step)))) + 1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    ts = np.linspace(0.0, L, n)
    out = []
    for t in ts:
        i = int(np.searchsorted(cum, t, side="right") - 1)
        i = max(0, min(i, len(seg) - 1))
        l = float(seg[i])
        if l < 1e-12:
            out.append(X[i].copy())
            continue
        u = (t - cum[i]) / l
        out.append((1.0 - u) * X[i] + u * X[i + 1])
    return np.asarray(out, dtype=np.float64)


def _resample_polyline_open_to_n(X, n_out):
    X = np.asarray(X, dtype=np.float64).reshape(-1, 2)
    if len(X) <= 1:
        return X.copy()
    n = max(2, int(n_out))
    seg = np.linalg.norm(X[1:] - X[:-1], axis=1)
    L = float(np.sum(seg))
    if L < 1e-9:
        return np.asarray([X[0], X[-1]], dtype=np.float64)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    ts = np.linspace(0.0, L, n)
    out = []
    for t in ts:
        i = int(np.searchsorted(cum, t, side="right") - 1)
        i = max(0, min(i, len(seg) - 1))
        l = float(seg[i])
        if l < 1e-12:
            out.append(X[i].copy())
            continue
        u = (t - cum[i]) / l
        out.append((1.0 - u) * X[i] + u * X[i + 1])
    return np.asarray(out, dtype=np.float64)


def _smooth_polyline_open_keep_ends(X, n_iter=1):
    X = np.asarray(X, dtype=np.float64).reshape(-1, 2)
    if len(X) <= 2:
        return X.copy()
    Y = X.copy()
    iters = max(0, int(n_iter))
    for _ in range(iters):
        Z = Y.copy()
        Z[1:-1] = 0.25 * Y[:-2] + 0.5 * Y[1:-1] + 0.25 * Y[2:]
        Y = Z
    return Y


def _smooth_polyline_closed(X, n_iter=1):
    X = np.asarray(X, dtype=np.float64).reshape(-1, 2)
    if len(X) <= 2:
        return X.copy()
    Y = X.copy()
    iters = max(0, int(n_iter))
    for _ in range(iters):
        Z = Y.copy()
        Z = 0.25 * np.roll(Y, 1, axis=0) + 0.5 * Y + 0.25 * np.roll(Y, -1, axis=0)
        Y = Z
    return Y


def _extract_main_mask_contour_xy(inside):
    conts = measure.find_contours(inside.astype(np.uint8), level=0.5)
    if len(conts) == 0:
        return np.zeros((0, 2), dtype=np.float64)
    c = max(conts, key=lambda z: float(len(z)))
    return np.stack([c[:, 1], c[:, 0]], axis=1).astype(np.float64)


def _boundary_arc_between_anchors(contour_xy, p0, p1):
    C = np.asarray(contour_xy, dtype=np.float64).reshape(-1, 2)
    if len(C) < 3:
        return np.zeros((0, 2), dtype=np.float64)
    d0 = np.sum((C - np.asarray(p0, dtype=np.float64).reshape(1, 2)) ** 2, axis=1)
    d1 = np.sum((C - np.asarray(p1, dtype=np.float64).reshape(1, 2)) ** 2, axis=1)
    i0 = int(np.argmin(d0))
    i1 = int(np.argmin(d1))
    if i0 == i1:
        return np.asarray([C[i0], C[i1]], dtype=np.float64)

    if i0 < i1:
        a = C[i0:i1 + 1]
        b = np.concatenate([C[i1:], C[:i0 + 1]], axis=0)
    else:
        a = C[i1:i0 + 1][::-1]
        b = np.concatenate([C[i0:], C[:i1 + 1]], axis=0)[::-1]
    return a if _polyline_length(a) <= _polyline_length(b) else b


def _boundary_arc_between_anchors_scored(contour_xy, p0, p1, outside_pts, length_weight=0.1):
    C = np.asarray(contour_xy, dtype=np.float64).reshape(-1, 2)
    Q = np.asarray(outside_pts, dtype=np.float64).reshape(-1, 2)
    dbg = {
        "mode": "outside_fit_score",
        "candidate_scores": [],
        "selected": -1,
    }
    if len(C) < 3:
        dbg["blocked_reason"] = "contour_too_short"
        return np.zeros((0, 2), dtype=np.float64), dbg
    if len(Q) == 0:
        dbg["fallback_reason"] = "no_outside_points"
        arc = _boundary_arc_between_anchors(C, p0, p1)
        dbg["mode"] = "shorter_arc_fallback"
        dbg["selected"] = 0 if len(arc) > 0 else -1
        return arc, dbg

    d0 = np.sum((C - np.asarray(p0, dtype=np.float64).reshape(1, 2)) ** 2, axis=1)
    d1 = np.sum((C - np.asarray(p1, dtype=np.float64).reshape(1, 2)) ** 2, axis=1)
    i0 = int(np.argmin(d0))
    i1 = int(np.argmin(d1))
    if i0 == i1:
        arc = np.asarray([C[i0], C[i1]], dtype=np.float64)
        fit_mean = float(np.mean(np.sqrt(_nearest_sqdist(Q, arc))))
        dbg["candidate_scores"].append({
            "candidate_index": 0,
            "arc_len": float(_polyline_length(arc)),
            "outside_fit_mean": fit_mean,
            "score": fit_mean,
        })
        dbg["selected"] = 0
        return arc, dbg

    if i0 < i1:
        cand_a = C[i0:i1 + 1]
        cand_b = np.concatenate([C[i1:], C[:i0 + 1]], axis=0)
    else:
        cand_a = C[i1:i0 + 1][::-1]
        cand_b = np.concatenate([C[i0:], C[:i1 + 1]], axis=0)[::-1]

    candidates = [cand_a, cand_b]
    best_idx = -1
    best_score = None
    for ci, arc in enumerate(candidates):
        arc_len = float(_polyline_length(arc))
        fit_mean = float(np.mean(np.sqrt(_nearest_sqdist(Q, arc))))
        score = float(fit_mean + float(length_weight) * arc_len)
        dbg["candidate_scores"].append({
            "candidate_index": int(ci),
            "arc_len": arc_len,
            "outside_fit_mean": fit_mean,
            "score": score,
        })
        if best_score is None or score < best_score:
            best_score = score
            best_idx = int(ci)
    dbg["selected"] = int(best_idx)
    return candidates[best_idx], dbg



def _closed_loop_boundary_reroute(P, edges, inside, sample_step=1.5, post_resample=True, outline_mask=None, outline_thr=0.7, score_by_outside_fit=False):
    P = np.asarray(P, dtype=np.float64).reshape(-1, 2)
    E = [(int(a), int(b)) for a, b in edges if int(a) != int(b)]
    dbg = {
        "applied": False,
        "outside_edges": [],
        "outside_edges_raw": [],
        "anchors": [],
        "boundary_arcs": [],
        "edge_outside_flags": [],
        "seed_points": P.copy().tolist(),
        "seed_edges": [[int(a), int(b)] for a, b in E],
        "blocked_reason": "",
        "gate_stats": {},
        "reroute_components": [],
        "replaced_node_ids": [],
        "replaced_edges": [],
        "arc_selector_mode": "shorter_arc",
    }
    if len(P) < 2 or len(E) < 1:
        dbg['blocked_reason'] = 'too_few_points_or_edges'
        dbg['gate_stats'] = {'n_points': int(len(P)), 'n_edges': int(len(E))}
        return P, E, dbg

    outside = _edge_outside_by_sampling(
        P, E, inside,
        n_samples=13,
        margin_px=0.35,
        outline_mask=outline_mask,
        outline_thr=outline_thr,
    )
    dbg["edge_outside_flags"] = [bool(x) for x in outside.tolist()]
    dbg["outside_edges_raw"] = [[int(E[i][0]), int(E[i][1])] for i, f in enumerate(dbg["edge_outside_flags"]) if bool(f)]

    if len(dbg["outside_edges_raw"]) == 0:
        dbg['blocked_reason'] = 'no_outside_edge_by_gray_rule'
        dbg['gate_stats'] = {'raw_outside_edges': 0}
        return P, E, dbg

    contour = _extract_main_mask_contour_xy(inside)
    if len(contour) < 3:
        dbg['blocked_reason'] = 'mask_contour_too_short'
        dbg['gate_stats'] = {'contour_points': int(len(contour)), 'raw_outside_edges': int(len(dbg['outside_edges_raw']))}
        return P, E, dbg

    # smooth contour before arc extraction to suppress boundary zig-zag at source
    contour_sm = _smooth_polyline_closed(contour, n_iter=1)

    edge_adj = _build_edge_adjacency(E)
    out_comps = _connected_components_edge(outside, edge_adj)
    if len(out_comps) == 0:
        dbg['blocked_reason'] = 'no_outside_edge_components'
        dbg['gate_stats'] = {'raw_outside_edges': int(len(dbg['outside_edges_raw'])), 'outside_comp_count': 0}
        return P, E, dbg

    P_new = P.copy()
    drop = set()
    add = []
    anchor_fail = 0
    arc_fail = 0

    for cc in out_comps:
        node_set = sorted(set(_chain_nodes_from_edges(cc, E)))
        if len(node_set) < 2:
            anchor_fail += 1
            continue

        # Prefer endpoint-like anchors in outside subgraph; otherwise fall back to farthest pair.
        deg_out = {i: 0 for i in node_set}
        for ei in cc:
            a, b = E[int(ei)]
            if a in deg_out:
                deg_out[a] += 1
            if b in deg_out:
                deg_out[b] += 1
        cand = [i for i in node_set if deg_out[i] == 1]
        if len(cand) >= 2:
            best = None
            bestd = -1.0
            for i in range(len(cand)):
                for j in range(i + 1, len(cand)):
                    a0 = int(cand[i]); a1 = int(cand[j])
                    d = float(np.linalg.norm(P_new[a0] - P_new[a1]))
                    if d > bestd:
                        bestd = d
                        best = (a0, a1)
            a0, a1 = best
        else:
            best = None
            bestd = -1.0
            for i in range(len(node_set)):
                for j in range(i + 1, len(node_set)):
                    u = int(node_set[i]); v = int(node_set[j])
                    d = float(np.linalg.norm(P_new[u] - P_new[v]))
                    if d > bestd:
                        bestd = d
                        best = (u, v)
            if best is None:
                anchor_fail += 1
                continue
            a0, a1 = best

        if bool(score_by_outside_fit):
            outside_pts = P_new[np.asarray(node_set, dtype=np.int32)]
            arc, arc_score_dbg = _boundary_arc_between_anchors_scored(contour_sm, P_new[a0], P_new[a1], outside_pts)
            dbg["arc_selector_mode"] = "outside_fit_score"
        else:
            arc = _boundary_arc_between_anchors(contour_sm, P_new[a0], P_new[a1])
            arc_score_dbg = {"mode": "shorter_arc"}
        if len(arc) < 2:
            arc_fail += 1
            continue
        arc_rs = _resample_polyline_open(arc, step=float(max(0.8, sample_step)))
        if len(arc_rs) < 2:
            arc_fail += 1
            continue
        # Smooth boundary arc first, then rebuild a full anchor-to-anchor path and resample by arc-length.
        pre_n = int(len(arc_rs))
        arc_rs = _smooth_polyline_open_keep_ends(arc_rs, n_iter=1)
        anchor_path = np.vstack([
            P_new[int(a0)].reshape(1, 2),
            arc_rs[1:-1],
            P_new[int(a1)].reshape(1, 2),
        ])
        arc_rs = _resample_polyline_open_to_n(anchor_path, pre_n)

        if bool(post_resample):
            # Use replaced-node count as target and keep anchor-to-anchor arc-length spacing as uniform as possible.
            replaced_n = int(len(node_set))
            target_n = max(3, int(replaced_n))
            arc_rs = _resample_polyline_open_to_n(arc_rs, target_n)

        comp_edges = []
        for ei in cc:
            x, y = E[int(ei)]
            k = (min(int(x), int(y)), max(int(x), int(y)))
            drop.add(k)
            dbg["outside_edges"].append([int(x), int(y)])
            comp_edges.append([int(x), int(y)])

        dbg["anchors"].append([int(a0), int(a1)])
        dbg["boundary_arcs"].append(arc_rs.tolist())

        mids = arc_rs[1:-1]
        prev = int(a0)
        comp_new_node_ids = []
        comp_added_edges = []
        path_nodes = [int(a0)]
        for q in mids:
            P_new = np.vstack([P_new, np.asarray(q, dtype=np.float64).reshape(1, 2)])
            nid = int(len(P_new) - 1)
            add.append((prev, nid))
            comp_added_edges.append([int(prev), int(nid)])
            comp_new_node_ids.append(int(nid))
            path_nodes.append(int(nid))
            prev = nid
        add.append((prev, int(a1)))
        comp_added_edges.append([int(prev), int(a1)])
        path_nodes.append(int(a1))

        dbg["reroute_components"].append({
            "outside_edge_indices": [int(v) for v in cc],
            "outside_edges": comp_edges,
            "outside_node_ids": [int(v) for v in node_set],
            "anchor_node_ids": [int(a0), int(a1)],
            "added_node_ids": comp_new_node_ids,
            "added_edges": comp_added_edges,
            "reroute_path_node_ids": path_nodes,
            "arc_score_debug": arc_score_dbg,
        })

    if len(add) == 0:
        dbg['blocked_reason'] = 'no_component_passed_anchor_or_arc_checks'
        dbg['gate_stats'] = {
            'outside_comp_count': int(len(out_comps)),
            'raw_outside_edges': int(len(dbg.get('outside_edges_raw', []))),
            'accepted_components': int(len(dbg.get('anchors', []))),
            'anchor_fail': int(anchor_fail),
            'arc_fail': int(arc_fail),
        }
        return P, E, dbg

    keep = []
    for a, b in E:
        k = (min(int(a), int(b)), max(int(a), int(b)))
        if k in drop:
            continue
        keep.append((int(a), int(b)))
    keep.extend([(int(a), int(b)) for a, b in add if int(a) != int(b)])

    # Compact point array so replaced old nodes that are no longer referenced do not survive as orphan points.
    used_nodes = sorted({int(v) for e in keep for v in e})
    if len(used_nodes) == 0:
        dbg['blocked_reason'] = 'reroute_compaction_removed_all_nodes'
        dbg['gate_stats'] = {
            'outside_comp_count': int(len(out_comps)),
            'raw_outside_edges': int(len(dbg.get('outside_edges_raw', []))),
            'accepted_components': int(len(dbg.get('anchors', []))),
            'new_edges_added': int(len(add)),
            'anchor_fail': int(anchor_fail),
            'arc_fail': int(arc_fail),
        }
        return P, E, dbg

    old2new = {int(old_i): int(new_i) for new_i, old_i in enumerate(used_nodes)}
    P_compact = np.asarray(P_new, dtype=np.float64)[np.asarray(used_nodes, dtype=np.int32)].copy()
    keep_compact = [(int(old2new[int(a)]), int(old2new[int(b)])) for a, b in keep if int(a) in old2new and int(b) in old2new and int(old2new[int(a)]) != int(old2new[int(b)])]

    def _remap_node_list(vals):
        out = []
        for v in vals:
            iv = int(v)
            if iv in old2new:
                out.append(int(old2new[iv]))
        return out

    dbg["applied"] = True
    dbg["replaced_node_ids"] = sorted(set(int(v) for rec in dbg.get("reroute_components", []) for v in rec.get("outside_node_ids", [])))
    dbg["replaced_edges"] = sorted({
        (min(int(e[0]), int(e[1])), max(int(e[0]), int(e[1])))
        for rec in dbg.get("reroute_components", [])
        for e in rec.get("outside_edges", [])
        if isinstance(e, (list, tuple)) and len(e) == 2
    })
    dbg["replaced_edges"] = [[int(a), int(b)] for (a, b) in dbg["replaced_edges"]]
    dbg['compacted_point_count'] = int(len(P_compact))
    dbg['compacted_edge_count'] = int(len(keep_compact))
    dbg['compacted_removed_orphan_node_count'] = int(len(P_new) - len(P_compact))
    for rec in dbg.get("reroute_components", []):
        rec["outside_node_ids_compact"] = _remap_node_list(rec.get("outside_node_ids", []))
        rec["anchor_node_ids_compact"] = _remap_node_list(rec.get("anchor_node_ids", []))
        rec["added_node_ids_compact"] = _remap_node_list(rec.get("added_node_ids", []))
        rec["reroute_path_node_ids_compact"] = _remap_node_list(rec.get("reroute_path_node_ids", []))
    dbg['gate_stats'] = {
        'outside_comp_count': int(len(out_comps)),
        'raw_outside_edges': int(len(dbg.get('outside_edges_raw', []))),
        'accepted_components': int(len(dbg.get('anchors', []))),
        'new_edges_added': int(len(add)),
        'anchor_fail': int(anchor_fail),
        'arc_fail': int(arc_fail),
        'compacted_point_count': int(len(P_compact)),
        'compacted_removed_orphan_node_count': int(len(P_new) - len(P_compact)),
    }
    return np.asarray(P_compact, dtype=np.float64), keep_compact, dbg

def main():
    args = parse_args()
    input_png = Path(args.input_png).resolve()

    hull_hybrid_raw = str(getattr(args, 'hull_hybrid', '') or '')
    hull_hybrid_enabled = hull_hybrid_raw != ''
    hull_hybrid_legacy = hull_hybrid_raw == '__all__'
    hull_hybrid_off = set()
    hull_hybrid_abs = set()
    hull_hybrid_letters = set()
    if not input_png.exists():
        raise FileNotFoundError(f'input png not found: {input_png}')

    target_npz = resolve_target_npz(args.target_npz, input_png)
    if target_npz is None or (not Path(target_npz).exists()):
        raise FileNotFoundError('cannot resolve target npz (topo/topo_recovered/target_cloud fallback failed); please pass --target-npz')
    target_npz = Path(target_npz).resolve()
    if target_npz.name.startswith('target_cloud_'):
        raise RuntimeError(f'resolved to {target_npz.name} but topo recovery did not succeed; please run recover_topo_from_target_cloud.py first')

    std_dir = Path(args.std_dir).resolve()
    if not std_dir.exists():
        raise FileNotFoundError(f'std dir not found: {std_dir}')

    out_dir = Path(args.out_dir).resolve() if args.out_dir else (input_png.parent / 'auto_upscale_hull_align')
    out_dir.mkdir(parents=True, exist_ok=True)

    zt = np.load(target_npz, allow_pickle=True)
    if 'W' not in zt.files or 'H' not in zt.files:
        raise KeyError('target npz missing W/H')
    W = int(np.array(zt['W']).item())
    H = int(np.array(zt['H']).item())

    source_mask_size = Image.open(input_png).size
    prepared_input_png = prepare_input_mask(
        input_png,
        out_dir,
        int(source_mask_size[0]),
        int(source_mask_size[1]),
        int(args.mask_thresh),
        float(args.mask_content_scale),
    )
    pipeline_input_png = prepared_input_png
    sdf_info = {'enabled': bool(args.sdf_upscale_first), 'used': False}
    if bool(args.sdf_upscale_first):
        out_mask, sdf_dir, sdf_log = run_sdf_upscale_preprocess(
            prepared_input_png,
            out_dir,
            iters=int(args.sdf_upscale_iters),
            work_res=int(args.sdf_work_res),
        )
        pipeline_input_png = out_mask
        sdf_info = {
            'enabled': True,
            'used': True,
            'input': str(input_png),
            'output_mask': str(out_mask),
            'work_dir': str(sdf_dir),
            'iters': int(args.sdf_upscale_iters),
            'work_res': int(args.sdf_work_res),
        }

    # upscale/resize input to target canvas size
    src_img = Image.open(pipeline_input_png).convert('RGB')
    if src_img.size != (W, H):
        up_img = src_img.resize((W, H), Image.Resampling.BICUBIC)
    else:
        up_img = src_img.copy()
    up_path = out_dir / '0_upscaled_input.png'
    up_img.save(up_path)

    fit_mask_image = Image.open(pipeline_input_png).convert('L').resize((W, H), Image.Resampling.NEAREST)
    fit_mask_rgb = np.repeat(np.asarray(fit_mask_image, dtype=np.uint8)[..., None], 3, axis=2)
    fit_inside_mask = _build_inside_mask(fit_mask_rgb, int(args.mask_thresh))
    graph_arap_config = GraphArapConfig(
        iterations=int(args.graph_arap_iters),
        samples_per_edge=int(args.graph_arap_samples_per_edge),
        data_weight=float(args.graph_arap_data_weight),
        landmark_weight=float(args.graph_arap_landmark_weight),
        correspondence_weight=float(args.graph_arap_correspondence_weight),
        arap_weight=float(args.graph_arap_rigidity_weight),
        laplacian_weight=float(args.graph_arap_laplacian_weight),
        position_weight=float(args.graph_arap_position_weight),
        max_step_px=float(args.graph_arap_max_step_px),
        trim_quantile=float(args.graph_arap_trim_quantile),
        inside_margin_px=float(args.graph_arap_inside_margin_px),
        allow_reflection=bool(args.graph_arap_allow_reflection),
        angle_step_deg=float(args.graph_arap_angle_step_deg),
    )

    letters = list(args.letters)
    passthrough_off, passthrough_abs, passthrough_letters = _parse_letter_or_index_spec(
        str(getattr(args, 'passthrough_letters', '') or ''),
        letters,
        edge_start=int(args.edge_start),
    )
    if hull_hybrid_enabled and (not hull_hybrid_legacy):
        hull_hybrid_off, hull_hybrid_abs, hull_hybrid_letters = _parse_letter_or_index_spec(
            hull_hybrid_raw,
            letters,
            edge_start=int(args.edge_start),
        )
    concave_tps_off, concave_tps_abs, concave_tps_letters = _parse_letter_or_index_spec(
        str(getattr(args, 'concave_tps_letters', '') or ''),
        letters,
        edge_start=int(args.edge_start),
    )
    mvc_off, mvc_abs, mvc_letters = _parse_letter_or_index_spec(
        str(getattr(args, 'mvc', '') or ''),
        letters,
        edge_start=int(args.edge_start),
    )
    drop_single_chain_no_head_raw = str(getattr(args, 'drop_outside_single_chain_no_head', '') or '')
    drop_single_chain_no_head_all = drop_single_chain_no_head_raw == '__all__'
    drop_single_chain_no_head_off, drop_single_chain_no_head_abs, drop_single_chain_no_head_letters = _parse_letter_or_index_spec(
        '' if drop_single_chain_no_head_all else drop_single_chain_no_head_raw,
        letters,
        edge_start=int(args.edge_start),
    )
    tail_detect_letters = set(ch.lower() for ch in str(getattr(args, 'tail_detect', '') or '') if ch.isalpha())
    tail_payload = _load_tail_detect_payload(str(getattr(args, 'tail_detect_payload', '') or ''))
    report = []
    mapped_items = []
    trocr_enc = None
    if bool(args.e_trocr_refine) and str(args.e_trocr_path).strip():
        trocr_enc = _load_trocr_encoder(str(args.e_trocr_path).strip(), device=str(args.e_trocr_device))

    # precompute target hulls for requested letter slots (used by i/l anti-intrusion angle tweak)
    slot_hulls = {}
    slot_strokes = {}
    for off, _ch in enumerate(letters):
        idx = int(args.edge_start) + off
        key = f'skel_P_edge_{idx:03d}'
        if key in zt.files:
            pts = np.asarray(zt[key], dtype=np.float64).reshape(-1, 2)
            hi = convex_hull_idx(pts)
            if len(hi) >= 3:
                slot_hulls[idx] = pts[hi]

    # precompute per-slot enclosed domains and stroke masks from target skeleton graph
    slot_domains = {}
    for off, _ch in enumerate(letters):
        idx = int(args.edge_start) + off
        pk = f'skel_P_edge_{idx:03d}'
        gk = f'skel_G_edge_{idx:03d}'
        if (pk in zt.files) and (gk in zt.files):
            p0 = np.asarray(zt[pk], dtype=np.float64).reshape(-1, 2)
            ge0 = np.asarray(zt[gk], dtype=np.int32).reshape(-1, 2)
            e0 = [(int(a), int(b)) for a,b in ge0 if 0 <= a < len(p0) and 0 <= b < len(p0) and a != b]
            if len(e0) > 0:
                slot_domains[idx] = _make_enclosed_domain(p0, e0, W, H, line_w=2)
                slot_strokes[idx] = _make_stroke_mask(p0, e0, W, H, line_w=2)

    # stage-1 mapping
    for off, ch in enumerate(letters):
        idx = int(args.edge_start) + off
        key = f'skel_P_edge_{idx:03d}'
        if key not in zt.files:
            report.append({'char': ch, 'status': f'skip_missing_{key}'})
            continue
        tgt = np.asarray(zt[key], dtype=np.float64).reshape(-1, 2)

        if _slot_selected(off, idx, ch, passthrough_off, passthrough_abs, passthrough_letters):
            gk = f'skel_G_edge_{idx:03d}'
            if gk in zt.files:
                ge = np.asarray(zt[gk], dtype=np.int32).reshape(-1, 2)
                edges = [(int(a), int(b)) for a, b in ge if 0 <= a < len(tgt) and 0 <= b < len(tgt) and a != b]
            else:
                edges = []
            mapped = tgt.copy()
            hull_t = tgt[convex_hull_idx(tgt)] if len(tgt) > 0 else np.zeros((0,2),dtype=np.float64)

            item = {'char': ch, 'idx': idx, 'edges': edges, 'mapped': mapped, 'hull_t': hull_t, 'src_kind': 'target_passthrough', 'std_npz': '', 'fallback': 0, 'tgt_pts': tgt, 'tgt_edges': edges, 'src_pre': mapped.copy(), 'src_edges': list(edges), 'mapped_rad': mapped.copy()}
            # For i passthrough, keep geometry but use STANDARD i skeleton as 6i spacing/profile reference.
            if ch.lower() == 'i':
                std_i = find_std_npz(std_dir, 'i')
                if std_i is not None:
                    try:
                        zsi = np.load(std_i, allow_pickle=True)
                        if 'skel_xy' in zsi.files:
                            vP = np.asarray(zsi['skel_xy'], dtype=np.float64).reshape(-1, 2)
                            # Convert standard glyph coords (y-up) to image-like coords (y-down) for 6i reference profile.
                            if len(vP) > 0:
                                vP = vP.copy()
                                vP[:, 1] = -vP[:, 1]
                            if 'skel_strokes' in zsi.files:
                                vE = iter_edges_from_strokes(zsi['skel_strokes'], len(vP))
                            else:
                                vE = [(i, i + 1) for i in range(max(0, len(vP) - 1))]
                            item['il_virtual_ref_pts'] = vP
                            item['il_virtual_ref_edges'] = vE
                            item['std_npz'] = str(std_i)
                    except Exception:
                        pass
            mapped_items.append(item)
            continue

        std_npz = find_std_npz(std_dir, ch)
        if std_npz is None:
            report.append({'char': ch, 'status': 'skip_missing_std_npz'})
            continue

        zs = np.load(std_npz, allow_pickle=True)
        src_kind = 'skel'
        if 'joint_xy' in zs.files and 'graph_edges' in zs.files:
            src = np.asarray(zs['joint_xy'], dtype=np.float64).reshape(-1, 2)
            ge = np.asarray(zs['graph_edges'], dtype=np.int32).reshape(-1, 2)
            edges = [(int(a), int(b)) for a, b in ge if 0 <= a < len(src) and 0 <= b < len(src) and a != b]
            src_kind = 'joint_graph'
        else:
            if 'skel_xy' not in zs.files:
                report.append({'char': ch, 'status': 'skip_missing_skel_xy'})
                continue
            src = np.asarray(zs['skel_xy'], dtype=np.float64).reshape(-1, 2)
            if 'skel_strokes' in zs.files:
                edges = iter_edges_from_strokes(zs['skel_strokes'], len(src))
            else:
                edges = []

        gk=f'skel_G_edge_{idx:03d}'
        tgt_edges=[]
        if gk in zt.files:
            ge_t=np.asarray(zt[gk],dtype=np.int32).reshape(-1,2)
            tgt_edges=[(int(a),int(b)) for a,b in ge_t if 0<=a<len(tgt) and 0<=b<len(tgt) and a!=b]

        # optional external tail trim for fitting only (from region_partition payload)
        tgt_fit = tgt
        tgt_edges_fit = list(tgt_edges)
        tail_fit_info = {'enabled': bool(ch.lower() in tail_detect_letters), 'applied': False, 'removed_edges': 0, 'removed_nodes': 0}
        if (ch.lower() in tail_detect_letters) and (len(tgt_edges) > 0):
            pay = tail_payload.get(int(idx), None)
            if pay is not None and bool(pay.get('single_chain_candidate', False)):
                P2, E2, inf2 = _apply_tail_cut_edges_for_fit(tgt, tgt_edges, pay.get('cut_edges', []), pay.get('tail_node_ids', []))
                if bool(inf2.get('applied', False)) and len(P2) >= 3 and len(E2) > 0:
                    tgt_fit = P2
                    tgt_edges_fit = E2
                    tail_fit_info.update(inf2)
                    tail_fit_info['payload_source'] = str(pay.get('source', ''))
                    tail_fit_info['payload_cut_edges'] = int(len(pay.get('cut_edges', [])))

        # For h-like topology (3 endpoints), anchor endpoints first to avoid bad fling-out.
        src_pre = src
        if str(args.fit_mode) == 'legacy' and ch.lower() == 'h' and len(tgt_edges_fit) > 0:
            aw = _endpoint_anchor_warp(src, edges, tgt_fit, tgt_edges_fit)
            if aw is not None:
                src_pre = aw

        rotfit_info = {'used': False, 'theta_deg': 0.0, 'scale': 1.0}
        if bool(args.hull_rotfit_prealign) and len(src_pre) > 0 and len(tgt) > 0:
            src_pre2, rf = _prealign_src_by_rotscale(src_pre, tgt_fit, max_scale=float(args.hull_rotfit_max_scale), angle_step_deg=float(args.hull_rotfit_angle_step_deg))
            src_pre = src_pre2
            rotfit_info = rf

        # Defer i/l placement: keep target skeleton as placeholder until region map stage.
        if str(args.fit_mode) == 'legacy' and bool(args.il_region_line_place) and ch in {'i', 'I', 'l'}:
            mapped = tgt.copy()
            edges_use = tgt_edges if len(tgt_edges) > 0 else edges
            hull_t = tgt_fit[convex_hull_idx(tgt_fit)] if len(tgt_fit) > 0 else np.zeros((0, 2), dtype=np.float64)
            item = {
                'char': ch,
                'idx': idx,
                'edges': edges_use,
                'mapped': mapped,
                'hull_t': hull_t,
                'src_kind': src_kind,
                'std_npz': str(std_npz),
                'fallback': 0,
                'tgt_pts': tgt,
                'tgt_edges': tgt_edges,
                'count_match': bool(len(tgt) == len(mapped)),
                'rotfit': rotfit_info,
                'il_defer_place': True,
                'src_pre': np.asarray(src_pre, dtype=np.float64).reshape(-1, 2).copy(),
                'src_edges': list(edges),
                'mapped_rad': mapped.copy(),
                'tail_fit_info': tail_fit_info,
            }
            if ch in {'i', 'I'}:
                item['il_virtual_ref_pts'] = np.asarray(src_pre, dtype=np.float64).reshape(-1, 2).copy()
                item['il_virtual_ref_edges'] = list(edges)
                if 'skel_strokes' in zs.files:
                    item['il_virtual_ref_strokes'] = np.asarray(zs['skel_strokes'], dtype=np.int32).reshape(-1, 2)
                item['il_keep_ref_direction'] = False
            mapped_items.append(item)
            continue

        mapped = None
        use_concave_tps = _slot_selected(off, idx, ch, concave_tps_off, concave_tps_abs, concave_tps_letters)
        use_mvc = _slot_selected(off, idx, ch, mvc_off, mvc_abs, mvc_letters)
        mapped_rad = None

        if mapped is None:
            if str(args.fit_mode) in {'graph_arap', 'auto'}:
                graph_mapped, graph_info = fit_graph_arap(
                    src_pre,
                    edges,
                    tgt_fit,
                    tgt_edges_fit,
                    inside_mask=fit_inside_mask,
                    config=graph_arap_config,
                )
                hull_t = tgt_fit[convex_hull_idx(tgt_fit)] if len(tgt_fit) > 0 else np.zeros((0, 2), dtype=np.float64)
                mapped_rad, _, fb_rad = map_by_hull(src_pre, tgt_fit)
                fallback = int(fb_rad)
                if str(args.fit_mode) == 'graph_arap':
                    mapped = graph_mapped
                    pick_name = 'graph_arap'
                    pick_dbg = graph_info
                else:
                    mapped_tps, _, fb_tps = map_by_hull_tps(
                        src_pre,
                        tgt_fit,
                        use_concave=use_concave_tps,
                        src_edges=edges,
                        tgt_edges=tgt_edges_fit,
                    )
                    candidates = {
                        'graph_arap': (graph_mapped, graph_info.get('metrics', {})),
                        'tps': (
                            mapped_tps,
                            evaluate_graph_fit(mapped_tps, edges, tgt_fit, tgt_edges_fit, src_pre, fit_inside_mask),
                        ),
                        'radial': (
                            mapped_rad,
                            evaluate_graph_fit(mapped_rad, edges, tgt_fit, tgt_edges_fit, src_pre, fit_inside_mask),
                        ),
                    }
                    pick_name = min(candidates, key=lambda name: float(candidates[name][1].get('score', np.inf)))
                    mapped = np.asarray(candidates[pick_name][0], dtype=np.float64).reshape(-1, 2)
                    pick_dbg = {
                        'mode': 'auto',
                        'selected': pick_name,
                        'candidates': {name: metrics for name, (_points, metrics) in candidates.items()},
                        'graph_arap': graph_info,
                    }
                    fallback += int(fb_tps)
            elif bool(use_mvc):
                mapped, hull_t, fallback = map_by_hull_tps(src_pre, tgt_fit, use_concave=use_concave_tps, src_edges=edges, tgt_edges=tgt_edges_fit)
                mapped_rad, _, _ = map_by_hull(src_pre, tgt_fit)
                pick_name = 'mvc'
                pick_dbg = {'mode': 'mvc'}
            elif bool(args.hull_auto_select):
                # Evaluate both pure variants on the same source, then pick lower geometric risk.
                mapped_rad, hull_t, fb_rad = map_by_hull(src_pre, tgt_fit)
                mapped_tps, hull_t, fb_tps = map_by_hull_tps(src_pre, tgt_fit, use_concave=use_concave_tps, src_edges=edges, tgt_edges=tgt_edges_fit)
                mapped, pick_name, pick_dbg = _hull_auto_pick(
                    mapped_rad, mapped_tps, tgt_fit, edges, cross_w=250.0
                )
                fallback = int(fb_rad) + int(fb_tps)
            elif bool(hull_hybrid_enabled):
                mapped_rad, hull_t, fb_rad = map_by_hull(src_pre, tgt_fit)
                if hull_hybrid_legacy:
                    if bool(use_concave_tps):
                        # Match 1c panel-4 exactly: convex-hull baseline + centroid-ray projection to target concave boundary.
                        mapped_base, hull_t, fb_base = map_by_hull(src_pre, tgt_fit)
                        poly_c, _info_c = _concave_outline_from_skeleton_graph(tgt_fit, tgt_edges_fit)
                        if len(poly_c) >= 3:
                            mapped = _map_points_to_poly_boundary_by_centroid_rays(mapped_base, poly_c)
                            hull_t = np.asarray(poly_c, dtype=np.float64).reshape(-1, 2)
                            fb_tps = int(fb_base)
                            pick_name = 'hybrid_panel4_rays'
                            pick_dbg = {'mode': 'hybrid_panel4_rays'}
                        else:
                            mapped, hull_t, fb_tps = map_by_hull_tps(src_pre, tgt_fit, use_concave=True, src_edges=edges, tgt_edges=tgt_edges_fit)
                            pick_name = 'hybrid_panel4_fallback_tps'
                            pick_dbg = {'mode': 'hybrid_panel4_fallback_tps'}
                    else:
                        # Legacy behavior: radial baseline, then TPS refine for non-special letters.
                        if ch.lower() in {'e', 'a'}:
                            mapped = mapped_rad.copy()
                            pick_name = 'radial'
                            pick_dbg = {'mode': 'hybrid_ea_radial_only'}
                            fb_tps = 0
                        else:
                            mapped, hull_t, fb_tps = map_by_hull_tps(mapped_rad, tgt_fit, use_concave=False, src_edges=edges, tgt_edges=tgt_edges_fit)
                            pick_name = 'hybrid_tps_refine'
                            pick_dbg = {'mode': 'hybrid'}
                else:
                    # Selective radial mode must affect only listed letters; all others keep the default path.
                    if _slot_selected(off, idx, ch, hull_hybrid_off, hull_hybrid_abs, hull_hybrid_letters):
                        mapped = mapped_rad.copy()
                        pick_name = 'radial'
                        pick_dbg = {'mode': 'hybrid_letters_radial_only', 'letters': ''.join(sorted(hull_hybrid_letters))}
                        fb_tps = 0
                    else:
                        mapped, hull_t, fb_tps = map_by_hull_tps(src_pre, tgt_fit, use_concave=use_concave_tps, src_edges=edges, tgt_edges=tgt_edges_fit)
                        pick_name = 'tps'
                        pick_dbg = {'mode': 'hybrid_letters_default_path', 'letters': ''.join(sorted(hull_hybrid_letters)), 'use_concave_tps': bool(use_concave_tps)}
                fallback = int(fb_rad) + int(fb_tps)
            else:
                mapped, hull_t, fallback = map_by_hull_tps(src_pre, tgt_fit, use_concave=use_concave_tps, src_edges=edges, tgt_edges=tgt_edges_fit)
                mapped_rad, _, _ = map_by_hull(src_pre, tgt_fit)
                pick_name = 'tps'
                pick_dbg = {'mode': 'tps_only'}
        else:
            hull_t=tgt[convex_hull_idx(tgt)] if len(tgt)>0 else np.zeros((0,2),dtype=np.float64)
            fallback=0
            mapped_rad = mapped.copy()
            pick_name = 'preset'
            pick_dbg = {'mode': 'preset'}

        # short-circuit old e raise-refine path; use TrOCR feature refine if enabled.
        if False and ch.lower() == 'e' and len(mapped) > 0 and len(edges) > 0:
            mapped = _refine_e_raise_connection(mapped, edges)
        if False and ch.lower() == 'e' and len(mapped) > 0 and len(edges) > 0 and (trocr_enc is not None):
            mapped = _refine_e_by_trocr_feature(
                mapped, edges,
                ref_src=src_pre, ref_edges=edges,
                trocr_enc=trocr_enc,
                iters=int(args.e_trocr_iters),
                step_px=float(args.e_trocr_step_px),
            )

        if gk in zt.files:
            ge_t=np.asarray(zt[gk],dtype=np.int32).reshape(-1,2)
            tgt_edges=[(int(a),int(b)) for a,b in ge_t if 0<=a<len(tgt) and 0<=b<len(tgt) and a!=b]
        # keep source/template edge topology for readability; target edges are aux only
        mapped_items.append({'char': ch, 'idx': idx, 'edges': edges, 'mapped': mapped, 'hull_t': hull_t, 'src_kind': src_kind, 'std_npz': str(std_npz), 'fallback': int(fallback), 'tgt_pts': tgt, 'tgt_edges': tgt_edges, 'count_match': bool(len(tgt)==len(mapped)), 'rotfit': rotfit_info, 'src_pre': np.asarray(src_pre, dtype=np.float64).reshape(-1, 2).copy(), 'src_edges': list(edges), 'mapped_rad': np.asarray(mapped_rad, dtype=np.float64).reshape(-1, 2).copy(), 'hull_pick': str(pick_name), 'hull_pick_debug': pick_dbg, 'use_concave_tps': bool(use_concave_tps), 'tail_fit_info': tail_fit_info, 'tail_restore': tail_fit_info.get('restore', {'components': []})})

    _apply_skeleton_zoom_to_items(mapped_items, float(args.zoom), W, H)

    # export stage-1 hull-fit skeleton snapshot (after hull mapping + zoom, before any stage-2+ correction)
    stage1_npz = out_dir / '1_hull_fit_skeleton.npz'
    npz1_payload = {
        'W': np.array(W, dtype=np.int32),
        'H': np.array(H, dtype=np.int32),
        'letters': np.array(''.join(letters)),
        'edge_start': np.array(int(args.edge_start), dtype=np.int32),
    }
    for it in mapped_items:
        idx = int(it['idx'])
        P = np.asarray(it.get('mapped', np.zeros((0, 2))), dtype=np.float64).reshape(-1, 2)
        E = np.asarray(it.get('edges', []), dtype=np.int32).reshape(-1, 2)
        npz1_payload[f'skel_P_edge_{idx:03d}'] = P
        npz1_payload[f'skel_G_edge_{idx:03d}'] = E
        npz1_payload[f'skel_char_edge_{idx:03d}'] = np.array(str(it.get('char', '')))
        HULL = np.asarray(it.get('hull_t', np.zeros((0, 2))), dtype=np.float64).reshape(-1, 2)
        if len(HULL) < 3 and len(P) >= 3:
            hi = convex_hull_idx(P)
            HULL = np.asarray(P[hi], dtype=np.float64).reshape(-1, 2)
        npz1_payload[f'hull_P_edge_{idx:03d}'] = HULL
    np.savez_compressed(stage1_npz, **npz1_payload)

    # export stage-1 hull-only snapshot for independent overlay rendering
    stage1_hull_npz = out_dir / '1_hull_fit_hull_only.npz'
    hull_payload = {
        'W': np.array(W, dtype=np.int32),
        'H': np.array(H, dtype=np.int32),
        'letters': np.array(''.join(letters)),
        'edge_start': np.array(int(args.edge_start), dtype=np.int32),
    }
    for it in mapped_items:
        idx = int(it['idx'])
        HULL = np.asarray(it.get('hull_t', np.zeros((0, 2))), dtype=np.float64).reshape(-1, 2)
        if len(HULL) < 3:
            P = np.asarray(it.get('mapped', np.zeros((0, 2))), dtype=np.float64).reshape(-1, 2)
            if len(P) >= 3:
                hi = convex_hull_idx(P)
                HULL = np.asarray(P[hi], dtype=np.float64).reshape(-1, 2)
        hull_payload[f'hull_P_edge_{idx:03d}'] = HULL
        hull_payload[f'skel_char_edge_{idx:03d}'] = np.array(str(it.get('char', '')))
    np.savez_compressed(stage1_hull_npz, **hull_payload)

    # draw stage-1 overlay
    if bool(args.long_chain_viz_enable):
        lc_dir = out_dir / 'letters'
        lc_dir.mkdir(parents=True, exist_ok=True)
        bg_rgb = np.asarray(up_img.convert('RGB'), dtype=np.uint8)
        lc_rows = []
        for it in mapped_items:
            ch = str(it.get('char', ''))
            idx = int(it.get('idx', -1))
            P0 = np.asarray(it.get('tgt_pts', it.get('mapped', [])), dtype=np.float64).reshape(-1, 2)
            E0 = np.asarray(it.get('tgt_edges', it.get('edges', [])), dtype=np.int32).reshape(-1, 2)
            if len(P0) == 0 or len(E0) == 0:
                continue
            out_png = lc_dir / f'0_long_chain_{idx:03d}_{ch}.png'
            info = _export_long_chain_pair(
                out_png,
                bg_rgb,
                P0,
                E0,
                ratio_thr=float(args.long_chain_ratio_thr),
                min_len_px=float(args.long_chain_min_len_px),
                min_straightness=float(args.long_chain_min_straightness),
                min_elongation=float(args.long_chain_min_elongation),
                max_lcc_drop=float(args.long_chain_max_lcc_drop),
                max_diam_drop=float(args.long_chain_max_diam_drop),
                min_thickness_contrast=float(args.long_chain_min_thickness_contrast),
                max_core_intrusion=float(args.long_chain_max_core_intrusion),
                short_len_px=float(args.long_chain_short_len_px),
            )
            info.update({'idx': idx, 'char': ch, 'path': str(out_png)})
            lc_rows.append(info)
        (out_dir / '0_long_chain_summary.json').write_text(json.dumps(lc_rows, indent=2), encoding='utf-8')

        # hull-fit montage diagnostics (centered panels; ignore original absolute positions)
        for it in mapped_items:
            ch = str(it.get('char', '?'))
            idx = int(it.get('idx', -1))
            noisyP = np.asarray(it.get('tgt_pts', np.zeros((0, 2))), dtype=np.float64).reshape(-1, 2)
            noisyE = np.asarray(it.get('tgt_edges', it.get('edges', [])), dtype=np.int32).reshape(-1, 2)
            stdP = np.asarray(it.get('src_pre', np.zeros((0, 2))), dtype=np.float64).reshape(-1, 2)
            stdE = np.asarray(it.get('src_edges', it.get('edges', [])), dtype=np.int32).reshape(-1, 2)
            mappedP = np.asarray(it.get('mapped', np.zeros((0, 2))), dtype=np.float64).reshape(-1, 2)
            hullP = np.asarray(it.get('hull_t', np.zeros((0, 2))), dtype=np.float64).reshape(-1, 2)
            if len(noisyP) == 0 or len(stdP) == 0 or len(mappedP) == 0:
                continue
            out_png = lc_dir / f'1_hull_fit_{idx:03d}_{ch}.png'
            _export_hull_fit_montage(
                out_png,
                noisyP,
                [(int(a), int(b)) for a, b in noisyE],
                hullP,
                stdP,
                [(int(a), int(b)) for a, b in stdE],
                np.asarray(it.get('mapped_rad', mappedP), dtype=np.float64).reshape(-1, 2),
                mappedP,
                panel=220,
            )
            if bool(it.get('use_concave_tps', False)):
                E_std = [(int(a), int(b)) for a, b in stdE]
                E_noisy = [(int(a), int(b)) for a, b in noisyE]
                poly_c, info_c = _concave_outline_from_skeleton_graph(noisyP, E_noisy)
                c_png = lc_dir / f'1c_concave_outline_debug_{idx:03d}_{ch}.png'
                if len(poly_c) >= 3:
                    # panel-3: convex-hull fit baseline (radial if --hull-hybrid enabled, otherwise tps)
                    fit3_tps, _, _ = map_by_hull_tps(stdP, noisyP, use_concave=False, src_edges=E_std, tgt_edges=E_noisy)
                    fit3_rad, _, _ = map_by_hull(stdP, noisyP)
                    fit3 = fit3_rad if bool(hull_hybrid_enabled) else fit3_tps

                    # panel-4: hard map by centroid rays to concave boundary
                    fit4 = _map_points_to_poly_boundary_by_centroid_rays(fit3, poly_c)

                    # panel-5: mvc non-concave-domain fit (current implementation path uses TPS solver)
                    fit5, _, _ = map_by_hull_tps(stdP, noisyP, use_concave=True, src_edges=E_std, tgt_edges=E_noisy)

                    _export_concave_outline_6panel_png(
                        c_png,
                        stdP,
                        E_std,
                        noisyP,
                        E_noisy,
                        poly_c,
                        fit3,
                        fit4,
                        fit5,
                    )

    stage1 = up_img.copy()
    d1 = ImageDraw.Draw(stage1)
    for it in mapped_items:
        hull_t = it['hull_t']
        edges = it['edges']
        mapped = it['mapped']
        hp = [(float(x), float(y)) for x, y in hull_t]
        if len(hp) >= 2:
            d1.line(hp + [hp[0]], fill=(120, 120, 120), width=max(1, args.line_width))
        for a, b in edges:
            p0 = (float(mapped[a, 0]), float(mapped[a, 1]))
            p1 = (float(mapped[b, 0]), float(mapped[b, 1]))
            d1.line([p0, p1], fill=(255, 80, 180), width=max(1, args.line_width))
        step = max(1, int(args.point_step))
        for x, y in mapped[::step]:
            r = 2.0
            d1.ellipse((x - r, y - r, x + r, y + r), fill=(255, 0, 0))

    out_img = out_dir / '1_hull_aligned_overlay.png'
    stage1.save(out_img)

    # restore only cut tail chains before stage-2 by attaching using saved bridge edges
    tail_restore_debug_rows = []
    for it in mapped_items:
        tfi = it.get('tail_fit_info', {}) if isinstance(it, dict) else {}
        if bool(tfi.get('applied', False)):
            Pm = np.asarray(it.get('mapped', np.zeros((0, 2))), dtype=np.float64).reshape(-1, 2)
            Em = it.get('edges', [])
            Pr, Er, dbg_tail = _reattach_tail_restore_to_mapped(Pm, Em, it.get('tail_restore', {'components': []}), return_debug=True)
            if len(Pr) > 0 and len(Er) > 0:
                it['mapped'] = Pr
                it['edges'] = Er
                hi = convex_hull_idx(Pr)
                if len(hi) >= 3:
                    it['hull_t'] = Pr[hi]
                tail_restore_debug_rows.append({'char': str(it.get('char','?')), 'idx': int(it.get('idx',-1)), 'restored_points': dbg_tail.get('restored_points', []), 'bridge_edges': dbg_tail.get('bridge_edges', [])})

    # stage-2 project into mask interior with deformation force
    mask_gray = Image.open(pipeline_input_png).convert('L').resize((W, H), Image.Resampling.NEAREST)
    mask_rgb = np.stack([np.asarray(mask_gray, dtype=np.uint8)]*3, axis=-1)
    inside = _build_inside_mask(mask_rgb, int(args.mask_thresh))
    stage2 = up_img.copy()
    d2 = ImageDraw.Draw(stage2)
    outline_gray01 = np.asarray(up_img.convert('L'), dtype=np.float32) / 255.0
    closed_loop_debug_rows = []
    closed_loop_point_gray_rows = []

    for it in mapped_items:
        # Apply endpoint-corner attach on stage1 hull-mapped skeleton (before stage2 projection/fallback).
        mapped_seed = it['mapped'].copy()
        edges_seed = it['edges']
        idx_cur = int(it.get('idx', -1))
        ch_cur = str(it.get('char', '?'))
        off_cur = int(idx_cur - int(args.edge_start))
        corner_attach_count = 0
        corner_attach_debug = []
        drop_single_chain_no_head_enabled = bool(drop_single_chain_no_head_all or _slot_selected(off_cur, idx_cur, ch_cur, drop_single_chain_no_head_off, drop_single_chain_no_head_abs, drop_single_chain_no_head_letters))
        drop_single_chain_no_head_info = {'enabled': drop_single_chain_no_head_enabled, 'applied': False, 'removed_nodes': 0, 'removed_edges': 0, 'removed_components': [], 'reason': 'disabled'}
        trim_info = {'enabled': bool(args.trim_outside_single_chain), 'trimmed': False, 'removed_nodes': 0, 'removed_edges': 0}
        if bool(args.endpoint_hull_corner_attach):
            other_hulls = [{
                'hull': np.asarray(ot.get('hull_t', np.zeros((0, 2), dtype=np.float64)), dtype=np.float64).reshape(-1, 2),
                'char': str(ot.get('char', '?')),
                'target_letter_index': int(ot.get('idx', -1)),
            } for ot in mapped_items if ot is not it]
            mapped_seed, corner_attach_count, corner_attach_debug = _attach_endpoints_to_hull_corner(
                mapped_seed,
                edges_seed,
                it.get('hull_t', np.zeros((0, 2), dtype=np.float64)),
                other_hulls,
                max_stretch_ratio=float(args.endpoint_hull_corner_max_stretch_ratio),
                ext_check_px=float(args.endpoint_hull_corner_ext_check_px),
            )

        if bool(drop_single_chain_no_head_enabled):
            mapped_seed, edges_seed, drop_single_chain_no_head_info = _drop_outside_single_chain_no_head(mapped_seed, edges_seed, inside, outline_mask=outline_gray01, outline_thr=0.7)
        if bool(args.trim_outside_single_chain):
            mapped_seed, edges_seed, trim_info = _trim_outside_leaf_chains(mapped_seed, edges_seed, inside)

        cl_dbg = {'applied': False, 'outside_edges': [], 'outside_edges_raw': [], 'anchors': [], 'boundary_arcs': [], 'edge_outside_flags': [], 'seed_points': mapped_seed.copy().tolist(), 'seed_edges': [[int(a), int(b)] for a, b in edges_seed]}
        if bool(getattr(args, 'closed_loop_boundary_reroute', False)):
            mapped_seed2, edges_seed2, cl_dbg = _closed_loop_boundary_reroute(mapped_seed, edges_seed, inside, sample_step=1.5, post_resample=bool(args.closed_loop_reroute_post_resample), outline_mask=outline_gray01, outline_thr=0.7, score_by_outside_fit=bool(args.closed_loop_reroute_score_by_outside_fit))
            if bool(cl_dbg.get('applied', False)) and len(mapped_seed2) > 0 and len(edges_seed2) > 0:
                mapped_seed, edges_seed = mapped_seed2, edges_seed2

        # only fix letters that are actually invalid; otherwise keep exactly stage1 (possibly corner-attached) geometry
        in0 = _inside_at_xy(mapped_seed, inside)
        outside0 = int((~in0).sum())
        bad0 = _count_crossing_edges(mapped_seed, edges_seed, inside, W, H)
        reroute_result_locked = bool(cl_dbg.get('applied', False))
        reroute_only_after_trim = bool(drop_single_chain_no_head_info.get('applied', False)) and bool(cl_dbg.get('applied', False))
        reverse_restore_allowed = (not bool(reroute_result_locked)) and (not bool(drop_single_chain_no_head_info.get('applied', False)))
        fallback_info={'triggered':False,'cost_trace':[],'final_cost':0.0,'iters':0,'allowed':bool(reverse_restore_allowed),'skip_reason':('closed_loop_reroute_applied' if bool(reroute_result_locked) else ('outside_single_chain_no_head_drop_applied' if not reverse_restore_allowed else ''))}
        out0 = int((~_inside_at_xy(mapped_seed, inside)).sum())
        bad0 = _count_crossing_edges(mapped_seed, edges_seed, inside, W, H)
        if bool(reroute_result_locked):
            mapped2 = mapped_seed.copy()
            edges2 = edges_seed
            was_corrected = False
            strict_info = {'iters':0,'outside':int(out0),'crossing':int(bad0),'converged':bool(out0 == 0 and bad0 == 0)}
        elif out0 == 0 and bad0 == 0:
            # already valid in stage1: keep unchanged (skip ARAP)
            mapped2 = mapped_seed.copy()
            edges2 = edges_seed
            was_corrected = False
            strict_info = {'iters':0,'outside':0,'crossing':0,'converged':True}
        else:
            edges2 = edges_seed
            was_corrected = True
            if str(getattr(args, 'project_mode', 'legacy')) == 'chain_push_rigid':
                mapped2 = _push_outside_chains_inside_rigid(
                    mapped_seed.copy(),
                    edges_seed,
                    inside,
                    max_outer_iters=max(12, int(args.project_iters))
                )
                out_r = int((~_inside_at_xy(mapped2, inside)).sum())
                bad_r = _count_crossing_edges(mapped2, edges2, inside, W, H)
                if out_r > 0 or bad_r > 0:
                    # fallback to original legacy correction path
                    mapped2 = _push_outside_chains_inside(
                        mapped2,
                        edges2,
                        inside,
                        max_outer_iters=max(12, int(args.project_iters)//2)
                    )
                    mapped2, strict_info = _strict_project_until_inside(mapped2, edges2, inside, max_iter=max(80, int(args.project_iters)*2))
                else:
                    strict_info = {'iters': 0, 'outside': 0, 'crossing': 0, 'converged': True}
            else:
                # legacy path
                mapped2 = _push_outside_chains_inside(mapped_seed.copy(), edges_seed, inside, max_outer_iters=max(12, int(args.project_iters)//2))
                mapped2, strict_info = _strict_project_until_inside(mapped2, edges2, inside, max_iter=max(80, int(args.project_iters)*2))

            # only if still failing, do reverse restore
            out_s = int((~_inside_at_xy(mapped2, inside)).sum())
            bad_s = _count_crossing_edges(mapped2, edges2, inside, W, H)
            if out_s > 0 or bad_s > 0:
                if bool(reverse_restore_allowed):
                    if it.get('count_match', False) and len(it.get('tgt_edges', [])) > 0:
                        Xd, Ed, fallback_info = _fallback_reverse_restore(it.get('tgt_pts', mapped2), it.get('tgt_edges', edges2), it.get('mapped', mapped2), inside, n_iter=max(40,int(args.project_iters)), W=W, H=H)
                        fallback_info['allowed'] = True
                        fallback_info['skip_reason'] = ''
                        if len(Xd) > 0 and len(Ed) > 0:
                            mapped2, edges2 = Xd, Ed
                    else:
                        fallback_info['allowed'] = True
                        fallback_info['skip_reason'] = 'reverse_restore_preconditions_not_met'
                # strict again
                mapped2, strict_info = _strict_project_until_inside(mapped2, edges2, inside, max_iter=max(120, int(args.project_iters)*3))

        # final hard fallback for visualization guarantee
        out_f = int((~_inside_at_xy(mapped2, inside)).sum())
        bad_f = _count_crossing_edges(mapped2, edges2, inside, W, H)
        if (out_f > 0 or bad_f > 0) and (not bool(reroute_result_locked)):
            mapped2, edges2 = _project_edges_polyline_inside(mapped2, edges2, inside, step=1.2)
            mapped2, strict_info = _strict_project_until_inside(mapped2, edges2, inside, max_iter=80)

        it['mapped_projected'] = mapped2
        it['edges_projected'] = edges2
        # metrics
        in_pt = _inside_at_xy(mapped2, inside)
        outside_pts = int((~in_pt).sum())
        bad_edges = _count_crossing_edges(mapped2, edges2, inside, W, H)

        hp = [(float(x), float(y)) for x, y in it['hull_t']]
        if len(hp) >= 2:
            d2.line(hp + [hp[0]], fill=(120, 120, 120), width=max(1, args.line_width))
        for a, b in it.get('edges_projected', it['edges']):
            p0 = (float(mapped2[a, 0]), float(mapped2[a, 1]))
            p1 = (float(mapped2[b, 0]), float(mapped2[b, 1]))
            d2.line([p0, p1], fill=(255, 80, 180), width=max(1, args.line_width))
        step = max(1, int(args.point_step))
        for x, y in mapped2[::step]:
            r = 2.0
            d2.ellipse((x - r, y - r, x + r, y + r), fill=(255, 0, 0))

        if bool(getattr(args, 'closed_loop_boundary_reroute', False)):
            closed_loop_debug_rows.append({'char': str(it.get('char','?')), 'idx': int(it.get('idx',-1)), 'outside_edges': cl_dbg.get('outside_edges', []), 'outside_edges_raw': cl_dbg.get('outside_edges_raw', []), 'anchors': cl_dbg.get('anchors', []), 'boundary_arcs': cl_dbg.get('boundary_arcs', []), 'seed_points': cl_dbg.get('seed_points', mapped_seed.copy().tolist()), 'seed_edges': cl_dbg.get('seed_edges', [[int(a), int(b)] for a, b in edges_seed]), 'applied': bool(cl_dbg.get('applied', False)), 'edge_outside_flags': cl_dbg.get('edge_outside_flags', []), 'blocked_reason': cl_dbg.get('blocked_reason', ''), 'gate_stats': cl_dbg.get('gate_stats', {}), 'reroute_components': cl_dbg.get('reroute_components', []), 'replaced_node_ids': cl_dbg.get('replaced_node_ids', []), 'replaced_edges': cl_dbg.get('replaced_edges', []), 'arc_selector_mode': cl_dbg.get('arc_selector_mode', 'shorter_arc')})

            H0, W0 = outline_gray01.shape
            point_rows = []
            for pi, q in enumerate(np.asarray(mapped_seed, dtype=np.float64).reshape(-1,2)):
                x = float(q[0]); y = float(q[1])
                xj = int(np.clip(round(x), 0, W0 - 1))
                yj = int(np.clip(round(y), 0, H0 - 1))
                gv = float(outline_gray01[yj, xj])
                point_rows.append({'point_index': int(pi), 'x': x, 'y': y, 'x_px': int(xj), 'y_px': int(yj), 'gray01': gv, 'is_outline_gt_0_7': bool(gv > 0.7)})
            closed_loop_point_gray_rows.append({'char': str(it.get('char','?')), 'idx': int(it.get('idx',-1)), 'point_count': int(len(point_rows)), 'points': point_rows})

        report.append({
            'char': it['char'],
            'target_letter_index': it['idx'],
            'std_npz': it['std_npz'],
            'mapped_points': int(len(it['mapped'])),
            'edges_drawn': int(len(it['edges'])),
            'fallback_points': int(it['fallback']),
            'source_kind': it['src_kind'],
            'rotfit_used': bool(it.get('rotfit', {}).get('used', False)),
            'rotfit_theta_deg': float(it.get('rotfit', {}).get('theta_deg', 0.0)),
            'rotfit_scale': float(it.get('rotfit', {}).get('scale', 1.0)),
            'rotfit_fit_cost': float(it.get('rotfit', {}).get('fit_cost', 0.0)),
            'fit_mode': str(args.fit_mode),
            'fit_selected': str(it.get('hull_pick', 'passthrough')),
            'fit_debug': it.get('hull_pick_debug', {}),
            'post_project_outside_points': outside_pts,
            'post_project_crossing_edges': int(bad_edges),
            'post_project_edge_count': int(len(it.get('edges_projected', it['edges']))),
            'post_project_bad_ratio': float(bad_edges / max(1, len(it.get('edges_projected', it['edges'])))),
            'was_corrected': bool(was_corrected),
            'reverse_restore_allowed': bool(fallback_info.get('allowed', True)),
            'reverse_restore_skip_reason': str(fallback_info.get('skip_reason', '')),
            'reverse_restore_triggered': bool(fallback_info.get('triggered', False)),
            'reverse_restore_mode': 'noisy_to_aligned_constrained',
            'reverse_restore_final_cost': float(fallback_info.get('final_cost', 0.0)),
            'reverse_restore_iters': int(fallback_info.get('iters', 0)),
            'reverse_restore_trace': fallback_info.get('cost_trace', []),
            'strict_project_iters': int(strict_info.get('iters', 0)),
            'strict_project_converged': bool(strict_info.get('converged', False)),
            'endpoint_hull_corner_attached_count': int(corner_attach_count),
            'endpoint_hull_corner_debug': corner_attach_debug,
            'outside_single_chain_no_head_drop': drop_single_chain_no_head_info,
            'outside_single_chain_trim': trim_info,
            'closed_loop_boundary_reroute': cl_dbg,
            'tail_fit_info': ({k:v for k,v in dict(it.get('tail_fit_info', {})).items() if k != 'restore'}),
            'status': 'ok',
        })

    out_img2 = out_dir / '2_mask_inside_projected_overlay.png'
    stage2.save(out_img2)

    # closed-loop boundary reroute debug overlay
    cl_dbg_img = up_img.copy()
    dc = ImageDraw.Draw(cl_dbg_img)
    for it in mapped_items:
        Pdbg = np.asarray(it.get("mapped", np.zeros((0,2))), dtype=np.float64).reshape(-1,2)
        Edbg = it.get("edges", [])
        for a,b in Edbg:
            a=int(a); b=int(b)
            if 0<=a<len(Pdbg) and 0<=b<len(Pdbg) and a!=b:
                dc.line([(float(Pdbg[a,0]), float(Pdbg[a,1])), (float(Pdbg[b,0]), float(Pdbg[b,1]))], fill=(180,180,180), width=max(1,args.line_width))
    for rec in closed_loop_debug_rows:
        Pm = np.asarray(rec.get("seed_points", []), dtype=np.float64).reshape(-1,2)
        if len(Pm) == 0:
            continue
        # Draw point-level hits: gray>0.7 -> purple points.
        for q in Pm:
            x = float(q[0]); y = float(q[1])
            xj = int(np.clip(round(x), 0, outline_gray01.shape[1]-1))
            yj = int(np.clip(round(y), 0, outline_gray01.shape[0]-1))
            gv = float(outline_gray01[yj, xj])
            if gv > 0.7:
                r = 2.6
                dc.ellipse((x-r, y-r, x+r, y+r), fill=(180,60,255))

        # Strong-rule visualization: any edge with sampled gray>0.7 is painted green.
        for a,b in rec.get("outside_edges_raw", []):
            a=int(a); b=int(b)
            if 0<=a<len(Pm) and 0<=b<len(Pm):
                dc.line([(float(Pm[a,0]), float(Pm[a,1])), (float(Pm[b,0]), float(Pm[b,1]))], fill=(60,255,90), width=max(2,args.line_width+1))
        for a,b in rec.get("outside_edges", []):
            a=int(a); b=int(b)
            if 0<=a<len(Pm) and 0<=b<len(Pm):
                dc.line([(float(Pm[a,0]), float(Pm[a,1])), (float(Pm[b,0]), float(Pm[b,1]))], fill=(60,255,90), width=max(2,args.line_width+1))
        for a,b in rec.get("anchors", []):
            for i in (int(a), int(b)):
                if 0<=i<len(Pm):
                    x,y=float(Pm[i,0]), float(Pm[i,1])
                    r=3.0
                    dc.ellipse((x-r,y-r,x+r,y+r), fill=(180,60,255))
        for arc in rec.get("boundary_arcs", []):
            A = np.asarray(arc, dtype=np.float64).reshape(-1,2)
            if len(A) >= 2:
                dc.line([(float(x),float(y)) for x,y in A], fill=(70,220,255), width=max(2,args.line_width+1))
    cl_dbg_path = out_dir / "2a_closed_loop_boundary_reroute_debug_overlay.png"
    cl_dbg_img.save(cl_dbg_path)

    cl_point_gray_path = out_dir / "2a_closed_loop_point_gray_debug.json"
    cl_point_gray_path.write_text(json.dumps(closed_loop_point_gray_rows, indent=2), encoding="utf-8")

    cl_decision_log_path = out_dir / "2a_closed_loop_reroute_decision_log.json"
    cl_decision_rows = []
    for rec in closed_loop_debug_rows:
        flags = [bool(x) for x in rec.get('edge_outside_flags', [])]
        reroute_components = rec.get('reroute_components', [])
        outside_node_ids = sorted({
            int(v)
            for comp in reroute_components
            for v in comp.get('outside_node_ids', [])
        })
        reroute_path_node_count_sum = int(sum(len(comp.get('reroute_path_node_ids', [])) for comp in reroute_components))
        added_node_count_sum = int(sum(len(comp.get('added_node_ids', [])) for comp in reroute_components))
        boundary_arc_point_count_sum = int(sum(len(arc) for arc in rec.get('boundary_arcs', [])))
        cl_decision_rows.append({
            'char': rec.get('char', '?'),
            'idx': int(rec.get('idx', -1)),
            'applied': bool(rec.get('applied', False)),
            'blocked_reason': rec.get('blocked_reason', ''),
            'gate_stats': rec.get('gate_stats', {}),
            'raw_outside_edge_count': int(len(rec.get('outside_edges_raw', []))),
            'closed_loop_outside_edge_count': int(len(rec.get('outside_edges', []))),
            'edge_flag_len': int(len(flags)),
            'edge_flag_true_count': int(sum(1 for x in flags if x)),
            'anchor_pair_count': int(len(rec.get('anchors', []))),
            'boundary_arc_count': int(len(rec.get('boundary_arcs', []))),
            'outside_node_count': int(len(outside_node_ids)),
            'outside_node_ids': outside_node_ids,
            'reroute_component_count': int(len(reroute_components)),
            'added_node_count_sum': added_node_count_sum,
            'reroute_path_node_count_sum': reroute_path_node_count_sum,
            'boundary_arc_point_count_sum': boundary_arc_point_count_sum,
            'resample_point_count': boundary_arc_point_count_sum,
        })
    cl_decision_log_path.write_text(json.dumps(cl_decision_rows, indent=2), encoding="utf-8")

    # tail restore debug overlay
    tail_dbg_img = up_img.copy()
    dt = ImageDraw.Draw(tail_dbg_img)
    for it in mapped_items:
        Pdbg = np.asarray(it.get('mapped', np.zeros((0,2))), dtype=np.float64).reshape(-1,2)
        Edbg = it.get('edges', [])
        for a,b in Edbg:
            a=int(a); b=int(b)
            if 0<=a<len(Pdbg) and 0<=b<len(Pdbg) and a!=b:
                dt.line([(float(Pdbg[a,0]), float(Pdbg[a,1])), (float(Pdbg[b,0]), float(Pdbg[b,1]))], fill=(220,220,220), width=max(1,args.line_width))
    for rec in tail_restore_debug_rows:
        it2 = next((x for x in mapped_items if int(x.get('idx',-1))==int(rec.get('idx',-9)) and str(x.get('char','?'))==str(rec.get('char','?'))), None)
        if it2 is None:
            continue
        Pdbg = np.asarray(it2.get('mapped', np.zeros((0,2))), dtype=np.float64).reshape(-1,2)
        for a,b in rec.get('bridge_edges', []):
            a=int(a); b=int(b)
            if 0<=a<len(Pdbg) and 0<=b<len(Pdbg):
                dt.line([(float(Pdbg[a,0]), float(Pdbg[a,1])), (float(Pdbg[b,0]), float(Pdbg[b,1]))], fill=(255,60,60), width=max(2,args.line_width+1))
        for i in rec.get('restored_points', []):
            i=int(i)
            if 0<=i<len(Pdbg):
                x,y=float(Pdbg[i,0]), float(Pdbg[i,1])
                r=2.6
                dt.ellipse((x-r,y-r,x+r,y+r), fill=(70,220,255))
    tail_dbg_path = out_dir / '2b_tail_restore_debug_overlay.png'
    tail_dbg_img.save(tail_dbg_path)

    endpoint_debug_path = out_dir / '7_endpoint_hull_corner_debug.json'
    endpoint_debug_overlay_path = out_dir / '7_endpoint_hull_corner_debug_overlay.png'
    endpoint_debug_payload = []
    dbg_img = up_img.copy()
    dd = ImageDraw.Draw(dbg_img)
    for it in report:
        ch = str(it.get('char', '?'))
        idx = int(it.get('target_letter_index', -1))
        for rec in it.get('endpoint_hull_corner_debug', []):
            rec2 = dict(rec)
            rec2['char'] = ch
            rec2['target_letter_index'] = idx
            endpoint_debug_payload.append(rec2)
            p0 = rec.get('p0', None)
            if p0 is None or len(p0) != 2:
                continue
            x = float(p0[0]); y = float(p0[1])
            st = rec.get('status', 'rejected')
            rs = rec.get('reason', 'unknown')
            if st == 'accepted':
                color = (0, 220, 0)
            elif st == 'no_candidate':
                color = (255, 200, 0)
            else:
                color = (255, 60, 60)
            r = 3.0
            dd.ellipse((x - r, y - r, x + r, y + r), outline=color, width=2)
            if 'target_corner' in rec and isinstance(rec['target_corner'], list) and len(rec['target_corner']) == 2:
                tc = rec['target_corner']
                tx, ty = float(tc[0]), float(tc[1])
                # decision arrow: endpoint -> target corner
                dd.line([(x, y), (tx, ty)], fill=color, width=2)
                v = np.array([tx - x, ty - y], dtype=np.float64)
                nv = float(np.linalg.norm(v))
                if nv > 1e-6:
                    u = v / nv
                    l = np.array([-u[1], u[0]])
                    ah = np.array([tx, ty]) - 6.0 * u
                    pL = ah + 3.0 * l
                    pR = ah - 3.0 * l
                    dd.line([(tx, ty), (float(pL[0]), float(pL[1]))], fill=color, width=2)
                    dd.line([(tx, ty), (float(pR[0]), float(pR[1]))], fill=color, width=2)
            if 'tangent' in rec and isinstance(rec['tangent'], list) and len(rec['tangent']) == 2:
                nx, ny = float(rec['tangent'][0]), float(rec['tangent'][1])
                dd.line([(x, y), (x + 10.0 * nx, y + 10.0 * ny)], fill=(80, 180, 255), width=1)
            blk = rec.get('blocker', None)
            if isinstance(blk, dict):
                ea = blk.get('edge_a', None)
                eb = blk.get('edge_b', None)
                if isinstance(ea, list) and isinstance(eb, list) and len(ea) == 2 and len(eb) == 2:
                    dd.line([(float(ea[0]), float(ea[1])), (float(eb[0]), float(eb[1]))], fill=(0, 255, 255), width=3)
                tag = f"blk:{blk.get('other_char','?')}#{blk.get('other_target_letter_index',-1)}"
                dd.text((x + 4.0, y - 12.0), tag[:20], fill=(0,255,255))
            dd.text((x + 4.0, y + 4.0), rs[:18], fill=color)
    endpoint_debug_path.write_text(json.dumps({'records': endpoint_debug_payload}, indent=2), encoding='utf-8')
    dbg_img.save(endpoint_debug_overlay_path)

    # cross-letter intersection visualization
    xvis = up_img.copy()
    dx = ImageDraw.Draw(xvis)
    # base skeleton in light pink
    for it in mapped_items:
        P = it.get('mapped_projected', it['mapped'])
        E = it.get('edges_projected', it['edges'])
        for a,b in E:
            dx.line([(float(P[a,0]), float(P[a,1])), (float(P[b,0]), float(P[b,1]))], fill=(255,140,180), width=max(1,args.line_width))

    xhits = _collect_cross_letter_intersections(mapped_items, use_projected=True)
    for h in xhits:
        (pa,pb) = h['seg_i']
        (pc,pd) = h['seg_j']
        dx.line([(float(pa[0]),float(pa[1])),(float(pb[0]),float(pb[1]))], fill=(255,0,0), width=max(2,args.line_width+1))
        dx.line([(float(pc[0]),float(pc[1])),(float(pd[0]),float(pd[1]))], fill=(0,255,255), width=max(2,args.line_width+1))
        x,y = float(h['p'][0]), float(h['p'][1])
        r=4.0
        dx.ellipse((x-r,y-r,x+r,y+r), fill=(255,255,0), outline=(0,0,0), width=1)

    xvis_path = out_dir / '3_cross_letter_intersections_overlay.png'
    xvis.save(xvis_path)

    # ---- Parallel branch after 3_: skeleton interlock diagnostics + region probe (no impact to original pipeline) ----
    xside_rules = _build_cross_side_rules(mapped_items, use_projected=True)
    xside_overlay = _build_cross_side_bias_overlay_from_rules(
        xside_rules,
        W,
        H,
        mask_fg=inside,
        radius_px=max(8.0, float(2.5 * max(1, args.line_width))),
    )
    xside_overlay_path = out_dir / '3a_cross_side_bias_overlay.png'
    Image.fromarray(xside_overlay, mode='RGB').save(xside_overlay_path)

    xside_rules_path = out_dir / '3b_cross_side_rules.json'
    xside_rules_path.write_text(json.dumps({
        'count': int(len(xside_rules)),
        'radius_px': float(max(8.0, float(2.5 * max(1, args.line_width)))),
        'rules': xside_rules,
    }, indent=2), encoding='utf-8')

    # 3c: region partition preview from stage-3 projected skeleton (pure region map) + separate side-bias overlay
    region3_src = Image.open(pipeline_input_png).convert('L')
    W3_hi, H3_hi = region3_src.size
    region3_rgb_hi = np.stack([np.asarray(region3_src, dtype=np.uint8)] * 3, axis=-1)
    inside_3_hi = _build_inside_mask(region3_rgb_hi, int(args.mask_thresh))

    ds3 = max(1, int(args.region_hires_downsample))
    if ds3 > 1:
        W3_ds = max(8, int(np.ceil(W3_hi / float(ds3))))
        H3_ds = max(8, int(np.ceil(H3_hi / float(ds3))))
    else:
        W3_ds, H3_ds = W3_hi, H3_hi

    sx3 = float(W3_ds) / float(max(1, W))
    sy3 = float(H3_ds) / float(max(1, H))
    mapped_items_3 = _scale_mapped_items(mapped_items, sx3, sy3)

    if ds3 > 1:
        region3_ds_u8 = np.array(region3_src.resize((W3_ds, H3_ds), Image.Resampling.NEAREST), dtype=np.uint8)
        region3_ds_rgb = np.stack([region3_ds_u8] * 3, axis=-1)
        inside_3_ds = _build_inside_mask(region3_ds_rgb, int(args.mask_thresh))
    else:
        inside_3_ds = inside_3_hi

    region3_log = {'source': 'stage3_projected', 'side_rules_count': int(len(xside_rules)), 'downsample': int(ds3)}
    joint_labels_ds, joint_vis_ds = _render_region_map(
        mapped_items_3,
        W3_ds,
        H3_ds,
        mask_fg=inside_3_ds,
        line_w=max(1, int(round(args.line_width * max(sx3, sy3)))),
        debug_log=region3_log,
    )
    region3_labels_ds = joint_labels_ds.copy()
    region3_vis_ds = joint_vis_ds.copy()

    # Rebuild rules in 3c(ds) coordinates.
    rules3 = []
    for r in xside_rules:
        rr = dict(r)
        p = np.asarray(rr.get('p', [0.0, 0.0]), dtype=np.float64)
        n = np.asarray(rr.get('normal_i_to_j', [1.0, 0.0]), dtype=np.float64)
        p = np.array([p[0] * sx3, p[1] * sy3], dtype=np.float64)
        nn = float(np.hypot(n[0], n[1]))
        if nn > 1e-8:
            n = n / nn
        rr['p'] = [float(p[0]), float(p[1])]
        rr['normal_i_to_j'] = [float(n[0]), float(n[1])]
        rules3.append(rr)

    side_radius3 = max(8.0, float(2.5 * max(1, args.line_width)) * max(sx3, sy3))

    # Pair-wise skeleton relation summary (skeleton-only).
    pair_hits = {}
    for rr in rules3:
        i0 = int(rr.get('i', -1)); j0 = int(rr.get('j', -1))
        if i0 < 0 or j0 < 0:
            continue
        a, b = (i0, j0) if i0 <= j0 else (j0, i0)
        pair_hits.setdefault((a, b), []).append(rr)

    # hull polygon from stage-3 mapped skeleton
    hulls3 = {}
    skel_masks3 = {}
    hull_masks3 = []
    for k, it3 in enumerate(mapped_items_3):
        Pk = np.asarray(it3.get('mapped_projected', it3.get('mapped', np.zeros((0, 2)))), dtype=np.float64).reshape(-1, 2)
        Ek = it3.get('edges_projected', it3.get('edges', []))
        hk = np.asarray(it3.get('hull_t', np.zeros((0, 2), dtype=np.float64)), dtype=np.float64).reshape(-1, 2)
        if len(hk) < 3 and len(Pk) >= 3:
            hi = convex_hull_idx(Pk)
            hk = Pk[hi] if len(hi) >= 3 else np.zeros((0, 2), dtype=np.float64)
        hulls3[k] = hk
        hull_masks3.append(_poly_mask(hk, W3_ds, H3_ds) if len(hk) >= 3 else np.zeros((H3_ds, W3_ds), dtype=bool))
        skel_masks3[k] = _make_stroke_mask(Pk, Ek, W3_ds, H3_ds, line_w=max(1, int(round(args.line_width * max(sx3, sy3))))) if len(Pk) > 0 else np.zeros((H3_ds, W3_ds), dtype=bool)

    # 3c debug stage 1: joint skeleton+hull region map
    region3_debug_joint_path = out_dir / '3c_debug_joint_skeleton_hull_region.png'
    Image.fromarray(joint_vis_ds, mode='RGB').save(region3_debug_joint_path)
    joint_npz_path = out_dir / '3c_debug_joint_skeleton_hull_region_labels.npz'
    np.savez_compressed(joint_npz_path, labels=joint_labels_ds.astype(np.int16), W=np.array(W3_ds, dtype=np.int32), H=np.array(H3_ds, dtype=np.int32))
    region3_log['joint_skeleton_hull_region_map'] = str(region3_debug_joint_path)
    region3_log['joint_skeleton_hull_region_labels_npz'] = str(joint_npz_path)

    # 3c debug stage 2: pure hull region map (hull-only Voronoi inside mask)
    n_items3 = len(mapped_items_3)
    if n_items3 > 0:
        D_h = np.full((n_items3, H3_ds, W3_ds), np.float32(1e6), dtype=np.float32)
        in_h = np.zeros((n_items3, H3_ds, W3_ds), dtype=bool)
        for k in range(n_items3):
            hm = hull_masks3[k]
            in_h[k] = hm
            if np.any(hm):
                D_h[k] = ndi.distance_transform_edt(~hm).astype(np.float32)
        pure_labels_ds = np.argmin(D_h, axis=0).astype(np.int16)
        any_h = np.any(in_h, axis=0)
        pure_labels_ds[~inside_3_ds] = -1
        pure_labels_ds[inside_3_ds & (~any_h)] = np.argmin(D_h[:, inside_3_ds & (~any_h)], axis=0).astype(np.int16)
    else:
        pure_labels_ds = np.full((H3_ds, W3_ds), -1, dtype=np.int16)

    palette3 = np.array([
        [230, 57, 70], [29, 53, 87], [69, 123, 157], [42, 157, 143],
        [233, 196, 106], [244, 162, 97], [231, 111, 81], [17, 138, 178],
        [85, 107, 47], [123, 44, 191], [181, 23, 158], [106, 76, 147],
    ], dtype=np.uint8)
    pure_vis_ds = np.zeros((H3_ds, W3_ds, 3), dtype=np.uint8)
    mk_pure = pure_labels_ds >= 0
    pure_vis_ds[mk_pure] = palette3[pure_labels_ds[mk_pure] % len(palette3)]
    region3_debug_pure_path = out_dir / '3c_debug_pure_hull_region.png'
    Image.fromarray(pure_vis_ds, mode='RGB').save(region3_debug_pure_path)
    pure_npz_path = out_dir / '3c_debug_pure_hull_region_labels.npz'
    np.savez_compressed(pure_npz_path, labels=pure_labels_ds.astype(np.int16), W=np.array(W3_ds, dtype=np.int32), H=np.array(H3_ds, dtype=np.int32))
    region3_log['pure_hull_region_map'] = str(region3_debug_pure_path)
    region3_log['pure_hull_region_labels_npz'] = str(pure_npz_path)

    reoccupy_logs = []
    reoccupy_before = []
    if bool(args.pure_hull_reoccupy):
        for k, it3 in enumerate(mapped_items_3):
            P_before_ds = np.asarray(it3.get('mapped_projected', it3.get('mapped', np.zeros((0, 2)))), dtype=np.float64).reshape(-1, 2)
            E_current = it3.get('edges_projected', it3.get('edges', []))
            reoccupy_before.append(P_before_ds.copy())
            P_after_ds, fit = _solve_pure_hull_reoccupy(
                P_before_ds,
                E_current,
                pure_labels_ds,
                inside_3_ds,
                k,
                min_scale=float(args.pure_hull_reoccupy_min_scale),
                max_scale=float(args.pure_hull_reoccupy_max_scale),
                max_anisotropy=float(args.pure_hull_reoccupy_max_anisotropy),
                max_shear=float(args.pure_hull_reoccupy_max_shear),
                target_coverage=float(args.pure_hull_reoccupy_target_coverage),
                coverage_floor=float(args.pure_hull_reoccupy_coverage_floor),
                elastic_strength=float(args.pure_hull_reoccupy_elastic_strength),
            )
            if bool(fit.get('ok', False)):
                it3['mapped_projected'] = P_after_ds.copy()
                P_after = P_after_ds.copy()
                P_after[:, 0] /= max(sx3, 1e-9)
                P_after[:, 1] /= max(sy3, 1e-9)
                mapped_items[k]['mapped_projected'] = P_after
                skel_masks3[k] = _make_stroke_mask(
                    P_after_ds,
                    E_current,
                    W3_ds,
                    H3_ds,
                    line_w=max(1, int(round(args.line_width * max(sx3, sy3)))),
                )
            rec = {
                'char': str(mapped_items[k].get('char', '?')),
                'target_letter_index': int(mapped_items[k].get('idx', -1)),
                'region_index': int(k),
            }
            rec.update(fit)
            reoccupy_logs.append(rec)
    else:
        for it3 in mapped_items_3:
            reoccupy_before.append(np.asarray(it3.get('mapped_projected', it3.get('mapped', np.zeros((0, 2)))), dtype=np.float64).reshape(-1, 2).copy())

    reoccupy_base = Image.fromarray(pure_vis_ds, mode='RGB').resize((W3_hi, H3_hi), Image.Resampling.NEAREST)
    reoccupy_overlay = Image.blend(Image.new('RGB', (W3_hi, H3_hi), (255, 255, 255)), reoccupy_base, 0.42)
    dreoccupy = ImageDraw.Draw(reoccupy_overlay)
    draw_scale_x = float(W3_hi) / float(max(1, W3_ds))
    draw_scale_y = float(H3_hi) / float(max(1, H3_ds))
    for k, it3 in enumerate(mapped_items_3):
        E_current = it3.get('edges_projected', it3.get('edges', []))
        P_before = reoccupy_before[k].copy()
        P_after = np.asarray(it3.get('mapped_projected', it3.get('mapped', np.zeros((0, 2)))), dtype=np.float64).reshape(-1, 2).copy()
        P_before[:, 0] *= draw_scale_x; P_before[:, 1] *= draw_scale_y
        P_after[:, 0] *= draw_scale_x; P_after[:, 1] *= draw_scale_y
        for a, b in E_current:
            a = int(a); b = int(b)
            if 0 <= a < len(P_before) and 0 <= b < len(P_before) and a != b:
                dreoccupy.line([(float(P_before[a, 0]), float(P_before[a, 1])), (float(P_before[b, 0]), float(P_before[b, 1]))], fill=(90, 90, 90), width=max(1, args.line_width))
        for a, b in E_current:
            a = int(a); b = int(b)
            if 0 <= a < len(P_after) and 0 <= b < len(P_after) and a != b:
                dreoccupy.line([(float(P_after[a, 0]), float(P_after[a, 1])), (float(P_after[b, 0]), float(P_after[b, 1]))], fill=(255, 0, 0), width=max(2, args.line_width + 1))
    reoccupy_overlay_path = out_dir / '3d_pure_hull_reoccupy_overlay.png'
    reoccupy_overlay.save(reoccupy_overlay_path)
    reoccupy_log_path = out_dir / '3d_pure_hull_reoccupy_log.json'
    reoccupy_log_path.write_text(json.dumps({'enabled': bool(args.pure_hull_reoccupy), 'items': reoccupy_logs}, indent=2), encoding='utf-8')
    region3_log['pure_hull_reoccupy_overlay'] = str(reoccupy_overlay_path)
    region3_log['pure_hull_reoccupy_log'] = str(reoccupy_log_path)

    # 3c2 debug stage: pure hull region map, but hulls are recomputed from current skeletons.
    hull_masks3_recomputed = []
    for k, it3 in enumerate(mapped_items_3):
        Pk = np.asarray(it3.get('mapped_projected', it3.get('mapped', np.zeros((0, 2)))), dtype=np.float64).reshape(-1, 2)
        hk2 = np.zeros((0, 2), dtype=np.float64)
        if len(Pk) >= 3:
            hi2 = convex_hull_idx(Pk)
            if len(hi2) >= 3:
                hk2 = np.asarray(Pk[hi2], dtype=np.float64).reshape(-1, 2)
        hull_masks3_recomputed.append(_poly_mask(hk2, W3_ds, H3_ds) if len(hk2) >= 3 else np.zeros((H3_ds, W3_ds), dtype=bool))

    if n_items3 > 0:
        D_h2 = np.full((n_items3, H3_ds, W3_ds), np.float32(1e6), dtype=np.float32)
        in_h2 = np.zeros((n_items3, H3_ds, W3_ds), dtype=bool)
        for k in range(n_items3):
            hm2 = hull_masks3_recomputed[k]
            in_h2[k] = hm2
            if np.any(hm2):
                D_h2[k] = ndi.distance_transform_edt(~hm2).astype(np.float32)
        pure2_labels_ds = np.argmin(D_h2, axis=0).astype(np.int16)
        any_h2 = np.any(in_h2, axis=0)
        pure2_labels_ds[~inside_3_ds] = -1
        pure2_labels_ds[inside_3_ds & (~any_h2)] = np.argmin(D_h2[:, inside_3_ds & (~any_h2)], axis=0).astype(np.int16)
    else:
        pure2_labels_ds = np.full((H3_ds, W3_ds), -1, dtype=np.int16)

    pure2_vis_ds = np.zeros((H3_ds, W3_ds, 3), dtype=np.uint8)
    mk_pure2 = pure2_labels_ds >= 0
    pure2_vis_ds[mk_pure2] = palette3[pure2_labels_ds[mk_pure2] % len(palette3)]
    region3_debug_pure2_path = out_dir / '3c2_debug_pure_hull_region.png'
    Image.fromarray(pure2_vis_ds, mode='RGB').save(region3_debug_pure2_path)
    pure2_npz_path = out_dir / '3c2_debug_pure_hull_region_labels.npz'
    np.savez_compressed(pure2_npz_path, labels=pure2_labels_ds.astype(np.int16), W=np.array(W3_ds, dtype=np.int32), H=np.array(H3_ds, dtype=np.int32))
    region3_log['pure_hull_region_map_recomputed_from_current_skeleton'] = str(region3_debug_pure2_path)
    region3_log['pure_hull_region_labels_npz_recomputed_from_current_skeleton'] = str(pure2_npz_path)

    # Start reclaimed stage from pure hull labels.
    region3_labels_ds = pure_labels_ds.copy()

    # classify pair relation: interlock (nested) vs penetration.
    rels = []
    for (i0, j0), hs in pair_hits.items():
        if i0 >= len(mapped_items_3) or j0 >= len(mapped_items_3):
            continue
        Pi = np.asarray(mapped_items_3[i0].get('mapped_projected', mapped_items_3[i0].get('mapped', np.zeros((0, 2)))), dtype=np.float64).reshape(-1, 2)
        Pj = np.asarray(mapped_items_3[j0].get('mapped_projected', mapped_items_3[j0].get('mapped', np.zeros((0, 2)))), dtype=np.float64).reshape(-1, 2)
        Hi = hulls3.get(i0, np.zeros((0, 2), dtype=np.float64))
        Hj = hulls3.get(j0, np.zeros((0, 2), dtype=np.float64))

        in_i_j = 0
        if len(Hj) >= 3:
            for q in Pi:
                if _point_in_poly(q, Hj):
                    in_i_j += 1
        in_j_i = 0
        if len(Hi) >= 3:
            for q in Pj:
                if _point_in_poly(q, Hi):
                    in_j_i += 1

        # Nested/interlock: at least two cross points and mutual hull-entry by skeleton points.
        if len(hs) >= 2 and in_i_j > 0 and in_j_i > 0:
            rels.append({'type': 'nested', 'i': int(i0), 'j': int(j0), 'hits': hs, 'in_i_j': int(in_i_j), 'in_j_i': int(in_j_i)})
            continue

        # Penetration: one-way entry + at least one true cross-point.
        if len(hs) >= 1:
            if in_i_j > 0 and in_j_i == 0:
                rels.append({'type': 'penetration', 'src': int(i0), 'dst': int(j0), 'hits': hs, 'in_src_dst': int(in_i_j)})
            elif in_j_i > 0 and in_i_j == 0:
                rels.append({'type': 'penetration', 'src': int(j0), 'dst': int(i0), 'hits': hs, 'in_src_dst': int(in_j_i)})

    reassigned_px_3c = 0
    nested_pairs = 0
    penetration_pairs = 0
    nested_guard_mask = np.zeros((H3_ds, W3_ds), dtype=bool)

    # Apply nested swap in enclosed cross zone.
    for rel in rels:
        if rel.get('type') != 'nested':
            continue
        i0 = int(rel['i']); j0 = int(rel['j'])
        hs = rel.get('hits', [])
        if len(hs) < 2:
            continue
        pts = np.asarray([h.get('p', [0.0, 0.0]) for h in hs], dtype=np.float64).reshape(-1, 2)
        mask_nested = np.zeros((H3_ds, W3_ds), dtype=bool)
        if len(pts) >= 3:
            hi = convex_hull_idx(pts)
            poly = pts[hi] if len(hi) >= 3 else np.zeros((0, 2), dtype=np.float64)
            if len(poly) >= 3:
                mask_nested = _poly_mask(poly, W3_ds, H3_ds)
        if not np.any(mask_nested):
            # fallback: use capsule-like band between first two intersections
            p0 = pts[0]; p1 = pts[1]
            v = p1 - p0
            vv = float(v[0] * v[0] + v[1] * v[1])
            YY, XX = np.indices((H3_ds, W3_ds), dtype=np.float32)
            if vv > 1e-6:
                t = ((XX - float(p0[0])) * float(v[0]) + (YY - float(p0[1])) * float(v[1])) / vv
                t = np.clip(t, 0.0, 1.0)
                qx = float(p0[0]) + t * float(v[0])
                qy = float(p0[1]) + t * float(v[1])
                d2 = (XX - qx) ** 2 + (YY - qy) ** 2
                mask_nested = d2 <= float((side_radius3 * 0.95) ** 2)
        mask_nested &= inside_3_ds
        if not np.any(mask_nested):
            continue

        pair_mask = mask_nested & (((region3_labels_ds == i0) | (region3_labels_ds == j0)))
        if not np.any(pair_mask):
            continue

        # straight-line bisection in overlap block (stable for 3+ crossings).
        before = region3_labels_ds.copy()

        sk_i = skel_masks3.get(i0, np.zeros((H3_ds, W3_ds), dtype=bool))
        sk_j = skel_masks3.get(j0, np.zeros((H3_ds, W3_ds), dtype=bool))

        fit = _fit_straight_bisector_from_two_masks(sk_i, sk_j, pair_mask)
        if fit is not None:
            m, u, ci, cj = fit
            left, right, side = _split_pair_mask_by_straight_bisector(pair_mask, m, u)

            # orient assignment by mean side of two skeleton supports
            mi = sk_i & pair_mask
            mj = sk_j & pair_mask
            yi, xi = np.where(mi)
            yj, xj = np.where(mj)
            side_i = float(np.mean(side[yi, xi])) if len(xi) > 0 else -1.0
            side_j = float(np.mean(side[yj, xj])) if len(xj) > 0 else 1.0

            if side_i <= side_j:
                take_i = left
                take_j = right
            else:
                take_i = right
                take_j = left

            region3_labels_ds[take_i] = np.int16(i0)
            region3_labels_ds[take_j] = np.int16(j0)

            nested_guard_mask |= pair_mask

            # debug for this pair
            rel['bisector'] = {
                'm': [float(m[0]), float(m[1])],
                'u': [float(u[0]), float(u[1])],
                'ci': [float(ci[0]), float(ci[1])],
                'cj': [float(cj[0]), float(cj[1])],
            }
        else:
            # fallback: distance-based split in overlap mask
            di = ndi.distance_transform_edt(~sk_i).astype(np.float32)
            dj = ndi.distance_transform_edt(~sk_j).astype(np.float32)
            take_i = pair_mask & (di <= dj)
            take_j = pair_mask & (~take_i)
            region3_labels_ds[take_i] = np.int16(i0)
            region3_labels_ds[take_j] = np.int16(j0)
            nested_guard_mask |= pair_mask
            rel['bisector'] = {'fallback': 'distance_split'}

        reassigned_px_3c += int(np.sum(region3_labels_ds != before))
        nested_pairs += 1

    # Apply penetration: skeleton of src inside dst hull is assigned to dst.
    for rel in rels:
        if rel.get('type') != 'penetration':
            continue
        src = int(rel.get('src', -1)); dst = int(rel.get('dst', -1))
        if src < 0 or dst < 0 or src >= len(mapped_items_3) or dst >= len(mapped_items_3):
            continue
        Hd = hulls3.get(dst, np.zeros((0, 2), dtype=np.float64))
        if len(Hd) < 3:
            continue
        hull_mask_d = _poly_mask(Hd, W3_ds, H3_ds)
        sk_src = skel_masks3.get(src, np.zeros((H3_ds, W3_ds), dtype=bool))
        mpen = sk_src & hull_mask_d & inside_3_ds & (~nested_guard_mask)
        if not np.any(mpen):
            continue
        before = region3_labels_ds.copy()
        region3_labels_ds[mpen] = np.int16(dst)
        reassigned_px_3c += int(np.sum(region3_labels_ds != before))
        penetration_pairs += 1

    # extra cleanup for enclosed islands in this parallel 3c branch
    labels_before_clean_3c = region3_labels_ds.copy()
    region3_labels_ds = _remove_enclosed_region_islands(region3_labels_ds, inside_3_ds, max_iter=128, mapped_items=mapped_items_3, line_w=max(1, int(round(args.line_width * max(sx3, sy3)))))
    clean_changed_3c = int(np.sum(region3_labels_ds != labels_before_clean_3c))

    # 3c debug stage 3: pure hull reclaimed map
    reclaimed_npz_path = out_dir / '3c_debug_pure_hull_reclaimed_region_labels.npz'
    np.savez_compressed(reclaimed_npz_path, labels=region3_labels_ds.astype(np.int16), W=np.array(W3_ds, dtype=np.int32), H=np.array(H3_ds, dtype=np.int32))
    region3_log['pure_hull_reclaimed_region_labels_npz'] = str(reclaimed_npz_path)

    # 3c debug stage 4: detached components map (compatibility placeholder)
    detached_path = out_dir / '3c_debug_pure_hull_detached_components.png'
    region3_log['pure_hull_detached_components_map'] = str(detached_path)
    region3_log['pure_hull_detached_component_count'] = 0
    region3_log['pure_hull_detached_pixels'] = 0
    region3_log['region3_source_override'] = 'pure_hull_reclaimed'

    # 3c debug stage 5: geodesic seed map placeholder metadata
    geodesic_path = out_dir / '3c_debug_geodesic_seed_region.png'
    geodesic_npz_path = out_dir / '3c_debug_geodesic_seed_region_labels.npz'
    region3_log['geodesic_seed_region_map'] = str(geodesic_path)
    region3_log['geodesic_seed_region_labels_npz'] = str(geodesic_npz_path)

    region3_vis_ds = np.zeros((H3_ds, W3_ds, 3), dtype=np.uint8)
    mk3 = region3_labels_ds >= 0
    region3_vis_ds[mk3] = palette3[region3_labels_ds[mk3] % len(palette3)]

    region3_log['side_rule_radius_px_ds'] = float(side_radius3)
    region3_log['side_rule_reassigned_pixels'] = int(reassigned_px_3c)
    region3_log['skeleton_nested_pairs'] = int(nested_pairs)
    region3_log['nested_mode'] = 'straight_bisector_split'
    region3_log['skeleton_penetration_pairs'] = int(penetration_pairs)
    region3_log['post_side_rule_island_cleanup_changed_pixels'] = int(clean_changed_3c)
    region3_log['nested_guard_pixels'] = int(np.sum(nested_guard_mask))

    side3_ds = _build_cross_side_bias_overlay_from_rules(
        rules3,
        W3_ds,
        H3_ds,
        mask_fg=inside_3_ds,
        radius_px=side_radius3,
    )

    if ds3 > 1:
        lab3_u16 = (region3_labels_ds.astype(np.int32) + 1).astype(np.uint16)
        lab3_hi = np.array(Image.fromarray(lab3_u16, mode='I;16').resize((W3_hi, H3_hi), Image.Resampling.NEAREST), dtype=np.uint16).astype(np.int32) - 1
        region3_labels = lab3_hi.astype(np.int16)
        region3_labels[~inside_3_hi] = -1

        region3_vis_hi = np.array(Image.fromarray(region3_vis_ds, mode='RGB').resize((W3_hi, H3_hi), Image.Resampling.NEAREST), dtype=np.uint8)
        region3_vis_hi[~inside_3_hi] = 0
        region3_out = region3_vis_hi

        side3_hi = np.array(Image.fromarray(side3_ds, mode='RGB').resize((W3_hi, H3_hi), Image.Resampling.NEAREST), dtype=np.uint8)
        side3_hi[~inside_3_hi] = 0
        side3_out = side3_hi
    else:
        region3_labels = region3_labels_ds.astype(np.int16)
        region3_labels[~inside_3_hi] = -1
        region3_out = region3_vis_ds
        side3_out = side3_ds

    region3_path = out_dir / '3c_region.png'
    Image.fromarray(region3_out, mode='RGB').save(region3_path)
    region3_npz_path = out_dir / '3c_region_labels.npz'
    np.savez_compressed(region3_npz_path, labels=region3_labels.astype(np.int16), W=np.array(W3_hi, dtype=np.int32), H=np.array(H3_hi, dtype=np.int32))
    region3_side_overlay_path = out_dir / '3c_region_side_bias_overlay.png'
    Image.fromarray(side3_out, mode='RGB').save(region3_side_overlay_path)
    region3_debug_reclaimed_path = out_dir / '3c_debug_pure_hull_reclaimed_region.png'
    Image.fromarray(region3_out, mode='RGB').save(region3_debug_reclaimed_path)
    region3_log['pure_hull_reclaimed_region_map'] = str(region3_debug_reclaimed_path)
    Image.fromarray(region3_out, mode='RGB').save(detached_path)
    Image.fromarray(region3_out, mode='RGB').save(geodesic_path)
    if ds3 > 1:
        d_u16 = (region3_labels_ds.astype(np.int32) + 1).astype(np.uint16)
        d_hi = np.array(Image.fromarray(d_u16, mode='I;16').resize((W3_hi, H3_hi), Image.Resampling.NEAREST), dtype=np.uint16).astype(np.int32) - 1
        np.savez_compressed(geodesic_npz_path, labels=d_hi.astype(np.int16), W=np.array(W3_hi, dtype=np.int32), H=np.array(H3_hi, dtype=np.int32))
    else:
        np.savez_compressed(geodesic_npz_path, labels=region3_labels.astype(np.int16), W=np.array(W3_hi, dtype=np.int32), H=np.array(H3_hi, dtype=np.int32))
    region3_log['output_canvas'] = {'W_hi': int(W3_hi), 'H_hi': int(H3_hi), 'W_ds': int(W3_ds), 'H_ds': int(H3_ds)}
    region3_log_path = out_dir / '3c_region_log.json'
    region3_log_path.write_text(json.dumps(region3_log, indent=2), encoding='utf-8')

    # smooth disabled: keep stage-2 projected skeleton unchanged
    smooth_push_events = 0
    no_overlap_iters_used = 0
    unresolved_cross = 0
    unresolved_contain = 0
    unresolved_near = 0

    smooth_path = out_dir / '4_smooth.png'
    smooth_vis = up_img.copy()
    ds = ImageDraw.Draw(smooth_vis)
    for it in mapped_items:
        P = it.get('mapped_projected', it['mapped'])
        E = it.get('edges_projected', it['edges'])
        for a, b in E:
            ds.line([(float(P[a, 0]), float(P[a, 1])), (float(P[b, 0]), float(P[b, 1]))], fill=(255, 70, 70), width=max(1, args.line_width))
        for x, y in P[::max(1, int(args.point_step))]:
            r = 1.8
            ds.ellipse((float(x - r), float(y - r), float(x + r), float(y + r)), fill=(255, 0, 0))
    smooth_vis.save(smooth_path)


    # stage-4 region partition map on high-res mask (0~4 stay low-res)
    region_src = Image.open(pipeline_input_png).convert('L')
    W_hi, H_hi = region_src.size
    region_rgb_hi = np.stack([np.asarray(region_src, dtype=np.uint8)] * 3, axis=-1)
    inside_hi = _build_inside_mask(region_rgb_hi, int(args.mask_thresh))

    ds = max(1, int(args.region_hires_downsample))
    if ds > 1:
        W_ds = max(8, int(np.ceil(W_hi / float(ds))))
        H_ds = max(8, int(np.ceil(H_hi / float(ds))))
    else:
        W_ds, H_ds = W_hi, H_hi

    sx = float(W_ds) / float(max(1, W))
    sy = float(H_ds) / float(max(1, H))
    mapped_items_region = _scale_mapped_items(mapped_items, sx, sy)

    if ds > 1:
        region_ds = np.array(region_src.resize((W_ds, H_ds), Image.Resampling.NEAREST), dtype=np.uint8)
        region_rgb_ds = np.stack([region_ds] * 3, axis=-1)
        inside_ds = _build_inside_mask(region_rgb_ds, int(args.mask_thresh))
    else:
        inside_ds = inside_hi

    region_refine_log = {
        'canvas': {'W_ds': int(W_ds), 'H_ds': int(H_ds)},
    }
    region_labels_ds, region_vis_ds = _render_region_map(
        mapped_items_region,
        W_ds,
        H_ds,
        mask_fg=inside_ds,
        line_w=max(1, int(round(args.line_width * max(sx, sy)))),
        debug_log=region_refine_log,
    )
    region_labels_rendered = region_labels_ds.copy()

    region_flow_source = str(args.region_flow_source)
    if region_flow_source in {'pure_hull', 'reclaimed'}:
        source_labels_ds = pure_labels_ds if region_flow_source == 'pure_hull' else region3_labels_ds
        region3_for_flow = np.asarray(source_labels_ds, dtype=np.int16)
        if region3_for_flow.shape != (H_ds, W_ds):
            lab3_u16 = (region3_for_flow.astype(np.int32) + 1).astype(np.uint16)
            lab3_rs = np.array(Image.fromarray(lab3_u16, mode='I;16').resize((W_ds, H_ds), Image.Resampling.NEAREST), dtype=np.uint16).astype(np.int32) - 1
            region3_for_flow = lab3_rs.astype(np.int16)
        region3_for_flow[~inside_ds] = -1

        region_labels_ds = region3_for_flow.copy()
        palette_nested = np.array([
            [230, 57, 70], [29, 53, 87], [69, 123, 157], [42, 157, 143],
            [233, 196, 106], [244, 162, 97], [231, 111, 81], [17, 138, 178],
            [85, 107, 47], [123, 44, 191], [181, 23, 158], [106, 76, 147],
        ], dtype=np.uint8)
        region_vis_ds = np.zeros((H_ds, W_ds, 3), dtype=np.uint8)
        mk_nested = region_labels_ds >= 0
        region_vis_ds[mk_nested] = palette_nested[region_labels_ds[mk_nested] % len(palette_nested)]
        region_refine_log['source_override'] = {
            'enabled': True,
            'source': region_flow_source,
            'source_artifact': '3c_debug_pure_hull_region' if region_flow_source == 'pure_hull' else '3c_debug_pure_hull_reclaimed_region',
            'source_shape': [int(source_labels_ds.shape[1]), int(source_labels_ds.shape[0])],
            'target_shape': [int(W_ds), int(H_ds)],
            'changed_vs_rendered_pixels': int(np.sum((region_labels_ds != region_labels_rendered) & inside_ds)),
        }
    else:
        region_refine_log['source_override'] = {
            'enabled': False,
            'source': 'rendered',
            'source_artifact': 'fresh_skeleton_distance_partition',
        }
    region_refine_log['nested_enabled'] = bool(args.nested)
    refine_region_flow = bool(region_flow_source == 'rendered' or args.region_refine_pure_hull)
    region_refine_log['post_source_refinement_enabled'] = bool(refine_region_flow)

    skel_fix_changed_ds = np.zeros((H_ds, W_ds), dtype=bool)
    # Temporarily short-circuit skeleton-priority relabeling:
    # keep cubic/overlap region seams untouched by later pixel-wise reassignment.
    if False and bool(args.region_skel_priority_fix):
        labels_before_skel_fix = region_labels_ds.copy()
        region_labels_ds, skel_fix_changed_ds, skel_fix_count = _skeleton_priority_fix(
            region_labels_ds,
            mapped_items_region,
            inside_ds,
            line_w=max(1, int(round(args.line_width * max(sx, sy)))),
            margin=float(args.region_skel_priority_margin),
            near_scale=float(args.region_skel_priority_near_scale),
        )
        # Lock overlap assignment: do not let skeleton-priority override overlap decisions.
        overlap_lock_ds = _compute_hull_overlap_mask(mapped_items_region, W_ds, H_ds, inside_ds)
        if np.any(overlap_lock_ds):
            changed_on_lock = overlap_lock_ds & (region_labels_ds != labels_before_skel_fix)
            if np.any(changed_on_lock):
                region_labels_ds[changed_on_lock] = labels_before_skel_fix[changed_on_lock]
            skel_fix_changed_ds[overlap_lock_ds] = False
            region_refine_log['skel_priority_locked_overlap_pixels'] = int(np.sum(changed_on_lock))

        # Re-apply enclosed-island cleanup after skel-priority stage.
        before_island2 = region_labels_ds.copy()
        region_labels_ds = _remove_enclosed_region_islands(region_labels_ds, inside_ds, max_iter=96, mapped_items=mapped_items_region, line_w=max(1, int(round(args.line_width * max(sx, sy)))))
        region_refine_log['post_skelfix_enclosed_island_changed_pixels'] = int(np.sum(region_labels_ds != before_island2))

        skel_fix_count = int(np.sum(skel_fix_changed_ds))
        region_refine_log['skel_priority_changed_pixels'] = int(skel_fix_count)

        # refresh vis after fix
        palette = np.array([
            [230, 90, 90], [90, 190, 230], [90, 210, 140], [230, 190, 90],
            [170, 120, 230], [230, 120, 170], [120, 230, 190], [210, 210, 210],
        ], dtype=np.uint8)
        region_vis_ds = np.zeros((H_ds, W_ds, 3), dtype=np.uint8)
        for k in range(len(mapped_items_region)):
            mk = (region_labels_ds == int(k)) & inside_ds
            if np.any(mk):
                region_vis_ds[mk] = palette[k % len(palette)]

    # keep a snapshot before thin-branch pruning
    region_labels_ds_pre_prune = region_labels_ds.copy()
    region_vis_ds_pre_prune = region_vis_ds.copy()

    thin_prune_enabled = bool(args.region_prune_thin_branches and refine_region_flow)
    thin_prune_stats = {'enabled': thin_prune_enabled, 'removed_pixels': 0, 'per_region_removed': {}}
    if thin_prune_enabled:
        before_prune = region_labels_ds.copy()
        region_labels_ds, thin_prune_stats_raw = _prune_unreachable_thin_branches(
            region_labels_ds,
            mapped_items_region,
            W_ds,
            H_ds,
            inside_ds,
            line_w=max(1, int(round(args.line_width * max(sx, sy)))),
            radius_scale=float(args.region_prune_radius_scale),
            spike_sdf_frac=float(args.region_prune_spike_sdf_frac),
            reach_scale=float(args.region_prune_reach_scale),
        )
        region_refine_log['thin_prune_changed_pixels'] = int(np.sum(region_labels_ds != before_prune))
        thin_prune_stats.update(thin_prune_stats_raw)
        # refresh visualization after relabel
        palette = np.array([
            [230, 90, 90], [90, 190, 230], [90, 210, 140], [230, 190, 90],
            [170, 120, 230], [230, 120, 170], [120, 230, 190], [210, 210, 210],
        ], dtype=np.uint8)
        region_vis_ds = np.zeros((H_ds, W_ds, 3), dtype=np.uint8)
        for k in range(len(mapped_items_region)):
            mk = (region_labels_ds == int(k)) & inside_ds
            if np.any(mk):
                region_vis_ds[mk] = palette[k % len(palette)]

    # 6d: conflict-band optimization for crossing/overlap cases. A selected
    # 3c partition is authoritative unless downstream refinement is explicit.
    if refine_region_flow:
        region_labels_ds, conflict_ds, conflict_log = _optimize_region_labels_conflict(
            region_labels_ds,
            mapped_items_region,
            inside_ds,
            line_w=max(1, int(round(args.line_width * max(sx, sy)))),
            conflict_margin_px=2.4,
        )
    else:
        conflict_ds = np.zeros((H_ds, W_ds), dtype=bool)
        conflict_log = {
            'enabled': False,
            'reason': 'authoritative_region_flow_source',
            'source': region_flow_source,
            'total_changed': 0,
        }
    region_refine_log['conflict_opt'] = conflict_log

    # refresh ds visualization after optimization
    palette = np.array([
        [230, 90, 90], [90, 190, 230], [90, 210, 140], [230, 190, 90],
        [170, 120, 230], [230, 120, 170], [120, 230, 190], [210, 210, 210],
    ], dtype=np.uint8)
    region_vis_ds = np.zeros((H_ds, W_ds, 3), dtype=np.uint8)
    for k in range(len(mapped_items_region)):
        mk = (region_labels_ds == int(k)) & inside_ds
        if np.any(mk):
            region_vis_ds[mk] = palette[k % len(palette)]

    # export conflict-band mask
    if ds > 1:
        c_u8 = (conflict_ds.astype(np.uint8) * 255)
        c_hi = np.array(Image.fromarray(c_u8, mode='L').resize((W_hi, H_hi), Image.Resampling.NEAREST), dtype=np.uint8)
        conflict_hi = (c_hi > 0) & inside_hi
    else:
        conflict_hi = conflict_ds & inside_hi
    conflict_vis = np.zeros((H_hi, W_hi, 3), dtype=np.uint8)
    conflict_vis[inside_hi] = np.array([24, 24, 24], dtype=np.uint8)
    conflict_vis[conflict_hi] = np.array([255, 225, 40], dtype=np.uint8)
    region_conflict_path = out_dir / '6d_conflict_band.png'
    Image.fromarray(conflict_vis, mode='RGB').save(region_conflict_path)

    if ds > 1:
        # nearest-neighbor lift back to high-res for final delivery
        lab_u16 = (region_labels_ds.astype(np.int32) + 1).astype(np.uint16)
        lab_hi = np.array(Image.fromarray(lab_u16, mode='I;16').resize((W_hi, H_hi), Image.Resampling.NEAREST), dtype=np.uint16).astype(np.int32) - 1
        region_labels = lab_hi.astype(np.int16)
        region_labels[~inside_hi] = -1

        vis_hi = np.array(Image.fromarray(region_vis_ds, mode='RGB').resize((W_hi, H_hi), Image.Resampling.NEAREST), dtype=np.uint8)
        vis_hi[~inside_hi] = 0
        region_vis = vis_hi
    else:
        region_labels = region_labels_ds
        region_vis = region_vis_ds

    # export pre-prune region map/labels
    if ds > 1:
        lab0_u16 = (region_labels_ds_pre_prune.astype(np.int32) + 1).astype(np.uint16)
        lab0_hi = np.array(Image.fromarray(lab0_u16, mode='I;16').resize((W_hi, H_hi), Image.Resampling.NEAREST), dtype=np.uint16).astype(np.int32) - 1
        region_labels_pre_prune = lab0_hi.astype(np.int16)
        region_labels_pre_prune[~inside_hi] = -1

        vis0_hi = np.array(Image.fromarray(region_vis_ds_pre_prune, mode='RGB').resize((W_hi, H_hi), Image.Resampling.NEAREST), dtype=np.uint8)
        vis0_hi[~inside_hi] = 0
        region_vis_pre_prune = vis0_hi
    else:
        region_labels_pre_prune = region_labels_ds_pre_prune
        region_vis_pre_prune = region_vis_ds_pre_prune

    region_map_pre_prune_path = out_dir / '6a_region_map_pre_prune.png'
    Image.fromarray(region_vis_pre_prune, mode='RGB').save(region_map_pre_prune_path)
    region_npz_pre_prune_path = out_dir / '6a_region_labels_pre_prune.npz'
    np.savez_compressed(region_npz_pre_prune_path, labels=region_labels_pre_prune.astype(np.int16), W=np.array(W_hi, dtype=np.int32), H=np.array(H_hi, dtype=np.int32))

    # 6b: per-region SDF (pre-prune labels)
    sdf_img = np.zeros((H_hi, W_hi), dtype=np.float32)
    for k in range(len(mapped_items)):
        mk = (region_labels_pre_prune == int(k)) & inside_hi
        if not np.any(mk):
            continue
        dk = ndi.distance_transform_edt(mk).astype(np.float32)
        sdf_img[mk] = dk[mk]
    sdf_vis = np.zeros((H_hi, W_hi), dtype=np.uint8)
    if np.any(inside_hi):
        vmax = float(np.percentile(sdf_img[inside_hi], 99.0))
        vmax = max(vmax, 1e-6)
        sdf_vis[inside_hi] = np.clip(np.round(255.0 * (sdf_img[inside_hi] / vmax)), 0, 255).astype(np.uint8)
    region_sdf_path = out_dir / '6b_region_sdf.png'
    Image.fromarray(sdf_vis, mode='L').save(region_sdf_path)

    # 6g: spike candidates visualization (from pre-prune labels)
    spike_ds = _compute_spike_candidate_mask(
        region_labels_ds_pre_prune,
        mapped_items_region,
        inside_ds,
        line_w=max(1, int(round(args.line_width * max(sx, sy)))),
        radius_scale=float(args.region_prune_radius_scale),
        spike_sdf_frac=float(args.region_prune_spike_sdf_frac),
    )
    if ds > 1:
        sp_u8 = (spike_ds.astype(np.uint8) * 255)
        sp_hi = np.array(Image.fromarray(sp_u8, mode='L').resize((W_hi, H_hi), Image.Resampling.NEAREST), dtype=np.uint8)
        spike_hi = (sp_hi > 0) & inside_hi
    else:
        spike_hi = spike_ds & inside_hi
    spike_vis = np.zeros((H_hi, W_hi, 3), dtype=np.uint8)
    spike_vis[inside_hi] = np.array([32, 32, 32], dtype=np.uint8)
    spike_vis[spike_hi] = np.array([255, 64, 64], dtype=np.uint8)
    region_spike_path = out_dir / '6g_spike_candidates.png'
    Image.fromarray(spike_vis, mode='RGB').save(region_spike_path)

    # 6f: skeleton-priority reassignment mask (upsampled to high-res)
    if ds > 1:
        sk_u8 = skel_fix_changed_ds.astype(np.uint8) * 255
        sk_hi = np.array(Image.fromarray(sk_u8, mode='L').resize((W_hi, H_hi), Image.Resampling.NEAREST), dtype=np.uint8)
        skel_fix_mask_hi = sk_hi > 0
    else:
        skel_fix_mask_hi = skel_fix_changed_ds
    skel_fix_mask_hi &= inside_hi
    region_skel_fix_path = out_dir / '6f_reassigned_by_skeleton_priority.png'
    Image.fromarray((skel_fix_mask_hi.astype(np.uint8) * 255), mode='L').save(region_skel_fix_path)

    region_map_path = out_dir / '6_region_map.png'
    Image.fromarray(region_vis, mode='RGB').save(region_map_path)
    region_npz_path = out_dir / '6_region_labels.npz'
    np.savez_compressed(region_npz_path, labels=region_labels.astype(np.int16), W=np.array(W_hi, dtype=np.int32), H=np.array(H_hi, dtype=np.int32))

    region_flow_log_path = out_dir / '6c_region_flow_log.json'
    region_refine_log['final_fg_pixels'] = int(np.sum(region_labels_ds >= 0))
    region_refine_log['downsample'] = int(ds)
    region_refine_log['thin_prune_stats'] = thin_prune_stats
    region_flow_log_path.write_text(json.dumps(region_refine_log, indent=2), encoding='utf-8')

    # Deferred i/l placement from region: fit representative line in own region, angle-limited to original skeleton.
    if bool(args.il_region_line_place):
        il_fit_logs = []
        for k, it in enumerate(mapped_items):
            if not bool(it.get('il_defer_place', False)):
                continue
            it_reg = mapped_items_region[k]
            P_ref_ds = np.asarray(it_reg.get('mapped_projected', it_reg.get('mapped', np.zeros((0, 2)))), dtype=np.float64).reshape(-1, 2)
            E_ref = it.get('edges_projected', it.get('edges', []))
            if str(it.get('char', '')).lower() == 'i':
                vP = np.asarray(it.get('il_virtual_ref_pts', P_ref_ds), dtype=np.float64).reshape(-1, 2)
                vE = it.get('il_virtual_ref_edges', E_ref)
                vS = it.get('il_virtual_ref_strokes', None)
                keep_dir = bool(it.get('il_keep_ref_direction', False))
                P_new_ds, fit_info = _fit_i_virtual_from_region(
                    region_labels_ds,
                    inside_ds,
                    region_idx=k,
                    line_ref_P=P_ref_ds,
                    line_ref_edges=E_ref,
                    virt_ref_P=vP,
                    virt_ref_edges=vE,
                    virt_ref_strokes=vS,
                    max_angle_deg=float(args.il_region_line_max_angle_deg),
                    keep_ref_direction=keep_dir,
                )
            else:
                P_new_ds, fit_info = _fit_il_line_from_region(
                    region_labels_ds,
                    inside_ds,
                    region_idx=k,
                    ref_P=P_ref_ds,
                    ref_edges=E_ref,
                    max_angle_deg=float(args.il_region_line_max_angle_deg),
                )
            rec = {
                'char': str(it.get('char', '?')),
                'target_letter_index': int(it.get('idx', -1)),
                'region_index': int(k),
            }
            rec.update(fit_info)
            if P_new_ds is not None:
                P_new = P_new_ds.copy()
                P_new[:, 0] /= max(1e-9, sx)
                P_new[:, 1] /= max(1e-9, sy)
                it['mapped_projected'] = P_new
                rec['applied'] = True
            else:
                rec['applied'] = False
            il_fit_logs.append(rec)

            # reflect result into per-letter report for traceability
            for rr in report:
                if int(rr.get('target_letter_index', -9999)) == int(it.get('idx', -1)) and str(rr.get('char', '')) == str(it.get('char', '')):
                    rr['il_region_line_fit'] = rec
                    break
        region_refine_log['il_region_line_fit'] = il_fit_logs
        region_flow_log_path.write_text(json.dumps(region_refine_log, indent=2), encoding='utf-8')

    # export stage-6h PRE skeleton snapshot (before region fill stretch / overlay)
    stage6h_pre_npz = out_dir / '6h_pre_region_fill_skeleton.npz'
    npz6h_pre_payload = {
        'W': np.array(W, dtype=np.int32),
        'H': np.array(H, dtype=np.int32),
        'letters': np.array(''.join(letters)),
        'edge_start': np.array(int(args.edge_start), dtype=np.int32),
    }
    for it in mapped_items:
        idx = int(it['idx'])
        P = np.asarray(it.get('mapped_projected', it.get('mapped', np.zeros((0, 2)))), dtype=np.float64).reshape(-1, 2)
        E = np.asarray(it.get('edges_projected', it.get('edges', [])), dtype=np.int32).reshape(-1, 2)
        npz6h_pre_payload[f'skel_P_edge_{idx:03d}'] = P
        npz6h_pre_payload[f'skel_G_edge_{idx:03d}'] = E
        npz6h_pre_payload[f'skel_char_edge_{idx:03d}'] = np.array(str(it.get('char', '')))
        HULL = np.asarray(it.get('hull_t', np.zeros((0, 2))), dtype=np.float64).reshape(-1, 2)
        if len(HULL) < 3 and len(P) >= 3:
            hi = convex_hull_idx(P)
            HULL = np.asarray(P[hi], dtype=np.float64).reshape(-1, 2)
        npz6h_pre_payload[f'hull_P_edge_{idx:03d}'] = HULL
    np.savez_compressed(stage6h_pre_npz, **npz6h_pre_payload)

    # 6h: per-region anisotropic stretch visualization (maximize sx,sy>1 without leaving own region)
    region_fill_logs = []
    region_fill_overlay_path = out_dir / '6h_region_fill_stretch_overlay.png'
    region_fill_vis = up_img.copy()
    dfill = ImageDraw.Draw(region_fill_vis)
    for k, it in enumerate(mapped_items):
        P_base = np.asarray(it.get('mapped_projected', it.get('mapped', np.zeros((0, 2)))), dtype=np.float64).reshape(-1, 2)
        E_base = it.get('edges_projected', it.get('edges', []))
        if len(P_base) == 0:
            region_fill_logs.append({
                'char': str(it.get('char', '?')),
                'target_letter_index': int(it.get('idx', -1)),
                'region_index': int(k),
                'ok': False,
                'reason': 'empty_skeleton',
                'sx': 1.0,
                'sy': 1.0,
            })
            continue

        if str(it.get('char', '')).lower() == 'i' and str(it.get('src_kind', '')) == 'target_passthrough':
            P_fill = P_base.copy()
            fit = {'ok': True, 'reason': 'passthrough_keep', 'sx': 1.0, 'sy': 1.0}
            it['mapped_6h'] = P_fill.copy()
        else:
            P_ds = P_base.copy()
            P_ds[:, 0] *= sx
            P_ds[:, 1] *= sy
            allow_one_sided = (not bool(it.get('il_defer_place', False)))
            ch_lower = str(it.get('char', '')).lower()
            if str(args.fit_mode) == 'legacy' and ch_lower in {'i', 'l'}:
                ax_il = _endpoints_axis(P_ds, E_base)
                if ax_il is not None:
                    _p0, _p1, d_il = ax_il
                    P_fill_ds, fit = _solve_region_fill_stretch_axis_locked(
                        P_ds,
                        E_base,
                        region_labels_ds,
                        inside_ds,
                        k,
                        axis_u=d_il,
                        allow_one_sided=allow_one_sided,
                    )
                else:
                    P_fill_ds, fit = _solve_region_fill_stretch(P_ds, E_base, region_labels_ds, inside_ds, k, allow_one_sided=allow_one_sided)
                    fit = dict(fit)
                    fit['axis_locked'] = False
                    fit['reason'] = str(fit.get('reason', 'no_axis_fallback')) + '_fallback_no_axis'
            else:
                P_fill_ds, fit = _solve_region_fill_stretch(P_ds, E_base, region_labels_ds, inside_ds, k, allow_one_sided=allow_one_sided)
            P_fill = P_fill_ds.copy()
            P_fill[:, 0] /= max(1e-9, sx)
            P_fill[:, 1] /= max(1e-9, sy)
            it['mapped_6h'] = P_fill.copy()

        rec = {
            'char': str(it.get('char', '?')),
            'target_letter_index': int(it.get('idx', -1)),
            'region_index': int(k),
            'ok': bool(fit.get('ok', False)),
            'reason': str(fit.get('reason', 'unknown')),
            'sx': float(fit.get('sx', 1.0)),
            'sy': float(fit.get('sy', 1.0)),
        }
        if 'center' in fit:
            rec['center_ds'] = fit['center']
        if 'anchor_mode' in fit:
            rec['anchor_mode'] = fit['anchor_mode']
        region_fill_logs.append(rec)

        for a, b in E_base:
            a = int(a); b = int(b)
            if 0 <= a < len(P_base) and 0 <= b < len(P_base) and a != b:
                dfill.line([(float(P_base[a, 0]), float(P_base[a, 1])), (float(P_base[b, 0]), float(P_base[b, 1]))], fill=(140, 140, 140), width=max(1, args.line_width))
        for a, b in E_base:
            a = int(a); b = int(b)
            if 0 <= a < len(P_fill) and 0 <= b < len(P_fill) and a != b:
                dfill.line([(float(P_fill[a, 0]), float(P_fill[a, 1])), (float(P_fill[b, 0]), float(P_fill[b, 1]))], fill=(255, 180, 40), width=max(1, args.line_width))

    region_fill_vis.save(region_fill_overlay_path)
    region_refine_log['region_fill_stretch'] = region_fill_logs
    region_flow_log_path.write_text(json.dumps(region_refine_log, indent=2), encoding='utf-8')


    # export stage-6h skeleton snapshot for fallback/debug (exact same payload schema as final npz)
    stage6h_npz = out_dir / '6h_skeleton.npz'
    npz6_payload = {
        'W': np.array(W, dtype=np.int32),
        'H': np.array(H, dtype=np.int32),
        'letters': np.array(''.join(letters)),
        'edge_start': np.array(int(args.edge_start), dtype=np.int32),
    }
    for it in mapped_items:
        idx = int(it['idx'])
        P = np.asarray(it.get('mapped_6h', it.get('mapped_projected', it['mapped'])), dtype=np.float64).reshape(-1, 2)
        E = np.asarray(it.get('edges_projected', it['edges']), dtype=np.int32).reshape(-1, 2)
        npz6_payload[f'skel_P_edge_{idx:03d}'] = P
        npz6_payload[f'skel_G_edge_{idx:03d}'] = E
        npz6_payload[f'skel_char_edge_{idx:03d}'] = np.array(str(it.get('char', '')))
        HULL = np.asarray(it.get('hull_t', np.zeros((0, 2))), dtype=np.float64).reshape(-1, 2)
        if len(HULL) < 3 and len(P) >= 3:
            hi = convex_hull_idx(P)
            HULL = np.asarray(P[hi], dtype=np.float64).reshape(-1, 2)
        npz6_payload[f'hull_P_edge_{idx:03d}'] = HULL
    np.savez_compressed(stage6h_npz, **npz6_payload)


    # 6i: i virtual skeleton re-sampling on top of 6h skeleton
    stage6i_overlay_path = out_dir / '6i_i_resampled_overlay.png'
    final_skeleton_overlay_path = out_dir / '6_final_skeleton_overlay.png'
    stage6i_debug_path = out_dir / '6i_debug_i_profile.json'
    i_debug = []
    final_mask_projection_logs = []
    vis6i = up_img.copy()
    d6i = ImageDraw.Draw(vis6i)
    for k, it in enumerate(mapped_items):
        ch = str(it.get('char', '')).lower()
        if str(args.final_skeleton_source) == 'pure_hull_reoccupy':
            P6h = np.asarray(it.get('mapped_projected', it.get('mapped', np.zeros((0, 2)))), dtype=np.float64).reshape(-1, 2)
        else:
            P6h = np.asarray(it.get('mapped_6h', it.get('mapped_projected', it.get('mapped', np.zeros((0, 2))))), dtype=np.float64).reshape(-1, 2)
        E = it.get('edges_projected', it.get('edges', []))
        if str(args.final_skeleton_source) == 'region_fill' and str(args.fit_mode) == 'legacy' and ch == 'i':
            vP = np.asarray(it.get('il_virtual_ref_pts', it.get('tgt_pts', P6h)), dtype=np.float64).reshape(-1, 2)
            vE = it.get('il_virtual_ref_edges', it.get('tgt_edges', E))
            # Unified flow: always use 6h i skeleton as geometry carrier, and reference i profile as spacing target.
            Pi, dbg_i = _resample_i_from_reference_spacing(P6h, E, vP, vE, return_debug=True)
            it['mapped_6i'] = (Pi.copy() if Pi is not None else P6h.copy())
            irec = {
                'char': str(it.get('char', '?')),
                'target_letter_index': int(it.get('idx', -1)),
                'src_kind': str(it.get('src_kind', '')),
                'passthrough': bool(str(it.get('src_kind', '')) == 'target_passthrough'),
                'p6h_points': int(len(P6h)),
                'pref_points': int(len(vP)),
                'resampled_points': int(len(it['mapped_6i'])),
                'method': 'reference_spacing',
            }
            if isinstance(dbg_i, dict):
                irec.update(dbg_i)
            i_debug.append(irec)
        else:
            it['mapped_6i'] = P6h.copy()

        Pdraw = np.asarray(it.get('mapped_6i', P6h), dtype=np.float64).reshape(-1, 2)
        projection_domain = fit_inside_mask
        projection_domain_name = 'mask'
        if str(args.final_skeleton_source) == 'pure_hull_reoccupy':
            Pdraw, final_projection = _similarity_fit_inside_mask(Pdraw, E, fit_inside_mask)
            projection_domain_name = 'shape_preserving_mask'
        elif region_labels.shape == fit_inside_mask.shape:
            own_region_hi = (region_labels == int(k)) & fit_inside_mask
            if np.any(own_region_hi):
                projection_domain = own_region_hi
                projection_domain_name = 'own_region'
            Pdraw, final_projection = _strict_project_until_inside(Pdraw, E, projection_domain, max_iter=max(120, int(args.project_iters)))
            if not bool(final_projection.get('converged', False)) and projection_domain_name == 'own_region':
                Pdraw, final_projection = _strict_project_until_inside(Pdraw, E, fit_inside_mask, max_iter=max(120, int(args.project_iters)))
                projection_domain_name = 'mask_fallback'
        else:
            Pdraw, final_projection = _strict_project_until_inside(Pdraw, E, projection_domain, max_iter=max(120, int(args.project_iters)))
        it['mapped_6i'] = Pdraw.copy()
        final_mask_projection_logs.append({
            'char': str(it.get('char', '?')),
            'target_letter_index': int(it.get('idx', -1)),
            'domain': projection_domain_name,
            **final_projection,
        })
        for a, b in E:
            a = int(a); b = int(b)
            if 0 <= a < len(Pdraw) and 0 <= b < len(Pdraw) and a != b:
                d6i.line([(float(Pdraw[a, 0]), float(Pdraw[a, 1])), (float(Pdraw[b, 0]), float(Pdraw[b, 1]))], fill=(255, 210, 40), width=max(1, args.line_width))
    vis6i.save(stage6i_overlay_path)
    vis6i.save(final_skeleton_overlay_path)
    stage6i_debug_path.write_text(json.dumps({'items': i_debug, 'final_mask_projection': final_mask_projection_logs}, indent=2), encoding='utf-8')

    # export stage-6 (after 6i) skeleton for downstream tools
    stage6_npz = out_dir / '6_skeleton.npz'
    npz6f_payload = {
        'W': np.array(W, dtype=np.int32),
        'H': np.array(H, dtype=np.int32),
        'letters': np.array(''.join(letters)),
        'edge_start': np.array(int(args.edge_start), dtype=np.int32),
    }
    for it in mapped_items:
        idx = int(it['idx'])
        P = np.asarray(it.get('mapped_6i', it.get('mapped_6h', it.get('mapped_projected', it['mapped']))), dtype=np.float64).reshape(-1, 2)
        E = np.asarray(it.get('edges_projected', it['edges']), dtype=np.int32).reshape(-1, 2)
        npz6f_payload[f'skel_P_edge_{idx:03d}'] = P
        npz6f_payload[f'skel_G_edge_{idx:03d}'] = E
        npz6f_payload[f'skel_char_edge_{idx:03d}'] = np.array(str(it.get('char', '')))
        HULL = np.asarray(it.get('hull_t', np.zeros((0, 2))), dtype=np.float64).reshape(-1, 2)
        if len(HULL) < 3 and len(P) >= 3:
            hi = convex_hull_idx(P)
            HULL = np.asarray(P[hi], dtype=np.float64).reshape(-1, 2)
        npz6f_payload[f'hull_P_edge_{idx:03d}'] = HULL
    np.savez_compressed(stage6_npz, **npz6f_payload)

    # 8: final region map regenerated from stage-6i skeleton with stronger smooth seams
    final_region_log = {
        'canvas': {'W_ds': int(W_ds), 'H_ds': int(H_ds)},
        'source': 'stage6i',
    }
    mapped_items_region_6i = _scale_mapped_items(mapped_items, sx, sy)
    region8_labels_ds, region8_vis_ds, region8_dbg = _render_final_region_map_from_6i(
        mapped_items_region_6i,
        W_ds,
        H_ds,
        mask_fg=inside_ds,
        line_w=max(1, int(round(args.line_width * max(sx, sy)))),
        debug_log=final_region_log,
        base_labels=region_labels_ds,
        conflict_mask=conflict_ds,
        return_debug_maps=True,
    )
    if ds > 1:
        lab8_u16 = (region8_labels_ds.astype(np.int32) + 1).astype(np.uint16)
        lab8_hi = np.array(Image.fromarray(lab8_u16, mode='I;16').resize((W_hi, H_hi), Image.Resampling.NEAREST), dtype=np.uint16).astype(np.int32) - 1
        region8_labels = lab8_hi.astype(np.int16)
        region8_labels[~inside_hi] = -1

        vis8_hi = np.array(Image.fromarray(region8_vis_ds, mode='RGB').resize((W_hi, H_hi), Image.Resampling.NEAREST), dtype=np.uint8)
        vis8_hi[~inside_hi] = 0
        region8_vis = vis8_hi
    else:
        region8_labels = region8_labels_ds
        region8_vis = region8_vis_ds

    final_region_map_path = out_dir / '8_final_region.png'
    Image.fromarray(region8_vis, mode='RGB').save(final_region_map_path)
    final_region_npz_path = out_dir / '8_final_region_labels.npz'
    np.savez_compressed(final_region_npz_path, labels=region8_labels.astype(np.int16), W=np.array(W_hi, dtype=np.int32), H=np.array(H_hi, dtype=np.int32))

    enclave_ds = np.asarray(region8_dbg.get('topology_enclave_mask', np.zeros((H_ds, W_ds), dtype=bool)), dtype=bool)
    changed_ds = np.asarray(region8_dbg.get('topology_reassigned_mask', np.zeros((H_ds, W_ds), dtype=bool)), dtype=bool)
    anychg_ds = np.asarray(region8_dbg.get('topology_changed_any', np.zeros((H_ds, W_ds), dtype=bool)), dtype=bool)

    if ds > 1:
        enclave_hi = np.array(Image.fromarray((enclave_ds.astype(np.uint8) * 255), mode='L').resize((W_hi, H_hi), Image.Resampling.NEAREST), dtype=np.uint8)
        changed_hi = np.array(Image.fromarray((changed_ds.astype(np.uint8) * 255), mode='L').resize((W_hi, H_hi), Image.Resampling.NEAREST), dtype=np.uint8)
        anychg_hi = np.array(Image.fromarray((anychg_ds.astype(np.uint8) * 255), mode='L').resize((W_hi, H_hi), Image.Resampling.NEAREST), dtype=np.uint8)
        enclave_hi[~inside_hi] = 0
        changed_hi[~inside_hi] = 0
        anychg_hi[~inside_hi] = 0
    else:
        enclave_hi = enclave_ds.astype(np.uint8) * 255
        changed_hi = changed_ds.astype(np.uint8) * 255
        anychg_hi = anychg_ds.astype(np.uint8) * 255

    topo_enclave_path = out_dir / '8a_topology_enclave_candidates.png'
    topo_changed_path = out_dir / '8b_topology_reassigned_mask.png'
    topo_anychanged_path = out_dir / '8c_topology_final_changed_mask.png'
    Image.fromarray(enclave_hi, mode='L').save(topo_enclave_path)
    Image.fromarray(changed_hi, mode='L').save(topo_changed_path)
    Image.fromarray(anychg_hi, mode='L').save(topo_anychanged_path)

    final_region_log['topology_debug_maps'] = {
        'enclave_candidates': str(topo_enclave_path),
        'reassigned_mask': str(topo_changed_path),
        'final_changed_mask': str(topo_anychanged_path),
    }
    final_region_log['topology_purify_runtime'] = region8_dbg.get('topology_log', {})

    final_region_log_path = out_dir / '8_final_region_log.json'
    final_region_log_path.write_text(json.dumps(final_region_log, indent=2), encoding='utf-8')

    # final skeleton visualization after all post-region adjustments (including deferred i/l).
    final_overlay_path = out_dir / '5b_final_projected_skeleton_overlay.png'
    final_vis = up_img.copy()
    df = ImageDraw.Draw(final_vis)
    for it in mapped_items:
        P = np.asarray(it.get('mapped_projected', it.get('mapped', np.zeros((0, 2)))), dtype=np.float64).reshape(-1, 2)
        E = it.get('edges_projected', it.get('edges', []))
        for a, b in E:
            a = int(a); b = int(b)
            if 0 <= a < len(P) and 0 <= b < len(P) and a != b:
                df.line([(float(P[a, 0]), float(P[a, 1])), (float(P[b, 0]), float(P[b, 1]))], fill=(255, 70, 70), width=max(1, args.line_width))
        for x, y in P[::max(1, int(args.point_step))]:
            r = 1.8
            df.ellipse((float(x - r), float(y - r), float(x + r), float(y + r)), fill=(255, 0, 0))
    final_vis.save(final_overlay_path)

    # export final projected skeletons as npz
    final_npz = out_dir / '5_final_projected_skeleton.npz'
    npz_payload = {
        'W': np.array(W, dtype=np.int32),
        'H': np.array(H, dtype=np.int32),
        'letters': np.array(''.join(letters)),
        'edge_start': np.array(int(args.edge_start), dtype=np.int32),
    }
    for it in mapped_items:
        idx = int(it['idx'])
        P = np.asarray(it.get('mapped_projected', it['mapped']), dtype=np.float64).reshape(-1, 2)
        E = np.asarray(it.get('edges_projected', it['edges']), dtype=np.int32).reshape(-1, 2)
        npz_payload[f'skel_P_edge_{idx:03d}'] = P
        npz_payload[f'skel_G_edge_{idx:03d}'] = E
        npz_payload[f'skel_char_edge_{idx:03d}'] = np.array(str(it.get('char', '')))
        HULL = np.asarray(it.get('hull_t', np.zeros((0, 2))), dtype=np.float64).reshape(-1, 2)
        if len(HULL) < 3 and len(P) >= 3:
            hi = convex_hull_idx(P)
            HULL = np.asarray(P[hi], dtype=np.float64).reshape(-1, 2)
        npz_payload[f'hull_P_edge_{idx:03d}'] = HULL
    np.savez_compressed(final_npz, **npz_payload)

    out_json = out_dir / 'summary.json'
    out_json.write_text(json.dumps({
        'input_png': str(input_png),
        'pipeline_input_png': str(pipeline_input_png),  # used for high-res region stage only
        'target_npz': str(target_npz),
        'std_dir': str(std_dir),
        'letters': ''.join(letters),
        'canvas_size': [W, H],
        'outputs': {
            'upscaled_input': str(up_path),
            'overlay_stage1': str(out_img),
            'overlay_stage2': str(out_img2),
            'overlay_tail_restore_debug': str(tail_dbg_path),
            'overlay_cross_letter_intersections': str(xvis_path),
            'overlay_cross_side_bias': str(xside_overlay_path),
            'cross_side_rules_json': str(xside_rules_path),
            'region_3c_map': str(region3_path),
            'region_3c_labels_npz': str(region3_npz_path),
            'region_3c_side_bias_overlay': str(region3_side_overlay_path),
            'region_3c_log': str(region3_log_path),
            'pure_hull_reoccupy_overlay': str(reoccupy_overlay_path),
            'pure_hull_reoccupy_log': str(reoccupy_log_path),
            'overlay_smooth': str(smooth_path),
            'endpoint_hull_corner_debug_json': str(endpoint_debug_path),
            'endpoint_hull_corner_debug_overlay': str(endpoint_debug_overlay_path),
            'final_projected_skeleton_npz': str(final_npz),
            'final_projected_skeleton_overlay': str(final_overlay_path),
            'region_map_pre_prune': str(region_map_pre_prune_path),
            'region_labels_pre_prune_npz': str(region_npz_pre_prune_path),
            'region_sdf': str(region_sdf_path),
            'region_spike_candidates': str(region_spike_path),
            'region_skel_priority_fix_mask': str(region_skel_fix_path),
            'region_flow_log': str(region_flow_log_path),
            'region_conflict_band': str(region_conflict_path),
            'region_fill_stretch_overlay': str(region_fill_overlay_path),
            'stage6h_pre_region_fill_skeleton_npz': str(stage6h_pre_npz),
            'stage6h_skeleton_npz': str(stage6h_npz),
            'stage6i_overlay': str(stage6i_overlay_path),
            'final_skeleton_overlay': str(final_skeleton_overlay_path),
            'stage6i_debug_i_profile': str(stage6i_debug_path),
            'stage6_skeleton_npz': str(stage6_npz),
            'region_map': str(region_map_path),
            'region_labels_npz': str(region_npz_path),
            'final_region_map': str(final_region_map_path),
            'final_region_labels_npz': str(final_region_npz_path),
            'final_region_log': str(final_region_log_path),
            'final_region_topology_enclave_candidates': str(topo_enclave_path),
            'final_region_topology_reassigned_mask': str(topo_changed_path),
            'final_region_topology_changed_mask': str(topo_anychanged_path),
        },
        'project_params': {'fit_mode': str(args.fit_mode), 'graph_arap': vars(graph_arap_config), 'mask_thresh': int(args.mask_thresh), 'zoom': float(args.zoom), 'nested': bool(args.nested), 'region_flow_source': str(args.region_flow_source), 'region_refine_pure_hull': bool(args.region_refine_pure_hull), 'project_iters': int(args.project_iters), 'project_mode': str(getattr(args, 'project_mode', 'legacy')), 'reverse_min_bad_edges': int(args.reverse_min_bad_edges), 'reverse_min_bad_ratio': float(args.reverse_min_bad_ratio), 'endpoint_hull_corner_attach': bool(args.endpoint_hull_corner_attach), 'endpoint_hull_corner_max_stretch_ratio': float(args.endpoint_hull_corner_max_stretch_ratio), 'endpoint_hull_corner_ext_check_px': float(args.endpoint_hull_corner_ext_check_px), 'hull_rotfit_prealign': bool(args.hull_rotfit_prealign), 'hull_rotfit_max_scale': float(args.hull_rotfit_max_scale), 'hull_rotfit_angle_step_deg': float(args.hull_rotfit_angle_step_deg), 'hull_hybrid': bool(hull_hybrid_enabled), 'hull_hybrid_spec': str(hull_hybrid_raw), 'hull_hybrid_legacy': bool(hull_hybrid_legacy), 'hull_hybrid_letters': ''.join(sorted(hull_hybrid_letters)), 'hull_hybrid_off': sorted([int(x) for x in hull_hybrid_off]), 'hull_hybrid_abs': sorted([int(x) for x in hull_hybrid_abs]), 'passthrough_letters': ''.join(sorted(passthrough_letters)), 'passthrough_off': sorted([int(x) for x in passthrough_off]), 'passthrough_abs': sorted([int(x) for x in passthrough_abs]), 'concave_tps_letters': ''.join(sorted(concave_tps_letters)), 'concave_tps_off': sorted([int(x) for x in concave_tps_off]), 'concave_tps_abs': sorted([int(x) for x in concave_tps_abs]), 'mvc_spec': str(getattr(args, 'mvc', '') or ''), 'mvc_letters': ''.join(sorted(mvc_letters)), 'mvc_off': sorted([int(x) for x in mvc_off]), 'mvc_abs': sorted([int(x) for x in mvc_abs]), 'drop_outside_single_chain_no_head_spec': str(drop_single_chain_no_head_raw), 'drop_outside_single_chain_no_head_all': bool(drop_single_chain_no_head_all), 'drop_outside_single_chain_no_head_letters': ''.join(sorted(drop_single_chain_no_head_letters)), 'drop_outside_single_chain_no_head_off': sorted([int(x) for x in drop_single_chain_no_head_off]), 'drop_outside_single_chain_no_head_abs': sorted([int(x) for x in drop_single_chain_no_head_abs]), 'hull_auto_select': bool(args.hull_auto_select), 'il_region_line_place': bool(args.il_region_line_place), 'il_region_line_max_angle_deg': float(args.il_region_line_max_angle_deg)},
        'pure_hull_reoccupy': {
            'enabled': bool(args.pure_hull_reoccupy),
            'min_scale': float(args.pure_hull_reoccupy_min_scale),
            'max_scale': float(args.pure_hull_reoccupy_max_scale),
            'max_anisotropy': float(args.pure_hull_reoccupy_max_anisotropy),
            'max_shear': float(args.pure_hull_reoccupy_max_shear),
            'target_coverage': float(args.pure_hull_reoccupy_target_coverage),
            'coverage_floor': float(args.pure_hull_reoccupy_coverage_floor),
            'elastic_strength': float(args.pure_hull_reoccupy_elastic_strength),
            'final_skeleton_source': str(args.final_skeleton_source),
        },
        'sdf_upscale': sdf_info,
        'region_compute': {'lowres_canvas': [W, H], 'highres_canvas': [W_hi, H_hi], 'downsample': int(ds), 'region_work_canvas': [W_ds, H_ds], 'source': str(region_flow_source), 'post_source_refinement_enabled': bool(refine_region_flow), 'thin_branch_prune': {**thin_prune_stats, 'spike_sdf_frac': float(args.region_prune_spike_sdf_frac), 'reach_scale': float(args.region_prune_reach_scale)}, 'skel_priority_fix': {'enabled': bool(args.region_skel_priority_fix), 'margin': float(args.region_skel_priority_margin), 'near_scale': float(args.region_skel_priority_near_scale)}},
        'cross_letter_intersections': {'count': int(len(xhits)), 'side_rules_count': int(len(xside_rules))},
        'smooth_separation': {'push_events': int(smooth_push_events), 'iters': int(no_overlap_iters_used), 'unresolved_cross': int(unresolved_cross), 'unresolved_contain': int(unresolved_contain), 'unresolved_near': int(unresolved_near)},
        'report': report,
    }, indent=2), encoding='utf-8')

    print('[done]', out_img)
    print('[done]', out_img2)
    print('[done]', xvis_path)
    print('[done]', xside_overlay_path)
    print('[done]', xside_rules_path)
    print('[done]', region3_path)
    print('[done]', region3_npz_path)
    print('[done]', region3_side_overlay_path)
    print('[done]', region3_log_path)
    print('[done]', smooth_path)
    print('[done]', endpoint_debug_overlay_path)
    print('[done]', endpoint_debug_path)
    print('[done]', final_npz)
    print('[done]', stage1_hull_npz)
    print('[done]', region_map_pre_prune_path)
    print('[done]', region_npz_pre_prune_path)
    print('[done]', region_sdf_path)
    print('[done]', region_spike_path)
    print('[done]', region_skel_fix_path)
    print('[done]', region_flow_log_path)
    print('[done]', region_conflict_path)
    print('[done]', region_fill_overlay_path)
    print('[done]', region_map_path)
    print('[done]', region_npz_path)
    print('[done]', final_region_map_path)
    print('[done]', final_region_npz_path)
    print('[done]', final_region_log_path)
    print('[done]', topo_enclave_path)
    print('[done]', topo_changed_path)
    print('[done]', topo_anychanged_path)
    print('[done]', out_json)


if __name__ == '__main__':
    main()
