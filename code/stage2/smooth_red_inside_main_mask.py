#!/usr/bin/env python3
import argparse
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter


def extract_masks_from_overlay(img_bgr: np.ndarray):
    """
    Extract from overlay:
    - red mask: red/pink painted region
    - main mask: non-black foreground (includes gray + red)
    - lock mask: cyan marker used to forbid reconnecting split i parts
    """
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

    red1 = cv2.inRange(hsv, (0, 40, 40), (15, 255, 255))
    red2 = cv2.inRange(hsv, (165, 40, 40), (180, 255, 255))
    red_mask = cv2.bitwise_or(red1, red2) > 0

    # Cyan lock marker (RGB cyan -> BGR yellow-ish/cyan-ish under cv2): use broad cyan/green-cyan hue band.
    lock_u8 = cv2.inRange(hsv, (75, 60, 60), (105, 255, 255))
    lock_mask = lock_u8 > 0

    # Main mask from non-black foreground in overlay.
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    main_mask = gray > 8

    # Enforce lock as forbidden channel to prevent later smoothing reconnection.
    red_mask = red_mask & (~lock_mask)
    main_mask = main_mask & (~lock_mask)

    return red_mask, main_mask, lock_mask


def keep_large_components(mask_u8: np.ndarray, min_area: int):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    out = np.zeros_like(mask_u8)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            out[labels == i] = 255
    return out


def _letter_from_path(path: Path) -> str:
    for part in reversed(path.parts):
        if not part.startswith("edge_"):
            continue
        toks = part.split("_")
        if len(toks) >= 3 and toks[-1]:
            return str(toks[-1])
    return ""


def _restore_i_dot(red_mask: np.ndarray, main_mask: np.ndarray, smooth_mask_u8: np.ndarray) -> np.ndarray:
    n, labels, stats, cents = cv2.connectedComponentsWithStats(main_mask.astype(np.uint8), connectivity=8)
    if n <= 2:
        return smooth_mask_u8

    areas = [(i, int(stats[i, cv2.CC_STAT_AREA])) for i in range(1, n)]
    if not areas:
        return smooth_mask_u8
    main_idx = max(areas, key=lambda x: x[1])[0]
    main_cy = float(cents[main_idx, 1])
    main_area = max(1, int(stats[main_idx, cv2.CC_STAT_AREA]))

    restore = np.zeros_like(main_mask, dtype=bool)
    for cid, area in areas:
        if cid == main_idx:
            continue
        cy = float(cents[cid, 1])
        if cy >= main_cy:
            continue
        if area > int(round(main_area * 0.35)):
            continue
        restore |= (labels == cid)

    if not np.any(restore):
        return smooth_mask_u8

    out = np.asarray(smooth_mask_u8, dtype=np.uint8).copy()
    out[(restore & np.asarray(red_mask, dtype=bool))] = 255
    return out


def smooth_red_inside_main(
    red_mask: np.ndarray,
    main_mask: np.ndarray,
    sigma: float,
    min_area: int,
    no_grow: bool,
):
    rin = red_mask & main_mask

    d_in = distance_transform_edt(rin)
    d_out = distance_transform_edt(~rin)
    sdf = d_in - d_out

    sdf_s = gaussian_filter(sdf, sigma=sigma)
    rs = (sdf_s > 0) & main_mask
    if no_grow:
        # Prevent creating new foreground pixels outside the original red region.
        # This keeps existing open gaps from being sealed by smoothing.
        rs = rs & rin

    out = (rs.astype(np.uint8) * 255)
    out = keep_large_components(out, min_area=min_area)
    return out


def build_overlay(main_mask: np.ndarray, red_mask: np.ndarray):
    h, w = main_mask.shape
    vis = np.zeros((h, w, 3), dtype=np.uint8)
    vis[main_mask] = (210, 210, 210)
    vis[red_mask] = (80, 80, 255)
    return vis


def process_one(path: Path, sigma: float, min_area_ratio: float, no_grow: bool):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Failed to read: {path}")

    red, main, lock = extract_masks_from_overlay(img)
    letter_ch = _letter_from_path(path).lower()

    min_area = max(1, int(main.sum() * min_area_ratio))
    smooth = smooth_red_inside_main(red, main, sigma=sigma, min_area=min_area, no_grow=no_grow)
    if letter_ch == "i":
        smooth = _restore_i_dot(red, main, smooth)
    smooth = smooth & (~lock)

    stem = path.stem
    out_mask = path.with_name(f"{stem}_red_smooth_mask.png")
    out_overlay = path.with_name(f"{stem}_red_smooth_overlay.png")

    cv2.imwrite(str(out_mask), smooth)
    vis = build_overlay(main, smooth > 0)
    cv2.imwrite(str(out_overlay), vis)

    print(f"[OK] {path}")
    print(
        f"  main_area={int(main.sum())}, min_area={min_area}, sigma={sigma}, "
        f"no_grow={int(no_grow)}, lock_area={int(lock.sum())}"
    )
    print(f"  out_mask={out_mask}")
    print(f"  out_overlay={out_overlay}")


def iter_inputs(input_path: Path):
    if input_path.is_file():
        yield input_path
        return

    seen = set()
    patterns = [
        "shrink_*_overlay.png",
        "sh_*p*_overlay.png",
    ]
    for pat in patterns:
        for p in sorted(input_path.rglob(pat)):
            sp = str(p)
            if sp in seen:
                continue
            seen.add(sp)
            yield p


def main():
    ap = argparse.ArgumentParser(description="Smooth red region inside main mask via SDF")
    ap.add_argument("input", type=str, help="overlay png file or folder")
    ap.add_argument("--sigma", type=float, default=2.0, help="Gaussian sigma on SDF")
    ap.add_argument("--min-area-ratio", type=float, default=0.001,
                    help="Min connected-component area ratio wrt main mask area")
    ap.add_argument(
        "--allow-grow",
        action="store_true",
        help="Allow smoothing to add new red pixels (may seal narrow openings)",
    )
    args = ap.parse_args()

    inp = Path(args.input)
    if not inp.exists():
        raise FileNotFoundError(inp)

    for p in iter_inputs(inp):
        process_one(
            p,
            sigma=args.sigma,
            min_area_ratio=args.min_area_ratio,
            no_grow=(not args.allow_grow),
        )


if __name__ == "__main__":
    main()
