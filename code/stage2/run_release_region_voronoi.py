#!/usr/bin/env python3
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from release_defaults import REGION_ASSIGNMENT_DEFAULTS, SKELETON_FIT_DEFAULTS, VORONOI_DEFAULTS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the compact release path through region and Voronoi generation")
    parser.add_argument("config", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def add_overrides(command: list[str], overrides: dict, allowed: dict, hyphenated: bool) -> None:
    unknown = sorted(set(overrides) - set(allowed))
    if unknown:
        raise KeyError(f"Unknown override keys: {unknown}")
    for key, value in overrides.items():
        option = key.replace("_", "-") if hyphenated else key
        if isinstance(value, bool):
            command.append(f"--{option}" if value else f"--no-{option}")
        elif value is not None:
            command.extend([f"--{option}", str(value)])


def run(command: list[str], dry_run: bool) -> None:
    print("[run]", " ".join(command))
    if not dry_run:
        subprocess.run(command, check=True)


def build_bridge(config: dict, skeleton_npz: Path, output_dir: Path) -> None:
    acap = np.load(skeleton_npz, allow_pickle=True)
    topo = np.load(config["target_npz"], allow_pickle=True)
    letters = str(config["letters"])
    arrays = {
        "W": np.asarray(topo["W"]).astype(np.int32),
        "H": np.asarray(topo["H"]).astype(np.int32),
        "edge_res": np.asarray(topo["edge_res"]).astype(np.int32) if "edge_res" in topo else np.asarray(topo["W"]).astype(np.int32),
        "letters": np.asarray(letters),
        "chars": np.asarray(list(letters)),
        "skel_K": np.asarray(len(letters), dtype=np.int32),
        "edge_start": np.asarray(0, dtype=np.int32),
    }
    for index, character in enumerate(letters):
        key = f"{index:03d}"
        arrays[f"skel_P_edge_{key}"] = np.asarray(acap[f"acap_P_{key}"], dtype=np.float64)
        arrays[f"skel_G_edge_{key}"] = np.asarray(acap[f"G_{key}"], dtype=np.int32)
        arrays[f"skel_char_edge_{key}"] = np.asarray(character)
        radius_key = f"skel_R_edge_{key}"
        if radius_key in topo:
            arrays[radius_key] = np.asarray(topo[radius_key], dtype=np.float32)
    np.savez_compressed(output_dir / "6_skeleton.npz", **arrays)
    np.savez_compressed(output_dir / "region_seed_skeleton.npz", **arrays)

    mask = np.asarray(Image.open(config["input_png"]).convert("L"), dtype=np.uint8)
    dark = mask < 127
    light = ~dark
    foreground = dark if np.count_nonzero(dark) <= np.count_nonzero(light) else light
    Image.fromarray(foreground.astype(np.uint8) * 255, mode="L").save(output_dir / "region_input_mask_white.png")


def export_region_labels(output_dir: Path) -> None:
    source = np.load(output_dir / "region_assignment/managed_smooth_capsule_regions_label_map.npz")
    labels = np.asarray(source["label_map"], dtype=np.int16)
    np.savez_compressed(
        output_dir / "8_final_region_labels.npz",
        labels=labels,
        W=np.asarray(labels.shape[1], dtype=np.int32),
        H=np.asarray(labels.shape[0], dtype=np.int32),
    )
    Image.open(output_dir / "region_assignment/managed_smooth_capsule_regions_color.png").save(
        output_dir / "8_final_region.png"
    )


def main() -> None:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    required = {"input_png", "target_npz", "std_dir", "letters", "out_dir"}
    missing = sorted(required - set(config))
    if missing:
        raise KeyError(f"Missing required config keys: {missing}")
    if config.get("stop_after", "voronoi") != "voronoi":
        raise ValueError("This release runner intentionally stops after Voronoi")

    output_dir = Path(config["out_dir"]).resolve()
    skeleton_dir = output_dir / "skeleton_fit"
    region_dir = output_dir / "region_assignment"
    voronoi_dir = output_dir / "voronoi_safe_band"
    if not args.dry_run:
        skeleton_dir.mkdir(parents=True, exist_ok=True)
        region_dir.mkdir(parents=True, exist_ok=True)

    overrides = config.get("overrides", {})
    skeleton_command = [
        sys.executable,
        str(Path(__file__).with_name("run_similarity_acap_skeleton.py")),
        str(config["input_png"]),
        "--target-npz",
        str(config["target_npz"]),
        "--std-dir",
        str(config["std_dir"]),
        "--letters",
        str(config["letters"]),
        "--out-dir",
        str(skeleton_dir),
    ]
    add_overrides(skeleton_command, overrides.get("skeleton", {}), SKELETON_FIT_DEFAULTS, True)
    run(skeleton_command, args.dry_run)

    if not args.dry_run:
        build_bridge(config, skeleton_dir / "acap_skeleton.npz", output_dir)
    region_command = [
        sys.executable,
        str(Path(__file__).with_name("assign_letter_regions_smooth_capsule.py")),
        "--base_mask",
        str(output_dir / "region_input_mask_white.png"),
        "--pre_topo_npz",
        str(output_dir / "region_seed_skeleton.npz"),
        "--output_dir",
        str(region_dir),
    ]
    add_overrides(region_command, overrides.get("region", {}), REGION_ASSIGNMENT_DEFAULTS, False)
    run(region_command, args.dry_run)

    if not args.dry_run:
        export_region_labels(output_dir)
    voronoi_command = [
        sys.executable,
        str(Path(__file__).with_name("render_letter_region_voronoi.py")),
        "--mask",
        str(config["input_png"]),
        "--skel-npz",
        str(output_dir / "6_skeleton.npz"),
        "--region-npz",
        str(output_dir / "8_final_region_labels.npz"),
        "--out-dir",
        str(voronoi_dir),
        "--std-dir",
        str(config["std_dir"]),
        "--protect-band-only",
    ]
    add_overrides(voronoi_command, overrides.get("voronoi", {}), VORONOI_DEFAULTS, True)
    run(voronoi_command, args.dry_run)

    if not args.dry_run:
        resolved = {
            "sample": {key: config[key] for key in required},
            "skeleton": {**SKELETON_FIT_DEFAULTS, **overrides.get("skeleton", {})},
            "region": {**REGION_ASSIGNMENT_DEFAULTS, **overrides.get("region", {})},
            "voronoi": {**VORONOI_DEFAULTS, **overrides.get("voronoi", {})},
            "stop_after": "voronoi",
        }
        (output_dir / "resolved_release_config.json").write_text(json.dumps(resolved, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
