"""Optional tidy module stub for the slim Telligram release.

The slim release is intended for Stage-1 runs with `--postproc_mode none`.
Use the full research codebase if you need the internal tidy/topo branch.
"""

from dataclasses import dataclass


@dataclass
class TidyConfig:
    every: int = 400


class Step1CloudTidy:
    def __init__(self, *args, **kwargs):
        raise RuntimeError(
            "Step1CloudTidy is not included in the slim release. "
            "Run with --postproc_mode none, or use the full release."
        )


def _apply_inv_affine_like_model(*args, **kwargs):
    raise RuntimeError("Tidy affine helper is not included in the slim release.")


def enforce_weld_joint_xy_(*args, **kwargs):
    return None


def snapshots(*args, **kwargs):
    return None


def save_before_after_panel_from_snaps(*args, **kwargs):
    return None


def _live_s_box_ref(*args, **kwargs):
    return 1.0
