"""Optional debug-panel module stub for the slim Telligram release."""

from dataclasses import dataclass


@dataclass
class PanelConfig:
    enabled: bool = False


def dump_maskpart_sens_topo_panel(*args, **kwargs):
    return None
