"""Optional region-topo module stub for the slim Telligram release."""

from dataclasses import dataclass


@dataclass
class UnifiedRegionTopoCfg:
    enabled: bool = False


def maybe_unified_region_topo(*args, **kwargs):
    raise RuntimeError("Region topo is not included in the slim release.")
