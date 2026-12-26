"""Optional topo module stub for the slim Telligram release."""

from dataclasses import dataclass


@dataclass
class UnifiedCalligramTopoCfg:
    enabled: bool = False


def maybe_unified_calligram(*args, **kwargs):
    raise RuntimeError(
        "Topo realization is not included in the slim Stage-1 package. "
        "Run with --postproc_mode none, or use the full release."
    )
