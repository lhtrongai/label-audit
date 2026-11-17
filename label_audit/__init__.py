"""Pre-modelling label audit for grouped or semi-synthetic benchmarks."""

from .diagnostics import (
    EtaSquared,
    GroupPurity,
    OracleSweep,
    eta_squared,
    label_mixed_groups,
    oracle_f1_out_of_group,
    oracle_f1_sweep,
)
from .event_free import EventFreeTest, Finding, event_free_test, findings_table
from .fingerprint import row_fingerprint, update_fingerprint

__all__ = [
    "EventFreeTest",
    "Finding",
    "event_free_test",
    "findings_table",
    "row_fingerprint",
    "update_fingerprint",
    "EtaSquared",
    "GroupPurity",
    "OracleSweep",
    "eta_squared",
    "label_mixed_groups",
    "oracle_f1_out_of_group",
    "oracle_f1_sweep",
]

__version__ = "0.1.0"
