"""Cold-shut and shrinkage thermal drift gate public facade."""

from .models import (
    DriftGateConfig,
    GateAction,
    GateDecisionReport,
    ZoneRiskStatus,
    ZoneRiskVerdict,
)
from .service import ColdShutDriftGate

__all__ = [
    "ColdShutDriftGate",
    "DriftGateConfig",
    "GateAction",
    "GateDecisionReport",
    "ZoneRiskStatus",
    "ZoneRiskVerdict",
]
