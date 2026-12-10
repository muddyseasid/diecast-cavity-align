"""Multi-regime numerical parity verifier and O(N) memory benchmark public facade."""

from .models import (
    FaultReplayReport,
    MemoryBenchResult,
    MemoryScalingReport,
    ParityAuditReport,
    ParityScenarioResult,
)
from .service import CavityReplayBench

__all__ = [
    "CavityReplayBench",
    "FaultReplayReport",
    "MemoryBenchResult",
    "MemoryScalingReport",
    "ParityAuditReport",
    "ParityScenarioResult",
]
