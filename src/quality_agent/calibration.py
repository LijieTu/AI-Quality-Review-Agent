from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

from quality_agent.models import Finding


@dataclass(frozen=True)
class CalibrationProfile:
    raw: Dict[str, Any]

    @property
    def applied(self) -> bool:
        return bool(self.raw)

    @classmethod
    def load(cls, path: Optional[Path]) -> "CalibrationProfile":
        if not path:
            return cls({})
        return cls(json.loads(path.read_text(encoding="utf-8")))

    def confidence_for(self, finding: Finding) -> float:
        override = _ready_override(self.raw.get("finding_id_overrides", {}).get(finding.id))
        if override is not None:
            return override
        return finding.confidence

    def threshold_for(self, severity: str, default: float) -> float:
        thresholds = self.raw.get("triage_thresholds", {})
        if not isinstance(thresholds, dict):
            return default
        value = thresholds.get(severity)
        if isinstance(value, (int, float)):
            return float(value)
        return default


def _ready_override(value: Any) -> Optional[float]:
    if not isinstance(value, dict) or not value.get("ready"):
        return None
    confidence = value.get("confidence")
    if isinstance(confidence, (int, float)):
        return max(0.0, min(1.0, float(confidence)))
    return None
