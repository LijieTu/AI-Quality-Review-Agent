from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class Severity(str, Enum):
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    INFO = "info"


class Verdict(str, Enum):
    PASS = "pass"
    REVIEW = "review"
    FAIL = "fail"


class TriageDecision(str, Enum):
    AUTO_PASS = "auto_pass"
    NEEDS_HUMAN = "needs_human"
    AUTO_FAIL = "auto_fail"


@dataclass(frozen=True)
class Location:
    path: str
    line: Optional[int] = None
    cell: Optional[int] = None
    section: Optional[str] = None


@dataclass(frozen=True)
class Finding:
    id: str
    agent: str
    severity: Severity
    confidence: float
    title: str
    evidence: str
    recommendation: str
    locations: List[Location] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["severity"] = self.severity.value
        return data


@dataclass(frozen=True)
class AgentReport:
    agent: str
    score: float
    findings: List[Finding] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "agent": self.agent,
            "score": round(self.score, 2),
            "metrics": self.metrics,
            "findings": [finding.to_dict() for finding in self.findings],
        }


@dataclass(frozen=True)
class TriageResult:
    decision: TriageDecision
    policy: str
    reasons: List[str] = field(default_factory=list)
    calibration_applied: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "decision": self.decision.value,
            "policy": self.policy,
            "reasons": self.reasons,
            "calibration_applied": self.calibration_applied,
        }


@dataclass(frozen=True)
class RefutedFinding:
    finding_id: str
    finding_key: str
    verifier_rule_id: str
    rationale: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class VerifiedFinding:
    finding_id: str
    finding_key: str
    verifier_rule_id: str
    rationale: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class VerificationReport:
    enabled: bool = False
    refuted_findings: List[RefutedFinding] = field(default_factory=list)
    confirmed_findings: List[VerifiedFinding] = field(default_factory=list)

    def refuted_keys(self) -> set[str]:
        return {finding.finding_key for finding in self.refuted_findings}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "refuted_findings": [finding.to_dict() for finding in self.refuted_findings],
            "confirmed_findings": [finding.to_dict() for finding in self.confirmed_findings],
        }


@dataclass(frozen=True)
class ReviewReport:
    project_path: str
    generated_at: str
    verdict: Verdict
    overall_score: float
    confidence: float
    input_summary: Dict[str, Any]
    agent_reports: List[AgentReport]
    triage: TriageResult = field(
        default_factory=lambda: TriageResult(
            decision=TriageDecision.NEEDS_HUMAN,
            policy="default_v1",
            reasons=["triage_not_computed"],
            calibration_applied=False,
        )
    )
    verification: VerificationReport = field(default_factory=VerificationReport)

    def all_findings(self, include_refuted: bool = False) -> List[Finding]:
        findings: List[Finding] = []
        refuted_keys = set() if include_refuted else self.verification.refuted_keys()
        for report in self.agent_reports:
            findings.extend(finding for finding in report.findings if include_refuted or finding_key(finding) not in refuted_keys)
        return findings

    def to_dict(self) -> Dict[str, Any]:
        return {
            "project_path": self.project_path,
            "generated_at": self.generated_at,
            "verdict": self.verdict.value,
            "overall_score": round(self.overall_score, 2),
            "confidence": round(self.confidence, 2),
            "triage": self.triage.to_dict(),
            "verification": self.verification.to_dict(),
            "input_summary": self.input_summary,
            "agent_reports": [report.to_dict() for report in self.agent_reports],
        }


def finding_key(finding: Finding) -> str:
    location_bits = [
        f"{location.path}:{location.line}:{location.cell}:{location.section}"
        for location in finding.locations
    ]
    return "|".join(
        [
            finding.id,
            finding.agent,
            finding.severity.value,
            finding.evidence,
            ";".join(location_bits),
        ]
    )
