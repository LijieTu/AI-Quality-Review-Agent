from __future__ import annotations

from statistics import mean
from typing import Iterable, List, Optional

from quality_agent.calibration import CalibrationProfile
from quality_agent.models import AgentReport, Finding, Severity, Verdict


SEVERITY_WEIGHTS = {
    Severity.CRITICAL: 35.0,
    Severity.HIGH: 22.0,
    Severity.MEDIUM: 10.0,
    Severity.LOW: 4.0,
    Severity.INFO: 0.0,
}


def score_from_findings(
    findings: Iterable[Finding],
    base_score: float = 100.0,
    calibration: Optional[CalibrationProfile] = None,
) -> float:
    penalty = 0.0
    for finding in findings:
        confidence = calibration.confidence_for(finding) if calibration else finding.confidence
        penalty += SEVERITY_WEIGHTS[finding.severity] * max(0.0, min(1.0, confidence))
    return max(0.0, min(100.0, base_score - penalty))


def aggregate_score(agent_reports: List[AgentReport]) -> float:
    if not agent_reports:
        return 0.0
    llm_reports = [report for report in agent_reports if report.agent == "llm_judge"]
    core_reports = [report for report in agent_reports if report.agent != "llm_judge"]
    base_score = _weighted_score(core_reports or agent_reports)
    if not llm_reports:
        return base_score
    llm_penalty = sum(max(0.0, 100.0 - report.score) for report in llm_reports)
    return max(0.0, min(100.0, base_score - min(12.0, llm_penalty * 0.25)))


def _weighted_score(agent_reports: List[AgentReport]) -> float:
    if not agent_reports:
        return 0.0
    weights = {
        "planner": 0.06,
        "inventory": 0.12,
        "notebook": 0.2,
        "rubric": 0.16,
        "answer": 0.2,
        "consistency": 0.22,
        "scientific": 0.1,
    }
    weighted = 0.0
    total_weight = 0.0
    for report in agent_reports:
        weight = weights.get(report.agent, 0.1)
        weighted += report.score * weight
        total_weight += weight
    return weighted / total_weight


def aggregate_confidence(findings: List[Finding], calibration: Optional[CalibrationProfile] = None) -> float:
    # This summarizes finding-level confidence; it is not a calibrated probability that the verdict is correct.
    if not findings:
        return 0.86
    values = [calibration.confidence_for(finding) if calibration else finding.confidence for finding in findings]
    return max(0.15, min(0.98, mean(values)))


def verdict_for(score: float, findings: List[Finding]) -> Verdict:
    authoritative_findings = [finding for finding in findings if finding.agent != "llm_judge"]
    if any(finding.severity == Severity.CRITICAL for finding in authoritative_findings):
        return Verdict.FAIL
    if any(finding.severity == Severity.HIGH for finding in authoritative_findings):
        return Verdict.REVIEW if score >= 55 else Verdict.FAIL
    if score >= 85:
        return Verdict.PASS
    if score >= 60:
        return Verdict.REVIEW
    return Verdict.FAIL
