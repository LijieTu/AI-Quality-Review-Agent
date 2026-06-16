from __future__ import annotations

from typing import List

from quality_agent.calibration import CalibrationProfile
from quality_agent.models import AgentReport, Finding, Severity, TriageDecision, TriageResult, Verdict


POLICY_NAME = "default_v1"


def triage_for(
    verdict: Verdict,
    score: float,
    confidence: float,
    findings: List[Finding],
    agent_reports: List[AgentReport],
    calibration: CalibrationProfile,
) -> TriageResult:
    reasons: List[str] = []
    authoritative = [finding for finding in findings if finding.agent != "llm_judge"]

    if verdict == Verdict.FAIL:
        reasons.append("verdict=fail")
        return _result(TriageDecision.AUTO_FAIL, reasons, calibration)
    if score < 60:
        reasons.append("score<60")
        return _result(TriageDecision.AUTO_FAIL, reasons, calibration)

    critical_high = [
        finding
        for finding in authoritative
        if finding.severity in {Severity.CRITICAL, Severity.HIGH}
        and calibration.confidence_for(finding) >= _threshold_for(finding, calibration)
    ]
    if critical_high:
        reasons.append("authoritative_high_or_critical_confident")
        return _result(TriageDecision.AUTO_FAIL, reasons, calibration)

    medium_plus = [
        finding
        for finding in authoritative
        if finding.severity in {Severity.CRITICAL, Severity.HIGH, Severity.MEDIUM}
        and calibration.confidence_for(finding) >= calibration.threshold_for(Severity.MEDIUM.value, 0.75)
    ]
    skipped_core = _skipped_core_agents(agent_reports)
    if verdict == Verdict.PASS:
        if score >= 90:
            reasons.append("score>=90")
        if confidence >= 0.80:
            reasons.append("confidence>=0.80")
        if not medium_plus:
            reasons.append("no_medium_plus_authoritative_findings")
        if not skipped_core:
            reasons.append("no_skipped_core_agents")
        if score >= 90 and confidence >= 0.80 and not medium_plus and not skipped_core:
            return _result(TriageDecision.AUTO_PASS, reasons, calibration)

    if medium_plus:
        reasons.append("medium_plus_authoritative_finding")
    if skipped_core:
        reasons.append("skipped_core_agent")
    if not reasons:
        reasons.append("manual_review_policy")
    return _result(TriageDecision.NEEDS_HUMAN, reasons, calibration)


def _result(decision: TriageDecision, reasons: List[str], calibration: CalibrationProfile) -> TriageResult:
    return TriageResult(
        decision=decision,
        policy=POLICY_NAME,
        reasons=reasons,
        calibration_applied=calibration.applied,
    )


def _threshold_for(finding: Finding, calibration: CalibrationProfile) -> float:
    if finding.severity == Severity.CRITICAL:
        return calibration.threshold_for(Severity.CRITICAL.value, 0.75)
    if finding.severity == Severity.HIGH:
        return calibration.threshold_for(Severity.HIGH.value, 0.80)
    return calibration.threshold_for(finding.severity.value, 0.75)


def _skipped_core_agents(agent_reports: List[AgentReport]) -> List[str]:
    if not agent_reports:
        return []
    skipped = agent_reports[0].metrics.get("skipped_agents", {})
    if not isinstance(skipped, dict):
        return []
    optional = {"llm_judge", "notebook_execution"}
    return [name for name in skipped if name not in optional]
