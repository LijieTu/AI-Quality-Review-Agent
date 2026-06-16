from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from quality_agent.models import Finding, ReviewReport, Severity


def write_json(report: ReviewReport, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")


def write_markdown(report: ReviewReport, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_markdown(report), encoding="utf-8")


def render_markdown(report: ReviewReport) -> str:
    findings = sorted(report.all_findings(), key=_finding_sort_key)
    lines = [
        "# Quality Agent Review",
        "",
        f"- Project: `{report.project_path}`",
        f"- Verdict: **{report.verdict.value.upper()}**",
        f"- Triage: **{report.triage.decision.value.upper()}**",
        f"- Overall score: **{report.overall_score:.1f}/100**",
        f"- Confidence: **{report.confidence:.2f}**",
        f"- Generated: `{report.generated_at}`",
        "",
        "## Inputs",
        "",
    ]
    for key, value in report.input_summary.items():
        if key == "supporting_files":
            continue
        lines.append(f"- {key}: `{value}`")
    lines.extend(["", "## Findings", ""])
    if not findings:
        lines.append("No findings were reported.")
    else:
        lines.extend(_findings_table(findings))
    if report.verification.enabled:
        lines.extend(["", "## Verification", ""])
        if report.verification.refuted_findings:
            lines.append("| Finding | Rule | Rationale |")
            lines.append("| --- | --- | --- |")
            for refuted in report.verification.refuted_findings:
                lines.append(
                    f"| {refuted.finding_id} | {refuted.verifier_rule_id} | {_escape_table(refuted.rationale)} |"
                )
        else:
            lines.append("No findings were refuted.")
    lines.extend(["", "## Agent Scores", ""])
    lines.append("| Agent | Score | Key metrics |")
    lines.append("| --- | ---: | --- |")
    for agent_report in report.agent_reports:
        metrics = ", ".join(f"{key}={value}" for key, value in agent_report.metrics.items())
        lines.append(f"| {agent_report.agent} | {agent_report.score:.1f} | {metrics} |")
    lines.append("")
    return "\n".join(lines)


def _findings_table(findings: Iterable[Finding]) -> list[str]:
    lines = ["| Severity | Agent | Finding | Evidence | Recommendation |", "| --- | --- | --- | --- | --- |"]
    for finding in findings:
        evidence = _escape_table(finding.evidence)
        recommendation = _escape_table(finding.recommendation)
        lines.append(
            f"| {finding.severity.value} | {finding.agent} | {finding.title} | {evidence} | {recommendation} |"
        )
    return lines


def _escape_table(text: str) -> str:
    return text.replace("\n", " ").replace("|", "\\|")


def _finding_sort_key(finding: Finding) -> tuple[int, str, str]:
    order = {
        Severity.CRITICAL: 0,
        Severity.HIGH: 1,
        Severity.MEDIUM: 2,
        Severity.LOW: 3,
        Severity.INFO: 4,
    }
    return (order[finding.severity], finding.agent, finding.id)
