from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from quality_agent.calibration import CalibrationProfile
from quality_agent.llm import LLMOptions
from quality_agent.models import Finding, ReviewReport, Severity
from quality_agent.notebook_execution import NotebookExecutionOptions
from quality_agent.orchestrator import QualityAgent


SEVERITY_ORDER = {
    Severity.INFO.value: 0,
    Severity.LOW.value: 1,
    Severity.MEDIUM.value: 2,
    Severity.HIGH.value: 3,
    Severity.CRITICAL.value: 4,
}


@dataclass
class Counter:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    def to_dict(self) -> Dict[str, Any]:
        precision = self.tp / (self.tp + self.fp) if self.tp + self.fp else 1.0
        recall = self.tp / (self.tp + self.fn) if self.tp + self.fn else 1.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return {
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        }


@dataclass
class EvalStats:
    overall: Counter = field(default_factory=Counter)
    by_finding_id: Dict[str, Counter] = field(default_factory=dict)
    by_label: Dict[str, Counter] = field(default_factory=dict)
    by_agent: Dict[str, Counter] = field(default_factory=dict)

    def add(self, kind: str, label: str, finding_id: str, agent: str) -> None:
        for counter in [
            self.overall,
            self.by_finding_id.setdefault(finding_id, Counter()),
            self.by_label.setdefault(label, Counter()),
            self.by_agent.setdefault(agent, Counter()),
        ]:
            if kind == "tp":
                counter.tp += 1
            elif kind == "fp":
                counter.fp += 1
            elif kind == "fn":
                counter.fn += 1


def evaluate_manifest(
    manifest_path: Path,
    benchmark_llm_models: Optional[List[str]] = None,
    calibration: Optional[CalibrationProfile] = None,
) -> Dict[str, Any]:
    manifest_path = manifest_path.expanduser().resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    profiles = [_evaluate_profile("deterministic", None, manifest, manifest_path, calibration or CalibrationProfile({}))]
    for model in benchmark_llm_models or []:
        profiles.append(_evaluate_profile(f"llm:{model}", model, manifest, manifest_path, calibration or CalibrationProfile({})))
    return {
        "manifest_path": str(manifest_path),
        "profiles": profiles,
        "profile_count": len(profiles),
    }


def _evaluate_profile(
    profile_name: str,
    llm_model: Optional[str],
    manifest: Dict[str, Any],
    manifest_path: Path,
    calibration: CalibrationProfile,
) -> Dict[str, Any]:
    strict_default = bool(manifest.get("strict_unlisted_findings", False))
    stats = EvalStats()
    false_positive_watchlist: List[Dict[str, Any]] = []
    unlabeled_emissions: List[Dict[str, Any]] = []
    case_results: List[Dict[str, Any]] = []
    case_expectation_failures: List[Dict[str, Any]] = []
    llm_semantic = Counter()
    rejected_finding_count = 0
    llm_added_review_burden = 0

    for raw_case in manifest.get("cases", []):
        case_id = str(raw_case.get("id", "case"))
        project_path = _case_project_path(raw_case, manifest_path)
        report = _run_case(raw_case, project_path, llm_model, calibration)
        expected = raw_case.get("expected", {}) if isinstance(raw_case.get("expected", {}), dict) else {}
        findings = report.all_findings()
        deterministic_findings = [finding for finding in findings if finding.agent != "llm_judge"]
        matched_keys: set[int] = set()
        case_detail = {
            "id": case_id,
            "project": str(project_path),
            "verdict": report.verdict.value,
            "triage": report.triage.decision.value,
            "checks": [],
        }
        for field, actual in [("verdict", report.verdict.value), ("triage", report.triage.decision.value)]:
            expected_value = expected.get(field)
            if expected_value is None:
                continue
            check = {"label": field, "expected": expected_value, "actual": actual}
            if actual == expected_value:
                check["result"] = "pass"
            else:
                check["result"] = "fail"
                case_expectation_failures.append({"case_id": case_id, **check})
            case_detail["checks"].append(check)

        for spec in expected.get("findings_present", []):
            match = _first_match(deterministic_findings, spec, matched_keys)
            label, finding_id, agent = _spec_identity(spec, match)
            if match:
                matched_keys.add(id(match))
                stats.add("tp", label, finding_id, agent)
                case_detail["checks"].append({"label": label, "result": "tp", "finding_id": match.id})
            else:
                stats.add("fn", label, finding_id, agent)
                case_detail["checks"].append({"label": label, "result": "fn", "finding_id": finding_id})

        for spec in expected.get("findings_absent", []):
            matches = _all_matches(deterministic_findings, spec)
            label, finding_id, agent = _spec_identity(spec, matches[0] if matches else None)
            for match in matches:
                matched_keys.add(id(match))
                stats.add("fp", label, match.id, match.agent)
                false_positive_watchlist.append(_finding_record(case_id, match, label))
            if not matches:
                case_detail["checks"].append({"label": label, "result": "tn", "finding_id": finding_id})

        for spec in expected.get("findings_allowed", []):
            for match in _all_matches(deterministic_findings, spec):
                matched_keys.add(id(match))

        strict = bool(raw_case.get("strict_unlisted_findings", strict_default))
        for finding in deterministic_findings:
            if id(finding) in matched_keys:
                continue
            record = _finding_record(case_id, finding, "unlabeled")
            unlabeled_emissions.append(record)
            if strict:
                stats.add("fp", f"unlisted::{finding.id}", finding.id, finding.agent)

        llm_result = _score_llm_expectations(case_id, findings, expected.get("llm_expectations", {}))
        _merge_counter(llm_semantic, llm_result["counter"])
        rejected_finding_count += _rejected_llm_count(report)
        llm_added_review_burden += len([finding for finding in findings if finding.agent == "llm_judge"])
        case_detail["llm_checks"] = llm_result["checks"]
        case_results.append(case_detail)

    return {
        "profile": profile_name,
        "overall_audited": stats.overall.to_dict(),
        "by_finding_id": _counter_map(stats.by_finding_id),
        "by_label": _counter_map(stats.by_label),
        "by_agent": _counter_map(stats.by_agent),
        "false_positive_watchlist": false_positive_watchlist,
        "unlabeled_emissions": unlabeled_emissions,
        "case_expectation_failures": case_expectation_failures,
        "calibration_profile": _calibration_profile(stats),
        "llm_semantic_precision": llm_semantic.to_dict()["precision"],
        "llm_semantic_recall": llm_semantic.to_dict()["recall"],
        "rejected_finding_count": rejected_finding_count,
        "llm_added_review_burden": llm_added_review_burden,
        "cases": case_results,
    }


def _run_case(
    raw_case: Dict[str, Any],
    project_path: Path,
    llm_model: Optional[str],
    calibration: CalibrationProfile,
) -> ReviewReport:
    options = raw_case.get("options", {}) if isinstance(raw_case.get("options", {}), dict) else {}
    llm_enabled = bool(options.get("enable_llm", False) or llm_model)
    llm_options = LLMOptions.from_env()
    if llm_enabled:
        llm_options = LLMOptions(
            enabled=True,
            model=llm_model or options.get("llm_model") or llm_options.model,
            api_key=llm_options.api_key,
            base_url=llm_options.base_url,
            policy=str(options.get("llm_policy", "always")),
            cache_enabled=bool(options.get("llm_cache_enabled", False)),
        )
    notebook_options = NotebookExecutionOptions(enabled=bool(options.get("execute_notebook", False)))
    agent = QualityAgent(
        llm_options=llm_options,
        notebook_execution_options=notebook_options,
        calibration=calibration,
        enable_verifier=bool(options.get("enable_verifier", False)),
    )
    return agent.review(project_path)


def _case_project_path(raw_case: Dict[str, Any], manifest_path: Path) -> Path:
    project = Path(str(raw_case["project"]))
    if not project.is_absolute():
        project = manifest_path.parent / project
    return project.resolve()


def _first_match(findings: List[Finding], spec: Dict[str, Any], matched_keys: set[int]) -> Optional[Finding]:
    for finding in findings:
        if id(finding) in matched_keys:
            continue
        if _matches(finding, spec):
            return finding
    return None


def _all_matches(findings: Iterable[Finding], spec: Dict[str, Any]) -> List[Finding]:
    return [finding for finding in findings if _matches(finding, spec)]


def _matches(finding: Finding, spec: Dict[str, Any]) -> bool:
    if spec.get("id") and finding.id != spec.get("id"):
        return False
    if spec.get("agent") and finding.agent != spec.get("agent"):
        return False
    if spec.get("severity") and finding.severity.value != spec.get("severity"):
        return False
    if spec.get("severity_at_least") and SEVERITY_ORDER[finding.severity.value] < SEVERITY_ORDER[str(spec["severity_at_least"])]:
        return False
    if spec.get("tags_any") and not any(tag in finding.tags for tag in spec["tags_any"]):
        return False
    if spec.get("tags_all") and not all(tag in finding.tags for tag in spec["tags_all"]):
        return False
    if spec.get("evidence_regex") and not re.search(str(spec["evidence_regex"]), finding.evidence, flags=re.I | re.S):
        return False
    if spec.get("location_path_regex"):
        paths = "\n".join(location.path for location in finding.locations)
        if not re.search(str(spec["location_path_regex"]), paths, flags=re.I):
            return False
    if spec.get("artifact") and not _artifact_matches(finding, str(spec["artifact"])):
        return False
    if spec.get("requires_evidence_quote") and not finding.evidence.strip():
        return False
    return True


def _artifact_matches(finding: Finding, artifact: str) -> bool:
    artifact = artifact.lower()
    paths = " ".join(location.path.lower() for location in finding.locations)
    if artifact == "answer":
        return "answer" in paths
    if artifact == "rubric":
        return "rubric" in paths
    if artifact == "question":
        return "question" in paths or "prompt" in paths
    if artifact == "notebook":
        return ".ipynb" in paths
    return artifact in paths


def _score_llm_expectations(case_id: str, findings: List[Finding], expectations: Any) -> Dict[str, Any]:
    counter = Counter()
    checks = []
    if not isinstance(expectations, dict):
        return {"counter": counter, "checks": checks}
    llm_findings = [finding for finding in findings if finding.agent == "llm_judge"]
    for spec in expectations.get("semantic_findings_present", []):
        match = _first_match(llm_findings, spec, set())
        label = str(spec.get("label", "llm_semantic"))
        if match:
            counter.tp += 1
            checks.append({"case": case_id, "label": label, "result": "tp", "finding_id": match.id})
        else:
            counter.fn += 1
            checks.append({"case": case_id, "label": label, "result": "fn"})
    for spec in expectations.get("semantic_findings_absent", []):
        matches = _all_matches(llm_findings, spec)
        label = str(spec.get("label", "llm_semantic_absent"))
        for match in matches:
            counter.fp += 1
            checks.append({"case": case_id, "label": label, "result": "fp", "finding_id": match.id})
    return {"counter": counter, "checks": checks}


def _spec_identity(spec: Dict[str, Any], finding: Optional[Finding]) -> Tuple[str, str, str]:
    finding_id = str(spec.get("id") or (finding.id if finding else "unknown"))
    agent = str(spec.get("agent") or (finding.agent if finding else finding_id.split(".", 1)[0]))
    label = str(spec.get("label") or finding_id)
    return label, finding_id, agent


def _finding_record(case_id: str, finding: Finding, label: str) -> Dict[str, Any]:
    return {
        "case_id": case_id,
        "label": label,
        "id": finding.id,
        "agent": finding.agent,
        "severity": finding.severity.value,
        "confidence": finding.confidence,
        "title": finding.title,
        "evidence": finding.evidence,
    }


def _rejected_llm_count(report: ReviewReport) -> int:
    total = 0
    for agent_report in report.agent_reports:
        if agent_report.agent == "llm_judge":
            count = agent_report.metrics.get("rejected_finding_count", 0)
            if isinstance(count, int):
                total += count
    return total


def _merge_counter(target: Counter, source: Counter) -> None:
    target.tp += source.tp
    target.fp += source.fp
    target.fn += source.fn


def _counter_map(counters: Dict[str, Counter]) -> Dict[str, Dict[str, Any]]:
    return {key: counter.to_dict() for key, counter in sorted(counters.items())}


def _calibration_profile(stats: EvalStats) -> Dict[str, Any]:
    return {
        "finding_id_overrides": {
            key: _override(counter) for key, counter in sorted(stats.by_finding_id.items())
        },
        "label_overrides": {
            key: _override(counter) for key, counter in sorted(stats.by_label.items())
        },
        "triage_thresholds": {
            Severity.CRITICAL.value: 0.75,
            Severity.HIGH.value: 0.80,
            Severity.MEDIUM.value: 0.75,
        },
    }


def _override(counter: Counter) -> Dict[str, Any]:
    support = counter.tp + counter.fp
    confidence = (counter.tp + 1) / (counter.tp + counter.fp + 2)
    return {
        "confidence": round(confidence, 4),
        "support": support,
        "ready": support >= 3,
    }
