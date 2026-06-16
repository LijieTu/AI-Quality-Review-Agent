from __future__ import annotations

from datetime import datetime, timezone
from dataclasses import replace
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from quality_agent.calibration import CalibrationProfile
from quality_agent.agents import (
    AnswerQualityAgent,
    ConsistencyAgent,
    InventoryAgent,
    NotebookExecutionAgent,
    NotebookAnalyzerAgent,
    PlannerAgent,
    RubricReviewerAgent,
    ScientificVerifierAgent,
)
from quality_agent.agents.base import ReviewAgent
from quality_agent.agents.llm_judge import LLMJudgeAgent
from quality_agent.llm import LLMClient, LLMOptions
from quality_agent.loaders import discover_inputs
from quality_agent.models import AgentReport, ReviewReport, VerificationReport, finding_key
from quality_agent.notebook_execution import NotebookExecutionOptions
from quality_agent.notebook_tools import NotebookSummary, load_notebook
from quality_agent.scoring import aggregate_confidence, aggregate_score, score_from_findings, verdict_for
from quality_agent.triage import triage_for
from quality_agent.verification import verify_findings


class QualityAgent:
    def __init__(
        self,
        agents: Optional[Iterable[ReviewAgent]] = None,
        llm_options: Optional[LLMOptions] = None,
        llm_client: Optional[LLMClient] = None,
        notebook_execution_options: Optional[NotebookExecutionOptions] = None,
        calibration: Optional[CalibrationProfile] = None,
        enable_verifier: bool = False,
    ) -> None:
        self.llm_options = llm_options or LLMOptions()
        self.notebook_execution_options = notebook_execution_options or NotebookExecutionOptions()
        self.calibration = calibration or CalibrationProfile({})
        self.enable_verifier = enable_verifier
        self.planner = PlannerAgent(
            enable_llm=self.llm_options.enabled,
            enable_notebook_execution=self.notebook_execution_options.enabled,
        )
        specialist_agents = list(agents) if agents else [
            InventoryAgent(),
            NotebookAnalyzerAgent(),
            RubricReviewerAgent(),
            AnswerQualityAgent(),
            ConsistencyAgent(),
            ScientificVerifierAgent(),
        ]
        if self.notebook_execution_options.enabled and not any(
            agent.name == "notebook_execution" for agent in specialist_agents
        ):
            specialist_agents.append(NotebookExecutionAgent(self.notebook_execution_options))
        if self.llm_options.enabled and not any(agent.name == "llm_judge" for agent in specialist_agents):
            specialist_agents.append(LLMJudgeAgent(self.llm_options, llm_client))
        for agent in specialist_agents:
            if agent.name == self.planner.name:
                self.planner = agent  # type: ignore[assignment]
        self.agent_registry: Dict[str, ReviewAgent] = {
            agent.name: agent for agent in specialist_agents if agent.name != self.planner.name
        }

    def review(
        self,
        project_path: Path,
        answer: Optional[Path] = None,
        rubric: Optional[Path] = None,
        question: Optional[Path] = None,
        notebook: Optional[Path] = None,
    ) -> ReviewReport:
        bundle = discover_inputs(
            project_path=project_path,
            answer=answer,
            rubric=rubric,
            question=question,
            notebook=notebook,
        )
        notebook_summary: Optional[NotebookSummary] = None
        notebook_error: Optional[str] = None
        if bundle.notebook_path and bundle.notebook_path.exists():
            try:
                notebook_summary = load_notebook(bundle.notebook_path)
            except Exception as exc:  # pragma: no cover - exact parser failures vary
                notebook_error = f"{type(exc).__name__}: {exc}"

        planner_report = self.planner.review(bundle, notebook_summary, notebook_error=notebook_error)
        reports: List[AgentReport] = [planner_report]
        planned_agent_names = _planned_agent_names(planner_report, self.agent_registry)
        llm_agent_names = [name for name in planned_agent_names if name == "llm_judge"]
        for agent_name in [name for name in planned_agent_names if name != "llm_judge"]:
            agent = self.agent_registry[agent_name]
            reports.append(agent.review(bundle, notebook_summary, notebook_error=notebook_error))

        verification = verify_findings(bundle, notebook_summary, reports) if self.enable_verifier else VerificationReport()

        for agent_name in llm_agent_names:
            agent = self.agent_registry[agent_name]
            if isinstance(agent, LLMJudgeAgent):
                reports.append(agent.review_with_context(bundle, notebook_summary, notebook_error, previous_reports=reports))

        active_reports = _active_reports(reports, verification, self.calibration)
        findings = [finding for report in active_reports for finding in report.findings]
        overall_score = aggregate_score(active_reports)
        confidence = aggregate_confidence(findings, self.calibration)
        verdict = verdict_for(overall_score, findings)
        triage = triage_for(verdict, overall_score, confidence, findings, active_reports, self.calibration)
        return ReviewReport(
            project_path=str(bundle.project_path),
            generated_at=datetime.now(timezone.utc).isoformat(),
            verdict=verdict,
            overall_score=overall_score,
            confidence=confidence,
            triage=triage,
            verification=verification,
            input_summary=bundle.summary(),
            agent_reports=reports,
        )


def _planned_agent_names(planner_report: AgentReport, registry: Dict[str, ReviewAgent]) -> List[str]:
    planned = planner_report.metrics.get("planned_agents", [])
    if not isinstance(planned, list):
        return list(registry)
    return [name for name in planned if isinstance(name, str) and name in registry]


def _active_reports(
    reports: List[AgentReport],
    verification: VerificationReport,
    calibration: CalibrationProfile,
) -> List[AgentReport]:
    refuted_keys = verification.refuted_keys()
    active: List[AgentReport] = []
    for report in reports:
        findings = [finding for finding in report.findings if finding_key(finding) not in refuted_keys]
        if findings == report.findings and not calibration.applied:
            active.append(report)
        else:
            active.append(replace(report, findings=findings, score=score_from_findings(findings, calibration=calibration)))
    return active
