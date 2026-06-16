from __future__ import annotations

from typing import List, Optional

from quality_agent.agents.base import ReviewAgent
from quality_agent.loaders import InputBundle
from quality_agent.models import AgentReport, Severity
from quality_agent.notebook_tools import NotebookSummary
from quality_agent.text_utils import contains_any


class PlannerAgent(ReviewAgent):
    name = "planner"

    def __init__(self, enable_llm: bool = False, enable_notebook_execution: bool = False) -> None:
        self.enable_llm = enable_llm
        self.enable_notebook_execution = enable_notebook_execution

    def review(
        self,
        bundle: InputBundle,
        notebook: Optional[NotebookSummary],
        notebook_error: Optional[str] = None,
    ) -> AgentReport:
        task_type = _detect_task_type(bundle.question_text, bundle.rubric_text, bundle.answer_text)
        required_checks = _required_checks(bundle.question_text, bundle.rubric_text)
        if self.enable_notebook_execution:
            required_checks.append("notebook_executability")
        if self.enable_llm:
            required_checks.append("llm_semantic_review")
        planned_agents, skipped_agents, check_agent_map = _plan_agents(
            bundle,
            notebook,
            notebook_error,
            required_checks,
            enable_llm=self.enable_llm,
            enable_notebook_execution=self.enable_notebook_execution,
        )
        findings = []

        if not bundle.question_text and not bundle.rubric_text:
            findings.append(
                self.finding(
                    "limited_context",
                    Severity.LOW,
                    0.72,
                    "Review plan has limited context",
                    "No question or rubric text was available, so the planner cannot tailor checks to the task.",
                    "Include the original question and rubric for more targeted review planning.",
                    bundle.project_path,
                    tags=["planning", "inputs"],
                )
            )

        if task_type == "unknown":
            findings.append(
                self.finding(
                    "unknown_task_type",
                    Severity.INFO,
                    0.6,
                    "Task type could not be inferred",
                    "The planner did not identify a known scientific task pattern from the available text.",
                    "This is acceptable for generic review, but adding task-specific metadata improves validation.",
                    bundle.project_path,
                    tags=["planning"],
                )
            )

        return self.report(
            findings,
            task_type=task_type,
            planned_agents=planned_agents,
            required_checks=required_checks,
            check_agent_map=check_agent_map,
            skipped_agents=skipped_agents,
            notebook_available=bool(notebook),
            notebook_parse_error=bool(notebook_error),
        )


def _detect_task_type(question: str, rubric: str, answer: str) -> str:
    combined = f"{question}\n{rubric}\n{answer}".lower()
    if contains_any(combined, ["differential expression", "differential abundance"]):
        return "differential_expression"
    if contains_any(combined, ["significantly altered", "significant proteins", "altered proteins"]) and contains_any(
        combined, ["baseline", "6-month", "6 months", "treated", "control", "comparison"]
    ):
        return "differential_expression"
    if contains_any(combined, ["pathway", "enrichment", "gene set"]):
        return "pathway_analysis"
    if contains_any(combined, ["biomarker", "marker", "diagnostic"]):
        return "biomarker_interpretation"
    if contains_any(combined, ["drug", "mechanism", "target"]):
        return "drug_mechanism_reasoning"
    if contains_any(combined, ["protocol", "method", "procedure"]):
        return "protocol_explanation"
    return "unknown"


def _plan_agents(
    bundle: InputBundle,
    notebook: Optional[NotebookSummary],
    notebook_error: Optional[str],
    required_checks: List[str],
    enable_llm: bool = False,
    enable_notebook_execution: bool = False,
) -> tuple[List[str], dict[str, str], dict[str, List[str]]]:
    check_agent_map = _agents_for_checks(required_checks)
    candidate_agents = _ordered_unique(agent for agents in check_agent_map.values() for agent in agents)
    planned: List[str] = []
    skipped: dict[str, str] = {}

    if "inventory" in candidate_agents:
        planned.append("inventory")

    if "notebook" in candidate_agents and bundle.notebook_path:
        planned.append("notebook")
    elif "notebook" in candidate_agents:
        skipped["notebook"] = "no notebook artifact was discovered"

    if "rubric" in candidate_agents and bundle.rubric_text:
        planned.append("rubric")
    elif "rubric" in candidate_agents:
        skipped["rubric"] = "no rubric text was available"

    if "answer" in candidate_agents and bundle.answer_text:
        planned.append("answer")
    elif "answer" in candidate_agents:
        skipped["answer"] = "no answer text was available"

    if "scientific" in candidate_agents and bundle.answer_text:
        planned.append("scientific")
    elif "scientific" in candidate_agents:
        skipped["scientific"] = "scientific verification requires answer text"

    if "consistency" in candidate_agents and bundle.answer_text and (notebook or notebook_error):
        planned.append("consistency")
    elif "consistency" in candidate_agents and not bundle.answer_text:
        skipped["consistency"] = "answer/notebook consistency requires answer text"
    elif "consistency" in candidate_agents:
        skipped["consistency"] = "answer/notebook consistency requires a parsed or parse-attempted notebook"

    if "notebook_execution" in candidate_agents and enable_notebook_execution and bundle.notebook_path:
        planned.append("notebook_execution")
    elif "notebook_execution" in candidate_agents and not enable_notebook_execution:
        skipped["notebook_execution"] = "notebook execution is disabled"
    elif "notebook_execution" in candidate_agents:
        skipped["notebook_execution"] = "notebook execution requires a notebook artifact"

    if "llm_judge" in candidate_agents and enable_llm and bundle.answer_text and (bundle.question_text or bundle.rubric_text):
        planned.append("llm_judge")
    elif "llm_judge" in candidate_agents and not enable_llm:
        skipped["llm_judge"] = "LLM review is disabled"
    elif "llm_judge" in candidate_agents and not bundle.answer_text:
        skipped["llm_judge"] = "LLM review requires answer text"
    elif "llm_judge" in candidate_agents:
        skipped["llm_judge"] = "LLM review requires question or rubric text"

    return _ordered_unique(planned), skipped, check_agent_map


def _agents_for_checks(required_checks: List[str]) -> dict[str, List[str]]:
    mapping = {
        "artifact_inventory": ["inventory"],
        "answer_rubric_coverage": ["rubric", "answer"],
        "notebook_execution_state": ["notebook"],
        "answer_notebook_consistency": ["consistency"],
        "scientific_interpretation": ["scientific"],
        "paired_design_validation": ["notebook", "answer"],
        "multiple_testing_validation": ["notebook", "answer", "consistency"],
        "group_overlap_validation": ["answer", "consistency"],
        "visualization_validation": ["notebook"],
        "citation_grounding": ["answer", "scientific"],
        "llm_semantic_review": ["llm_judge"],
        "notebook_executability": ["notebook_execution"],
    }
    return {check: mapping[check] for check in required_checks if check in mapping}


def _ordered_unique(values) -> List[str]:
    ordered: List[str] = []
    seen = set()
    for value in values:
        if value in seen:
            continue
        ordered.append(value)
        seen.add(value)
    return ordered


def _required_checks(question: str, rubric: str) -> List[str]:
    combined = f"{question}\n{rubric}".lower()
    checks = [
        "artifact_inventory",
        "answer_rubric_coverage",
        "notebook_execution_state",
        "answer_notebook_consistency",
        "scientific_interpretation",
    ]
    if contains_any(combined, ["paired", "baseline", "6-month", "6 months"]):
        checks.append("paired_design_validation")
    if contains_any(combined, ["adjusted p", "adj p", "fdr", "multiple testing", "benjamini"]):
        checks.append("multiple_testing_validation")
    if contains_any(combined, ["unique", "shared", "overlap", "compare"]):
        checks.append("group_overlap_validation")
    if contains_any(combined, ["figure", "plot", "visualization", "volcano", "bar plot"]):
        checks.append("visualization_validation")
    if contains_any(combined, ["citation", "published", "paper", "study"]):
        checks.append("citation_grounding")
    return checks
