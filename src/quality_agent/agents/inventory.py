from __future__ import annotations

from typing import Optional

from quality_agent.agents.base import ReviewAgent
from quality_agent.loaders import InputBundle
from quality_agent.models import AgentReport, Severity
from quality_agent.notebook_tools import NotebookSummary


class InventoryAgent(ReviewAgent):
    name = "inventory"

    def review(
        self,
        bundle: InputBundle,
        notebook: Optional[NotebookSummary],
        notebook_error: Optional[str] = None,
    ) -> AgentReport:
        findings = []
        if not bundle.answer_path or not bundle.answer_path.exists():
            findings.append(
                self.finding(
                    "missing_answer",
                    Severity.CRITICAL,
                    0.98,
                    "Missing answer.txt",
                    "No answer artifact was found or the configured path does not exist.",
                    "Provide an answer file or pass --answer with the correct path.",
                    bundle.answer_path,
                    tags=["inputs"],
                )
            )
        if not bundle.rubric_path or not bundle.rubric_path.exists():
            findings.append(
                self.finding(
                    "missing_rubric",
                    Severity.HIGH,
                    0.96,
                    "Missing rubric.txt",
                    "No rubric artifact was found or the configured path does not exist.",
                    "Provide a rubric file or pass --rubric with the correct path.",
                    bundle.rubric_path,
                    tags=["inputs"],
                )
            )
        if not bundle.notebook_path or not bundle.notebook_path.exists():
            findings.append(
                self.finding(
                    "missing_notebook",
                    Severity.HIGH,
                    0.94,
                    "Missing analysis notebook",
                    "No Jupyter notebook was discovered. The agent cannot validate execution, plots, or calculations.",
                    "Add analysis.ipynb or pass --notebook with the analysis notebook path.",
                    bundle.notebook_path,
                    tags=["inputs", "reproducibility"],
                )
            )
        if not bundle.question_path or not bundle.question_path.exists():
            findings.append(
                self.finding(
                    "missing_question",
                    Severity.LOW,
                    0.75,
                    "Missing question or prompt file",
                    "A question.txt or prompt.txt file was not found, so coverage checks have less context.",
                    "Include the original question/prompt when possible.",
                    bundle.question_path,
                    tags=["inputs"],
                )
            )
        if len(bundle.supporting_files) == 0:
            findings.append(
                self.finding(
                    "no_supporting_files",
                    Severity.LOW,
                    0.7,
                    "No supporting artifacts discovered",
                    "No data tables, plots, or auxiliary artifacts were found under the project directory.",
                    "Keep source data summaries, rendered figures, and exported result tables with the review bundle.",
                    bundle.project_path,
                    tags=["inputs", "reproducibility"],
                )
            )
        return self.report(
            findings,
            has_answer=bool(bundle.answer_text),
            has_rubric=bool(bundle.rubric_text),
            has_question=bool(bundle.question_text),
            has_notebook=bool(bundle.notebook_path),
            supporting_file_count=len(bundle.supporting_files),
        )

