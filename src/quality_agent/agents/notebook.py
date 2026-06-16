from __future__ import annotations

import re
from pathlib import Path
from typing import List, Optional

from quality_agent.agents.base import ReviewAgent
from quality_agent.file_references import is_generated_output_reference
from quality_agent.loaders import InputBundle
from quality_agent.models import AgentReport, Severity
from quality_agent.notebook_tools import NotebookSummary
from quality_agent.text_utils import contains_any


class NotebookAnalyzerAgent(ReviewAgent):
    name = "notebook"

    def review(
        self,
        bundle: InputBundle,
        notebook: Optional[NotebookSummary],
        notebook_error: Optional[str] = None,
    ) -> AgentReport:
        findings = []
        if not bundle.notebook_path:
            return self.report(findings, available=False)
        if notebook_error:
            findings.append(
                self.finding(
                    "parse_failed",
                    Severity.CRITICAL,
                    0.98,
                    "Notebook could not be parsed",
                    notebook_error,
                    "Regenerate or repair the notebook JSON before review.",
                    bundle.notebook_path,
                    tags=["notebook", "execution"],
                )
            )
            return self.report(findings, available=True, parsed=False)
        if not notebook:
            return self.report(findings, available=True, parsed=False)

        code_cells = notebook.code_cells
        nonempty_code = notebook.nonempty_code_cells
        unexecuted = [cell for cell in nonempty_code if cell.execution_count is None]
        error_cells = [cell for cell in code_cells if cell.error_names]
        counts = [cell.execution_count for cell in nonempty_code if cell.execution_count is not None]

        if not nonempty_code:
            findings.append(
                self.finding(
                    "no_code",
                    Severity.HIGH,
                    0.92,
                    "Notebook has no executable analysis code",
                    "No non-empty code cells were found.",
                    "Include executable cells for loading data, analysis, statistics, and figures.",
                    notebook.path,
                    tags=["notebook", "reproducibility"],
                )
            )
        if unexecuted:
            severity = Severity.HIGH if len(unexecuted) == len(nonempty_code) else Severity.MEDIUM
            findings.append(
                self.finding(
                    "unexecuted_cells",
                    severity,
                    0.88,
                    "Notebook contains unexecuted code cells",
                    f"{len(unexecuted)} of {len(nonempty_code)} non-empty code cells have no execution count.",
                    "Restart the kernel and run all cells before delivery.",
                    notebook.path,
                    cell=unexecuted[0].index,
                    tags=["notebook", "execution"],
                )
            )
        if error_cells:
            names = sorted({name for cell in error_cells for name in cell.error_names})
            findings.append(
                self.finding(
                    "error_outputs",
                    Severity.CRITICAL,
                    0.97,
                    "Notebook contains error outputs",
                    f"Error outputs were found in cells {[cell.index for cell in error_cells]}: {', '.join(names)}.",
                    "Fix the failing cells and rerun the notebook cleanly.",
                    notebook.path,
                    cell=error_cells[0].index,
                    tags=["notebook", "execution"],
                )
            )
        if len(counts) > 1 and counts != sorted(counts):
            findings.append(
                self.finding(
                    "non_monotonic_execution",
                    Severity.MEDIUM,
                    0.84,
                    "Notebook execution order appears stale",
                    f"Execution counts are not monotonic: {counts}.",
                    "Run the notebook from a clean kernel in top-to-bottom order.",
                    notebook.path,
                    tags=["notebook", "reproducibility"],
                )
            )

        source = notebook.source_text.lower()
        prompt = (bundle.question_text + "\n" + bundle.rubric_text).lower()
        if _requires_multiple_testing(prompt) and not contains_any(source, ["multipletests", "fdr", "benjamini", "p.adjust", "adjusted p"]):
            findings.append(
                self.finding(
                    "missing_multiple_testing",
                    Severity.HIGH,
                    0.88,
                    "Multiple-testing correction was not detected",
                    "The prompt/rubric asks for adjusted p-values, but the notebook source does not contain a recognizable correction step.",
                    "Apply and report an FDR or equivalent multiple-testing correction across tested features.",
                    notebook.path,
                    tags=["statistics", "notebook"],
                )
            )
        if _requires_paired_test(prompt) and not contains_any(source, ["ttest_rel", "paired", "wilcoxon", "pair"]):
            findings.append(
                self.finding(
                    "missing_paired_test",
                    Severity.HIGH,
                    0.86,
                    "Paired test was not detected",
                    "The prompt/rubric describes paired baseline and follow-up samples, but the notebook lacks a recognizable paired test.",
                    "Match participants across time points and use a paired statistical test.",
                    notebook.path,
                    tags=["statistics", "notebook"],
                )
            )
        if _requires_visualization(prompt):
            has_image_output = any("[image output]" in cell.output_text for cell in notebook.cells)
            has_plot_source = contains_any(source, ["plt.", "seaborn", "sns.", "plot(", "volcano"])
            if not has_image_output and not has_plot_source:
                findings.append(
                    self.finding(
                        "missing_visualization",
                        Severity.MEDIUM,
                        0.82,
                        "No visualization was detected",
                        "The rubric asks for a figure, but the notebook has no image outputs or obvious plotting code.",
                        "Add at least one labeled plot that supports the reported results.",
                        notebook.path,
                        tags=["visualization", "notebook"],
                    )
                )

        missing_refs = _missing_data_references(notebook.source_text, notebook.path.parent, bundle.project_path)
        if missing_refs:
            findings.append(
                self.finding(
                    "missing_referenced_files",
                    Severity.MEDIUM,
                    0.8,
                    "Notebook references files that were not found",
                    "Missing references: " + ", ".join(missing_refs[:8]),
                    "Keep notebook paths relative to the notebook or project root, and include required data artifacts.",
                    notebook.path,
                    tags=["notebook", "reproducibility"],
                )
            )

        return self.report(
            findings,
            available=True,
            parsed=True,
            nbformat=notebook.nbformat,
            kernel_name=notebook.kernel_name,
            cell_count=len(notebook.cells),
            code_cell_count=len(code_cells),
            nonempty_code_cell_count=len(nonempty_code),
            unexecuted_nonempty_code_cells=len(unexecuted),
            error_cell_count=len(error_cells),
            image_output_count=sum(1 for cell in notebook.cells if "[image output]" in cell.output_text),
        )


def _requires_multiple_testing(prompt: str) -> bool:
    return contains_any(prompt, ["adjusted p", "multiple testing", "fdr", "benjamini", "adj p"])


def _requires_paired_test(prompt: str) -> bool:
    return contains_any(prompt, ["paired", "baseline", "6-month", "6 month"]) and contains_any(
        prompt, ["baseline", "0 months", "0-month"]
    )


def _requires_visualization(prompt: str) -> bool:
    return contains_any(prompt, ["visualization", "figure", "plot", "volcano", "bar plot"])


def _missing_data_references(source_text: str, notebook_dir: Path, project_path: Path) -> List[str]:
    refs = []
    pattern = re.compile(r"['\"]([^'\"]+\.(?:csv|tsv|parquet|xlsx|xls|json|png|jpg|jpeg|pdf))['\"]", re.I)
    for match in pattern.finditer(source_text):
        ref = match.group(1)
        if ref.startswith(("http://", "https://", "s3://", "gs://")):
            continue
        if is_generated_output_reference(ref, source_text):
            continue
        if _reference_exists(ref, notebook_dir, project_path):
            continue
        refs.append(ref)
    return sorted(set(refs))


def _reference_exists(ref: str, notebook_dir: Path, project_path: Path) -> bool:
    candidates = [
        notebook_dir / ref,
        project_path / ref,
        project_path / "data" / ref,
    ]
    return any(candidate.exists() for candidate in candidates)
