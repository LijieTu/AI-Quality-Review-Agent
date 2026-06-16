from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from quality_agent.agents.notebook_execution import ExecutionResult, NotebookExecutionFailed, NotebookExecutionTimeout
from quality_agent.llm import LLMOptions
from quality_agent.notebook_execution import NotebookExecutionOptions
from quality_agent.orchestrator import QualityAgent


def write_notebook(path: Path, output_text: str) -> None:
    notebook = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {"kernelspec": {"name": "python3"}},
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["# Differential expression analysis"],
            },
            {
                "id": "test-code-cell",
                "cell_type": "code",
                "metadata": {},
                "execution_count": 1,
                "source": [
                    "from scipy.stats import ttest_rel\n",
                    "from statsmodels.stats.multitest import multipletests\n",
                    "import matplotlib.pyplot as plt\n",
                ],
                "outputs": [{"output_type": "stream", "name": "stdout", "text": output_text}],
            },
        ],
    }
    path.write_text(json.dumps(notebook), encoding="utf-8")


def write_code_notebook(path: Path, source: str) -> None:
    notebook = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"}},
        "cells": [
            {
                "cell_type": "code",
                "metadata": {},
                "execution_count": None,
                "source": source,
                "outputs": [],
            }
        ],
    }
    path.write_text(json.dumps(notebook), encoding="utf-8")


class FakeLLMClient:
    def __init__(self, response: dict) -> None:
        self.response = response
        self.calls = 0

    def complete_json(self, prompt: str, schema_hint: dict) -> dict:
        self.calls += 1
        return self.response


class PipelineTests(unittest.TestCase):
    def make_project(self, output_text: str, answer_count: int) -> Path:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        (root / "question.txt").write_text(
            "Which plasma proteins are altered after 6 months? Compare CPA and SPIRO.",
            encoding="utf-8",
        )
        (root / "rubric.txt").write_text(
            "Total points: 100\n"
            "1. Data handling (20 points)\n"
            "2. Statistical testing and adjusted p-value < 0.05 with paired tests (30 points)\n"
            "3. Significant proteins and direction (15 points)\n"
            "4. Unique and shared overlap comparison (10 points)\n"
            "5. Visualization or plot (10 points)\n"
            "6. Biological interpretation (15 points)\n"
            "Full credit, partial credit, no credit.",
            encoding="utf-8",
        )
        (root / "answer.txt").write_text(
            f"A total of {answer_count} proteins showed significant changes in the CPA group and "
            "73 proteins in the SPIRO group. Shared significant proteins: 26. "
            "Unique to CPA: 216. Unique to SPIRO: 47. The baseline to 6-month paired analysis used adjusted p-values "
            "and reported increased and decreased directions for LEP, SPINT3, INSL3, CXCL13, CCL28, "
            "ABCF3, ABL1, ACTB, ADA, and ALB. Biological interpretation links changes to signaling.",
            encoding="utf-8",
        )
        write_notebook(root / "analysis.ipynb", output_text)
        return root

    def test_pipeline_accepts_matching_counts(self) -> None:
        root = self.make_project(
            "Significant proteins (CPA): 242\n"
            "Significant proteins (SPIRO): 73\n"
            "Shared significant proteins: 26\n"
            "Unique to CPA: 216\n"
            "Unique to SPIRO: 47\n"
            "LEP SPINT3 INSL3 CXCL13 CCL28 ABCF3 ABL1 ACTB ADA ALB\n"
            "[image output]",
            242,
        )
        report = QualityAgent().review(root)
        self.assertEqual("planner", report.agent_reports[0].agent)
        self.assertEqual("differential_expression", report.agent_reports[0].metrics["task_type"])
        self.assertIn("multiple_testing_validation", report.agent_reports[0].metrics["required_checks"])
        self.assertIn("consistency", report.agent_reports[0].metrics["check_agent_map"]["multiple_testing_validation"])
        mismatch_ids = [finding.id for finding in report.all_findings() if "numeric_mismatch" in finding.id]
        self.assertEqual([], mismatch_ids)

    def test_pipeline_flags_numeric_mismatch(self) -> None:
        root = self.make_project(
            "Significant proteins (CPA): 242\n"
            "Significant proteins (SPIRO): 73\n"
            "Shared significant proteins: 26\n"
            "Unique to CPA: 216\n"
            "Unique to SPIRO: 47\n"
            "[image output]",
            240,
        )
        report = QualityAgent().review(root)
        self.assertTrue(any("numeric_mismatch" in finding.id for finding in report.all_findings()))

    def test_planner_routes_only_available_artifacts(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        (root / "question.txt").write_text("Review a biomarker interpretation.", encoding="utf-8")
        (root / "answer.txt").write_text("The answer discusses one biomarker.", encoding="utf-8")

        report = QualityAgent().review(root)
        agent_names = [agent_report.agent for agent_report in report.agent_reports]

        self.assertEqual("planner", agent_names[0])
        self.assertIn("answer", agent_names)
        self.assertIn("scientific", agent_names)
        self.assertNotIn("notebook", agent_names)
        self.assertNotIn("rubric", agent_names)
        self.assertEqual(
            "no notebook artifact was discovered",
            report.agent_reports[0].metrics["skipped_agents"]["notebook"],
        )

    def test_pipeline_flags_generic_numeric_claims_without_value_only_support(self) -> None:
        root = self.make_project(
            "Participants enrolled: 9999\n"
            "Total proteins measured: 5416\n"
            "Significant proteins (CPA): 242\n"
            "Significant proteins (SPIRO): 73\n"
            "Shared significant proteins: 26\n"
            "Unique to CPA: 216\n"
            "Unique to SPIRO: 47\n"
            "[image output]",
            242,
        )
        answer = root / "answer.txt"
        answer.write_text(
            answer.read_text(encoding="utf-8")
            + " The dataset contained 9999 proteins measured by the assay.",
            encoding="utf-8",
        )

        report = QualityAgent().review(root)

        self.assertTrue(
            any(
                ("numeric_mismatch" in finding.id or "unsupported_generic_numeric_claim" in finding.id)
                and "9999" in finding.evidence
                for finding in report.all_findings()
            )
        )

    def test_external_reported_numbers_do_not_require_notebook_support(self) -> None:
        root = self.make_project(
            "Significant proteins (CPA): 242\n"
            "Significant proteins (SPIRO): 73\n"
            "Shared significant proteins: 26\n"
            "Unique to CPA: 216\n"
            "Unique to SPIRO: 47\n"
            "[image output]",
            242,
        )
        answer = root / "answer.txt"
        answer.write_text(
            answer.read_text(encoding="utf-8")
            + " These counts were close to the 245 and 91 significant proteins reported in the paper.",
            encoding="utf-8",
        )

        report = QualityAgent().review(root)

        consistency_findings = [
            finding
            for finding in report.all_findings()
            if finding.agent == "consistency" and "reported_scientific_result" in finding.evidence
        ]
        self.assertEqual([], consistency_findings)

    def test_answer_agent_flags_dense_unstructured_result_format(self) -> None:
        root = self.make_project(
            "Significant proteins (CPA): 242\n"
            "Significant proteins (SPIRO): 73\n"
            "Shared significant proteins: 26\n"
            "Unique to CPA: 216\n"
            "Unique to SPIRO: 47\n"
            "LEP SPINT3 INSL3 CXCL13 CCL28 ABCF3 ABL1 ACTB ADA ALB\n"
            "[image output]",
            242,
        )
        answer = root / "answer.txt"
        answer.write_text(
            "The paired baseline to 6-month analysis used adjusted p-values. "
            "CPA had 242 significant proteins. SPIRO had 73 significant proteins. "
            "Twenty-six proteins were shared. CPA had 216 unique proteins. SPIRO had 47 unique proteins. "
            "Important proteins included LEP, SPINT3, INSL3, CXCL13, CCL28, ABCF3, ABL1, ACTB, ADA, and ALB. "
            "Most proteins decreased after treatment. Some proteins increased after treatment. "
            "The interpretation links the proteins to signaling and immune biology.",
            encoding="utf-8",
        )

        report = QualityAgent().review(root)
        answer_report = next(agent_report for agent_report in report.agent_reports if agent_report.agent == "answer")
        finding_ids = [finding.id for finding in answer_report.findings]

        self.assertIn("answer.unstructured_answer", finding_ids)
        self.assertIn("answer.result_listing_not_structured", finding_ids)
        self.assertEqual(False, answer_report.metrics["has_section_structure"])

    def test_notebook_execution_is_disabled_by_default(self) -> None:
        root = self.make_project(
            "Significant proteins (CPA): 242\n"
            "Significant proteins (SPIRO): 73\n"
            "Shared significant proteins: 26\n"
            "Unique to CPA: 216\n"
            "Unique to SPIRO: 47\n"
            "[image output]",
            242,
        )

        report = QualityAgent().review(root)

        self.assertNotIn("notebook_execution", [agent_report.agent for agent_report in report.agent_reports])
        self.assertNotIn("notebook_executability", report.agent_reports[0].metrics["required_checks"])

    def test_notebook_execution_passes_on_valid_temp_copy(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        (root / "question.txt").write_text("Run the notebook.", encoding="utf-8")
        (root / "answer.txt").write_text("The notebook runs.", encoding="utf-8")
        write_code_notebook(
            root / "analysis.ipynb",
            "from pathlib import Path\nPath('execution_marker.txt').write_text('ran')\nprint('ok')",
        )

        def fake_execute(notebook_path: Path, timeout_seconds: float, deps: object) -> ExecutionResult:
            (notebook_path.parent / "execution_marker.txt").write_text("ran", encoding="utf-8")
            return ExecutionResult(status="passed", duration_seconds=0.01, executed_cell_count=1, kernel_name="python3")

        with mock.patch("quality_agent.agents.notebook_execution._load_execution_dependencies", return_value=object()):
            execute_patch = mock.patch("quality_agent.agents.notebook_execution._execute_notebook_copy", side_effect=fake_execute)
            with execute_patch:
                report = QualityAgent(
                    notebook_execution_options=NotebookExecutionOptions(enabled=True, timeout_seconds=30, copy_limit_mb=10)
                ).review(root)
        execution_report = next(agent_report for agent_report in report.agent_reports if agent_report.agent == "notebook_execution")

        self.assertEqual([], execution_report.findings)
        self.assertEqual("passed", execution_report.metrics["status"])
        self.assertEqual(True, execution_report.metrics["temp_execution"])
        self.assertGreaterEqual(execution_report.metrics["executed_cell_count"], 1)
        self.assertFalse((root / "execution_marker.txt").exists())
        self.assertIn("notebook_executability", report.agent_reports[0].metrics["required_checks"])

    def test_notebook_execution_runtime_error_is_critical(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        (root / "question.txt").write_text("Run the notebook.", encoding="utf-8")
        (root / "answer.txt").write_text("The notebook runs.", encoding="utf-8")
        write_code_notebook(root / "analysis.ipynb", "raise RuntimeError('boom')")

        with mock.patch("quality_agent.agents.notebook_execution._load_execution_dependencies", return_value=object()):
            execute_patch = mock.patch(
                "quality_agent.agents.notebook_execution._execute_notebook_copy",
                side_effect=NotebookExecutionFailed("RuntimeError: boom"),
            )
            with execute_patch:
                report = QualityAgent(
                    notebook_execution_options=NotebookExecutionOptions(enabled=True, timeout_seconds=30, copy_limit_mb=10)
                ).review(root)
        execution_report = next(agent_report for agent_report in report.agent_reports if agent_report.agent == "notebook_execution")

        self.assertEqual("execution_error", execution_report.metrics["status"])
        self.assertTrue(any(finding.severity.value == "critical" for finding in execution_report.findings))

    def test_notebook_execution_timeout_is_high(self) -> None:
        root = self.make_project(
            "Significant proteins (CPA): 242\n"
            "Significant proteins (SPIRO): 73\n"
            "Shared significant proteins: 26\n"
            "Unique to CPA: 216\n"
            "Unique to SPIRO: 47\n"
            "[image output]",
            242,
        )

        with mock.patch("quality_agent.agents.notebook_execution._load_execution_dependencies", return_value=object()):
            execute_patch = mock.patch(
                "quality_agent.agents.notebook_execution._execute_notebook_copy",
                side_effect=NotebookExecutionTimeout("timed out"),
            )
            with execute_patch:
                report = QualityAgent(
                    notebook_execution_options=NotebookExecutionOptions(enabled=True, timeout_seconds=1, copy_limit_mb=10)
                ).review(root)
        execution_report = next(agent_report for agent_report in report.agent_reports if agent_report.agent == "notebook_execution")

        self.assertEqual("timeout", execution_report.metrics["status"])
        self.assertTrue(any(finding.severity.value == "high" for finding in execution_report.findings))

    def test_notebook_execution_missing_dependencies_is_medium(self) -> None:
        root = self.make_project(
            "Significant proteins (CPA): 242\n"
            "Significant proteins (SPIRO): 73\n"
            "Shared significant proteins: 26\n"
            "Unique to CPA: 216\n"
            "Unique to SPIRO: 47\n"
            "[image output]",
            242,
        )

        with mock.patch(
            "quality_agent.agents.notebook_execution._load_execution_dependencies",
            side_effect=ImportError("missing nbclient"),
        ):
            report = QualityAgent(
                notebook_execution_options=NotebookExecutionOptions(enabled=True, timeout_seconds=30, copy_limit_mb=10)
            ).review(root)
        execution_report = next(agent_report for agent_report in report.agent_reports if agent_report.agent == "notebook_execution")

        self.assertEqual("dependency_missing", execution_report.metrics["status"])
        self.assertTrue(any(finding.severity.value == "medium" for finding in execution_report.findings))

    def test_notebook_execution_copy_limit_is_medium(self) -> None:
        root = self.make_project(
            "Significant proteins (CPA): 242\n"
            "Significant proteins (SPIRO): 73\n"
            "Shared significant proteins: 26\n"
            "Unique to CPA: 216\n"
            "Unique to SPIRO: 47\n"
            "[image output]",
            242,
        )

        with mock.patch("quality_agent.agents.notebook_execution._load_execution_dependencies", return_value=object()):
            report = QualityAgent(
                notebook_execution_options=NotebookExecutionOptions(enabled=True, timeout_seconds=30, copy_limit_mb=0.000001)
            ).review(root)
        execution_report = next(agent_report for agent_report in report.agent_reports if agent_report.agent == "notebook_execution")

        self.assertEqual("copy_limit_exceeded", execution_report.metrics["status"])
        self.assertTrue(any(finding.severity.value == "medium" for finding in execution_report.findings))

    def test_llm_review_is_disabled_by_default(self) -> None:
        root = self.make_project(
            "Significant proteins (CPA): 242\n"
            "Significant proteins (SPIRO): 73\n"
            "Shared significant proteins: 26\n"
            "Unique to CPA: 216\n"
            "Unique to SPIRO: 47\n"
            "[image output]",
            242,
        )

        report = QualityAgent().review(root)

        self.assertNotIn("llm_judge", [agent_report.agent for agent_report in report.agent_reports])

    def test_llm_review_runs_with_fake_client_and_adapts_findings(self) -> None:
        root = self.make_project(
            "Significant proteins (CPA): 242\n"
            "Significant proteins (SPIRO): 73\n"
            "Shared significant proteins: 26\n"
            "Unique to CPA: 216\n"
            "Unique to SPIRO: 47\n"
            "[image output]",
            242,
        )
        client = FakeLLMClient(
            {
                "summary": "The answer needs a caveat.",
                "confidence": 0.91,
                "findings": [
                    {
                        "severity": "medium",
                        "title": "Answer overstates certainty",
                        "evidence_quote": "Biological interpretation links changes to signaling.",
                        "analysis": "The answer interprets biology without a limitation statement.",
                        "recommendation": "Add a caveat explaining that the analysis is associative.",
                        "artifact": "answer",
                        "tags": ["interpretation"],
                    }
                ],
            }
        )

        base_report = QualityAgent().review(root)
        report = QualityAgent(
            llm_options=LLMOptions(enabled=True, model="fake-model", api_key="fake", policy="always", cache_enabled=False),
            llm_client=client,
        ).review(root)

        llm_reports = [agent_report for agent_report in report.agent_reports if agent_report.agent == "llm_judge"]
        self.assertEqual(1, len(llm_reports))
        self.assertEqual(1, client.calls)
        self.assertTrue(any(finding.agent == "llm_judge" for finding in report.all_findings()))
        self.assertLess(report.overall_score, base_report.overall_score)

    def test_llm_evidence_less_findings_are_rejected_without_score_bonus(self) -> None:
        root = self.make_project(
            "Significant proteins (CPA): 242\n"
            "Significant proteins (SPIRO): 73\n"
            "Shared significant proteins: 26\n"
            "Unique to CPA: 216\n"
            "Unique to SPIRO: 47\n"
            "[image output]",
            242,
        )
        client = FakeLLMClient(
            {
                "summary": "Unsupported response.",
                "confidence": 0.9,
                "findings": [
                    {
                        "severity": "high",
                        "title": "Evidence-free claim",
                        "analysis": "This does not quote the evidence pack.",
                        "recommendation": "Revise.",
                        "artifact": "answer",
                    }
                ],
            }
        )

        base_report = QualityAgent().review(root)
        report = QualityAgent(
            llm_options=LLMOptions(enabled=True, model="fake-model", api_key="fake", policy="always", cache_enabled=False),
            llm_client=client,
        ).review(root)
        llm_report = next(agent_report for agent_report in report.agent_reports if agent_report.agent == "llm_judge")

        self.assertEqual([], llm_report.findings)
        self.assertEqual(1, llm_report.metrics["rejected_finding_count"])
        self.assertEqual(base_report.overall_score, report.overall_score)

    def test_llm_invalid_findings_shape_is_reported_as_infrastructure_finding(self) -> None:
        root = self.make_project(
            "Significant proteins (CPA): 242\n"
            "Significant proteins (SPIRO): 73\n"
            "Shared significant proteins: 26\n"
            "Unique to CPA: 216\n"
            "Unique to SPIRO: 47\n"
            "[image output]",
            242,
        )
        client = FakeLLMClient({"summary": "Invalid.", "findings": "not-a-list"})

        report = QualityAgent(
            llm_options=LLMOptions(enabled=True, model="fake-model", api_key="fake", policy="always", cache_enabled=False),
            llm_client=client,
        ).review(root)

        self.assertTrue(any(finding.id == "llm_judge.invalid_response_shape" for finding in report.all_findings()))

    def test_llm_critical_finding_does_not_override_verdict(self) -> None:
        root = self.make_project(
            "Significant proteins (CPA): 242\n"
            "Significant proteins (SPIRO): 73\n"
            "Shared significant proteins: 26\n"
            "Unique to CPA: 216\n"
            "Unique to SPIRO: 47\n"
            "[image output]",
            242,
        )
        client = FakeLLMClient(
            {
                "summary": "Model attempts to fail the package.",
                "confidence": 0.1,
                "findings": [
                    {
                        "severity": "critical",
                        "title": "Do not let LLM severity own the verdict",
                        "evidence_quote": "Biological interpretation links changes to signaling.",
                        "analysis": "This should be capped to medium.",
                        "recommendation": "Review manually.",
                        "artifact": "answer",
                        "tags": ["interpretation"],
                    }
                ],
            }
        )

        report = QualityAgent(
            llm_options=LLMOptions(enabled=True, model="fake-model", api_key="fake", policy="always", cache_enabled=False),
            llm_client=client,
        ).review(root)
        llm_finding = next(finding for finding in report.all_findings() if finding.agent == "llm_judge")

        self.assertEqual("pass", report.verdict.value)
        self.assertEqual("medium", llm_finding.severity.value)
        self.assertIn("llm_severity_capped", llm_finding.tags)

    def test_llm_quote_matching_normalizes_unicode_hyphens(self) -> None:
        root = self.make_project(
            "Significant proteins (CPA): 242\n"
            "Significant proteins (SPIRO): 73\n"
            "Shared significant proteins: 26\n"
            "Unique to CPA: 216\n"
            "Unique to SPIRO: 47\n"
            "LEP SPINT3 INSL3 CXCL13 CCL28 ABCF3 ABL1 ACTB ADA ALB\n"
            "[image output]",
            242,
        )
        answer = root / "answer.txt"
        answer.write_text(
            answer.read_text(encoding="utf-8") + " The 6\u2011month follow-up is described without caveats.",
            encoding="utf-8",
        )
        client = FakeLLMClient(
            {
                "summary": "Hyphen-normalized quote.",
                "confidence": 0.88,
                "findings": [
                    {
                        "severity": "low",
                        "title": "Quote with ASCII hyphen still matches",
                        "evidence_quote": "The 6-month follow-up is described without caveats.",
                        "analysis": "The evidence pack uses a non-breaking hyphen.",
                        "recommendation": "Add a limitation.",
                        "artifact": "answer",
                        "tags": ["interpretation"],
                    }
                ],
            }
        )

        report = QualityAgent(
            llm_options=LLMOptions(enabled=True, model="fake-model", api_key="fake", policy="always", cache_enabled=False),
            llm_client=client,
        ).review(root)

        self.assertTrue(any(finding.title == "Quote with ASCII hyphen still matches" for finding in report.all_findings()))

    def test_llm_borderline_policy_skips_high_confidence_pass(self) -> None:
        root = self.make_project(
            "Significant proteins (CPA): 242\n"
            "Significant proteins (SPIRO): 73\n"
            "Shared significant proteins: 26\n"
            "Unique to CPA: 216\n"
            "Unique to SPIRO: 47\n"
            "[image output]",
            242,
        )
        client = FakeLLMClient({"summary": "Should not run.", "findings": []})

        report = QualityAgent(
            llm_options=LLMOptions(enabled=True, model="fake-model", api_key="fake", policy="borderline", cache_enabled=False),
            llm_client=client,
        ).review(root)
        llm_report = next(agent_report for agent_report in report.agent_reports if agent_report.agent == "llm_judge")

        self.assertEqual(0, client.calls)
        self.assertTrue(llm_report.metrics["skipped"])

    def test_llm_cache_does_not_mutate_reviewed_project_by_default(self) -> None:
        root = self.make_project(
            "Significant proteins (CPA): 242\n"
            "Significant proteins (SPIRO): 73\n"
            "Shared significant proteins: 26\n"
            "Unique to CPA: 216\n"
            "Unique to SPIRO: 47\n"
            "[image output]",
            242,
        )
        client = FakeLLMClient({"summary": "No findings.", "findings": []})

        report = QualityAgent(
            llm_options=LLMOptions(enabled=True, model="fake-model", api_key="fake", policy="always"),
            llm_client=client,
        ).review(root)
        llm_report = next(agent_report for agent_report in report.agent_reports if agent_report.agent == "llm_judge")

        self.assertFalse((root / ".quality_agent").exists())
        self.assertNotIn(str(root), llm_report.metrics["cache_dir"])


if __name__ == "__main__":
    unittest.main()
