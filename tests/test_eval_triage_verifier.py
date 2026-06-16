from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from quality_agent.cli import main
from quality_agent.evaluation import _score_llm_expectations, evaluate_manifest
from quality_agent.file_references import is_generated_output_reference
from quality_agent.loaders import discover_inputs
from quality_agent.models import AgentReport, Finding, Location, Severity
from quality_agent.notebook_tools import load_notebook
from quality_agent.orchestrator import QualityAgent
from quality_agent.verification import verify_findings


FIXTURES = Path(__file__).resolve().parent / "eval_fixtures"


class EvalTriageVerifierTests(unittest.TestCase):
    def test_eval_manifest_counts_audited_labels_and_keeps_unlisted_neutral(self) -> None:
        result = evaluate_manifest(FIXTURES / "manifest.json")
        profile = result["profiles"][0]

        self.assertGreaterEqual(profile["overall_audited"]["tp"], 3)
        self.assertEqual(0, profile["overall_audited"]["fp"])
        self.assertTrue(profile["unlabeled_emissions"])
        self.assertEqual([], profile["case_expectation_failures"])
        self.assertIn("consistency.numeric_mismatch", profile["by_finding_id"])
        self.assertIn("cpa_significant_count_mismatch", profile["by_label"])

    def test_eval_strict_mode_counts_unlisted_deterministic_findings_as_fp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        manifest = Path(tmp.name) / "manifest.json"
        manifest.write_text(
            json.dumps(
                {
                    "strict_unlisted_findings": True,
                    "cases": [
                        {
                            "id": "strict_numeric",
                            "project": str(FIXTURES / "numeric_mismatch"),
                            "expected": {"findings_present": []},
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )

        result = evaluate_manifest(manifest)
        profile = result["profiles"][0]

        self.assertGreater(profile["overall_audited"]["fp"], 0)
        self.assertTrue(any(item["label"] == "unlabeled" for item in profile["unlabeled_emissions"]))

    def test_llm_semantic_matching_ignores_content_hashed_ids(self) -> None:
        finding = Finding(
            id="llm_judge.finding_abc123def456",
            agent="llm_judge",
            severity=Severity.MEDIUM,
            confidence=0.82,
            title="Overstrong biological claim",
            evidence="female-typical profile Analysis: This overstates the result.",
            recommendation="Add a caveat.",
            locations=[Location(path=str(FIXTURES / "clean_pass" / "answer.txt"))],
            tags=["llm", "semantic_review", "interpretation"],
        )

        result = _score_llm_expectations(
            "llm_case",
            [finding],
            {
                "semantic_findings_present": [
                    {
                        "label": "overstrong_biological_claim",
                        "artifact": "answer",
                        "severity_at_least": "low",
                        "tags_any": ["interpretation"],
                        "evidence_regex": "female-typical",
                    }
                ]
            },
        )

        self.assertEqual(1, result["counter"].tp)
        self.assertEqual(0, result["counter"].fn)

    def test_triage_exit_codes_are_opt_in(self) -> None:
        sample_project = Path(__file__).resolve().parents[1] / "project"
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        output = Path(tmp.name) / "report.json"

        self.assertEqual(0, main(["review", str(sample_project), "--output", str(output)]))
        self.assertEqual(3, main(["review", str(sample_project), "--output", str(output), "--triage-exit-code"]))
        self.assertEqual(
            2,
            main(["review", str(FIXTURES / "numeric_mismatch"), "--output", str(output), "--triage-exit-code"]),
        )

    def test_verifier_refutes_ht_platform_token(self) -> None:
        report = QualityAgent(enable_verifier=True).review(FIXTURES / "ht_false_positive_guard")

        self.assertTrue(report.verification.refuted_findings)
        self.assertTrue(
            any(refuted.verifier_rule_id == "protein_symbol_platform_token" for refuted in report.verification.refuted_findings)
        )
        self.assertFalse(
            any(
                finding.id == "consistency.unsupported_protein_symbols" and "HT" in finding.evidence
                for finding in report.all_findings()
            )
        )

    def test_notebook_analyzer_does_not_flag_variable_savefig_output_as_missing_input(self) -> None:
        report = QualityAgent().review(FIXTURES / "savefig_false_positive_guard")

        self.assertFalse(any(finding.id == "notebook.missing_referenced_files" for finding in report.all_findings()))

    def test_generated_output_detector_handles_variable_savefig_paths(self) -> None:
        source = "fig_path = 'question_1_top_proteins.png'\nplt.savefig(fig_path, dpi=300)\n"

        self.assertTrue(is_generated_output_reference("question_1_top_proteins.png", source))

    def test_verifier_refutes_legacy_variable_savefig_missing_reference_finding(self) -> None:
        bundle = discover_inputs(FIXTURES / "savefig_false_positive_guard")
        notebook = load_notebook(bundle.notebook_path)
        legacy_finding = Finding(
            id="notebook.missing_referenced_files",
            agent="notebook",
            severity=Severity.MEDIUM,
            confidence=0.8,
            title="Notebook references files that were not found",
            evidence="Missing references: question_1_top_proteins.png",
            recommendation="Keep notebook paths relative.",
            locations=[Location(path=str(bundle.notebook_path))],
            tags=["notebook", "reproducibility"],
        )
        verification = verify_findings(
            bundle=bundle,
            notebook=notebook,
            agent_reports=[AgentReport(agent="notebook", score=100, findings=[legacy_finding])],
        )

        self.assertTrue(
            any(refuted.verifier_rule_id == "generated_savefig_output" for refuted in verification.refuted_findings)
        )


if __name__ == "__main__":
    unittest.main()
