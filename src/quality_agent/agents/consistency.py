from __future__ import annotations

from typing import Optional

from quality_agent.agents.base import ReviewAgent
from quality_agent.claim_extraction import (
    extract_result_counts,
    index_claims,
    is_external_reference_claim,
    is_generic_claim,
)
from quality_agent.loaders import InputBundle
from quality_agent.models import AgentReport, Severity
from quality_agent.notebook_tools import NotebookSummary
from quality_agent.text_utils import extract_uppercase_tokens


class ConsistencyAgent(ReviewAgent):
    name = "consistency"

    def review(
        self,
        bundle: InputBundle,
        notebook: Optional[NotebookSummary],
        notebook_error: Optional[str] = None,
    ) -> AgentReport:
        findings = []
        if not bundle.answer_text or not notebook:
            return self.report(
                findings,
                available=bool(bundle.answer_text and notebook),
                answer_claim_count=0,
                notebook_output_claim_count=0,
            )

        answer_claims = extract_result_counts(bundle.answer_text)
        output_claim_list = extract_result_counts(notebook.output_text)
        all_notebook_claim_list = extract_result_counts(notebook.all_text)
        output_claims = index_claims(output_claim_list)
        all_notebook_claims = index_claims(all_notebook_claim_list)
        external_reference_claim_count = sum(1 for claim in answer_claims if is_external_reference_claim(claim))

        for claim in answer_claims:
            if is_external_reference_claim(claim):
                continue
            output_values_for_name = {candidate.value for candidate in output_claims.get(claim.name, [])}
            all_values_for_name = {candidate.value for candidate in all_notebook_claims.get(claim.name, [])}
            if claim.value in output_values_for_name:
                continue
            if output_values_for_name:
                findings.append(
                    self.finding(
                        "numeric_mismatch",
                        Severity.HIGH,
                        0.9,
                        "Answer numeric claim conflicts with notebook output",
                        f"Answer says {claim.name}={claim.value}; notebook output has {sorted(output_values_for_name)}. Evidence: {claim.evidence}",
                        "Update the answer or rerun the notebook so reported counts match execution output.",
                        bundle.answer_path,
                        tags=["consistency", "numeric"],
                    )
                )
            elif claim.value in all_values_for_name:
                findings.append(
                    self.finding(
                        "claim_only_in_notebook_narrative",
                        Severity.LOW,
                        0.76,
                        "Numeric claim is not backed by execution output",
                        f"Answer claim {claim.name}={claim.value} appears in notebook text/source but not in execution outputs.",
                        "Print or export key summary counts from executed cells so reviewers can verify them.",
                        bundle.answer_path,
                        tags=["consistency", "numeric", "execution-output"],
                    )
                )
            else:
                finding_id = "unsupported_generic_numeric_claim" if is_generic_claim(claim) else "unsupported_numeric_claim"
                findings.append(
                    self.finding(
                        finding_id,
                        Severity.MEDIUM,
                        0.82,
                        "Answer contains numeric claim not found in notebook",
                        f"Could not find support for {claim.name}={claim.value}. Evidence: {claim.evidence}",
                        "Add notebook output or a supporting artifact that substantiates the number.",
                        bundle.answer_path,
                        tags=["consistency", "numeric"],
                    )
                )

        protein_symbols = extract_uppercase_tokens(bundle.answer_text)
        if protein_symbols:
            output_text = notebook.output_text
            all_text = notebook.all_text
            missing_from_output = [symbol for symbol in protein_symbols if symbol not in output_text]
            missing_from_all = [symbol for symbol in protein_symbols if symbol not in all_text]
            if missing_from_all:
                findings.append(
                    self.finding(
                        "unsupported_protein_symbols",
                        Severity.MEDIUM,
                        0.78,
                        "Protein examples are not found in the notebook",
                        "Symbols not found in notebook source or output: " + ", ".join(missing_from_all[:12]) + ".",
                        "Show the result table or cite supporting evidence for named proteins.",
                        bundle.answer_path,
                        tags=["consistency", "protein"],
                    )
                )
            elif missing_from_output:
                findings.append(
                    self.finding(
                        "protein_symbols_not_in_outputs",
                        Severity.LOW,
                        0.74,
                        "Protein examples are not present in execution output",
                        "Named proteins appear in notebook narrative/source but not in printed outputs: "
                        + ", ".join(missing_from_output[:12])
                        + ".",
                        "Print a top-hit table or export the significant-protein table from executed code.",
                        bundle.answer_path,
                        tags=["consistency", "protein", "execution-output"],
                    )
                )

        return self.report(
            findings,
            available=True,
            answer_claim_count=len(answer_claims),
            generic_answer_claim_count=sum(1 for claim in answer_claims if is_generic_claim(claim)),
            external_reference_claim_count=external_reference_claim_count,
            notebook_output_claim_count=sum(len(v) for v in output_claims.values()),
            protein_symbol_count=len(protein_symbols),
        )
