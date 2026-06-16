from __future__ import annotations

import re
from typing import Optional

from quality_agent.agents.base import ReviewAgent
from quality_agent.loaders import InputBundle
from quality_agent.models import AgentReport, Severity
from quality_agent.notebook_tools import NotebookSummary
from quality_agent.text_utils import contains_any, sentence_split


class ScientificVerifierAgent(ReviewAgent):
    name = "scientific"

    def review(
        self,
        bundle: InputBundle,
        notebook: Optional[NotebookSummary],
        notebook_error: Optional[str] = None,
    ) -> AgentReport:
        findings = []
        answer = bundle.answer_text
        combined = answer + "\n" + (notebook.all_text if notebook else "")
        prompt = bundle.question_text + "\n" + bundle.rubric_text

        if not answer:
            return self.report(findings, available=False)

        if contains_any(prompt, ["differential expression", "significantly altered"]) and not contains_any(
            combined, ["p-value", "p value", "pval", "ttest", "t-test", "wilcoxon", "model"]
        ):
            findings.append(
                self.finding(
                    "no_statistical_evidence",
                    Severity.HIGH,
                    0.84,
                    "No statistical testing evidence detected",
                    "The task asks for differential expression, but neither answer nor notebook text clearly references statistical testing.",
                    "Describe and execute the statistical test used for each feature.",
                    bundle.answer_path,
                    tags=["science", "statistics"],
                )
            )

        if contains_any(answer, ["female-typical", "normalizes", "causal", "causes"]) and not contains_any(
            answer, ["may", "suggest", "consistent with", "limited", "cannot prove"]
        ):
            findings.append(
                self.finding(
                    "overstrong_interpretation",
                    Severity.LOW,
                    0.68,
                    "Interpretation may be stronger than the evidence",
                    "The answer uses broad biological language without clear caveats.",
                    "Keep mechanistic claims proportional to the analysis and acknowledge observational limits.",
                    bundle.answer_path,
                    tags=["science", "interpretation"],
                )
            )

        if re.search(r"\b(?:paper|published|study)\b", answer, flags=re.I) and not re.search(
            r"(doi:|pmid:|https?://|\[[0-9]+\])", answer, flags=re.I
        ):
            findings.append(
                self.finding(
                    "external_reference_not_grounded",
                    Severity.LOW,
                    0.74,
                    "External study comparison needs provenance",
                    "The answer invokes a published paper/study comparison without an explicit source identifier.",
                    "Include citation metadata or move the comparison to a clearly labeled note if it comes from private context.",
                    bundle.answer_path,
                    tags=["science", "grounding"],
                )
            )

        if contains_any(prompt, ["biological interpretation", "mechanism", "implication"]) and not contains_any(
            answer, ["interpret", "biological", "mechanism", "immune", "pathway", "suppression", "signaling"]
        ):
            findings.append(
                self.finding(
                    "thin_interpretation",
                    Severity.MEDIUM,
                    0.76,
                    "Biological interpretation is thin",
                    "The rubric asks for biological meaning, but interpretation terms were not detected.",
                    "Connect statistical results to plausible biological pathways and limitations.",
                    bundle.answer_path,
                    tags=["science", "interpretation"],
                )
            )

        return self.report(
            findings,
            available=True,
            interpretation_sentence_count=sum(
                1
                for sentence in sentence_split(answer)
                if contains_any(sentence, ["suggest", "reflect", "consistent", "effect", "linked", "overall"])
            ),
        )

