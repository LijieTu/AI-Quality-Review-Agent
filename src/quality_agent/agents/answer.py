from __future__ import annotations

import re
from typing import Optional

from quality_agent.agents.base import ReviewAgent
from quality_agent.loaders import InputBundle
from quality_agent.models import AgentReport, Severity
from quality_agent.notebook_tools import NotebookSummary
from quality_agent.text_utils import contains_any, extract_uppercase_tokens, sentence_split


class AnswerQualityAgent(ReviewAgent):
    name = "answer"

    def review(
        self,
        bundle: InputBundle,
        notebook: Optional[NotebookSummary],
        notebook_error: Optional[str] = None,
    ) -> AgentReport:
        findings = []
        answer = bundle.answer_text
        question_and_rubric = bundle.question_text + "\n" + bundle.rubric_text
        if not answer:
            return self.report(findings, available=False)

        sentences = sentence_split(answer)
        structure_metrics = _answer_structure_metrics(answer)

        if contains_any(question_and_rubric, ["cpa", "spiro"]):
            missing = [term for term in ["CPA", "SPIRO"] if term.lower() not in answer.lower()]
            if missing:
                findings.append(
                    self.finding(
                        "missing_regimen",
                        Severity.HIGH,
                        0.9,
                        "Answer omits a requested treatment group",
                        "The answer does not mention: " + ", ".join(missing) + ".",
                        "Address each requested regimen explicitly.",
                        bundle.answer_path,
                        tags=["answer", "coverage"],
                    )
                )

        if contains_any(question_and_rubric, ["baseline", "6-month", "6 months"]) and not contains_any(
            answer, ["baseline", "0 month", "6-month", "6 months", "6 month"]
        ):
            findings.append(
                self.finding(
                    "missing_timepoints",
                    Severity.HIGH,
                    0.86,
                    "Answer does not describe the requested timepoint comparison",
                    "The prompt/rubric asks for baseline versus 6-month comparison, but this is not clear in the answer.",
                    "State the exact comparison used for each group.",
                    bundle.answer_path,
                    tags=["answer", "coverage"],
                )
            )

        if contains_any(question_and_rubric, ["paired"]) and "paired" not in answer.lower():
            findings.append(
                self.finding(
                    "missing_paired_method",
                    Severity.MEDIUM,
                    0.82,
                    "Answer does not state that the analysis was paired",
                    "The rubric expects paired testing, but the answer does not explicitly mention paired analysis.",
                    "Name the paired test or model used and how samples were matched.",
                    bundle.answer_path,
                    tags=["answer", "statistics"],
                )
            )

        if contains_any(question_and_rubric, ["adjusted p", "adj p", "fdr"]) and not contains_any(
            answer, ["adjusted p", "adj p", "fdr", "benjamini"]
        ):
            findings.append(
                self.finding(
                    "missing_adjusted_p",
                    Severity.MEDIUM,
                    0.85,
                    "Answer does not report multiple-testing correction",
                    "The answer lacks a clear adjusted p-value or FDR statement.",
                    "Report the correction method and significance threshold.",
                    bundle.answer_path,
                    tags=["answer", "statistics"],
                )
            )

        if contains_any(question_and_rubric, ["direction", "increase", "decrease"]) and not contains_any(
            answer, ["increase", "increased", "decrease", "decreased", "up", "down", "reduced"]
        ):
            findings.append(
                self.finding(
                    "missing_direction",
                    Severity.MEDIUM,
                    0.82,
                    "Answer does not provide result direction",
                    "The rubric asks for direction of change, but no increase/decrease language was detected.",
                    "State whether significant features increased or decreased.",
                    bundle.answer_path,
                    tags=["answer", "results"],
                )
            )

        if contains_any(question_and_rubric, ["unique", "shared", "overlap"]) and not contains_any(
            answer, ["unique", "shared", "common", "overlap"]
        ):
            findings.append(
                self.finding(
                    "missing_overlap",
                    Severity.HIGH,
                    0.85,
                    "Answer does not compare overlap between groups",
                    "The prompt asks for unique and shared proteins, but overlap language was not detected.",
                    "Quantify proteins unique to each group and shared between groups.",
                    bundle.answer_path,
                    tags=["answer", "comparison"],
                )
            )

        protein_tokens = extract_uppercase_tokens(answer)
        if contains_any(question_and_rubric, ["which plasma proteins", "report proteins"]) and len(protein_tokens) < 10:
            findings.append(
                self.finding(
                    "incomplete_protein_listing",
                    Severity.MEDIUM,
                    0.78,
                    "Answer likely lacks a complete protein-level result list",
                    f"Only {len(protein_tokens)} protein-like symbols were detected in the answer.",
                    "Attach or reference a complete table of significant proteins with direction, p-value, and adjusted p-value.",
                    bundle.answer_path,
                    tags=["answer", "results"],
                )
            )

        expects_structured_results = contains_any(
            question_and_rubric,
            [
                "which plasma proteins",
                "report proteins",
                "key findings",
                "table",
                "list",
                "unique",
                "shared",
                "overlap",
            ],
        )
        if len(sentences) >= 8 and not structure_metrics["has_section_structure"]:
            findings.append(
                self.finding(
                    "unstructured_answer",
                    Severity.LOW,
                    0.72,
                    "Answer is hard to scan",
                    "The answer has substantial prose but no detected headings, bullets, numbered list, or table-like rows.",
                    "Add short sections such as methods, key findings, and interpretation so reviewers can map the answer to the rubric.",
                    bundle.answer_path,
                    tags=["answer", "formatting", "structure"],
                )
            )

        if (
            expects_structured_results
            and len(sentences) >= 8
            and len(protein_tokens) >= 10
            and structure_metrics["bullet_line_count"] < 3
            and structure_metrics["table_row_count"] < 2
        ):
            findings.append(
                self.finding(
                    "result_listing_not_structured",
                    Severity.LOW,
                    0.7,
                    "Protein result listing is not formatted for review",
                    "The answer contains many protein-like symbols but no substantial bullet list or table-like result block.",
                    "Present key proteins in bullets or a compact table with group, direction, adjusted p-value, and whether each protein is shared or unique.",
                    bundle.answer_path,
                    tags=["answer", "formatting", "results"],
                )
            )

        if _mentions_published_study(answer) and not _has_citation(answer):
            findings.append(
                self.finding(
                    "uncited_study_claim",
                    Severity.LOW,
                    0.76,
                    "Published-study comparison is not cited",
                    "The answer compares results with a paper or study but does not include a DOI, PMID, URL, or citation.",
                    "Cite the source or state that the comparison comes from provided materials.",
                    bundle.answer_path,
                    tags=["answer", "grounding"],
                )
            )

        if len(sentences) < 4:
            findings.append(
                self.finding(
                    "too_brief",
                    Severity.MEDIUM,
                    0.74,
                    "Answer is too brief for the rubric",
                    "The answer has very little explanatory text.",
                    "Provide methods, key results, overlap summary, and interpretation.",
                    bundle.answer_path,
                    tags=["answer", "completeness"],
                )
            )

        return self.report(
            findings,
            available=True,
            sentence_count=len(sentences),
            protein_symbol_count=len(protein_tokens),
            numeric_claim_count=len(re.findall(r"\b\d+(?:\.\d+)?\b", answer)),
            paragraph_count=structure_metrics["paragraph_count"],
            heading_count=structure_metrics["heading_count"],
            bullet_line_count=structure_metrics["bullet_line_count"],
            table_row_count=structure_metrics["table_row_count"],
            has_section_structure=structure_metrics["has_section_structure"],
        )


def _mentions_published_study(text: str) -> bool:
    return contains_any(text, ["published", "paper", "reported in the study", "reported in the paper"])


def _has_citation(text: str) -> bool:
    return bool(re.search(r"(doi:|pmid:|https?://|\[[0-9]+\]|\([A-Z][A-Za-z]+ et al\.,? \d{4}\))", text, re.I))


def _answer_structure_metrics(text: str) -> dict:
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    bullet_lines = [
        line
        for line in lines
        if re.match(r"^(?:[-*+]\s+|\d+[.)]\s+|[A-Za-z][.)]\s+)", line)
    ]
    table_rows = [
        line
        for line in lines
        if line.count("|") >= 2 or len(re.split(r"\t+|\s{3,}", line)) >= 3
    ]
    heading_lines = [
        line
        for line in lines
        if _looks_like_heading(line)
    ]
    has_section_structure = bool(heading_lines or bullet_lines or table_rows)
    return {
        "paragraph_count": len(paragraphs),
        "heading_count": len(heading_lines),
        "bullet_line_count": len(bullet_lines),
        "table_row_count": len(table_rows),
        "has_section_structure": has_section_structure,
    }


def _looks_like_heading(line: str) -> bool:
    if re.match(r"^#{1,6}\s+\S", line):
        return True
    if len(line) > 80 or line.endswith("."):
        return False
    if re.match(r"^(?:[-*+]|\d+[.)])\s+", line):
        return False
    words = re.findall(r"[A-Za-z0-9]+", line)
    if not words or len(words) > 8:
        return False
    lowercase_words = {"and", "or", "of", "the", "to", "for", "in", "with", "vs", "versus"}
    content_words = [word for word in words if word.lower() not in lowercase_words]
    if not content_words:
        return False
    capitalized = sum(1 for word in content_words if word[:1].isupper())
    return capitalized >= max(1, len(content_words) - 1)
