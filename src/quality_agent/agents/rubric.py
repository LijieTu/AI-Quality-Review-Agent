from __future__ import annotations

import re
from typing import Optional

from quality_agent.agents.base import ReviewAgent
from quality_agent.loaders import InputBundle
from quality_agent.models import AgentReport, Severity
from quality_agent.notebook_tools import NotebookSummary
from quality_agent.text_utils import contains_any


class RubricReviewerAgent(ReviewAgent):
    name = "rubric"

    def review(
        self,
        bundle: InputBundle,
        notebook: Optional[NotebookSummary],
        notebook_error: Optional[str] = None,
    ) -> AgentReport:
        findings = []
        rubric = bundle.rubric_text
        if not rubric:
            return self.report(findings, available=False)

        total_points = _extract_total_points(rubric)
        if total_points is None:
            findings.append(
                self.finding(
                    "missing_total",
                    Severity.MEDIUM,
                    0.8,
                    "Rubric lacks an explicit total score",
                    "The reviewer could not find a 'Total points' or equivalent score total.",
                    "State the total point value and keep category weights auditable.",
                    bundle.rubric_path,
                    tags=["rubric", "scoring"],
                )
            )
        elif total_points != 100:
            findings.append(
                self.finding(
                    "nonstandard_total",
                    Severity.LOW,
                    0.72,
                    "Rubric total is not 100",
                    f"The rubric total appears to be {total_points}.",
                    "If this is intentional, document the scoring scale; otherwise normalize to 100 points.",
                    bundle.rubric_path,
                    tags=["rubric", "scoring"],
                )
            )

        missing_dimensions = []
        dimensions = {
            "data handling": ["data", "preprocess", "load", "metadata", "sample"],
            "statistical method": ["statistical", "paired", "test", "model", "p-value"],
            "multiple testing": ["adjusted", "multiple", "fdr", "benjamini"],
            "result identification": ["significant", "direction", "increase", "decrease"],
            "comparison or consistency": ["unique", "shared", "overlap", "consistency", "compare"],
            "visual/reporting": ["visual", "figure", "plot", "table", "report"],
            "interpretation": ["interpretation", "biological", "mechanism", "implication"],
        }
        for label, terms in dimensions.items():
            if not contains_any(rubric, terms):
                missing_dimensions.append(label)
        if missing_dimensions:
            findings.append(
                self.finding(
                    "missing_dimensions",
                    Severity.MEDIUM,
                    0.78,
                    "Rubric misses important review dimensions",
                    "Missing or weakly represented dimensions: " + ", ".join(missing_dimensions) + ".",
                    "Add explicit grading criteria for the missing dimensions.",
                    bundle.rubric_path,
                    tags=["rubric", "coverage"],
                )
            )

        if not contains_any(rubric, ["full credit", "partial credit", "no credit"]):
            findings.append(
                self.finding(
                    "no_credit_bands",
                    Severity.LOW,
                    0.78,
                    "Rubric lacks credit-band guidance",
                    "The rubric does not clearly define full, partial, and no-credit cases.",
                    "Add concrete examples of full, partial, and no-credit performance for each major criterion.",
                    bundle.rubric_path,
                    tags=["rubric", "scoring"],
                )
            )

        if contains_any(bundle.question_text + rubric, ["adjusted p", "adj p", "fdr"]) and not re.search(
            r"(adj(?:usted)?\s*)?p(?:-?value)?\s*[<=>]\s*0?\.\d+", rubric, re.I
        ):
            findings.append(
                self.finding(
                    "missing_threshold",
                    Severity.LOW,
                    0.72,
                    "Rubric does not state a statistical threshold",
                    "Adjusted p-values are mentioned, but no explicit threshold was detected.",
                    "State the significance threshold, such as adjusted p-value < 0.05.",
                    bundle.rubric_path,
                    tags=["rubric", "statistics"],
                )
            )

        return self.report(
            findings,
            available=True,
            total_points=total_points,
            section_count=len(re.findall(r"^\d+\.\s+", rubric, flags=re.M)),
            full_partial_no_credit=contains_any(rubric, ["full credit"]) and contains_any(rubric, ["partial credit", "no credit"]),
        )


def _extract_total_points(text: str) -> Optional[int]:
    match = re.search(r"total\s+points?\s*[:=]\s*(\d+)", text, re.I)
    if match:
        return int(match.group(1))
    match = re.search(r"final\s+score\s*[:=]?\s*/\s*(\d+)", text, re.I)
    if match:
        return int(match.group(1))
    return None

