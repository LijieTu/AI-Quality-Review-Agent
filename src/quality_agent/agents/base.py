from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Optional

from quality_agent.loaders import InputBundle
from quality_agent.models import AgentReport, Finding, Location, Severity
from quality_agent.notebook_tools import NotebookSummary
from quality_agent.scoring import score_from_findings


class ReviewAgent(ABC):
    name: str

    @abstractmethod
    def review(
        self,
        bundle: InputBundle,
        notebook: Optional[NotebookSummary],
        notebook_error: Optional[str] = None,
    ) -> AgentReport:
        raise NotImplementedError

    def report(self, findings: List[Finding], **metrics: object) -> AgentReport:
        return AgentReport(agent=self.name, score=score_from_findings(findings), findings=findings, metrics=metrics)

    def finding(
        self,
        finding_id: str,
        severity: Severity,
        confidence: float,
        title: str,
        evidence: str,
        recommendation: str,
        path: Optional[Path] = None,
        cell: Optional[int] = None,
        section: Optional[str] = None,
        tags: Optional[List[str]] = None,
    ) -> Finding:
        locations = []
        if path:
            locations.append(Location(path=str(path), cell=cell, section=section))
        return Finding(
            id=f"{self.name}.{finding_id}",
            agent=self.name,
            severity=severity,
            confidence=confidence,
            title=title,
            evidence=evidence,
            recommendation=recommendation,
            locations=locations,
            tags=tags or [],
        )

