from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from quality_agent.text_utils import read_text


@dataclass(frozen=True)
class InputBundle:
    project_path: Path
    answer_path: Optional[Path]
    rubric_path: Optional[Path]
    question_path: Optional[Path]
    notebook_path: Optional[Path]
    supporting_files: List[Path] = field(default_factory=list)
    answer_text: str = ""
    rubric_text: str = ""
    question_text: str = ""

    def summary(self) -> Dict[str, object]:
        return {
            "answer_path": str(self.answer_path) if self.answer_path else None,
            "rubric_path": str(self.rubric_path) if self.rubric_path else None,
            "question_path": str(self.question_path) if self.question_path else None,
            "notebook_path": str(self.notebook_path) if self.notebook_path else None,
            "supporting_file_count": len(self.supporting_files),
            "supporting_files": [str(path) for path in self.supporting_files[:25]],
            "answer_chars": len(self.answer_text),
            "rubric_chars": len(self.rubric_text),
            "question_chars": len(self.question_text),
        }


def discover_inputs(
    project_path: Path,
    answer: Optional[Path] = None,
    rubric: Optional[Path] = None,
    question: Optional[Path] = None,
    notebook: Optional[Path] = None,
) -> InputBundle:
    project_path = project_path.expanduser().resolve()

    answer_path = _resolve_candidate(project_path, answer, ["answer.txt", "answers.txt"])
    rubric_path = _resolve_candidate(project_path, rubric, ["rubric.txt"])
    question_path = _resolve_candidate(project_path, question, ["question.txt", "prompt.txt"])
    notebook_path = _resolve_notebook(project_path, notebook)
    supporting = _supporting_files(project_path)

    return InputBundle(
        project_path=project_path,
        answer_path=answer_path,
        rubric_path=rubric_path,
        question_path=question_path,
        notebook_path=notebook_path,
        supporting_files=supporting,
        answer_text=read_text(answer_path) if answer_path and answer_path.exists() else "",
        rubric_text=read_text(rubric_path) if rubric_path and rubric_path.exists() else "",
        question_text=read_text(question_path) if question_path and question_path.exists() else "",
    )


def _resolve_candidate(project_path: Path, explicit: Optional[Path], names: List[str]) -> Optional[Path]:
    if explicit:
        path = explicit.expanduser()
        if not path.is_absolute():
            path = project_path / path
        return path.resolve()
    for name in names:
        candidate = project_path / name
        if candidate.exists():
            return candidate.resolve()
    for candidate in project_path.rglob("*"):
        if candidate.name.lower() in names and candidate.is_file():
            return candidate.resolve()
    return None


def _resolve_notebook(project_path: Path, explicit: Optional[Path]) -> Optional[Path]:
    if explicit:
        path = explicit.expanduser()
        if not path.is_absolute():
            path = project_path / path
        return path.resolve()

    preferred = [project_path / "analysis.ipynb", project_path / "ground_truth.ipynb"]
    for candidate in preferred:
        if candidate.exists():
            return candidate.resolve()

    notebooks = [
        path
        for path in project_path.rglob("*.ipynb")
        if ".ipynb_checkpoints" not in path.parts
    ]
    if not notebooks:
        return None
    notebooks.sort(key=lambda path: (0 if path.name == "analysis.ipynb" else 1, len(path.parts), path.name))
    return notebooks[0].resolve()


def _supporting_files(project_path: Path) -> List[Path]:
    suffixes = {".csv", ".tsv", ".parquet", ".xlsx", ".xls", ".json", ".png", ".jpg", ".jpeg", ".pdf"}
    files = [
        path.resolve()
        for path in project_path.rglob("*")
        if path.is_file() and path.suffix.lower() in suffixes
    ]
    return sorted(files, key=lambda path: str(path))

