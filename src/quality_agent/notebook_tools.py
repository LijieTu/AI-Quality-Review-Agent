from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


@dataclass(frozen=True)
class NotebookCell:
    index: int
    cell_type: str
    source: str
    execution_count: Optional[int] = None
    output_text: str = ""
    output_types: List[str] = field(default_factory=list)
    error_names: List[str] = field(default_factory=list)

    @property
    def is_empty_code(self) -> bool:
        return self.cell_type == "code" and not self.source.strip()


@dataclass(frozen=True)
class NotebookSummary:
    path: Path
    nbformat: Optional[int]
    kernel_name: Optional[str]
    cells: List[NotebookCell]

    @property
    def source_text(self) -> str:
        return "\n".join(cell.source for cell in self.cells)

    @property
    def output_text(self) -> str:
        return "\n".join(cell.output_text for cell in self.cells if cell.output_text)

    @property
    def all_text(self) -> str:
        return self.source_text + "\n" + self.output_text

    @property
    def code_cells(self) -> List[NotebookCell]:
        return [cell for cell in self.cells if cell.cell_type == "code"]

    @property
    def nonempty_code_cells(self) -> List[NotebookCell]:
        return [cell for cell in self.code_cells if not cell.is_empty_code]


def load_notebook(path: Path) -> NotebookSummary:
    data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    metadata = data.get("metadata", {})
    kernel = metadata.get("kernelspec", {}).get("name")
    cells: List[NotebookCell] = []
    for index, raw_cell in enumerate(data.get("cells", [])):
        outputs = raw_cell.get("outputs", []) if raw_cell.get("cell_type") == "code" else []
        output_texts: List[str] = []
        output_types: List[str] = []
        error_names: List[str] = []
        for output in outputs:
            output_type = str(output.get("output_type", "unknown"))
            output_types.append(output_type)
            if "text" in output:
                output_texts.append(_join_maybe_list(output["text"]))
            data_block: Dict[str, object] = output.get("data", {}) or {}
            text_plain = data_block.get("text/plain")
            if text_plain:
                output_texts.append(_join_maybe_list(text_plain))
            if any(key.startswith("image/") for key in data_block):
                output_texts.append("[image output]")
            if output_type == "error":
                error_name = str(output.get("ename", "Error"))
                error_names.append(error_name)
                output_texts.append(error_name + ": " + str(output.get("evalue", "")))
                traceback = output.get("traceback", [])
                if traceback:
                    output_texts.append(_join_maybe_list(traceback))

        cells.append(
            NotebookCell(
                index=index,
                cell_type=str(raw_cell.get("cell_type", "unknown")),
                source=_join_maybe_list(raw_cell.get("source", "")),
                execution_count=raw_cell.get("execution_count"),
                output_text="\n".join(text for text in output_texts if text),
                output_types=output_types,
                error_names=error_names,
            )
        )
    return NotebookSummary(
        path=path,
        nbformat=data.get("nbformat"),
        kernel_name=kernel,
        cells=cells,
    )


def _join_maybe_list(value: object) -> str:
    if isinstance(value, list):
        return "".join(str(part) for part in value)
    return str(value)

