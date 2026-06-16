from __future__ import annotations

import re
from typing import List, Set


def is_generated_output_reference(ref: str, source_text: str) -> bool:
    arguments = _reference_arguments(ref, source_text)
    return (
        _is_savefig_output(arguments, source_text)
        or _is_tabular_output(arguments, source_text)
        or _is_open_for_write_output(arguments, source_text)
    )


def _reference_arguments(ref: str, source_text: str) -> Set[str]:
    escaped = re.escape(ref)
    arguments = {rf"(?:(?:r|u|f|fr|rf)?['\"][^'\"]*{escaped}['\"])"}
    for name in _assigned_names_for_ref(ref, source_text):
        arguments.add(rf"{re.escape(name)}\b")
    return arguments


def _assigned_names_for_ref(ref: str, source_text: str) -> List[str]:
    escaped = re.escape(ref)
    names: List[str] = []
    patterns = [
        rf"(?m)^\s*([A-Za-z_]\w*)\s*=\s*(?:r|u|f|fr|rf)?['\"][^'\"]*{escaped}['\"]",
        rf"(?m)^\s*([A-Za-z_]\w*)\s*=\s*(?:os\.path\.join|Path)\s*\([^)]*['\"][^'\"]*{escaped}['\"][^)]*\)",
    ]
    for pattern in patterns:
        for match in re.finditer(pattern, source_text):
            name = match.group(1)
            if name not in names:
                names.append(name)
    return names


def _is_savefig_output(arguments: Set[str], source_text: str) -> bool:
    return _called_with_any_argument(r"(?:[A-Za-z_]\w*\.)?savefig", arguments, source_text)


def _is_tabular_output(arguments: Set[str], source_text: str) -> bool:
    return any(
        _called_with_any_argument(method, arguments, source_text)
        for method in [r"(?:[A-Za-z_]\w*\.)?to_csv", r"(?:[A-Za-z_]\w*\.)?to_excel", r"(?:[A-Za-z_]\w*\.)?to_json"]
    )


def _is_open_for_write_output(arguments: Set[str], source_text: str) -> bool:
    for argument in arguments:
        pattern = rf"\bopen\s*\(\s*{argument}\s*,\s*['\"][^'\"]*[wax+][^'\"]*['\"]"
        if re.search(pattern, source_text):
            return True
    return False


def _called_with_any_argument(function_pattern: str, arguments: Set[str], source_text: str) -> bool:
    for argument in arguments:
        pattern = rf"\b{function_pattern}\s*\(\s*{argument}(?:\s*,|\s*\))"
        if re.search(pattern, source_text):
            return True
    return False
