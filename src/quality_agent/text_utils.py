from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable, List


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def normalize_unicode_punctuation(text: str) -> str:
    return (
        text.replace("\u2010", "-")
        .replace("\u2011", "-")
        .replace("\u2012", "-")
        .replace("\u2013", "-")
        .replace("\u2014", "-")
        .replace("\u00a0", " ")
    )


def lower_words(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z][a-zA-Z0-9_-]*", text.lower())


def contains_any(text: str, needles: Iterable[str]) -> bool:
    lowered = text.lower()
    return any(needle.lower() in lowered for needle in needles)


def sentence_split(text: str) -> List[str]:
    cleaned = normalize_space(text)
    if not cleaned:
        return []
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+", cleaned) if part.strip()]


def extract_uppercase_tokens(text: str) -> List[str]:
    tokens = re.findall(r"\b[A-Z][A-Z0-9-]{1,11}\b", text)
    excluded = {"GAHT", "CPA", "SPIRO", "FDR", "BH", "NPX", "AI", "RNA", "DNA"}
    unique = []
    seen = set()
    for token in tokens:
        if token in excluded:
            continue
        if token not in seen:
            unique.append(token)
            seen.add(token)
    return unique
