from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple, Union

from quality_agent.text_utils import normalize_unicode_punctuation


NumberValue = Union[int, float]


NUMBER_WORDS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}


@dataclass(frozen=True)
class NumericClaim:
    name: str
    value: NumberValue
    evidence: str
    source: str = "specific"


def extract_result_counts(text: str) -> List[NumericClaim]:
    normalized = _normalize_number_text(text)
    claims: List[NumericClaim] = []
    seen: Set[Tuple[str, NumberValue]] = set()

    def add(name: str, raw_value: str, evidence: str, source: str = "specific") -> None:
        value = _parse_number(raw_value)
        if value is None:
            return
        key = (name, value)
        if key in seen:
            return
        seen.add(key)
        claims.append(NumericClaim(name=name, value=value, evidence=evidence.strip(), source=source))

    paired = re.search(
        r"a total of\s+(?P<cpa>\d+)\s+proteins[^.]{0,120}?\bCPA\b[^.]{0,120}?and\s+(?P<spiro>\d+)\s+proteins[^.]{0,120}?\bSPIRO\b",
        normalized,
        flags=re.I,
    )
    if paired:
        add("cpa_significant", paired.group("cpa"), paired.group(0))
        add("spiro_significant", paired.group("spiro"), paired.group(0))

    patterns = [
        ("cpa_significant", r"significant proteins\s*\(\s*CPA\s*\)\s*:\s*(?P<n>\d+)"),
        ("spiro_significant", r"significant proteins\s*\(\s*SPIRO\s*\)\s*:\s*(?P<n>\d+)"),
        ("shared_significant", r"shared significant proteins\s*:\s*(?P<n>\d+)"),
        ("cpa_unique", r"unique to CPA\s*:\s*(?P<n>\d+)"),
        ("spiro_unique", r"unique to SPIRO\s*:\s*(?P<n>\d+)"),
        ("cpa_significant", r"(?P<n>\d+)\s+proteins[^.\n]{0,80}?\bCPA group\b"),
        ("spiro_significant", r"(?P<n>\d+)\s+proteins(?:\s+in\s+the)?\s+\bSPIRO group\b"),
        ("shared_significant", r"(?P<n>\d+|[a-z]+(?:-[a-z]+)?)\s+proteins[^.\n]{0,60}?\b(?:common|shared)\b"),
        ("cpa_unique", r"(?P<n>\d+|[a-z]+(?:-[a-z]+)?)\s+proteins[^.\n]{0,40}?\bunique to CPA\b"),
        ("spiro_unique", r"(?P<n>\d+|[a-z]+(?:-[a-z]+)?)\s+(?:proteins\s+)?(?:were\s+)?unique to SPIRO\b"),
    ]
    for name, pattern in patterns:
        for match in re.finditer(pattern, normalized, flags=re.I):
            add(name, match.group("n"), match.group(0))

    specific_values = {claim.value for claim in claims}
    for claim in _extract_generic_numeric_claims(normalized, specific_values):
        key = (claim.name, claim.value)
        if key in seen:
            continue
        seen.add(key)
        claims.append(claim)

    return claims


def index_claims(claims: List[NumericClaim]) -> Dict[str, List[NumericClaim]]:
    indexed: Dict[str, List[NumericClaim]] = {}
    for claim in claims:
        indexed.setdefault(claim.name, []).append(claim)
    return indexed


def is_generic_claim(claim: NumericClaim) -> bool:
    return claim.source == "generic" or claim.name.startswith("generic:")


def is_external_reference_claim(claim: NumericClaim) -> bool:
    return claim.name == "generic:count:reported_scientific_result"


def _normalize_number_text(text: str) -> str:
    return normalize_unicode_punctuation(text)


def _parse_number(raw_value: str) -> Optional[NumberValue]:
    raw_value = raw_value.strip().lower().replace(",", "")
    raw_value = raw_value.rstrip("%")
    if re.fullmatch(r"\d+", raw_value):
        return int(raw_value)
    if re.fullmatch(r"\d+\.\d+", raw_value):
        return float(raw_value)
    if raw_value in NUMBER_WORDS:
        return NUMBER_WORDS[raw_value]
    if "-" in raw_value or " " in raw_value:
        parts = re.split(r"[-\s]+", raw_value)
        values = [NUMBER_WORDS.get(part) for part in parts]
        if all(value is not None for value in values):
            if len(values) == 2 and values[0] and values[0] >= 20 and values[1] and values[1] < 10:
                return int(values[0] + values[1])
            return int(sum(value or 0 for value in values))
    return None


def _extract_generic_numeric_claims(text: str, specific_values: Set[NumberValue]) -> List[NumericClaim]:
    claims: List[NumericClaim] = []
    for sentence in _sentence_split(text):
        if _looks_like_url_or_citation(sentence):
            continue
        for match in re.finditer(r"(?<![A-Za-z0-9])(?P<n>\d[\d,]*(?:\.\d+)?\s*%?)", sentence):
            raw_value = match.group("n").strip()
            value = _parse_number(raw_value)
            if value is None or value in specific_values:
                continue
            name = _generic_claim_name(sentence, raw_value)
            if not name:
                continue
            claims.append(NumericClaim(name=name, value=value, evidence=sentence.strip(), source="generic"))
    return claims


def _sentence_split(text: str) -> List[str]:
    if not text.strip():
        return []
    parts = re.split(r"\n+|(?<=[.!?])\s+", text)
    return [re.sub(r"\s+", " ", part).strip() for part in parts if part.strip()]


def _looks_like_url_or_citation(sentence: str) -> bool:
    return bool(re.search(r"https?://|doi:|pmid:", sentence, flags=re.I))


def _generic_claim_name(sentence: str, raw_value: str) -> Optional[str]:
    lowered = sentence.lower()
    if re.search(rf"\b(question|figure|table|cell)\s+{re.escape(raw_value.strip().rstrip('%'))}\b", lowered):
        return None
    if _is_timepoint_number(lowered, raw_value):
        return None
    if re.search(r"\b(adj(?:usted)?\s*)?p(?:-?value)?\b|\bfdr\b|\bq-value\b", lowered):
        return "generic:threshold:p_value"
    if "%" in raw_value or "percent" in lowered:
        return "generic:percentage:" + _context_terms(lowered)
    if _mentions_features(lowered):
        if _mentions_external_report(lowered):
            return "generic:count:reported_scientific_result"
        if re.search(r"\b(measured|assayed|tested|profiled|contained|dataset|total)\b", lowered):
            return "generic:count:features_measured"
        if re.search(r"\b(significant|altered|changed|differential|hit|hits)\b", lowered):
            return "generic:count:significant_features"
        if re.search(r"\b(shared|common|overlap|overlapping)\b", lowered):
            return "generic:count:shared_features"
        if re.search(r"\b(unique|specific)\b", lowered):
            return "generic:count:unique_features"
        return "generic:count:scientific_features"
    if re.search(r"\b(sample|samples|participant|participants|subject|subjects|replicate|replicates)\b", lowered):
        return "generic:count:samples"
    if _mentions_external_report(lowered) and re.search(r"\b(count|counts|number|numbers|reported)\b", lowered):
        return "generic:count:reported_scientific_result"
    return None


def _mentions_features(sentence: str) -> bool:
    return bool(
        re.search(
            r"\b(protein|proteins|gene|genes|transcript|transcripts|feature|features|marker|markers|biomarker|biomarkers|hit|hits|assay|assays)\b",
            sentence,
        )
    )


def _mentions_external_report(sentence: str) -> bool:
    return bool(re.search(r"\b(paper|published|reported|study|literature|prior)\b", sentence))


def _is_timepoint_number(sentence: str, raw_value: str) -> bool:
    if "." in raw_value or "%" in raw_value:
        return False
    return bool(re.search(rf"\b{re.escape(raw_value.strip())}\s*[- ]?(month|months|year|years|week|weeks|day|days)\b", sentence))


def _context_terms(sentence: str) -> str:
    words = re.findall(r"[a-z][a-z0-9_-]+", sentence)
    stopwords = {
        "the",
        "and",
        "or",
        "of",
        "in",
        "to",
        "a",
        "an",
        "for",
        "with",
        "were",
        "was",
        "are",
        "is",
        "by",
        "at",
        "after",
        "before",
    }
    useful = [word for word in words if word not in stopwords and not word.isdigit()]
    return "_".join(useful[:5]) or "numeric"
