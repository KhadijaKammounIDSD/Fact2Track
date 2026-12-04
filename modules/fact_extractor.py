"""Fact extraction, schema validation, and a dependency-free fallback."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import re
from typing import Any

from .llm_provider import LLMProvider, ProviderError
from .text_preprocessor import SourceSentence, split_sentences


@dataclass(frozen=True)
class Fact:
    fact_id: str
    fact: str
    source_sentence_ids: list[str]


def _validate_records(value: Any, sentences: list[SourceSentence]) -> list[Fact]:
    valid_ids = {sentence.sentence_id for sentence in sentences}
    if not isinstance(value, list):
        raise ValueError("Fact response must be a JSON list.")
    facts = []
    for item in value:
        if not isinstance(item, dict) or not isinstance(item.get("fact"), str):
            raise ValueError("Each fact must contain a text field named 'fact'.")
        source_ids = item.get("source_sentence_ids")
        if not isinstance(source_ids, list) or not source_ids:
            raise ValueError("Each fact must cite source sentence IDs.")
        if any(source_id not in valid_ids for source_id in source_ids):
            raise ValueError("A fact cited a sentence ID that does not exist.")
        facts.append(
            Fact(str(item.get("fact_id", f"F{len(facts) + 1}")), item["fact"].strip(), source_ids)
        )
    if not facts:
        raise ValueError("At least one fact is required.")
    return facts


def _extract_json(text: str) -> Any:
    candidate = text.strip()
    if candidate.startswith("```"):
        candidate = re.sub(r"^```(?:json)?\s*|\s*```$", "", candidate, flags=re.I)
    return json.loads(candidate)


def heuristic_facts(sentences: list[SourceSentence], max_facts: int = 8) -> list[Fact]:
    """Use source sentences as traceable facts when no model is configured."""
    return [Fact(f"F{index}", sentence.text, [sentence.sentence_id])
            for index, sentence in enumerate(sentences[:max_facts], 1)]


def extract_facts(
    source_text: str,
    provider: LLMProvider | None = None,
    max_facts: int = 8,
) -> list[Fact]:
    sentences = split_sentences(source_text)
    if not sentences:
        return []
    if provider is None:
        return heuristic_facts(sentences, max_facts)
    source = "\n".join(f"{item.sentence_id}: {item.text}" for item in sentences)
    prompt = (
        "Extract at most {max_facts} atomic, checkable facts from this source. "
        "Return JSON only as [{{\"fact_id\": \"F1\", \"fact\": \"...\", "
        "\"source_sentence_ids\": [\"S1\"]}}]. Do not add outside knowledge.\n\n{source}"
    ).format(max_facts=max_facts, source=source)
    try:
        records = _validate_records(_extract_json(provider.complete(prompt)), sentences)
        return records[:max_facts]
    except (ProviderError, ValueError, json.JSONDecodeError):
        return heuristic_facts(sentences, max_facts)


def facts_to_dicts(facts: list[Fact]) -> list[dict[str, Any]]:
    return [asdict(fact) for fact in facts]
