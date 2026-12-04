"""Transparent lexical estimates for coverage and unsupported claims."""

from __future__ import annotations

from dataclasses import dataclass
import re

from .fact_extractor import Fact

_STOPWORDS = {"the", "a", "an", "and", "or", "of", "to", "in", "is", "are", "was", "were", "this", "that", "it", "for", "on", "with"}


@dataclass(frozen=True)
class EvaluationResult:
    fact_coverage: float | None
    unsupported_claim_rate: float | None
    preserved_fact_ids: list[str]
    missing_fact_ids: list[str]
    unsupported_claims: list[str]
    note: str = "Lexical matching is an estimate, not proof of factual correctness."


def _tokens(text: str) -> set[str]:
    return {token for token in re.findall(r"[a-z0-9]+", text.lower()) if token not in _STOPWORDS}


def _supported(fact: str, lyrics: str, threshold: float = 0.35) -> bool:
    words = _tokens(fact)
    lyric_words = _tokens(lyrics)
    return bool(words) and len(words & lyric_words) / len(words) >= threshold


def evaluate_lyrics(facts: list[Fact], lyrics: str, source_text: str) -> EvaluationResult:
    preserved = [fact.fact_id for fact in facts if _supported(fact.fact, lyrics)]
    missing = [fact.fact_id for fact in facts if fact.fact_id not in preserved]
    lyric_claims = [part.strip() for part in re.split(r"(?<=[.!?])\s+|\n+", lyrics) if part.strip()]
    source_words = _tokens(source_text)
    unsupported = [claim for claim in lyric_claims if _tokens(claim) and not (_tokens(claim) & source_words)]
    return EvaluationResult(
        fact_coverage=len(preserved) / len(facts) if facts else None,
        unsupported_claim_rate=len(unsupported) / len(lyric_claims) if lyric_claims else None,
        preserved_fact_ids=preserved,
        missing_fact_ids=missing,
        unsupported_claims=unsupported,
    )
