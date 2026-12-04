"""Prompts and generation strategies for Fact2Track lyrics."""

from __future__ import annotations

from .fact_extractor import Fact
from .llm_provider import LLMProvider

_LENGTH_GUIDANCE = {
    "short": "one verse and one chorus, about 8 lines",
    "medium": "two verses and one chorus, about 16 lines",
    "long": "three verses and one chorus, about 24 lines",
}


def build_prompt(source_text: str, style: str, target_length: str, facts: list[Fact] | None = None) -> str:
    fact_guidance = ""
    if facts:
        fact_guidance = "\nReference facts to preserve:\n" + "\n".join(
            f"- {fact.fact}" for fact in facts
        )
    return (
        f"Write original {style} lyrics in {_LENGTH_GUIDANCE[target_length]}. "
        "Preserve the source's meaning, avoid unsupported specific claims, and "
        "do not quote or imitate existing songs. Use [Verse] and [Chorus] labels.\n"
        f"Source:\n{source_text}{fact_guidance}"
    )


def generate_lyrics(
    provider: LLMProvider,
    source_text: str,
    style: str,
    target_length: str,
    facts: list[Fact] | None = None,
) -> str:
    prompt = build_prompt(source_text, style, target_length, facts)
    return provider.complete(
        prompt,
        system="You are a careful educational lyric writer. Factual preservation matters more than rhyme.",
    )
