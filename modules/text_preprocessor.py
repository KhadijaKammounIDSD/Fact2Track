"""Conservative source cleanup and sentence segmentation."""

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class SourceSentence:
    sentence_id: str
    text: str


def normalize_text(source_text: str) -> str:
    """Normalize whitespace without removing facts, numbers, or negations."""
    return re.sub(r"\s+", " ", source_text).strip()


def split_sentences(source_text: str) -> list[SourceSentence]:
    """Split common prose punctuation and preserve stable sentence IDs."""
    normalized = normalize_text(source_text)
    if not normalized:
        return []
    pieces = re.split(r"(?<=[.!?])\s+|\n+", normalized)
    sentences = [piece.strip() for piece in pieces if piece.strip()]
    return [SourceSentence(f"S{index}", text) for index, text in enumerate(sentences, 1)]
