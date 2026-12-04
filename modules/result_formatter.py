"""Serializable result assembly for the UI and future exports."""

from dataclasses import asdict
from typing import Any

from .evaluator import EvaluationResult
from .fact_extractor import Fact
from .text_preprocessor import split_sentences


def assemble_result(source_text: str, facts: list[Fact], lyrics: str, evaluation: EvaluationResult) -> dict[str, Any]:
    sentence_map = {sentence.sentence_id: sentence.text for sentence in split_sentences(source_text)}
    return {
        "source_text": source_text,
        "facts": [
            {**asdict(fact), "source_sentences": [sentence_map.get(item, "") for item in fact.source_sentence_ids]}
            for fact in facts
        ],
        "lyrics": lyrics,
        "evaluation": asdict(evaluation),
    }
