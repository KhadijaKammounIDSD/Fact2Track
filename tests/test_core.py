from modules.evaluator import evaluate_lyrics
from modules.fact_extractor import extract_facts
from modules.input_handler import InputValidationError, validate_input
from modules.text_preprocessor import split_sentences


def test_sentence_ids_and_fact_traceability():
    sentences = split_sentences("Mars is a planet. It has two moons.")
    facts = extract_facts("Mars is a planet. It has two moons.")
    assert [item.sentence_id for item in sentences] == ["S1", "S2"]
    assert facts[1].source_sentence_ids == ["S2"]


def test_evaluator_handles_missing_facts_and_claims():
    facts = extract_facts("Water freezes at zero degrees. Water is essential for life.")
    result = evaluate_lyrics(facts, "Water freezes at zero degrees.", "Water freezes at zero degrees. Water is essential for life.")
    assert result.fact_coverage == 0.5
    assert result.unsupported_claim_rate == 0


def test_input_validation_rejects_empty_text():
    try:
        validate_input("   ")
    except InputValidationError:
        pass
    else:
        raise AssertionError("empty input should be rejected")
