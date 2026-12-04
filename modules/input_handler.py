"""Validation and normalization of user pipeline settings."""

from dataclasses import dataclass

SUPPORTED_STYLES = ("pop", "rap", "folk")
SUPPORTED_LENGTHS = ("short", "medium", "long")
MAX_SOURCE_CHARACTERS = 12_000


class InputValidationError(ValueError):
    """Raised when user input cannot be processed safely."""


@dataclass(frozen=True)
class PipelineInput:
    source_text: str
    style: str = "pop"
    target_length: str = "short"
    mode: str = "fact-guided"


def validate_input(
    source_text: str,
    style: str = "pop",
    target_length: str = "short",
    mode: str = "fact-guided",
    max_characters: int = MAX_SOURCE_CHARACTERS,
) -> PipelineInput:
    """Return validated pipeline settings or raise a user-facing error."""
    cleaned = " ".join(source_text.split())
    if not cleaned:
        raise InputValidationError("Please provide source text.")
    if len(cleaned) > max_characters:
        raise InputValidationError(
            f"Source text is too long ({len(cleaned):,} characters); "
            f"the limit is {max_characters:,}."
        )
    if style not in SUPPORTED_STYLES:
        raise InputValidationError(f"Style must be one of: {', '.join(SUPPORTED_STYLES)}.")
    if target_length not in SUPPORTED_LENGTHS:
        raise InputValidationError(
            f"Length must be one of: {', '.join(SUPPORTED_LENGTHS)}."
        )
    if mode not in ("direct", "fact-guided"):
        raise InputValidationError("Mode must be 'direct' or 'fact-guided'.")
    return PipelineInput(cleaned, style, target_length, mode)
