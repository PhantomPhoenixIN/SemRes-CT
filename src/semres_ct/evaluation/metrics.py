from __future__ import annotations

from collections.abc import Sequence


def exact_match(predictions: Sequence[str], references: Sequence[str]) -> float:
    if len(predictions) != len(references) or not predictions:
        raise ValueError("Predictions and references must have equal non-zero length")
    return sum(p.strip() == r.strip() for p, r in zip(predictions, references, strict=True)) / len(
        predictions
    )


def functional_accuracy(outcomes: Sequence[bool]) -> float:
    if not outcomes:
        raise ValueError("At least one execution outcome is required")
    return sum(outcomes) / len(outcomes)

