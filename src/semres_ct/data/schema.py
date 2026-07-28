from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

LANGUAGES = ("java", "python", "cpp")
DIRECTIONS = tuple(f"{source}_to_{target}" for source in LANGUAGES for target in LANGUAGES if source != target)


@dataclass
class TranslationExample:
    example_id: str
    problem_id: str
    dataset: str
    split: str
    source_language: str
    target_language: str
    translation_direction: str
    source_code: str
    target_code: str
    statement_spans: list[list[int]] = field(default_factory=list)
    token_to_statement: list[int] = field(default_factory=list)
    cfg_nodes: list[dict[str, Any]] = field(default_factory=list)
    cfg_edges: list[dict[str, Any]] = field(default_factory=list)
    dfg_nodes: list[dict[str, Any]] = field(default_factory=list)
    dfg_edges: list[dict[str, Any]] = field(default_factory=list)
    parser_success: bool = False
    cfg_success: bool = False
    dfg_success: bool = False
    extraction_errors: list[str] = field(default_factory=list)
    complexity_features: dict[str, float] = field(default_factory=dict)
    preprocessing_version: str = "0.1.0"

    def __post_init__(self) -> None:
        expected = f"{self.source_language}_to_{self.target_language}"
        if self.source_language not in LANGUAGES or self.target_language not in LANGUAGES:
            raise ValueError("Unsupported language")
        if self.source_language == self.target_language or self.translation_direction != expected:
            raise ValueError("Invalid translation direction")
        if self.split not in {"train", "validation", "test"}:
            raise ValueError("Invalid split")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

