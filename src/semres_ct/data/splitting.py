from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Iterable
from collections import defaultdict
from pathlib import Path
from typing import Any

from semres_ct.data.schema import DIRECTIONS, TranslationExample


def assign_problem_splits(
    problem_ids: Iterable[str],
    seed: int = 2026,
    train_fraction: float = 0.8,
    validation_fraction: float = 0.1,
) -> dict[str, str]:
    """Assign each canonical problem to exactly one split."""
    ids = sorted(set(problem_ids))
    if not ids:
        raise ValueError("At least one problem ID is required")
    if train_fraction <= 0 or validation_fraction < 0 or train_fraction + validation_fraction >= 1:
        raise ValueError("Split fractions must leave a positive test partition")
    random.Random(seed).shuffle(ids)
    n = len(ids)
    train_end = round(n * train_fraction)
    validation_end = train_end + round(n * validation_fraction)
    return {
        problem_id: (
            "train"
            if index < train_end
            else "validation"
            if index < validation_end
            else "test"
        )
        for index, problem_id in enumerate(ids)
    }


def assign_content_disjoint_splits(
    records: Iterable[dict[str, Any]],
    seed: int = 2026,
    train_fraction: float = 0.8,
    validation_fraction: float = 0.1,
) -> tuple[dict[str, str], list[list[str]]]:
    """Keep canonical IDs and exact duplicate implementations in one split."""
    rows = list(records)
    ids = sorted({str(row["problem_id"]) for row in rows})
    if not ids:
        raise ValueError("At least one problem record is required")
    parent = {problem_id: problem_id for problem_id in ids}

    def find(value: str) -> str:
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    def union(left: str, right: str) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[max(left_root, right_root)] = min(left_root, right_root)

    content_owner: dict[tuple[str, str], str] = {}
    for row in rows:
        problem_id = str(row["problem_id"])
        for language, programs in row["solutions"].items():
            for program in programs:
                normalized = " ".join(str(program).split())
                digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
                key = (str(language), digest)
                owner = content_owner.setdefault(key, problem_id)
                union(problem_id, owner)

    components: dict[str, list[str]] = defaultdict(list)
    for problem_id in ids:
        components[find(problem_id)].append(problem_id)
    groups = [sorted(group) for group in components.values()]
    groups.sort(key=lambda group: (len(group), group))
    random.Random(seed).shuffle(groups)
    targets = {
        "train": len(ids) * train_fraction,
        "validation": len(ids) * validation_fraction,
        "test": len(ids) * (1 - train_fraction - validation_fraction),
    }
    counts = {split: 0 for split in targets}
    assignments: dict[str, str] = {}
    for group in groups:
        split = max(
            targets,
            key=lambda name: (
                targets[name] - counts[name],
                {"train": 2, "validation": 1, "test": 0}[name],
            ),
        )
        for problem_id in group:
            assignments[problem_id] = split
        counts[split] += len(group)
    duplicate_groups = [group for group in groups if len(group) > 1]
    return assignments, duplicate_groups


def split_hash(assignments: dict[str, str]) -> str:
    canonical = json.dumps(assignments, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(canonical).hexdigest()


def create_directed_examples(
    records: Iterable[dict[str, Any]],
    assignments: dict[str, str],
    dataset: str = "xlcost",
    directions: Iterable[str] = DIRECTIONS,
) -> list[TranslationExample]:
    """Generate pairs only after problem-level split assignment."""
    examples: list[TranslationExample] = []
    for record in records:
        problem_id = str(record["problem_id"])
        if problem_id not in assignments:
            raise ValueError(f"Missing split assignment for {problem_id}")
        solutions = record["solutions"]
        for direction in directions:
            source_language, target_language = direction.split("_to_")
            source = solutions.get(source_language, [])
            target = solutions.get(target_language, [])
            if not source or not target:
                continue
            examples.append(
                TranslationExample(
                    example_id=f"{problem_id}:{direction}:0",
                    problem_id=problem_id,
                    dataset=dataset,
                    split=assignments[problem_id],
                    source_language=source_language,
                    target_language=target_language,
                    translation_direction=direction,
                    source_code=source[0],
                    target_code=target[0],
                )
            )
    return examples


def assert_problem_disjoint(examples: Iterable[TranslationExample | dict[str, Any]]) -> None:
    observed: dict[str, str] = {}
    for example in examples:
        item = example.to_dict() if isinstance(example, TranslationExample) else example
        prior = observed.setdefault(str(item["problem_id"]), str(item["split"]))
        if prior != item["split"]:
            raise ValueError(
                f"Problem leakage: {item['problem_id']} occurs in {prior} and {item['split']}"
            )


def assert_content_disjoint(examples: Iterable[TranslationExample | dict[str, Any]]) -> None:
    observed: dict[tuple[str, str], str] = {}
    for example in examples:
        item = example.to_dict() if isinstance(example, TranslationExample) else example
        normalized = " ".join(str(item["source_code"]).split())
        digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        key = (str(item["source_language"]), digest)
        prior = observed.setdefault(key, str(item["split"]))
        if prior != item["split"]:
            raise ValueError(
                f"Content leakage: identical {item['source_language']} program occurs "
                f"in {prior} and {item['split']}"
            )


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")
