from __future__ import annotations

import json
import re
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

PAIR_DIRECTORIES = ("Java-Python", "Java-C++", "C++-Python")
PAIR_LANGUAGES = {
    "Java-Python": ("Java", "Python"),
    "Java-C++": ("Java", "C++"),
    "C++-Python": ("C++", "Python"),
}
UPSTREAM_SPLITS = ("train", "val", "test")
LANGUAGE_NAMES = {"Java": "java", "Python": "python", "C++": "cpp"}
EXTENSIONS = {"Java": "java", "Python": "py", "C++": "cpp"}
ARCHIVE_SHA256 = "2b822d82197c4ca159a383854f8a3d187f24f970e6209e77641e709220bf2f2b"
ARCHIVE_FILE_ID = "1Cp3vFITRaUEJwPoeI_uv0cC6KVyvDc4F"
_SPACE_MARKERS = re.compile(r"(?:â–|▁)")


def detokenize_program(value: str, language: str) -> str:
    value = _SPACE_MARKERS.sub(" ", value.strip())
    if language != "python":
        value = re.sub(r"\s+NEW_LINE\s+", "\n", f" {value} ").strip()
        value = re.sub(r"\b(?:INDENT|DEDENT)\b", "", value)
        return "\n".join(line.strip() for line in value.splitlines()) + "\n"
    tokens = value.split()
    indent = 0
    current: list[str] = []
    lines: list[str] = []

    def flush() -> None:
        if current:
            lines.append("    " * indent + " ".join(current).strip())
            current.clear()

    for token in tokens:
        if token == "NEW_LINE":
            flush()
        elif token == "INDENT":
            indent += 1
        elif token == "DEDENT":
            flush()
            indent = max(0, indent - 1)
        else:
            current.append(token)
    flush()
    return "\n".join(lines) + "\n"


def extract_translation_subset(archive: Path, destination: Path) -> Path:
    root = destination / "XLCoST_data" / "generation" / "pair_data_tok_full"
    if all((root / pair).is_dir() for pair in PAIR_DIRECTORIES):
        return root
    destination.mkdir(parents=True, exist_ok=True)
    prefixes = tuple(
        f"XLCoST_data/generation/pair_data_tok_full/{pair}/" for pair in PAIR_DIRECTORIES
    )
    with zipfile.ZipFile(archive) as handle:
        for member in handle.infolist():
            normalized = member.filename.replace("\\", "/")
            if normalized.startswith(prefixes) and not normalized.startswith("__MACOSX/"):
                handle.extract(member, destination)
    if not all((root / pair).is_dir() for pair in PAIR_DIRECTORIES):
        raise ValueError("Official archive does not contain all required translation pairs")
    return root


def _read_lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8", errors="replace").splitlines()


def _read_ids(path: Path) -> list[str]:
    return [str(json.loads(line)) for line in _read_lines(path) if line.strip()]


def build_three_language_records(root: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    solutions: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    upstream_splits: dict[str, set[str]] = defaultdict(set)
    source_files: list[str] = []
    mismatches: list[dict[str, Any]] = []
    for pair in PAIR_DIRECTORIES:
        pair_root = root / pair
        left, right = PAIR_LANGUAGES[pair]
        for split in UPSTREAM_SPLITS:
            for language in (left, right):
                map_path = pair_root / f"{split}-{language}-map.jsonl"
                code_path = pair_root / (
                    f"{split}-{pair}-tok.{EXTENSIONS[language]}"
                )
                ids = _read_ids(map_path)
                code_rows = _read_lines(code_path)
                source_files.extend([str(map_path), str(code_path)])
                if len(ids) != len(code_rows):
                    mismatches.append(
                        {
                            "map": str(map_path),
                            "code": str(code_path),
                            "ids": len(ids),
                            "programs": len(code_rows),
                        }
                    )
                    continue
                normalized_language = LANGUAGE_NAMES[language]
                for problem_id, tokenized in zip(ids, code_rows, strict=True):
                    code = detokenize_program(tokenized, normalized_language)
                    if code.strip():
                        solutions[problem_id][normalized_language].add(code)
                        upstream_splits[problem_id].add(split)
    if mismatches:
        raise ValueError(f"Map/code row-count mismatch: {mismatches}")
    records = []
    for problem_id in sorted(solutions, key=lambda value: (len(value), value)):
        by_language = solutions[problem_id]
        if not all(by_language.get(language) for language in ("java", "python", "cpp")):
            continue
        records.append(
            {
                "problem_id": problem_id,
                "solutions": {
                    language: sorted(by_language[language])
                    for language in ("java", "python", "cpp")
                },
                "upstream_splits": sorted(upstream_splits[problem_id]),
            }
        )
    provenance = {
        "source": "XLCoST official program-level translation archive",
        "archive_file_id": ARCHIVE_FILE_ID,
        "archive_sha256": ARCHIVE_SHA256,
        "pair_directories": list(PAIR_DIRECTORIES),
        "upstream_split_policy": (
            "Original pair-specific splits retained as metadata only; SemRes-CT "
            "reassigns canonical problem IDs before generating directions."
        ),
        "source_file_count": len(set(source_files)),
        "complete_three_language_problems": len(records),
        "problems_seen": len(solutions),
    }
    return records, provenance
