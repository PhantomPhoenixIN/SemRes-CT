from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from semres_ct.data.splitting import assert_content_disjoint, assert_problem_disjoint
from semres_ct.graphs.validation import validate_graph
from semres_ct.utils.manifest import file_sha256


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument(
        "--report", type=Path, default=Path("data/metadata/dataset_validation.json")
    )
    args = parser.parse_args()
    rows = [
        json.loads(line)
        for line in args.input.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert_problem_disjoint(rows)
    assert_content_disjoint(rows)
    errors = []
    for row in rows:
        for name in ("cfg", "dfg"):
            errors.extend(
                f"{row['example_id']} {name}: {error}"
                for error in validate_graph(row.get(f"{name}_nodes", []), row.get(f"{name}_edges", []))
            )
    if errors:
        raise SystemExit("\n".join(errors[:50]))
    counts = Counter((row["split"], row["translation_direction"]) for row in rows)
    unique_sources = {}
    for row in rows:
        unique_sources.setdefault((row["problem_id"], row["source_language"]), row)
    language_totals = Counter()
    parser_success = Counter()
    cfg_success = Counter()
    dfg_success = Counter()
    parser_errors = Counter()
    backends = Counter()
    for row in unique_sources.values():
        language = row["source_language"]
        language_totals[language] += 1
        parser_success[language] += bool(row.get("parser_success"))
        cfg_success[language] += bool(row.get("cfg_success"))
        dfg_success[language] += bool(row.get("dfg_success"))
        parser_errors[language] += int(row.get("parser_error_count", 0))
        backends[(language, row.get("extraction_backend", "unknown"))] += 1
    report = {
        "dataset_path": str(args.input),
        "dataset_sha256": file_sha256(args.input),
        "examples": len(rows),
        "unique_problem_language_sources": len(unique_sources),
        "leakage_checks": {
            "problem_disjoint": "passed",
            "exact_content_disjoint": "passed",
        },
        "direction_split_counts": {
            f"{split}:{direction}": count
            for (split, direction), count in sorted(counts.items())
        },
        "structure_coverage": {
            language: {
                "total": language_totals[language],
                "parser_success": parser_success[language],
                "parser_success_rate": parser_success[language] / language_totals[language],
                "cfg_success": cfg_success[language],
                "dfg_success": dfg_success[language],
                "parser_error_nodes": parser_errors[language],
            }
            for language in sorted(language_totals)
        },
        "extraction_backends": {
            f"{language}:{backend}": count
            for (language, backend), count in sorted(backends.items())
        },
        "graph_validation": "passed",
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({f"{split}:{direction}": count for (split, direction), count in counts.items()}, indent=2))
    print(
        "Dataset validation passed: no cross-split problem/content leakage "
        "or invalid graph edges."
    )


if __name__ == "__main__":
    main()
