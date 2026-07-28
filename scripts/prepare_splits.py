from __future__ import annotations

import argparse
import json
from pathlib import Path

from semres_ct.data.splitting import (
    assert_content_disjoint,
    assert_problem_disjoint,
    assign_content_disjoint_splits,
    create_directed_examples,
    split_hash,
    write_jsonl,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create leakage-safe multilingual directed pairs.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/processed/multilingual.jsonl"))
    parser.add_argument("--manifest", type=Path, default=Path("data/splits/problem_splits.json"))
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    records = [
        json.loads(line)
        for line in args.input.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assignments, duplicate_groups = assign_content_disjoint_splits(records, seed=args.seed)
    examples = create_directed_examples(records, assignments)
    assert_problem_disjoint(examples)
    assert_content_disjoint(examples)
    digest = split_hash(assignments)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(
        json.dumps(
            {
                "seed": args.seed,
                "strategy": "problem_and_exact_content_disjoint",
                "sha256": digest,
                "duplicate_problem_groups": duplicate_groups,
                "assignments": assignments,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    write_jsonl(args.output, (example.to_dict() for example in examples))
    print(f"Wrote {len(examples)} examples; split hash: {digest}")


if __name__ == "__main__":
    main()
