from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input", type=Path, default=Path("data/processed/multilingual_structured.jsonl")
    )
    parser.add_argument("--output", type=Path, default=Path("data/debug/runner_dataset.jsonl"))
    parser.add_argument("--direction", default="java_to_python")
    args = parser.parse_args()
    selected = {}
    with args.input.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["translation_direction"] != args.direction or row["split"] in selected:
                continue
            selected[row["split"]] = row
            if set(selected) == {"train", "validation", "test"}:
                break
    if set(selected) != {"train", "validation", "test"}:
        raise ValueError("Could not select one example from every split")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as handle:
        for split in ("train", "validation", "test"):
            handle.write(json.dumps(selected[split], ensure_ascii=True) + "\n")
    print("DEBUG ONLY - NOT A PAPER RESULT")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()

