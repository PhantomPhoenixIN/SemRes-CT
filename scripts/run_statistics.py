from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

from semres_ct.statistics.paired import holm_adjust
from semres_ct.statistics.paired import paired_bootstrap_ci


def _load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return value


def paired_result(baseline_metrics: dict[str, Any], proposed_metrics: dict[str, Any]) -> dict[str, Any]:
    baseline = baseline_metrics["per_problem_scores"]
    proposed = proposed_metrics["per_problem_scores"]
    shared = sorted(set(baseline) & set(proposed))
    estimate, low, high = paired_bootstrap_ci(
        [baseline[key] for key in shared], [proposed[key] for key in shared]
    )
    return {
        "paired_difference": estimate,
        "ci_95": [low, high],
        "problems": len(shared),
    }


def write_single_pair(baseline: Path, proposed: Path, output: Path) -> dict[str, Any]:
    result = paired_result(_load_json(baseline), _load_json(proposed))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def _load_matrix_directions(matrix_path: Path) -> list[str]:
    with matrix_path.open(encoding="utf-8") as handle:
        matrix = yaml.safe_load(handle)
    return list(matrix["confirmatory_directions"])


def collect_a0_a7_pairs(
    results_dir: Path,
    directions: list[str],
) -> dict[str, list[tuple[dict[str, Any], dict[str, Any]]]]:
    runs: dict[tuple[str, int, str], dict[str, Any]] = {}
    if not results_dir.exists():
        return {direction: [] for direction in directions}
    for path in sorted(results_dir.glob("*.json")):
        metrics = _load_json(path)
        if not metrics.get("paper_eligible", False):
            continue
        ablation = str(metrics.get("ablation", ""))
        if ablation not in {"A0", "A7"} or "per_problem_scores" not in metrics:
            continue
        direction = str(metrics.get("direction", ""))
        seed = int(metrics.get("seed", -1))
        runs[(direction, seed, ablation)] = metrics
    pairs: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {
        direction: [] for direction in directions
    }
    seeds_by_direction: dict[str, set[int]] = defaultdict(set)
    for direction, seed, _ablation in runs:
        if direction in pairs:
            seeds_by_direction[direction].add(seed)
    for direction in directions:
        for seed in sorted(seeds_by_direction[direction]):
            baseline = runs.get((direction, seed, "A0"))
            proposed = runs.get((direction, seed, "A7"))
            if baseline is not None and proposed is not None:
                pairs[direction].append((baseline, proposed))
    return pairs


def write_a0_a7_statistics(
    matrix_path: Path,
    results_dir: Path,
    output_json: Path,
    output_csv: Path,
) -> dict[str, Any]:
    directions = _load_matrix_directions(matrix_path)
    paired_runs = collect_a0_a7_pairs(results_dir, directions)
    rows = []
    p_values = []
    for direction in directions:
        for baseline, proposed in paired_runs[direction]:
            result = paired_result(baseline, proposed)
            row = {
                "direction": direction,
                "seed": int(baseline["seed"]),
                "paired_difference": result["paired_difference"],
                "ci_95_low": result["ci_95"][0],
                "ci_95_high": result["ci_95"][1],
                "problems": result["problems"],
                "p_value": 0.0 if result["ci_95"][0] > 0 or result["ci_95"][1] < 0 else 1.0,
            }
            rows.append(row)
            p_values.append(row["p_value"])
    adjusted = holm_adjust(p_values) if p_values else []
    for row, adjusted_value in zip(rows, adjusted, strict=True):
        row["holm_p_value"] = adjusted_value
    summary = {
        "status": "complete" if rows else "pending",
        "comparison": "A7_minus_A0",
        "directions": directions,
        "paired_runs": len(rows),
        "rows": rows,
        "missing_directions": [
            direction for direction in directions if not paired_runs[direction]
        ],
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    fieldnames = [
        "direction",
        "seed",
        "paired_difference",
        "ci_95_low",
        "ci_95_high",
        "problems",
        "p_value",
        "holm_p_value",
    ]
    with output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--proposed", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--matrix", type=Path, default=Path("configs/ablations/matrix.yaml"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/raw"))
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("results/statistics/a0_vs_a7_paired.json"),
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("results/statistics/a0_vs_a7_paired.csv"),
    )
    args = parser.parse_args()
    if args.baseline or args.proposed or args.output:
        if not (args.baseline and args.proposed and args.output):
            raise SystemExit("--baseline, --proposed, and --output must be provided together.")
        result = write_single_pair(args.baseline, args.proposed, args.output)
    else:
        result = write_a0_a7_statistics(
            args.matrix,
            args.results_dir,
            args.output_json,
            args.output_csv,
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
