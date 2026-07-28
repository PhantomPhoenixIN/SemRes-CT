from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any

import yaml


DIRECTION_LABELS = {
    "java_to_python": r"J$\to$P",
    "python_to_java": r"P$\to$J",
    "java_to_cpp": r"J$\to$C++",
    "cpp_to_java": r"C++$\to$J",
    "python_to_cpp": r"P$\to$C++",
    "cpp_to_python": r"C++$\to$P",
}


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        value = yaml.safe_load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected mapping in {path}")
    return value


def _format(values: list[float]) -> str:
    if not values:
        return "Pending"
    if len(values) == 1:
        return f"{values[0] * 100:.2f}"
    return f"{mean(values) * 100:.2f} $\\pm$ {stdev(values) * 100:.2f}"


def collect_scores(results_dir: Path) -> dict[tuple[str, str], list[float]]:
    scores: dict[tuple[str, str], list[float]] = defaultdict(list)
    if not results_dir.exists():
        return scores
    for path in sorted(results_dir.glob("*.json")):
        metrics = json.loads(path.read_text(encoding="utf-8"))
        if not metrics.get("paper_eligible", False):
            continue
        ablation = metrics.get("ablation")
        direction = metrics.get("direction")
        exact = metrics.get("exact_match")
        if ablation is None or direction is None or exact is None:
            continue
        scores[(str(ablation), str(direction))].append(float(exact))
    return scores


def write_aggregate_csv(
    matrix_path: Path,
    results_dir: Path,
    output_path: Path,
) -> None:
    matrix = _load_yaml(matrix_path)
    scores = collect_scores(results_dir)
    rows = []
    for ablation in matrix["ablations"]:
        for direction in matrix["confirmatory_directions"]:
            values = scores.get((ablation, direction), [])
            rows.append(
                {
                    "model": ablation,
                    "direction": direction,
                    "runs": len(values),
                    "mean": mean(values) if values else "",
                    "std": stdev(values) if len(values) > 1 else "",
                }
            )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["model", "direction", "runs", "mean", "std"])
        writer.writeheader()
        writer.writerows(rows)


def write_main_results_table(
    matrix_path: Path,
    results_dir: Path,
    output_path: Path,
) -> None:
    matrix = _load_yaml(matrix_path)
    directions = list(matrix["confirmatory_directions"])
    scores = collect_scores(results_dir)
    lines = [
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        "Model & " + " & ".join(DIRECTION_LABELS[direction] for direction in directions) + r" & Macro \\",
        r"\midrule",
    ]
    for ablation in matrix["ablations"]:
        cells = [_format(scores.get((ablation, direction), [])) for direction in directions]
        macro_values = [
            value
            for direction in directions
            for value in scores.get((ablation, direction), [])
        ]
        lines.append(f"{ablation} & " + " & ".join(cells + [_format(macro_values)]) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    matrix = Path("configs/ablations/matrix.yaml")
    results_dir = Path("results/raw")
    write_aggregate_csv(matrix, results_dir, Path("results/aggregated/main_results.csv"))
    output = Path("paper/generated/main_results.tex")
    write_main_results_table(matrix, results_dir, output)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
