import json
from pathlib import Path

import yaml

from scripts.run_statistics import write_a0_a7_statistics, write_single_pair
from semres_ct.statistics.paired import holm_adjust, paired_bootstrap_ci


def test_paired_bootstrap_and_holm() -> None:
    estimate, low, high = paired_bootstrap_ci([0, 0, 0], [1, 1, 1], samples=100)
    assert estimate == low == high == 1.0
    adjusted = holm_adjust([0.01, 0.04, 0.03])
    assert adjusted == [0.03, 0.06, 0.06]


def test_single_pair_statistics_file(tmp_path: Path) -> None:
    baseline = tmp_path / "a0.json"
    proposed = tmp_path / "a7.json"
    output = tmp_path / "stats.json"
    baseline.write_text(
        json.dumps({"per_problem_scores": {"p1": 0, "p2": 1}}),
        encoding="utf-8",
    )
    proposed.write_text(
        json.dumps({"per_problem_scores": {"p1": 1, "p2": 1}}),
        encoding="utf-8",
    )

    result = write_single_pair(baseline, proposed, output)

    assert result["paired_difference"] == 0.5
    assert result["problems"] == 2
    assert output.exists()


def test_auto_statistics_pairs_a0_and_a7_by_direction_and_seed(tmp_path: Path) -> None:
    matrix = tmp_path / "matrix.yaml"
    matrix.write_text(
        yaml.safe_dump({"confirmatory_directions": ["java_to_python", "python_to_cpp"]}),
        encoding="utf-8",
    )
    results = tmp_path / "results"
    results.mkdir()
    for ablation, scores in {
        "A0": {"p1": 0, "p2": 0},
        "A7": {"p1": 1, "p2": 1},
    }.items():
        (results / f"{ablation.lower()}.json").write_text(
            json.dumps(
                {
                    "paper_eligible": True,
                    "ablation": ablation,
                    "direction": "java_to_python",
                    "seed": 42,
                    "per_problem_scores": scores,
                }
            ),
            encoding="utf-8",
        )

    summary = write_a0_a7_statistics(
        matrix,
        results,
        tmp_path / "stats.json",
        tmp_path / "stats.csv",
    )

    assert summary["status"] == "complete"
    assert summary["paired_runs"] == 1
    assert summary["rows"][0]["direction"] == "java_to_python"
    assert summary["rows"][0]["seed"] == 42
    assert summary["rows"][0]["paired_difference"] == 1.0
    assert summary["missing_directions"] == ["python_to_cpp"]
    assert "holm_p_value" in summary["rows"][0]
