import json
from pathlib import Path

import pytest

from semres_ct.evaluation.execution import compare_prediction, evaluate_prediction_file


def _row(prediction: str) -> dict[str, str]:
    return {
        "example_id": "e1",
        "problem_id": "p1",
        "target_language": "python",
        "target_code": "print(3 + 4)\n",
        "prediction": prediction,
    }


def test_compare_prediction_stdout_match() -> None:
    result = compare_prediction(_row("print(7)\n"), timeout=2)

    assert result["comparable"]
    assert result["stdout_match"]


def test_compare_prediction_stdout_mismatch() -> None:
    result = compare_prediction(_row("print(8)\n"), timeout=2)

    assert result["comparable"]
    assert not result["stdout_match"]


def test_evaluate_prediction_file(tmp_path: Path) -> None:
    source = tmp_path / "predictions.jsonl"
    source.write_text(json.dumps(_row("print(7)\n")) + "\n", encoding="utf-8")
    output = tmp_path / "execution.jsonl"

    summary = evaluate_prediction_file(source, output, timeout=2)

    assert summary["count"] == 1
    assert summary["comparable_count"] == 1
    assert summary["stdout_match_accuracy"] == pytest.approx(1.0)
    assert output.exists()
    assert output.with_suffix(".summary.json").exists()
