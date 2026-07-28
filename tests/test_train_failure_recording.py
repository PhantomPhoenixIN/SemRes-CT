import json
from pathlib import Path

import yaml

from scripts.train import _record_failure


def test_record_failure_moves_running_dir_and_updates_registry(tmp_path: Path) -> None:
    config = {
        "experiment_id": "stage1_java_to_python_a0_seed42",
        "paper_eligible": True,
        "direction": "java_to_python",
        "representations": [],
        "seed": 42,
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    running_dir = tmp_path / "experiments/running/stage1_java_to_python_a0_seed42"
    running_dir.mkdir(parents=True)
    (running_dir / "manifest.json").write_text('{"status":"running"}', encoding="utf-8")

    _record_failure(config_path, tmp_path, RuntimeError("boom"))

    failed_file = tmp_path / "experiments/failed/stage1_java_to_python_a0_seed42/failure.json"
    metrics_file = tmp_path / "results/raw/stage1_java_to_python_a0_seed42.json"
    registry = tmp_path / "experiments/registry.csv"
    assert not running_dir.exists()
    assert failed_file.exists()
    assert metrics_file.exists()
    assert json.loads(failed_file.read_text(encoding="utf-8"))["status"] == "failed"
    assert "stage1_java_to_python_a0_seed42,failed,true" in registry.read_text(encoding="utf-8")
