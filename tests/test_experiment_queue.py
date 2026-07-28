import json
from pathlib import Path
from types import SimpleNamespace

import yaml

from scripts.run_experiment_queue import run_queue


def _write_config(path: Path, experiment_id: str) -> None:
    path.write_text(
        yaml.safe_dump(
            {
                "experiment_id": experiment_id,
                "paper_eligible": True,
                "direction": "java_to_python",
                "representations": [],
                "seed": 42,
            }
        ),
        encoding="utf-8",
    )


def test_run_queue_skips_completed_and_limits_runs(tmp_path: Path, monkeypatch) -> None:
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    _write_config(config_dir / "a.yaml", "exp_a")
    _write_config(config_dir / "b.yaml", "exp_b")
    _write_config(config_dir / "c.yaml", "exp_c")
    completed = tmp_path / "experiments/completed/exp_a"
    completed.mkdir(parents=True)
    metrics = tmp_path / "results/raw/exp_a.json"
    metrics.parent.mkdir(parents=True)
    metrics.write_text(json.dumps({"experiment_id": "exp_a"}), encoding="utf-8")
    calls = []

    def fake_run(command, check=False):
        calls.append(command)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("scripts.run_experiment_queue.subprocess.run", fake_run)

    status = run_queue(config_dir, tmp_path, max_runs=1)

    assert status["status"] == "completed"
    assert status["skipped_completed"] == ["exp_a"]
    assert status["started"] == ["exp_b"]
    assert status["active"] is None
    assert status["completed"] == ["exp_b"]
    assert status["pending"] == ["exp_c"]
    assert status["max_runs"] == 1
    assert not status["continue_on_failure"]
    assert len(calls) == 1
    persisted = json.loads((tmp_path / "experiments/queue_status.json").read_text(encoding="utf-8"))
    assert persisted["completed"] == ["exp_b"]
    assert persisted["active"] is None
    report = (tmp_path / "experiments/queue_report.md").read_text(encoding="utf-8")
    assert "Completed this invocation: 1" in report
    assert "Pending: 1" in report
    assert "Active experiment: none" in report
    assert "- exp_c" in report


def test_run_queue_persists_active_experiment_before_subprocess(tmp_path: Path, monkeypatch) -> None:
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    _write_config(config_dir / "a.yaml", "exp_a")

    def fake_run(command, check=False):
        persisted = json.loads((tmp_path / "experiments/queue_status.json").read_text(encoding="utf-8"))
        assert persisted["active"]["experiment_id"] == "exp_a"
        assert persisted["pending"] == ["exp_a"]
        report = (tmp_path / "experiments/queue_report.md").read_text(encoding="utf-8")
        assert "Active experiment: exp_a" in report
        assert "checkpoint-last.pt" in report
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("scripts.run_experiment_queue.subprocess.run", fake_run)

    status = run_queue(config_dir, tmp_path)

    assert status["status"] == "completed"
    assert status["active"] is None
    assert status["pending"] == []


def test_run_queue_records_failure_and_stops(tmp_path: Path, monkeypatch) -> None:
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    _write_config(config_dir / "a.yaml", "exp_a")

    def fake_run(command, check=False):
        return SimpleNamespace(returncode=7)

    monkeypatch.setattr("scripts.run_experiment_queue.subprocess.run", fake_run)

    try:
        run_queue(config_dir, tmp_path)
    except SystemExit as error:
        assert error.code == 7
    else:
        raise AssertionError("Expected queue to stop on failure")

    persisted = json.loads((tmp_path / "experiments/queue_status.json").read_text(encoding="utf-8"))
    assert persisted["status"] == "failed"
    assert persisted["active"] is None
    assert persisted["failed"] == [{"experiment_id": "exp_a", "returncode": 7}]
    report = (tmp_path / "experiments/queue_report.md").read_text(encoding="utf-8")
    assert "Status: failed" in report
    assert "Failed: 1" in report
    assert "- exp_a" in report
