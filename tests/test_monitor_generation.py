import json
from pathlib import Path

from scripts.generate_monitor import build_monitor, write_monitor


def test_monitor_reports_remaining_gpu_results(tmp_path: Path) -> None:
    config_dir = tmp_path / "configs/experiments/generated"
    config_dir.mkdir(parents=True)
    for index in range(3):
        (config_dir / f"exp_{index}.yaml").write_text("experiment_id: x\n", encoding="utf-8")
    results = tmp_path / "results/raw"
    results.mkdir(parents=True)
    (results / "exp_0.json").write_text("{}", encoding="utf-8")
    (tmp_path / "predictions").mkdir()
    (tmp_path / "predictions/exp_0.jsonl").write_text("{}\n", encoding="utf-8")
    (tmp_path / "checkpoints/exp_0").mkdir(parents=True)
    (tmp_path / "checkpoints/exp_0/checkpoint-best.pt").write_text("x", encoding="utf-8")
    (tmp_path / "experiments").mkdir()
    (tmp_path / "experiments/preflight.json").write_text('{"status":"passed"}', encoding="utf-8")
    (tmp_path / "experiments/queue_status.json").write_text(
        '{"status":"completed"}', encoding="utf-8"
    )
    (tmp_path / "experiments/registry.csv").write_text(
        "experiment_id,status\nexp_0,completed\n", encoding="utf-8"
    )

    monitor = build_monitor(tmp_path)
    json_path, md_path = write_monitor(tmp_path, monitor)

    assert monitor["state"] == "GPU_RESULTS_INCOMPLETE"
    assert monitor["remaining_gpu_result_files"] == 2
    assert monitor["pending_queue_items"] == 0
    assert monitor["failed_items"] == 0
    assert monitor["registry_counts"] == {"completed": 1}
    assert json.loads(json_path.read_text(encoding="utf-8"))["paper_result_files"] == 1
    assert "Remaining GPU result files: 2" in md_path.read_text(encoding="utf-8")


def test_monitor_reports_failed_queue(tmp_path: Path) -> None:
    config_dir = tmp_path / "configs/experiments/generated"
    config_dir.mkdir(parents=True)
    (config_dir / "exp.yaml").write_text("experiment_id: x\n", encoding="utf-8")
    (tmp_path / "experiments").mkdir()
    (tmp_path / "experiments/queue_status.json").write_text(
        '{"status":"failed","failed":[{"experiment_id":"x","returncode":1}]}',
        encoding="utf-8",
    )
    (tmp_path / "experiments/registry.csv").write_text(
        "experiment_id,status\nx,failed\n", encoding="utf-8"
    )

    monitor = build_monitor(tmp_path)

    assert monitor["state"] == "QUEUE_FAILED"
    assert monitor["failed_items"] == 1


def test_monitor_ready_for_aggregation_when_all_artifacts_exist(tmp_path: Path) -> None:
    config_dir = tmp_path / "configs/experiments/generated"
    config_dir.mkdir(parents=True)
    for index in range(2):
        (config_dir / f"exp_{index}.yaml").write_text("experiment_id: x\n", encoding="utf-8")
        (tmp_path / "results/raw").mkdir(parents=True, exist_ok=True)
        (tmp_path / f"results/raw/exp_{index}.json").write_text("{}", encoding="utf-8")
        (tmp_path / "predictions").mkdir(exist_ok=True)
        (tmp_path / f"predictions/exp_{index}.jsonl").write_text("{}\n", encoding="utf-8")
        (tmp_path / f"checkpoints/exp_{index}").mkdir(parents=True)
        (tmp_path / f"checkpoints/exp_{index}/checkpoint-best.pt").write_text("x", encoding="utf-8")

    monitor = build_monitor(tmp_path)

    assert monitor["state"] == "READY_FOR_AGGREGATION_AUDIT"
    assert monitor["scientific_result_status"] == "Ready for aggregation audit"
