from pathlib import Path

from scripts.final_audit import build_audit, write_audit


def _write_required_files(root: Path) -> None:
    (root / "data/splits").mkdir(parents=True)
    (root / "data/splits/problem_splits.json").write_text("{}", encoding="utf-8")
    (root / "data/processed").mkdir(parents=True)
    (root / "data/processed/multilingual_structured.jsonl").write_text("{}\n", encoding="utf-8")
    (root / "paper").mkdir()
    (root / "paper/main.pdf").write_text("pdf", encoding="utf-8")
    (root / "results/aggregated").mkdir(parents=True)
    (root / "results/aggregated/main_results.csv").write_text("model\n", encoding="utf-8")
    (root / "paper/generated").mkdir(parents=True)
    (root / "paper/generated/main_results.tex").write_text("table", encoding="utf-8")
    (root / "results/statistics").mkdir(parents=True)
    (root / "results/statistics/a0_vs_a7_paired.json").write_text("{}", encoding="utf-8")


def test_final_audit_reports_incomplete_missing_gpu_artifacts(tmp_path: Path) -> None:
    config_dir = tmp_path / "configs/experiments/generated"
    config_dir.mkdir(parents=True)
    (config_dir / "exp_0.yaml").write_text("experiment_id: exp_0\n", encoding="utf-8")
    _write_required_files(tmp_path)

    audit = build_audit(tmp_path)
    json_path, md_path = write_audit(tmp_path, audit)

    assert audit["status"] == "incomplete"
    assert audit["missing_counts"] == {"metrics": 1, "predictions": 1, "checkpoints": 1}
    assert "Status: incomplete" in md_path.read_text(encoding="utf-8")
    assert json_path.exists()


def test_final_audit_reports_complete_when_all_artifacts_exist(tmp_path: Path) -> None:
    config_dir = tmp_path / "configs/experiments/generated"
    config_dir.mkdir(parents=True)
    (config_dir / "exp_0.yaml").write_text("experiment_id: exp_0\n", encoding="utf-8")
    _write_required_files(tmp_path)
    (tmp_path / "results/raw").mkdir(parents=True)
    (tmp_path / "results/raw/exp_0.json").write_text("{}", encoding="utf-8")
    (tmp_path / "predictions").mkdir()
    (tmp_path / "predictions/exp_0.jsonl").write_text("{}\n", encoding="utf-8")
    (tmp_path / "checkpoints/exp_0").mkdir(parents=True)
    (tmp_path / "checkpoints/exp_0/checkpoint-best.pt").write_text("x", encoding="utf-8")

    audit = build_audit(tmp_path)

    assert audit["status"] == "complete"
    assert audit["monitor_state"] == "READY_FOR_AGGREGATION_AUDIT"
