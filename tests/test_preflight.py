from pathlib import Path

from scripts.preflight import build_report, write_report


def _make_project(root: Path, config_count: int = 108) -> None:
    (root / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
    (root / "data/processed").mkdir(parents=True)
    (root / "data/processed/multilingual_structured.jsonl").write_text("{}\n", encoding="utf-8")
    (root / "data/splits").mkdir(parents=True)
    (root / "data/splits/problem_splits.json").write_text("{}", encoding="utf-8")
    config_dir = root / "configs/experiments/generated"
    config_dir.mkdir(parents=True)
    for index in range(config_count):
        (config_dir / f"exp_{index:03}.yaml").write_text("experiment_id: x\n", encoding="utf-8")


def test_preflight_passes_for_complete_cpu_project(tmp_path: Path) -> None:
    _make_project(tmp_path)

    report = build_report(tmp_path, require_gpu=False)
    path = write_report(tmp_path, report)

    assert report["status"] == "passed"
    assert report["checks"]["generated_config_count"]["actual"] == 108
    assert path.exists()


def test_preflight_fails_for_missing_dataset(tmp_path: Path) -> None:
    _make_project(tmp_path)
    (tmp_path / "data/processed/multilingual_structured.jsonl").unlink()

    report = build_report(tmp_path, require_gpu=False)

    assert report["status"] == "failed"
    assert any("structured_dataset" in failure for failure in report["failures"])


def test_preflight_fails_for_wrong_config_count(tmp_path: Path) -> None:
    _make_project(tmp_path, config_count=2)

    report = build_report(tmp_path, require_gpu=False)

    assert report["status"] == "failed"
    assert report["checks"]["generated_config_count"]["actual"] == 2
