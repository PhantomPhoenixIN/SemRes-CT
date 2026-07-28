import zipfile
from pathlib import Path

from scripts.package_artifacts import collect_artifacts, write_artifact_archive


def test_collect_artifacts_includes_results_and_excludes_raw_data(tmp_path: Path) -> None:
    (tmp_path / "results/raw").mkdir(parents=True)
    (tmp_path / "results/raw/run.json").write_text("{}", encoding="utf-8")
    (tmp_path / "predictions").mkdir()
    (tmp_path / "predictions/run.jsonl").write_text("{}\n", encoding="utf-8")
    (tmp_path / "checkpoints/run").mkdir(parents=True)
    (tmp_path / "checkpoints/run/checkpoint-last.pt").write_text("state", encoding="utf-8")
    (tmp_path / "experiments/progress").mkdir(parents=True)
    (tmp_path / "experiments/progress/run.json").write_text("{}", encoding="utf-8")
    (tmp_path / "experiments/running/run").mkdir(parents=True)
    (tmp_path / "experiments/running/run/manifest.json").write_text("{}", encoding="utf-8")
    (tmp_path / "data/processed").mkdir(parents=True)
    (tmp_path / "data/processed/multilingual_structured.jsonl").write_text("big", encoding="utf-8")
    (tmp_path / "MONITOR.md").write_text("state", encoding="utf-8")

    artifacts = {
        path.relative_to(tmp_path).as_posix() for path in collect_artifacts(tmp_path)
    }

    assert "results/raw/run.json" in artifacts
    assert "predictions/run.jsonl" in artifacts
    assert "checkpoints/run/checkpoint-last.pt" in artifacts
    assert "experiments/progress/run.json" in artifacts
    assert "experiments/running/run/manifest.json" in artifacts
    assert "MONITOR.md" in artifacts
    assert "data/processed/multilingual_structured.jsonl" not in artifacts


def test_write_artifact_archive_creates_zip_and_manifest(tmp_path: Path) -> None:
    (tmp_path / "experiments").mkdir()
    (tmp_path / "experiments/final_audit.json").write_text("{}", encoding="utf-8")
    output = tmp_path / "artifacts/test.zip"

    archive, manifest = write_artifact_archive(tmp_path, output)

    assert archive == output.resolve()
    assert manifest["file_count"] == 1
    assert output.with_suffix(".manifest.json").exists()
    with zipfile.ZipFile(output) as handle:
        assert handle.namelist() == ["experiments/final_audit.json"]


def test_write_artifact_archive_can_copy_to_external_directory(tmp_path: Path) -> None:
    (tmp_path / "MONITOR.md").write_text("state", encoding="utf-8")
    output = tmp_path / "artifacts/test.zip"
    copy_to = tmp_path / "drive/SemRes_CT_artifacts"

    archive, manifest = write_artifact_archive(tmp_path, output, copy_to)

    copied_archive = copy_to / archive.name
    copied_manifest = copy_to / output.with_suffix(".manifest.json").name
    assert copied_archive.exists()
    assert copied_manifest.exists()
    assert manifest["copied_to"] == str(copied_archive.resolve())
