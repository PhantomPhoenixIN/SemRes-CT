import zipfile
from pathlib import Path

import pytest

from scripts.restore_artifacts import restore_artifacts


def _make_zip(path: Path, members: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        for name, content in members.items():
            archive.writestr(name, content)


def test_restore_artifacts_restores_bundle_members(tmp_path: Path) -> None:
    archive = tmp_path / "bundle.zip"
    project = tmp_path / "project"
    _make_zip(archive, {"results/raw/run.json": "{}", "MONITOR.md": "state"})

    summary = restore_artifacts(archive, project)

    assert summary["restored_count"] == 2
    assert (project / "results/raw/run.json").read_text(encoding="utf-8") == "{}"
    assert (project / "MONITOR.md").read_text(encoding="utf-8") == "state"
    assert (project / "experiments/restore_artifacts.json").exists()


def test_restore_artifacts_skips_existing_files_without_overwrite(tmp_path: Path) -> None:
    archive = tmp_path / "bundle.zip"
    project = tmp_path / "project"
    (project / "MONITOR.md").parent.mkdir(parents=True, exist_ok=True)
    (project / "MONITOR.md").write_text("old", encoding="utf-8")
    _make_zip(archive, {"MONITOR.md": "new"})

    summary = restore_artifacts(archive, project)

    assert summary["restored_count"] == 0
    assert summary["skipped"] == ["MONITOR.md"]
    assert (project / "MONITOR.md").read_text(encoding="utf-8") == "old"


def test_restore_artifacts_can_overwrite_existing_files(tmp_path: Path) -> None:
    archive = tmp_path / "bundle.zip"
    project = tmp_path / "project"
    (project / "MONITOR.md").parent.mkdir(parents=True, exist_ok=True)
    (project / "MONITOR.md").write_text("old", encoding="utf-8")
    _make_zip(archive, {"MONITOR.md": "new"})

    summary = restore_artifacts(archive, project, overwrite=True)

    assert summary["restored"] == ["MONITOR.md"]
    assert (project / "MONITOR.md").read_text(encoding="utf-8") == "new"


def test_restore_artifacts_rejects_path_traversal(tmp_path: Path) -> None:
    archive = tmp_path / "bundle.zip"
    project = tmp_path / "project"
    _make_zip(archive, {"../outside.txt": "bad"})

    with pytest.raises(ValueError, match="escapes project root"):
        restore_artifacts(archive, project)
