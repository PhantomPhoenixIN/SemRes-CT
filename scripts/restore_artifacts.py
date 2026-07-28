from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path


def _safe_destination(project_root: Path, member_name: str) -> Path:
    destination = (project_root / member_name).resolve()
    root = project_root.resolve()
    if destination != root and root not in destination.parents:
        raise ValueError(f"Archive member escapes project root: {member_name}")
    return destination


def restore_artifacts(
    archive_path: Path,
    project_root: Path,
    overwrite: bool = False,
) -> dict[str, object]:
    project_root = project_root.resolve()
    archive_path = archive_path.resolve()
    restored = []
    skipped = []
    with zipfile.ZipFile(archive_path) as archive:
        for info in archive.infolist():
            if info.is_dir():
                continue
            destination = _safe_destination(project_root, info.filename)
            if destination.exists() and not overwrite:
                skipped.append(info.filename)
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as source, destination.open("wb") as target:
                target.write(source.read())
            restored.append(info.filename)
    summary = {
        "archive": str(archive_path),
        "project_root": str(project_root),
        "overwrite": overwrite,
        "restored_count": len(restored),
        "skipped_count": len(skipped),
        "restored": restored,
        "skipped": skipped,
    }
    output = project_root / "experiments/restore_artifacts.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Restore a SemRes-CT artifact bundle.")
    parser.add_argument("archive", type=Path)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    summary = restore_artifacts(args.archive, args.project_root, args.overwrite)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
