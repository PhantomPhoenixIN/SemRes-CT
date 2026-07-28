from __future__ import annotations

import argparse
import json
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path


INCLUDE_PREFIXES = (
    "MONITOR.md",
    "STATUS.txt",
    "CONTINUE.md",
    "experiments/final_audit.json",
    "experiments/final_audit.md",
    "experiments/monitor.json",
    "experiments/preflight.json",
    "experiments/progress/",
    "experiments/queue_report.md",
    "experiments/queue_status.json",
    "experiments/registry.csv",
    "experiments/running/",
    "experiments/completed/",
    "experiments/failed/",
    "checkpoints/",
    "logs/self_review.md",
    "logs/SemRes_CT.executed.ipynb",
    "paper/main.pdf",
    "paper/generated/",
    "results/aggregated/",
    "results/raw/",
    "results/statistics/",
    "results/execution/",
    "predictions/",
    "data/debug/runs/checkpoints/",
    "data/debug/runs/progress/",
    "data/debug/runs/running/",
    "data/debug/runs/completed/",
    "data/debug/runs/failed/",
    "data/debug/runs/results/",
    "data/debug/runs/predictions/",
)


def _is_included(relative_path: str) -> bool:
    return any(
        relative_path == prefix.rstrip("/") or relative_path.startswith(prefix)
        for prefix in INCLUDE_PREFIXES
    )


def collect_artifacts(project_root: Path) -> list[Path]:
    root = project_root.resolve()
    files = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(root).as_posix()
        if _is_included(relative):
            files.append(path)
    return sorted(files)


def write_artifact_archive(
    project_root: Path,
    output: Path | None = None,
    copy_to: Path | None = None,
) -> tuple[Path, dict[str, object]]:
    project_root = project_root.resolve()
    if output is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        output = project_root / "artifacts" / f"semres_ct_artifacts_{stamp}.zip"
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    files = collect_artifacts(project_root)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, path.relative_to(project_root).as_posix())
    manifest = {
        "archive": str(output),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "file_count": len(files),
        "bytes": output.stat().st_size,
        "included_prefixes": list(INCLUDE_PREFIXES),
    }
    manifest_path = output.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if copy_to is not None:
        destination = copy_to.resolve()
        destination.mkdir(parents=True, exist_ok=True)
        copied_archive = destination / output.name
        copied_manifest = destination / manifest_path.name
        shutil.copy2(output, copied_archive)
        shutil.copy2(manifest_path, copied_manifest)
        manifest["copied_to"] = str(copied_archive)
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        copied_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return output, manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Package SemRes-CT reproducibility artifacts.")
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path)
    parser.add_argument("--copy-to", type=Path)
    args = parser.parse_args()
    archive, manifest = write_artifact_archive(args.project_root, args.output, args.copy_to)
    print(json.dumps(manifest, indent=2))
    print(f"Wrote {archive}")


if __name__ == "__main__":
    main()
