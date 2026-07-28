from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import traceback
from datetime import datetime, timezone
from pathlib import Path

import yaml

from semres_ct.training import run_experiment


def _load_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        value = yaml.safe_load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a mapping in {path}")
    return value


def _update_registry(project_root: Path, row: dict[str, str]) -> None:
    path = project_root / "experiments/registry.csv"
    fields = [
        "experiment_id",
        "status",
        "paper_eligible",
        "direction",
        "configuration",
        "seed",
        "config_path",
        "split_hash",
        "checkpoint",
        "predictions",
        "metrics",
        "started_at",
        "completed_at",
    ]
    existing = []
    if path.exists():
        with path.open(encoding="utf-8", newline="") as handle:
            existing = list(csv.DictReader(handle))
    existing = [item for item in existing if item.get("experiment_id") != row["experiment_id"]]
    existing.append({field: row.get(field, "") for field in fields})
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(existing)
    os.replace(temporary, path)


def _record_failure(config_path: Path, project_root: Path, error: BaseException) -> None:
    config = _load_config(config_path)
    experiment_id = str(config["experiment_id"])
    debug_only = bool(config.get("debug_only", False))
    if debug_only:
        root = project_root / "data/debug/runs"
        metrics_path = root / "results" / f"{experiment_id}.json"
    else:
        root = project_root / "experiments"
        metrics_path = project_root / "results/raw" / f"{experiment_id}.json"
    running_dir = root / "running" / experiment_id
    failed_dir = root / "failed" / experiment_id
    failed_dir.parent.mkdir(parents=True, exist_ok=True)
    if running_dir.exists():
        if failed_dir.exists():
            shutil.rmtree(failed_dir)
        os.replace(running_dir, failed_dir)
    else:
        failed_dir.mkdir(parents=True, exist_ok=True)
    failure = {
        "experiment_id": experiment_id,
        "status": "failed",
        "failed_at": datetime.now(timezone.utc).isoformat(),
        "config_path": str(config_path),
        "error_type": type(error).__name__,
        "error": str(error),
        "traceback": traceback.format_exception(type(error), error, error.__traceback__),
    }
    (failed_dir / "failure.json").write_text(json.dumps(failure, indent=2), encoding="utf-8")
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(failure, indent=2), encoding="utf-8")
    _update_registry(
        project_root,
        {
            "experiment_id": experiment_id,
            "status": "failed",
            "paper_eligible": str(bool(config.get("paper_eligible", False))).lower(),
            "direction": str(config.get("direction", "")),
            "configuration": ",".join(config.get("representations", [])) or "token_only",
            "seed": str(config.get("seed", "")),
            "config_path": str(config_path),
            "metrics": str(metrics_path),
            "completed_at": failure["failed_at"],
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a resumable SemRes-CT experiment.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    try:
        metrics = run_experiment(args.config, args.project_root, resume=args.resume)
    except Exception as error:
        _record_failure(args.config.resolve(), args.project_root.resolve(), error)
        raise
    print(
        f"Completed {metrics['experiment_id']}: exact_match={metrics['exact_match']:.6f}, "
        f"functional_correctness={metrics['functional_correctness']}"
    )


if __name__ == "__main__":
    main()
