from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml


def _load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        value = yaml.safe_load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected mapping in {path}")
    return value


def _is_completed(project_root: Path, config: dict[str, Any]) -> bool:
    experiment_id = str(config["experiment_id"])
    if bool(config.get("debug_only", False)):
        metrics = project_root / "data/debug/runs/results" / f"{experiment_id}.json"
        completed = project_root / "data/debug/runs/completed" / experiment_id
    else:
        metrics = project_root / "results/raw" / f"{experiment_id}.json"
        completed = project_root / "experiments/completed" / experiment_id
    if not metrics.exists() or not completed.exists():
        return False
    try:
        payload = json.loads(metrics.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    return payload.get("status") != "failed"


def _status_path(project_root: Path) -> Path:
    return project_root / "experiments/queue_status.json"


def _experiment_id(config_path: Path) -> str:
    return str(_load_config(config_path)["experiment_id"])


def _format_examples(values: list[Any], key: str | None = None, limit: int = 10) -> list[str]:
    examples = []
    for value in values[:limit]:
        if key is not None and isinstance(value, dict):
            examples.append(str(value.get(key, "")))
        else:
            examples.append(str(value))
    return examples


def _write_report(project_root: Path, status: dict[str, Any]) -> None:
    completed = status.get("completed", [])
    skipped = status.get("skipped_completed", [])
    failed = status.get("failed", [])
    pending = status.get("pending", [])
    started = len(completed) + len(failed)
    total = int(status.get("total_configs", 0))
    active = status.get("active")
    lines = [
        "# SemRes-CT Queue Report",
        "",
        f"Updated: {status.get('updated_at', 'unknown')}",
        f"Status: {status.get('status', 'unknown')}",
        f"Total configs: {total}",
        f"Started this invocation: {started}",
        f"Completed this invocation: {len(completed)}",
        f"Skipped completed: {len(skipped)}",
        f"Failed: {len(failed)}",
        f"Pending: {len(pending)}",
        f"Max runs: {status.get('max_runs')}",
        f"Continue on failure: {status.get('continue_on_failure')}",
        f"Active experiment: {active.get('experiment_id') if isinstance(active, dict) else 'none'}",
        "",
        "Resume note:",
        (
            "- If this report stops updating while an active experiment is listed, rerun the notebook "
            "or queue command with resume enabled. The trainer will reuse checkpoint-last.pt when present."
            if isinstance(active, dict)
            else "- No active experiment is currently recorded."
        ),
        "",
        "Recent completed:",
    ]
    lines.extend(f"- {item}" for item in _format_examples(completed[-10:]))
    if not completed:
        lines.append("- none")
    lines.append("")
    lines.append("Failed examples:")
    lines.extend(f"- {item}" for item in _format_examples(failed, "experiment_id"))
    if not failed:
        lines.append("- none")
    lines.append("")
    lines.append("Pending examples:")
    lines.extend(f"- {item}" for item in _format_examples(pending))
    if not pending:
        lines.append("- none")
    report_path = project_root / "experiments/queue_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_status(project_root: Path, status: dict[str, Any]) -> None:
    status["updated_at"] = datetime.now(timezone.utc).isoformat()
    path = _status_path(project_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(status, indent=2), encoding="utf-8")
    temporary.replace(path)
    _write_report(project_root, status)


def run_queue(
    config_dir: Path,
    project_root: Path,
    *,
    resume: bool = True,
    max_runs: int | None = None,
    continue_on_failure: bool = False,
) -> dict[str, Any]:
    config_paths = sorted(config_dir.glob("*.yaml"))
    all_experiment_ids = [_experiment_id(path) for path in config_paths]
    status: dict[str, Any] = {
        "status": "running",
        "config_dir": str(config_dir),
        "total_configs": len(config_paths),
        "all_experiments": all_experiment_ids,
        "started": [],
        "active": None,
        "completed": [],
        "skipped_completed": [],
        "failed": [],
        "pending": all_experiment_ids.copy(),
        "max_runs": max_runs,
        "continue_on_failure": continue_on_failure,
    }
    _write_status(project_root, status)
    runs_started = 0
    train_script = project_root / "scripts/train.py"
    for config_path in config_paths:
        config = _load_config(config_path)
        experiment_id = str(config["experiment_id"])
        if resume and _is_completed(project_root, config):
            status["skipped_completed"].append(experiment_id)
            status["pending"] = [item for item in status["pending"] if item != experiment_id]
            _write_status(project_root, status)
            continue
        if max_runs is not None and runs_started >= max_runs:
            continue
        status["started"].append(experiment_id)
        status["active"] = {
            "experiment_id": experiment_id,
            "config_path": str(config_path),
            "started_at": datetime.now(timezone.utc).isoformat(),
        }
        _write_status(project_root, status)
        command = [
            sys.executable,
            str(train_script),
            "--config",
            str(config_path),
            "--project-root",
            str(project_root),
            "--resume",
        ]
        completed = subprocess.run(command, check=False)
        runs_started += 1
        status["active"] = None
        status["pending"] = [item for item in status["pending"] if item != experiment_id]
        if completed.returncode == 0:
            status["completed"].append(experiment_id)
            _write_status(project_root, status)
            continue
        failure = {"experiment_id": experiment_id, "returncode": completed.returncode}
        status["failed"].append(failure)
        _write_status(project_root, status)
        if not continue_on_failure:
            status["status"] = "failed"
            _write_status(project_root, status)
            raise SystemExit(completed.returncode)
    if max_runs is not None and runs_started >= max_runs:
        seen = set(status["completed"]) | set(status["skipped_completed"]) | {
            failure["experiment_id"] for failure in status["failed"]
        }
        status["pending"] = [item for item in all_experiment_ids if item not in seen]
    status["status"] = "completed" if not status["failed"] else "completed_with_failures"
    _write_status(project_root, status)
    return status


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a resumable SemRes-CT experiment queue.")
    parser.add_argument("--config-dir", type=Path, default=Path("configs/experiments/generated"))
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--max-runs", type=int, default=None)
    parser.add_argument("--continue-on-failure", action="store_true")
    args = parser.parse_args()
    status = run_queue(
        args.config_dir,
        args.project_root,
        resume=not args.no_resume,
        max_runs=args.max_runs,
        continue_on_failure=args.continue_on_failure,
    )
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
