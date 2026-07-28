from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _registry_counts(path: Path) -> dict[str, int]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8", newline="") as handle:
        return dict(Counter(row["status"] for row in csv.DictReader(handle)))


def _registry_failed_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with path.open(encoding="utf-8", newline="") as handle:
        return {row["experiment_id"] for row in csv.DictReader(handle) if row.get("status") == "failed"}


def build_monitor(project_root: Path) -> dict[str, Any]:
    config_count = len(list((project_root / "configs/experiments/generated").glob("*.yaml")))
    raw_results = list((project_root / "results/raw").glob("*.json"))
    predictions = list((project_root / "predictions").glob("*.jsonl"))
    checkpoints = list((project_root / "checkpoints").glob("*/checkpoint-best.pt"))
    preflight = _read_json(project_root / "experiments/preflight.json")
    queue = _read_json(project_root / "experiments/queue_status.json")
    registry = _registry_counts(project_root / "experiments/registry.csv")
    registry_failed = _registry_failed_ids(project_root / "experiments/registry.csv")
    remaining_gpu_results = max(0, config_count - len(raw_results))
    queue_status = queue.get("status") if queue else "not_started"
    queue_failed = {item.get("experiment_id", "") for item in queue.get("failed", [])} if queue else set()
    failed_count = len(registry_failed | queue_failed)
    pending_count = len(queue.get("pending", []) if queue else [])
    if queue_status == "failed":
        state = "QUEUE_FAILED"
    elif queue_status == "completed_with_failures" or failed_count:
        state = "QUEUE_COMPLETED_WITH_FAILURES"
    elif queue_status == "running":
        state = "RUNNING"
    elif remaining_gpu_results == 0 and config_count and len(predictions) >= config_count and len(checkpoints) >= config_count:
        state = "READY_FOR_AGGREGATION_AUDIT"
    elif remaining_gpu_results != config_count or pending_count:
        state = "GPU_RESULTS_INCOMPLETE"
    else:
        state = "WAITING_FOR_GPU_RESULTS"
    return {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "state": state,
        "preflight_status": preflight.get("status") if preflight else "missing",
        "queue_status": queue_status,
        "generated_configs": config_count,
        "paper_result_files": len(raw_results),
        "prediction_files": len(predictions),
        "best_checkpoints": len(checkpoints),
        "remaining_gpu_result_files": remaining_gpu_results,
        "pending_queue_items": pending_count,
        "failed_items": failed_count,
        "registry_counts": registry,
        "scientific_result_status": (
            "Pending until all paper-eligible GPU runs produce metrics, predictions, and checkpoints"
            if state != "READY_FOR_AGGREGATION_AUDIT"
            else "Ready for aggregation audit"
        ),
    }


def write_monitor(project_root: Path, monitor: dict[str, Any]) -> tuple[Path, Path]:
    json_path = project_root / "experiments/monitor.json"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(monitor, indent=2), encoding="utf-8")
    lines = [
        "# SemRes-CT Monitor",
        "",
        f"Updated: {monitor['updated_at']}",
        f"State: {monitor['state']}",
        f"Preflight: {monitor['preflight_status']}",
        f"Queue: {monitor['queue_status']}",
        "",
        f"Generated configs: {monitor['generated_configs']}",
        f"Paper result files: {monitor['paper_result_files']}",
        f"Prediction files: {monitor['prediction_files']}",
        f"Best checkpoints: {monitor['best_checkpoints']}",
        f"Remaining GPU result files: {monitor['remaining_gpu_result_files']}",
        f"Pending queue items: {monitor['pending_queue_items']}",
        f"Failed items: {monitor['failed_items']}",
        "",
        f"Scientific result status: {monitor['scientific_result_status']}",
        "",
        "Registry counts:",
    ]
    if monitor["registry_counts"]:
        lines.extend(f"- {key}: {value}" for key, value in sorted(monitor["registry_counts"].items()))
    else:
        lines.append("- none")
    md_path = project_root / "MONITOR.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, md_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate SemRes-CT monitor summaries.")
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    monitor = build_monitor(args.project_root.resolve())
    json_path, md_path = write_monitor(args.project_root.resolve(), monitor)
    print(json.dumps(monitor, indent=2))
    print(f"Wrote {json_path} and {md_path}")


if __name__ == "__main__":
    main()
