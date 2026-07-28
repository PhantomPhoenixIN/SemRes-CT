from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.generate_monitor import build_monitor, write_monitor  # noqa: E402


def _missing_artifacts(project_root: Path, config_paths: list[Path]) -> dict[str, list[str]]:
    missing = {"metrics": [], "predictions": [], "checkpoints": []}
    for config_path in config_paths:
        experiment_id = config_path.stem
        if not (project_root / "results/raw" / f"{experiment_id}.json").exists():
            missing["metrics"].append(experiment_id)
        if not (project_root / "predictions" / f"{experiment_id}.jsonl").exists():
            missing["predictions"].append(experiment_id)
        if not (project_root / "checkpoints" / experiment_id / "checkpoint-best.pt").exists():
            missing["checkpoints"].append(experiment_id)
    return missing


def build_audit(project_root: Path) -> dict[str, Any]:
    project_root = project_root.resolve()
    config_paths = sorted((project_root / "configs/experiments/generated").glob("*.yaml"))
    monitor = build_monitor(project_root)
    missing = _missing_artifacts(project_root, config_paths)
    required_files = {
        "split_manifest": project_root / "data/splits/problem_splits.json",
        "structured_dataset": project_root / "data/processed/multilingual_structured.jsonl",
        "paper_pdf": project_root / "paper/main.pdf",
        "aggregate_csv": project_root / "results/aggregated/main_results.csv",
        "main_results_table": project_root / "paper/generated/main_results.tex",
        "paired_statistics": project_root / "results/statistics/a0_vs_a7_paired.json",
    }
    required_file_status = {
        name: path.exists() for name, path in required_files.items()
    }
    complete = (
        monitor["state"] == "READY_FOR_AGGREGATION_AUDIT"
        and monitor["failed_items"] == 0
        and all(required_file_status.values())
        and not any(missing.values())
    )
    return {
        "status": "complete" if complete else "incomplete",
        "monitor_state": monitor["state"],
        "generated_configs": len(config_paths),
        "required_files": required_file_status,
        "missing_counts": {key: len(value) for key, value in missing.items()},
        "missing_examples": {key: value[:10] for key, value in missing.items()},
        "failed_items": monitor["failed_items"],
        "scientific_result_status": (
            "Complete: all required generated configs have metrics, predictions, checkpoints, "
            "and paper artifacts."
            if complete
            else "Incomplete: paper claims must remain pending until the missing artifacts are produced."
        ),
    }


def write_audit(project_root: Path, audit: dict[str, Any]) -> tuple[Path, Path]:
    output_dir = project_root / "experiments"
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "final_audit.json"
    json_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    lines = [
        "# SemRes-CT Final Audit",
        "",
        f"Status: {audit['status']}",
        f"Monitor state: {audit['monitor_state']}",
        f"Generated configs: {audit['generated_configs']}",
        f"Failed items: {audit['failed_items']}",
        "",
        "Required files:",
    ]
    lines.extend(
        f"- {name}: {'present' if present else 'missing'}"
        for name, present in sorted(audit["required_files"].items())
    )
    lines.extend(
        [
            "",
            "Missing artifact counts:",
        ]
    )
    lines.extend(
        f"- {kind}: {count}" for kind, count in sorted(audit["missing_counts"].items())
    )
    lines.extend(["", audit["scientific_result_status"]])
    md_path = project_root / "experiments/final_audit.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, md_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit SemRes-CT completion requirements.")
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--strict", action="store_true", help="Exit nonzero unless the audit is complete.")
    args = parser.parse_args()
    project_root = args.project_root.resolve()
    monitor = build_monitor(project_root)
    write_monitor(project_root, monitor)
    audit = build_audit(project_root)
    json_path, md_path = write_audit(project_root, audit)
    print(json.dumps(audit, indent=2))
    print(f"Wrote {json_path} and {md_path}")
    if args.strict and audit["status"] != "complete":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
