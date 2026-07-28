from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch


def _exists(path: Path) -> dict[str, Any]:
    return {"path": str(path), "exists": path.exists(), "bytes": path.stat().st_size if path.exists() else 0}


def build_report(project_root: Path, *, require_gpu: bool = False) -> dict[str, Any]:
    structured = project_root / "data/processed/multilingual_structured.jsonl"
    split = project_root / "data/splits/problem_splits.json"
    registry = project_root / "experiments/registry.csv"
    configs = sorted((project_root / "configs/experiments/generated").glob("*.yaml"))
    cuda = torch.cuda.is_available()
    gpu = None
    if cuda:
        props = torch.cuda.get_device_properties(0)
        gpu = {
            "name": torch.cuda.get_device_name(0),
            "memory_bytes": props.total_memory,
            "memory_gib": round(props.total_memory / 2**30, 2),
        }
    checks = {
        "project_root": _exists(project_root / "pyproject.toml"),
        "structured_dataset": _exists(structured),
        "split_manifest": _exists(split),
        "registry": _exists(registry),
        "generated_config_count": {"expected": 108, "actual": len(configs), "ok": len(configs) == 108},
        "cuda": {"available": cuda, "gpu": gpu, "required": require_gpu},
        "execution_tools": {
            "python": sys.executable,
            "g++": shutil.which("g++"),
            "javac": shutil.which("javac"),
            "java": shutil.which("java"),
        },
    }
    failures = []
    for name in ("project_root", "structured_dataset", "split_manifest"):
        if not checks[name]["exists"]:
            failures.append(f"missing {name}: {checks[name]['path']}")
    if not checks["generated_config_count"]["ok"]:
        failures.append(
            "expected 108 generated experiment configs, "
            f"found {checks['generated_config_count']['actual']}"
        )
    if require_gpu and not cuda:
        failures.append("GPU training was requested but CUDA is unavailable")
    if require_gpu and gpu and gpu["memory_bytes"] < 14 * 2**30:
        failures.append(f"GPU memory below T4 target: {gpu['memory_gib']} GiB")
    return {
        "status": "passed" if not failures else "failed",
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "torch": torch.__version__,
        "checks": checks,
        "failures": failures,
    }


def write_report(project_root: Path, report: dict[str, Any]) -> Path:
    path = project_root / "experiments/preflight.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2), encoding="utf-8")
    temporary.replace(path)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate SemRes-CT runtime readiness.")
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--require-gpu", action="store_true")
    args = parser.parse_args()
    report = build_report(args.project_root.resolve(), require_gpu=args.require_gpu)
    path = write_report(args.project_root.resolve(), report)
    print(json.dumps(report, indent=2))
    print(f"Wrote {path}")
    if report["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
