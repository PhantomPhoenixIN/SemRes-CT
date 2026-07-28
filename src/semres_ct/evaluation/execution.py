from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class ExecutionResult:
    supported: bool
    compiled: bool
    ran: bool
    exit_code: int | None
    stdout: str
    stderr: str
    reason: str = ""


def _run(command: list[str], cwd: Path, timeout: float) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        cwd=cwd,
        input="",
        text=True,
        capture_output=True,
        timeout=timeout,
        check=False,
    )


def _execute_python(code: str, workdir: Path, timeout: float) -> ExecutionResult:
    path = workdir / "program.py"
    path.write_text(code, encoding="utf-8")
    try:
        completed = _run([sys.executable, str(path)], workdir, timeout)
    except subprocess.TimeoutExpired:
        return ExecutionResult(True, True, False, None, "", "", "timeout")
    return ExecutionResult(
        supported=True,
        compiled=True,
        ran=completed.returncode == 0,
        exit_code=completed.returncode,
        stdout=completed.stdout,
        stderr=completed.stderr,
    )


def _execute_cpp(code: str, workdir: Path, timeout: float) -> ExecutionResult:
    source = workdir / "program.cpp"
    binary = workdir / ("program.exe" if sys.platform.startswith("win") else "program")
    source.write_text(code, encoding="utf-8")
    try:
        compiled = _run(["g++", "-std=c++17", "-O0", str(source), "-o", str(binary)], workdir, timeout)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return ExecutionResult(True, False, False, None, "", "", "g++ unavailable or timed out")
    if compiled.returncode != 0:
        return ExecutionResult(True, False, False, compiled.returncode, "", compiled.stderr, "compile_error")
    try:
        completed = _run([str(binary)], workdir, timeout)
    except subprocess.TimeoutExpired:
        return ExecutionResult(True, True, False, None, "", "", "timeout")
    return ExecutionResult(
        supported=True,
        compiled=True,
        ran=completed.returncode == 0,
        exit_code=completed.returncode,
        stdout=completed.stdout,
        stderr=completed.stderr,
    )


def _java_class_name(code: str) -> str:
    match = re.search(r"public\s+class\s+([A-Za-z_$][A-Za-z0-9_$]*)", code)
    if match:
        return match.group(1)
    match = re.search(r"\bclass\s+([A-Za-z_$][A-Za-z0-9_$]*)", code)
    return match.group(1) if match else "Main"


def _execute_java(code: str, workdir: Path, timeout: float) -> ExecutionResult:
    class_name = _java_class_name(code)
    source = workdir / f"{class_name}.java"
    source.write_text(code, encoding="utf-8")
    try:
        compiled = _run(["javac", str(source)], workdir, timeout)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return ExecutionResult(True, False, False, None, "", "", "javac unavailable or timed out")
    if compiled.returncode != 0:
        return ExecutionResult(True, False, False, compiled.returncode, "", compiled.stderr, "compile_error")
    try:
        completed = _run(["java", "-cp", str(workdir), class_name], workdir, timeout)
    except subprocess.TimeoutExpired:
        return ExecutionResult(True, True, False, None, "", "", "timeout")
    return ExecutionResult(
        supported=True,
        compiled=True,
        ran=completed.returncode == 0,
        exit_code=completed.returncode,
        stdout=completed.stdout,
        stderr=completed.stderr,
    )


def execute_code(language: str, code: str, timeout: float = 5.0) -> ExecutionResult:
    with tempfile.TemporaryDirectory(prefix="semres_exec_") as directory:
        workdir = Path(directory)
        if language == "python":
            return _execute_python(code, workdir, timeout)
        if language == "cpp":
            return _execute_cpp(code, workdir, timeout)
        if language == "java":
            return _execute_java(code, workdir, timeout)
    return ExecutionResult(False, False, False, None, "", "", f"unsupported language: {language}")


def compare_prediction(row: dict[str, Any], timeout: float = 5.0) -> dict[str, Any]:
    language = str(row["target_language"])
    reference = execute_code(language, str(row["target_code"]), timeout)
    prediction = execute_code(language, str(row["prediction"]), timeout)
    comparable = reference.ran and prediction.ran
    return {
        "example_id": row.get("example_id", ""),
        "problem_id": row.get("problem_id", ""),
        "target_language": language,
        "comparable": comparable,
        "stdout_match": comparable and reference.stdout.strip() == prediction.stdout.strip(),
        "reference": asdict(reference),
        "prediction": asdict(prediction),
    }


def summarize_execution(rows: list[dict[str, Any]]) -> dict[str, Any]:
    comparable = [row for row in rows if row["comparable"]]
    return {
        "count": len(rows),
        "comparable_count": len(comparable),
        "stdout_match_accuracy": (
            sum(row["stdout_match"] for row in comparable) / len(comparable) if comparable else None
        ),
        "note": (
            "Execution is a conservative stdout agreement check for standalone programs only; "
            "non-comparable examples are excluded from accuracy."
        ),
    }


def evaluate_prediction_file(input_path: Path, output_path: Path, timeout: float = 5.0) -> dict[str, Any]:
    rows = [
        compare_prediction(json.loads(line), timeout)
        for line in input_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")
    summary = summarize_execution(rows)
    summary_path = output_path.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
