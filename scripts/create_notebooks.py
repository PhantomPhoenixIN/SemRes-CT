from __future__ import annotations

import json
import hashlib
from pathlib import Path


def code_cell(source: str) -> dict:
    return {
        "id": hashlib.sha1(("code:" + source).encode()).hexdigest()[:12],
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


def markdown_cell(source: str) -> dict:
    return {
        "id": hashlib.sha1(("markdown:" + source).encode()).hexdigest()[:12],
        "cell_type": "markdown",
        "metadata": {},
        "source": source.splitlines(keepends=True),
    }


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    cells = [
        markdown_cell(
            "# SemRes-CT: Complete Experiment Runner\n\n"
            "Run this notebook from top to bottom in a Google Colab T4 runtime. "
            "It is the single notebook entry point for environment setup, dataset "
            "preparation, structural extraction, validation, experiments, statistics, "
            "and paper artifacts. Completed outputs are preserved in the project folder."
        ),
        markdown_cell("## 1. Runtime and project setup"),
        code_cell(
            "from pathlib import Path\n"
            "import json, os, subprocess, sys\n"
            "\n"
            "def is_project(path):\n"
            "    return (path / 'pyproject.toml').is_file() and (path / 'src/semres_ct').is_dir()\n"
            "\n"
            "def find_project():\n"
            "    configured = os.environ.get('SEMRES_CT_ROOT')\n"
            "    candidates = []\n"
            "    if configured:\n"
            "        candidates.append(Path(configured).expanduser())\n"
            "    cwd = Path.cwd().resolve()\n"
            "    candidates.extend([cwd, *cwd.parents])\n"
            "    candidates.extend([\n"
            "        Path('/content/SemRes_CT'),\n"
            "        Path('/workspace/SemRes_CT'),\n"
            "        Path('/content/drive/MyDrive/SemRes_CT'),\n"
            "    ])\n"
            "    for candidate in candidates:\n"
            "        if is_project(candidate):\n"
            "            return candidate.resolve()\n"
            "    return None\n"
            "\n"
            "PROJECT_ROOT = find_project()\n"
            "if PROJECT_ROOT is None and Path('/content').exists():\n"
            "    try:\n"
            "        from google.colab import drive\n"
            "        drive.mount('/content/drive', force_remount=False)\n"
            "        drive_root = Path('/content/drive/MyDrive')\n"
            "        matches = list(drive_root.glob('**/SemRes_CT/pyproject.toml'))\n"
            "        if matches:\n"
            "            PROJECT_ROOT = matches[0].parent.resolve()\n"
            "        else:\n"
            "            archives = list(drive_root.glob('**/SemRes_CT.zip'))\n"
            "            if archives:\n"
            "                import shutil\n"
            "                shutil.unpack_archive(str(archives[0]), drive_root)\n"
            "                extracted = drive_root / 'SemRes_CT'\n"
            "                if is_project(extracted):\n"
            "                    PROJECT_ROOT = extracted.resolve()\n"
            "                elif is_project(drive_root):\n"
            "                    fallback = drive_root / 'SemRes_CT'\n"
            "                    fallback.mkdir(exist_ok=True)\n"
            "                    for item in list(drive_root.iterdir()):\n"
            "                        if item.name in {'SemRes_CT', 'SemRes_CT.zip', 'SemRes_CT_artifacts'}:\n"
            "                            continue\n"
            "                        if item.name.startswith('.') and item.name != '.gitignore':\n"
            "                            continue\n"
            "                        target = fallback / item.name\n"
            "                        if not target.exists():\n"
            "                            shutil.move(str(item), str(target))\n"
            "                    if is_project(fallback):\n"
            "                        PROJECT_ROOT = fallback.resolve()\n"
            "    except (ImportError, ModuleNotFoundError):\n"
            "        pass\n"
            "\n"
            "if PROJECT_ROOT is None:\n"
            "    raise FileNotFoundError(\n"
            "        'The Colab runtime cannot access the SemRes_CT project folder. '\n"
            "        'Place SemRes_CT.zip or the complete SemRes_CT folder in Google Drive, '\n"
            "        'reconnect, and run this cell again.'\n"
            "    )\n"
            "\n"
            "os.chdir(PROJECT_ROOT)\n"
            "subprocess.run([sys.executable, '-m', 'pip', 'install', '-e', '.[dev,metrics]'], check=True)\n"
            "print('Project:', PROJECT_ROOT)"
        ),
        code_cell(
            "import torch\n"
            "GPU_AVAILABLE = torch.cuda.is_available()\n"
            "if GPU_AVAILABLE:\n"
            "    properties = torch.cuda.get_device_properties(0)\n"
            "    print('GPU:', torch.cuda.get_device_name(0))\n"
            "    print('Memory GiB:', round(properties.total_memory / 2**30, 2))\n"
            "    if properties.total_memory < 14 * 2**30:\n"
            "        print('Warning: configurations target an approximately 15 GiB T4.')\n"
            "else:\n"
            "    print('No GPU detected. CPU validation will run; training remains disabled.')"
        ),
        markdown_cell("## 2. Run controls"),
        code_cell(
            "# Change these switches when resuming a partially completed study.\n"
            "RAW_DATA = PROJECT_ROOT / 'data/raw/xlcost.jsonl'\n"
            "PAIRED_DATA = PROJECT_ROOT / 'data/processed/multilingual.jsonl'\n"
            "STRUCTURED_DATA = PROJECT_ROOT / 'data/processed/multilingual_structured.jsonl'\n"
            "RUN_CPU_TESTS = True\n"
            "RUN_DATA_DOWNLOAD = not RAW_DATA.exists()\n"
            "RUN_DATA_PREPARATION = RAW_DATA.exists() and not PAIRED_DATA.exists()\n"
            "RUN_STRUCTURE_EXTRACTION = PAIRED_DATA.exists() and not STRUCTURED_DATA.exists()\n"
            "RUN_GPU_EXPERIMENTS = GPU_AVAILABLE\n"
            "GPU_QUEUE_MAX_RUNS = None      # Set to an integer to run a resumable chunk.\n"
            "GPU_CONTINUE_ON_FAILURE = False\n"
            "RUN_EXECUTION_EVAL = False     # Executes untrusted code; enable only in isolation.\n"
            "RUN_STATISTICS = RUN_GPU_EXPERIMENTS and GPU_QUEUE_MAX_RUNS is None\n"
            "RUN_PAPER_ARTIFACTS = True\n"
            "print({\n"
            "    'tests': RUN_CPU_TESTS,\n"
            "    'download': RUN_DATA_DOWNLOAD,\n"
            "    'prepare': RUN_DATA_PREPARATION,\n"
            "    'extract': RUN_STRUCTURE_EXTRACTION,\n"
            "    'train': RUN_GPU_EXPERIMENTS,\n"
            "    'gpu_queue_max_runs': GPU_QUEUE_MAX_RUNS,\n"
            "    'execution_eval': RUN_EXECUTION_EVAL,\n"
            "    'statistics': RUN_STATISTICS,\n"
            "})"
        ),
        markdown_cell("## 3. CPU validation"),
        code_cell(
            "if RUN_CPU_TESTS:\n"
            "    subprocess.run([sys.executable, '-m', 'pytest'], check=True)"
        ),
        markdown_cell("## 4. Problem-disjoint multilingual dataset"),
        code_cell(
            "if RUN_DATA_DOWNLOAD:\n"
            "    subprocess.run([sys.executable, 'scripts/download_datasets.py'], check=True)\n"
            "    RUN_DATA_PREPARATION = True\n"
            "if RUN_DATA_PREPARATION:\n"
            "    subprocess.run([\n"
            "        sys.executable, 'scripts/prepare_splits.py',\n"
            "        '--input', str(RAW_DATA), '--output', str(PAIRED_DATA),\n"
            "    ], check=True)\n"
            "    RUN_STRUCTURE_EXTRACTION = True\n"
            "else:\n"
            "    print('Dataset preparation skipped. Raw:', RAW_DATA.exists(), "
            "'paired:', PAIRED_DATA.exists())"
        ),
        markdown_cell("## 5. Source-side semantic structures"),
        code_cell(
            "if RUN_STRUCTURE_EXTRACTION:\n"
            "    subprocess.run([\n"
            "        sys.executable, 'scripts/extract_structures.py',\n"
            "        '--input', str(PAIRED_DATA), '--output', str(STRUCTURED_DATA),\n"
            "    ], check=True)\n"
            "if STRUCTURED_DATA.exists():\n"
            "    subprocess.run([\n"
            "        sys.executable, 'scripts/validate_dataset.py', '--input', str(STRUCTURED_DATA)\n"
            "    ], check=True)\n"
            "else:\n"
            "    print('Structure extraction pending until verified raw data is available.')"
        ),
        markdown_cell("## 6. Registered GPU experiments"),
        code_cell(
            "subprocess.run([\n"
            "    sys.executable, 'scripts/generate_experiment_configs.py', '--clean'\n"
            "], check=True)\n"
            "preflight_command = [sys.executable, 'scripts/preflight.py', '--project-root', str(PROJECT_ROOT)]\n"
            "if RUN_GPU_EXPERIMENTS:\n"
            "    preflight_command.append('--require-gpu')\n"
            "subprocess.run(preflight_command, check=True)\n"
            "\n"
            "if RUN_GPU_EXPERIMENTS:\n"
            "    assert GPU_AVAILABLE, 'Enable a GPU runtime before training.'\n"
            "    train_script = PROJECT_ROOT / 'scripts/train.py'\n"
            "    if not train_script.exists():\n"
            "        raise RuntimeError(\n"
            "            'The GPU training runner has not yet been implemented. Do not treat this '\n"
            "            'repository scaffold as completed experimental software.'\n"
            "        )\n"
            "    queue_command = [\n"
            "        sys.executable, 'scripts/run_experiment_queue.py',\n"
            "        '--config-dir', 'configs/experiments/generated',\n"
            "        '--project-root', str(PROJECT_ROOT),\n"
            "    ]\n"
            "    if GPU_QUEUE_MAX_RUNS is not None:\n"
            "        queue_command.extend(['--max-runs', str(GPU_QUEUE_MAX_RUNS)])\n"
            "    if GPU_CONTINUE_ON_FAILURE:\n"
            "        queue_command.append('--continue-on-failure')\n"
            "    subprocess.run(queue_command, check=True)\n"
            "else:\n"
            "    print('GPU experiments deferred because this runtime has no GPU.')"
        ),
        markdown_cell("## 7. Optional execution evaluation"),
        code_cell(
            "if RUN_EXECUTION_EVAL:\n"
            "    prediction_files = sorted((PROJECT_ROOT / 'predictions').glob('*.jsonl'))\n"
            "    for prediction_file in prediction_files:\n"
            "        output = PROJECT_ROOT / 'results/execution' / prediction_file.name\n"
            "        subprocess.run([\n"
            "            sys.executable, 'scripts/evaluate_execution.py',\n"
            "            '--input', str(prediction_file),\n"
            "            '--output', str(output),\n"
            "            '--allow-untrusted-code',\n"
            "        ], check=True)\n"
            "else:\n"
            "    print('Execution evaluation is opt-in and remains disabled by default.')"
        ),
        markdown_cell("## 8. Statistical analysis"),
        code_cell(
            "if RUN_STATISTICS:\n"
            "    subprocess.run([sys.executable, 'scripts/run_statistics.py'], check=True)\n"
            "else:\n"
            "    print('Statistics remain pending until real experiment outputs exist.')"
        ),
        markdown_cell("## 9. Tables and paper"),
        code_cell(
            "if RUN_PAPER_ARTIFACTS:\n"
            "    subprocess.run([sys.executable, 'scripts/generate_tables.py'], check=True)\n"
            "    subprocess.run([sys.executable, 'scripts/compile_paper.py'], check=True)"
        ),
        markdown_cell("## 10. Final integrity report"),
        code_cell(
            "subprocess.run([sys.executable, 'scripts/generate_monitor.py', '--project-root', str(PROJECT_ROOT)], check=True)\n"
            "audit_command = [sys.executable, 'scripts/final_audit.py', '--project-root', str(PROJECT_ROOT)]\n"
            "strict_audit = RUN_GPU_EXPERIMENTS and GPU_QUEUE_MAX_RUNS is None\n"
            "if strict_audit:\n"
            "    audit_command.append('--strict')\n"
            "subprocess.run(audit_command, check=strict_audit)\n"
            "required = [\n"
            "    PROJECT_ROOT / 'data/splits/problem_splits.json',\n"
            "    STRUCTURED_DATA,\n"
            "    PROJECT_ROOT / 'experiments/registry.csv',\n"
            "    PROJECT_ROOT / 'paper/main.pdf',\n"
            "]\n"
            "status = {str(path.relative_to(PROJECT_ROOT)): path.exists() for path in required}\n"
            "print(json.dumps(status, indent=2))\n"
            "if RUN_GPU_EXPERIMENTS:\n"
            "    assert all(status.values()), 'A required research artifact is missing.'\n"
            "print('Notebook completed. Pending values remain pending until real GPU runs finish.')"
        ),
        markdown_cell("## 11. Portable artifact bundle"),
        code_cell(
            "artifact_command = [\n"
            "    sys.executable, 'scripts/package_artifacts.py',\n"
            "    '--project-root', str(PROJECT_ROOT),\n"
            "]\n"
            "drive_artifact_dir = Path('/content/drive/MyDrive/SemRes_CT_artifacts')\n"
            "if drive_artifact_dir.parent.exists():\n"
            "    artifact_command.extend(['--copy-to', str(drive_artifact_dir)])\n"
            "subprocess.run(artifact_command, check=True)"
        ),
    ]
    notebook = {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "T4", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    target = root / "notebooks" / "SemRes_CT.ipynb"
    target.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
    print(f"Wrote {target}")


if __name__ == "__main__":
    main()
