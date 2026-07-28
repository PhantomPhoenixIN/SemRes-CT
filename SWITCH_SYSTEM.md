# SemRes-CT System Handoff

Use this document after cloning the GitHub repository on a new machine.

Repository:

```bash
git clone https://github.com/PhantomPhoenixIN/SemRes-CT.git
cd SemRes-CT
```

## 1. Environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

Linux or WSL:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

Validate the checkout:

```bash
python -m pytest
python scripts/preflight.py --project-root .
```

## 2. Restore Large Local State

Git intentionally does not store raw datasets, processed datasets, checkpoints,
predictions, result JSON files, or artifact ZIPs.

If a portable artifact bundle exists from Colab or another machine, restore it:

```bash
python scripts/restore_artifacts.py path/to/semres_ct_artifacts_YYYYMMDDTHHMMSSZ.zip
```

Use `--overwrite` only when the incoming bundle should replace local monitor,
result, prediction, paper, registry, or checkpoint files.

If no artifact bundle exists, rebuild the data:

```bash
python scripts/download_datasets.py
python scripts/prepare_splits.py --input data/raw/xlcost.jsonl
python scripts/extract_structures.py --input data/processed/multilingual.jsonl --output data/processed/multilingual_structured.jsonl
python scripts/validate_dataset.py --input data/processed/multilingual_structured.jsonl
python scripts/generate_experiment_configs.py --clean
```

## 3. Resume-Safe GPU Runs

The queue is resumable. It skips completed experiments and resumes interrupted
experiments from `checkpoint-last.pt` when present.

For limited GPU time or low VRAM, run small chunks:

```bash
python scripts/run_experiment_queue.py --config-dir configs/experiments/generated --project-root . --max-runs 1
```

Repeat the same command later. Completed runs are skipped.

Monitor progress:

```bash
type experiments\queue_report.md
type experiments\progress\<experiment_id>.json
```

Linux or WSL:

```bash
cat experiments/queue_report.md
cat experiments/progress/<experiment_id>.json
```

## 4. RTX A4000 4 GB Notes

The 4 GB GPU is useful for smoke tests and very small chunks, but it is tighter
than a Colab T4. Prefer:

- CodeT5-small/debug runs first.
- `GPU_QUEUE_MAX_RUNS = 1` in `notebooks/SemRes_CT.ipynb`.
- Batch size 1 if a generated config runs out of memory.
- Source and target sequence lengths of 256 for pilot runs.
- Resume from checkpoints rather than restarting the queue.

For paper-quality runs, keep the generated configs unchanged unless the change
is explicitly recorded as a new experimental condition.

## 5. Single Notebook Path

The main notebook remains:

```text
notebooks/SemRes_CT.ipynb
```

It can bootstrap from either the complete project folder or `SemRes_CT.zip` in
Google Drive, but a normal Git clone plus restored artifacts is preferred on
the new system.

## 6. Completion Rules

Before updating the paper with results:

```bash
python scripts/final_audit.py --project-root .
python scripts/generate_monitor.py --project-root .
python scripts/generate_tables.py --project-root .
python scripts/compile_paper.py
```

Do not fabricate or estimate missing results. Keep unavailable values as
`Pending`.
