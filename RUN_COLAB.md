# Running the SemRes-CT Notebook on Colab T4

Use this when the local workspace is ready but GPU results are still pending.

## Goal

Run the single notebook:

`notebooks/SemRes_CT.ipynb`

The notebook should execute the full resumable GPU queue and package the
returned artifacts. Do not edit result files manually.

## Before Running

1. Put the complete `SemRes_CT` folder, or the latest `SemRes_CT.zip`, in
   Google Drive.
2. Open `notebooks/SemRes_CT.ipynb` in Colab.
3. Select a GPU runtime:
   `Runtime` -> `Change runtime type` -> `T4 GPU`.
4. Run all cells from a fresh runtime.
5. Allow Google Drive mounting when prompted.

## Important Notebook Controls

Inside the notebook, keep these defaults for the full paper run:

```python
RUN_GPU_EXPERIMENTS = GPU_AVAILABLE
GPU_QUEUE_MAX_RUNS = None
GPU_CONTINUE_ON_FAILURE = False
RUN_EXECUTION_EVAL = False
RUN_STATISTICS = RUN_GPU_EXPERIMENTS and GPU_QUEUE_MAX_RUNS is None
```

If Colab disconnects, reconnect and rerun the notebook. The queue is resumable
and should skip completed experiment items.

When GPU units are limited, set `GPU_QUEUE_MAX_RUNS = 1` or `2`, run the
notebook, then rerun later with the same value. Completed experiments are
skipped automatically, and interrupted experiments resume from
`checkpoint-last.pt` when that file exists.

For interrupted sessions, inspect:

- `experiments/queue_report.md` for the active or pending experiment.
- `experiments/progress/<experiment_id>.json` for the last checkpointed stage.
- `checkpoints/<experiment_id>/checkpoint-last.pt` for the restart point.

Portable artifact bundles now include queue status, progress files, running
experiment manifests, and checkpoints so partial work can be restored before
the next run.

## What to Monitor

Check these files after the run:

- `MONITOR.md`
- `experiments/queue_report.md`
- `experiments/final_audit.md`

The project is ready for final analysis only when the monitor no longer says
`WAITING_FOR_GPU_RESULTS` and the final audit reports complete.

## Artifact to Return

At the end, the notebook packages artifacts under:

`/content/drive/MyDrive/SemRes_CT_artifacts`

Return the newest file named like:

`semres_ct_artifacts_*.zip`

Once that ZIP is back in this workspace, restore it with:

```powershell
python scripts\restore_artifacts.py path\to\semres_ct_artifacts_*.zip
```

Then continue with:

```powershell
python scripts\final_audit.py
python scripts\generate_tables.py
python scripts\compile_paper.py
```
