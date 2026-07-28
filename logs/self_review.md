# Self-review

## 2026-07-23 initial scaffold

- Confirmed the split is assigned by canonical problem ID before direction pairs.
- Confirmed examples explicitly store source, target, and direction.
- Confirmed target-side structures are absent from the model interface.
- Confirmed token-only fusion is an exact identity path.
- Confirmed graph extraction failures have explicit status and error fields.
- Confirmed paper tables contain only `Pending`, not synthetic values.
- Ran 11 CPU tests successfully and compiled all Python modules.
- Consolidated the workflow into one Colab-compatible notebook:
  `notebooks/SemRes_CT.ipynb`.
- Compiled the initial two-page paper scaffold with the direct `pdflatex`
  fallback because local `latexmk` lacks its Perl runtime.
- Executed the consolidated notebook from top to bottom in CPU validation mode;
  the executed notebook is preserved at `logs/SemRes_CT.executed.ipynb`.
- Uploaded a verified `SemRes_CT.zip` archive to connected Google Drive. The
  notebook can mount Drive and unpack this archive automatically.
- Downloaded and hash-verified the official XLCoST archive, produced 10,218
  complete three-language problem groups and 61,308 directed examples, and
  verified both problem-ID and exact-content split disjointness.
- Found and fixed C++ preprocessor-line detokenization; parser success improved
  from 0.3% to 90.4%. Java and Python parser success are 91.4% and 96.0%.
- Ran an authentic CodeT5-small A7 forward pass and one debug-only optimizer
  step. Then completed and resumed an isolated runner experiment covering
  checkpoints, predictions, metrics, manifests, and the registry.
- Pinned Transformers below 5 and Torch at 2.6 or newer after authentic model
  loading exposed tokenizer incompatibility and the CVE-2025-32434 safety gate.
- Added deterministic paper experiment queue generation. The current ablation
  matrix materializes 108 paper-eligible configs: all A0-A7 ablations for the
  representative directions and A0/A7 confirmation for all six directions, each
  with three seeds.
- Re-executed `notebooks/SemRes_CT.ipynb` in local CPU validation mode after
  queue integration. It passed tests, validated the structured dataset,
  regenerated configs, skipped GPU training because CUDA is unavailable locally,
  and rebuilt the pending-result PDF.
- Added an opt-in execution harness for prediction files. It executes standalone
  Java, Python, and C++ references/predictions with timeouts and reports only
  comparable stdout agreement; it is disabled by default and requires an
  explicit untrusted-code flag.
- Updated metric production and table aggregation for the full A0-A7 matrix.
  Future paper-eligible runs now include ablation metadata and per-problem
  exact-match scores for paired tests. The table generator reads real metrics
  when present and leaves missing cells as `Pending`.
- Hardened unattended training failure handling. `scripts/train.py` now moves
  failed runs out of `running`, writes `failure.json`, mirrors failure metadata
  to the metrics path, and updates `experiments/registry.csv` before re-raising
  the error for notebook visibility.
- Added `scripts/run_experiment_queue.py` for long Colab runs. It writes
  `experiments/queue_status.json` after every skip, completion, or failure,
  supports resume and bounded runs, and the single notebook now delegates the
  108-config GPU queue to this script.
- Exposed notebook controls `GPU_QUEUE_MAX_RUNS` and
  `GPU_CONTINUE_ON_FAILURE` so Colab sessions can run resumable chunks or
  diagnostic sweeps without editing scripts.
- Added `scripts/preflight.py` and wired it into the notebook. It records
  `experiments/preflight.json`, checks the structured dataset, split manifest,
  generated config count, optional GPU availability/memory, and execution-tool
  availability before the queue starts.
- Added `scripts/generate_monitor.py` and wired it into the notebook final
  integrity cell. It writes `MONITOR.md` and `experiments/monitor.json` from
  preflight, queue status, registry, results, predictions, and checkpoints.
- Added `scripts/final_audit.py` and wired it into the notebook final integrity
  cell. It writes `experiments/final_audit.md/json`, reports missing metrics,
  predictions, and checkpoints by generated experiment ID, and only allows a
  strict full-GPU notebook run to pass when every required artifact exists.
- Re-executed `notebooks/SemRes_CT.ipynb` locally in CPU validation mode after
  final-audit integration. The executed log is preserved at
  `logs/SemRes_CT.executed.ipynb`.
- Extended `scripts/run_statistics.py` from a single manually supplied pair to
  an automatic A0-versus-A7 scanner over `results/raw`. It pairs completed runs
  by direction and seed, writes JSON/CSV summaries under `results/statistics`,
  and is now called automatically by the notebook after a full GPU queue.
- Tightened `scripts/final_audit.py` so completion also requires the paired
  statistics JSON. The current local audit correctly reports
  `paired_statistics: false` because real GPU outputs do not exist yet.
- Re-executed `notebooks/SemRes_CT.ipynb` locally in CPU validation mode after
  automatic-statistics integration.
- Added `scripts/package_artifacts.py` and wired it into the notebook. Each run
  now creates a timestamped artifact ZIP with monitor/audit files, registry,
  executed notebook, generated paper outputs, metrics, predictions, execution
  reports, and statistics while excluding raw/processed datasets.
- Extended artifact packaging with `--copy-to`. In Colab, the notebook mirrors
  the bundle and manifest to `/content/drive/MyDrive/SemRes_CT_artifacts` when
  Drive is mounted, so outputs survive even if the project was unpacked under
  `/content`.
- Re-executed `notebooks/SemRes_CT.ipynb` locally in CPU validation mode after
  artifact-packaging integration; it produced a 13-file artifact bundle.
- Added `scripts/restore_artifacts.py` with path traversal protection, default
  skip-on-existing behavior, and explicit `--overwrite`. Documented the restore
  command in `README.md` and `CONTINUE.md` so future runs can ingest Colab
  artifact bundles before continuing analysis.
- Extended `scripts/run_experiment_queue.py` to write
  `experiments/queue_report.md` on every queue status update. The report shows
  queue status, completed/skipped/failed/pending counts, and example IDs, and
  artifact packaging now includes it when present.
- Final local resource audit found no CUDA device exposed to this terminal
  (`torch.cuda.is_available() == False`, device count 0) and no usable
  Jupyter/Colab server endpoint. `STATUS.txt` is therefore marked
  `EXTERNAL RESOURCE REQUIRED` rather than `COMPLETE`.
- GPU training, external validation, execution results, and final results remain
  pending and must not be represented as complete.
