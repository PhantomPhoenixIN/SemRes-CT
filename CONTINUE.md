# Continue Prompt

Continue the active SemRes-CT goal autonomously from the current repository
state.

1. Read `STATUS.txt`, `README.md`, `logs/self_review.md`, and the latest
   experiment manifests before acting.
   If running on a newly switched machine, read `SWITCH_SYSTEM.md` first.
2. Inspect existing files and outputs; do not restart completed work.
3. Choose the highest-priority incomplete item that can be completed with
   currently available local, Google Drive, CPU, network, or GPU resources.
4. Implement it, test it, update `STATUS.txt`, and continue to the next item.
5. Execute `notebooks/SemRes_CT.ipynb` after meaningful pipeline changes.
   Diagnose failures, fix their root cause, and rerun from a clean kernel.
   If a Colab artifact bundle is available, restore it first with
   `python scripts/restore_artifacts.py <bundle.zip>` and use `--overwrite`
   only when the bundle should replace local monitor/result files.
6. Preserve problem-disjoint splitting across every language direction.
7. Never fabricate datasets, citations, metrics, experiment results, or paper
   claims. Keep unavailable results as `Pending`.
8. Preserve resumable checkpoints and avoid overwriting completed experiments.
9. Continue until the project is genuinely complete or progress requires a
   resource that is unavailable to the agent.

Completion means the real datasets, preprocessing, structural extraction,
training, evaluation, ablations, controls, statistical analyses, generated
artifacts, and final PDF have all been produced and verified.
