from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml


BASE_TRAINING = {
    "epochs": 10,
    "batch_size": 4,
    "gradient_accumulation": 8,
    "learning_rate": 0.00005,
    "warmup_ratio": 0.1,
    "max_source_length": 512,
    "max_target_length": 512,
    "precision": "fp16",
    "early_stopping_patience": 3,
}


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        value = yaml.safe_load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a mapping in {path}")
    return value


def _dump_yaml(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump(value, sort_keys=False)
    path.write_text(text, encoding="utf-8")


def _experiment(
    *,
    phase: str,
    direction: str,
    ablation_id: str,
    representations: list[str],
    seed: int,
) -> dict[str, Any]:
    return {
        "experiment_id": f"{phase}_{direction}_{ablation_id.lower()}_seed{seed}",
        "paper_eligible": True,
        "phase": phase,
        "dataset_config": "configs/datasets/xlcost_multilingual.yaml",
        "model_config": "configs/models/codet5_small.yaml",
        "direction": direction,
        "ablation": ablation_id,
        "representations": representations,
        "seed": seed,
        "training": dict(BASE_TRAINING),
    }


def generate_configs(
    matrix_path: Path,
    output_dir: Path,
    *,
    clean: bool = False,
) -> list[Path]:
    matrix = _load_yaml(matrix_path)
    ablations = matrix["ablations"]
    seeds = [int(seed) for seed in matrix["seeds"]]
    representative = list(matrix["representative_directions"])
    confirmatory = list(matrix["confirmatory_directions"])

    if clean and output_dir.exists():
        for path in output_dir.glob("*.yaml"):
            path.unlink()

    written: dict[str, Path] = {}
    for direction in representative:
        for ablation_id, representations in ablations.items():
            for seed in seeds:
                config = _experiment(
                    phase="stage1",
                    direction=direction,
                    ablation_id=ablation_id,
                    representations=list(representations or []),
                    seed=seed,
                )
                path = output_dir / f"{config['experiment_id']}.yaml"
                _dump_yaml(path, config)
                written[config["experiment_id"]] = path

    for direction in confirmatory:
        for ablation_id in ("A0", "A7"):
            for seed in seeds:
                config = _experiment(
                    phase="stage2",
                    direction=direction,
                    ablation_id=ablation_id,
                    representations=list(ablations[ablation_id] or []),
                    seed=seed,
                )
                path = output_dir / f"{config['experiment_id']}.yaml"
                _dump_yaml(path, config)
                written[config["experiment_id"]] = path

    return [written[key] for key in sorted(written)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the SemRes-CT paper experiment queue.")
    parser.add_argument("--matrix", type=Path, default=Path("configs/ablations/matrix.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("configs/experiments/generated"))
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()
    paths = generate_configs(args.matrix, args.output_dir, clean=args.clean)
    print(f"Wrote {len(paths)} experiment configs to {args.output_dir}")


if __name__ == "__main__":
    main()
