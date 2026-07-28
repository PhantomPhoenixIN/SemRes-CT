from pathlib import Path

import yaml

from scripts.generate_experiment_configs import generate_configs


def test_generate_paper_experiment_queue(tmp_path: Path) -> None:
    matrix = tmp_path / "matrix.yaml"
    matrix.write_text(
        yaml.safe_dump(
            {
                "ablations": {
                    "A0": [],
                    "A1": ["statement"],
                    "A7": ["statement", "cfg", "dfg"],
                },
                "representative_directions": ["java_to_python", "cpp_to_java"],
                "confirmatory_directions": ["java_to_python", "python_to_cpp"],
                "seeds": [42, 123],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    paths = generate_configs(matrix, tmp_path / "generated")

    assert len(paths) == 20
    configs = [yaml.safe_load(path.read_text(encoding="utf-8")) for path in paths]
    ids = {config["experiment_id"] for config in configs}
    assert "stage1_java_to_python_a1_seed42" in ids
    assert "stage2_python_to_cpp_a7_seed123" in ids
    assert all(config["paper_eligible"] for config in configs)
    assert all(config["dataset_config"] == "configs/datasets/xlcost_multilingual.yaml" for config in configs)
