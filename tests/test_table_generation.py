import json
from pathlib import Path

import yaml

from scripts.generate_tables import write_aggregate_csv, write_main_results_table


def test_table_generation_uses_matrix_and_pending_values(tmp_path: Path) -> None:
    matrix = tmp_path / "matrix.yaml"
    matrix.write_text(
        yaml.safe_dump(
            {
                "ablations": {"A0": [], "A7": ["statement", "cfg", "dfg"]},
                "confirmatory_directions": ["java_to_python", "python_to_java"],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    results = tmp_path / "results"
    results.mkdir()
    (results / "a0.json").write_text(
        json.dumps(
            {
                "paper_eligible": True,
                "ablation": "A0",
                "direction": "java_to_python",
                "exact_match": 0.25,
            }
        ),
        encoding="utf-8",
    )

    table = tmp_path / "main_results.tex"
    aggregate = tmp_path / "main_results.csv"
    write_main_results_table(matrix, results, table)
    write_aggregate_csv(matrix, results, aggregate)

    table_text = table.read_text(encoding="utf-8")
    csv_text = aggregate.read_text(encoding="utf-8")
    assert "A0 & 25.00 & Pending" in table_text
    assert "A7 & Pending & Pending" in table_text
    assert "A0,java_to_python,1,0.25," in csv_text
