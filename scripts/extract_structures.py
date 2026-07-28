from __future__ import annotations

import argparse
import json
from pathlib import Path

from semres_ct.parsing.structures import extract_structures


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cache = {}
    count = 0
    with args.input.open(encoding="utf-8") as source, args.output.open(
        "w", encoding="utf-8", newline="\n"
    ) as destination:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            key = (row["problem_id"], row["source_language"], row["source_code"])
            structure = cache.get(key)
            if structure is None:
                structure = extract_structures(row["source_code"], row["source_language"])
                cache[key] = structure
            row.update(
                statement_spans=structure.statement_spans,
                cfg_nodes=structure.cfg_nodes,
                cfg_edges=structure.cfg_edges,
                dfg_nodes=structure.dfg_nodes,
                dfg_edges=structure.dfg_edges,
                parser_success=structure.parser_success,
                cfg_success=structure.cfg_success,
                dfg_success=structure.dfg_success,
                extraction_errors=structure.errors,
                parser_error_count=structure.parser_error_count,
                extraction_backend=structure.extraction_backend,
            )
            destination.write(json.dumps(row, ensure_ascii=True) + "\n")
            count += 1
            if count % 5000 == 0:
                print(f"Processed {count} examples ({len(cache)} unique source programs)")
    print(f"Wrote structures for {count} examples ({len(cache)} unique source programs)")


if __name__ == "__main__":
    main()
