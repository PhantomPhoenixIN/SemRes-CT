from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from semres_ct.data.alignment import align_offsets_to_spans, node_spans

CFG_RELATIONS = {
    "next": 0,
    "true_branch": 1,
    "false_branch": 2,
    "loop_body": 3,
    "loop_back": 4,
    "break": 5,
    "continue": 6,
    "return": 7,
    "exception": 8,
}
DFG_RELATIONS = {
    "defined_by": 9,
    "used_by": 10,
    "computed_from": 11,
    "last_write": 12,
    "last_use": 13,
    "parameter_flow": 14,
    "return_flow": 15,
}


@dataclass
class StructuredCollator:
    tokenizer: Any
    max_source_length: int = 512
    max_target_length: int = 512

    @staticmethod
    def _prompt(row: dict[str, Any]) -> str:
        source = row["source_language"].upper()
        target = row["target_language"].upper()
        return f"<SRC_{source}> <TGT_{target}> {row['source_code']}"

    def _graph_batch(
        self,
        rows: list[dict[str, Any]],
        offsets: list[list[list[int]]],
        prefix_lengths: list[int],
        name: str,
        relations: dict[str, int],
    ) -> dict[str, torch.Tensor | int]:
        mappings: list[list[int]] = []
        edge_sources: list[int] = []
        edge_targets: list[int] = []
        edge_types: list[int] = []
        node_offset = 0
        for row, row_offsets, prefix_length in zip(rows, offsets, prefix_lengths, strict=True):
            nodes = row.get(f"{name}_nodes", [])
            shifted_spans = [
                [start + prefix_length, end + prefix_length]
                for start, end in node_spans(nodes)
            ]
            local_mapping = align_offsets_to_spans(row_offsets, shifted_spans)
            mappings.append(
                [index + node_offset if index >= 0 else -1 for index in local_mapping]
            )
            for edge in row.get(f"{name}_edges", []):
                source = int(edge["source"])
                target = int(edge["target"])
                if 0 <= source < len(nodes) and 0 <= target < len(nodes):
                    edge_sources.append(source + node_offset)
                    edge_targets.append(target + node_offset)
                    edge_types.append(relations.get(str(edge["type"]), 0))
            node_offset += len(nodes)
        edge_index = (
            torch.tensor([edge_sources, edge_targets], dtype=torch.long)
            if edge_sources
            else torch.empty((2, 0), dtype=torch.long)
        )
        return {
            "token_to_node": torch.tensor(mappings, dtype=torch.long),
            "edge_index": edge_index,
            "edge_type": torch.tensor(edge_types, dtype=torch.long),
            "node_count": node_offset,
        }

    def __call__(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        prompts = [self._prompt(row) for row in rows]
        prefixes = [
            f"<SRC_{row['source_language'].upper()}> "
            f"<TGT_{row['target_language'].upper()}> "
            for row in rows
        ]
        encoded = self.tokenizer(
            prompts,
            max_length=self.max_source_length,
            padding=True,
            truncation=True,
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        offsets = encoded.pop("offset_mapping").tolist()
        targets = self.tokenizer(
            text_target=[row["target_code"] for row in rows],
            max_length=self.max_target_length,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        labels = targets["input_ids"]
        labels[labels == self.tokenizer.pad_token_id] = -100
        prefix_lengths = [len(prefix) for prefix in prefixes]
        statement_mappings = []
        for row, row_offsets, prefix_length in zip(rows, offsets, prefix_lengths, strict=True):
            spans = [
                [int(start) + prefix_length, int(end) + prefix_length]
                for start, end in row.get("statement_spans", [])
            ]
            statement_mappings.append(align_offsets_to_spans(row_offsets, spans))
        return {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "labels": labels,
            "structures": {
                "token_to_statement": torch.tensor(statement_mappings, dtype=torch.long),
                "cfg": self._graph_batch(rows, offsets, prefix_lengths, "cfg", CFG_RELATIONS),
                "dfg": self._graph_batch(rows, offsets, prefix_lengths, "dfg", DFG_RELATIONS),
            },
            "metadata": [
                {
                    "example_id": row["example_id"],
                    "problem_id": row["problem_id"],
                    "target_code": row["target_code"],
                }
                for row in rows
            ],
        }

