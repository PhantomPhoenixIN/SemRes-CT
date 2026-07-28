import torch

from semres_ct.data.alignment import align_offsets_to_spans
from semres_ct.data.collation import StructuredCollator
from semres_ct.parsing.structures import extract_structures


class CharacterTokenizer:
    pad_token_id = 0

    def __call__(
        self,
        texts=None,
        *,
        text_target=None,
        max_length,
        padding,
        truncation,
        return_tensors,
        return_offsets_mapping=False,
    ):
        values = text_target if text_target is not None else texts
        encoded = [[ord(character) % 127 + 1 for character in value[:max_length]] for value in values]
        width = max(len(row) for row in encoded)
        input_ids = [row + [0] * (width - len(row)) for row in encoded]
        result = {
            "input_ids": torch.tensor(input_ids),
            "attention_mask": torch.tensor(
                [[1] * len(row) + [0] * (width - len(row)) for row in encoded]
            ),
        }
        if return_offsets_mapping:
            result["offset_mapping"] = torch.tensor(
                [
                    [[index, index + 1] for index in range(len(row))]
                    + [[0, 0]] * (width - len(row))
                    for row in encoded
                ]
            )
        return result


def _row(example_id: str, code: str):
    structure = extract_structures(code, "python")
    return {
        "example_id": example_id,
        "problem_id": example_id,
        "source_language": "python",
        "target_language": "java",
        "source_code": code,
        "target_code": "return 1;",
        "statement_spans": structure.statement_spans,
        "cfg_nodes": structure.cfg_nodes,
        "cfg_edges": structure.cfg_edges,
        "dfg_nodes": structure.dfg_nodes,
        "dfg_edges": structure.dfg_edges,
    }


def test_offset_alignment_prefers_narrowest_span() -> None:
    assert align_offsets_to_spans([[0, 1], [2, 3], [0, 0]], [[0, 4], [2, 3]]) == [0, 1, -1]


def test_collator_builds_globally_indexed_graph_batch() -> None:
    rows = [_row("a", "x = 1\nreturn x\n"), _row("b", "y = 2\nreturn y\n")]
    batch = StructuredCollator(CharacterTokenizer(), 128, 32)(rows)
    assert batch["input_ids"].shape[0] == 2
    assert batch["structures"]["cfg"]["node_count"] == sum(len(row["cfg_nodes"]) for row in rows)
    second_mapping = batch["structures"]["cfg"]["token_to_node"][1]
    assert second_mapping[second_mapping >= 0].min() >= len(rows[0]["cfg_nodes"])
    assert batch["labels"].shape[0] == 2

