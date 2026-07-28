from __future__ import annotations

from collections.abc import Sequence


def align_offsets_to_spans(
    offsets: Sequence[Sequence[int]], spans: Sequence[Sequence[int]]
) -> list[int]:
    """Map each tokenizer offset to the narrowest overlapping source span."""
    mapping: list[int] = []
    for offset in offsets:
        start, end = int(offset[0]), int(offset[1])
        if start == end:
            mapping.append(-1)
            continue
        matches = [
            (index, int(span[1]) - int(span[0]))
            for index, span in enumerate(spans)
            if max(start, int(span[0])) < min(end, int(span[1]))
        ]
        mapping.append(min(matches, key=lambda item: item[1])[0] if matches else -1)
    return mapping


def node_spans(nodes: Sequence[dict]) -> list[list[int]]:
    spans = []
    for node in nodes:
        span = node.get("span")
        if not isinstance(span, list) or len(span) != 2:
            spans.append([-1, -1])
        else:
            spans.append([int(span[0]), int(span[1])])
    return spans

