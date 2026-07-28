from __future__ import annotations

from typing import Any


def validate_graph(nodes: list[dict[str, Any]], edges: list[dict[str, Any]]) -> list[str]:
    errors: list[str] = []
    node_ids = {node.get("id") for node in nodes}
    if len(node_ids) != len(nodes) or None in node_ids:
        errors.append("Node IDs must be unique and non-null")
    for index, edge in enumerate(edges):
        if edge.get("source") not in node_ids or edge.get("target") not in node_ids:
            errors.append(f"Edge {index} references an unknown node")
        if not edge.get("type"):
            errors.append(f"Edge {index} has no relation type")
    return errors

