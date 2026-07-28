from semres_ct.graphs.validation import validate_graph


def test_invalid_edge_is_reported() -> None:
    errors = validate_graph([{"id": 0}], [{"source": 0, "target": 2, "type": "next"}])
    assert errors == ["Edge 0 references an unknown node"]

