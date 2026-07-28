from semres_ct.parsing.structures import extract_structures


def test_dfg_tracks_definition_to_use() -> None:
    result = extract_structures("x = 1\ny = x\n", "python")
    assert result.dfg_success
    assert any(edge["type"] == "defined_by" for edge in result.dfg_edges)

