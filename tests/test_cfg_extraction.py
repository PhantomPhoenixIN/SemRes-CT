from semres_ct.graphs.validation import validate_graph
from semres_ct.parsing.structures import extract_structures


def test_cfg_edges_reference_existing_nodes() -> None:
    result = extract_structures("x = 1\nif x:\n    x = 2\nreturn x\n", "python")
    assert result.cfg_success
    assert result.extraction_backend == "tree-sitter"
    assert not validate_graph(result.cfg_nodes, result.cfg_edges)


def test_all_language_parsers_accept_complete_functions() -> None:
    samples = {
        "python": "def f(x):\n    y = x + 1\n    return y\n",
        "java": "class A { int f(int x) { int y = x + 1; return y; } }",
        "cpp": "int f(int x) { int y = x + 1; return y; }",
    }
    for language, source in samples.items():
        result = extract_structures(source, language)
        assert result.parser_success, (language, result.errors)
        assert result.cfg_nodes
        assert result.dfg_nodes
