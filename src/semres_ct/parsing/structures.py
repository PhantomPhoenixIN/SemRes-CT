from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Iterable

from tree_sitter import Language, Node, Parser

LANGUAGES = {"java", "python", "cpp"}

_STATEMENT_TYPES = {
    "java": {
        "local_variable_declaration",
        "expression_statement",
        "if_statement",
        "for_statement",
        "enhanced_for_statement",
        "while_statement",
        "do_statement",
        "switch_expression",
        "return_statement",
        "throw_statement",
        "break_statement",
        "continue_statement",
        "try_statement",
        "synchronized_statement",
    },
    "python": {
        "expression_statement",
        "assignment",
        "augmented_assignment",
        "return_statement",
        "raise_statement",
        "assert_statement",
        "delete_statement",
        "pass_statement",
        "break_statement",
        "continue_statement",
        "if_statement",
        "for_statement",
        "while_statement",
        "try_statement",
        "with_statement",
        "import_statement",
        "import_from_statement",
        "global_statement",
        "nonlocal_statement",
    },
    "cpp": {
        "declaration",
        "expression_statement",
        "if_statement",
        "for_statement",
        "range_based_for_statement",
        "while_statement",
        "do_statement",
        "switch_statement",
        "return_statement",
        "throw_statement",
        "break_statement",
        "continue_statement",
        "try_statement",
    },
}

_CONTROL_TYPES = {
    "if_statement": "condition",
    "switch_expression": "condition",
    "switch_statement": "condition",
    "for_statement": "loop",
    "enhanced_for_statement": "loop",
    "range_based_for_statement": "loop",
    "while_statement": "loop",
    "do_statement": "loop",
    "try_statement": "exception",
}
_TERMINAL_TYPES = {
    "return_statement": "return",
    "throw_statement": "exception",
    "raise_statement": "exception",
    "break_statement": "break",
    "continue_statement": "continue",
}
_DEFINITION_PARENTS = {
    "assignment",
    "augmented_assignment",
    "variable_declarator",
    "init_declarator",
    "parameter",
    "formal_parameter",
    "typed_parameter",
    "default_parameter",
}
_IDENTIFIER = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
_ASSIGNMENT = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*=(?!=)")


@dataclass(frozen=True)
class StructuralRecord:
    statement_spans: list[list[int]]
    cfg_nodes: list[dict[str, Any]]
    cfg_edges: list[dict[str, Any]]
    dfg_nodes: list[dict[str, Any]]
    dfg_edges: list[dict[str, Any]]
    parser_success: bool
    cfg_success: bool
    dfg_success: bool
    errors: list[str]
    parser_error_count: int = 0
    extraction_backend: str = "tree-sitter"


@lru_cache(maxsize=3)
def _parser(language: str) -> Parser:
    if language == "java":
        import tree_sitter_java as grammar
    elif language == "python":
        import tree_sitter_python as grammar
    elif language == "cpp":
        import tree_sitter_cpp as grammar
    else:
        raise ValueError(f"Unsupported language: {language}")
    return Parser(Language(grammar.language()))


def _walk(node: Node) -> Iterable[Node]:
    yield node
    for child in node.named_children:
        yield from _walk(child)


def _char_offset(code_bytes: bytes, byte_offset: int) -> int:
    return len(code_bytes[:byte_offset].decode("utf-8", errors="replace"))


def _span(node: Node, code_bytes: bytes) -> tuple[int, int]:
    return _char_offset(code_bytes, node.start_byte), _char_offset(code_bytes, node.end_byte)


def _text(node: Node, code_bytes: bytes) -> str:
    return code_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace")


def _normalized_statement_type(node_type: str) -> str:
    if node_type in _CONTROL_TYPES:
        return _CONTROL_TYPES[node_type]
    if node_type in _TERMINAL_TYPES:
        return _TERMINAL_TYPES[node_type]
    if "declaration" in node_type:
        return "declaration"
    if "assignment" in node_type:
        return "assignment"
    if "import" in node_type:
        return "import"
    return "statement"


def _count_errors(root: Node) -> int:
    return sum(node.type == "ERROR" or node.is_missing for node in _walk(root))


def _direct_statement_nodes(root: Node, language: str) -> list[Node]:
    candidates = [node for node in _walk(root) if node.type in _STATEMENT_TYPES[language]]
    # Keep control statements and their body statements, but suppress wrappers with
    # exactly the same source span (common for Python assignment wrappers).
    unique: dict[tuple[int, int], Node] = {}
    for node in candidates:
        key = (node.start_byte, node.end_byte)
        existing = unique.get(key)
        if existing is None or node.type in _CONTROL_TYPES:
            unique[key] = node
    return sorted(unique.values(), key=lambda node: (node.start_byte, node.end_byte))


def _containing_statement(identifier: Node, statements: list[Node]) -> int:
    containing = [
        (index, statement.end_byte - statement.start_byte)
        for index, statement in enumerate(statements)
        if statement.start_byte <= identifier.start_byte
        and identifier.end_byte <= statement.end_byte
    ]
    return min(containing, key=lambda item: item[1])[0] if containing else -1


def _is_descendant(node: Node, ancestor: Node | None) -> bool:
    return ancestor is not None and ancestor.start_byte <= node.start_byte and node.end_byte <= ancestor.end_byte


def _is_definition(identifier: Node) -> bool:
    parent = identifier.parent
    if parent is None or parent.type not in _DEFINITION_PARENTS:
        return False
    for field in ("left", "name", "declarator", "pattern"):
        candidate = parent.child_by_field_name(field)
        if _is_descendant(identifier, candidate):
            return True
    # Parameter grammar nodes often expose the identifier without a stable field.
    return "parameter" in parent.type


def _build_cfg(statements: list[Node], code_bytes: bytes) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    nodes = [
        {
            "id": index,
            "type": _normalized_statement_type(node.type),
            "ast_type": node.type,
            "span": list(_span(node, code_bytes)),
            "text": _text(node, code_bytes).strip(),
        }
        for index, node in enumerate(statements)
    ]
    edges: list[dict[str, Any]] = []
    edge_keys: set[tuple[int, int, str]] = set()

    def add(source: int, target: int, relation: str) -> None:
        key = (source, target, relation)
        if source != target and key not in edge_keys:
            edge_keys.add(key)
            edges.append({"source": source, "target": target, "type": relation})

    for index in range(len(statements) - 1):
        if statements[index].type not in _TERMINAL_TYPES:
            add(index, index + 1, "next")

    for control_index, control in enumerate(statements):
        if control.type not in _CONTROL_TYPES:
            continue
        nested = [
            index
            for index, candidate in enumerate(statements)
            if index != control_index
            and control.start_byte <= candidate.start_byte
            and candidate.end_byte <= control.end_byte
        ]
        if nested:
            relation = "loop_body" if _CONTROL_TYPES[control.type] == "loop" else "true_branch"
            add(control_index, nested[0], relation)
            if relation == "loop_body":
                add(nested[-1], control_index, "loop_back")
        after = next(
            (
                index
                for index, candidate in enumerate(statements)
                if candidate.start_byte >= control.end_byte
            ),
            None,
        )
        if after is not None and _CONTROL_TYPES[control.type] == "condition":
            add(control_index, after, "false_branch")
    return nodes, edges


def _build_dfg(
    root: Node, statements: list[Node], code_bytes: bytes
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    identifiers = [node for node in _walk(root) if node.type in {"identifier", "field_identifier"}]
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    last_definition: dict[str, int] = {}
    last_use: dict[str, int] = {}
    for identifier in identifiers:
        name = _text(identifier, code_bytes)
        role = "definition" if _is_definition(identifier) else "use"
        node_id = len(nodes)
        nodes.append(
            {
                "id": node_id,
                "statement_id": _containing_statement(identifier, statements),
                "name": name,
                "role": role,
                "span": list(_span(identifier, code_bytes)),
            }
        )
        if role == "use":
            if name in last_definition:
                edges.append(
                    {"source": last_definition[name], "target": node_id, "type": "defined_by"}
                )
            if name in last_use:
                edges.append({"source": last_use[name], "target": node_id, "type": "last_use"})
            last_use[name] = node_id
        else:
            if name in last_definition:
                edges.append(
                    {"source": last_definition[name], "target": node_id, "type": "last_write"}
                )
            last_definition[name] = node_id
    return nodes, edges


def _fallback(code: str, language: str, reason: str) -> StructuralRecord:
    statements: list[tuple[int, int, str]] = []
    offset = 0
    for line in code.splitlines(keepends=True):
        stripped = line.strip()
        if stripped and stripped not in {"{", "}"}:
            statements.append((offset, offset + len(line), stripped))
        offset += len(line)
    cfg_nodes = [
        {"id": index, "type": "statement", "span": [start, end], "text": text}
        for index, (start, end, text) in enumerate(statements)
    ]
    cfg_edges = [
        {"source": index, "target": index + 1, "type": "next"}
        for index in range(max(0, len(statements) - 1))
    ]
    dfg_nodes: list[dict[str, Any]] = []
    dfg_edges: list[dict[str, Any]] = []
    last_definition: dict[str, int] = {}
    for statement_id, (start, _, text) in enumerate(statements):
        definitions = set(_ASSIGNMENT.findall(text))
        for match in _IDENTIFIER.finditer(text):
            name = match.group()
            node_id = len(dfg_nodes)
            role = "definition" if name in definitions else "use"
            dfg_nodes.append(
                {
                    "id": node_id,
                    "statement_id": statement_id,
                    "name": name,
                    "role": role,
                    "span": [start + match.start(), start + match.end()],
                }
            )
            if role == "use" and name in last_definition:
                dfg_edges.append(
                    {"source": last_definition[name], "target": node_id, "type": "defined_by"}
                )
            if role == "definition":
                last_definition[name] = node_id
    return StructuralRecord(
        statement_spans=[[start, end] for start, end, _ in statements],
        cfg_nodes=cfg_nodes,
        cfg_edges=cfg_edges,
        dfg_nodes=dfg_nodes,
        dfg_edges=dfg_edges,
        parser_success=False,
        cfg_success=bool(cfg_nodes),
        dfg_success=bool(dfg_nodes),
        errors=[f"Tree-sitter unavailable or failed: {reason}; used explicit fallback"],
        extraction_backend="fallback",
    )


def extract_structures(code: str, language: str) -> StructuralRecord:
    if language not in LANGUAGES:
        raise ValueError(f"Unsupported language: {language}")
    if not code.strip():
        return StructuralRecord([], [], [], [], [], False, False, False, ["Empty source code"])
    try:
        code_bytes = code.encode("utf-8")
        tree = _parser(language).parse(code_bytes)
        statements = _direct_statement_nodes(tree.root_node, language)
        cfg_nodes, cfg_edges = _build_cfg(statements, code_bytes)
        dfg_nodes, dfg_edges = _build_dfg(tree.root_node, statements, code_bytes)
        error_count = _count_errors(tree.root_node)
        errors = [f"Parser recovered from {error_count} syntax error node(s)"] if error_count else []
        return StructuralRecord(
            statement_spans=[list(_span(node, code_bytes)) for node in statements],
            cfg_nodes=cfg_nodes,
            cfg_edges=cfg_edges,
            dfg_nodes=dfg_nodes,
            dfg_edges=dfg_edges,
            parser_success=not tree.root_node.has_error,
            cfg_success=bool(cfg_nodes),
            dfg_success=bool(dfg_nodes),
            errors=errors,
            parser_error_count=error_count,
        )
    except Exception as error:  # pragma: no cover - exercised only for broken installations
        return _fallback(code, language, f"{type(error).__name__}: {error}")

