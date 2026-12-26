"""Tree-sitter source locations and syntax-aware chunks."""
import ast
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from hashlib import sha256
import re

from .contracts import Code
from .repository import Source

CHUNK_LINES = 60
DEFINITIONS = {
    "function_definition", "function_declaration", "function_item", "method_definition",
    "method_declaration", "constructor_declaration", "local_function_statement",
    "class_definition", "class_declaration", "struct_item", "struct_specifier",
    "interface_declaration", "enum_declaration", "trait_item", "type_spec",
}
IMPORTS = {
    "import_statement", "import_from_statement", "import_declaration", "import_spec",
    "preproc_include", "use_declaration", "mod_item",
}
IDENTIFIERS = {
    "identifier", "type_identifier", "field_identifier", "property_identifier",
    "shorthand_property_identifier", "namespace_identifier", "tag_name", "class_name",
}
IMPORT_TARGET = re.compile(r"""(?:\bfrom\s+|\bimport\s+|\buse\s+|#\s*include\s*|\brequire\s*\()\s*['"<]?([\w@./:-]+)""")


@dataclass(frozen=True)
class Symbol:
    name: str
    kind: str
    path: str
    start_line: int
    end_line: int


@dataclass(frozen=True)
class CodeChunk:
    id: str
    citation: Code
    language: str
    text: str
    symbols: tuple[Symbol, ...]
    identifiers: tuple[str, ...]

    @property
    def keywords(self) -> str:
        return " ".join((
            self.language, self.citation.path,
            *(symbol.name for symbol in self.symbols), *self.identifiers,
        ))


@dataclass
class ParsedSource:
    source: Source
    parser: str
    malformed: bool
    symbols: list[Symbol]
    chunks: list[CodeChunk]


def _span(node):
    end = node.end_point.row + bool(node.end_point.column)
    return node.start_point.row + 1, max(node.start_point.row + 1, end)


def _tree_facts(parser, source):
    node = parser.parse(source.data).root_node
    symbols = []
    identifiers = []
    boundaries = set()
    stack = [(child, True) for child in reversed(node.named_children)]
    while stack:
        current, boundary = stack.pop()
        if current.type in {"comment", "line_comment", "block_comment"}:
            continue
        start, end = _span(current)
        if boundary:
            boundaries.add(start)
        if current.type in DEFINITIONS:
            name = current.child_by_field_name("name")
            if name is None:
                name = current.child_by_field_name("declarator")
                while name is not None and name.type not in IDENTIFIERS:
                    name = name.child_by_field_name("declarator")
            if name is not None and name.type in IDENTIFIERS:
                symbols.append(Symbol(name.text.decode(), current.type, source.path, start, end))
        if current.type in IMPORTS or current.type == "call_expression":
            fragment = current.text[:256].decode("utf-8", errors="ignore")
            if current.type in IMPORTS or fragment.startswith("require("):
                for match in IMPORT_TARGET.finditer(fragment):
                    symbols.append(Symbol(match[1], "import", source.path, start, end))
        if source.language == "sql":
            if current.type == "keyword_references":
                symbols.append(Symbol("foreign_key", "sql_feature", source.path, start, end))
            if current.type == "index_fields":
                fields = [child for child in current.named_children if child.type == "field"]
                if len(fields) >= 2:
                    symbols.append(Symbol("composite_index", "sql_feature", source.path, start, end))
            if current.type.startswith("keyword_"):
                identifiers.append((start, current.type.removeprefix("keyword_")))
        if current.type in IDENTIFIERS and current.text:
            identifiers.append((start, current.text.decode()))
        split_children = boundary and end - start + 1 > CHUNK_LINES
        stack.extend((child, split_children) for child in reversed(current.named_children))
    return symbols, identifiers, boundaries, node.has_error


def _python_facts(source):
    try:
        root = ast.parse(source.data.decode())
    except (SyntaxError, RecursionError, ValueError):
        return [], [], set(), True
    symbols = []
    names = []
    boundaries = {node.lineno for node in root.body}
    for node in ast.walk(root):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            start = min((decorator.lineno for decorator in node.decorator_list), default=node.lineno)
            symbols.append(Symbol(node.name, type(node).__name__, source.path, start, node.end_lineno))
            if node.end_lineno - start >= CHUNK_LINES:
                boundaries.update(child.lineno for child in node.body)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            targets = [alias.name for alias in node.names] if isinstance(node, ast.Import) else [node.module]
            symbols.extend(Symbol(name, "import", source.path, node.lineno, node.end_lineno)
                           for name in targets if name)
        elif isinstance(node, ast.Name):
            names.append((node.lineno, node.id))
        elif isinstance(node, ast.Attribute):
            names.append((node.lineno, node.attr))
    return symbols, names, boundaries, False


class SourceParser:
    def __init__(self, *, allow_python_fallback: bool = False):
        self.allow_python_fallback = allow_python_fallback
        self.parsers = {}
        try:
            from tree_sitter_language_pack import get_parser
        except ImportError:
            if not allow_python_fallback:
                raise RuntimeError("Install requirements-parsing.txt to enable Tree-sitter") from None
            get_parser = None
        self.get_parser = get_parser

    def parse(self, repo: str, source: Source) -> ParsedSource:
        if source.language == "manifest":
            parser = "manifest"
            facts = ([], [], set(), False)
        else:
            if self.get_parser and source.language not in self.parsers:
                self.parsers[source.language] = self.get_parser(source.language)
            backend = self.parsers.get(source.language)
            if backend is not None:
                parser = "tree-sitter"
                facts = _tree_facts(backend, source)
            elif self.allow_python_fallback and source.language == "python":
                parser = "python-ast"
                facts = _python_facts(source)
            else:
                return ParsedSource(source, "unavailable", False, [], [])
        symbols, identifiers, boundaries, malformed = facts
        lines = source.data.decode().split("\n")
        if lines[-1] == "":
            lines.pop()
        anchors = sorted(boundaries)
        positions = sorted(identifiers)
        chunks = []
        start = 1
        while start <= len(lines):
            end = min(len(lines), start + CHUNK_LINES - 1)
            boundary_index = bisect_right(anchors, end + 1) - 1
            if end < len(lines) and boundary_index >= 0 and anchors[boundary_index] > start:
                end = anchors[boundary_index] - 1
            chunk_text = "\n".join(lines[start - 1:end])
            if chunk_text.strip():
                contained = tuple(symbol for symbol in symbols
                                  if symbol.start_line <= end and symbol.end_line >= start)
                names = tuple(sorted({name for _, name in positions[
                    bisect_left(positions, (start, "")):bisect_left(positions, (end + 1, ""))
                ]}))
                address = f"{repo}\0{source.path}\0{start}\0{end}\0{chunk_text}"
                citation = Code(repo=repo, path=source.path, start_line=start, end_line=end)
                chunks.append(CodeChunk(sha256(address.encode()).hexdigest(), citation,
                                        source.language, chunk_text, contained, names))
            start = end + 1
        return ParsedSource(source, parser, malformed, symbols, chunks)
