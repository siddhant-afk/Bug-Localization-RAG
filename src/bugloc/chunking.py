"""Split Python source into function, method, class and module chunks."""
import hashlib
from dataclasses import dataclass

import tree_sitter_python
from tree_sitter import Language, Parser

CHUNKER_VERSION = 1
MAX_CHARS = 3500  # roughly 1,024 tokens of code
FUNCTION_KINDS = ("function", "method")

_parser = Parser(Language(tree_sitter_python.language()))


@dataclass(frozen=True, slots=True)
class Chunk:
    """One searchable piece. Repo and commit come from the snapshot holding it."""
    path: str
    kind: str  # function | method | class | module
    qualified_name: str
    start_line: int  # 1-based, inclusive
    end_line: int
    part: int
    code: str

    @property
    def embed_text(self) -> str:
        return f"{self.path}\n{self.qualified_name}\n{self.code}"

    @property
    def content_hash(self) -> str:
        return hashlib.sha256(self.embed_text.encode()).hexdigest()


def _split(rows: list[int], lines: list[str]) -> list[tuple[int, int, str]]:
    """Group rows into pieces of at most MAX_CHARS, breaking at line boundaries."""
    pieces, current, size = [], [], 0
    for row in rows:
        line = lines[row]
        for i in range(0, max(len(line), 1), MAX_CHARS):  # hard-cut absurdly long lines
            text = line[i:i + MAX_CHARS]
            if current and size + len(text) + 1 > MAX_CHARS:
                pieces.append(current)
                current, size = [], 0
            current.append((row, text))
            size += len(text) + 1
    if current:
        pieces.append(current)
    return [(p[0][0] + 1, p[-1][0] + 1, "\n".join(t for _, t in p)) for p in pieces]


def chunk_source(path: str, source: str) -> list[Chunk]:
    lines = source.split("\n")
    chunks: list[Chunk] = []

    def emit(kind, name, rows):
        pieces = [p for p in _split(rows, lines) if p[2].strip()]
        chunks.extend(Chunk(path, kind, name, s, e, i, code) for i, (s, e, code) in enumerate(pieces))

    def walk(node, scope: tuple[str, ...], in_class: bool) -> set[int]:
        """Emit definitions under node; return the rows its owner should leave out."""
        hidden: set[int] = set()
        for child in node.named_children:
            definition = child.child_by_field_name("definition") if child.type == "decorated_definition" else child
            if definition is None or definition.type not in ("function_definition", "class_definition"):
                hidden |= walk(child, scope, in_class)
                continue
            first, last = child.start_point[0], child.end_point[0]
            name_node = definition.child_by_field_name("name")
            body = definition.child_by_field_name("body")
            name = scope + (name_node.text.decode(errors="replace") if name_node else "?",)
            rows = range(first, last + 1)
            if definition.type == "function_definition":
                emit("method" if in_class else "function", ".".join(name), list(rows))
                # A class keeps its methods' signatures; a module drops functions entirely.
                signature_end = max(body.start_point[0], definition.start_point[0] + 1) if body else last + 1
                hidden |= set(range(signature_end, last + 1)) if in_class else set(rows)
            else:
                inner = walk(body, name, True) if body else set()
                emit("class", ".".join(name), [r for r in rows if r not in inner])
                hidden |= set(rows)
        return hidden

    tree = _parser.parse(source.encode())
    hidden = walk(tree.root_node, (), False)
    emit("module", "<module>", [r for r in range(len(lines)) if r not in hidden])
    return chunks
