
"""
prompt_assembler.py  (cross_language / java_to_python)
Assembles the LLM prompt for Java → Python translation.

Token budget (32k context):
  RULE_RESERVE    =  5,000  — translation rules block
  SEMANTIC_RESERVE=  3,000  — Phase 2 architectural context (NEW)
  FILE_RESERVE    = 20,000  — Java source being translated
  DEP_BUDGET      =  4,768  — Python stubs of already-translated deps
  ─────────────────────────
  Total           = 32,768

Chunking strategy (oversized files):
  - chunk_java_file_by_count(): splits Java source into groups of N methods.
    Each chunk gets the file header (package + imports + class decl + fields)
    prepended as overlap so the LLM always has full class context.
  - merge_python_chunks(): reassembles Python LLM outputs by extracting
    method defs from subsequent chunks and appending to the base class.
"""

import re
from pathlib import Path
from .java_to_python_rules import get_rules

MAX_CHARS        = 32_768
RULE_RESERVE     =  5_000
SEMANTIC_RESERVE =  3_000   # Phase 2 context budget (default)
FILE_RESERVE     = 20_000
DEP_BUDGET       = MAX_CHARS - RULE_RESERVE - SEMANTIC_RESERVE - FILE_RESERVE
# DEP_BUDGET = 4,768  (was 7,768 before — still plenty for interface stubs)

# Number of Java methods per chunk (increase if individual methods are short)
METHODS_PER_CHUNK = 10


def get_dynamic_semantic_reserve(node_id: str, G) -> int:
    """
    Graph-aware context sizing: leaf nodes need less context, root/mid nodes need more.
    Uses networkx graph degree metrics.
    """
    try:
        out_degree = G.out_degree(node_id)  # files this depends ON
        in_degree  = G.in_degree(node_id)   # files that depend ON this

        if out_degree == 0:
            return 1000   # true leaf — minimal context needed
        elif in_degree == 0:
            return 2000   # root node — moderate context
        else:
            return 3000   # mid-graph node — full context
    except Exception:
        return SEMANTIC_RESERVE  # fallback to default


def assemble_prompt(
    current_file_path: Path,
    current_source: str,
    dep_stubs: str,
    semantic_context: str = "",   # NEW: Phase 2 architectural context
    file_tree: str = "",          # NEW: Directory structure for import resolution
) -> str:
    """
    Build the full prompt string for Java → Python translation.

    Parameters
    ----------
    current_file_path : Path to the Java file being translated.
    current_source    : Full Java source text.
    dep_stubs         : Python interface stubs of already-translated dependencies.
    semantic_context  : Rich architectural context from Phase 2 (optional).
                        Includes module summaries, dependency graph, cycle warnings.
    file_tree         : Text representation of the project directory structure.
                        Used to generate correct relative imports.
    """
    rules = get_rules()

    if len(current_source) > FILE_RESERVE:
        raise ValueError(
            f"File {current_file_path} is {len(current_source)} chars — exceeds "
            f"single-file budget of {FILE_RESERVE} chars. Split the file before processing."
        )

    # Cap dep stubs to their budget
    if dep_stubs and len(dep_stubs) > DEP_BUDGET:
        dep_stubs = dep_stubs[:DEP_BUDGET] + "\n# [dependency stubs truncated to fit token budget]"

    # Cap semantic context to its budget
    if semantic_context and len(semantic_context) > SEMANTIC_RESERVE:
        semantic_context = (
            semantic_context[:SEMANTIC_RESERVE]
            + "\n# [architectural context truncated to fit token budget]"
        )

    parts = []

    # ── Block 1: Rules ────────────────────────────────────────────────
    parts.append(rules.strip())

    # ── Block 1.5: File tree for import resolution — NEW ──────────────
    if file_tree and file_tree.strip():
        parts.append(
            "## Project File Tree (for import resolution)\n"
            "The directory structure below shows where all files live relative to each other.\n"
            "When writing imports, USE THIS TREE to determine the correct path.\n"
            "Example: if Main.py is in `com/pyboss/` and Order.py is in `com/pyboss/domain/`,\n"
            "write: `from .domain.Order import Order`\n\n"
            + file_tree.strip()
        )

    # ── Block 2: Architectural context (Phase 2) — NEW ────────────────
    if semantic_context and semantic_context.strip():
        parts.append(
            "## Architectural Context (from static analysis)\n"
            "This is a structural analysis of the project. "
            "Use it to understand the role of each class, "
            "detect patterns (entry points, cycles, cross-language bridges), "
            "and make better translation decisions. "
            "Do NOT translate this section — it is reference only.\n\n"
            + semantic_context.strip()
        )

    # ── Block 3: Already-translated dependency stubs ──────────────────
    if dep_stubs.strip():
        parts.append(
            "## Already-Translated Dependency Stubs (Python)\n"
            "These are the public interfaces of files this file depends on, "
            "already translated to Python. Use them to understand available types and methods. "
            "Do NOT re-translate them.\n\n"
            + dep_stubs.strip()
        )

    # ── Block 4: The Java source to translate ─────────────────────────
    parts.append(
        f"## Java File to Translate\n"
        f"Path: {current_file_path}\n\n"
        f"```java\n{current_source.strip()}\n```"
    )

    # ── Block 5: Task instruction ─────────────────────────────────────
    parts.append(
        "## Your Task\n"
        "Translate the Java file above to idiomatic Python 3.11+ following all rules listed. "
        "Return ONLY the complete Python source code. "
        "No explanation. No markdown fences. No comments about what you changed."
    )

    return "\n\n---\n\n".join(parts)


def estimate_tokens(prompt: str) -> int:
    return len(prompt) // 4


# ── Chunking helpers ──────────────────────────────────────────────────────────

def chunk_java_file_by_count(
    source: str,
    methods_per_chunk: int = METHODS_PER_CHUNK,
) -> list[str]:
    """
    Split a Java source file into chunks of `methods_per_chunk` methods each.

    Each chunk is a syntactically complete Java file:
        header (package + imports + class decl + fields) + N methods + }

    The header is repeated in every chunk as overlap so the LLM has full
    class context when translating each portion.

    Returns [source] unchanged if:
      - The file fits in FILE_RESERVE already (caller shouldn't be chunking).
      - The class structure cannot be parsed.
      - Only one method group is produced.
    """
    lines = source.splitlines(keepends=True)

    class_open_idx = _find_class_open_line(lines)
    if class_open_idx is None:
        return [source]

    fields_end_idx = _find_fields_end(lines, class_open_idx + 1)

    header   = "".join(lines[:fields_end_idx])
    closing  = "}\n"

    body_lines    = lines[fields_end_idx:]
    last_brace    = _find_last_class_brace(body_lines)
    method_text   = "".join(body_lines[:last_brace]) if last_brace is not None else "".join(body_lines)

    method_blocks = _extract_top_level_blocks(method_text)
    if not method_blocks:
        return [source]

    # Group into batches of `methods_per_chunk`
    chunks: list[str] = []
    for start in range(0, len(method_blocks), methods_per_chunk):
        batch = method_blocks[start : start + methods_per_chunk]
        chunks.append(header + "".join(batch) + closing)

    return chunks if len(chunks) > 1 else [source]


def merge_python_chunks(chunks_output: list[str]) -> str:
    """
    Merge Python translation outputs from multiple chunks into one file.

    Strategy:
    - First chunk output is the base (complete Python class).
    - From each subsequent chunk: extract the method definitions that live
      inside the class body (indented defs) and append them to the base class.
    - A blank line is inserted between groups for readability.

    Assumption: LLM always emits a single top-level class per chunk.
    """
    if len(chunks_output) == 1:
        return chunks_output[0]

    base = chunks_output[0].rstrip()

    for extra in chunks_output[1:]:
        methods = _extract_python_class_body(extra)
        if methods.strip():
            base = _append_to_python_class(base, methods)

    return base + "\n"


# ── Internal helpers (shared with both chunking functions) ────────────────────

def _find_class_open_line(lines: list[str]) -> int | None:
    """Return index of the line containing { that opens the first top-level class."""
    for i, line in enumerate(lines):
        if re.search(r'\b(class|interface|enum|record)\b', line):
            if '{' in line:
                return i
            for j in range(i + 1, min(i + 15, len(lines))):
                if '{' in lines[j]:
                    return j
    return None


def _find_fields_end(lines: list[str], start: int) -> int:
    """
    Find where field declarations end and methods begin inside the class body.
    Returns the line index of the first method/constructor/inner-class.
    """
    i = start
    while i < len(lines):
        stripped = lines[i].strip()

        if not stripped or stripped.startswith('//') or stripped.startswith('*') or stripped.startswith('/*'):
            i += 1
            continue

        # Annotation before a method
        if stripped.startswith('@') and i + 1 < len(lines):
            nxt = lines[i + 1].strip()
            if re.search(r'\b(public|protected|private|static|final|abstract|synchronized|native|default)\b', nxt) and '(' in nxt:
                return i
            if re.match(r'[A-Z]\w*\s*\(', nxt):
                return i

        if _looks_like_method_start(stripped):
            return i

        if re.search(r'\b(class|interface|enum|record)\b', stripped):
            return i

        i += 1

    return start


def _looks_like_method_start(stripped: str) -> bool:
    modifiers = r'\b(public|protected|private|static|final|abstract|synchronized|native|default|strictfp)\b'
    if re.search(modifiers, stripped) and '(' in stripped:
        return True
    if re.match(r'[A-Z]\w*\s*\(', stripped):
        return True
    return False


def _extract_top_level_blocks(method_text: str) -> list[str]:
    """
    Split class body text into individual method/constructor/inner-class blocks
    using brace-depth counting.
    """
    blocks: list[str] = []
    lines = method_text.splitlines(keepends=True)

    current: list[str] = []
    depth = 0
    in_block = False

    for line in lines:
        if not in_block:
            current.append(line)
            if '{' in line:
                in_block = True
                depth += line.count('{') - line.count('}')
                if depth <= 0:
                    blocks.append("".join(current))
                    current = []
                    in_block = False
                    depth = 0
        else:
            current.append(line)
            depth += line.count('{') - line.count('}')
            if depth <= 0:
                blocks.append("".join(current))
                current = []
                in_block = False
                depth = 0

    if current:
        tail = "".join(current).strip()
        if tail:
            blocks.append("".join(current))

    return blocks


def _find_last_class_brace(body_lines: list[str]) -> int | None:
    for i in range(len(body_lines) - 1, -1, -1):
        if body_lines[i].strip() == '}':
            return i
    return None


def _extract_python_class_body(source: str) -> str:
    """
    Extract the indented method body of a Python class.

    Finds the first `class` statement, then collects all indented content
    that follows it — stopping when a top-level (non-indented, non-blank) line
    is encountered or the file ends.

    Returns the extracted body as a string (without the class header line).
    """
    lines = source.splitlines(keepends=True)

    class_start = None
    for i, line in enumerate(lines):
        if re.match(r'^class\s+\w+', line):
            class_start = i
            break

    if class_start is None:
        return ""

    result: list[str] = []
    for line in lines[class_start + 1:]:
        stripped = line.strip()
        if not stripped:
            result.append(line)
            continue
        # If back at module level (non-indented, non-blank), stop
        if line[0] not in (' ', '\t'):
            break
        result.append(line)

    # Strip trailing blank lines
    while result and not result[-1].strip():
        result.pop()

    return "".join(result)


def _append_to_python_class(base: str, methods: str) -> str:
    """
    Append `methods` (indented content) to the end of the class in `base`.

    Strategy: find the last indented line in `base`, insert after it.
    Falls back to simple concatenation if no indented line is found.
    """
    lines = base.splitlines(keepends=True)

    # Walk backwards to find last indented non-blank line
    insert_after = len(lines)
    for i in range(len(lines) - 1, -1, -1):
        line = lines[i]
        if line.strip() and line[0] in (' ', '\t'):
            insert_after = i + 1
            break

    separator = "\n"
    result = (
        "".join(lines[:insert_after])
        + separator
        + methods.rstrip()
        + "\n"
        + "".join(lines[insert_after:])
    )
    return result
