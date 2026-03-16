"""
prompt_assembler.py  (same_language)
Assembles the final prompt for the LLM — Java → Java 21/25.

Fixes applied:
  - Added explicit rule: discontinued/removed APIs MUST be replaced
  - Added chunk_java_file() for oversized files (splits at method boundaries)
  - Added merge_java_chunks() to reassemble LLM outputs from multiple chunks
"""

import re
from pathlib import Path
from .java21_rules import get_rules

MAX_CHARS    = 64_000   # Massive context for complex logic
RULE_RESERVE = 8_000    # More space for specific transformation rules
FILE_RESERVE = 48_000   # Room for giant legacy files (approx 1,500 - 2,000 lines)
DEP_BUDGET   = MAX_CHARS - RULE_RESERVE - FILE_RESERVE


DISCONTINUED_API_RULE = """
## Mandatory Pre-Processing Rule (apply BEFORE all other rules)

### Discontinued and Removed APIs
Java removes APIs across versions. If this file uses ANY of the following,
you MUST replace them — this overrides the "do not change business logic" rule
because the code cannot compile at all without these changes:

- `sun.misc.BASE64Encoder` / `sun.misc.BASE64Decoder`
    → Replace with `java.util.Base64`
- `java.applet.Applet` (removed Java 17)
    → Remove the extends clause; convert to a plain class
- `javax.xml.bind.*` / `jakarta.xml.bind.*` (removed Java 11)
    → Replace JAXBException with Exception or RuntimeException;
      remove the import
- `java.security.SecurityManager` / `System.setSecurityManager()`
    → Remove the call entirely (no replacement; security model changed)
- `new URL(String)` constructor (deprecated Java 20, throws in 21)
    → Replace with `URI.create(...).toURL()` and add `import java.net.URI`
- `new Integer(x)` / `new Long(x)` / `new Double(x)` etc. (deprecated)
    → Replace with `Integer.valueOf(x)` / `Long.valueOf(x)` etc.
- `Thread.suspend()` / `Thread.resume()` / `Thread.stop()` (removed)
    → Remove the call and add a comment: // Thread.suspend() removed — use interruption instead
- Any other class/method marked @Deprecated(forRemoval=true)
    → Apply the recommended replacement stated in its Javadoc

When removing a discontinued API import, also remove it from the import list.
When adding a replacement API import, add it to the import list.
"""


def assemble_prompt(
    current_file_path: Path,
    current_source: str,
    dep_stubs: str,
    target_version: int,
) -> str:
    rules = get_rules(target_version)

    if len(current_source) > FILE_RESERVE:
        raise ValueError(
            f"File {current_file_path} is {len(current_source)} chars — exceeds "
            f"single-file budget of {FILE_RESERVE} chars. Split the file before processing."
        )

    if dep_stubs and len(dep_stubs) > DEP_BUDGET:
        dep_stubs = dep_stubs[:DEP_BUDGET] + "\n// [dependency stubs truncated]"

    parts = []
    parts.append(DISCONTINUED_API_RULE.strip())
    parts.append(rules.strip())

    if dep_stubs.strip():
        parts.append(
            "## Dependency Interface Stubs\n"
            "These are the PUBLIC interfaces of files this file depends on.\n"
            "Use them to understand what types and methods are available — do NOT transform them.\n\n"
            + dep_stubs.strip()
        )

    parts.append(
        f"## File to Transform\n"
        f"Path: {current_file_path}\n\n"
        f"```java\n{current_source.strip()}\n```"
    )

    parts.append(
        "## Your Task\n"
        "Apply ALL rules above to the file shown. "
        "Return ONLY the complete transformed Java source code — nothing else.\n\n"
        "STRICT REQUIREMENTS:\n"
        "1. Preserve the license/copyright comment header at the top EXACTLY as-is.\n"
        "2. Do NOT add imports not needed after your transformations.\n"
        "3. Do NOT remove imports still used after your transformations.\n"
        "4. If none of the rules apply AND no discontinued APIs are present, "
        "return the file EXACTLY as given.\n"
        "5. Output raw Java source only. No markdown fences. No explanation. No comments about changes."
    )

    return "\n\n---\n\n".join(parts)


def estimate_tokens(prompt: str) -> int:
    return len(prompt) // 4


# ── Chunking helpers ──────────────────────────────────────────────────────────

def chunk_java_file(source: str, max_chunk_chars: int = FILE_RESERVE) -> list[str]:
    """
    Split a Java source file into chunks that each fit within max_chunk_chars.

    Strategy:
    - Extract the file header: package decl + imports + class declaration +
      opening brace + field declarations. This is injected at the top of every
      chunk as overlap so the LLM always has full context.
    - Split the remaining method/constructor blocks across chunks.
    - Each chunk is a syntactically complete Java file (header + N methods + }).

    Returns [source] unchanged if the source already fits in one chunk.
    If the file cannot be parsed (no class found), returns [source] unchanged.
    """
    if len(source) <= max_chunk_chars:
        return [source]

    lines = source.splitlines(keepends=True)

    class_open_idx = _find_class_open_line(lines)
    if class_open_idx is None:
        return [source]

    fields_end_idx = _find_fields_end(lines, class_open_idx + 1)

    # Header = everything up to (and including) field declarations
    header = "".join(lines[:fields_end_idx])
    closing = "}\n"

    # Body = method/constructor blocks (strip the final class-closing })
    body_lines = lines[fields_end_idx:]
    last_brace_idx = _find_last_class_brace(body_lines)
    if last_brace_idx is not None:
        method_text = "".join(body_lines[:last_brace_idx])
    else:
        method_text = "".join(body_lines)

    method_blocks = _extract_top_level_blocks(method_text)
    if not method_blocks:
        return [source]

    # Budget per chunk for actual method content
    overhead = len(header) + len(closing) + 200   # 200-char safety margin
    available = max_chunk_chars - overhead

    if available <= 0:
        # Header alone exceeds budget — can't split usefully
        return [source]

    chunks: list[str] = []
    current: list[str] = []
    current_size = 0

    for block in method_blocks:
        block_size = len(block)
        if current and current_size + block_size > available:
            # Flush current group
            chunks.append(header + "".join(current) + closing)
            current = [block]
            current_size = block_size
        else:
            current.append(block)
            current_size += block_size

    if current:
        chunks.append(header + "".join(current) + closing)

    # If we still only produced one chunk (e.g. one enormous method), return as-is
    return chunks if len(chunks) > 1 else [source]


def merge_java_chunks(chunks_output: list[str]) -> str:
    """
    Merge LLM outputs from multiple Java→Java chunk transformations into
    one valid Java file.

    Strategy:
    - The first chunk output is used as the base (complete Java file).
    - From each subsequent chunk output: extract the method/constructor blocks
      (content between class body start and final closing brace).
    - Insert extracted content immediately before the final } of the base.
    """
    if len(chunks_output) == 1:
        return chunks_output[0]

    base = chunks_output[0].rstrip()

    for extra_output in chunks_output[1:]:
        extracted = _extract_class_methods(extra_output)
        if extracted.strip():
            base = _insert_before_final_brace(base, extracted)

    return base


# ── Internal helpers ──────────────────────────────────────────────────────────

def _find_class_open_line(lines: list[str]) -> int | None:
    """Return the line index containing the opening { of the first top-level class/interface/enum/record."""
    for i, line in enumerate(lines):
        if re.search(r'\b(class|interface|enum|record)\b', line):
            if '{' in line:
                return i
            # Multi-line declaration: scan ahead for the opening brace
            for j in range(i + 1, min(i + 15, len(lines))):
                if '{' in lines[j]:
                    return j
    return None


def _find_fields_end(lines: list[str], start: int) -> int:
    """
    Scan forward from `start` (just inside the class body) to find where field
    declarations end and method/constructor declarations begin.
    Returns the line index of the first method/constructor/inner-class/annotation.
    Falls back to `start` if nothing is recognised.
    """
    i = start
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        # Skip blank lines and Javadoc / block / line comments
        if not stripped or stripped.startswith('//') or stripped.startswith('*') or stripped.startswith('/*'):
            i += 1
            continue

        # Annotations attached to a method/constructor → treat as method start
        if stripped.startswith('@') and i + 1 < len(lines):
            next_stripped = lines[i + 1].strip()
            if re.search(r'\b(public|protected|private|static|final|abstract|synchronized|native|default)\b', next_stripped) \
                    and '(' in next_stripped:
                return i
            if re.match(r'[A-Z]\w*\s*\(', next_stripped):
                return i

        # Method / constructor signature heuristic
        if _looks_like_method_start(stripped):
            return i

        # Inner class / interface / enum starts
        if re.search(r'\b(class|interface|enum|record)\b', stripped):
            return i

        i += 1

    return start


def _looks_like_method_start(stripped: str) -> bool:
    """Heuristic: does this stripped line look like a method or constructor declaration?"""
    modifiers = r'\b(public|protected|private|static|final|abstract|synchronized|native|default|strictfp)\b'
    if re.search(modifiers, stripped) and '(' in stripped:
        return True
    # Package-private constructor: UpperCamelCase followed by (
    if re.match(r'[A-Z]\w*\s*\(', stripped):
        return True
    return False


def _extract_top_level_blocks(method_text: str) -> list[str]:
    """
    Split the class body (methods + constructors + inner types) into individual
    top-level blocks using brace-depth counting.

    Note: brace counting inside string literals can give false results for
    pathological inputs, but is acceptable for real-world Java modernisation.
    """
    blocks: list[str] = []
    lines = method_text.splitlines(keepends=True)

    current: list[str] = []
    depth = 0
    in_block = False

    for line in lines:
        if not in_block:
            current.append(line)
            opens  = line.count('{')
            closes = line.count('}')
            if opens > 0:
                in_block = True
                depth += opens - closes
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
    """Return index of the last line that contains only a closing brace (the class closing })."""
    for i in range(len(body_lines) - 1, -1, -1):
        if body_lines[i].strip() == '}':
            return i
    return None


def _extract_class_methods(source: str) -> str:
    """
    Given a complete Java file (LLM output), extract only the method/constructor
    content — i.e. the portion between the fields and the final closing brace.
    """
    lines = source.splitlines(keepends=True)
    class_open = _find_class_open_line(lines)
    if class_open is None:
        return ""

    fields_end = _find_fields_end(lines, class_open + 1)
    body_lines = lines[fields_end:]
    last_brace = _find_last_class_brace(body_lines)

    if last_brace is not None:
        return "".join(body_lines[:last_brace])
    return "".join(body_lines)


def _insert_before_final_brace(base: str, content: str) -> str:
    """Insert `content` immediately before the last } in `base`."""
    pos = base.rfind('}')
    if pos == -1:
        return base + "\n" + content.strip() + "\n}"
    return base[:pos] + "\n" + content.strip() + "\n" + base[pos:]