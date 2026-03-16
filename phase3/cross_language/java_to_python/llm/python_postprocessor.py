"""
python_postprocessor.py
========================

Deterministic post-processor for Java → Python LLM output.

Runs BEFORE ast.parse() validation to mechanically fix known patterns
that the LLM consistently gets wrong. Eliminates retry waste on these
issues.

Fixes applied (in order):
  1. Java package imports          (from java.*, from javax.*, import sun.*)
  2. Labeled loops                 (OUTER: label + break OUTER / continue OUTER)
  3. Java exception aliases        (CloneNotSupportedException, etc.)
  4. Enum .name() → .name          (property, not method)
  5. String.compareTo()            → comparison expression
  6. ++i / --i operators           → i + 1 / i - 1  (inside subscripts)
  7. dict used as context manager  → threading.Lock wrapping
  8. Self-imports                  (from .ClassName import ClassName where file is ClassName.py)
  9. Uninitialized _lock in inner  classes
 10. sun.* / javax.* try-imports   (import inside try blocks)
"""

import re
from pathlib import Path


# ── Java exception names that don't exist in Python ───────────────────────────
JAVA_EXCEPTION_MAP = {
    "CloneNotSupportedException": "Exception",
    "MalformedURLException":      "ValueError",
    "FileNotFoundException":      "FileNotFoundError",
    "IOException":                "OSError",
    "SQLException":               "Exception",  # caller should use sqlite3.Error
    "RemoteException":            "RuntimeError",
    "RuntimeException":           "RuntimeError",
    "NumberFormatException":      "ValueError",
    "InterruptedException":       "KeyboardInterrupt",
    "JAXBException":              "Exception",
    "NullPointerException":       "AttributeError",
    "ClassNotFoundException":     "ImportError",
    "IllegalArgumentException":   "ValueError",
    "IllegalStateException":      "RuntimeError",
    "UnsupportedOperationException": "NotImplementedError",
    "ArrayIndexOutOfBoundsException": "IndexError",
    "IndexOutOfBoundsException":  "IndexError",
    "StackOverflowError":         "RecursionError",
    "OutOfMemoryError":           "MemoryError",
}

# Java package prefixes that must never appear in Python output
JAVA_IMPORT_PREFIXES = (
    "java.", "javax.", "sun.", "com.sun.", "org.w3c.", "org.xml.",
    "android.", "dalvik.",
)

# Known Java collection/util class names the model tries to import as modules
JAVA_CLASS_AS_MODULE = {
    "Hashtable", "Vector", "Stack", "Enumeration", "Properties",
    "StringBuffer", "StringBuilder", "StringTokenizer", "Date",
    "Calendar", "GregorianCalendar", "TimeZone", "Locale",
    "BigDecimal", "BigInteger", "Random", "Scanner",
    "ArrayList", "LinkedList", "HashMap", "HashSet", "LinkedHashMap",
    "TreeMap", "TreeSet", "ArrayDeque", "PriorityQueue",
    "Collections", "Arrays", "Objects", "Math",
    "UnicastRemoteObject", "JAXBContext", "JAXBException",
    "SecurityManager",
}


def post_process(source: str, file_stem: str = "") -> str:
    """
    Run all deterministic fixups on the LLM-generated Python source.
    Returns the cleaned source (may still have issues — always validate after).

    Parameters
    ----------
    source    : Raw Python source from clean_llm_output()
    file_stem : The Python file stem (no .py) used to detect self-imports.
                e.g. "InventoryItem" for InventoryItem.py
    """
    source = _remove_java_imports(source)
    source = _remove_try_java_imports(source)
    source = _fix_labeled_loops(source)
    source = _fix_java_exceptions(source)
    source = _fix_enum_name_calls(source)
    source = _fix_string_compare_to(source)
    source = _fix_increment_in_subscript(source)
    source = _fix_dict_context_manager(source)
    source = _remove_self_import(source, file_stem)
    source = _fix_empty_type_checking_block(source)   # MUST run after _remove_self_import
    source = _fix_missing_lock_in_inner_class(source)
    source = _fix_security_manager(source)
    source = _clean_trailing_blank_lines(source)
    return source


# ── 1. Java package imports ───────────────────────────────────────────────────

def _remove_java_imports(source: str) -> str:
    """
    Remove any top-level import lines that reference Java packages.
    Also removes imports of known Java utility classes being treated as modules.

    Examples removed:
        from java.util import List
        import javax.xml.bind.JAXBContext
        from .Hashtable import Hashtable   ← Java class as Python relative module
        from .UnicastRemoteObject import UnicastRemoteObject
    """
    lines = source.splitlines(keepends=True)
    result = []
    for line in lines:
        stripped = line.strip()

        # Direct Java package imports
        if _is_java_package_import(stripped):
            result.append(f"# REMOVED: {line.rstrip()}  # Java import has no Python equivalent\n")
            continue

        # Relative imports of Java class names (from .Hashtable import Hashtable)
        m = re.match(r'^from\s+\.(\w+)\s+import\s+(\w+)', stripped)
        if m and m.group(1) in JAVA_CLASS_AS_MODULE:
            result.append(f"# REMOVED: {line.rstrip()}  # {m.group(1)} is a Java class, not a Python module\n")
            continue

        result.append(line)
    return "".join(result)


def _is_java_package_import(line: str) -> bool:
    """True if this import line references a Java package."""
    for prefix in JAVA_IMPORT_PREFIXES:
        if re.match(rf'^(from|import)\s+{re.escape(prefix)}', line):
            return True
    return False


def _remove_try_java_imports(source: str) -> str:
    """
    Remove `import sun.*/javax.*` lines that appear inside try blocks.
    Pattern:
        try:
            import sun.jdbc.odbc.JdbcOdbcDriver
        except Exception:
            pass
    → removed entirely (the whole try/except block).
    """
    # Remove try: / import java_pkg / except: / pass blocks
    pattern = re.compile(
        r'[ \t]*try:\s*\n'
        r'[ \t]+import\s+(?:java|javax|sun|com\.sun)\.\S+\s*\n'
        r'[ \t]*except[^\n]*:\s*\n'
        r'[ \t]+pass\s*\n?',
        re.MULTILINE,
    )
    return pattern.sub("", source)


# ── 2. Labeled loops ──────────────────────────────────────────────────────────

def _fix_labeled_loops(source: str) -> str:
    """
    Python has no labeled break/continue. Fix all three forms:

      LABEL:           → removed (label declaration line)
      break LABEL      → break
      continue LABEL   → continue

    Works for any ALL-CAPS label name (Java convention).
    Also handles mixed-case labels.
    """
    lines = source.splitlines(keepends=True)
    result = []

    # Detect label names used in this file (lines matching `WORD:` alone)
    label_pattern = re.compile(r'^(\s*)([A-Z_][A-Z0-9_]*):\s*$')
    labels_found: set[str] = set()
    for line in lines:
        m = label_pattern.match(line)
        if m:
            labels_found.add(m.group(2))

    if not labels_found:
        return source

    for line in lines:
        stripped = line.rstrip()
        inner    = stripped.lstrip()

        # Remove standalone label declaration: `OUTER:`
        if label_pattern.match(line) and line.rstrip().lstrip().rstrip(':') in labels_found:
            result.append(
                " " * (len(line) - len(line.lstrip()))
                + f"# REMOVED Java label: {stripped.strip()}\n"
            )
            continue

        # Replace `break LABEL` → `break  # was: break LABEL`
        m = re.match(r'^(\s*)(break)\s+([A-Z_][A-Z0-9_]*)(\s*)$', stripped)
        if m and m.group(3) in labels_found:
            indent = len(line) - len(line.lstrip())
            result.append(" " * indent + f"break  # was: break {m.group(3)}\n")
            continue

        # Replace `continue LABEL` → `continue  # was: continue LABEL`
        m = re.match(r'^(\s*)(continue)\s+([A-Z_][A-Z0-9_]*)(\s*)$', stripped)
        if m and m.group(3) in labels_found:
            indent = len(line) - len(line.lstrip())
            result.append(" " * indent + f"continue  # was: continue {m.group(3)}\n")
            continue

        result.append(line)

    return "".join(result)


# ── 3. Java exception names ───────────────────────────────────────────────────

def _fix_java_exceptions(source: str) -> str:
    """
    Replace Java exception class names with their Python equivalents.
    Only replaces in `except` clauses and `raise` statements to avoid
    touching legitimate variable names.
    """
    for java_exc, py_exc in JAVA_EXCEPTION_MAP.items():
        # except JavaExc as e:  /  except JavaExc:
        source = re.sub(
            rf'\bexcept\s+{re.escape(java_exc)}\b',
            f'except {py_exc}',
            source,
        )
        # raise JavaExc(...)
        source = re.sub(
            rf'\braise\s+{re.escape(java_exc)}\b',
            f'raise {py_exc}',
            source,
        )
    return source


# ── 4. Enum .name() → .name ──────────────────────────────────────────────────

def _fix_enum_name_calls(source: str) -> str:
    """
    Python Enum.name is a property, not a method.
    Replace .name() → .name everywhere.

    Safe heuristic: only replace when preceded by an identifier (not a
    function definition like `def name(`).
    """
    # Replace expr.name() but not def name() or standalone name()
    source = re.sub(r'(\w+)\.name\(\)', r'\1.name', source)
    return source


# ── 5. String.compareTo() ─────────────────────────────────────────────────────

def _fix_string_compare_to(source: str) -> str:
    """
    Java String.compareTo() has no Python equivalent by that name.
    Replace:
        a.compareTo(b)  →  (a > b) - (a < b)
    in method bodies (not in method definitions).

    Also fixes the method signature to use Python comparison:
        def compareTo(self, other: ...) -> int:
            return self.X.compareTo(other.X)
    →
        def compareTo(self, other: ...) -> int:
            return (self.X > other.X) - (self.X < other.X)
    """
    # Pattern: expr1.compareTo(expr2)
    # expr1 and expr2 are simple attribute accesses like self.m_strCode
    source = re.sub(
        r'([\w.]+)\.compareTo\(([\w.]+)\)',
        r'(\1 > \2) - (\1 < \2)',
        source,
    )
    return source


# ── 6. ++i / --i in subscripts ───────────────────────────────────────────────

def _fix_increment_in_subscript(source: str) -> str:
    """
    Python has no ++ or -- operator.
    Inside subscripts/expressions, ++i is parsed as +(+i) = i (wrong result).
    Replace:
        args[++i]  → args[i + 1]  (pre-increment)
        args[--i]  → args[i - 1]  (pre-decrement)
    Note: this is best-effort — complex cases may still need manual review.
    """
    # ++var_name inside brackets
    source = re.sub(r'\+\+(\w+)', r'\1 + 1  # TODO: verify pre-increment semantics', source)
    source = re.sub(r'--(\w+)',   r'\1 - 1  # TODO: verify pre-decrement semantics', source)
    return source


# ── 7. Dict used as context manager ───────────────────────────────────────────

def _fix_dict_context_manager(source: str) -> str:
    """
    Python dicts are not context managers.
    The model sometimes generates:
        with self.m_htCache:
            ...
    when the Java had `synchronized(m_htCache)`.

    Replace `with self.FIELD:` where FIELD looks like a dict/cache field
    with a threading.Lock comment, since we can't know the correct lock.

    Conservative: only replaces patterns matching common Hungarian-notation
    dict field names (htX, dictX, cacheX, mapX).
    """
    # Pattern: `with self.m_htXxx:` or `with self._m_htXxx:`
    dict_field_pattern = re.compile(
        r'^(\s*)with\s+self\._?(?:m_)?(?:ht|dict|cache|map|hash)[A-Za-z_]*\s*:\s*$',
        re.MULTILINE,
    )
    def replace_with(m):
        indent = m.group(1)
        original = m.group(0).strip()
        return (
            f"{indent}# TODO: dict is not a context manager — add a threading.Lock\n"
            f"{indent}# was: {original}\n"
            f"{indent}if True:  # replace with: with self._lock:"
        )
    source = dict_field_pattern.sub(replace_with, source)
    return source


# ── 8. Self-imports ───────────────────────────────────────────────────────────

def _remove_self_import(source: str, file_stem: str) -> str:
    """
    Remove imports of the class defined in the same file.
    e.g. in InventoryItem.py:
        from .InventoryItem import InventoryItem  ← remove
        if TYPE_CHECKING:
            from .InventoryItem import InventoryItem  ← remove

    NOTE: Preserves the original indentation in the replacement comment so that
    _fix_empty_type_checking_block can correctly classify body lines.
    """
    if not file_stem:
        return source

    pattern = re.compile(
        rf'^([ \t]*)from\s+\.{re.escape(file_stem)}\s+import\s+{re.escape(file_stem)}.*\n?',
        re.MULTILINE,
    )

    def replace_with_indent(m: re.Match) -> str:
        indent = m.group(1)
        return f"{indent}# REMOVED self-import: from .{file_stem} import {file_stem}\n"

    return pattern.sub(replace_with_indent, source)


# ── 8b. Empty if TYPE_CHECKING: blocks ───────────────────────────────────────

def _fix_empty_type_checking_block(source: str) -> str:
    """
    After _remove_self_import runs, an `if TYPE_CHECKING:` block may become
    empty (no imports left inside it), which is a Python SyntaxError:

        if TYPE_CHECKING:          ← line 6
                                   ← empty — SyntaxError at next class/def

    Two cases handled:

    Case A — block has ONLY the removed comment line(s) left:
        if TYPE_CHECKING:
            # REMOVED self-import: ...

        → Remove the entire if TYPE_CHECKING: block.

    Case B — block has a mix of removed comments AND real imports left:
        if TYPE_CHECKING:
            # REMOVED self-import: ...
            from .OtherClass import OtherClass   ← keep this

        → Keep the block, remove only the comment lines.

    Also handles the edge case where the block is truly blank (no lines at all
    between `if TYPE_CHECKING:` and the next non-indented statement).
    """
    lines = source.splitlines(keepends=True)
    result: list[str] = []
    i = 0

    while i < len(lines):
        line = lines[i]

        # Detect `if TYPE_CHECKING:` (with any leading whitespace)
        if re.match(r'^[ \t]*if\s+TYPE_CHECKING\s*:\s*$', line):
            block_indent = len(line) - len(line.lstrip())
            body_indent  = block_indent + 4  # expected indent of body lines

            # Collect all body lines (indented deeper than the if statement)
            body_lines: list[str] = []
            j = i + 1
            while j < len(lines):
                bl = lines[j]
                # Empty line → part of block
                if bl.strip() == "":
                    body_lines.append(bl)
                    j += 1
                    continue
                # Line indented deeper than block_indent → body
                bl_indent = len(bl) - len(bl.lstrip())
                if bl_indent > block_indent:
                    body_lines.append(bl)
                    j += 1
                else:
                    break  # back to outer scope

            # Classify body lines
            real_imports   = [l for l in body_lines if l.strip() and not l.strip().startswith("#")]
            comment_only   = [l for l in body_lines if l.strip().startswith("#")]
            all_empty      = all(l.strip() == "" or l.strip().startswith("#") for l in body_lines)

            if all_empty or not real_imports:
                # Case A: block is empty or only has comments → drop entire block
                result.append(
                    " " * block_indent
                    + "# REMOVED empty if TYPE_CHECKING: block (no imports remained after self-import removal)\n"
                )
                i = j  # skip past the block
                continue
            else:
                # Case B: real imports remain → keep block, drop only REMOVED comment lines
                result.append(line)  # the `if TYPE_CHECKING:` line itself
                for bl in body_lines:
                    if bl.strip().startswith("# REMOVED"):
                        pass  # drop the removed-comment noise
                    else:
                        result.append(bl)
                i = j
                continue

        result.append(line)
        i += 1

    return "".join(result)


# ── 9. Uninitialized _lock in inner classes ───────────────────────────────────

def _fix_missing_lock_in_inner_class(source: str) -> str:
    """
    The model sometimes generates inner classes with `with self._lock:` or
    `self._lock` references but no `self._lock = threading.Lock()` in __init__.

    Heuristic: if `self._lock` is used but not defined in the same class's
    __init__, inject `self._lock = threading.Lock()` and ensure threading import.
    """
    # Check if _lock is used but not initialized
    uses_lock = bool(re.search(r'\bself\._lock\b', source))
    defines_lock = bool(re.search(r'self\._lock\s*=', source))

    if uses_lock and not defines_lock:
        # Inject into first __init__ we find
        source = re.sub(
            r'(def __init__\(self[^)]*\).*?:\s*\n)',
            r'\1        self._lock = __import__("threading").Lock()\n',
            source,
            count=1,
        )
        # Ensure threading is imported
        if 'import threading' not in source:
            source = 'import threading\n' + source

    return source


# ── 10. SecurityManager removal ──────────────────────────────────────────────

def _fix_security_manager(source: str) -> str:
    """
    SecurityManager was removed in Java 17 and has no Python equivalent.
    Remove all references.
    """
    # sys.getsecuritymanager() / sys.setsecuritymanager()
    source = re.sub(
        r'[^\n]*sys\.(?:get|set)securitymanager[^\n]*\n?',
        '# REMOVED: SecurityManager has no Python equivalent\n',
        source,
        flags=re.IGNORECASE,
    )
    # sys.SecurityManager()
    source = re.sub(
        r'sys\.SecurityManager\(\)',
        'None  # SecurityManager removed',
        source,
    )
    return source


# ── Utility ───────────────────────────────────────────────────────────────────

def _clean_trailing_blank_lines(source: str) -> str:
    return source.rstrip() + "\n"


# ── Standalone runner (for testing) ──────────────────────────────────────────

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python python_postprocessor.py <file.py>")
        sys.exit(1)
    path = Path(sys.argv[1])
    src  = path.read_text(encoding="utf-8")
    fixed = post_process(src, file_stem=path.stem)
    print(fixed)
