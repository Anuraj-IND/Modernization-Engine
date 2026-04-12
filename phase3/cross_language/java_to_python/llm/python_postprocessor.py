"""
python_postprocessor.py
========================

Deterministic post-processor for Java -> Python LLM output.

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
 11. TYPE_CHECKING inheritance fix  (move base class imports out of TYPE_CHECKING)
 12. Static main extraction        (def main(self, args) → module-level def main(args=None))
 13. Exception signature mismatch  (fill None for missing args in raise statements)
 14. if __name__ args hallucination (main(sys.argv[1:] if args...) → main(sys.argv[1:]))
 15. Dead UI method removal        (paint, repaint, init, mouseClicked, etc. → deleted)
 16. GUI class renaming            ([Name]Applet → [Name]Service, [Name]Frame → [Name]Controller)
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
    source = _fix_type_checking_inheritance(source)    # Move base class imports to top level
    source = _fix_empty_type_checking_block(source)    # Clean up any now-empty TYPE_CHECKING blocks
    source = _fix_missing_lock_in_inner_class(source)
    source = _extract_static_main(source)              # Extract main() from class to module level
    source = _fix_exception_signature_mismatch(source)  # Fill None for missing raise args
    source = _fix_name_main_args_hallucination(source)  # Fix args reference in if __name__
    source = _remove_dead_ui_methods(source)              # Delete paint, repaint, init, event listeners
    source = _rename_gui_class_artifacts(source, file_stem)  # Rename Applet→Service, Frame→Controller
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


# ── 11. TYPE_CHECKING inheritance fix ─────────────────────────────────────────

def _fix_type_checking_inheritance(source: str) -> str:
    """
    The LLM frequently puts ALL cross-file imports inside `if TYPE_CHECKING:`
    blocks to avoid circular imports. This breaks INHERITANCE because Python
    needs base classes available at class-definition time (runtime).

    Strategy:
    1. Find all class declarations: `class Child(Parent):`
    2. For each base class name, check if it's imported inside TYPE_CHECKING
    3. If so, move that import to the TOP LEVEL (before TYPE_CHECKING block)
    4. Leave TYPE_CHECKING-only imports (used only for type hints) untouched

    BAD (NameError at runtime):
        if TYPE_CHECKING:
            from .UIFactory import UIFactory
        class MacFactory(UIFactory): ...

    GOOD (fixed):
        from .UIFactory import UIFactory
        if TYPE_CHECKING:
            pass  # (may be cleaned up by _fix_empty_type_checking_block later)
        class MacFactory(UIFactory): ...
    """
    lines = source.splitlines(keepends=True)

    # Step 1: Find all base classes used in inheritance
    base_classes: set[str] = set()
    for line in lines:
        stripped = line.strip()
        # Match `class Name(Base):` or `class Name(Base1, Base2):`
        m = re.match(r'^class\s+\w+\(([^)]+)\)\s*:', stripped)
        if m:
            bases_str = m.group(1)
            # Extract simple identifier base names (not complex expressions)
            for base in re.findall(r'\b([A-Z]\w*)\b', bases_str):
                # Filter out known non-class identifiers
                if base not in ('ABC', 'object', 'TYPE_CHECKING', 'Any', 'Optional',
                                'List', 'Dict', 'Set', 'Tuple', 'Callable', 'Generic'):
                    base_classes.add(base)

    if not base_classes:
        return source

    # Step 2: Find the TYPE_CHECKING block and identify imports inside it
    tc_block_start = None   # line index of `if TYPE_CHECKING:`
    tc_block_end = None     # line index after last body line
    tc_imports: list[tuple[int, str, str]] = []  # (line_idx, full_import_line, class_name)

    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if re.match(r'^[ \t]*if\s+TYPE_CHECKING\s*:\s*$', line):
            tc_block_start = i
            body_indent = len(line) - len(line.lstrip()) + 4
            j = i + 1
            while j < len(lines):
                bl = lines[j]
                if bl.strip() == "":
                    j += 1
                    continue
                bl_indent = len(bl) - len(bl.lstrip())
                if bl_indent >= body_indent - 2:  # allow slight indent variation
                    # Check for `from .X import Y` or `from module import Y`
                    m = re.match(r'^\s*from\s+(\.\w+|\w[\w.]*)\s+import\s+(\w+)', bl)
                    if m:
                        module_part = m.group(1)
                        class_name = m.group(2)
                        if class_name in base_classes:
                            tc_imports.append((j, bl.rstrip(), class_name))
                    j += 1
                else:
                    break
            tc_block_end = j
            i = tc_block_end
            continue
        i += 1

    if not tc_imports:
        return source

    # Step 3: Move base class imports to top level (before TYPE_CHECKING block)
    # Find the last non-TYPE_CHECKING import line before the TC block
    result = list(lines)  # mutable copy

    # Sort by line index descending so we can remove/insert without shifting indices
    tc_imports.sort(key=lambda x: x[0], reverse=True)

    for line_idx, import_line, class_name in tc_imports:
        # Remove from inside TYPE_CHECKING
        result[line_idx] = import_line.replace(import_line.strip(),
                                                f"# MOVED to top-level: {import_line.strip()}  # base class needs runtime import")
        # Insert at top-level: find the line right before TYPE_CHECKING block
        # and insert the runtime import there
        insert_pos = tc_block_start if tc_block_start is not None else 0
        # Find a good insertion point: after the last `from __future__` or `from typing` import
        insert_after = 0
        for k in range(insert_pos - 1, -1, -1):
            stripped_k = result[k].strip()
            if stripped_k and (stripped_k.startswith("from ") or stripped_k.startswith("import ")):
                if not stripped_k.startswith("if TYPE_CHECKING"):
                    insert_after = k + 1
                    break

        # Only insert if not already imported at top level
        already_at_top = False
        for k in range(insert_pos):
            if re.search(rf'from\s+\.{re.escape(class_name.lower())}\s+import\s+{re.escape(class_name)}', result[k]):
                already_at_top = True
                break
            if re.search(rf'from\s+\w.*\bimport\s+.*\b{re.escape(class_name)}\b', result[k]):
                already_at_top = True
                break

        if not already_at_top:
            # Determine the module to import from (extract from the TYPE_CHECKING import)
            m = re.search(r'from\s+(\.\w+|\w[\w.]*)\s+import\s+' + re.escape(class_name), import_line)
            if m:
                module_path = m.group(1)
                indent = "    "  # no indent — top-level
                runtime_import = f"{indent}from {module_path} import {class_name}  # runtime import for inheritance\n"
                result.insert(insert_after, runtime_import)
                # Adjust remaining TYPE_CHECKING removal indices
                tc_block_start = tc_block_start + 1 if tc_block_start is not None else None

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


# ── 12. Static Main Extraction ───────────────────────────────────────────────

def _extract_static_main(source: str) -> str:
    """
    The LLM often translates Java's `public static void main(String[] args)` as
    `def main(self, args)` inside a class. This makes it un-importable by run.py.

    This function detects and extracts such trapped main methods:

    Detection heuristics (ALL must be true):
    1. A method named `main` with `self` as first parameter exists inside a class
    2. The method body contains entry-point-like code: sys.argv, creates other classes,
       or calls methods like .run(), .start(), .launch()
    3. There is no module-level `def main(` already present
    4. There is an `if __name__` block that instantiates the class to call main

    Transformation:
    - Extract the main method body from the class
    - Convert it to a module-level `def main(args=None):` function
    - Replace `self.X` references inside main with the appropriate local variable
      (best-effort — if the main uses self._factory, keep it as a local reference)
    - Fix the `if __name__` block to call main() directly
    - Remove the original `def main(self, ...)` from the class

    If the class's main is just a thin delegator (e.g., just calls self.run()),
    the main body is rewritten to instantiate the class and delegate.
    """
    # Skip if module-level main already exists
    if re.search(r'^def\s+main\s*\(', source, re.MULTILINE):
        return source

    lines = source.splitlines(keepends=True)

    # Find class containing def main(self, ...)
    main_start = None       # line index of `def main`
    main_class = None       # class name
    main_class_start = None  # line index of `class` declaration
    main_indent = 0

    current_class = None
    current_class_start = None

    for i, line in enumerate(lines):
        stripped = line.strip()

        # Track current class
        class_match = re.match(r'^class\s+(\w+)', stripped)
        if class_match:
            current_class = class_match.group(1)
            current_class_start = i

        # Look for def main(self, ...) inside a class
        main_match = re.match(r'^(\s*)def\s+main\s*\(\s*self\s*,?\s*(.*)\)\s*(?:->\s*\S+\s*)?:', line)
        if main_match and current_class:
            main_indent = len(main_match.group(1))
            main_start = i
            main_class = current_class
            main_class_start = current_class_start
            break

    if main_start is None:
        return source

    # Check that the body looks like an entry point (not just a regular method)
    # Collect the body lines (from main_start+1 until next method/class at same or lower indent)
    body_lines: list[str] = []
    body_end = main_start + 1
    while body_end < len(lines):
        line = lines[body_end]
        if line.strip() == "":
            body_lines.append(line)
            body_end += 1
            continue
        line_indent = len(line) - len(line.lstrip())
        if line_indent <= main_indent and line.strip():
            break  # back to class level or outer scope
        body_lines.append(line)
        body_end += 1

    # Check if body looks like an entry point
    body_text = "".join(body_lines)
    looks_like_entry = bool(
        re.search(r'\bsys\.argv\b', body_text) or
        re.search(r'\bif\s+__name__\b', body_text) or
        re.search(r'\.(run|start|launch|execute|process)\s*\(', body_text) or
        re.search(r'\bprint\s*\(', body_text)
    )

    if not looks_like_entry:
        return source

    # Determine if main body just delegates to self.X() or does real work
    # Pattern: main just does `self.run()` or `self.start()` with minimal setup
    delegation_match = re.search(r'self\.(\w+)\s*\(', body_text)
    is_delegator = bool(delegation_match)

    # Build the module-level main function
    module_main_lines: list[str] = []
    module_main_lines.append("\n\ndef main(args=None):\n")

    if is_delegator and delegation_match:
        # Main is a delegator — instantiate the class and delegate
        method_name = delegation_match.group(1)
        # Check what parameters the delegated method takes
        # Heuristic: if the class needs a factory/dependency, try to construct it
        module_main_lines.append(f"    # Auto-extracted from Java public static void main\n")
        module_main_lines.append(f"    # Delegating to {main_class}.{method_name}()\n")
        module_main_lines.append(f"    import sys as _sys\n")
        module_main_lines.append(f"    _args = _sys.argv[1:] if args is None else args\n")
        module_main_lines.append(f"    try:\n")
        module_main_lines.append(f"        app = {main_class}()  # parameterless instantiation\n")
        module_main_lines.append(f"        app.{method_name}(_args)\n")
        module_main_lines.append(f"    except TypeError:\n")
        module_main_lines.append(f"        # Constructor may need args — try with sys.argv\n")
        module_main_lines.append(f"        app = {main_class}(_args)\n")
        module_main_lines.append(f"        app.{method_name}(_args)\n")
    else:
        # Main does real work — extract the body
        # Replace self.X references with local variables where possible
        module_main_lines.append(f"    # Auto-extracted from Java public static void main\n")
        module_main_lines.append(f"    import sys as _sys\n")
        module_main_lines.append(f"    _args = _sys.argv[1:] if args is None else args\n")
        for bline in body_lines:
            bline_stripped = bline.strip()
            if not bline_stripped:
                module_main_lines.append("\n")
                continue
            # Remove the method-level indent (main_indent + 4 for the body indent)
            actual_indent = len(bline) - len(bline.lstrip()) if bline.strip() else 0
            inner_indent = max(0, actual_indent - (main_indent + 4))
            cleaned = "    " + " " * inner_indent + bline.strip() + "\n"
            module_main_lines.append(cleaned)

    module_main_lines.append("\n")

    # Remove the def main from the class
    result_lines = lines[:main_start] + lines[body_end:]

    # Fix the if __name__ block at the bottom
    # Find and replace any existing hack like: app = App(None); app.main(sys.argv[1:])
    final_text = "".join(result_lines)

    # Look for `if __name__ == "__main__":` block and fix it
    name_main_pattern = re.compile(
        r'(\nif\s+__name__\s*==\s*["\']__main__["\']\s*:)(.*?)(\n\S|\Z)',
        re.DOTALL,
    )
    m = name_main_pattern.search(final_text)
    if m:
        # Replace the existing block with a clean one
        clean_block = (
            m.group(1) + "\n"
            "    import sys\n"
            "    main(sys.argv[1:])\n"
            + m.group(3)
        )
        final_text = final_text[:m.start()] + clean_block + final_text[m.end():]
    else:
        # No __name__ block — add one at the end
        final_text += "\n\nif __name__ == \"__main__\":\n    import sys\n    main(sys.argv[1:])\n"

    # Insert the module-level main function before the __name__ block
    # Find the last class definition end, insert after it
    class_end_match = None
    for match in re.finditer(r'^class\s+' + re.escape(main_class) + r'\b', final_text, re.MULTILINE):
        # Find the end of this class — next top-level def/class or end of file
        start = match.start()
        class_text = final_text[start:]
        # Find the last method in the class
        last_method = None
        for lm in re.finditer(r'\n    def\s+\w+', class_text):
            last_method = lm
        if last_method:
            # Find the end of the last method
            method_body = class_text[last_method.end():]
            # Count until next def/class at class level or dedent
            end_pos = last_method.end()
            for em in re.finditer(r'\n(?:def |class |@)', method_body):
                end_pos += em.start()
                break
            else:
                end_pos = len(class_text)
            class_end_match = start + end_pos
        else:
            class_end_match = start + len(class_text)

    if class_end_match:
        final_text = final_text[:class_end_match] + "".join(module_main_lines) + final_text[class_end_match:]
    else:
        # Fallback: prepend before __name__ block
        if "__name__" in final_text:
            name_idx = final_text.index("if __name__")
            final_text = final_text[:name_idx] + "".join(module_main_lines) + final_text[name_idx:]
        else:
            final_text += "\n" + "".join(module_main_lines)

    return final_text


# ── 13. Exception Signature Mismatch ─────────────────────────────────────────

def _fix_exception_signature_mismatch(source: str) -> str:
    """
    The LLM sometimes defines custom exception classes with multi-arg __init__
    but then raises them with fewer arguments.

    Example:
        class ParseFailureException(Exception):
            def __init__(self, message: Any, cause: Any):
                ...
        raise ParseFailureException("Cannot parse null string")  # Missing cause!

    This fills in None for missing positional arguments in raise statements.

    Strategy:
    1. Find all custom exception class definitions and their __init__ signatures
    2. Find all `raise ExceptionName(...)` calls
    3. If a raise call has fewer args than __init__ requires, fill None for missing
    """
    lines = source.splitlines(keepends=True)

    # Step 1: Build a map of exception class names → required arg count
    exc_sig_map: dict[str, int] = {}
    for i, line in enumerate(lines):
        stripped = line.strip()
        # Match class declaration that inherits from Exception
        m = re.match(r'^class\s+(\w+Exception\w*)\b.*\(.*(?:Exception|BaseException|Error)\b', stripped)
        if not m:
            continue
        exc_name = m.group(1)

        # Find the __init__ method in the following lines
        for j in range(i + 1, min(i + 30, len(lines))):
            init_line = lines[j].strip()
            # Match def __init__(self, ...):
            init_match = re.match(r'def\s+__init__\s*\(\s*self\s*,?\s*(.*?)\)\s*(?:->\s*\S+\s*)?:', init_line)
            if init_match:
                params_str = init_match.group(1).strip()
                if not params_str:
                    exc_sig_map[exc_name] = 0
                else:
                    # Count non-default parameters
                    params = [p.strip() for p in params_str.split(',')]
                    required = sum(1 for p in params if '=' not in p and p and p != 'self')
                    exc_sig_map[exc_name] = required
                break

    if not exc_sig_map:
        return source

    # Step 2: Fix raise statements with mismatched arg counts
    result = []
    for line in lines:
        stripped = line.strip()
        # Match `raise ExceptionName(arg1, arg2, ...)` — but NOT `raise X as e`
        raise_match = re.match(r'^(\s*)raise\s+(\w+Exception\w*)\s*\((.*?)\)\s*$', line)
        if raise_match:
            indent = raise_match.group(1)
            exc_name = raise_match.group(2)
            args_str = raise_match.group(3).strip()

            if exc_name in exc_sig_map:
                required = exc_sig_map[exc_name]
                # Count current args (handle simple cases — no nested parens counting)
                current_args = _split_args_simple(args_str)
                current_count = len([a for a in current_args if a])  # non-empty

                if current_count < required:
                    # Fill missing args with None
                    missing = required - current_count
                    new_args = args_str + ', ' + ', '.join(['None'] * missing)
                    result.append(f"{indent}raise {exc_name}({new_args})\n")
                    continue

        result.append(line)

    return "".join(result)


def _split_args_simple(args_str: str) -> list[str]:
    """Split comma-separated args, respecting parentheses nesting."""
    args: list[str] = []
    current: list[str] = []
    depth = 0
    for ch in args_str:
        if ch == ',' and depth == 0:
            args.append("".join(current).strip())
            current = []
        else:
            if ch in '([{':
                depth += 1
            elif ch in ')]}':
                depth -= 1
            current.append(ch)
    if current:
        args.append("".join(current).strip())
    return args


# ── 14. if __name__ args Hallucination Fix ───────────────────────────────────

def _fix_name_main_args_hallucination(source: str) -> str:
    """
    The LLM sometimes generates this in the if __name__ == "__main__" block:
        main(sys.argv[1:] if args is None else args)
    The variable `args` does NOT exist in module-level scope. This fixes it to:
        main(sys.argv[1:])

    Also catches any other reference to `args` in the __name__ block.
    """
    # Pattern 1: main(sys.argv[1:] if args is None else args)
    source = re.sub(
        r'main\(sys\.argv\[1:\]\s*if\s+args\s+is\s+None\s+else\s+args\)',
        'main(sys.argv[1:])',
        source,
    )

    # Pattern 2: Any function call with `if args is None else args` pattern
    source = re.sub(
        r'(\w+)\(sys\.argv\[1:\]\s*if\s+args\s+is\s+None\s+else\s+args\)',
        r'\1(sys.argv[1:])',
        source,
    )

    return source


# ── 15. Dead UI Method Removal ───────────────────────────────────────────────

# Deprecated Java GUI frameworks that trigger the "Dead Code" rule
DEAD_GUI_IMPORTS = (
    "java.applet", "java.awt", "javax.swing",
)

# GUI inheritance that must be stripped
GUI_BASE_CLASSES = (
    "Applet", "JApplet", "Frame", "JFrame", "Panel", "JPanel",
    "Dialog", "JDialog", "Window", "JWindow", "Canvas",
)

# UI lifecycle / event method names to delete entirely
DEAD_UI_METHOD_NAMES = {
    # Drawing/rendering
    "paint", "repaint", "update", "paintComponent", "paintChildren",
    "paintBorder", "paintImmediately",
    # Applet lifecycle (NOT Python __init__)
    "init", "start", "stop", "destroy",
    # Mouse events
    "mouseClicked", "mousePressed", "mouseReleased",
    "mouseEntered", "mouseExited", "mouseMoved", "mouseDragged",
    # Key events
    "keyPressed", "keyReleased", "keyTyped",
    # Window events
    "windowOpened", "windowClosing", "windowClosed",
    "windowActivated", "windowDeactivated", "windowIconified",
    "windowDeiconified",
    # Focus events
    "focusGained", "focusLost",
    # Component events
    "componentResized", "componentMoved", "componentShown", "componentHidden",
    # Action events (if purely UI-bound — we check heuristically)
    "actionPerformed",
}


def _remove_dead_ui_methods(source: str) -> str:
    """
    Detect and remove deprecated Java GUI methods from translated Python output.

    Strategy:
    1. Check if file contains dead GUI imports or extends a GUI base class
    2. If so, delete methods matching DEAD_UI_METHOD_NAMES
    3. Remove GUI-related inheritance from class declarations
    4. Remove references to Graphics objects (g.drawString, g.setColor, etc.)

    Each removed method is replaced with a comment explaining why.
    """
    lines = source.splitlines(keepends=True)

    # Detect dead GUI context
    has_dead_gui = False
    for line in lines:
        stripped = line.strip()
        # Check imports
        if any(prefix in stripped for prefix in DEAD_GUI_IMPORTS):
            has_dead_gui = True
            break
        # Check class inheritance
        if re.match(r'^class\s+\w+', stripped):
            for base in GUI_BASE_CLASSES:
                if re.search(rf'\b{base}\b', stripped):
                    has_dead_gui = True
                    break
        if has_dead_gui:
            break

    if not has_dead_gui:
        return source

    # Remove GUI-related inheritance from class declarations
    result = []
    for line in lines:
        stripped = line.strip()
        if re.match(r'^class\s+\w+', stripped):
            # Remove GUI base classes from inheritance
            for base in GUI_BASE_CLASSES:
                # Remove `, Base` or `Base,` or `(Base)` patterns
                line = re.sub(rf',?\s*{base}\b', '', line)
                line = re.sub(rf'\b{base}\s*,?\s*', '', line)
            # Clean up empty parens: `class Foo():` → `class Foo:`
            line = re.sub(r'class\s+(\w+)\s*\(\s*\)\s*:', r'class \1:', line)
        result.append(line)

    lines = result

    # Remove dead UI methods
    result = []
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        # Detect method definition that matches a dead UI method name
        method_match = re.match(r'^(\s*)def\s+(\w+)\s*\(', line)
        if method_match:
            method_name = method_match.group(2)
            indent = method_match.group(1)

            if method_name in DEAD_UI_METHOD_NAMES:
                # Skip the entire method body
                body_indent = indent + "    "
                j = i + 1
                while j < len(lines):
                    bl = lines[j]
                    if bl.strip() == "":
                        j += 1
                        continue
                    bl_indent = len(bl) - len(bl.lstrip())
                    if bl_indent <= len(indent) and bl.strip():
                        break  # back to class level or outer scope
                    j += 1

                # Replace with comment
                result.append(
                    f"{indent}# REMOVED: def {method_name}(...) — deprecated GUI method\n"
                )
                i = j
                continue

            # Check for Graphics parameter: def paint(self, g: Any) etc.
            params_match = re.search(r'def\s+\w+\s*\(([^)]*)\)', line)
            if params_match:
                params = params_match.group(1)
                # Detect Graphics, Graphics2D, Color, Event, MouseEvent etc.
                if re.search(r'\b(Graphics|Graphics2D|Color|Event|MouseEvent|KeyEvent|ActionEvent)\b', params):
                    # Skip this method
                    j = i + 1
                    while j < len(lines):
                        bl = lines[j]
                        if bl.strip() == "":
                            j += 1
                            continue
                        bl_indent = len(bl) - len(bl.lstrip())
                        if bl_indent <= len(indent) and bl.strip():
                            break
                        j += 1
                    result.append(
                        f"{indent}# REMOVED: def {method_name}(...) — deprecated GUI method with Graphics/Event parameter\n"
                    )
                    i = j
                    continue

        result.append(line)
        i += 1

    # Remove Graphics/Event method calls within remaining methods
    final_text = "".join(result)
    # Remove g.drawString(...), g.setColor(...), g.fillRect(...), etc.
    final_text = re.sub(
        r'[ \t]*\w+\.(drawString|drawRect|fillRect|drawLine|setColor|setFont|drawImage|clearRect|clipRect)\(.*?\)\n?',
        lambda m: m.group(0).rstrip() + '  # REMOVED: deprecated Graphics call\n',
        final_text,
    )
    # Remove repaint(), revalidate() calls
    final_text = re.sub(
        r'[ \t]*self\.(repaint|revalidate|validate|setPreferredSize|setSize|setLocation|setBounds)\(.*?\)\n?',
        lambda m: m.group(0).rstrip() + '  # REMOVED: deprecated GUI lifecycle call\n',
        final_text,
    )

    return final_text


# ── 16. GUI Class Renaming ───────────────────────────────────────────────────

# Suffix mapping: UI suffix → Business logic suffix
_GUI_RENAME_MAP = {
    "Applet":  "Service",
    "Frame":   "Controller",
    "JFrame":  "Controller",
    "Panel":   "Manager",
    "JPanel":  "Manager",
    "Window":  "Service",
    "Dialog":  "Handler",
    "JDialog": "Handler",
}


def _rename_gui_class_artifacts(source: str, file_stem: str = "") -> str:
    """
    Rename classes with UI-related suffixes to business logic equivalents.

    Examples:
        StockTickerApplet → StockTickerService
        MainFrame → MainController
        DataPanel → DataManager

    Also updates all references to the class within the file.
    """
    lines = source.splitlines(keepends=True)

    # Find class declarations with GUI suffixes
    class_name_map: dict[str, str] = {}
    for line in lines:
        stripped = line.strip()
        m = re.match(r'^class\s+(\w+)', stripped)
        if m:
            class_name = m.group(1)
            for gui_suffix, business_suffix in _GUI_RENAME_MAP.items():
                if class_name.endswith(gui_suffix) and len(class_name) > len(gui_suffix):
                    new_name = class_name[: -len(gui_suffix)] + business_suffix
                    class_name_map[class_name] = new_name
                    break

    if not class_name_map:
        return source

    # Replace all occurrences
    result = source
    for old_name, new_name in class_name_map.items():
        # Replace class declaration
        result = re.sub(
            rf'\bclass\s+{re.escape(old_name)}\b',
            f'class {new_name}',
            result,
        )
        # Replace references (inheritance, type hints, instantiation)
        result = re.sub(
            rf'\b{re.escape(old_name)}\b',
            new_name,
            result,
        )

    return result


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
