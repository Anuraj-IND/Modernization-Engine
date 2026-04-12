
"""
llm_transformer.py  (cross_language / java_to_python)

Pipeline per file:
  1. build_python_skeleton()     - deterministic from Phase 1 IR (no LLM)
  2. call_gemma()                - LLM fills method BODIES ONLY
  3. clean_llm_output()          - strip think blocks / fences (NO html-strip munch)
  4. revert_renamed_methods()    - camelCase guard
  5. post_process()              - labeled loops, java imports, etc.
  6. validate_python_syntax()    - ast.parse
  7. On both attempts fail -> return bare skeleton (valid Python, empty bodies)

KEY FIX: The "Munch Bug" - previous clean_llm_output() had:
    re.sub(r"<[^>]+>", "", raw)
This ate valid Python comparisons like `if p < 0:` whenever `>` appeared
later in the text. It is COMPLETELY REMOVED. Only <think> blocks are stripped.
"""

import os
import re
import ast
import json
import sys
import io
import random
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
load_dotenv()

# Force UTF-8 encoding for stdout/stderr on Windows
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

from google import genai

try:
    from python_postprocessor import post_process as _post_process
    _HAS_POSTPROCESSOR = True
except ImportError:
    try:
        from phase3.cross_language.java_to_python.llm.python_postprocessor import post_process as _post_process
        _HAS_POSTPROCESSOR = True
    except ImportError:
        _HAS_POSTPROCESSOR = False

GEMMA_API_KEY  = os.environ.get("GEMMA_API_KEY", "")
_genai_client  = genai.Client(api_key=GEMMA_API_KEY)
DEFAULT_MODEL  = "gemma-4-31b-it"

# Gemma fallback chain — if one model gets 503'd, try the next
GEMMA_FALLBACKS = ["gemma-4-31b-it", "gemma-4-26b-a4b-it"]

# ── Multi-Model Tiering (Free Tier) ──────────────────────────────────────────

def pick_model(java_source: str, file_id: str = "") -> str:
    """
    Select the best model for a given Java source file.
    Simplified approach — gemini-2.5-flash-lite removed (500 errors).
    gemma-4-31b-it handles all cases (code-specialized, stable).
    gemma-4-26b-a4b-it used as fallback for 500/503.
    """
    return "gemma-4-31b-it"  # All files go here — stable, 30 RPM


# ─────────────────────────────────────────────────────────────────────────────
# SKELETON BUILDER  (deterministic — uses Phase 1 IR data, no LLM)
# ─────────────────────────────────────────────────────────────────────────────

_JAVA_TO_PY_TYPES = {
    "void": "None", "int": "int", "long": "int",
    "double": "float", "float": "float",
    "boolean": "bool", "String": "str",
    "Integer": "int", "Long": "int", "Double": "float",
    "Boolean": "bool", "Object": "Any",
    "Vector": "list", "ArrayList": "list",
    "Hashtable": "dict", "HashMap": "dict",
}


def _java_type_to_python(java_type: str) -> str:
    if not java_type:
        return "None"
    base = re.sub(r"<.*>", "", java_type).strip()
    return _JAVA_TO_PY_TYPES.get(base, "Any")


def build_python_skeleton(
    class_name: str,
    procedures: list[dict],
    data_structures: list[dict],
    dep_imports: list[str] | None = None,
) -> str:
    """
    Build a syntactically valid Python skeleton from Phase 1 IR data.

    Every method gets `...` as its body — LLM will fill these in.
    The skeleton itself is always valid Python (ast.parse passes).

    Parameters
    ----------
    class_name      : Java class name (preserved exactly)
    procedures      : list of procedure dicts from ir_registry
    data_structures : list of data structure dicts
    dep_imports     : list of "from .X import Y" strings for TYPE_CHECKING block
    """
    dep_imports = dep_imports or []
    lines: list[str] = []

    # Imports
    lines.append("from __future__ import annotations")
    lines.append("from typing import TYPE_CHECKING, Optional, List, Dict, Any")
    lines.append("")
    if dep_imports:
        lines.append("if TYPE_CHECKING:")
        for imp in dep_imports:
            lines.append(f"    {imp}")
        lines.append("")

    # Class
    lines.append(f"class {class_name}:")
    lines.append("")

    # __init__ — find constructor procedure
    ctor = next(
        (p for p in procedures if p.get("name") in ("__init__", class_name)), None
    )
    if ctor:
        params = ctor.get("parameters", [])
        param_str = (", " + ", ".join(f"{p}: Any" for p in params)) if params else ""
        lines.append(f"    def __init__(self{param_str}):")
    else:
        lines.append(f"    def __init__(self):")

    # Field placeholders
    fields = []
    for ds in data_structures:
        for f in (ds.get("fields") or ds.get("metadata", {}).get("fields", [])):
            fname = f.get("name", "")
            if fname:
                fields.append(fname)

    if fields:
        for fname in fields:
            lines.append(f"        self._{fname}: Any = None")
    else:
        lines.append("        ...")
    lines.append("")

    # Method stubs
    for proc in procedures:
        name = proc.get("name", "")
        if not name or name == class_name:
            continue
        params   = proc.get("parameters", [])
        ret_type = _java_type_to_python(proc.get("return_type") or "")
        param_str = (", " + ", ".join(f"{p}: Any" for p in params)) if params else ""
        lines.append(f"    def {name}(self{param_str}) -> {ret_type}:")
        lines.append(f"        ...")
        lines.append("")

    if not any("def " in l for l in lines):
        lines.append("    pass")
        lines.append("")

    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# BODY-ONLY PROMPT
# ─────────────────────────────────────────────────────────────────────────────

def build_body_prompt(
    skeleton: str,
    java_source: str,
    dep_stubs: str,
    semantic_context: str,
    rules: str,
    file_tree: str = "",
) -> str:
    parts = []
    parts.append(rules.strip())

    if file_tree and file_tree.strip():
        parts.append(
            "## Project File Tree (for import resolution)\n"
            "The directory structure below shows where all files live relative to each other.\n"
            "When writing imports, USE THIS TREE to determine the correct path.\n"
            "Example: if Main.py is in `com/pyboss/` and Order.py is in `com/pyboss/domain/`,\n"
            "write: `from .domain.Order import Order`\n\n"
            + file_tree.strip()
        )

    if semantic_context.strip():
        parts.append(
            "## Architectural Context (read-only reference)\n"
            + semantic_context.strip()
        )

    if dep_stubs.strip():
        parts.append(
            "## Already-Translated Dependency Stubs (Python)\n"
            "Use for type reference only. DO NOT re-translate.\n\n"
            + dep_stubs.strip()
        )

    parts.append(
        "## Original Java Source\n"
        f"```java\n{java_source.strip()}\n```"
    )

    parts.append(
        "## Python Skeleton — FILL BODIES ONLY\n"
        "The structure below is FIXED. Replace every `...` with the correct Python body.\n"
        "DO NOT change class name, method names, or signatures.\n"
        "DO NOT add new classes or methods.\n"
        "Return the COMPLETE file with all `...` replaced.\n\n"
        f"```python\n{skeleton.strip()}\n```"
    )

    parts.append(
        "## Your Task\n"
        "Return the skeleton above with every `...` replaced by correct Python. "
        "Return ONLY Python source. No explanation. No markdown fences."
    )

    return "\n\n---\n\n".join(parts)


# ─────────────────────────────────────────────────────────────────────────────
# GEMMA CALL
# ─────────────────────────────────────────────────────────────────────────────

def call_gemma(prompt: str, model: str = DEFAULT_MODEL) -> str:
    system_rules = (
        "You are an expert Python Software Engineer. "
        "Translate legacy Java to Python 3.12+. "
        "Return ONLY clean Python. No markdown. No explanation.\n"
        "NEVER use Java labeled loops (OUTER:, break OUTER) — syntax error.\n"
        "NEVER write ++var or --var — Python has no increment operators.\n"
        "NEVER import java.*, javax.*, sun.*.\n"
        "Enum.name is a property — write .name not .name()."
    )

    full_prompt = f"{system_rules}\n\n{prompt}"
    try:
        full_response = []
        for chunk in _genai_client.models.generate_content_stream(
            model=model,
            contents=full_prompt,
        ):
            if chunk.text:
                full_response.append(chunk.text)
                try:
                    print(chunk.text, end="", flush=True)
                except (UnicodeEncodeError, UnicodeDecodeError):
                    safe_text = chunk.text.encode("ascii", errors="replace").decode("ascii")
                    print(safe_text, end="", flush=True)
        print()
        return "".join(full_response).strip()
    except Exception as e:
        raise RuntimeError(f"Gemma API failed: {e}")


# ─────────────────────────────────────────────────────────────────────────────
# OUTPUT CLEANING — MUNCH BUG FIXED
# ─────────────────────────────────────────────────────────────────────────────

def clean_llm_output(raw: str) -> str:
    """
    Strip LLM noise. Return bare Python.

    THE MUNCH BUG IS FIXED HERE.
    The previous version ran:
        re.sub(r"<[^>]+>", "", raw)
    to strip "HTML tags". This silently ate valid Python like:
        if p < 0:       (the < 0: part matched when > appeared later)
        return d < datetime.datetime(1999, 12, 31)
    producing:
        if p bool:     ← SyntaxError (the "token truncation" was actually this)
    This regex is COMPLETELY REMOVED.

    We only strip:
      1. <think>...</think> blocks  — lazily matched, won't eat code
      2. Markdown code fences       — ``` blocks
    """
    raw = raw.strip()

    # 1. Strip <think>...</think> ONLY — lazy match prevents eating code
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()

    # 2. Extract last markdown fence block if present
    fence_blocks = list(re.finditer(
        r"```[^\n]*\n(.*?)```",
        raw,
        flags=re.DOTALL,
    ))
    if fence_blocks:
        return fence_blocks[-1].group(1).strip()

    return raw.strip()


# ─────────────────────────────────────────────────────────────────────────────
# VALIDATION
# ─────────────────────────────────────────────────────────────────────────────

def validate_python_syntax(source: str) -> tuple[bool, str]:
    try:
        ast.parse(source)
        return True, ""
    except SyntaxError as e:
        lines = source.splitlines()
        if e.lineno:
            start = max(0, e.lineno - 3)
            end   = min(len(lines), e.lineno + 2)
            ctx   = "\n".join(
                f"  {'>>>' if i + 1 == e.lineno else '   '} {i+1:4}: {lines[i]}"
                for i in range(start, end)
            )
            return False, f"SyntaxError at line {e.lineno}: {e.msg}\n{ctx}"
        return False, f"SyntaxError: {e.msg}"


# ─────────────────────────────────────────────────────────────────────────────
# CAMELCASE REVERT
# ─────────────────────────────────────────────────────────────────────────────

def _camel_to_snake(name: str) -> str:
    s = re.sub(r"([A-Z])", r"_\1", name)
    return s.lstrip("_").lower()


def build_name_revert_map(java_source: str) -> dict[str, str]:
    camel_pattern = re.compile(r"\b([a-z][a-zA-Z0-9]*[A-Z][a-zA-Z0-9]*)\b")
    names: set[str] = set()
    for m in camel_pattern.finditer(java_source):
        names.add(m.group(1))
    revert_map: dict[str, str] = {}
    for name in names:
        snake = _camel_to_snake(name)
        if snake != name:
            revert_map[snake] = name
    return revert_map


def revert_renamed_methods(python_source: str, revert_map: dict[str, str]) -> str:
    if not revert_map:
        return python_source
    reverted = python_source
    for snake, camel in revert_map.items():
        reverted = re.sub(r"\b" + re.escape(snake) + r"\b", camel, reverted)
    return reverted


def apply_post_processing(source: str, file_stem: str = "") -> tuple[str, list[str]]:
    if not _HAS_POSTPROCESSOR:
        return source, []
    original    = source
    fixed       = _post_process(source, file_stem=file_stem)
    fixes: list[str] = []
    if original.splitlines() != fixed.splitlines():
        fixes.append(f"{abs(len(fixed.splitlines()) - len(original.splitlines()))} line delta")
    return fixed, fixes


# ─────────────────────────────────────────────────────────────────────────────
# SKELETON BODY MERGER
# ─────────────────────────────────────────────────────────────────────────────

def _merge_bodies_into_skeleton(skeleton: str, bodies_source: str) -> str:
    """
    If LLM returns only method bodies, inject them into skeleton stubs.
    Matches by method name.
    """
    stub_pattern    = re.compile(r"(    def (\w+)[^\n]+:\n)        \.\.\.", re.MULTILINE)
    body_def_pattern = re.compile(r"    def (\w+)[^\n]+:\n((?:        [^\n]*\n?)+)", re.MULTILINE)

    body_map: dict[str, str] = {}
    for m in body_def_pattern.finditer(bodies_source):
        body_map[m.group(1)] = m.group(2)

    if not body_map:
        return skeleton

    def replace_stub(m: re.Match) -> str:
        sig  = m.group(1)
        name = m.group(2)
        if name in body_map:
            return sig + body_map[name]
        return m.group(0)

    return stub_pattern.sub(replace_stub, skeleton)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN TRANSFORMER
# ─────────────────────────────────────────────────────────────────────────────

class LLMTransformer:
    def __init__(self, model: str = DEFAULT_MODEL):
        self.model = model

    def transform(
        self,
        prompt: str,
        file_id: str,
        original_java_source: str = "",
    ) -> tuple[str | None, str | None]:
        """Full-file translation (used when no IR is available or for small files)."""
        file_stem  = Path(file_id).stem
        revert_map = build_name_revert_map(original_java_source) if original_java_source else {}
        if revert_map:
            print(f"  [POST-PROC] Will revert {len(revert_map)} camelCase name(s).")

        for attempt in range(1, 3):
            try:
                raw = call_gemma(prompt, self.model)
            except RuntimeError as e:
                err_str = str(e)
                # Don't consume retries on rate limit / overload errors
                # Let _call_with_retry handle model rotation
                if "503" in err_str or "429" in err_str:
                    return None, err_str
                return None, err_str

            source = clean_llm_output(raw)
            if not source:
                if attempt == 1:
                    print(f"  [WARN] Empty response, retrying...")
                    continue
                return None, "Empty response on both attempts."

            source = revert_renamed_methods(source, revert_map)
            source, fixes = apply_post_processing(source, file_stem=file_stem)
            if fixes:
                print(f"  [POST-PROC] {'; '.join(fixes)}")

            is_valid, error_msg = validate_python_syntax(source)
            if is_valid:
                return source, None

            print(f"  [WARN] Attempt {attempt} syntax error for {file_id}:")
            for line in error_msg.splitlines()[:7]:
                print(f"         {line}")
            if attempt < 2:
                print(f"  [INFO] Retrying...")

        return None, f"Syntax validation failed after retry."

    def transform_with_skeleton(
        self,
        skeleton: str,
        java_source: str,
        dep_stubs: str,
        semantic_context: str,
        rules: str,
        file_id: str,
        file_tree: str = "",
    ) -> tuple[str | None, str | None]:
        """
        Skeleton-first translation.
        LLM fills ONLY method bodies into the pre-built deterministic structure.
        If both attempts fail, returns the bare skeleton (valid Python, empty bodies).
        """
        file_stem  = Path(file_id).stem
        revert_map = build_name_revert_map(java_source)
        if revert_map:
            print(f"  [SKEL] Will revert {len(revert_map)} camelCase name(s).")

        prompt = build_body_prompt(skeleton, java_source, dep_stubs, semantic_context, rules, file_tree)

        for attempt in range(1, 3):
            try:
                raw = call_gemma(prompt, self.model)
            except RuntimeError as e:
                err_str = str(e)
                # Don't consume retries on rate limit / overload errors
                # Let _call_with_retry handle model rotation
                if "503" in err_str or "429" in err_str:
                    return None, err_str
                return None, err_str

            source = clean_llm_output(raw)
            if not source:
                if attempt == 1:
                    print(f"  [WARN] Empty response, retrying...")
                    continue
                break

            # If LLM returned bodies-only (no class decl), merge into skeleton
            if not re.search(r"^class\s+\w+", source, re.MULTILINE):
                print(f"  [SKEL] Bodies-only response — merging into skeleton.")
                source = _merge_bodies_into_skeleton(skeleton, source)

            source = revert_renamed_methods(source, revert_map)
            source, fixes = apply_post_processing(source, file_stem=file_stem)
            if fixes:
                print(f"  [POST-PROC] {'; '.join(fixes)}")

            is_valid, error_msg = validate_python_syntax(source)
            if is_valid:
                return source, None

            print(f"  [WARN] Attempt {attempt} skeleton syntax error for {file_id}:")
            for line in error_msg.splitlines()[:7]:
                print(f"         {line}")
            if attempt < 2:
                print(f"  [INFO] Retrying (skeleton mode)...")

        # Both attempts failed — return bare skeleton as fallback (always valid)
        print(f"  [SKEL] Falling back to bare skeleton for {file_id}.")
        is_skel_valid, _ = validate_python_syntax(skeleton)
        if is_skel_valid:
            return (
                skeleton.rstrip()
                + "\n\n# TODO: method bodies require manual implementation — LLM output failed validation\n",
                None,
            )
        return None, "Skeleton itself is invalid — check IR data."
