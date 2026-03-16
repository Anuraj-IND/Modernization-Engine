"""
knowledge_base.py  (cross_language / java_to_python)
Stores public Python interface stubs for already-translated files.
Stubs use Python type hints — NOT Java signatures.
Used to give the LLM context on what dependencies look like after translation.
"""

import json
import re
from pathlib import Path


class KnowledgeBase:
    def __init__(self, kb_file: Path):
        self.kb_file = kb_file
        self._data: dict[str, str] = {}  # file_id → python stub string
        self._load()

    def _load(self):
        if self.kb_file.exists():
            with open(self.kb_file, "r", encoding="utf-8") as f:
                self._data = json.load(f)

    def _save(self):
        self.kb_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.kb_file, "w", encoding="utf-8") as f:
            json.dump(self._data, f, indent=2)

    def store(self, file_id: str, translated_python_source: str):
        """Extract public Python interface from translated source and store it."""
        stub = extract_python_interface(translated_python_source)
        self._data[file_id] = stub
        self._save()

    def get(self, file_id: str) -> str | None:
        return self._data.get(file_id)

    def get_many(self, file_ids: list[str]) -> str:
        """Return concatenated stubs for a list of file IDs."""
        parts = []
        for fid in file_ids:
            stub = self._data.get(fid)
            if stub:
                parts.append(f"# === {fid} ===\n{stub}")
        return "\n\n".join(parts)

    def has(self, file_id: str) -> bool:
        return file_id in self._data


def extract_python_interface(python_source: str) -> str:
    """
    Extract public class definitions with method signatures (no bodies).
    Skips private methods (starting with _).
    Preserves type hints in signatures.
    Returns a stub string suitable for LLM context.
    """
    lines = python_source.splitlines()
    result = []
    i = 0
    indent_unit = 4

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        # Class definition — always include
        if re.match(r"^class\s+\w+", stripped):
            result.append(line)
            i += 1
            continue

        # Decorators for methods — include if next def is public
        if stripped.startswith("@") and i + 1 < len(lines):
            next_stripped = lines[i + 1].strip()
            if re.match(r"^def\s+[^_]", next_stripped):
                result.append(line)
            i += 1
            continue

        # Public method definition — include signature, replace body with ...
        if re.match(r"^def\s+[^_]", stripped) or re.match(r"^\s+def\s+[^_]", line):
            result.append(line.rstrip())
            # Skip body lines until we hit the next same-or-lower indent def/class or EOF
            base_indent = len(line) - len(line.lstrip())
            i += 1
            # Skip docstring if present
            if i < len(lines):
                next_s = lines[i].strip()
                if next_s.startswith('"""') or next_s.startswith("'''"):
                    # consume until closing quotes
                    quote = next_s[:3]
                    if next_s.count(quote) >= 2:
                        # single-line docstring
                        result.append(lines[i].rstrip())
                        i += 1
                    else:
                        result.append(lines[i].rstrip())
                        i += 1
                        while i < len(lines) and quote not in lines[i]:
                            i += 1
                        if i < len(lines):
                            result.append(lines[i].rstrip())
                            i += 1
            # Add ellipsis stub and skip remaining body
            result.append(" " * (base_indent + indent_unit) + "...")
            while i < len(lines):
                next_indent = len(lines[i]) - len(lines[i].lstrip())
                next_s = lines[i].strip()
                if next_s == "":
                    i += 1
                    continue
                if next_indent <= base_indent:
                    break
                i += 1
            result.append("")  # blank line after method stub
            continue

        # Module-level constants (UPPER_CASE = value)
        if re.match(r"^[A-Z_][A-Z0-9_]*\s*=", stripped):
            result.append(line)
            i += 1
            continue

        # Top-level imports — include
        if stripped.startswith("import ") or stripped.startswith("from "):
            result.append(line)
            i += 1
            continue

        i += 1

    return "\n".join(result)