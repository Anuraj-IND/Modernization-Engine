"""
knowledge_base.py  (same_language)
Stores rich semantic stubs of transformed Java files.
Includes: class hierarchy, ALL public method signatures with param names/types,
public fields, constants, and class-level javadoc summary.
Never stores method bodies. Used as deterministic RAG context for downstream files.
"""

import json
import re
from pathlib import Path


class KnowledgeBase:
    def __init__(self, kb_file: Path):
        self.kb_file = kb_file
        self._data: dict[str, str] = {}
        self._load()

    def _load(self):
        if self.kb_file.exists():
            with open(self.kb_file, "r", encoding="utf-8") as f:
                self._data = json.load(f)

    def _save(self):
        self.kb_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.kb_file, "w", encoding="utf-8") as f:
            json.dump(self._data, f, indent=2)

    def store(self, file_id: str, transformed_source: str):
        stub = extract_java_semantic_stub(transformed_source)
        self._data[file_id] = stub
        self._save()

    def get(self, file_id: str) -> str | None:
        return self._data.get(file_id)

    def get_many(self, file_ids: list[str]) -> str:
        parts = []
        for fid in file_ids:
            stub = self._data.get(fid)
            if stub:
                parts.append(f"// === {fid} ===\n{stub}")
        return "\n\n".join(parts)

    def get_dict(self, file_ids: list[str]) -> dict[str, str]:
        res = {}
        for fid in file_ids:
            stub = self._data.get(fid)
            if stub:
                res[fid] = stub
        return res

    def has(self, file_id: str) -> bool:
        return file_id in self._data


def extract_java_semantic_stub(java_source: str) -> str:
    """
    Extract a rich semantic stub from Java source:
    - Package declaration
    - All imports (for type context)
    - Class/interface/record/enum declaration with extends/implements
    - Class-level Javadoc (first 3 lines only)
    - ALL public and protected fields with types
    - ALL public and protected method signatures (no bodies) including params with names
    - Static constants
    Produces a stub that gives the LLM full type and API knowledge without body noise.
    """
    lines = java_source.splitlines()
    result = []
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        stripped = line.strip()

        # Package declaration
        if stripped.startswith("package "):
            result.append(line)
            i += 1
            continue

        # Import statements
        if stripped.startswith("import "):
            result.append(line)
            i += 1
            continue

        # Javadoc block — capture and truncate to 3 lines
        if stripped.startswith("/**"):
            doc_lines = [line]
            i += 1
            count = 1
            while i < n and "*/" not in lines[i]:
                if count < 3:
                    doc_lines.append(lines[i])
                count += 1
                i += 1
            if i < n:
                doc_lines.append(lines[i])  # closing */
                i += 1
            result.extend(doc_lines)
            continue

        # Type declarations (class / interface / record / enum / @interface)
        if re.match(r"^\s*(public\s+)?(abstract\s+|final\s+|sealed\s+)?(class|interface|record|enum|@interface)\s+", line):
            result.append(line)
            i += 1
            continue

        # Public/protected fields and constants
        if re.match(r"^\s*(public|protected)\s+", stripped):
            # Method signature detection — has ( before {
            if "{" in line and "(" in line:
                open_paren = line.find("(")
                open_brace = line.find("{")
                if open_paren < open_brace:
                    # It's a method — emit signature stub
                    sig = line[:open_brace].rstrip()
                    if not sig.endswith(";"):
                        sig += ";"
                    result.append(sig)
                    # Skip method body
                    depth = line.count("{") - line.count("}")
                    i += 1
                    while i < n and depth > 0:
                        depth += lines[i].count("{") - lines[i].count("}")
                        i += 1
                    result.append("")
                    continue
                else:
                    # Field with initializer — emit declaration only
                    result.append(line.rstrip())
                    i += 1
                    continue
            elif "(" in line and "{" not in line:
                # Multi-line method signature
                sig_parts = [line.rstrip()]
                i += 1
                while i < n and "{" not in lines[i] and ";" not in lines[i]:
                    sig_parts.append(lines[i].rstrip())
                    i += 1
                if i < n:
                    if "{" in lines[i]:
                        # Add closing of signature
                        before_brace = lines[i][:lines[i].index("{")].rstrip()
                        if before_brace.strip():
                            sig_parts.append(before_brace)
                        sig = " ".join(p.strip() for p in sig_parts)
                        if not sig.endswith(";"):
                            sig += ";"
                        result.append(sig)
                        # Skip body
                        depth = lines[i].count("{") - lines[i].count("}")
                        i += 1
                        while i < n and depth > 0:
                            depth += lines[i].count("{") - lines[i].count("}")
                            i += 1
                    else:
                        sig_parts.append(lines[i].rstrip())
                        result.append(" ".join(p.strip() for p in sig_parts))
                        i += 1
                result.append("")
                continue
            else:
                # Simple field declaration
                result.append(line.rstrip())
                i += 1
                continue

        # Closing braces at class level
        if stripped == "}":
            result.append(line)
            i += 1
            continue

        i += 1

    return "\n".join(result)