"""
engine/parsers/java_parser.py
==============================

Tree-sitter-based Java parser (new API: tree_sitter >= 0.22).

Output schema (matches builder.py expectations exactly):
  {
    "file_path": str,
    "package":   str | None,
    "imports":   [str],          # fully-qualified: "java.util.List"
    "classes": [
        {
            "class_name": str,
            "fields":  [{"name": str, "type": str | None}],
            "methods": [
                {
                    "method_name": str,
                    "parameters":  [str],   # parameter names
                    "return_type": str | None,
                    "calls":       [str],   # callee method names (deduped, filtered)
                    "start_line":  int,
                    "end_line":    int,
                }
            ]
        }
    ]
  }
"""

from pathlib import Path
from typing import List, Dict, Any, Optional
import re

from tree_sitter import Parser, Language
import tree_sitter_java


# Java standard-library method names that are noise as dependency signals
_NOISE_CALLS = {
    # Object
    "toString", "hashCode", "equals", "clone", "getClass",
    "notify", "notifyAll", "wait",
    # String
    "length", "charAt", "substring", "indexOf", "contains",
    "startsWith", "endsWith", "replace", "replaceAll",
    "trim", "strip", "split", "join", "format",
    "isEmpty", "isBlank", "toUpperCase", "toLowerCase",
    "valueOf", "parseInt", "parseLong", "parseDouble",
    # Collections
    "add", "remove", "get", "set", "put", "size",
    "contains", "containsKey", "containsValue",
    "isEmpty", "clear", "iterator", "stream",
    "forEach", "map", "filter", "collect",
    "toList", "toArray",
    # I/O / logging (very common, rarely a real architecture edge)
    "println", "print", "printf", "flush", "close",
    "debug", "info", "warn", "error", "trace", "log",
    # Builder / fluent patterns
    "build", "builder",
    # Misc
    "append", "insert", "delete",
    "intValue", "longValue", "doubleValue",
    "compareTo", "sort",
}


class JavaParser:

    def __init__(self, repo_root: str):
        self.repo_root     = Path(repo_root)
        self.JAVA_LANGUAGE = Language(tree_sitter_java.language())

    # --------------------------------------------------
    # Public API
    # --------------------------------------------------

    def parse_files(self, java_files: List[str]) -> List[Dict[str, Any]]:
        results = []
        for file_path in java_files:
            print(f"  ... Parsing Java: {file_path}")
            try:
                results.append(self.parse_file(file_path))
            except Exception as e:
                print(f"  !! Java parse error in {file_path}: {e}")
        return results

    def parse_file(self, relative_path: str) -> Dict[str, Any]:
        full_path = self.repo_root / relative_path

        with open(full_path, "rb") as f:
            source_bytes = f.read()

        parser = Parser(self.JAVA_LANGUAGE)
        tree   = parser.parse(source_bytes)
        root   = tree.root_node

        result: Dict[str, Any] = {
            "file_path": relative_path,
            "package":   None,
            "imports":   [],
            "classes":   [],
            "is_smelly": False,
        }

        self._walk_tree(root, source_bytes, result)

        # ── Regex Fallback: If Tree-sitter failed to find anything substantial ──
        if not result["classes"] or not result["package"]:
            self._regex_fallback_scan(source_bytes, result)

        # Catch the implicit dependencies
        self._collect_implicit_dependencies(root, source_bytes, result["imports"])
        return result

    def _regex_fallback_scan(self, src: bytes, result: dict):
        """
        Dirty regex scan for package and class/interface/enum/record names
        when the AST is broken by syntax errors.
        """
        text = src.decode("utf-8", errors="ignore")
        
        # Package
        if not result["package"]:
            pk_match = re.search(r"package\s+([\w\.]+);", text)
            if pk_match:
                result["package"] = pk_match.group(1)

        # Classes
        if not result["classes"]:
            # Pattern for: [modifiers] class/interface/enum/record Name ...
            # Using a simplified word-based capture
            cls_matches = re.finditer(r"\b(?:class|interface|enum|record)\s+([A-Za-z_]\w*)", text)
            found = False
            for m in cls_matches:
                name = m.group(1)
                # Avoid duplicates and common noise
                if name and not any(c["class_name"] == name for c in result["classes"]):
                    result["classes"].append({
                        "class_name": name,
                        "fields":  [],
                        "methods": [],
                    })
                    found = True
            
            if found:
                result["is_smelly"] = True
        
        # Imports (bonus)
        if not result["imports"]:
            imp_matches = re.finditer(r"import\s+([\w\.\*]+);", text)
            for m in imp_matches:
                imp = m.group(1)
                if imp not in result["imports"]:
                    result["imports"].append(imp)

    # --------------------------------------------------
    # Tree Traversal (top-level only)
    # --------------------------------------------------

    def _walk_tree(self, node, src: bytes, result: dict):
        t = node.type

        if t == "package_declaration":
            result["package"] = self._clean_import(self._text(src, node), "package")

        elif t == "import_declaration":
            imp = self._clean_import(self._text(src, node), "import")
            if imp:
                result["imports"].append(imp)

        elif t in ("class_declaration", "interface_declaration", "enum_declaration"):
            cls = self._extract_class(node, src, t)
            if cls:
                result["classes"].append(cls)

        # Only recurse at top level — class extraction handles its own body
        elif t == "program":
            for child in node.children:
                self._walk_tree(child, src, result)
            return

        for child in node.children:
            # Don't recurse into class bodies here; handled by _extract_class
            if t not in ("class_declaration", "interface_declaration",
                         "enum_declaration", "class_body",
                         "interface_body", "enum_body"):
                self._walk_tree(child, src, result)

    # --------------------------------------------------
    # Class / Interface / Enum
    # --------------------------------------------------

    def _extract_class(self, node, src: bytes, node_type: str) -> Optional[Dict[str, Any]]:
        class_name = None
        fields     = []
        methods    = []

        for child in node.children:
            ct = child.type

            if ct == "identifier" and class_name is None:
                class_name = self._text(src, child)

            elif ct in ("class_body", "interface_body", "enum_body"):
                for member in child.children:
                    mt = member.type

                    if mt == "field_declaration":
                        f = self._extract_field(member, src)
                        if f:
                            fields.append(f)

                    elif mt in ("method_declaration", "constructor_declaration"):
                        m = self._extract_method(member, src)
                        if m:
                            methods.append(m)

                    # Inner class → recurse
                    elif mt in ("class_declaration", "interface_declaration",
                                "enum_declaration"):
                        inner = self._extract_class(member, src, mt)
                        if inner:
                            # Flatten inner class into same file output
                            # (builder.py handles each class entry independently)
                            methods.extend(inner.get("methods", []))
                            fields.extend(inner.get("fields", []))

        if class_name:
            return {"class_name": class_name, "fields": fields, "methods": methods}
        return None

    # --------------------------------------------------
    # Field Extraction
    # --------------------------------------------------

    def _extract_field(self, node, src: bytes) -> Optional[Dict[str, Any]]:
        field_type = None
        field_name = None

        for child in node.children:
            ct = child.type
            if (ct.endswith("_type")
                    or ct in ("type_identifier", "generic_type",
                              "array_type", "void_type")):
                field_type = self._text(src, child)

            elif ct == "variable_declarator":
                for sub in child.children:
                    if sub.type == "identifier":
                        field_name = self._text(src, sub)
                        break

        if field_name:
            return {"name": field_name, "type": field_type}
        return None

    # --------------------------------------------------
    # Method Extraction
    # --------------------------------------------------

    def _extract_method(self, node, src: bytes) -> Optional[Dict[str, Any]]:
        method_name = None
        parameters  = []
        return_type = None
        calls       = []

        for child in node.children:
            ct = child.type

            if ct == "identifier" and method_name is None:
                method_name = self._text(src, child)

            elif (ct.endswith("_type")
                  or ct in ("type_identifier", "generic_type",
                            "array_type", "void_type")):
                return_type = self._text(src, child)

            elif ct == "formal_parameters":
                parameters = self._parse_formal_parameters(child, src)

            elif ct == "block":
                calls = self._collect_calls(child, src)

        if not method_name:
            return None

        return {
            "method_name": method_name,
            "parameters":  parameters,
            "return_type": return_type,
            "calls":       calls,
            "start_line":  node.start_point[0] + 1,
            "end_line":    node.end_point[0]   + 1,
        }

    def _parse_formal_parameters(self, node, src: bytes) -> List[str]:
        """
        Returns a list of parameter *names* (builder.py only needs names).
        Handles:  int x,  String name,  T[] items,  int... args
        """
        params = []
        for child in node.children:
            if child.type in ("formal_parameter", "spread_parameter"):
                name = None
                for sub in child.children:
                    # The last identifier in a formal_parameter is the name
                    if sub.type in ("identifier", "variable_declarator"):
                        name = self._text(src, sub)
                if name:
                    params.append(name)
        return params

    # --------------------------------------------------
    # Call Extraction
    # --------------------------------------------------

    def _collect_calls(self, node, src: bytes) -> List[str]:
        """
        Collect method invocation targets that are architectural signals.

        Rules:
          foo()           → "foo"     (simple call — keep)
          this.foo()      → "foo"     (same-class call — keep)
          obj.foo()       → "foo"     (cross-object call — keep)
          Cls.foo()       → "foo"     (static call — keep)
          a.b.c.foo()     → "foo"     (chained — only the method name)
          noise names     → dropped   (see _NOISE_CALLS)

        Does NOT include:
          - the object/receiver variable name
          - constructor calls (new Foo())
        """
        seen  = set()
        calls = []
        self._walk_calls(node, src, seen, calls)
        return calls

    def _walk_calls(self, node, src: bytes, seen: set, calls: list):
        if node.type == "method_invocation":
            name = self._method_invocation_name(node, src)
            if name and name not in _NOISE_CALLS and name not in seen:
                seen.add(name)
                calls.append(name)
            # Still recurse — method args may contain further calls
        elif node.type == "object_creation_expression":
            # new Foo(...)  — capture the class being instantiated
            for child in node.children:
                if child.type == "type_identifier":
                    name = self._text(src, child)
                    if name and name not in seen:
                        seen.add(name)
                        calls.append(name)
                    break

        for child in node.children:
            self._walk_calls(child, src, seen, calls)

    def _method_invocation_name(self, node, src: bytes) -> Optional[str]:
        """
        Extract ONLY the method name from a method_invocation node.

        method_invocation structure (simplified tree-sitter):
          method_invocation
            identifier          ← simple call: foo()
          OR
          method_invocation
            field_access / identifier   ← receiver
            "."
            identifier                  ← method name  ← we want this one
        """
        children = [c for c in node.children
                    if c.type not in ("(", ")", ",", "argument_list")]

        if not children:
            return None

        # If the last "non-punctuation" child is an identifier, that's the method name
        # (works for both  foo()  and  obj.foo()  and  a.b.c.foo() )
        for child in reversed(children):
            if child.type == "identifier":
                return self._text(src, child)

        return None

    # --------------------------------------------------
    # Helpers
    # --------------------------------------------------

    @staticmethod
    def _clean_import(text: str, keyword: str) -> str:
        return text.replace(keyword, "").replace(";", "").strip()

    def _text(self, src: bytes, node) -> str:
        return src[node.start_byte:node.end_byte].decode("utf-8", errors="ignore")
    
# --------------------------------------------------
    # Implicit Dependency Extraction
    # --------------------------------------------------

    def _collect_implicit_dependencies(self, node, src: bytes, imports: list):
        """Finds class names used as types in fields, variables, parameters, and instantiations."""
        if node.type in ("field_declaration", "local_variable_declaration", 
                         "formal_parameter", "object_creation_expression"):
            self._extract_type_identifiers(node, src, imports)
            
        # Always recurse to find nested declarations
        for child in node.children:
            self._collect_implicit_dependencies(child, src, imports)

    def _extract_type_identifiers(self, node, src: bytes, imports: list):
        if node.type == "type_identifier":
            type_name = self._text(src, node)
            if type_name and type_name not in imports:
                imports.append(type_name)
        for child in node.children:
            self._extract_type_identifiers(child, src, imports)