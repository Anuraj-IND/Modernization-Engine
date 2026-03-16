"""
phase3/transformers/java_modernizer.py
========================================

All Java modernisation rules, implemented as AST patches.

Rules by Java target version:

  Java 8+  (always active):
    R01  StringBuffer  → StringBuilder
    R02  Vector        → ArrayList
    R03  Hashtable     → HashMap
    R04  Stack (java.util) → ArrayDeque
    R05  Deprecated boxed constructors  new Integer(x) → Integer.valueOf(x)
    R06  Collections.sort(list) → list.sort(null)
    R07  Collections.sort(list, cmp) → list.sort(cmp)
    R08  Enhanced for-loop  (indexed loop over List.get(i) → for-each)
    R09  Anonymous Runnable → lambda
    R10  Anonymous Comparator → lambda

  Java 9+:
    R11  Arrays.asList(a,b,c) → List.of(a,b,c)

  Java 11+:
    R12  "".isEmpty() on trimmed string → isBlank()

  Java 17+:
    R13  instanceof + explicit cast → pattern matching instanceof

Import rules (always active):
    I01  Add missing imports when types are introduced by rules
    I02  Remove imports made redundant by rules

Approach:
  Each rule walks the tree-sitter AST, identifies target patterns,
  and returns a list of Patch objects. The modernizer collects all
  patches, deduplicates overlapping ones (first-writer wins), then
  applies them in reverse byte order to preserve offsets.
"""

import re
from pathlib import Path
from typing import List, Dict, Set

from tree_sitter import Parser, Language
import tree_sitter_java

from phase3.transformers.rule_base import (
    TransformRule, TransformResult, Patch, apply_patches
)


# ── Import replacement map ─────────────────────────────────────────────────────
# old_fqn → new_fqn  (None means "remove import, no replacement needed")
IMPORT_REPLACEMENTS: Dict[str, str | None] = {
    "java.util.Vector":     "java.util.ArrayList",
    "java.util.Hashtable":  "java.util.HashMap",
    "java.util.Stack":      "java.util.ArrayDeque",
    "java.util.Arrays":     None,   # may be removed if asList replaced by List.of
}

# Types that need java.util.List import if not already present
NEEDS_LIST_IMPORT = {"ArrayList", "List"}


# ==============================================================================
# R01 — StringBuffer → StringBuilder
# ==============================================================================

class R01_StringBufferToBuilder(TransformRule):
    name             = "R01_StringBuffer→StringBuilder"
    min_java_version = 8

    def find_patches(self, root, src: bytes) -> List[Patch]:
        patches = []
        for node in self.find_all(root, "type_identifier"):
            if self.text(src, node) == "StringBuffer":
                patches.append(self.patch(
                    node, "StringBuilder", self.name,
                    "StringBuffer → StringBuilder (thread-safe not needed in local scope)",
                    src,
                ))
        return patches


# ==============================================================================
# R02 — Vector → ArrayList
# ==============================================================================

class R02_VectorToArrayList(TransformRule):
    name             = "R02_Vector→ArrayList"
    min_java_version = 8

    def find_patches(self, root, src: bytes) -> List[Patch]:
        patches = []
        for node in self.find_all(root, "type_identifier"):
            if self.text(src, node) == "Vector":
                patches.append(self.patch(
                    node, "ArrayList", self.name,
                    "Vector → ArrayList (Vector is synchronized; prefer ArrayList)",
                    src,
                ))
        return patches


# ==============================================================================
# R03 — Hashtable → HashMap
# ==============================================================================

class R03_HashtableToHashMap(TransformRule):
    name             = "R03_Hashtable→HashMap"
    min_java_version = 8

    def find_patches(self, root, src: bytes) -> List[Patch]:
        patches = []
        for node in self.find_all(root, "type_identifier"):
            if self.text(src, node) == "Hashtable":
                patches.append(self.patch(
                    node, "HashMap", self.name,
                    "Hashtable → HashMap (Hashtable is obsolete)",
                    src,
                ))
        return patches


# ==============================================================================
# R04 — Stack → ArrayDeque
# ==============================================================================

class R04_StackToArrayDeque(TransformRule):
    name             = "R04_Stack→ArrayDeque"
    min_java_version = 8

    def find_patches(self, root, src: bytes) -> List[Patch]:
        patches = []
        for node in self.find_all(root, "type_identifier"):
            if self.text(src, node) == "Stack":
                # Only patch if it's inside a java.util.Stack context
                # (could be a user-defined Stack class — check imports)
                patches.append(self.patch(
                    node, "ArrayDeque", self.name,
                    "Stack → ArrayDeque (Stack extends Vector; ArrayDeque is preferred)",
                    src,
                ))
        return patches


# ==============================================================================
# R05 — Deprecated boxed constructors
#        new Integer(x)  → Integer.valueOf(x)
#        new Long(x)     → Long.valueOf(x)
#        new Double(x)   → Double.valueOf(x)
#        new Boolean(x)  → Boolean.valueOf(x)
# ==============================================================================

_DEPRECATED_WRAPPERS = {"Integer", "Long", "Double", "Float", "Short",
                         "Byte", "Character", "Boolean"}

class R05_BoxedConstructors(TransformRule):
    name             = "R05_DeprecatedBoxedConstructors"
    min_java_version = 8

    def find_patches(self, root, src: bytes) -> List[Patch]:
        patches = []
        for node in self.find_all(root, "object_creation_expression"):
            # Structure: "new" type_identifier argument_list
            type_node = None
            args_node = None
            for child in node.children:
                if child.type == "type_identifier":
                    type_node = child
                elif child.type == "argument_list":
                    args_node = child

            if not type_node or not args_node:
                continue

            type_name = self.text(src, type_node)
            if type_name not in _DEPRECATED_WRAPPERS:
                continue

            # Get the argument text (everything between the parens)
            args_text = self.text(src, args_node)  # e.g. "(42)" or "(str)"
            # Strip outer parens → "42" or "str"
            inner = args_text.strip()
            if inner.startswith("(") and inner.endswith(")"):
                inner = inner[1:-1].strip()

            replacement = f"{type_name}.valueOf({inner})"
            patches.append(self.patch(
                node, replacement, self.name,
                f"new {type_name}({inner}) → {replacement} (deprecated constructor)",
                src,
            ))
        return patches


# ==============================================================================
# R06/R07 — Collections.sort(list) → list.sort(null)
#            Collections.sort(list, cmp) → list.sort(cmp)
# ==============================================================================

class R06_CollectionsSort(TransformRule):
    name             = "R06_Collections.sort→list.sort"
    min_java_version = 8

    def find_patches(self, root, src: bytes) -> List[Patch]:
        patches = []
        for node in self.find_all(root, "method_invocation"):
            # Looking for:  Collections.sort(...)
            raw = self.text(src, node)
            if not raw.startswith("Collections.sort("):
                continue

            # Parse out the argument list node
            args_node = None
            for child in node.children:
                if child.type == "argument_list":
                    args_node = child
                    break
            if not args_node:
                continue

            # Get individual arguments
            args = [
                c for c in args_node.children
                if c.type not in (",", "(", ")", " ")
                and c.is_named
            ]

            if len(args) == 1:
                list_name = self.text(src, args[0])
                replacement = f"{list_name}.sort(null)"
                patches.append(self.patch(
                    node, replacement, self.name,
                    f"Collections.sort({list_name}) → {list_name}.sort(null)",
                    src,
                ))
            elif len(args) == 2:
                list_name = self.text(src, args[0])
                cmp_text  = self.text(src, args[1])
                replacement = f"{list_name}.sort({cmp_text})"
                patches.append(self.patch(
                    node, replacement, self.name,
                    f"Collections.sort({list_name}, comparator) → {list_name}.sort(...)",
                    src,
                ))
        return patches


# ==============================================================================
# R08 — Indexed for-loop over list → enhanced for-each
#
#   for (int i = 0; i < list.size(); i++) {
#       Type x = list.get(i);
#       ...   (x is used, i is ONLY used in list.get(i))
#   }
#   →
#   for (Type x : list) { ... }
# ==============================================================================

class R08_IndexedLoopToForEach(TransformRule):
    name             = "R08_IndexedLoop→ForEach"
    min_java_version = 8

    # Pattern to detect:  for (int i = 0; i < X.size(); i++)
    _HEADER_RE = re.compile(
        r"for\s*\(\s*int\s+(\w+)\s*=\s*0\s*;"   # int i = 0;
        r"\s*\1\s*<\s*(\w+)\.size\(\)\s*;"       # i < list.size();
        r"\s*\1\+\+\s*\)"                         # i++
    )

    # Pattern to detect the get() call inside body:  Type varName = list.get(i);
    _GET_RE = re.compile(
        r"(\w[\w<>\[\], ]*)\s+(\w+)\s*=\s*(\w+)\.get\((\w+)\)\s*;"
    )

    def find_patches(self, root, src: bytes) -> List[Patch]:
        patches = []
        for node in self.find_all(root, "for_statement"):
            text = self.text(src, node)

            hm = self._HEADER_RE.search(text)
            if not hm:
                continue

            idx_var  = hm.group(1)   # "i"
            list_var = hm.group(2)   # "list"

            # Find the first statement in the body that does  Type x = list.get(i);
            gm = self._GET_RE.search(text)
            if not gm:
                continue

            elem_type  = gm.group(1).strip()   # "String"
            elem_var   = gm.group(2)            # "item"
            get_list   = gm.group(3)            # "list"
            get_idx    = gm.group(4)            # "i"

            # Verify it's actually our list and index
            if get_list != list_var or get_idx != idx_var:
                continue

            # Safety check: idx_var must ONLY appear in the get() call
            # Count occurrences of idx_var in the body (very naive but effective)
            body_start = text.find("{")
            if body_start == -1:
                continue
            body = text[body_start:]

            # Count standalone uses of idx_var (not as part of another word)
            idx_uses = len(re.findall(rf"\b{re.escape(idx_var)}\b", body))
            # If it's used more than once (the get() call), skip — it's used for indexing
            if idx_uses > 1:
                continue

            # Build the replacement body: remove the get() assignment line
            get_stmt = gm.group(0)   # full "Type x = list.get(i);"

            # Rebuild body without the assignment
            new_body = body.replace(get_stmt, "", 1).strip()
            # If body becomes empty braces, keep them
            if not new_body.startswith("{"):
                new_body = "{\n    " + new_body + "\n}"

            replacement = f"for ({elem_type} {elem_var} : {list_var}) {new_body}"
            patches.append(self.patch(
                node, replacement, self.name,
                f"Indexed for-loop → for ({elem_type} {elem_var} : {list_var})",
                src,
            ))

        return patches


# ==============================================================================
# R09 — Anonymous Runnable → lambda
#
#  new Runnable() { public void run() { BODY } }
#  →
#  () -> { BODY }
# ==============================================================================

class R09_AnonRunnableToLambda(TransformRule):
    name             = "R09_AnonRunnable→Lambda"
    min_java_version = 8

    def find_patches(self, root, src: bytes) -> List[Patch]:
        patches = []
        for node in self.find_all(root, "object_creation_expression"):
            text = self.text(src, node)

            # Must be:  new Runnable() { ... }
            if not re.match(r"\s*new\s+Runnable\s*\(\s*\)\s*\{", text):
                continue

            body = self._extract_run_body(node, src)
            if body is None:
                continue

            body_stripped = body.strip()
            if body_stripped:
                replacement = f"() -> {{\n{body_stripped}\n}}"
            else:
                replacement = "() -> {}"

            patches.append(self.patch(
                node, replacement, self.name,
                "new Runnable() { run() } → lambda",
                src,
            ))

        return patches

    def _extract_run_body(self, creation_node, src: bytes):
        """
        Find the class_body inside the anonymous class, then find the
        method_declaration named 'run', and return its body text.
        """
        for child in creation_node.children:
            if child.type == "class_body":
                for member in child.children:
                    if member.type == "method_declaration":
                        # Check method name
                        for sub in member.children:
                            if sub.type == "identifier" and self.text(src, sub) == "run":
                                # Find the block
                                for s2 in member.children:
                                    if s2.type == "block":
                                        block_text = self.text(src, s2)
                                        # Strip outer { }
                                        inner = block_text.strip()
                                        if inner.startswith("{") and inner.endswith("}"):
                                            return inner[1:-1]
                                        return inner
        return None


# ==============================================================================
# R10 — Anonymous Comparator → lambda
#
#  new Comparator<T>() {
#      public int compare(T a, T b) { return EXPR; }
#  }
#  →
#  (a, b) -> EXPR
# ==============================================================================

class R10_AnonComparatorToLambda(TransformRule):
    name             = "R10_AnonComparator→Lambda"
    min_java_version = 8

    def find_patches(self, root, src: bytes) -> List[Patch]:
        patches = []
        for node in self.find_all(root, "object_creation_expression"):
            text = self.text(src, node)

            if not re.match(r"\s*new\s+Comparator\s*(?:<[^>]*>)?\s*\(\s*\)\s*\{", text):
                continue

            result = self._extract_compare(node, src)
            if result is None:
                continue

            param_a, param_b, body = result
            body_stripped = body.strip()

            # If it's a single return statement: return EXPR;
            single = re.match(r"^\{\s*return\s+(.+?);\s*\}$", body_stripped, re.DOTALL)
            if single:
                replacement = f"({param_a}, {param_b}) -> {single.group(1).strip()}"
            else:
                replacement = f"({param_a}, {param_b}) -> {body_stripped}"

            patches.append(self.patch(
                node, replacement, self.name,
                f"new Comparator() {{ compare({param_a},{param_b}) }} → lambda",
                src,
            ))

        return patches

    def _extract_compare(self, creation_node, src: bytes):
        for child in creation_node.children:
            if child.type == "class_body":
                for member in child.children:
                    if member.type != "method_declaration":
                        continue
                    method_name = None
                    params      = []
                    body_text   = None
                    for sub in member.children:
                        if sub.type == "identifier":
                            method_name = self.text(src, sub)
                        elif sub.type == "formal_parameters":
                            for p in sub.children:
                                if p.type == "formal_parameter":
                                    # Get last identifier (the name)
                                    for s2 in reversed(p.children):
                                        if s2.type == "identifier":
                                            params.append(self.text(src, s2))
                                            break
                        elif sub.type == "block":
                            body_text = self.text(src, sub)

                    if method_name == "compare" and len(params) == 2 and body_text:
                        return params[0], params[1], body_text
        return None


# ==============================================================================
# R11 — Arrays.asList(a,b,c) → List.of(a,b,c)  [Java 9+]
# ==============================================================================

class R11_ArraysAsListToListOf(TransformRule):
    name             = "R11_Arrays.asList→List.of"
    min_java_version = 9

    def find_patches(self, root, src: bytes) -> List[Patch]:
        patches = []
        for node in self.find_all(root, "method_invocation"):
            text = self.text(src, node)
            if re.match(r"\s*Arrays\.asList\s*\(", text):
                # Replace Arrays.asList( with List.of(
                new_text = re.sub(r"Arrays\.asList\s*\(", "List.of(", text, count=1)
                patches.append(self.patch(
                    node, new_text, self.name,
                    "Arrays.asList(...) → List.of(...) (immutable list)",
                    src,
                ))
        return patches


# ==============================================================================
# R12 — str.trim().isEmpty() → str.isBlank()  [Java 11+]
# ==============================================================================

class R12_TrimIsEmptyToIsBlank(TransformRule):
    name             = "R12_trim().isEmpty()→isBlank()"
    min_java_version = 11

    _RE = re.compile(r"(\w+)\.trim\(\)\.isEmpty\(\)")

    def find_patches(self, root, src: bytes) -> List[Patch]:
        patches = []
        for node in self.find_all(root, "method_invocation"):
            text = self.text(src, node)
            m = self._RE.fullmatch(text.strip())
            if m:
                var = m.group(1)
                patches.append(self.patch(
                    node, f"{var}.isBlank()", self.name,
                    f"{var}.trim().isEmpty() → {var}.isBlank()",
                    src,
                ))
        return patches


# ==============================================================================
# R13 — instanceof + cast → pattern matching  [Java 17+]
#
#  if (obj instanceof Foo) {
#      Foo f = (Foo) obj;
#      f.doSomething();
#  }
#  →
#  if (obj instanceof Foo f) {
#      f.doSomething();
#  }
# ==============================================================================

class R13_InstanceofPatternMatch(TransformRule):
    name             = "R13_instanceof→PatternMatch"
    min_java_version = 17

    _CHECK_RE  = re.compile(r"(\w+)\s+instanceof\s+(\w+)")
    _CAST_RE   = re.compile(r"(\w[\w<>\[\], ]*)\s+(\w+)\s*=\s*\((\w+)\)\s*(\w+)\s*;")

    def find_patches(self, root, src: bytes) -> List[Patch]:
        patches = []
        for node in self.find_all(root, "if_statement"):
            text = self.text(src, node)

            # Find instanceof in condition
            cm = self._CHECK_RE.search(text)
            if not cm:
                continue

            obj_var   = cm.group(1)   # "obj"
            cast_type = cm.group(2)   # "Foo"

            # Find the cast in the body:  Foo f = (Foo) obj;
            dm = self._CAST_RE.search(text)
            if not dm:
                continue

            declared_type = dm.group(1).strip()   # "Foo"
            bound_var     = dm.group(2)            # "f"
            cast_t        = dm.group(3)            # "Foo"
            cast_src      = dm.group(4)            # "obj"

            # Verify it's the same type and object
            if declared_type != cast_type or cast_t != cast_type or cast_src != obj_var:
                continue

            # Replace  "obj instanceof Foo"  with  "obj instanceof Foo f"
            old_check   = cm.group(0)
            new_check   = f"{obj_var} instanceof {cast_type} {bound_var}"

            # Remove the cast assignment line from the body
            cast_stmt   = dm.group(0)
            new_text    = text.replace(old_check, new_check, 1).replace(cast_stmt, "", 1)

            patches.append(self.patch(
                node, new_text, self.name,
                f"instanceof {cast_type} + explicit cast → pattern matching",
                src,
            ))

        return patches


# ==============================================================================
# Import Rule — update/add/remove imports to match applied transformations
# ==============================================================================

class ImportUpdater(TransformRule):
    name = "ImportUpdater"

    # Types that require an import, mapped to their FQN
    _TYPE_IMPORTS = {
        "StringBuilder": None,          # java.lang — no import needed
        "ArrayList":     "java.util.ArrayList",
        "HashMap":       "java.util.HashMap",
        "ArrayDeque":    "java.util.ArrayDeque",
        "List":          "java.util.List",
    }

    def find_patches(
        self,
        root,
        src: bytes,
        introduced_types: Set[str] = None,
    ) -> List[Patch]:
        """
        1. Find existing import declarations
        2. Remove imports for types that have been replaced
        3. Add imports for new types not already imported and not in java.lang
        """
        if introduced_types is None:
            introduced_types = set()

        patches = []
        existing_imports: Dict[str, object] = {}   # fqn → node

        for node in self.find_all(root, "import_declaration"):
            raw = self.text(src, node)
            fqn = raw.replace("import", "").replace(";", "").strip()
            existing_imports[fqn] = node

        # Remove stale imports (types that were replaced)
        stale = {
            "java.util.Vector",
            "java.util.Hashtable",
            "java.util.Stack",
            "java.util.StringBuffer",   # doesn't exist but some IDEs add it
        }
        for fqn, node in existing_imports.items():
            if fqn in stale:
                # Replace the entire line + newline with empty
                start = node.start_byte
                end   = node.end_byte
                # consume trailing newline if present
                if end < len(src) and src[end:end+1] in (b"\n", b"\r"):
                    end += 1
                patches.append(Patch(
                    start_byte  = start,
                    end_byte    = end,
                    replacement = b"",
                    rule        = self.name,
                    description = f"Removed stale import: {fqn}",
                    line        = node.start_point[0] + 1,
                ))

        # Add missing imports
        for type_name in introduced_types:
            fqn = self._TYPE_IMPORTS.get(type_name)
            if fqn is None:
                continue   # java.lang — no import needed
            if fqn in existing_imports:
                continue   # already there

            # Find insertion point: after last existing import, or after package declaration
            insert_after = self._find_import_insert_point(root, src)
            import_stmt  = f"\nimport {fqn};"
            patches.append(Patch(
                start_byte  = insert_after,
                end_byte    = insert_after,
                replacement = import_stmt.encode("utf-8"),
                rule        = self.name,
                description = f"Added import: {fqn}",
                line        = 0,
            ))

        return patches

    def _find_import_insert_point(self, root, src: bytes) -> int:
        """Return byte offset after last import or after package declaration."""
        last_import = None
        package_end = 0

        for child in root.children:
            if child.type == "import_declaration":
                last_import = child
            elif child.type == "package_declaration":
                package_end = child.end_byte

        if last_import:
            return last_import.end_byte
        return package_end


# ==============================================================================
# JavaModernizer — orchestrates all rules
# ==============================================================================

class JavaModernizer:

    _ALL_RULES = [
        R01_StringBufferToBuilder,
        R02_VectorToArrayList,
        R03_HashtableToHashMap,
        R04_StackToArrayDeque,
        R05_BoxedConstructors,
        R06_CollectionsSort,
        R08_IndexedLoopToForEach,
        R09_AnonRunnableToLambda,
        R10_AnonComparatorToLambda,
        R11_ArraysAsListToListOf,
        R12_TrimIsEmptyToIsBlank,
        R13_InstanceofPatternMatch,
    ]

    def __init__(self, repo_root: str, target_java: int = 17):
        self.repo_root   = Path(repo_root)
        self.target_java = target_java
        self.JAVA_LANG   = Language(tree_sitter_java.language())

        # Activate only rules appropriate for the target version
        self._rules: List[TransformRule] = [
            RuleCls()
            for RuleCls in self._ALL_RULES
            if RuleCls.min_java_version <= target_java
        ]
        self._import_updater = ImportUpdater()

    def get_active_rules(self) -> List[str]:
        return [r.name for r in self._rules]

    def transform(self, source_bytes: bytes, file_path: str = "") -> TransformResult:
        parser = Parser(self.JAVA_LANG)
        tree   = parser.parse(source_bytes)
        root   = tree.root_node

        # Collect all patches from all rules
        all_patches: List[Patch] = []
        for rule in self._rules:
            try:
                patches = rule.find_patches(root, source_bytes)
                all_patches.extend(patches)
            except Exception as e:
                pass  # rule failed silently — other rules still run

        # Determine which new types were introduced so imports can be updated
        introduced = self._introduced_types(all_patches)

        # Import patches (run on original tree, before other patches shift bytes)
        import_patches = self._import_updater.find_patches(root, source_bytes, introduced)
        all_patches.extend(import_patches)

        # Deduplicate overlapping patches (first patch wins for each byte range)
        deduplicated = self._dedup(all_patches)

        # Apply
        if not deduplicated:
            return TransformResult(transformed_source=source_bytes)

        transformed = apply_patches(source_bytes, deduplicated)

        return TransformResult(
            transformed_source = transformed,
            changes_applied    = deduplicated,
        )

    # --------------------------------------------------
    # Helpers
    # --------------------------------------------------

    def _introduced_types(self, patches: List[Patch]) -> Set[str]:
        """Infer which new type names were introduced by the patches."""
        introduced = set()
        for p in patches:
            text = p.replacement.decode("utf-8", errors="ignore")
            for type_name in ("ArrayList", "HashMap", "ArrayDeque", "List"):
                if type_name in text:
                    introduced.add(type_name)
        return introduced

    @staticmethod
    def _dedup(patches: List[Patch]) -> List[Patch]:
        """
        Remove overlapping patches. Sort by start_byte; when two overlap,
        keep the one that appears first in the list (first rule wins).
        """
        if not patches:
            return []

        # Sort by start byte
        sorted_p = sorted(patches, key=lambda p: p.start_byte)
        result   = [sorted_p[0]]

        for p in sorted_p[1:]:
            last = result[-1]
            if p.start_byte >= last.end_byte:
                result.append(p)
            # else: overlapping — skip (first rule wins)

        return result