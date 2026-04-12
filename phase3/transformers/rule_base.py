"""
phase3/transformers/rule_base.py
==================================

Base classes for all AST transformation rules.

A "rule" finds patterns in a tree-sitter AST and produces
a list of (start_byte, end_byte, replacement_bytes) patches
that are applied as a batch after all rules have run.

Design principles:
  - Rules never modify source in-place — only produce patches
  - Patches are sorted in reverse byte order before applying
    so offsets don't shift after each replacement
  - Each rule declares the minimum Java version it targets
    so the runner can activate only the right rules
"""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class Patch:
    """A single text replacement."""
    start_byte:  int
    end_byte:    int
    replacement: bytes
    rule:        str   # rule name for reporting
    description: str   # human-readable summary e.g. "StringBuffer -> StringBuilder"
    line:        int   # 1-based source line for reporting


@dataclass
class TransformResult:
    """Output of JavaModernizer.transform()."""
    transformed_source: bytes
    changes_applied:    List[Patch] = field(default_factory=list)
    errors:             List[str]   = field(default_factory=list)


class TransformRule:
    """
    Abstract base for all transformation rules.

    Subclasses implement `find_patches(root, source_bytes) -> List[Patch]`.
    """

    # Minimum Java version this rule should be applied for
    min_java_version: int = 8

    # Short name shown in dry-run output
    name: str = "unnamed_rule"

    def find_patches(self, root, source_bytes: bytes) -> List[Patch]:
        raise NotImplementedError

    # --------------------------------------------------
    # Shared utilities for subclasses
    # --------------------------------------------------

    def text(self, source: bytes, node) -> str:
        return source[node.start_byte:node.end_byte].decode("utf-8", errors="ignore")

    def text_bytes(self, source: bytes, node) -> bytes:
        return source[node.start_byte:node.end_byte]

    def patch(
        self,
        node,
        replacement: str,
        rule_name: str,
        description: str,
        source_bytes: bytes = b"",
    ) -> Patch:
        return Patch(
            start_byte  = node.start_byte,
            end_byte    = node.end_byte,
            replacement = replacement.encode("utf-8"),
            rule        = rule_name,
            description = description,
            line        = node.start_point[0] + 1,
        )

    def patch_bytes(
        self,
        start_byte:  int,
        end_byte:    int,
        replacement: str,
        rule_name:   str,
        description: str,
        line:        int = 0,
    ) -> Patch:
        return Patch(
            start_byte  = start_byte,
            end_byte    = end_byte,
            replacement = replacement.encode("utf-8"),
            rule        = rule_name,
            description = description,
            line        = line,
        )

    def walk(self, node, target_types: List[str]):
        """Yield all descendant nodes whose type is in target_types."""
        if node.type in target_types:
            yield node
        for child in node.children:
            yield from self.walk(child, target_types)

    def find_all(self, node, node_type: str):
        """Yield all descendants of a given type."""
        yield from self.walk(node, [node_type])


def apply_patches(source: bytes, patches: List[Patch]) -> bytes:
    """
    Apply all patches to source bytes.
    Patches must be non-overlapping.
    Applied in reverse byte order so earlier offsets stay valid.
    """
    # Sort descending by start_byte
    sorted_patches = sorted(patches, key=lambda p: p.start_byte, reverse=True)

    result = bytearray(source)
    for patch in sorted_patches:
        result[patch.start_byte:patch.end_byte] = patch.replacement

    return bytes(result)