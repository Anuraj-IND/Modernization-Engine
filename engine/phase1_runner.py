"""
engine/phase1_runner.py
=======================

Phase 1 pipeline — Java codebases.

Pipeline:
  1. Scan repository  →  list of (file_path, language)
  2. Parse Java files →  structured dicts via JavaParser
  3. Build IR         →  ProjectIR (modules, procedures, data structures)
  4. Resolve          →  link dependencies, detect externals, find cycles
  5. Build metadata   →  entry points, language distribution
  6. Export           →  ir_registry.json, dependency_graph.json, project_metadata.json
"""

import sys
from pathlib import Path
from typing import List, Dict, Any

from engine.intake.scanner import RepositoryScanner, DetectedLanguage
from engine.parsers.java_parser import JavaParser
from engine.ir.builder import IRBuilder
from engine.ir.resolver import IRResolver
from engine.ir.metadata import IRMetadataBuilder
from engine.ir.exporter import IRExporter


def run_phase1(repo_path: str, output_dir: str) -> None:

    print("\n" + "=" * 60)
    print("  PHASE 1 — IR EXTRACTION PIPELINE")
    print(f"  Repo:   {Path(repo_path).resolve()}")
    print(f"  Output: {Path(output_dir).resolve()}")
    print("=" * 60)

    # ── Step 1 — Scan ────────────────────────────────────────────────
    print("\n[Step 1] Scanning repository ...")
    scanner    = RepositoryScanner(repo_path)
    all_files  = scanner.scan()
    java_files = [f for f in all_files if f.language == DetectedLanguage.JAVA]

    print(f"  Java files found: {len(java_files)}")

    if not java_files:
        print("\n  No Java files found. Check that --repo path is correct.")
        print("  Supported extension: .java")
        sys.exit(1)

    # ── Step 2 — Parse ───────────────────────────────────────────────
    print(f"\n[Step 2] Parsing {len(java_files)} Java file(s) ...")
    java_parser = JavaParser(repo_path)
    java_data: List[Dict[str, Any]] = java_parser.parse_files(
        [f.file_path for f in java_files]
    )
    ok = sum(1 for d in java_data if d.get("classes"))
    print(f"  Parsed: {ok}/{len(java_files)} files produced classes")

    # ── Step 3 — Build IR ────────────────────────────────────────────
    print("\n[Step 3] Building Intermediate Representation ...")
    builder    = IRBuilder()
    project_ir = builder.build(java_data)

    print(f"  Modules:         {len(project_ir.modules)}")
    print(f"  Procedures:      {len(project_ir.procedures)}")
    print(f"  Data structures: {len(project_ir.data_structures)}")
    print(f"  Raw deps:        {len(project_ir.dependencies)}")

    # ── Step 4 — Resolve ─────────────────────────────────────────────
    print("\n[Step 4] Resolving dependencies and detecting cycles ...")
    resolver   = IRResolver(project_ir)
    project_ir = resolver.resolve()

    internal = sum(
        1 for d in project_ir.dependencies
        if d.dependency_type.value in ("import", "call", "include")
    )
    external = sum(
        1 for d in project_ir.dependencies
        if d.dependency_type.value == "external"
    )
    print(f"  Internal deps: {internal}")
    print(f"  External deps: {external}")
    print(f"  Cycles:        {len(project_ir.metadata_cycles)}")

    # ── Step 5 — Metadata ────────────────────────────────────────────
    print("\n[Step 5] Computing metadata ...")
    meta_builder = IRMetadataBuilder(project_ir)
    project_ir   = meta_builder.build()

    print(f"  Language distribution: {project_ir.language_distribution}")
    print(f"  Entry points:          {len(project_ir.entry_points)}")

    if not project_ir.entry_points:
        print("  No entry points detected (no method named 'main' found).")

    # ── Step 6 — Export ──────────────────────────────────────────────
    print(f"\n[Step 6] Exporting to {output_dir}/ ...")
    exporter = IRExporter(project_ir, output_dir)
    exporter.export()

    out = Path(output_dir)
    for fname in ("ir_registry.json", "dependency_graph.json", "project_metadata.json"):
        fpath = out / fname
        size  = fpath.stat().st_size if fpath.exists() else 0
        print(f"  {fname}  ({size:,} bytes)")

    print("\nPhase 1 complete.\n" + "=" * 60 + "\n")