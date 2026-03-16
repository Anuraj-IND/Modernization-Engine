"""
phase3/phase3_runner.py
========================

Orchestrates Phase 3:
  1. (Optional) 
  2. Scan repo for Java files
  3. Apply modernisation rules to each file
  4. Write transformed output preserving full directory structure
"""

import sys
from pathlib import Path
from phase3.transformers.java_modernizer import JavaModernizer
from phase3.writer.output_writer import OutputWriter


class Phase3Runner:

    def __init__(
        self,
        repo_path:    str  | None,
        output_dir:   str,
        phase1_dir:   str  = "phase1_output",
        target_java:  int  = 17,
        dry_run:      bool = False,
    ):
        self.repo_path    = Path(repo_path) if repo_path else None
        self.output_dir   = Path(output_dir)
        self.phase1_dir   = Path(phase1_dir)
        self.target_java  = target_java
        self.dry_run      = dry_run

   # --------------------------------------------------
    # Public entry
    # --------------------------------------------------

    def run(self):
        print("\n" + "=" * 60)
        print("  PHASE 3 — CODE MODERNISATION ENGINE")
        print(f"  Repo:        {self.repo_path.resolve()}")
        print(f"  Output:      {self.output_dir.resolve()}")
        print(f"  Target Java: {self.target_java}")
        if self.dry_run:
            print("  Mode:        DRY RUN (no files written)")
        print("=" * 60 + "\n")

        # ── Step 1: Scan ──────────────────────────────────────────
        java_files = self._scan_java_files()
        if not java_files:
            print("  ⚠  No Java files found. Check --repo path.")
            sys.exit(1)

        # ── Step 2: Transform ─────────────────────────────────────
        modernizer = JavaModernizer(
            repo_root   = str(self.repo_path),
            target_java = self.target_java,
        )
        writer = OutputWriter(
            repo_root  = str(self.repo_path),
            output_dir = str(self.output_dir),
            dry_run    = self.dry_run,
        )

        self._transform(java_files, modernizer, writer)

        # ── Step 3: Copy non-Java files unchanged ─────────────────
        if not self.dry_run:
            other = writer.copy_non_java_files()
            print(f"\n  Copied {other} non-Java file(s) unchanged.")

        print("\n✅ Phase 3 complete.\n" + "=" * 60 + "\n")
    

    # --------------------------------------------------
    # Scan
    # --------------------------------------------------

    def _scan_java_files(self):
        print(f"[Step 1] Scanning {self.repo_path} for Java files ...")

        IGNORED = {
            "target", "build", "dist", ".git", ".idea",
            "__pycache__", "node_modules", "bin", "out",
        }

        java_files = []
        for path in self.repo_path.rglob("*.java"):
            if any(part in IGNORED for part in path.parts):
                continue
            java_files.append(path.relative_to(self.repo_path))

        print(f"  Found: {len(java_files)} Java file(s)")
        return java_files

    # --------------------------------------------------
    # Transform loop
    # --------------------------------------------------

    def _transform(self, java_files, modernizer: "JavaModernizer", writer: "OutputWriter"):
        print(f"\n[Step 2] Applying modernisation rules (Java {self.target_java}) ...")
        print(f"  Rules active: {len(modernizer.get_active_rules())}")
        for rule_name in modernizer.get_active_rules():
            print(f"    • {rule_name}")
        print()

        total_changes = 0
        files_changed = 0

        for rel_path in java_files:
            abs_path = self.repo_path / rel_path
            try:
                source = abs_path.read_bytes()
                result = modernizer.transform(source, str(rel_path))

                change_count = len(result.changes_applied)
                total_changes += change_count

                if change_count > 0:
                    files_changed += 1
                    print(f"  ✓  {rel_path}  ({change_count} change(s))")
                    if self.dry_run:
                        for c in result.changes_applied:
                            print(f"       [{c.rule}] line {c.line}: {c.description}")
                    else:
                        writer.write_java(rel_path, result.transformed_source)
                else:
                    # Write unchanged
                    if not self.dry_run:
                        writer.write_java(rel_path, source)

            except Exception as e:
                print(f"  ✗  {rel_path}  ERROR: {e}")

        print(f"\n  Files changed:   {files_changed}/{len(java_files)}")
        print(f"  Total changes:   {total_changes}")