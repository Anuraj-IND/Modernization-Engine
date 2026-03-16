"""
phase3/writer/output_writer.py
================================

Writes transformed files to the output directory, mirroring
the exact relative path structure of the source repository.

  Input:   D:\\redis\\src\\main\\java\\com\\example\\Foo.java
  Output:  phase3_output\\src\\main\\java\\com\\example\\Foo.java

Non-Java files (configs, XMLs, resources, etc.) are copied unchanged
so the output is a fully runnable project — not just Java files.
"""

import shutil
from pathlib import Path
from typing import List


# File extensions to copy unchanged alongside Java files
_COPY_EXTENSIONS = {
    ".xml", ".properties", ".yaml", ".yml",
    ".json", ".txt", ".md", ".gradle", ".kts",
    ".sql", ".sh", ".bat", ".cmd",
    ".png", ".jpg", ".gif", ".svg",
    ".html", ".css", ".js",
    ".conf", ".cfg", ".ini",
    ".gitignore", ".gitattributes",
    "pom.xml",
}

_IGNORED_DIRS = {
    "target", "build", ".git", ".idea", "__pycache__",
    "node_modules", "bin", "out", ".gradle",
}


class OutputWriter:

    def __init__(self, repo_root: str, output_dir: str, dry_run: bool = False):
        self.repo_root  = Path(repo_root)
        self.output_dir = Path(output_dir)
        self.dry_run    = dry_run

        if not dry_run:
            self.output_dir.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------
    # Write a single transformed Java file
    # --------------------------------------------------

    def write_java(self, relative_path: Path, content: bytes):
        """
        Write transformed Java source to output_dir / relative_path.
        Creates all intermediate directories automatically.
        """
        if self.dry_run:
            return

        out_path = self.output_dir / relative_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(content)

    # --------------------------------------------------
    # Copy all non-Java files unchanged
    # --------------------------------------------------

    def copy_non_java_files(self) -> int:
        """
        Walk the source repo and copy every non-Java file to the output dir.
        Returns count of files copied.
        """
        if self.dry_run:
            return 0

        count = 0
        for src_path in self.repo_root.rglob("*"):
            if not src_path.is_file():
                continue

            # Skip ignored directories
            if any(part in _IGNORED_DIRS for part in src_path.parts):
                continue

            # Skip Java files — they've already been written
            if src_path.suffix.lower() == ".java":
                continue

            # Only copy known safe extensions (avoids .class, .jar, build artifacts)
            ext = src_path.suffix.lower()
            name = src_path.name.lower()
            if ext not in _COPY_EXTENSIONS and name not in _COPY_EXTENSIONS:
                continue

            rel   = src_path.relative_to(self.repo_root)
            dest  = self.output_dir / rel
            dest.parent.mkdir(parents=True, exist_ok=True)

            shutil.copy2(str(src_path), str(dest))
            count += 1

        return count

    # --------------------------------------------------
    # Utility: print tree of output directory
    # --------------------------------------------------

    def print_output_tree(self, max_files: int = 50):
        """Print a compact tree of the output directory for verification."""
        print(f"\nOutput directory: {self.output_dir}")
        count = 0
        for path in sorted(self.output_dir.rglob("*")):
            if path.is_file():
                rel = path.relative_to(self.output_dir)
                print(f"  {rel}")
                count += 1
                if count >= max_files:
                    remaining = sum(1 for _ in self.output_dir.rglob("*") if _.is_file()) - count
                    if remaining > 0:
                        print(f"  ... and {remaining} more files")
                    break