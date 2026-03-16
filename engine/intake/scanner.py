from pathlib import Path
from typing import List
from dataclasses import dataclass
from enum import Enum


class DetectedLanguage(str, Enum):
    JAVA    = "java"
    UNKNOWN = "unknown"


@dataclass
class FileInfo:
    file_path:  str
    language:   DetectedLanguage
    size_bytes: int


class RepositoryScanner:

    IGNORED_DIRS = {
        "target", "build", "dist", ".git", ".idea",
        "__pycache__", "node_modules", "obj", "bin", "out", "CMakeFiles",
    }

    JAVA_EXTENSIONS = {".java"}

    def __init__(self, repo_path: str):
        self.repo_path = Path(repo_path)

    def scan(self) -> List[FileInfo]:
        if not self.repo_path.exists():
            raise ValueError(f"Repository path does not exist: {self.repo_path}")

        file_inventory: List[FileInfo] = []

        for path in self.repo_path.rglob("*"):
            if not path.is_file():
                continue
            if self._is_ignored(path):
                continue
            language = self._detect_language(path)
            if language == DetectedLanguage.UNKNOWN:
                continue
            file_inventory.append(FileInfo(
                file_path  = str(path.relative_to(self.repo_path)),
                language   = language,
                size_bytes = path.stat().st_size,
            ))

        return file_inventory

    def _detect_language(self, path: Path) -> DetectedLanguage:
        if path.suffix.lower().strip() in self.JAVA_EXTENSIONS:
            return DetectedLanguage.JAVA
        return DetectedLanguage.UNKNOWN

    def _is_ignored(self, path: Path) -> bool:
        return any(part in self.IGNORED_DIRS for part in path.parts)