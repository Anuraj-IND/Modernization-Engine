"""
status_tracker.py
Tracks transformation status for each file. Persists to JSON so runs survive restart.

States:
  pending        — not yet attempted
  in_progress    — currently being processed (or was interrupted mid-run)
  done           — successfully transformed, public interface stored in knowledge base
  needs_revision — LLM failed or syntax validation failed after retry
  blocked        — a direct dependency is needs_revision or blocked; cannot process
"""

import json
from pathlib import Path
from enum import Enum


class Status(str, Enum):
    PENDING        = "pending"
    IN_PROGRESS    = "in_progress"
    DONE           = "done"
    NEEDS_REVISION = "needs_revision"
    BLOCKED        = "blocked"


TERMINAL_FAILED = {Status.NEEDS_REVISION, Status.BLOCKED}


class StatusTracker:
    def __init__(self, status_file: Path):
        self.status_file = status_file
        self._data: dict[str, dict] = {}
        self._load()

    def _load(self):
        if self.status_file.exists():
            with open(self.status_file, "r", encoding="utf-8") as f:
                self._data = json.load(f)

    def _save(self):
        self.status_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.status_file, "w", encoding="utf-8") as f:
            json.dump(self._data, f, indent=2)

    def initialize(self, file_ids: list[str]):
        changed = False
        for fid in file_ids:
            if fid not in self._data:
                self._data[fid] = {"status": Status.PENDING, "retries": 0, "error": None}
                changed = True
        if changed:
            self._save()

    def set_status(self, file_id: str, status: Status, error: str = None):
        entry = self._data.setdefault(file_id, {"status": Status.PENDING, "retries": 0, "error": None})
        entry["status"] = status
        if error is not None:
            entry["error"] = error
        if status == Status.IN_PROGRESS:
            entry["retries"] = entry.get("retries", 0) + 1
        self._save()

    def get_status(self, file_id: str) -> Status:
        return Status(self._data.get(file_id, {}).get("status", Status.PENDING))

    def get_retries(self, file_id: str) -> int:
        return self._data.get(file_id, {}).get("retries", 0)

    def get_error(self, file_id: str) -> str | None:
        return self._data.get(file_id, {}).get("error")

    def get_pending(self) -> list[str]:
        return [fid for fid, d in self._data.items() if d["status"] == Status.PENDING]

    def get_needs_revision(self) -> list[str]:
        return [fid for fid, d in self._data.items() if d["status"] == Status.NEEDS_REVISION]

    def get_blocked(self) -> list[str]:
        return [fid for fid, d in self._data.items() if d["status"] == Status.BLOCKED]

    def get_done(self) -> list[str]:
        return [fid for fid, d in self._data.items() if d["status"] == Status.DONE]

    def summary(self) -> dict:
        counts = {s.value: 0 for s in Status}
        for d in self._data.values():
            counts[d["status"]] = counts.get(d["status"], 0) + 1
        return counts

    def all_done(self) -> bool:
        return all(d["status"] == Status.DONE for d in self._data.values())

    def is_failed(self, file_id: str) -> bool:
        """True if this file cannot be depended on (needs_revision or blocked)."""
        return self.get_status(file_id) in TERMINAL_FAILED

    def reset_failed_to_pending(self):
        """
        Reset all needs_revision AND blocked entries back to pending so they
        will be retried on the next run.

        Both states are reset because blocked files were only blocked due to
        a failed dependency — if we're retrying, those blockers may succeed
        this time and the blocked files should get another chance too.
        """
        changed = 0
        for file_id, entry in self._data.items():
            if entry.get("status") in (Status.NEEDS_REVISION, Status.BLOCKED):
                entry["status"] = Status.PENDING
                entry["error"] = None
                changed += 1
        if changed:
            self._save()
            print(f"  [RETRY] Reset {changed} failed/blocked file(s) to pending.")
        else:
            print("  [RETRY] No failed files to reset.")