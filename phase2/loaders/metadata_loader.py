import json
from pathlib import Path
from typing import Dict, List, Any


class MetadataLoader:
    """
    Loads project metadata produced by Phase 1.
    Exposes entry points, cross-language edges, circular dependencies.
    """

    def __init__(self, metadata_path: str):
        self.metadata_path = Path(metadata_path)

        if not self.metadata_path.exists():
            raise FileNotFoundError(f"Metadata file not found: {self.metadata_path}")

        self.raw_data = self._load_json()

        self.total_modules          = self.raw_data.get("total_modules", 0)
        self.total_procedures       = self.raw_data.get("total_procedures", 0)
        self.total_data_structures  = self.raw_data.get("total_data_structures", 0)
        self.total_dependencies     = self.raw_data.get("total_dependencies", 0)

        self.language_distribution  = self.raw_data.get("language_distribution", {})
        self.entry_points           = self.raw_data.get("entry_points", [])
        self.cross_language_edges   = self.raw_data.get("cross_language_edges", [])
        # Phase 1 exporter uses "circular_dependencies" key
        self.circular_dependencies  = (
            self.raw_data.get("circular_dependencies", [])
            or self.raw_data.get("metadata_cycles", [])
        )

        # Fast lookup: module_id → cycle index
        self._cycle_index: Dict[str, int] = {}
        for i, cluster in enumerate(self.circular_dependencies):
            for mid in cluster:
                self._cycle_index[mid] = i

    def _load_json(self) -> Dict[str, Any]:
        with open(self.metadata_path, "r", encoding="utf-8") as f:
            return json.load(f)

    # -------------------------
    # Public API
    # -------------------------

    def get_entry_point_ids(self) -> List[str]:
        return self.entry_points

    def get_cross_language_edges(self) -> List[Dict[str, str]]:
        return self.cross_language_edges

    def get_circular_dependency_clusters(self) -> List[List[str]]:
        return self.circular_dependencies

    def get_cycle_for_module(self, module_id: str) -> List[str]:
        """Return the cluster that contains this module, or []."""
        idx = self._cycle_index.get(module_id)
        if idx is None:
            return []
        return self.circular_dependencies[idx]

    def get_language_distribution(self) -> Dict[str, int]:
        return self.language_distribution

    def get_project_stats(self) -> Dict[str, Any]:
        return {
            "total_modules":         self.total_modules,
            "total_procedures":      self.total_procedures,
            "total_data_structures": self.total_data_structures,
            "total_dependencies":    self.total_dependencies,
            "languages":             self.language_distribution,
        }

    def is_entry_point(self, module_id: str) -> bool:
        return module_id in self.entry_points

    def is_in_circular_dependency(self, module_id: str) -> bool:
        return module_id in self._cycle_index