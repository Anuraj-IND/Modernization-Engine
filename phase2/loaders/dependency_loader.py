import json
from pathlib import Path
from typing import Dict, List, Any


class DependencyLoader:
    """
    Loads dependency graph produced by Phase 1.
    Builds forward and reverse adjacency maps.
    """

    def __init__(self, dependency_path: str):
        self.dependency_path = Path(dependency_path)

        if not self.dependency_path.exists():
            raise FileNotFoundError(f"Dependency file not found: {self.dependency_path}")

        self.raw_data    = self._load_json()
        self.dependencies = self.raw_data.get("dependencies", [])

        self.adjacency:         Dict[str, List[Dict[str, Any]]] = {}
        self.reverse_adjacency: Dict[str, List[Dict[str, Any]]] = {}

        self._build_graph()

    def _load_json(self) -> Dict[str, Any]:
        with open(self.dependency_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _build_graph(self):
        for edge in self.dependencies:
            source   = edge.get("source_module_id")
            target   = edge.get("target_module_id")
            dep_type = edge.get("dependency_type")

            if not source or not target:
                continue

            self.adjacency.setdefault(source, []).append({"target": target, "type": dep_type})
            self.reverse_adjacency.setdefault(target, []).append({"source": source, "type": dep_type})

    # -------------------------
    # Public API
    # -------------------------

    def get_dependencies_of(self, module_id: str) -> List[Dict[str, Any]]:
        """Outgoing edges from this module."""
        return self.adjacency.get(module_id, [])

    def get_dependents_of(self, module_id: str) -> List[Dict[str, Any]]:
        """Incoming edges to this module."""
        return self.reverse_adjacency.get(module_id, [])

    def get_internal_dependencies(self, module_id: str) -> List[str]:
        return [
            edge["target"]
            for edge in self.get_dependencies_of(module_id)
            if edge["type"] in ("import", "call", "copy")
        ]

    def get_external_dependencies(self, module_id: str) -> List[str]:
        return [
            edge["target"]
            for edge in self.get_dependencies_of(module_id)
            if edge["type"] == "external"
        ]

    def get_all_module_ids(self) -> List[str]:
        """All module IDs that appear as sources or targets."""
        ids = set(self.adjacency.keys()) | set(self.reverse_adjacency.keys())
        return list(ids)

    def stats(self) -> Dict[str, Any]:
        return {
            "total_edges":                len(self.dependencies),
            "total_nodes_with_outgoing":  len(self.adjacency),
            "total_nodes_with_incoming":  len(self.reverse_adjacency),
        }