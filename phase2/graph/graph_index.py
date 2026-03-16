from typing import Dict, List, Set, Optional
from phase2.loaders.ir_loader import IRLoader
from phase2.loaders.dependency_loader import DependencyLoader
from phase2.loaders.metadata_loader import MetadataLoader

# All edge types that represent internal (within-project) relationships
INTERNAL_EDGE_TYPES = {"import", "call",}


class GraphIndex:
    """
    Unified architectural graph model.
    Single source of truth for all structural queries.
    """

    def __init__(
        self,
        ir_loader: IRLoader,
        dependency_loader: DependencyLoader,
        metadata_loader: MetadataLoader,
    ):
        self.ir   = ir_loader
        self.deps = dependency_loader
        self.meta = metadata_loader

        # Pre-build cross-language bridge maps for fast lookup
        self._cross_lang_from: Dict[str, List[str]] = {}  # java_id → [cobol_ids]
        self._cross_lang_to:   Dict[str, List[str]] = {}  # cobol_id → [java_ids]
        self._build_cross_lang_index()

    # -------------------------
    # Internal setup
    # -------------------------

    def _build_cross_lang_index(self):
        for edge in self.meta.get_cross_language_edges():
            src = edge.get("source")
            tgt = edge.get("target")
            if src and tgt:
                self._cross_lang_from.setdefault(src, []).append(tgt)
                self._cross_lang_to.setdefault(tgt, []).append(src)

    # -------------------------
    # Module Info
    # -------------------------

    def get_module(self, module_id: str) -> Optional[Dict]:
        return self.ir.get_module_by_id(module_id)

    def get_module_name(self, module_id: str) -> Optional[str]:
        module = self.get_module(module_id)
        return module["name"] if module else None

    def get_module_language(self, module_id: str) -> Optional[str]:
        module = self.get_module(module_id)
        return module["language"] if module else None

    # -------------------------
    # Dependency Access
    # -------------------------

    def get_outgoing(self, module_id: str) -> List[Dict]:
        return self.deps.get_dependencies_of(module_id)

    def get_incoming(self, module_id: str) -> List[Dict]:
        return self.deps.get_dependents_of(module_id)

    # -------------------------
    # Metadata Signals
    # -------------------------

    def is_entry_point(self, module_id: str) -> bool:
        return self.meta.is_entry_point(module_id)

    def is_in_cycle(self, module_id: str) -> bool:
        return self.meta.is_in_circular_dependency(module_id)

    def get_cycle_cluster(self, module_id: str) -> List[str]:
        return self.meta.get_cycle_for_module(module_id)

    def get_cross_language_edges(self) -> List[Dict]:
        return self.meta.get_cross_language_edges()

    def get_cross_lang_targets(self, module_id: str) -> List[str]:
        """Other-language modules this module calls."""
        return self._cross_lang_from.get(module_id, [])

    def get_cross_lang_callers(self, module_id: str) -> List[str]:
        """Other-language modules that call this module."""
        return self._cross_lang_to.get(module_id, [])

    # -------------------------
    # High-Level Queries
    # -------------------------

    def get_callers(self, module_id: str) -> List[str]:
        """All module_ids that call/import/copy this module."""
        return [edge["source"] for edge in self.get_incoming(module_id)]

    def get_callees(self, module_id: str) -> List[str]:
        """All internal module_ids this module calls/imports/copies."""
        return [
            edge["target"]
            for edge in self.get_outgoing(module_id)
            if edge["type"] in INTERNAL_EDGE_TYPES
        ]

    def get_neighbors(self, module_id: str) -> Set[str]:
        """Union of callees (resolved) + callers (resolved)."""
        neighbors: Set[str] = set()

        for edge in self.get_outgoing(module_id):
            if edge["type"] in INTERNAL_EDGE_TYPES:
                if self.ir.get_module_by_id(edge["target"]):
                    neighbors.add(edge["target"])

        for edge in self.get_incoming(module_id):
            if self.ir.get_module_by_id(edge["source"]):
                neighbors.add(edge["source"])

        return neighbors

    # -------------------------
    # Graph Metrics
    # -------------------------

    def out_degree(self, module_id: str) -> int:
        return len([e for e in self.get_outgoing(module_id) if e["type"] in INTERNAL_EDGE_TYPES])

    def in_degree(self, module_id: str) -> int:
        return len(self.get_incoming(module_id))

    def top_modules_by_out_degree(self, n: int = 10) -> List[Dict]:
        all_ids = [m["module_id"] for m in self.ir.get_all_modules()]
        scored  = [(mid, self.out_degree(mid)) for mid in all_ids]
        scored.sort(key=lambda x: x[1], reverse=True)
        return [{"module_id": mid, "name": self.get_module_name(mid), "out_degree": d}
                for mid, d in scored[:n]]

    def top_modules_by_in_degree(self, n: int = 10) -> List[Dict]:
        all_ids = [m["module_id"] for m in self.ir.get_all_modules()]
        scored  = [(mid, self.in_degree(mid)) for mid in all_ids]
        scored.sort(key=lambda x: x[1], reverse=True)
        return [{"module_id": mid, "name": self.get_module_name(mid), "in_degree": d}
                for mid, d in scored[:n]]

    # -------------------------
    # BFS Reachability
    # -------------------------

    def bfs_reachable(self, start_module_id: str, max_depth: int = 5) -> Dict[str, int]:
        """
        BFS from start node. Returns {module_id: depth}.
        Only follows resolved internal edges.
        """
        visited: Dict[str, int] = {}
        queue = [(start_module_id, 0)]

        while queue:
            current, depth = queue.pop(0)
            if current in visited or depth > max_depth:
                continue
            visited[current] = depth
            for neighbor in self.get_callees(current):
                if neighbor not in visited and self.ir.get_module_by_id(neighbor):
                    queue.append((neighbor, depth + 1))

        return visited