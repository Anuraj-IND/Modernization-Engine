from typing import Dict, List
from phase2.graph.graph_index import GraphIndex


class SystemDocumentBuilder:
    """
    Builds system-level context documents.
    These are global nodes injected into the vector index alongside module docs.

    Produces:
      - Project Overview Node    (Step 2.4.1)
      - Dependency Summary Node  (Step 2.4.2)
      - Entry Point Flow Seeds   (Step 2.4.3)
    """

    def __init__(self, graph: GraphIndex):
        self.graph = graph

    # -------------------------------------------------------
    # 2.4.1  Project Overview
    # -------------------------------------------------------

    def build_project_overview(self) -> str:
        stats = self.graph.meta.get_project_stats()
        lang_dist = stats.get("languages", {})
        entry_ids = self.graph.meta.get_entry_point_ids()
        cross     = self.graph.meta.get_cross_language_edges()
        cycles    = self.graph.meta.get_circular_dependency_clusters()

        doc = []
        doc.append("=== PROJECT OVERVIEW ===")
        doc.append("")
        doc.append(f"Total Modules:       {stats.get('total_modules', 0)}")
        doc.append(f"Total Procedures:    {stats.get('total_procedures', 0)}")
        doc.append(f"Total Data Structs:  {stats.get('total_data_structures', 0)}")
        doc.append(f"Total Dependencies:  {stats.get('total_dependencies', 0)}")
        doc.append("")

        doc.append("Language Distribution:")
        for lang, count in lang_dist.items():
            doc.append(f"  {lang.upper()}: {count} modules")
        doc.append("")

        doc.append("Entry Points:")
        if entry_ids:
            for eid in entry_ids:
                name = self.graph.get_module_name(eid) or eid
                lang = self.graph.get_module_language(eid) or "?"
                doc.append(f"  - {name} [{lang.upper()}]")
        else:
            doc.append("  - None detected")
        doc.append("")

        doc.append(f"Cross-Language Bridges: {'Yes' if cross else 'No'}")
        if cross:
            doc.append(f"  Total cross-language edges: {len(cross)}")
        doc.append("")

        doc.append(f"Circular Dependencies: {'Yes' if cycles else 'No'}")
        if cycles:
            doc.append(f"  Total cycle clusters: {len(cycles)}")
            for i, cluster in enumerate(cycles, 1):
                names = [self.graph.get_module_name(mid) or mid for mid in cluster]
                doc.append(f"  Cluster {i}: {' → '.join(names)}")
        doc.append("")

        return "\n".join(doc)

    # -------------------------------------------------------
    # 2.4.2  Dependency Summary
    # -------------------------------------------------------

    def build_dependency_summary(self) -> str:
        doc = []
        doc.append("=== DEPENDENCY SUMMARY ===")
        doc.append("")

        # Top 10 most connected (outgoing)
        top_out = self.graph.top_modules_by_out_degree(10)
        doc.append("Top 10 Modules by Outgoing Dependencies (most dependent on others):")
        for entry in top_out:
            doc.append(f"  - {entry['name'] or entry['module_id']} → {entry['out_degree']} outgoing")
        doc.append("")

        # Top 10 most called (incoming)
        top_in = self.graph.top_modules_by_in_degree(10)
        doc.append("Top 10 Modules by Incoming Dependencies (most relied upon):")
        for entry in top_in:
            doc.append(f"  - {entry['name'] or entry['module_id']} ← {entry['in_degree']} callers")
        doc.append("")

        # Cross-language bridges
        cross = self.graph.meta.get_cross_language_edges()
        doc.append(f"Cross-Language Bridges ({len(cross)} total):")
        for edge in cross:
            src_name = self.graph.get_module_name(edge.get("source", "")) or edge.get("source", "?")
            tgt_name = self.graph.get_module_name(edge.get("target", "")) or edge.get("target", "?")
            src_lang = self.graph.get_module_language(edge.get("source", "")) or "?"
            tgt_lang = self.graph.get_module_language(edge.get("target", "")) or "?"
            doc.append(f"  {src_name} [{src_lang.upper()}] → {tgt_name} [{tgt_lang.upper()}]")
        doc.append("")

        # Cycle cluster sizes
        cycles = self.graph.meta.get_circular_dependency_clusters()
        doc.append(f"Circular Dependency Clusters ({len(cycles)} total):")
        for i, cluster in enumerate(cycles, 1):
            names = [self.graph.get_module_name(mid) or mid for mid in cluster]
            doc.append(f"  Cluster {i} ({len(cluster)} modules): {', '.join(names)}")
        if not cycles:
            doc.append("  None")
        doc.append("")

        return "\n".join(doc)

    # -------------------------------------------------------
    # 2.4.3  Entry Point Flow Seeds
    # -------------------------------------------------------

    def build_entry_point_flow(self, entry_module_id: str, max_depth: int = 5) -> str:
        """
        BFS from one entry point — builds a human-readable call flow document.
        """
        entry_name = self.graph.get_module_name(entry_module_id) or entry_module_id
        entry_lang = self.graph.get_module_language(entry_module_id) or "?"

        reachable = self.graph.bfs_reachable(entry_module_id, max_depth=max_depth)

        doc = []
        doc.append(f"=== ENTRY POINT FLOW: {entry_name} ===")
        doc.append(f"Language: {entry_lang.upper()}")
        doc.append(f"Reachable Modules: {len(reachable)}")
        doc.append("")

        # Group by depth
        by_depth: Dict[int, List[str]] = {}
        for mid, depth in reachable.items():
            by_depth.setdefault(depth, []).append(mid)

        for depth in sorted(by_depth.keys()):
            label = "Entry" if depth == 0 else f"Depth {depth}"
            doc.append(f"{label}:")
            for mid in by_depth[depth]:
                name = self.graph.get_module_name(mid) or mid
                lang = self.graph.get_module_language(mid) or "?"
                in_cycle = "⚠ CYCLE" if self.graph.is_in_cycle(mid) else ""
                doc.append(f"  - {name} [{lang.upper()}] {in_cycle}")
            doc.append("")

        return "\n".join(doc)

    def build_all_entry_point_flows(self, max_depth: int = 5) -> Dict[str, str]:
        """Returns {entry_module_id: flow_document} for all entry points."""
        flows = {}
        for eid in self.graph.meta.get_entry_point_ids():
            flows[eid] = self.build_entry_point_flow(eid, max_depth=max_depth)
        return flows

    # -------------------------------------------------------
    # Combined: all system docs
    # -------------------------------------------------------

    def build_all(self, max_depth: int = 5) -> Dict[str, str]:
        """
        Returns all system-level documents keyed by a stable ID.
        """
        docs = {
            "__project_overview__":    self.build_project_overview(),
            "__dependency_summary__":  self.build_dependency_summary(),
        }
        for eid, flow_doc in self.build_all_entry_point_flows(max_depth).items():
            docs[f"__entry_flow__{eid}"] = flow_doc
        return docs