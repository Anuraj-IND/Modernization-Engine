"""
dag_builder.py — builds a networkx DAG from phase1 output.

Nodes are relative file path strings (e.g. 'src\\main\\java\\...\\Foo.java').
Edges point FROM dependency TO dependent (leaves first in topological sort).

Reads nodes from ir_registry.json["modules"] (authoritative).
Reads edges from dependency_graph.json["dependencies"] — filtering to
import/include/call types only. "external" deps are discarded.
"""

import json
import networkx as nx
from pathlib import Path

INTERNAL_DEP_TYPES = {"import", "include", "call"}


def load_dag(phase1_output_dir: str | Path) -> nx.DiGraph:
    """
    Returns a DiGraph where:
      - Each node is a relative .java file path string
      - Edges point FROM dependency TO dependent
        e.g. LeafX → MainManager means "LeafX must be processed before MainManager"
    
    FIX: edge direction is dst→src (dependency first), not src→dst (which was
    processing MainManager before its dependencies).
    """
    base          = Path(phase1_output_dir)
    graph_path    = base / "dependency_graph.json"
    registry_path = base / "ir_registry.json"

    graph_data    = json.loads(graph_path.read_text(encoding="utf-8"))
    registry_data = json.loads(registry_path.read_text(encoding="utf-8"))

    G = nx.DiGraph()

    modules = registry_data.get("modules", [])

    # module_id -> file_path
    id_to_path: dict[str, str] = {}
    for mod in modules:
        mid   = mod.get("module_id", "")
        fpath = mod.get("file_path", "")
        if mid and fpath:
            id_to_path[mid] = fpath

    # Add every Java file as a node
    for mod in modules:
        fpath = mod.get("file_path", "")
        if not fpath or not fpath.endswith(".java"):
            continue
        G.add_node(
            fpath,
            module_id = mod.get("module_id", ""),
            name      = mod.get("name", ""),
            is_smelly = mod.get("is_smelly", False),
            imports   = mod.get("imports", []),
        )

    # Build edges from dependency_graph.json["dependencies"]
    # FIX: G.add_edge(dst_path, src_path) — dependency points TO dependent
    # so topological sort yields leaves (no incoming edges) first.
    # Previously was G.add_edge(src_path, dst_path) which processed
    # MainManager before its dependencies.
    for dep in graph_data.get("dependencies", []):
        dep_type = dep.get("dependency_type", "")
        if dep_type not in INTERNAL_DEP_TYPES:
            continue

        src_id = dep.get("source_module_id", "")  # the file that HAS the dependency
        dst_id = dep.get("target_module_id", "")  # the file being depended ON

        src_path = id_to_path.get(src_id, "")
        dst_path = id_to_path.get(dst_id, "")

        if src_path and dst_path and src_path in G and dst_path in G and src_path != dst_path:
            # Edge: dependency (dst) -> dependent (src)
            # "dst must be processed before src"
            G.add_edge(dst_path, src_path)

    # Also read edges from each module's own "dependencies" list (if populated)
    for mod in modules:
        fpath = mod.get("file_path", "")
        if not fpath or not fpath.endswith(".java"):
            continue
        for dep in mod.get("dependencies", []):
            if isinstance(dep, dict):
                dep_type = dep.get("dependency_type", "")
                if dep_type not in INTERNAL_DEP_TYPES:
                    continue
                dep_id = dep.get("module_id") or dep.get("target_id") or dep.get("id")
            else:
                dep_id = dep
            dep_path = id_to_path.get(str(dep_id), "")
            if dep_path and dep_path in G and dep_path != fpath:
                G.add_edge(dep_path, fpath)  # dependency -> dependent

    return G


def get_processing_order(G: nx.DiGraph) -> list[str]:
    """
    Returns nodes in topological order (leaves/dependencies first).
    Handles cycles by removing minimum back-edges.
    """
    G.remove_edges_from(list(nx.selfloop_edges(G)))

    while True:
        try:
            return list(nx.topological_sort(G))
        except nx.NetworkXUnfeasible:
            try:
                cycle = nx.find_cycle(G, orientation="original")
                u, v, _ = cycle[-1]
                G.remove_edge(u, v)
            except nx.NetworkXNoCycle:
                break

    return list(G.nodes())


topological_order = get_processing_order


def get_direct_dependencies(G: nx.DiGraph, node: str) -> list[str]:
    """Returns direct predecessors of node (files this node depends on)."""
    return list(G.predecessors(node))