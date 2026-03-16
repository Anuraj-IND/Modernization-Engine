from typing import List, Set, Dict, Any, Optional
from dataclasses import dataclass, field

from phase2.graph.graph_index import GraphIndex
from phase2.graph.graph_expander import GraphExpander


# -------------------------------------------------------
# Data classes
# -------------------------------------------------------

@dataclass
class RetrievedModule:
    """A module pulled into the context with a reason tag."""
    module_id:   str
    name:        str
    language:    str
    source:      str        # "semantic" | "graph_expansion" | "cross_language" | "cycle" | "entry_flow"
    depth:       int = 0    # 0 = direct hit, 1+ = expansion hop

@dataclass
class RetrievalResult:
    """Complete result from one hybrid retrieval pass."""
    query:            str
    primary_modules:  List[RetrievedModule] = field(default_factory=list)
    expanded_modules: List[RetrievedModule] = field(default_factory=list)
    cycle_modules:    List[RetrievedModule] = field(default_factory=list)
    entry_flow_ids:   List[str]             = field(default_factory=list)  # entry point module_ids injected
    all_module_ids:   Set[str]              = field(default_factory=set)

    def all_retrieved(self) -> List[RetrievedModule]:
        return self.primary_modules + self.expanded_modules + self.cycle_modules


# -------------------------------------------------------
# Query intent signals
# -------------------------------------------------------

FLOW_KEYWORDS     = {"flow", "entry", "request", "call chain", "trace", "path", "how does", "from", "route"}
SMELL_KEYWORDS    = {"cycle", "circular", "coupled", "coupling", "tightly", "smell", "antipattern", "most dependencies"}
CROSS_LANG_KW     = {"java", "cobol", "bridge", "cross", "language", "interop", "calls between"}
STRUCTURAL_KW     = {"calls", "depends", "who calls", "dependents", "callers", "callees", "uses"}


def _query_signals(query: str) -> Dict[str, bool]:
    q = query.lower()
    return {
        "is_flow":        any(kw in q for kw in FLOW_KEYWORDS),
        "is_smell":       any(kw in q for kw in SMELL_KEYWORDS),
        "is_cross_lang":  any(kw in q for kw in CROSS_LANG_KW),
        "is_structural":  any(kw in q for kw in STRUCTURAL_KW),
    }


# -------------------------------------------------------
# Main retriever
# -------------------------------------------------------

class HybridRetriever:
    """
    Step 2.7 — Hybrid Retrieval Engine.

    Pipeline:
      1. Semantic retrieval from vector index (top-K documents)
      2. Structural graph expansion (depth-1 or depth-2 neighbors)
      3. Entry point boosting when query is flow-oriented
      4. Cycle injection when a retrieved module is in a cycle
    """

    def __init__(
        self,
        graph:     GraphIndex,
        retriever,                 # LlamaIndex retriever from VectorIndexBuilder
        expansion_depth: int = 1,
        top_k:           int = 8,
    ):
        self.graph    = graph
        self.retriever = retriever
        self.expander = GraphExpander(graph)
        self.expansion_depth = expansion_depth
        self.top_k    = top_k

    # -------------------------------------------------------
    # Public entry point
    # -------------------------------------------------------

    def retrieve(self, query: str) -> RetrievalResult:
        result = RetrievalResult(query=query)
        signals = _query_signals(query)

        # Step 1 — Semantic retrieval
        primary_ids = self._semantic_retrieve(query, result)

        # Step 2 — Graph expansion
        self._graph_expand(primary_ids, result)

        # Step 3 — Entry point boosting
        if signals["is_flow"] or signals["is_entry"] if "is_entry" in signals else signals["is_flow"]:
            self._boost_entry_points(query, result)

        # Step 4 — Cycle injection
        self._inject_cycles(result)

        # Build final deduped set
        result.all_module_ids = {m.module_id for m in result.all_retrieved()}

        return result

    # -------------------------------------------------------
    # Step 1 — Semantic Retrieval
    # -------------------------------------------------------

    def _semantic_retrieve(self, query: str, result: RetrievalResult) -> Set[str]:
        """
        Query the vector index. Extract module_ids from document metadata.
        Returns set of primary module_ids.
        """
        nodes = self.retriever.retrieve(query)
        primary_ids: Set[str] = set()

        for node in nodes:
            meta = node.metadata or {}
            mid  = meta.get("module_id")
            if not mid:
                continue
            if mid in primary_ids:
                continue

            module = self.graph.get_module(mid)
            if not module:
                continue

            primary_ids.add(mid)
            result.primary_modules.append(RetrievedModule(
                module_id=mid,
                name=module.get("name", mid),
                language=module.get("language", ""),
                source="semantic",
                depth=0,
            ))

        return primary_ids

    # -------------------------------------------------------
    # Step 2 — Graph Expansion
    # -------------------------------------------------------

    def _graph_expand(self, primary_ids: Set[str], result: RetrievalResult):
        """Expand each primary hit by `expansion_depth` graph hops."""
        already_seen = {m.module_id for m in result.primary_modules}

        expanded = self.expander.expand_many(primary_ids, depth=self.expansion_depth)
        expanded -= already_seen  # don't re-add primary hits

        for mid in expanded:
            module = self.graph.get_module(mid)
            if not module:
                continue
            result.expanded_modules.append(RetrievedModule(
                module_id=mid,
                name=module.get("name", mid),
                language=module.get("language", ""),
                source="graph_expansion",
                depth=1,
            ))

        # Also inject cross-language neighbors for every primary hit
        for pid in primary_ids:
            for cid in self.expander.get_cross_language_neighbors(pid):
                if cid in already_seen:
                    continue
                module = self.graph.get_module(cid)
                if not module:
                    continue
                already_seen.add(cid)
                result.expanded_modules.append(RetrievedModule(
                    module_id=cid,
                    name=module.get("name", cid),
                    language=module.get("language", ""),
                    source="cross_language",
                    depth=1,
                ))

    # -------------------------------------------------------
    # Step 3 — Entry Point Boosting
    # -------------------------------------------------------

    def _boost_entry_points(self, query: str, result: RetrievalResult):
        """
        Inject the most relevant entry point + its precomputed reachable set
        when the query is about call flows.
        """
        entry_ids = self.graph.meta.get_entry_point_ids()
        if not entry_ids:
            return

        already_seen = {m.module_id for m in result.all_retrieved()}
        q_lower = query.lower()

        # Prefer the entry point whose name appears in the query
        chosen_entry = None
        for eid in entry_ids:
            ename = (self.graph.get_module_name(eid) or "").lower()
            if ename and ename in q_lower:
                chosen_entry = eid
                break

        # Fallback: pick first entry point
        if not chosen_entry and entry_ids:
            chosen_entry = entry_ids[0]

        if not chosen_entry:
            return

        result.entry_flow_ids.append(chosen_entry)

        # BFS from entry point (shallow, depth 2)
        reachable = self.graph.bfs_reachable(chosen_entry, max_depth=2)
        for mid, depth in reachable.items():
            if mid in already_seen:
                continue
            module = self.graph.get_module(mid)
            if not module:
                continue
            already_seen.add(mid)
            result.expanded_modules.append(RetrievedModule(
                module_id=mid,
                name=module.get("name", mid),
                language=module.get("language", ""),
                source="entry_flow",
                depth=depth,
            ))

    # -------------------------------------------------------
    # Step 4 — Cycle Injection
    # -------------------------------------------------------

    def _inject_cycles(self, result: RetrievalResult):
        """
        For every already-retrieved module that is in a cycle,
        add its cluster members to the result with source="cycle".
        """
        already_seen = {m.module_id for m in result.all_retrieved()}

        to_check = list(already_seen)   # snapshot before we add more
        for mid in to_check:
            if not self.graph.is_in_cycle(mid):
                continue
            for cluster_mid in self.graph.get_cycle_cluster(mid):
                if cluster_mid in already_seen:
                    continue
                module = self.graph.get_module(cluster_mid)
                if not module:
                    continue
                already_seen.add(cluster_mid)
                result.cycle_modules.append(RetrievedModule(
                    module_id=cluster_mid,
                    name=module.get("name", cluster_mid),
                    language=module.get("language", ""),
                    source="cycle",
                    depth=0,
                ))