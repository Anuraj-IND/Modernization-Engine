from typing import Set, Dict
from phase2.graph.graph_index import GraphIndex


class GraphExpander:
    """
    Performs multi-hop structural expansion from seed modules.
    Used during hybrid retrieval to pull in neighbors.
    """

    def __init__(self, graph_index: GraphIndex):
        self.graph = graph_index

    def expand(self, start_module_id: str, depth: int = 1) -> Set[str]:
        """
        Expand graph neighborhood up to `depth` hops.
        Returns all visited module_ids (excluding the start node).
        """
        visited:  Set[str] = set()
        frontier: Set[str] = {start_module_id}

        for _ in range(depth):
            next_frontier: Set[str] = set()

            for module_id in frontier:
                if module_id in visited:
                    continue
                visited.add(module_id)
                for neighbor in self.graph.get_neighbors(module_id):
                    if neighbor not in visited:
                        next_frontier.add(neighbor)

            frontier = next_frontier

        return visited

    def expand_many(self, module_ids: Set[str], depth: int = 1) -> Set[str]:
        """
        Expand from multiple seeds. Returns union of all expansions.
        """
        result: Set[str] = set()
        for mid in module_ids:
            result |= self.expand(mid, depth)
        return result

    def get_cross_language_neighbors(self, module_id: str) -> Set[str]:
        """
        Return cross-language bridge targets and callers for a module.
        """
        result: Set[str] = set()
        result.update(self.graph.get_cross_lang_targets(module_id))
        result.update(self.graph.get_cross_lang_callers(module_id))
        return result