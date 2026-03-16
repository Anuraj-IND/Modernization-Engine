from typing import Dict, List, Set
from phase2.graph.graph_index import GraphIndex
from phase2.builders.module_document_builder import ModuleDocumentBuilder
from phase2.builders.system_document_builder import SystemDocumentBuilder
from phase2.retrieval.hybrid_retriever import RetrievalResult


class ContextAssembler:
    """
    Step 2.7.5 — Assembles the final structured context string
    that is passed to the LLM.

    Order:
      [1] Primary modules     (semantic hits)
      [2] Neighbor modules    (graph expansion)
      [3] Cross-language bridges
      [4] Cycle context
      [5] Entry point flow    (when injected)
      [6] System documents    (overview / summary) - appended for global queries
    """

    MAX_MODULES_IN_CONTEXT = 20    # guard against context overflow
    SEPARATOR = "\n" + ("─" * 60) + "\n"

    def __init__(self, graph: GraphIndex):
        self.graph       = graph
        self.mod_builder = ModuleDocumentBuilder(graph)
        self.sys_builder = SystemDocumentBuilder(graph)

    # -------------------------------------------------------
    # Public API
    # -------------------------------------------------------

    def assemble(
        self,
        retrieval_result: RetrievalResult,
        include_system_docs: bool = False,
    ) -> str:
        """
        Build the complete context string from a RetrievalResult.
        """
        sections: List[str] = []
        seen_ids: Set[str]  = set()

        # Resolve all module documents from the retrieval result
        # Keep a budget to avoid context overflow
        budget = self.MAX_MODULES_IN_CONTEXT

        # 1. Primary modules
        primary_section = self._build_section(
            retrieval_result.primary_modules, "PRIMARY MODULES (Semantic Match)",
            seen_ids, budget
        )
        if primary_section:
            sections.append(primary_section)
            budget -= len(retrieval_result.primary_modules)

        # 2. Graph expansion (neighbours)
        neighbor_section = self._build_section(
            [m for m in retrieval_result.expanded_modules if m.source in ("graph_expansion", "entry_flow")],
            "NEIGHBORING MODULES (Structural Expansion)",
            seen_ids, budget
        )
        if neighbor_section:
            sections.append(neighbor_section)

        # 3. Cross-language bridges
        cross_section = self._build_section(
            [m for m in retrieval_result.expanded_modules if m.source == "cross_language"],
            "CROSS-LANGUAGE BRIDGES",
            seen_ids, budget
        )
        if cross_section:
            sections.append(cross_section)

        # 4. Cycle context
        if retrieval_result.cycle_modules:
            cycle_section = self._build_section(
                retrieval_result.cycle_modules,
                "CIRCULAR DEPENDENCY CONTEXT",
                seen_ids, budget
            )
            if cycle_section:
                sections.append(cycle_section)

        # 5. Entry point flow summaries
        if retrieval_result.entry_flow_ids:
            flow_parts = ["### ENTRY POINT FLOWS\n"]
            for eid in retrieval_result.entry_flow_ids:
                flow_text = self.sys_builder.build_entry_point_flow(eid, max_depth=3)
                flow_parts.append(flow_text)
            sections.append("\n".join(flow_parts))

        # 6. Optional: system-level documents
        if include_system_docs:
            sections.append("### PROJECT OVERVIEW\n" + self.sys_builder.build_project_overview())
            sections.append("### DEPENDENCY SUMMARY\n" + self.sys_builder.build_dependency_summary())

        if not sections:
            return "No relevant architectural context found for this query."

        return self.SEPARATOR.join(sections)

    # -------------------------------------------------------
    # Internal helpers
    # -------------------------------------------------------

    def _build_section(
        self,
        modules,
        section_title: str,
        seen_ids: Set[str],
        budget: int,
    ) -> str:
        if not modules or budget <= 0:
            return ""

        parts = [f"### {section_title}\n"]
        count = 0

        for m in modules:
            if m.module_id in seen_ids:
                continue
            if count >= budget:
                break

            seen_ids.add(m.module_id)
            doc_text = self.mod_builder.build_document(m.module_id)
            if doc_text.strip():
                parts.append(doc_text)
                count += 1

        if count == 0:
            return ""
        return "\n".join(parts)

    def assemble_for_structural_query(self, module_ids: List[str]) -> str:
        """
        Lightweight assembler for pure structural queries (no semantic retrieval needed).
        Called by query engine for direct look-ups like 'what calls PROCTRAN?'
        """
        parts = []
        for mid in module_ids:
            doc = self.mod_builder.build_document(mid)
            if doc.strip():
                parts.append(doc)
        if not parts:
            return "No matching modules found."
        return self.SEPARATOR.join(parts)