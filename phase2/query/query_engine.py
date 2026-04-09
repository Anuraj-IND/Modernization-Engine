"""
query_engine.py — Query Orchestration Engine
=============================================

Query types:

  LIST      — "list all files / modules / classes / functions"
               Answered DIRECTLY from the in-memory graph index.
               No vector search, no LLM, no tokens consumed.
               Returns the actual data instantly.

  OVERVIEW  — "what is this codebase / tell me about the project"
               Uses compact project_overview doc (~150 tokens). No OOM.

  STRUCTURAL — "what calls X / dependencies of Y / cross-language bridge"
               Graph lookup by module name → truncated context → LLM.

  FLOW      — "trace from entry point / call chain / walk through"
               BFS traversal → truncated → LLM.

  SMELL     — "circular deps / most coupled / architectural smells"
               Pre-computed graph metrics → LLM.

  HYBRID    — everything else.
               LlamaIndex RetrieverQueryEngine: top-3 × 512-token chunks.
               A compact module registry header is prepended so the LLM
               always knows what modules exist before seeing the chunks.
               Total prompt ≈ 1700 tokens → fits in 2048 ctx.

Why LIST queries must bypass the vector index:
  Vector search finds "semantically similar chunks", not "all items of type X".
  "List all java files" has no matching chunk — the index stores per-module docs,
  not directory listings. The LLM hallucinates when forced to answer from 3
  unrelated chunks. The graph index already has every module in RAM; we just
  iterate and format.
"""

import sys
from typing import Optional, List
from dataclasses import dataclass

from phase2.graph.graph_index import GraphIndex
from phase2.retrieval.hybrid_retriever import HybridRetriever
from phase2.retrieval.context_assembler import ContextAssembler
from phase2.builders.system_document_builder import SystemDocumentBuilder


# ── Context budget ────────────────────────────────────────────────────────────
# 4 chars ≈ 1 token.  2048 total − 400 (system+question) = 1648 tokens = ~6500 chars.
DIRECT_CONTEXT_CHAR_LIMIT = 5_000

# Compact registry header injected into every hybrid LlamaIndex query.
# Shows the LLM what modules exist so it can't say "there are no files".
REGISTRY_CHAR_LIMIT = 1_200   # ~300 tokens reserved for the header


# ── Response dataclass ────────────────────────────────────────────────────────

@dataclass
class QueryResponse:
    query:        str
    answer:       str
    query_type:   str    # list | overview | structural | flow | smell | hybrid
    context_chars: int = 0


# ── Query classifier ──────────────────────────────────────────────────────────

# LIST — must be checked FIRST, before any other pattern
LIST_PATTERNS = [
    "list all", "show all", "give me all", "what files", "what are all",
    "all files", "all modules", "all classes", "all functions", "all java",
    "all c files", "list files", "list modules", "list classes",
    "enumerate", "give me a list", "show me all", "what modules",
    "all the files", "all the modules", "all the classes",
]

OVERVIEW_PATTERNS = [
    "what is this", "tell me about", "overview", "what does this",
    "codebase", "whole project", "what's this", "whats this",
    "summarize", "describe the", "what kind of", "about this",
]
SMELL_PATTERNS = [
    "circular", "cycle", "tight coupling", "most depended",
    "most calls", "architectural smell", "most outgoing", "most incoming",
]
FLOW_PATTERNS = [
    "trace", "flow from", "call chain", "entry point", "path from",
    "how does a request", "walk through",
]
STRUCTURAL_PATTERNS = [
    "what calls ", "who calls ", "what depends on", "callers of",
    "dependencies of", "what uses ", "which modules call",
    "show dependencies", "incoming", "outgoing",
    "cross language", "bridge", "interop",
]


def _classify_query(query: str) -> str:
    q = query.lower()
    # List must be first — "list all java files" would also match overview patterns
    if any(p in q for p in LIST_PATTERNS):
        return "list"
    if any(p in q for p in OVERVIEW_PATTERNS):
        return "overview"
    if any(p in q for p in SMELL_PATTERNS):
        return "smell"
    if any(p in q for p in FLOW_PATTERNS):
        return "flow"
    if any(p in q for p in STRUCTURAL_PATTERNS):
        return "structural"
    return "hybrid"


# ── Main Engine ───────────────────────────────────────────────────────────────

class QueryEngine:

    SYSTEM_PROMPT = (
        "You are an expert software architect analyzing a legacy codebase. "
        "Context below is from static analysis — treat it as ground truth. "
        "Do not invent module names or relationships. Be concise."
    )

    def __init__(
        self,
        graph:             GraphIndex,
        retriever:         HybridRetriever,
        assembler:         ContextAssembler,
        llm,
        llama_query_engine = None,
    ):
        self.graph       = graph
        self.retriever   = retriever
        self.assembler   = assembler
        self.llm         = llm
        self.llama_qe    = llama_query_engine
        self.sys_builder = SystemDocumentBuilder(graph)

        # Build compact module registry once at startup, reuse for every hybrid query
        self._module_registry: str = self._build_module_registry()

    def set_llama_query_engine(self, qe):
        self.llama_qe = qe

    # ── Public ────────────────────────────────────────────────────────────────

    def query(self, user_query: str) -> QueryResponse:
        qtype = _classify_query(user_query)
        print(f"  [query type: {qtype}]", flush=True)

        dispatch = {
            "list":       self._handle_list,
            "overview":   self._handle_overview,
            "smell":      self._handle_smell,
            "flow":       self._handle_flow,
            "structural": self._handle_structural,
            "hybrid":     self._handle_hybrid,
        }
        return dispatch[qtype](user_query)

    # ── LIST — no LLM, direct graph answer ───────────────────────────────────

    def _handle_list(self, query: str) -> QueryResponse:
        """
        Answers directly from the in-memory graph.
        No vector search, no LLM, no token budget concerns.
        Detects what the user wants to list and returns it formatted.
        """
        q = query.lower()
        modules = self.graph.ir.get_all_modules()

        # Determine filter
        if any(k in q for k in ("java", ".java")):
            lang_filter = "java"
        elif any(k in q for k in (" c ", "c file", ".c", "ansi c", " c language")):
            lang_filter = "c"
        else:
            lang_filter = None   # all languages

        # Determine what to show
        want_functions  = any(k in q for k in ("function", "method", "procedure"))
        want_structs    = any(k in q for k in ("struct", "class", "data structure"))
        want_entry      = any(k in q for k in ("entry", "main"))

        lines = []

        if want_functions:
            # List all procedures (functions/methods)
            procs = self.graph.ir.get_all_procedures()
            filtered = []
            for p in procs:
                parent = self.graph.ir.get_module_by_id(p["parent_module_id"])
                if parent and (lang_filter is None or parent.get("language") == lang_filter):
                    filtered.append((parent.get("name","?"), p["name"]))
            lang_label = lang_filter.upper() if lang_filter else "all"
            lines.append(f"Functions/methods in {lang_label} modules ({len(filtered)} total):\n")
            for mod_name, fn_name in sorted(filtered):
                lines.append(f"  {mod_name}.{fn_name}()")

        elif want_structs:
            structs = self.graph.ir.get_all_data_structures()
            filtered = []
            for s in structs:
                parent = self.graph.ir.get_module_by_id(s["parent_module_id"])
                if parent and (lang_filter is None or parent.get("language") == lang_filter):
                    filtered.append((parent.get("name","?"), s["name"], s.get("file_path","")))
            lang_label = lang_filter.upper() if lang_filter else "all"
            lines.append(f"Data structures in {lang_label} modules ({len(filtered)} total):\n")
            for mod_name, struct_name, fp in sorted(filtered):
                lines.append(f"  {struct_name}  (in {mod_name})")

        else:
            # Default: list modules / files
            filtered = [
                m for m in modules
                if lang_filter is None or m.get("language") == lang_filter
            ]

            if want_entry:
                entry_ids = set(self.graph.meta.get_entry_point_ids())
                filtered = [m for m in filtered if m["module_id"] in entry_ids]
                label = "entry point"
            else:
                label = lang_filter.upper() if lang_filter else "all"

            lines.append(f"{label} modules ({len(filtered)} total):\n")
            for m in sorted(filtered, key=lambda x: x.get("name", "")):
                ep_tag = " ★ entry" if m["module_id"] in set(
                    self.graph.meta.get_entry_point_ids()
                ) else ""
                lines.append(
                    f"  {m.get('name','?'):30s}  {m.get('file_path','?')}{ep_tag}"
                )

        answer = "\n".join(lines)

        # If zero results, explain why
        if len(filtered) == 0:
            lang_label = lang_filter.upper() if lang_filter else ""
            all_langs  = self.graph.meta.get_project_stats().get("languages", {})
            answer = (
                f"No {lang_label} modules found in the project.\n"
                f"Languages present: {list(all_langs.keys())}\n"
                f"Total modules: {len(modules)}"
            )

        return QueryResponse(
            query=query, answer=answer,
            query_type="list", context_chars=0,
        )

    # ── OVERVIEW ─────────────────────────────────────────────────────────────

    def _handle_overview(self, query: str) -> QueryResponse:
        context = self.sys_builder.build_project_overview()
        answer  = self._direct_llm(query, context)
        return QueryResponse(query=query, answer=answer,
                             query_type="overview", context_chars=len(context))

    # ── STRUCTURAL ───────────────────────────────────────────────────────────

    def _handle_structural(self, query: str) -> QueryResponse:
        target_ids = self._find_modules_in_query(query)
        if target_ids:
            context = self.assembler.assemble_for_structural_query(target_ids)
        else:
            retrieval = self.retriever.retrieve(query)
            context   = self.assembler.assemble(retrieval)

        context = _truncate(context, DIRECT_CONTEXT_CHAR_LIMIT)
        answer  = self._direct_llm(query, context)
        return QueryResponse(query=query, answer=answer,
                             query_type="structural", context_chars=len(context))

    # ── FLOW ─────────────────────────────────────────────────────────────────

    def _handle_flow(self, query: str) -> QueryResponse:
        entry_id = self._find_entry_point_in_query(query)
        if entry_id:
            context = self.sys_builder.build_entry_point_flow(entry_id, max_depth=2)
        else:
            retrieval = self.retriever.retrieve(query)
            context   = self.assembler.assemble(retrieval, include_system_docs=False)

        context = _truncate(context, DIRECT_CONTEXT_CHAR_LIMIT)
        answer  = self._direct_llm(query, context)
        return QueryResponse(query=query, answer=answer,
                             query_type="flow", context_chars=len(context))

    # ── SMELL ─────────────────────────────────────────────────────────────────

    def _handle_smell(self, query: str) -> QueryResponse:
        q     = query.lower()
        parts = []

        if "cycle" in q or "circular" in q:
            parts.append(self.sys_builder.build_project_overview())
            clusters = self.graph.meta.get_circular_dependency_clusters()
            if clusters:
                lines = ["Circular Dependency Clusters:"]
                for i, cl in enumerate(clusters, 1):
                    names = [self.graph.get_module_name(m) or m for m in cl]
                    lines.append(f"  {i}: {' → '.join(names)}")
                parts.append("\n".join(lines))

        if any(k in q for k in ("most", "outgoing", "incoming", "coupled")):
            parts.append(self.sys_builder.build_dependency_summary())

        if not parts:
            parts.append(self.sys_builder.build_project_overview())
            parts.append(self.sys_builder.build_dependency_summary())

        context = _truncate("\n\n".join(parts), DIRECT_CONTEXT_CHAR_LIMIT)
        answer  = self._direct_llm(query, context)
        return QueryResponse(query=query, answer=answer,
                             query_type="smell", context_chars=len(context))

    # ── HYBRID — LlamaIndex chunked + module registry header ──────────────────

    def _handle_hybrid(self, query: str) -> QueryResponse:
        """
        LlamaIndex RetrieverQueryEngine fetches top-3 × 512-token chunks.

        Before passing to LlamaIndex, the query is augmented with a compact
        module registry header — a list of all known module names and languages.
        This means the LLM always knows what exists before reading the chunks,
        so it can never say "there are no X modules" when there are.

        The registry is ~300 tokens; 3 chunks × 512 = 1536 tokens;
        total ≈ 1836 tokens — within 2048 limit.
        """
        if self.llama_qe is not None:
            print("  [using LlamaIndex chunked retrieval -> top-3 chunks x 512 tokens]",
                  flush=True)
            # Augment the query with the registry so the LLM is grounded
            augmented_query = (
                f"=== KNOWN MODULES IN THIS PROJECT ===\n"
                f"{self._module_registry}\n"
                f"=== END MODULE LIST ===\n\n"
                f"{query}"
            )
            try:
                response = self.llama_qe.query(augmented_query)
                answer   = str(response)
                return QueryResponse(query=query, answer=answer,
                                     query_type="hybrid",
                                     context_chars=len(self._module_registry))
            except Exception as e:
                print(f"  [LlamaIndex query failed: {e} — falling back to direct LLM]",
                      flush=True)

        # Fallback: graph-assembled context, hard-truncated
        retrieval = self.retriever.retrieve(query)
        context   = self.assembler.assemble(retrieval, include_system_docs=False)
        context   = _truncate(context, DIRECT_CONTEXT_CHAR_LIMIT)
        answer    = self._direct_llm(query, context)
        return QueryResponse(query=query, answer=answer,
                             query_type="hybrid", context_chars=len(context))

    # ── Direct LLM call ───────────────────────────────────────────────────────

    def _direct_llm(self, query: str, context: str) -> str:
        prompt = (
            f"{self.SYSTEM_PROMPT}\n\n"
            f"=== CONTEXT ===\n{context}\n\n"
            f"=== QUESTION ===\n{query}"
        )
        chars  = len(prompt)
        tokens = chars // 4
        print(f"  [direct LLM call: {chars} chars ≈ {tokens} tokens]", flush=True)

        if tokens > 1900:
            print(f"  ⚠ Prompt is {tokens} tokens — near GPU limit.", flush=True)

        try:
            return str(self.llm.complete(prompt))
        except Exception as e:
            err = str(e)
            if "CUDA error" in err or "cuda" in err.lower():
                return (
                    "⚠ GPU memory error.\n"
                    "Try asking about a specific module by name.\n"
                    f"Error: {err}"
                )
            raise

    # ── Module registry builder ───────────────────────────────────────────────

    def _build_module_registry(self) -> str:
        """
        Build a compact, static list of all known modules.
        Format: one line per module — "  ModuleName  (java)  path/to/file.java"
        Built once at startup, reused for every hybrid query.
        Capped at REGISTRY_CHAR_LIMIT to not eat into the 2048-token budget.
        """
        modules    = self.graph.ir.get_all_modules()
        entry_ids  = set(self.graph.meta.get_entry_point_ids())
        lines      = [f"Total modules: {len(modules)}\n"]

        for m in sorted(modules, key=lambda x: (x.get("language",""), x.get("name",""))):
            ep  = " [entry]" if m["module_id"] in entry_ids else ""
            row = f"  {m.get('name','?'):30s} ({m.get('language','?')})  {m.get('file_path','?')}{ep}"
            lines.append(row)

        registry = "\n".join(lines)

        if len(registry) > REGISTRY_CHAR_LIMIT:
            # Truncate but keep first line (total count)
            cutoff   = registry.rfind("\n", 0, REGISTRY_CHAR_LIMIT)
            kept     = registry[:cutoff].count("\n")   # number of modules shown
            registry = registry[:cutoff] + f"\n  ... and {len(modules) - kept} more modules"

        return registry

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _find_modules_in_query(self, query: str) -> list:
        q_lower = query.lower()
        return [
            m["module_id"]
            for m in self.graph.ir.get_all_modules()
            if (m.get("name") or "").lower() in q_lower
        ]

    def _find_entry_point_in_query(self, query: str) -> Optional[str]:
        q_lower = query.lower()
        for eid in self.graph.meta.get_entry_point_ids():
            name = (self.graph.get_module_name(eid) or "").lower()
            if name and name in q_lower:
                return eid
        return None


# ── Utility ───────────────────────────────────────────────────────────────────

def _truncate(text: str, limit: int) -> str:
    """Cut at last newline within limit and append a note."""
    if len(text) <= limit:
        return text
    cutoff  = text.rfind("\n", 0, limit)
    if cutoff == -1:
        cutoff = limit
    removed = len(text) - cutoff
    print(f"  [context truncated: {len(text)} -> {cutoff} chars, {removed} removed]",
          flush=True)
    return text[:cutoff] + f"\n\n[... {removed} chars truncated to fit GPU memory ...]"