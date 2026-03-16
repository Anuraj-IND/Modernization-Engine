"""
phase2_runner.py — Phase 2 bootstrap (fully offline, Ollama only)
===========================================================================

Steps executed:
  2.1  Load Phase 1 artifacts
  2.2  Build graph core (deterministic)
  2.3  Build module documents
  2.4  Build system documents
  2.5  Convert to LlamaIndex Documents
  2.6  Build / load vector index   (Ollama embed + Ollama LLM, chunked)
  2.7  Build hybrid retriever + context assembler
  2.8  Build query engine
"""

from pathlib import Path
from typing import Optional

from llama_index.core import Settings

from phase2.loaders.ir_loader import IRLoader
from phase2.loaders.dependency_loader import DependencyLoader
from phase2.loaders.metadata_loader import MetadataLoader
from phase2.graph.graph_index import GraphIndex
from phase2.indexing.llama_document_converter import LlamaDocumentConverter
from phase2.indexing.vector_index_builder import VectorIndexBuilder
from phase2.retrieval.hybrid_retriever import HybridRetriever
from phase2.retrieval.context_assembler import ContextAssembler
from phase2.query.query_engine import QueryEngine


class Phase2Runner:
    """
    Single facade that initialises all Phase 2 components.
    Call run() to get a ready QueryEngine.
    """

    def __init__(
        self,
        phase1_output_dir: str  = "phase1_output",
        storage_dir:       str  = "phase2_storage",
        llm_model:         str  = "qwen3:4b",      # "qwen2.5-coder:3b" is smaller and faster, but less capable
        embed_model:       str  = "nomic-embed-text",
        ollama_base_url:   str  = "http://localhost:11434",
        request_timeout:   float = 120.0,
        force_rebuild:     bool  = False,
        expansion_depth:   int   = 1,
        top_k:             int   = 3,   # 3 chunks × 512 tokens = 1536 tokens → fits 4GB VRAM
    ):
        self.phase1_dir      = Path(phase1_output_dir)
        self.storage_dir     = storage_dir
        self.llm_model       = llm_model
        self.embed_model     = embed_model
        self.ollama_base_url = ollama_base_url
        self.request_timeout = request_timeout
        self.force_rebuild   = force_rebuild
        self.expansion_depth = expansion_depth
        self.top_k           = top_k

        self.graph:        Optional[GraphIndex]  = None
        self.query_engine: Optional[QueryEngine] = None

    # --------------------------------------------------
    # Main entry
    # --------------------------------------------------

    def run(self) -> QueryEngine:
        print("\n" + "=" * 60)
        print("  PHASE 2 — ARCHITECTURAL RAG ENGINE  (offline)")
        print(f"  LLM: Ollama/{self.llm_model}")
        print(f"  Embed: {self.embed_model}")
        print("=" * 60)

        # STEP 2.1 — Load artifacts
        print("\n[Step 2.1] Loading Phase 1 artifacts ...")
        ir   = IRLoader(str(self.phase1_dir / "ir_registry.json"))
        deps = DependencyLoader(str(self.phase1_dir / "dependency_graph.json"))
        meta = MetadataLoader(str(self.phase1_dir / "project_metadata.json"))

        ir_stats = ir.stats()
        print(f"  Modules:       {ir_stats['total_modules']}")
        print(f"  Procedures:    {ir_stats['total_procedures']}")
        print(f"  Data structs:  {ir_stats['total_data_structures']}")
        print(f"  Dependencies:  {deps.stats()['total_edges']}")
        print(f"  Entry points:  {len(meta.get_entry_point_ids())}")
        print(f"  Cycles:        {len(meta.get_circular_dependency_clusters())}")
        print(f"  Cross-lang:    {len(meta.get_cross_language_edges())}")

        # STEP 2.2 — Build graph core
        print("\n[Step 2.2] Building graph core ...")
        self.graph = GraphIndex(ir, deps, meta)
        print("  Graph index ready.")

        # STEP 2.3–2.5 — Build documents
        print("\n[Step 2.3–2.5] Building and converting documents ...")
        converter = LlamaDocumentConverter(self.graph)
        all_docs  = converter.convert_all()

        # STEP 2.6 — Vector index (offline)
        print(f"\n[Step 2.6] Vector index  →  {self.storage_dir}/")
        index_builder = VectorIndexBuilder(
            storage_dir     = self.storage_dir,
            llm_model       = self.llm_model,
            embed_model     = self.embed_model,
            ollama_base_url = self.ollama_base_url,
            request_timeout = self.request_timeout,
        )
        if self.force_rebuild:
            index = index_builder.rebuild(all_docs)
        else:
            index = index_builder.build_or_load(all_docs)

        # STEP 2.7 — Retriever + assembler
        print("\n[Step 2.7] Building hybrid retriever ...")
        llama_retriever = index_builder.get_retriever(similarity_top_k=3)
        retriever = HybridRetriever(
            graph           = self.graph,
            retriever       = llama_retriever,
            expansion_depth = self.expansion_depth,
            top_k           = self.top_k,
        )
        assembler = ContextAssembler(self.graph)

        # STEP 2.8 — Query engine
        print("\n[Step 2.8] Building query engine ...")
        # get_llama_query_engine uses LlamaIndex native chunked retrieval:
        # top-3 chunks × 512 tokens = 1536 tokens total → safely within 2048 ctx
        llama_qe = index_builder.get_llama_query_engine(similarity_top_k=3)

        self.query_engine = QueryEngine(
            graph              = self.graph,
            retriever          = retriever,
            assembler          = assembler,
            llm                = Settings.llm,
            llama_query_engine = llama_qe,
        )

        print("\n✅ Phase 2 ready.")
        print("=" * 60 + "\n")
        return self.query_engine

    # --------------------------------------------------
    # Convenience
    # --------------------------------------------------

    def print_stats(self):
        if not self.graph:
            print("Not initialised. Call run() first.")
            return
        print("\n=== PHASE 2 STATS ===")
        print(self.graph.ir.stats())
        print(self.graph.meta.get_project_stats())
        print(f"Cross-language edges : {len(self.graph.meta.get_cross_language_edges())}")
        print(f"Cycle clusters       : {len(self.graph.meta.get_circular_dependency_clusters())}")
        print("=" * 40)