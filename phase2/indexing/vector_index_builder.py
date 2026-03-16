"""
vector_index_builder.py — Ollama-only vector index (LLM + embeddings)
========================================================================

Architecture:
  - OllamaEmbedding  → nomic-embed-text (HTTP calls to Ollama, no Python model loading)
  - Ollama LLM       → qwen2.5-coder:3b (num_ctx=2048 — fits 4GB VRAM)
  - VectorStoreIndex → LlamaIndex native, persisted to disk

Why num_ctx=2048?
  A 3B model on 4GB VRAM can safely hold ~2048 tokens in its KV cache.
  Going above that causes CUDA error 500 (GPU OOM).
  LlamaIndex's chunked retrieval keeps prompts within this limit:
    - Each chunk = 512 tokens (configured in SentenceSplitter)
    - Top-k=3 chunks retrieved = 1536 tokens
    - System prompt + question ≈ 200 tokens
    - Total ≈ 1736 tokens → safely under 2048
"""

import os
import sys
import time
import threading
import itertools
from pathlib import Path
from typing import List, Optional

from llama_index.core import (
    VectorStoreIndex,
    StorageContext,
    load_index_from_storage,
    Settings,
    Document,
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.core.response_synthesizers import get_response_synthesizer
from llama_index.core.prompts import PromptTemplate
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama


# ── System prompt injected into every LlamaIndex query ────────────────────────
ARCH_SYSTEM_PROMPT = PromptTemplate(
    "You are an expert software architect analyzing a legacy codebase.\n"
    "The context below is extracted from static analysis — treat it as ground truth.\n"
    "Do not invent module names, dependencies, or relationships not present in the context.\n"
    "Be concise and specific about module names, languages (Java/COBOL), and relationships.\n"
    "---------------------\n"
    "{context_str}\n"
    "---------------------\n"
    "Question: {query_str}\n"
    "Answer: "
)


class VectorIndexBuilder:
    """
    Builds, persists, and serves a LlamaIndex VectorStoreIndex.

    One-time setup (run in terminal):
        ollama pull nomic-embed-text
        ollama pull qwen2.5-coder:3b

    Key design:
        - Chunks are 512 tokens with 64 token overlap (overlapping windows)
        - Only top-3 chunks are retrieved per query → stays within GPU memory
        - LlamaIndex synthesises the answer from those 3 chunks, not the whole index
    """

    CHUNK_SIZE        = 512    # tokens per chunk
    CHUNK_OVERLAP     = 64     # overlapping tokens between adjacent chunks
    DEFAULT_TOP_K     = 3      # chunks retrieved per query (fits 4GB VRAM)
    DEFAULT_EMBED     = "nomic-embed-text"

    def __init__(
        self,
        storage_dir:     str   = "phase2_storage",
        llm_model:       str   = "qwen2.5-coder:3b",
        embed_model:     str   = DEFAULT_EMBED,
        ollama_base_url: str   = "http://localhost:11434",
        request_timeout: float = 120.0,
    ):
        self.storage_dir     = Path(storage_dir)
        self.llm_model       = llm_model
        self.embed_model     = embed_model
        self.ollama_base_url = ollama_base_url
        self.request_timeout = request_timeout

        self._verify_ollama()
        self._setup_llm()
        self._setup_embeddings()

        # Overlapping chunks — this is the key to good RAG with limited context
        Settings.node_parser = SentenceSplitter(
            chunk_size    = self.CHUNK_SIZE,
            chunk_overlap = self.CHUNK_OVERLAP,
        )

        self._index: Optional[VectorStoreIndex] = None
        print(f"[VectorIndexBuilder] Ready — LLM: {llm_model} | Embed: {embed_model}")
        print(f"  Chunk size: {self.CHUNK_SIZE} tokens | Overlap: {self.CHUNK_OVERLAP} tokens")

    # ─── Setup ────────────────────────────────────────────────────────────────

    def _verify_ollama(self):
        import urllib.request, urllib.error
        print(f"[VectorIndexBuilder] Checking Ollama at {self.ollama_base_url} ...")
        sys.stdout.flush()
        try:
            urllib.request.urlopen(f"{self.ollama_base_url}/api/tags", timeout=5).read()
            print("   Ollama is running ✓")
        except urllib.error.URLError:
            print(f"\n❌ Cannot reach Ollama at {self.ollama_base_url}")
            print("   Start it with:   ollama serve")
            sys.exit(1)

    def _setup_llm(self):
        print(f"[VectorIndexBuilder] Setting up LLM: {self.llm_model}")
        sys.stdout.flush()
        Settings.llm = Ollama(
            model            = self.llm_model,
            base_url         = self.ollama_base_url,
            request_timeout  = self.request_timeout,
            temperature      = 0.0,
            # 2048 tokens: safe limit for 3B model on 4GB VRAM.
            # With top-k=3 chunks of 512 tokens each, total prompt stays ~1700 tokens.
            context_window   = 2048,
            # Tells Ollama's llama.cpp backend to allocate exactly 2048 KV cache slots.
            # Without this, Ollama defaults to 4096 and immediately OOMs on 4GB VRAM.
            additional_kwargs={"options": {"num_ctx": 2048}},
        )
        print(f"   LLM ready ✓  (num_ctx=2048 — safe for 4GB VRAM)")

    def _setup_embeddings(self):
        """OllamaEmbedding is a pure HTTP client — no Python model loading, no deadlocks."""
        print(f"[VectorIndexBuilder] Setting up embeddings: {self.embed_model}")
        sys.stdout.flush()
        Settings.embed_model = OllamaEmbedding(
            model_name              = self.embed_model,
            base_url                = self.ollama_base_url,
            ollama_additional_kwargs={"num_ctx": 512},
        )
        # Warm-up: one real embedding call to catch "model not pulled" immediately
        print("   Sending warm-up embedding to verify model is pulled ...")
        sys.stdout.flush()
        try:
            result = Settings.embed_model.get_text_embedding("test")
            print(f"   Embeddings ready ✓  (dim={len(result)})")
        except Exception as e:
            err = str(e)
            print(f"\n❌ Embedding warm-up failed: {err}")
            if "not found" in err.lower() or "pull" in err.lower():
                print(f"\n   Run:  ollama pull {self.embed_model}\n")
            sys.exit(1)

    # ─── Public API ───────────────────────────────────────────────────────────

    @property
    def index(self) -> Optional[VectorStoreIndex]:
        return self._index

    def is_persisted(self) -> bool:
        return (self.storage_dir / "docstore.json").exists()

    def build_or_load(self, documents: Optional[List[Document]] = None) -> VectorStoreIndex:
        """Load from disk if available, otherwise embed and persist."""
        if self.is_persisted():
            print(f"[VectorIndexBuilder] Loading existing index from {self.storage_dir}/")
            self._index = self._load()
        else:
            if not documents:
                raise ValueError("No documents provided and no persisted index found.")
            self._index = self._build_with_progress(documents)
            self._persist()
        return self._index

    def rebuild(self, documents: List[Document]) -> VectorStoreIndex:
        """Force full rebuild."""
        self._index = self._build_with_progress(documents)
        self._persist()
        return self._index

    def get_retriever(self, similarity_top_k: int = DEFAULT_TOP_K):
        """Raw LlamaIndex retriever — used by the hybrid retriever for graph expansion."""
        if not self._index:
            raise RuntimeError("Call build_or_load() first.")
        return self._index.as_retriever(similarity_top_k=similarity_top_k)

    def get_llama_query_engine(self, similarity_top_k: int = DEFAULT_TOP_K):
        """
        Returns a LlamaIndex RetrieverQueryEngine.

        This is the correct way to use LlamaIndex for RAG:
          1. Retrieve top-k chunks (not whole documents)
          2. Synthesize answer from those chunks using the LLM
          3. Total tokens sent to LLM = chunks + system prompt + question ≈ 1700

        Used for hybrid/overview queries where semantic retrieval drives the answer.
        """
        if not self._index:
            raise RuntimeError("Call build_or_load() first.")

        retriever = VectorIndexRetriever(
            index              = self._index,
            similarity_top_k   = similarity_top_k,
        )
        synthesizer = get_response_synthesizer(
            response_mode    = "compact",   # compact: fits multiple chunks into one LLM call
            text_qa_template = ARCH_SYSTEM_PROMPT,
            verbose          = False,
        )
        return RetrieverQueryEngine(
            retriever           = retriever,
            response_synthesizer = synthesizer,
        )

    # ─── Internal ─────────────────────────────────────────────────────────────

    def _build_with_progress(self, documents: List[Document]) -> VectorStoreIndex:
        n = len(documents)
        print(f"[VectorIndexBuilder] Embedding {n} documents via Ollama ...")
        print(f"  Chunk size: {self.CHUNK_SIZE} tokens, overlap: {self.CHUNK_OVERLAP} tokens")
        print(f"  Each document is split into overlapping chunks, each chunk embedded separately.")
        print(f"  This takes 2-8 minutes on CPU depending on document count.\n")
        sys.stdout.flush()

        done   = {"v": False}
        err    = {"v": None}
        result = {"v": None}

        def _work():
            try:
                result["v"] = VectorStoreIndex.from_documents(
                    documents, show_progress=True
                )
            except Exception as exc:
                err["v"] = exc
            finally:
                done["v"] = True

        worker  = threading.Thread(target=_work, daemon=True)
        spinner = itertools.cycle(["⠋","⠙","⠹","⠸","⠼","⠴","⠦","⠧","⠇","⠏"])
        worker.start()

        start = time.time()
        while not done["v"]:
            elapsed = time.time() - start
            print(f"\r  {next(spinner)}  {elapsed:.0f}s elapsed ...", end="", flush=True)
            time.sleep(0.3)

        worker.join()
        elapsed = time.time() - start
        print(f"\r  ✓  Indexed {n} documents in {elapsed:.1f}s" + " " * 20)

        if err["v"]:
            print(f"\n❌ Indexing failed: {err['v']}")
            sys.exit(1)

        return result["v"]

    def _persist(self):
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self._index.storage_context.persist(persist_dir=str(self.storage_dir))
        print(f"[VectorIndexBuilder] Index saved to {self.storage_dir}/")

    def _load(self) -> VectorStoreIndex:
        return load_index_from_storage(
            StorageContext.from_defaults(persist_dir=str(self.storage_dir))
        )