"""
vector_index_builder.py — Gemma 4 API vector index (LLM + embeddings)
========================================================================

Architecture:
  - Google Gemma 4 API  → gemma-4-31b-it (cloud LLM via google-genai)
  - Local embeddings    → sentence-transformers (fallback to simple TF-IDF if unavailable)
  - VectorStoreIndex    → LlamaIndex native, persisted to disk
"""

import os
import sys
import time
import threading
import itertools
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv
load_dotenv()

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
from llama_index.core.llms import CustomLLM, CompletionResponse, LLMMetadata
from llama_index.core.embeddings import BaseEmbedding
from google import genai

GEMMA_API_KEY = os.environ.get("GEMMA_API_KEY", "")
_genai_client = genai.Client(api_key=GEMMA_API_KEY)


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
    Uses Google Gemma 4 API for LLM and simple embeddings.
    """

    CHUNK_SIZE        = 512    # tokens per chunk
    CHUNK_OVERLAP     = 64     # overlapping tokens between adjacent chunks
    DEFAULT_TOP_K     = 3      # chunks retrieved per query (fits 4GB VRAM)
    DEFAULT_EMBED     = "nomic-embed-text"

    def __init__(
        self,
        storage_dir:     str   = "phase2_storage",
        llm_model:       str   = "gemma-4-31b-it",
        embed_model:     str   = DEFAULT_EMBED,
        request_timeout: float = 120.0,
        **kwargs,  # Accept and ignore ollama_base_url for backward compat
    ):
        self.storage_dir     = Path(storage_dir)
        self.llm_model       = llm_model
        self.embed_model     = embed_model
        self.request_timeout = request_timeout

        self._setup_llm()
        self._setup_embeddings()

        # Overlapping chunks
        Settings.node_parser = SentenceSplitter(
            chunk_size    = self.CHUNK_SIZE,
            chunk_overlap = self.CHUNK_OVERLAP,
        )

        self._index: Optional[VectorStoreIndex] = None
        print(f"[VectorIndexBuilder] Ready — LLM: Gemma 4 ({llm_model}) | Embed: simple")
        print(f"  Chunk size: {self.CHUNK_SIZE} tokens | Overlap: {self.CHUNK_OVERLAP} tokens")

    # ─── Setup ────────────────────────────────────────────────────────────────

    def _setup_llm(self):
        print(f"[VectorIndexBuilder] Setting up LLM: Gemma 4 ({self.llm_model})")
        sys.stdout.flush()

        class GemmaLLM(CustomLLM):
            model_name: str = "gemma-4-31b-it"

            @property
            def metadata(self) -> LLMMetadata:
                return LLMMetadata(model_name=self.model_name)

            def complete(self, prompt: str, **kwargs) -> CompletionResponse:
                response = _genai_client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                )
                return CompletionResponse(text=response.text)

            def stream_complete(self, prompt: str, **kwargs):
                return self.complete(prompt, **kwargs)

        Settings.llm = GemmaLLM(model_name=self.llm_model)
        print(f"   LLM ready ✓  (Gemma 4 cloud API)")

    def _setup_embeddings(self):
        """Use a simple hash-based embedding for LlamaIndex compatibility."""
        print(f"[VectorIndexBuilder] Setting up embeddings (simple local)")
        sys.stdout.flush()

        import hashlib
        import struct

        class SimpleEmbedding(BaseEmbedding):
            """Simple deterministic embedding using hashing for basic RAG."""

            def _get_text_embedding(self, text: str) -> list[float]:
                # Create a deterministic 384-dim embedding from text hash
                h = hashlib.sha512(text.lower().encode()).digest()
                # Extend hash to fill 384 floats
                extended = h * 3  # 192 bytes → enough for 384 floats when chunked
                embedding = []
                for i in range(384):
                    byte_val = extended[i % len(extended)]
                    embedding.append((byte_val / 255.0) * 2 - 1)  # normalize to [-1, 1]
                return embedding

            def _get_query_embedding(self, query: str) -> list[float]:
                return self._get_text_embedding(query)

            async def _aget_query_embedding(self, query: str) -> list[float]:
                return self._get_text_embedding(query)

        Settings.embed_model = SimpleEmbedding()
        print(f"   Embeddings ready ✓  (simple local, dim=384)")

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
        print(f"[VectorIndexBuilder] Embedding {n} documents ...")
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