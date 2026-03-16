"""
run_phase2.py — Phase 2 entry point
=====================================

Loads Phase 1 output and runs the Architectural RAG Engine.
Fully offline — uses Ollama for the LLM and HuggingFace for embeddings.

Prerequisites
-------------
  1. Run Phase 1 first:
       python run_phase1.py --repo /path/to/your/codebase

  2. Ollama must be running:
       ollama serve

  3. Your models must be pulled:
       ollama pull qwen2.5-coder:3b        (LLM, fast, ~2 GB RAM)
       ollama pull qwen3:4b         (LLM, smarter, ~3.5 GB RAM)
       ollama pull nomic-embed-text (embeddings, required, ~274 MB)

Usage
-----
  # Use defaults (reads from phase1_output/, stores index in phase2_storage/):
  python run_phase2.py

  # Point at a specific Phase 1 output:
  python run_phase2.py --input bank_output

  # Full control:
  python run_phase2.py --input bank_output --storage bank_index --model qwen3:4b

  # Force re-embed everything (needed if you re-ran Phase 1 on the same codebase):
  python run_phase2.py --rebuild
"""

import argparse

from phase2.phase2_runner import Phase2Runner


def main():
    parser = argparse.ArgumentParser(
        description="Phase 2 — Architectural RAG Engine (offline)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example queries once running:
  What calls PROCTRAN?
  Explain the architecture from the main entry point
  Are there circular dependencies?
  How does Java communicate with COBOL?
  Which module has the most outgoing dependencies?
        """,
    )

    parser.add_argument(
        "--input",
        default="phase1_output",
        help="Directory containing Phase 1 JSON output (default: phase1_output)",
    )
    parser.add_argument(
        "--storage",
        default="phase2_storage",
        help="Directory to persist the vector index (default: phase2_storage)",
    )
    parser.add_argument(
        "--model",
        default="qwen3:4b",
        choices=["qwen2.5-coder:3b", "qwen3:4b"],
        help="Ollama model to use (default: qwen2.5:3b)",
    )
    parser.add_argument(
        "--embed-model",
        default="nomic-embed-text",
        help="Ollama embedding model (default: nomic-embed-text). Pull with: ollama pull nomic-embed-text",
    )
    parser.add_argument(
        "--ollama-url",
        default="http://localhost:11434",
        help="Ollama server URL (default: http://localhost:11434)",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Force rebuild of the vector index even if one already exists",
    )
    parser.add_argument(
        "--depth",
        type=int,
        default=1,
        help="Graph expansion depth during retrieval (default: 1)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=8,
        help="Number of semantic hits before graph expansion (default: 8)",
    )

    args = parser.parse_args()

    runner = Phase2Runner(
        phase1_output_dir = args.input,
        storage_dir       = args.storage,
        llm_model         = args.model,
        embed_model       = args.embed_model,
        ollama_base_url   = args.ollama_url,
        force_rebuild     = args.rebuild,
        expansion_depth   = args.depth,
        top_k             = args.top_k,
    )

    engine = runner.run()
    runner.print_stats()

    print("Enter your architectural questions. Type 'exit' to quit.\n")

    while True:
        try:
            user_input = input("Query> ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
            break

        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit", "q"):
            break

        response = engine.query(user_input)
        print(f"\n[{response.query_type.upper()}]\n{response.answer}\n")


if __name__ == "__main__":
    main()
