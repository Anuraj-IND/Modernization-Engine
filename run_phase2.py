"""
run_phase2.py — Phase 2 entry point
=====================================

Loads Phase 1 output and runs the Architectural RAG Engine.
Uses Google Gemma 4 API for the LLM.

Prerequisites
-------------
  1. Run Phase 1 first:
       python run_phase1.py --repo /path/to/your/codebase

  2. Install google-genai:
       pip install google-genai

Usage
-----
  # Use defaults (reads from phase1_output/, stores index in phase2_storage/):
  python run_phase2.py

  # Point at a specific Phase 1 output:
  python run_phase2.py --input bank_output

  # Full control:
  python run_phase2.py --input bank_output --storage bank_index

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
        default="gemma-4-31b-it",
        help="LLM model to use (default: gemma-4-31b-it)",
    )
    parser.add_argument(
        "--embed-model",
        default="nomic-embed-text",
        help="Embedding model name (default: nomic-embed-text)",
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
