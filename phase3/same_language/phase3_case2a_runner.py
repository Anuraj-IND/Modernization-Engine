"""
phase3_case2a_runner.py
Java → Java 21/25 LLM pipeline.

Processing logic:
  - DAG nodes ARE the relative file paths (strings) from ir_registry.json.
    No separate IR registry lookup needed — the path is the node ID.
  - Files processed in topological order (leaves/dependencies first).
  - Before processing a file: check all direct dependencies.
      * Any dep needs_revision or blocked → mark BLOCKED, skip.
      * Any dep not yet DONE            → warn and skip (topo order issue).
  - Only when ALL deps are DONE does a file get sent to the LLM.
  - On success: store semantic stub in knowledge base, mark DONE.
  - On failure: mark needs_revision (dependents auto-blocked next pass).

Chunking (oversized files):
  - If assemble_prompt raises ValueError (file > FILE_RESERVE), the runner
    calls chunk_java_file() to split at method boundaries.
  - Each chunk is transformed separately (one LLM call each).
  - Chunks are merged with merge_java_chunks() and syntax-validated.
  - If merge fails validation, the file is marked needs_revision as before.
"""

from pathlib import Path

from phase3.same_language.dag.dag_builder import load_dag, get_processing_order, get_direct_dependencies
from phase3.same_language.dag.status_tracker import StatusTracker, Status
from phase3.same_language.dag.knowledge_base import KnowledgeBase
from phase3.same_language.llm.prompt_assembler import (
    assemble_prompt,
    chunk_java_file,
    merge_java_chunks,
    FILE_RESERVE,
)
from phase3.same_language.llm.llm_transformer import (
    LLMTransformer,
    extract_license_header,
    validate_java_syntax,
)


def mirror_output_path(source_path: Path, source_root: Path, output_root: Path) -> Path:
    return output_root / source_path.relative_to(source_root)


def run_case2a(
    source_root:    Path,
    output_root:    Path,
    phase1_output:  Path,
    target_version: int,
    ollama_model:   str  = "qwen3:4b",
    retry_failed:   bool = False,
):
    print(f"[Phase 3 Case 2a] Java → Java {target_version} LLM pipeline starting...")
    print(f"  Source root   : {source_root}")
    print(f"  Output root   : {output_root}")
    print(f"  Target version: Java {target_version}")
    print(f"  Ollama model  : {ollama_model}")

    status_file = output_root / "_status.json"
    kb_file     = output_root / "_knowledge_base.json"

    output_root.mkdir(parents=True, exist_ok=True)

    G                = load_dag(phase1_output)
    processing_order = get_processing_order(G)

    tracker     = StatusTracker(status_file)
    tracker.initialize(processing_order)

    if retry_failed:
        tracker.reset_failed_to_pending()

    kb          = KnowledgeBase(kb_file)
    transformer = LLMTransformer(model=ollama_model)

    java_nodes = [n for n in processing_order if n.endswith(".java")]

    print(f"  Total Java files to process: {len(java_nodes)}\n")

    for node_id in java_nodes:
        current_status = tracker.get_status(node_id)

        if current_status == Status.DONE:
            print(f"  [SKIP]    {node_id} — already done")
            continue

        if current_status in (Status.NEEDS_REVISION, Status.BLOCKED):
            print(f"  [SKIP]    {node_id} — {current_status.value}")
            continue

        # ── Dependency gate ───────────────────────────────────────────────────
        dep_ids      = get_direct_dependencies(G, node_id)
        failed_deps  = [d for d in dep_ids if tracker.is_failed(d)]
        pending_deps = [
            d for d in dep_ids
            if tracker.get_status(d) != Status.DONE and not tracker.is_failed(d)
        ]

        if failed_deps:
            reason = f"Blocked — failed dependencies: {failed_deps}"
            print(f"  [BLOCKED] {node_id} — {reason}")
            tracker.set_status(node_id, Status.BLOCKED, error=reason)
            continue

        if pending_deps:
            print(f"  [WARN]    {node_id} — deps not ready (topo order issue): {pending_deps}")
            continue

        # ── Resolve source path ───────────────────────────────────────────────
        source_path = source_root / node_id
        if not source_path.exists():
            msg = f"Source file not found: {source_path}"
            print(f"  [FAIL]    {node_id} — {msg}")
            tracker.set_status(node_id, Status.NEEDS_REVISION, error=msg)
            continue

        print(f"  [PROCESS] {node_id}")
        tracker.set_status(node_id, Status.IN_PROGRESS)

        try:
            current_source = source_path.read_text(encoding="utf-8")
        except Exception as e:
            tracker.set_status(node_id, Status.NEEDS_REVISION, error=f"Read error: {e}")
            continue

        license_header, source_for_prompt = extract_license_header(current_source)

        dep_stubs = kb.get_many(dep_ids)

        # ── Assemble prompt — falls back to chunking if file too large ────────
        try:
            prompt = assemble_prompt(source_path, source_for_prompt, dep_stubs, target_version)
            transformed = _transform_single(transformer, prompt, node_id)

        except ValueError as ve:
            # File exceeds FILE_RESERVE — attempt class/method boundary chunking
            print(f"    [WARN]  {ve}")
            print(f"    [INFO]  Attempting chunked processing for {node_id}...")
            transformed = _transform_chunked(
                node_id, source_path, source_for_prompt, dep_stubs,
                target_version, transformer,
            )
            if transformed is None:
                # _transform_chunked already printed the reason
                tracker.set_status(
                    node_id, Status.NEEDS_REVISION,
                    error="Chunked transform failed — see console output",
                )
                continue

        if transformed is None:
            # _transform_single returned None (LLM/validation error)
            tracker.set_status(
                node_id, Status.NEEDS_REVISION,
                error="LLM transform failed — see console output",
            )
            continue

        # ── Re-attach license header ──────────────────────────────────────────
        if license_header:
            transformed = license_header + "\n" + transformed

        # ── Write output ──────────────────────────────────────────────────────
        out_path = mirror_output_path(source_path, source_root, output_root)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(transformed, encoding="utf-8")

        kb.store(node_id, transformed)
        tracker.set_status(node_id, Status.DONE)
        print(f"    [DONE]  → {out_path}")

    _print_summary(tracker)


# ── Transform helpers ─────────────────────────────────────────────────────────

def _transform_single(
    transformer: LLMTransformer,
    prompt: str,
    node_id: str,
) -> str | None:
    """
    Run a single (non-chunked) prompt through the LLM transformer.
    Returns the transformed source on success, None on failure.
    """
    transformed, error = transformer.transform(prompt, node_id)
    if transformed is None:
        print(f"    [FAIL]  {node_id}: {error}")
    return transformed


def _transform_chunked(
    node_id: str,
    source_path: Path,
    source_for_prompt: str,
    dep_stubs: str,
    target_version: int,
    transformer: LLMTransformer,
) -> str | None:
    """
    Split source_for_prompt into method-boundary chunks, transform each chunk
    separately, then merge and validate.

    Returns the merged Java source on success, None on failure.
    """
    chunks = chunk_java_file(source_for_prompt, FILE_RESERVE)

    if len(chunks) <= 1:
        print(f"    [FAIL]  {node_id}: file too large to chunk (possibly a single giant method)")
        return None

    print(f"    [INFO]  Split into {len(chunks)} chunks.")

    chunk_outputs: list[str] = []

    for i, chunk in enumerate(chunks, start=1):
        chunk_label = f"{node_id}[chunk {i}/{len(chunks)}]"
        print(f"    [CHUNK] Transforming {chunk_label} ({len(chunk)} chars)...")

        try:
            chunk_prompt = assemble_prompt(source_path, chunk, dep_stubs, target_version)
        except ValueError as e:
            # A single chunk still too large — give up
            print(f"    [FAIL]  {chunk_label}: chunk still exceeds budget: {e}")
            return None

        chunk_out, chunk_err = transformer.transform(chunk_prompt, chunk_label)

        if chunk_out is None:
            print(f"    [FAIL]  {chunk_label}: {chunk_err}")
            return None

        chunk_outputs.append(chunk_out)
        print(f"    [OK]    {chunk_label} transformed.")

    # ── Merge ─────────────────────────────────────────────────────────────────
    print(f"    [INFO]  Merging {len(chunk_outputs)} chunk outputs...")
    try:
        merged = merge_java_chunks(chunk_outputs)
    except Exception as e:
        print(f"    [FAIL]  {node_id}: merge error: {e}")
        return None

    # ── Validate merged result ────────────────────────────────────────────────
    is_valid, err_msg = validate_java_syntax(merged)
    if not is_valid:
        print(f"    [FAIL]  {node_id}: merged output failed syntax validation: {err_msg}")
        return None

    print(f"    [INFO]  Merge succeeded and passed syntax validation.")
    return merged


def _print_summary(tracker: StatusTracker):
    summary = tracker.summary()
    print("\n[Phase 3 Case 2a] Complete.")
    for state, count in summary.items():
        if count > 0:
            print(f"  {state:20s}: {count}")

    for label, getter in [
        ("needs_revision", tracker.get_needs_revision),
        ("blocked",        tracker.get_blocked),
    ]:
        items = getter()
        if items:
            print(f"\n[{label.upper()}] {len(items)} file(s):")
            for nid in items:
                err = tracker.get_error(nid)
                print(f"  {nid}")
                if err:
                    print(f"    reason: {err}")