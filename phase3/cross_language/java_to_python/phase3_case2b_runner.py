
"""
phase3_case2b_runner.py — skeleton-first Java → Python pipeline
"""

from pathlib import Path
from typing import Optional

from phase3.same_language.dag.dag_builder import load_dag, get_processing_order, get_direct_dependencies
from phase3.same_language.dag.status_tracker import StatusTracker, Status
from phase3.cross_language.java_to_python.llm.knowledge_base import KnowledgeBase
from phase3.cross_language.java_to_python.llm.prompt_assembler import (
    assemble_prompt, chunk_java_file_by_count, merge_python_chunks,
)
from phase3.cross_language.java_to_python.llm.llm_transformer import (
    LLMTransformer, build_python_skeleton, validate_python_syntax,
)
from phase3.cross_language.java_to_python.llm.java_to_python_rules import get_rules


def mirror_output_path(source_path: Path, source_root: Path, output_root: Path) -> Path:
    return output_root / source_path.relative_to(source_root).with_suffix(".py")


def _try_load_phase2_context(phase1_output: Path) -> Optional[object]:
    try:
        from phase2_context_provider import Phase2ContextProvider
        return Phase2ContextProvider(phase1_output)
    except Exception as e:
        print(f"  [WARN] Phase 2 context unavailable: {e}")
        return None


def _try_load_ir(phase1_output: Path) -> Optional[object]:
    try:
        from phase2.loaders.ir_loader import IRLoader
        return IRLoader(str(phase1_output / "ir_registry.json"))
    except Exception as e:
        print(f"  [WARN] IR loader unavailable: {e}")
        return None


def _build_skeleton_for_node(ir_loader, node_id: str, dep_ids: list[str]) -> Optional[str]:
    if not ir_loader:
        return None
    module = None
    for m in ir_loader.get_all_modules():
        if m.get("file_path", "").replace("\\", "/") == node_id.replace("\\", "/"):
            module = m
            break
    if not module:
        return None

    mid          = module["module_id"]
    class_name   = module["name"]
    procedures   = ir_loader.get_procedures_for_module(mid)
    data_structs = ir_loader.get_data_structures_for_module(mid)
    dep_imports  = [f"from .{Path(d).stem} import {Path(d).stem}" for d in dep_ids]

    skeleton = build_python_skeleton(class_name, procedures, data_structs, dep_imports)
    is_valid, _ = validate_python_syntax(skeleton)
    if not is_valid:
        print(f"  [WARN] Skeleton invalid for {node_id} — falling back.")
        return None
    return skeleton


def run_case2b(
    source_root:   Path,
    output_root:   Path,
    phase1_output: Path,
    ollama_model:  str  = "qwen2.5-coder:3b",
    retry_failed:  bool = False,
):
    print(f"[Phase 3 Case 2b] Java → Python skeleton-first pipeline...")
    print(f"  Source: {source_root}  Output: {output_root}  Model: {ollama_model}")

    status_file = output_root / "_status_j2py.json"
    kb_file     = output_root / "_knowledge_base_j2py.json"
    output_root.mkdir(parents=True, exist_ok=True)

    G                = load_dag(phase1_output)
    processing_order = get_processing_order(G)
    tracker          = StatusTracker(status_file)
    tracker.initialize(processing_order)
    if retry_failed:
        tracker.reset_failed_to_pending()

    kb          = KnowledgeBase(kb_file)
    transformer = LLMTransformer(model=ollama_model)
    rules       = get_rules()

    print(f"\n[Setup] Loading Phase 1/2 components...")
    ctx_provider = _try_load_phase2_context(phase1_output)
    ir_loader    = _try_load_ir(phase1_output)
    print(f"  Semantic context : {'✅' if ctx_provider else '⚠️ off'}")
    print(f"  Skeleton mode    : {'✅' if ir_loader else '⚠️ off (full-file fallback)'}\n")

    java_nodes = [n for n in processing_order if n.endswith(".java")]
    print(f"  Files to translate: {len(java_nodes)}\n")

    translated_paths: list[Path] = []

    for node_id in java_nodes:
        status = tracker.get_status(node_id)

        if status == Status.DONE:
            print(f"  [SKIP]    {node_id}")
            translated_paths.append(source_root / node_id)
            continue
        if status in (Status.NEEDS_REVISION, Status.BLOCKED):
            print(f"  [SKIP]    {node_id} — {status.value}")
            continue

        dep_ids     = get_direct_dependencies(G, node_id)
        failed_deps = [d for d in dep_ids if tracker.is_failed(d)]
        pending_deps = [d for d in dep_ids
                        if tracker.get_status(d) != Status.DONE and not tracker.is_failed(d)]

        if failed_deps:
            reason = f"Blocked — failed deps: {failed_deps}"
            print(f"  [BLOCKED] {node_id}")
            tracker.set_status(node_id, Status.BLOCKED, error=reason)
            continue
        if pending_deps:
            print(f"  [WARN]    {node_id} — deps not ready: {pending_deps}")
            continue

        source_path = source_root / node_id
        if not source_path.exists():
            tracker.set_status(node_id, Status.NEEDS_REVISION, error=f"File not found: {source_path}")
            continue

        print(f"  [PROCESS] {node_id}")
        tracker.set_status(node_id, Status.IN_PROGRESS)

        try:
            current_source = source_path.read_text(encoding="utf-8")
        except Exception as e:
            tracker.set_status(node_id, Status.NEEDS_REVISION, error=f"Read error: {e}")
            continue

        dep_stubs = kb.get_many(dep_ids)

        semantic_context = ""
        if ctx_provider:
            try:
                semantic_context = ctx_provider.get_context_for_file(node_id, dep_ids, depth=2)
                print(f"    [CTX]   {len(semantic_context)} chars injected.")
            except Exception as e:
                print(f"    [WARN]  CTX error: {e}")

        # ── Try skeleton mode first ───────────────────────────────────────────
        skeleton = _build_skeleton_for_node(ir_loader, node_id, dep_ids)

        if skeleton:
            stub_count = skeleton.count("\n        ...")
            print(f"    [SKEL]  {stub_count} method stub(s) — LLM fills bodies only.")
            translated, error = transformer.transform_with_skeleton(
                skeleton=skeleton, java_source=current_source,
                dep_stubs=dep_stubs, semantic_context=semantic_context,
                rules=rules, file_id=node_id,
            )
        else:
            # ── Full-file fallback ────────────────────────────────────────────
            print(f"    [FREE]  Full-file translation (no IR skeleton).")
            translated, error = None, None
            try:
                prompt = assemble_prompt(source_path, current_source, dep_stubs,
                                         semantic_context=semantic_context)
                translated, error = transformer.transform(
                    prompt, node_id, original_java_source=current_source,
                )
            except ValueError as ve:
                print(f"    [WARN]  {ve} — chunking...")
                translated = _translate_chunked(
                    node_id, source_path, current_source,
                    dep_stubs, transformer, semantic_context,
                )
                if translated is None:
                    error = "Chunked translation failed"

        if translated is None:
            tracker.set_status(node_id, Status.NEEDS_REVISION, error=error or "Translation failed")
            print(f"    [FAIL]  {node_id}: {error}")
            continue

        out_path = mirror_output_path(source_path, source_root, output_root)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(translated, encoding="utf-8")
        kb.store(node_id, translated)
        tracker.set_status(node_id, Status.DONE)
        translated_paths.append(source_path)
        print(f"    [DONE]  → {out_path}")

    if translated_paths:
        count = _generate_init_files(output_root, source_root, translated_paths)
        print(f"\n  Generated {count} __init__.py file(s).")
    copied = _copy_non_java_files(source_root, output_root)
    if copied:
        print(f"  Copied {copied} non-Java file(s) unchanged.")
    _print_summary(tracker)


def _translate_chunked(node_id, source_path, current_source, dep_stubs, transformer, semantic_context):
    chunks = chunk_java_file_by_count(current_source)
    if len(chunks) <= 1:
        return None
    print(f"    [INFO]  {len(chunks)} chunks.")
    outputs = []
    for i, chunk in enumerate(chunks, 1):
        label = f"{node_id}[chunk {i}/{len(chunks)}]"
        try:
            prompt = assemble_prompt(source_path, chunk, dep_stubs, semantic_context=semantic_context)
        except ValueError as e:
            print(f"    [FAIL]  {label}: {e}")
            return None
        out, err = transformer.transform(prompt, label, original_java_source=chunk)
        if out is None:
            print(f"    [FAIL]  {label}: {err}")
            return None
        outputs.append(out)
    try:
        merged = merge_python_chunks(outputs)
    except Exception as e:
        print(f"    [FAIL]  merge: {e}")
        return None
    is_valid, err = validate_python_syntax(merged)
    return merged if is_valid else None


def _generate_init_files(output_root, source_root, java_files):
    dirs: set[Path] = set()
    for jp in java_files:
        cur = mirror_output_path(jp, source_root, output_root).parent
        while cur != output_root and cur != cur.parent:
            dirs.add(cur); cur = cur.parent
    count = 0
    for d in dirs:
        init = d / "__init__.py"
        if not init.exists():
            d.mkdir(parents=True, exist_ok=True)
            init.write_text("", encoding="utf-8")
            count += 1
    return count


def _copy_non_java_files(source_root, output_root):
    IGNORED = {"target", "build", "dist", ".git", ".idea", "__pycache__", "node_modules", "bin", "out"}
    count = 0
    for src in source_root.rglob("*"):
        if src.is_dir() or src.suffix == ".java": continue
        if any(p in IGNORED for p in src.parts): continue
        dest = output_root / src.relative_to(source_root)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(src.read_bytes())
        count += 1
    return count


def _print_summary(tracker):
    print("\n[Phase 3 Case 2b] Complete.")
    for state, count in tracker.summary().items():
        if count > 0: print(f"  {state:20s}: {count}")
    for label, getter in [("needs_revision", tracker.get_needs_revision), ("blocked", tracker.get_blocked)]:
        items = getter()
        if items:
            print(f"\n[{label.upper()}]")
            for nid in items:
                err = tracker.get_error(nid)
                print(f"  {nid}" + (f"\n    {err}" if err else ""))
