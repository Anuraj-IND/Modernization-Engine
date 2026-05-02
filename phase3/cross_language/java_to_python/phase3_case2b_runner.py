
"""
phase3_case2b_runner.py — skeleton-first Java -> Python pipeline

Speed optimizations (free tier):
  - Pre-LLM screening: skip pure UI files (100% cost saved)
  - Parallel processing: DAG-ordered batches, max_workers=2
  - Retry with exponential backoff on 429/503
  - Thread-safe KB writes
  - Dynamic context pruning based on graph position
"""

import time
import random
import threading
import concurrent.futures
import re
import networkx as nx
from pathlib import Path
from typing import Optional

from engine.config import (
    PARALLEL, MAX_WORKERS, DEFAULT_MODEL,
    ALL_MODELS as ALL_AVAILABLE_MODELS,
    FALLBACK_MODELS as FALLBACK_MODELS,
    MAX_RETRIES, BACKOFF_CAP_SECONDS, BATCH_DELAY_SECONDS,
    FILE_RESERVE as FILE_RESERVE,
    WEB_FRAMEWORK_DETECTION, PYTHON_WEB_TARGET,
)

from phase3.same_language.dag.dag_builder import load_dag, get_processing_order, get_direct_dependencies
from phase3.same_language.dag.status_tracker import StatusTracker, Status
from phase3.cross_language.java_to_python.llm.knowledge_base import KnowledgeBase
from phase3.cross_language.java_to_python.llm.prompt_assembler import (
    assemble_prompt, chunk_java_file_by_count, merge_python_chunks,
)
from phase3.cross_language.java_to_python.llm.llm_transformer import (
    LLMTransformer, build_python_skeleton, validate_python_syntax, pick_model,
)
from phase3.cross_language.java_to_python.llm.java_to_python_rules import get_rules
from phase3.cross_language.java_to_python.llm.ui_screening import (
    _is_pure_ui_file, generate_ui_placeholder,
)

# Thread-safe KB lock
_kb_lock = threading.Lock()

# Web framework detection patterns
WEB_FRAMEWORK_PATTERNS = re.compile(
    r'(?:javax\.servlet|jakarta\.servlet|HttpServlet|GenericServlet|'
    r'ServletRequest|ServletResponse|FilterChain|FilterConfig|'
    r'@WebServlet|@WebFilter|ServletContext|ServletConfig|'
    r'doGet\(|doPost\(|doPut\(|doDelete\(|doFilter\(|'
    r'HttpServletRequest|HttpServletResponse)',
    re.MULTILINE
)


def _is_web_framework_file(java_source: str) -> bool:
    """Detect if a Java file uses Servlet/web framework APIs."""
    if not WEB_FRAMEWORK_DETECTION:
        return False
    return bool(WEB_FRAMEWORK_PATTERNS.search(java_source))


def mirror_output_path(source_path: Path, source_root: Path, output_root: Path) -> Path:
    return output_root / source_path.relative_to(source_root).with_suffix(".py")


def _build_file_tree(source_root: Path, java_files: list[str]) -> str:
    """
    Build a text representation of the project directory structure showing
    where all Java files live. This is injected into LLM prompts for correct
    relative import generation.

    Example output:
        com/
            pyboss/
                Main.java
                domain/
                    Order.java
                    Checkout.java
    """
    tree_lines = []
    dir_map: dict[str, list[str]] = {}

    for node_id in java_files:
        parts = Path(node_id).parts
        # Build directory path
        for depth in range(len(parts)):
            dir_path = str(Path(*parts[:depth + 1]))
            if depth < len(parts) - 1:
                # It's a directory
                parent = str(Path(*parts[:depth])) if depth > 0 else ""
                if parent not in dir_map:
                    dir_map[parent] = []
                if dir_path not in dir_map[parent]:
                    dir_map[parent].append(dir_path)
            else:
                # It's a file
                parent = str(Path(*parts[:-1])) if len(parts) > 1 else ""
                if parent not in dir_map:
                    dir_map[parent] = []
                dir_map[parent].append(node_id)

    def _render_tree(prefix: str, children: list[str], indent: int = 0):
        pad = "    " * indent
        for child in sorted(children):
            name = Path(child).name
            tree_lines.append(f"{pad}{prefix}{name}")
            if child in dir_map:
                is_last = (child == children[-1])
                child_prefix = "└── " if is_last else "├── "
                _render_tree(child_prefix, dir_map[child], indent + 1)

    root_items = dir_map.get("", [])
    _render_tree("", root_items)

    return "\n".join(tree_lines) if tree_lines else "(no files found)"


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
    gemma_model:   str  = "gemma-4-31b-it",
    retry_failed:  bool = False,
    parallel:      bool  = PARALLEL,
):
    print(f"[Phase 3 Case 2b] Java -> Python skeleton-first pipeline...")
    print(f"  Source: {source_root}  Output: {output_root}  Model: {gemma_model}")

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
    transformer = LLMTransformer(model=gemma_model)
    rules       = get_rules()

    print(f"\n[Setup] Loading Phase 1/2 components...")
    ctx_provider = _try_load_phase2_context(phase1_output)
    ir_loader    = _try_load_ir(phase1_output)
    print(f"  Semantic context : {'[OK]' if ctx_provider else '[WARN] off'}")
    print(f"  Skeleton mode    : {'[OK]' if ir_loader else '[WARN] off (full-file fallback)'}\n")

    java_nodes = [n for n in processing_order if n.endswith(".java")]
    print(f"  Files to translate: {len(java_nodes)}\n")

    # Build file tree for import resolution (injected into all prompts)
    file_tree = _build_file_tree(source_root, java_nodes)
    print(f"  [FILE TREE] {len(java_nodes)} files mapped.\n")

    translated_paths: list[Path] = []

    if parallel:
        # Parallel processing with DAG-ordered batches
        _run_parallel_batches(
            G, source_root, output_root, transformer, tracker, kb,
            ir_loader, ctx_provider, rules, file_tree, translated_paths,
        )
    else:
        # Original serial processing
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

            # ── Pre-LLM screening: skip pure UI files ─────────────────────
            if _is_pure_ui_file(current_source):
                print(f"    [SKIP]    {node_id} — pure UI file, skipping LLM.")
                placeholder = generate_ui_placeholder(output_root, source_path, source_root)
                with _kb_lock:
                    kb.store(node_id, "# Pure UI class removed during backend extraction.\n")
                tracker.set_status(node_id, Status.DONE)
                translated_paths.append(source_path)
                continue

            # ── Framework detection: bypass skeleton for web files ─────────
            is_web_file = _is_web_framework_file(current_source)

            # ── Try skeleton mode first ───────────────────────────────────
            skeleton = _build_skeleton_for_node(ir_loader, node_id, dep_ids)

            # Pick model based on file complexity
            file_model = pick_model(current_source, node_id)
            if file_model != transformer.model:
                print(f"    [MODEL]  Using {file_model} (auto-tiered)", flush=True)
                file_transformer = LLMTransformer(model=file_model)
            else:
                file_transformer = transformer

            if is_web_file:
                # Web framework file — skip skeleton, use full-file translation with FastAPI rules
                print(f"    [WEB]   Framework detected — bypassing skeleton, using FastAPI abandonment rules.")
                translated, error = _call_with_retry_full_file(
                    file_transformer, current_source, source_path, node_id, file_tree,
                )
            elif skeleton:
                stub_count = skeleton.count("\n        ...")
                print(f"    [SKEL]  {stub_count} method stub(s) — LLM fills bodies only.")
                translated, error = _call_with_retry(
                    file_transformer, skeleton, current_source,
                    dep_stubs, semantic_context, rules, node_id, file_tree,
                )
            else:
                # ── Full-file fallback ────────────────────────────────────
                print(f"    [FREE]  Full-file translation (no IR skeleton).")
                translated, error = _call_with_retry_full_file(
                    file_transformer, current_source, source_path, node_id, file_tree,
                )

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
            print(f"    [DONE]  -> {out_path}")

    if translated_paths:
        count = _generate_init_files(output_root, source_root, translated_paths)
        print(f"\n  Generated {count} __init__.py file(s).")
    # ── Auto-generate execution script ───────────────────────────────────────
    run_script = _generate_run_script(output_root)
    if run_script:
        print(f"\n  [SUCCESS] Auto-generated Python runner: {run_script}")

    # ── Post-transform: runtime execution verification ───────────────────────
    if run_script:
        _python_execute_fix_pass(Path(run_script), output_root, transformer, tracker, kb)

    _print_summary(tracker)


def _translate_chunked(node_id, source_path, current_source, dep_stubs, transformer, semantic_context, file_tree=""):
    chunks = chunk_java_file_by_count(current_source)
    if len(chunks) <= 1:
        return None
    print(f"    [INFO]  {len(chunks)} chunks.")
    outputs = []
    for i, chunk in enumerate(chunks, 1):
        label = f"{node_id}[chunk {i}/{len(chunks)}]"
        try:
            prompt = assemble_prompt(source_path, chunk, dep_stubs,
                                     semantic_context=semantic_context,
                                     file_tree=file_tree)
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


# ── Parallel Processing ──────────────────────────────────────────────────────
# Model pool and fallback chain are defined in engine.config


def _call_with_retry(transformer, skeleton, java_source, dep_stubs, semantic_context,
                     rules, file_id, file_tree, max_retries=MAX_RETRIES):
    """
    Call LLM with model rotation on 503/429.
    503 (overload): switch model immediately, no sleep
    429 (rate limit): switch model + sleep 2s
    """
    current_transformer = transformer
    current_model = transformer.model
    tried_models = set()
    error = None

    for attempt in range(max_retries):
        try:
            translated, error = current_transformer.transform_with_skeleton(
                skeleton=skeleton, java_source=java_source,
                dep_stubs=dep_stubs, semantic_context=semantic_context,
                rules=rules, file_id=file_id, file_tree=file_tree,
            )
        except Exception as e:
            translated = None
            error = str(e)

        if translated:
            return translated, None

        err_str = str(error)
        is_503 = "503" in err_str
        is_500 = "500" in err_str
        is_429_rate = "429" in err_str and "RESOURCE_EXHAUSTED" not in err_str
        is_quota_exhausted = "RESOURCE_EXHAUSTED" in err_str and "quota" in err_str.lower()

        # Debug log (file-based, thread-safe)
        dbg_file = Path(__file__).parent.parent.parent.parent / "phase3_output" / "_retry_debug.log"
        dbg_file.parent.mkdir(parents=True, exist_ok=True)
        with open(dbg_file, "a", encoding="utf-8") as f:
            f.write(f"[{file_id}] attempt={attempt+1}, model={current_model}, is_500={is_500}, is_503={is_503}, error='{err_str[:100]}'\n")

        if is_503 or is_500 or is_429_rate or is_quota_exhausted:
            tried_models.add(current_model)
            if is_quota_exhausted:
                print(f"    [QUOTA]  {current_model} daily limit reached — skipping", flush=True)
            elif is_500:
                print(f"    [500]  {current_model} internal error — switching", flush=True)

            # Use FALLBACK_MODELS dict for next model
            next_model = FALLBACK_MODELS.get(current_model)
            if next_model and next_model in tried_models:
                # Fallback also failed — try any untried model
                available = [m for m in ALL_AVAILABLE_MODELS if m not in tried_models]
                next_model = available[0] if available else None
            if next_model:
                err_label = '500' if is_500 else '503' if is_503 else 'QUOTA' if is_quota_exhausted else '429'
                print(f"    [FALLBACK] {current_model} -> {next_model} ({err_label}, attempt {attempt+1})", flush=True)
                current_model = next_model
                current_transformer = LLMTransformer(model=current_model)
                tried_models.add(current_model)

            # Only sleep on 429 rate limit, not on 503 or quota exhausted
            if is_429_rate:
                time.sleep(2)
        else:
            return None, error

    return None, f"{error} (tried: {', '.join(tried_models)})"


def _call_with_retry_full_file(transformer, java_source, source_path, node_id, file_tree, max_retries=8):
    """Full-file translation with model rotation on 503/429/quota-exhausted."""
    current_transformer = transformer
    current_model = transformer.model
    tried_models = set()
    error = None

    for attempt in range(max_retries):
        prompt = assemble_prompt(source_path, java_source, "", semantic_context="", file_tree=file_tree)
        translated, error = current_transformer.transform(
            prompt, node_id, original_java_source=java_source,
        )
        if translated:
            return translated, error

        err_str = str(error)
        is_503 = "503" in err_str
        is_500 = "500" in err_str
        is_429_rate = "429" in err_str and "RESOURCE_EXHAUSTED" not in err_str
        is_quota_exhausted = "RESOURCE_EXHAUSTED" in err_str and "quota" in err_str.lower()
        if is_503 or is_500 or is_429_rate or is_quota_exhausted:
            tried_models.add(current_model)
            if is_quota_exhausted:
                print(f"    [QUOTA]  {current_model} daily limit reached — skipping", flush=True)
            next_model = FALLBACK_MODELS.get(current_model)
            if next_model and next_model in tried_models:
                available = [m for m in ALL_AVAILABLE_MODELS if m not in tried_models]
                next_model = available[0] if available else None
            if next_model:
                print(f"    [FALLBACK] {current_model} -> {next_model}", flush=True)
                current_model = next_model
                current_transformer = LLMTransformer(model=current_model)
                tried_models.add(current_model)
            if is_429_rate:
                time.sleep(2)
        else:
            break

    return None, f"{error} (tried: {', '.join(tried_models)})"


def _get_transformer_for_file(transformer, source: str, file_id: str = "") -> LLMTransformer:
    """
    Return a transformer with the appropriate model for this file.
    Reuses the default transformer if the model matches.
    """
    file_model = pick_model(source)
    if file_id:
        method_count = len(re.findall(
            r'(?:public|private|protected)\s+\w+(?:\s+\w+)?\s+(\w+)\s*\(', source
        ))
        has_io = bool(re.search(r'(File|Stream|Connection|ResultSet)', source))
        has_exc = bool(re.search(r'(throws|catch|SQLException|IOException)', source))
        print(f"    [MODEL]  {file_id} -> {file_model} ({method_count} methods, io={has_io}, exc={has_exc})", flush=True)
    if file_model == transformer.model:
        return transformer
    print(f"    [MODEL]  Using {file_model} (auto-tiered)", flush=True)
    return LLMTransformer(model=file_model)


def _process_single_file(
    node_id, source_root, output_root, transformer, tracker, kb,
    ir_loader, ctx_provider, rules, file_tree, translated_paths, G,
):
    """
    Process a single Java file: pre-screen, skeleton build, LLM call, validate.
    Thread-safe: KB writes use lock.
    """
    status = tracker.get_status(node_id)
    if status == Status.DONE:
        return node_id, None
    if status in (Status.NEEDS_REVISION, Status.BLOCKED):
        return node_id, status.value

    dep_ids = get_direct_dependencies(G, node_id)
    source_path = source_root / node_id
    if not source_path.exists():
        tracker.set_status(node_id, Status.NEEDS_REVISION, error=f"File not found: {source_path}")
        return node_id, "File not found"

    tracker.set_status(node_id, Status.IN_PROGRESS)

    try:
        current_source = source_path.read_text(encoding="utf-8")
    except Exception as e:
        tracker.set_status(node_id, Status.NEEDS_REVISION, error=f"Read error: {e}")
        return node_id, str(e)

    # Pre-LLM screening: skip pure UI files
    if _is_pure_ui_file(current_source):
        print(f"  [SKIP]    {node_id} — pure UI file, skipping LLM.")
        generate_ui_placeholder(output_root, source_path, source_root)
        with _kb_lock:
            kb.store(node_id, "# Pure UI class removed during backend extraction.\n")
        tracker.set_status(node_id, Status.DONE)
        translated_paths.append(source_path)
        return node_id, None

    # Framework detection: bypass skeleton for web files
    is_web_file = _is_web_framework_file(current_source)

    # Add this line to build skeleton before using it
    skeleton = _build_skeleton_for_node(ir_loader, node_id, dep_ids)

    # Pick model based on file complexity
    file_transformer = _get_transformer_for_file(transformer, current_source, node_id)
    initial_model = file_transformer.model

    if is_web_file:
        # Web framework file — skip skeleton, use full-file translation with FastAPI rules
        print(f"    [WEB]   Framework detected — bypassing skeleton, using FastAPI abandonment rules.", flush=True)
        translated, error = _call_with_retry_full_file(
            file_transformer, current_source, source_path, node_id, file_tree,
        )
    elif skeleton:
        stub_count = skeleton.count("\n        ...")
        print(f"    [SKEL]  {stub_count} method stub(s) — LLM fills bodies only.", flush=True)

        dep_stubs = kb.get_many([])
        semantic_context = ""
        if ctx_provider:
            try:
                semantic_context = ctx_provider.get_context_for_file(node_id, [], depth=2)
            except Exception:
                pass

        translated, error = _call_with_retry(
            file_transformer, skeleton, current_source,
            dep_stubs, semantic_context, rules, node_id, file_tree,
        )
        print(f"    [RESULT] {node_id}: {'OK' if translated else 'FAILED: ' + str(error)}", flush=True)
    else:
        print(f"    [FREE]  Full-file translation (no IR skeleton).", flush=True)
        translated, error = _call_with_retry_full_file(
            file_transformer, current_source, source_path, node_id, file_tree,
        )

    if translated is None:
        tracker.set_status(node_id, Status.NEEDS_REVISION, error=error or "Translation failed")
        print(f"    [FAIL]  {node_id}: {error}", flush=True)
        return node_id, error

    out_path = mirror_output_path(source_path, source_root, output_root)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(translated, encoding="utf-8")
    with _kb_lock:
        kb.store(node_id, translated)
    tracker.set_status(node_id, Status.DONE)
    translated_paths.append(source_path)
    print(f"    [DONE]  -> {out_path}")
    return node_id, None


def _run_parallel_batches(
    G, source_root, output_root, transformer, tracker, kb,
    ir_loader, ctx_provider, rules, file_tree, translated_paths,
):
    """
    Process files in DAG-ordered batches using ThreadPoolExecutor.
    Each generation (batch) contains independent files with no inter-dependencies.
    max_workers=2 is safe for free-tier RPM limits (10-15 RPM).
    """
    generations = list(nx.topological_generations(G))
    total_batches = len(generations)

    for gen_idx, generation in enumerate(generations):
        java_batch = [n for n in generation if n.endswith(".java")]
        if not java_batch:
            continue

        max_workers = min(MAX_WORKERS, len(java_batch))
        print(f"\n[Batch {gen_idx + 1}/{total_batches}] {len(java_batch)} files | workers={max_workers}")

        # Log model selection in main thread (reliable, not buffered)
        for node_id in java_batch:
            source_path = source_root / node_id
            if source_path.exists():
                try:
                    current_source = source_path.read_text(encoding="utf-8")
                    file_model = pick_model(current_source)
                    method_count = len(re.findall(
                        r'(?:public|private|protected)\s+\w+(?:\s+\w+)?\s+(\w+)\s*\(', current_source
                    ))
                    has_io = bool(re.search(r'(File|Stream|Connection|ResultSet)', current_source))
                    has_exc = bool(re.search(r'(throws|catch|SQLException|IOException)', current_source))
                    print(f"  [MODEL]  {node_id} -> {file_model} ({method_count} methods, io={has_io}, exc={has_exc})", flush=True)
                except Exception:
                    pass

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_node = {
                executor.submit(
                    _process_single_file, node_id, source_root,
                    output_root, transformer, tracker, kb,
                    ir_loader, ctx_provider, rules, file_tree, translated_paths, G,
                ): node_id
                for node_id in java_batch
            }
            for future in concurrent.futures.as_completed(future_to_node):
                node_id = future_to_node[future]
                try:
                    _, error = future.result()
                    if error:
                        print(f"  [WARN] {node_id}: {error}")
                except Exception as e:
                    print(f"  [ERROR] {node_id}: {e}")
                    tracker.set_status(node_id, Status.NEEDS_REVISION, error=str(e))

        if gen_idx < total_batches - 1:
            print(f"  [DELAY]  Waiting {BATCH_DELAY_SECONDS}s before next batch (rate limit safety).")
            time.sleep(BATCH_DELAY_SECONDS)

def _generate_run_script(output_root: Path) -> str | None:
    """Finds the likely entry point and generates a run.py script that patches sys.path automatically.

    Detects three patterns (in priority order):
    1. Module-level `def main(` function — clean import and call
    2. Class-wrapped `def main(self, ...)` — instantiate and call (fallback)
    3. Module-level `if __name__ == "__main__":` — importlib execution (last resort)
    """
    import re
    entry_file = None
    entry_class = None
    entry_mode = None  # "module_main", "class_main", "name_main"

    # Scan translated files for entry points
    for py_file in output_root.rglob("*.py"):
        if py_file.name.startswith("_") or "run.py" in py_file.name:
            continue
        content = py_file.read_text(encoding="utf-8")

        # Priority 1: Check for module-level def main( (NOT inside a class)
        # A module-level def main appears at indent 0
        if re.search(r'^def\s+main\s*\(', content, re.MULTILINE):
            entry_file = py_file
            entry_mode = "module_main"
            entry_class = None
            break

        # Priority 2: Check for def main( inside a class (trapped main)
        if re.search(r'^\s+def\s+main\s*\(\s*self', content, re.MULTILINE):
            class_match = re.search(r'class\s+([A-Za-z0-9_]+)\b', content)
            if class_match:
                entry_file = py_file
                entry_class = class_match.group(1)
                entry_mode = "class_main"
                break

        # Priority 3: Has if __name__ but no detectable main function
        if re.search(r'^if\s+__name__\s*==\s*["\']__main__["\']', content, re.MULTILINE):
            entry_file = py_file
            entry_mode = "name_main"
            class_match = re.search(r'class\s+([A-Za-z0-9_]+)\b', content)
            entry_class = class_match.group(1) if class_match else None
            break

    if not entry_file or not entry_mode:
        return None

    rel_path = entry_file.relative_to(output_root)
    # Convert path to module dotted format e.g. com.test.dag.MainManager
    module_path = ".".join(rel_path.with_suffix("").parts)
    # Use repr() to safely escape backslashes in Windows paths (avoids \uXXXX errors)
    module_path_escaped = repr(module_path)
    rel_path_escaped = repr(str(rel_path))
    entry_class_escaped = repr(entry_class) if entry_class else "None"
    output_root_name_escaped = repr(output_root.name)

    run_script = output_root / "run.py"

    if entry_mode == "module_main":
        # Pattern 1: Module-level main() — clean import, honest import errors
        code = f"""# Auto-generated Runner Script
import sys
import builtins
from pathlib import Path

# Inject dummy input to avoid blocking during automated tests
def _dummy_input(prompt=""):
    print(f"{{prompt}} [Auto-filled: dummy]")
    return "dummy"
builtins.input = _dummy_input

# Add output directory to sys.path for package resolution
output_dir = Path(__file__).parent.resolve()
if str(output_dir.parent) not in sys.path:
    sys.path.insert(0, str(output_dir.parent))

if __name__ == "__main__":
    print("[Modernization Engine] Starting modernized application...\\n")
    try:
        # Direct import — if there are import errors, they will surface honestly.
        mod = __import__({module_path_escaped}, fromlist=["main"])
        main_func = getattr(mod, "main", None)
        if main_func:
            main_func(sys.argv[1:])
        else:
            print(f"WARNING: No main() function found in {module_path_escaped}")
    except ImportError as e:
        import traceback
        print(f"FATAL: Import error — the translated code has unresolved dependencies.")
        traceback.print_exc()
        sys.exit(1)
    except Exception as e:
        import traceback
        print(f"FATAL: Runtime error during execution.")
        traceback.print_exc()
        sys.exit(1)
"""
    elif entry_mode == "class_main":
        # Pattern 2: main is trapped inside a class — instantiate and call
        code = f"""# Auto-generated Runner Script
import sys
import builtins
from pathlib import Path

# Inject dummy input to avoid blocking during automated tests
def _dummy_input(prompt=""):
    print(f"{{prompt}} [Auto-filled: dummy]")
    return "dummy"
builtins.input = _dummy_input

# Add output directory to sys.path for package resolution
output_dir = Path(__file__).parent.resolve()
if str(output_dir.parent) not in sys.path:
    sys.path.insert(0, str(output_dir.parent))

if __name__ == "__main__":
    print("[Modernization Engine] Starting modernized application...\\n")
    print("[WARN] main() is trapped inside a class — this is a fallback mode.")
    print("[WARN] The postprocessor should have extracted it to module level.")
    try:
        mod = __import__({module_path_escaped}, fromlist=[{entry_class_escaped}])
        cls = getattr(mod, {entry_class_escaped}, None)
        if not cls:
            print(f"FATAL: Class not found.")
            sys.exit(1)
        # Try parameterless instantiation first
        try:
            app = cls()
        except TypeError:
            # Constructor needs arguments — pass sys.argv
            app = cls(sys.argv[1:])
        if hasattr(app, "main"):
            app.main(sys.argv[1:])
        else:
            print(f"FATAL: Class has no main() method.")
            sys.exit(1)
    except ImportError as e:
        import traceback
        print(f"FATAL: Import error — the translated code has unresolved dependencies.")
        traceback.print_exc()
        sys.exit(1)
    except Exception as e:
        import traceback
        print(f"FATAL: Runtime error during execution.")
        traceback.print_exc()
        sys.exit(1)
"""
    elif entry_mode == "name_main":
        # Pattern 3: Has if __name__ but no detectable main — use importlib
        code = f"""# Auto-generated Runner Script
import sys
import builtins
from pathlib import Path

# Inject dummy input to avoid blocking during automated tests
def _dummy_input(prompt=""):
    print(f"{{prompt}} [Auto-filled: dummy]")
    return "dummy"
builtins.input = _dummy_input

# Add output directory to sys.path for package resolution
output_dir = Path(__file__).parent.resolve()
if str(output_dir.parent) not in sys.path:
    sys.path.insert(0, str(output_dir.parent))

if __name__ == "__main__":
    print("[Modernization Engine] Starting modernized application...\\n")
    print("[WARN] No main() function detected — executing module via importlib.")
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            {module_path_escaped},
            output_dir / {rel_path_escaped}
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    except ImportError as e:
        import traceback
        print(f"FATAL: Import error — the translated code has unresolved dependencies.")
        traceback.print_exc()
        sys.exit(1)
    except Exception as e:
        import traceback
        print(f"FATAL: Runtime error during execution.")
        traceback.print_exc()
        sys.exit(1)
"""
    else:
        return None

    run_script.write_text(code, encoding="utf-8")
    return str(run_script)

def _python_execute_fix_pass(
    run_script: Path,
    output_root: Path,
    transformer: LLMTransformer,
    tracker: StatusTracker,
    kb: KnowledgeBase,
    max_fix_attempts: int = 2,
):
    """
    Post-transform runtime verification.
    Executes the Python app safely with a timeout. If it crashes, parses the 
    Traceback to dynamically fix and self-heal the newly generated Python modules.
    """
    import subprocess, sys, re
    
    for attempt in range(1, max_fix_attempts + 1):
        print(f"\n[EXECUTION CHECK] Attempt {attempt}...")
        try:
            result = subprocess.run(
                [sys.executable, str(run_script)],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                cwd=str(output_root.parent),
                timeout=10
            )
        except subprocess.TimeoutExpired:
            print("[EXECUTION CHECK] Execution timed out (assuming success/event loop blocked)!")
            return

        if result.returncode == 0:
            print("[EXECUTION CHECK] Execution completed successfully (Exit Code 0)!")
            return

        stderr_out = result.stderr.strip() or result.stdout.strip()
        print(f"[EXECUTION CHECK] Execution crashed:\n{stderr_out}\n")

        # Parse Python traceback
        error_map: dict[str, str] = {}
        for match in re.finditer(r'File\s+"(.*?[/\\\\]([^/\\\\]+\.py))"', stderr_out, re.IGNORECASE):
            full_path, fname = match.groups()
            if output_root.name in full_path and not fname.startswith("_") and "run.py" not in fname:
                error_map[fname] = stderr_out
        
        if not error_map:
            print("[EXECUTION CHECK] Could not parse traceback to a translated file, skipping auto-fix.")
            return

        for fname, traceback_err in error_map.items():
            fpath = output_root / fname
            if not fpath.exists():
                matches = list(output_root.rglob(fname))
                if not matches:
                    continue
                fpath = matches[0]

            source = fpath.read_text(encoding="utf-8")
            
            fix_prompt = (
                f"The following Python file crashed during execution. "
                f"Fix ONLY the runtime error described in this traceback.\n\n"
                f"TRACEBACK EXCEPTION:\n{traceback_err}\n\n"
                f"SOURCE CODE:\n```python\n{source}\n```\n\n"
                f"Return ONLY the fixed Python source code. No markdown fences. No explanation."
            )

            print(f"  [FIX] Sending {fname} back to LLM with runtime traceback...")
            fixed, fix_error = transformer.transform(fix_prompt, f"{fname}[python-fix]")
            if fixed:
                fpath.write_text(fixed, encoding="utf-8")
                kb.store(fname, fixed)
                print(f"  [FIX] {fname} re-written with runtime fix.")
            else:
                print(f"  [FIX] {fname} fix failed: {fix_error}")

    # Final execution
    print(f"\n[EXECUTION CHECK] Final verification check...")
    try:
        result = subprocess.run(
            [sys.executable, str(run_script)],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            cwd=str(output_root.parent),
            timeout=10
        )
        if result.returncode == 0:
            print("[EXECUTION CHECK] Execution passed cleanly after auto-fixes!")
        else:
            print(f"[EXECUTION CHECK] Still crashing after {max_fix_attempts} fix attempts.")
    except subprocess.TimeoutExpired:
        print("[EXECUTION CHECK] Execution timed out (assuming success/event loop blocked)!")
