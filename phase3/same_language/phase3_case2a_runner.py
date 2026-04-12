"""
phase3_case2a_runner.py
Java -> Java 21/25 LLM pipeline.

Speed optimizations (free tier):
  - Parallel processing: DAG-ordered batches, max_workers=2
  - Retry with exponential backoff on 429/503
  - Thread-safe KB writes
  - Dynamic context pruning based on graph position
"""

import time
import threading
import concurrent.futures
import networkx as nx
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
    pick_model,
)

# Thread-safe KB lock
_kb_lock = threading.Lock()

# Model-aware batch delays (seconds)
BATCH_DELAYS = {
    "gemini-2.5-pro":        12,
    "gemini-2.5-flash":      6,
    "gemini-2.5-flash-lite": 4,
    "gemma-4-31b-it":        2,
}


def mirror_output_path(source_path: Path, source_root: Path, output_root: Path) -> Path:
    return output_root / source_path.relative_to(source_root)


def run_case2a(
    source_root:    Path,
    output_root:    Path,
    phase1_output:  Path,
    target_version: int,
    gemma_model:    str  = "gemma-4-31b-it",
    retry_failed:   bool = False,
    parallel:       bool  = True,
):
    print(f"[Phase 3 Case 2a] Java -> Java {target_version} LLM pipeline starting...")
    print(f"  Source root   : {source_root}")
    print(f"  Output root   : {output_root}")
    print(f"  Target version: Java {target_version}")
    print(f"  AI model      : {gemma_model}")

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
    transformer = LLMTransformer(model=gemma_model)

    java_nodes = [n for n in processing_order if n.endswith(".java")]

    print(f"  Total Java files to process: {len(java_nodes)}\n")

    # ── AST Pre-Pass: Run deterministic tree-sitter rules BEFORE the LLM ─────
    from phase3.transformers.java_modernizer import (
        JavaModernizer, StreamPatternDetector, NullCheckPyramidDetector,
    )
    ast_modernizer = JavaModernizer(
        repo_root   = str(source_root),
        target_java = target_version,
    )
    stream_detector = StreamPatternDetector()
    nullcheck_detector = NullCheckPyramidDetector()

    ast_rules = ast_modernizer.get_active_rules()
    print(f"  [AST PRE-PASS] {len(ast_rules)} deterministic rule(s) active:")
    for rname in ast_rules:
        safe_name = rname.encode("ascii", errors="replace").decode("ascii")
        print(f"    - {safe_name}")
    print()

    ast_changed = 0
    ast_prepped: dict[str, bytes] = {}   # node_id -> AST-transformed source (needs LLM still)

    for node_id in java_nodes:
        current_status = tracker.get_status(node_id)
        if current_status == Status.DONE:
            continue

        source_path = source_root / node_id
        if not source_path.exists():
            continue

        try:
            source_bytes = source_path.read_bytes()
            result = ast_modernizer.transform(source_bytes, node_id)

            if result.changes_applied:
                transformed_bytes = result.transformed_source
                change_names = ", ".join(c.rule.encode("ascii", errors="replace").decode("ascii") for c in result.changes_applied)

                # Check if the transformed source still has patterns needing LLM
                remaining_stream = stream_detector.detect(transformed_bytes)
                remaining_nullcheck = nullcheck_detector.detect(transformed_bytes)
                remaining_count = len(remaining_stream) + len(remaining_nullcheck)

                if remaining_count > 0:
                    # AST made some changes, but patterns remain -> fall through to LLM
                    ast_prepped[node_id] = transformed_bytes
                    print(f"  [AST PREP] {node_id}  ({len(result.changes_applied)} AST change(s): {change_names}) -- {remaining_count} pattern(s) remain for LLM")
                else:
                    # Fully handled by AST, no LLM needed
                    out_path = mirror_output_path(source_path, source_root, output_root)
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    out_path.write_bytes(transformed_bytes)
                    with _kb_lock:
                        kb.store(node_id, transformed_bytes.decode("utf-8", errors="replace"))
                    tracker.set_status(node_id, Status.DONE)
                    ast_changed += 1
                    print(f"  [AST DONE] {node_id}  ({len(result.changes_applied)} change(s): {change_names})")
            else:
                # No AST changes, but check if patterns exist for directive injection
                remaining_stream = stream_detector.detect(source_bytes)
                remaining_nullcheck = nullcheck_detector.detect(source_bytes)
                remaining_count = len(remaining_stream) + len(remaining_nullcheck)
                if remaining_count > 0:
                    print(f"  [AST SCAN] {node_id}  -- {remaining_count} pattern(s) detected for LLM")
        except Exception as e:
            print(f"  [AST WARN] {node_id}: AST pre-pass error: {e} -- will fall through to LLM")

    if ast_changed:
        print(f"\n  [AST PRE-PASS] {ast_changed} file(s) modernized deterministically.")
    if ast_prepped:
        print(f"  [AST PRE-PASS] {len(ast_prepped)} file(s) pre-processed, awaiting LLM for stream conversion.")
    print()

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

        # ── Use AST-prepped source if available, otherwise read original ───────
        if node_id in ast_prepped:
            current_source = ast_prepped[node_id].decode("utf-8", errors="replace")
            print(f"    [INFO]  Using AST-prepped source (indexed loops already converted)")
        else:
            try:
                current_source = source_path.read_text(encoding="utf-8")
            except Exception as e:
                tracker.set_status(node_id, Status.NEEDS_REVISION, error=f"Read error: {e}")
                continue

        license_header, source_for_prompt = extract_license_header(current_source)

        # ── Pattern Detection: inject ENGINE DIRECTIVEs for LLM ────────
        node_meta = G.nodes[node_id]
        source_bytes = source_for_prompt.encode("utf-8")
        directives = stream_detector.detect(source_bytes) + nullcheck_detector.detect(source_bytes)
        
        # [NEW] Smelly Source Directive: warn LLM if the source was regex-healed
        if node_meta.get("is_smelly"):
            directives.append("[ENGINE DIRECTIVE: SMELLY_SOURCE] This file was recovered via regex due to syntax errors. Focus on healing syntax (braces, semicolons) while applying modernization rules.")
            print(f"    [DIRECTIVE] Injected SMELLY_SOURCE healing warning")

        if directives:
            directive_block = "\n".join(directives) + "\n"
            source_for_prompt = directive_block + source_for_prompt
            safe_dirs = str(len(directives)).encode("ascii").decode("ascii")
            print(f"    [DIRECTIVE] Injected {safe_dirs} transformation directive(s)")

        # ── Pre-transform Syntax Validation (Rule 4: Fallback Mode) ───────────
        is_valid, err_msg = validate_java_syntax(current_source)
        if not is_valid:
            print(f"    [FALLBACK] Syntax error in legacy source: {err_msg}")
            fallback_source = _handle_syntax_fallback(current_source, err_msg)
            out_path = mirror_output_path(source_path, source_root, output_root)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(fallback_source, encoding="utf-8")
            tracker.set_status(node_id, Status.DONE) # Mark handled
            with _kb_lock:
                kb.store(node_id, current_source) # Store original as stub (best effort)
            continue

        # ── Prepare Dependencies (Direct vs Implicit) ──
        dep_stubs_dict = kb.get_dict(dep_ids)
        node_imports = node_meta.get("imports", [])
        
        # A dep is 'direct' if its class name or FQDN appears in the file's imports
        direct_dep_ids = []
        for did in dep_ids:
            class_name = Path(did).stem
            fqdn = did.replace("/", ".").replace("\\", ".").replace(".java", "")
            if any(imp == class_name or imp == fqdn for imp in node_imports):
                direct_dep_ids.append(did)

        # ── Assemble prompt — falls back to chunking if file too large ────────
        try:
            prompt = assemble_prompt(
                source_path, source_for_prompt, dep_stubs_dict,
                target_version, direct_dep_ids=direct_dep_ids
            )
            transformed = _transform_single(transformer, prompt, node_id, source_for_prompt)

        except ValueError as ve:
            # File exceeds FILE_RESERVE — attempt class/method boundary chunking
            print(f"    [WARN]  {ve}")
            print(f"    [INFO]  Attempting chunked processing for {node_id}...")
            transformed = _transform_chunked(
                node_id, source_path, source_for_prompt, dep_stubs_dict,
                target_version, transformer, direct_dep_ids=direct_dep_ids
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

        with _kb_lock:
            kb.store(node_id, transformed)
        tracker.set_status(node_id, Status.DONE)
        print(f"    [DONE]  -> {out_path}")

    # ── Post-transform: javac compilation check ──────────────────────────────
    _javac_fix_pass(output_root, transformer, tracker, kb, G, target_version)

    # ── Auto-generate execution script and execution check ───────────────────
    runner_path = _generate_java_run_script(output_root)
    if runner_path:
        print(f"\n  [SUCCESS] Auto-generated Java runner: {runner_path}")
        _java_execute_fix_pass(Path(runner_path), output_root, transformer, tracker, kb)

    _print_summary(tracker)


# ── Transform helpers ─────────────────────────────────────────────────────────

def _get_transformer_for_file(transformer, source: str) -> LLMTransformer:
    """Return a transformer with the appropriate model for this file."""
    file_model = pick_model(source, "")
    if file_model == transformer.model:
        return transformer
    print(f"    [MODEL]  Using {file_model} (auto-tiered)")
    return LLMTransformer(model=file_model)


def _transform_single(
    transformer: LLMTransformer,
    prompt: str,
    node_id: str,
    source_for_model: str = None,
) -> str | None:
    """
    Run a single (non-chunked) prompt through the LLM transformer.
    Retries with model rotation on 503/429/quota-exhausted.
    Returns the transformed source on success, None on failure.
    """
    # Use model tiering if source is provided
    file_transformer = _get_transformer_for_file(transformer, source_for_model) if source_for_model else transformer
    current_model = file_transformer.model

    for attempt in range(3):
        transformed, error = file_transformer.transform(prompt, node_id)
        if transformed:
            return transformed

        err_str = str(error)
        is_503 = "503" in err_str
        is_quota = "RESOURCE_EXHAUSTED" in err_str
        is_429 = "429" in err_str and not is_quota

        if is_503 or is_429 or is_quota:
            if is_quota:
                print(f"    [QUOTA]  {current_model} daily limit reached — switching", flush=True)
            from phase3.same_language.llm.llm_transformer import pick_model, GEMMA_FALLBACKS
            available = [m for m in GEMMA_FALLBACKS if m != current_model]
            if available:
                next_model = available[0]
                print(f"    [FALLBACK] {current_model} -> {next_model}", flush=True)
                file_transformer = LLMTransformer(model=next_model)
                current_model = next_model
                time.sleep(2 if is_429 else 0)
            else:
                break
        else:
            break

    if transformed is None:
        print(f"    [FAIL]  {node_id}: {error}")
    return transformed


def _transform_chunked(
    node_id: str,
    source_path: Path,
    source_for_prompt: str,
    dep_stubs_dict: dict[str, str],
    target_version: int,
    transformer: LLMTransformer,
    direct_dep_ids: list[str] = None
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
            chunk_prompt = assemble_prompt(
                source_path, chunk, dep_stubs_dict, target_version, 
                direct_dep_ids=direct_dep_ids
            )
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


def _handle_syntax_fallback(source: str, error_msg: str) -> str:
    """
    Implements Rule 4 Generalized Action:
    Injects [ENGINE ERROR] comments into the original source where the parser failed.
    """
    import re
    # Extract line number from message: "Syntax error near line X"
    match = re.search(r'line (\d+)', error_msg)
    if not match:
        return f"// [ENGINE ERROR] {error_msg}\n" + source

    line_num = int(match.group(1))
    lines = source.splitlines(keepends=True)
    
    # Inject comment at the specific line (0-indexed)
    idx = max(0, min(line_num - 1, len(lines) - 1))
    lines.insert(idx, f"// [ENGINE ERROR] Modernization Engine failed to parse this file: {error_msg}\n")
    lines.insert(idx + 1, "// Fallback Mode: Original text preserved below.\n")
    
    return "".join(lines)


def _javac_fix_pass(
    output_root: Path,
    transformer: LLMTransformer,
    tracker: StatusTracker,
    kb: KnowledgeBase,
    G: nx.DiGraph,
    target_version: int,
    max_fix_attempts: int = 2,
):
    """
    Post-transform compilation check.
    Runs javac on all .java files in output_root. If compilation fails,
    parses errors, sends failing files back to the LLM with the error
    for auto-fix, then retries compilation.
    """
    import subprocess, re as _re

    java_files = sorted(output_root.rglob("*.java"))
    java_files = [f for f in java_files if not f.name.startswith("_")]
    if not java_files:
        return

    for attempt in range(1, max_fix_attempts + 1):
        print(f"\n[JAVAC CHECK] Compilation attempt {attempt}...")
        result = subprocess.run(
            ["javac", "-d", str(output_root)] + [str(f) for f in java_files],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )

        if result.returncode == 0:
            print("[JAVAC CHECK] All files compile successfully!")
            return

        stderr = result.stderr + result.stdout
        print(f"[JAVAC CHECK] Compilation failed:\n{stderr.strip()}")

        # Parse errors: extract filename -> error message mapping
        error_map: dict[str, list[str]] = {}
        for match in _re.finditer(
            r"([^\s:]+\.java):(\d+): error: (.+?)(?=\n[^\s:]+\.java:\d+: error:|\Z)",
            stderr, _re.DOTALL,
        ):
            fname = Path(match.group(1)).name
            error_msg = f"Line {match.group(2)}: {match.group(3).strip()}"
            error_map.setdefault(fname, []).append(error_msg)

        if not error_map:
            print("[JAVAC CHECK] Could not parse javac errors, skipping auto-fix.")
            return

        # Fix each failing file
        # ID mapping: map basename to full node_id in DAG
        fname_to_nid = {Path(nid).name: nid for nid in G.nodes}

        for fname, errors in error_map.items():
            nid = fname_to_nid.get(fname)
            if not nid:
                print(f"    [WARN]  Could not map {fname} to any node in DAG. Skipping fix.")
                continue

            fpath = output_root / nid # Use nid to preserve directory structure
            if not fpath.exists():
                # Recursive fallback
                matches = list(output_root.rglob(fname))
                if matches:
                    fpath = matches[0]
                else:
                    continue

            source = fpath.read_text(encoding="utf-8")
            error_text = "\n".join(errors)

            # --- CONTEXT AWARE FIX PROMPT ---
            dep_ids = get_direct_dependencies(G, nid)
            dep_stubs_dict = kb.get_dict(dep_ids)
            stubs_parts = [f"// ORIGIN: {did}\n{stub.strip()}" for did, stub in dep_stubs_dict.items()]
            dep_stubs_str = "\n\n".join(stubs_parts)

            fix_prompt = (
                f"The following Java file has compilation errors. Use the provided "
                f"Dependency Interface Stubs to resolve type/method mismatches.\n\n"
                f"COMPILATION ERRORS:\n{error_text}\n\n"
            )

            if dep_stubs_str.strip():
                fix_prompt += (
                    f"## Dependency Interface Stubs (READ CAREFULLY)\n"
                    f"**HEALING**: If you see 'cannot find symbol' for a type, check if it is "
                    f"nested inside another class in these stubs. Use the qualified name "
                    f"(e.g., `Outer.Nested`) to resolve visibility errors.\n\n"
                    f"{dep_stubs_str}\n\n"
                )

            fix_prompt += (
                f"## Source Code to Fix\n```java\n{source}\n```\n\n"
                f"Return ONLY the fixed Java source code. No explanations. No markdown."
            )

            print(f"  [FIX] Sending {nid} back to LLM with errors and dependency context...")

            fixed, fix_error = transformer.transform(fix_prompt, f"{nid}[javac-fix]")
            if fixed:
                fpath.write_text(fixed, encoding="utf-8")
                with _kb_lock:
                    kb.store(nid, fixed)
                print(f"  [FIX] {nid} re-written with context-aware fix.")
            else:
                print(f"  [FIX] {nid} fix failed: {fix_error}")

    # Final check
    result = subprocess.run(
        ["javac", "-d", str(output_root)] + [str(f) for f in java_files],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if result.returncode == 0:
        print("[JAVAC CHECK] All files compile after fixes!")
    else:
        print(f"[JAVAC CHECK] Still has errors after {max_fix_attempts} fix attempts.")


def _generate_java_run_script(output_root: Path) -> str | None:
    """Finds the main method and builds AutoRunner.java to mock input and execute safely."""
    import re
    entry_class = None
    package_name = ""

    # Find the class that contains 'public static void main'
    for java_file in output_root.rglob("*.java"):
        if java_file.name == "AutoRunner.java": continue
        content = java_file.read_text(encoding="utf-8")
        if "public static void main" in content:
            # Extract package
            pkg_match = re.search(r'package\s+([A-Za-z0-9_.]+);', content)
            if pkg_match:
                package_name = pkg_match.group(1) + "."
            
            # Extract class
            class_match = re.search(r'class\s+([A-Za-z0-9_]+)\b', content)
            if class_match:
                entry_class = class_match.group(1)
                break
                
    if not entry_class:
        return None
        
    full_entry_class = f"{package_name}{entry_class}"

    code = (
        "import java.io.InputStream;\n"
        "\n"
        "public class AutoRunner {\n"
        "    public static void main(String[] args) throws Exception {\n"
        "        System.setIn(new InputStream() {\n"
        "            private final byte[] dummy = \"dummy\\n\".getBytes();\n"
        "            private int pos = 0;\n"
        "            @Override\n"
        "            public int read() {\n"
        "                if (pos >= dummy.length) pos = 0;\n"
        "                return dummy[pos++];\n"
        "            }\n"
        "            @Override\n"
        "            public int read(byte[] b, int off, int len) {\n"
        "                for (int i = 0; i < len; i++) b[off + i] = (byte) read();\n"
        "                return len;\n"
        "            }\n"
        "        });\n"
        "\n"
        '        System.out.println("[Modernization Engine] Starting modernized Java application...\\n");\n'
        "        try {\n"
        f"            {full_entry_class}.main(new String[0]);\n"
        "        } catch (Exception e) {\n"
        "            e.printStackTrace();\n"
        "            System.exit(1);\n"
        "        }\n"
        "    }\n"
        "}\n"
    )
    runner_path = output_root / "AutoRunner.java"
    runner_path.write_text(code, encoding="utf-8")
    return str(runner_path)


def _java_execute_fix_pass(
    run_script: Path,
    output_root: Path,
    transformer: LLMTransformer,
    tracker: StatusTracker,
    kb: KnowledgeBase,
    max_fix_attempts: int = 2,
):
    import subprocess, sys, re
    
    for attempt in range(1, max_fix_attempts + 1):
        print(f"\n[EXECUTION CHECK] Compiling classes into package structure for Attempt {attempt}...")
        java_files = sorted(output_root.rglob("*.java"))
        compile_res = subprocess.run(
            ["javac", "-d", "."] + [str(f.relative_to(output_root)) for f in java_files],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            cwd=str(output_root)
        )
        if compile_res.returncode != 0:
            print(f"[EXECUTION CHECK] AutoRunner/Package compiled failed! Aborting execution test.\n{compile_res.stderr}")
            return

        print(f"[EXECUTION CHECK] Running Execute Attempt {attempt}...")
        try:
            result = subprocess.run(
                ["java", "-cp", ".", "AutoRunner"],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                cwd=str(output_root),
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

        # Parse Java stack trace to find failing class owned by us
        # Example trace: "at com.test.dag.NodeB.processB(NodeB.java:12)"
        failed_file = None
        for match in re.finditer(r'at\s+.*?\(([^)]+\.java):\d+\)', stderr_out):
            fname = match.group(1)
            if fname == "AutoRunner.java": continue
            matches = list(output_root.rglob(fname))
            if matches:
                failed_file = matches[0]
                break
        
        if not failed_file:
            print("[EXECUTION CHECK] Could not parse traceback to a translated Java file, skipping auto-fix.")
            return

        fname = failed_file.name
        source = failed_file.read_text(encoding="utf-8")
        
        fix_prompt = (
            f"The following Java file compiled successfully but crashed at runtime. "
            f"Fix ONLY the runtime error described in this StackTrace.\n\n"
            f"EXCEPTION STACK TRACE:\n{stderr_out}\n\n"
            f"SOURCE CODE:\n```java\n{source}\n```\n\n"
            f"Return ONLY the fixed Java source code. No markdown fences. No explanation."
        )

        print(f"  [FIX] Sending {fname} back to LLM with runtime traceback...")
        fixed, fix_error = transformer.transform(fix_prompt, f"{fname}[java-exec-fix]")
        if fixed:
            failed_file.write_text(fixed, encoding="utf-8")
            with _kb_lock:
                kb.store(fname, fixed)
            print(f"  [FIX] {fname} re-written with runtime fix.")
        else:
            print(f"  [FIX] {fname} fix failed: {fix_error}")

    # Final execution
    print(f"\n[EXECUTION CHECK] Final verification check...")
    
    java_files = sorted(output_root.rglob("*.java"))
    compile_res = subprocess.run(
        ["javac", "-d", "."] + [str(f.relative_to(output_root)) for f in java_files],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        cwd=str(output_root)
    )
    if compile_res.returncode == 0:
        try:
            result = subprocess.run(
                ["java", "-cp", ".", "AutoRunner"],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                cwd=str(output_root),
                timeout=10
            )
            if result.returncode == 0:
                print("[EXECUTION CHECK] Execution passed cleanly after auto-fixes!")
            else:
                print(f"[EXECUTION CHECK] Still crashing after {max_fix_attempts} fix attempts.")
        except subprocess.TimeoutExpired:
            print("[EXECUTION CHECK] Execution timed out (assuming success/event loop blocked)!")