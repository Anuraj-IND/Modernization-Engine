import argparse
import json
from pathlib import Path
from engine.validator import ProjectValidator  # New Import

CASE1_VERSIONS  = {8, 11, 17}
CASE2A_VERSIONS = {21, 22, 25}

def main():
    parser = argparse.ArgumentParser(
        description="Phase 3 — Code Modernisation Engine",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument("--repo", default=None,
        help="Path to source repository (required unless --memory-only)")
    parser.add_argument("--output", default="phase3_output",
        help="Output directory for transformed files (default: phase3_output)")
    parser.add_argument("--phase1", default="phase1_output",
        help="Phase 1 output directory (default: phase1_output)")

    parser.add_argument("--target-java", type=int, default=None,
        choices=sorted(CASE1_VERSIONS | CASE2A_VERSIONS),
        help="Target Java version. 8/11/17 = mechanical rules. 21/22/25 = LLM pipeline.")

    parser.add_argument("--source", choices=["java"], default=None,
        help="Source language for cross-language translation")
    parser.add_argument("--target", choices=["python"], default=None,
        help="Target language for cross-language translation")

    parser.add_argument("--model", default="gemma-4-31b-it",
        help="Model name for LLM cases (default: gemma-4-31b-it)")

    parser.add_argument("--retry-failed", action="store_true",
        help="Reset needs_revision and blocked files to pending and retry them.")

    parser.add_argument("--reindex", action="store_true",
        help="After transformation, run Phase 1 on the output to produce "
             "a queryable IR stored in <output>/phase1_ir/. ")

    parser.add_argument("--memory-only", action="store_true",
        help="Only generate PROJECT_MEMORY.md, skip code transformation")
    parser.add_argument("--dry-run", action="store_true",
        help="Show what would be transformed without writing files (Case 1 only)")

    args = parser.parse_args()

    if args.memory_only:
        _run_memory_only(args.phase1)
        return

    if not args.repo:
        parser.error("--repo is required unless using --memory-only")

    if args.source and args.target:
        if args.dry_run:
            parser.error("--dry-run is not supported for cross-language cases")
        _run_case2b(args)
        if args.reindex:
            _run_reindex(args.output)
        return

    target_java = args.target_java if args.target_java is not None else 17

    if target_java in CASE1_VERSIONS:
        _run_case1(args, target_java)
    elif target_java in CASE2A_VERSIONS:
        _run_case2a(args, target_java)
    else:
        parser.error(f"Unrecognised --target-java value: {target_java}")

    if args.reindex:
        _run_reindex(args.output)


def _run_case1(args, target_java: int):
    from phase3.phase3_runner import Phase3Runner
    runner = Phase3Runner(
        repo_path=args.repo, output_dir=args.output,
        phase1_dir=args.phase1, target_java=target_java, dry_run=args.dry_run,
    )
    runner.run()


def _run_case2a(args, target_java: int):
    from phase3.same_language.phase3_case2a_runner import run_case2a
    run_case2a(
        source_root=Path(args.repo),
        output_root=Path(args.output),
        phase1_output=Path(args.phase1),
        target_version=target_java,
        gemma_model=args.model,
        retry_failed=args.retry_failed,
    )


def _run_case2b(args):
    from phase3.cross_language.java_to_python.phase3_case2b_runner import run_case2b
    
    # 1. Primary Translation Pass
    run_case2b(
        source_root=Path(args.repo),
        output_root=Path(args.output),
        phase1_output=Path(args.phase1),
        gemma_model=args.model,
    )

    # 2. Phase 3.5: Structural Integrity Pass (Deterministic Fixes)
    print("\n[Phase 3.5] Running Structural Integrity Pass...")
    
    # Extract project class names from IR to help validator identify internal refs
    ir_path = Path(args.phase1) / "ir_registry.json"
    project_classes = set()
    if ir_path.exists():
        with open(ir_path, 'r') as f:
            data = json.load(f)
            project_classes = {m['name'] for m in data.get('modules', [])}

    validator = ProjectValidator(args.output, project_classes)
    validation_errors = validator.validate_and_fix()

    if validation_errors:
        print("  Validation findings:")
        for err in validation_errors:
            print(f"    - {err}")
    else:
        print("  Structural integrity verified. No major issues found.")


def _run_reindex(output_dir: str):
    from engine.phase1_runner import run_phase1
    transformed_root = Path(output_dir)
    ir_output = transformed_root / "phase1_ir"
    run_phase1(repo_path=str(transformed_root), output_dir=str(ir_output))


def _run_memory_only(phase1_dir: str):
    print(f"[Memory] Generating PROJECT_MEMORY.md from {phase1_dir} ...")


if __name__ == "__main__":
    main()