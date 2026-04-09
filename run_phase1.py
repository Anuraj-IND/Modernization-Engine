import argparse
from engine.phase1_runner import run_phase1

def main():
    parser = argparse.ArgumentParser(description="Phase 1 — IR Extraction Pipeline")
    parser.add_argument("--repo", default="uploaded_repo/legacy_v3", help="Source repository path")
    parser.add_argument("--output", default="phase1_output_v3", help="Output directory for IR")
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("  PHASE 1 — IR EXTRACTION PIPELINE")
    print(f"  Repo:   {args.repo}")
    print(f"  Output: {args.output}")
    print("=" * 60)
    
    run_phase1(
        repo_path=args.repo,
        output_dir=args.output
    )

if __name__ == "__main__":
    main()
