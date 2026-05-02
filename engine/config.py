"""
Centralized configuration for the Modernization Engine.
All pipeline tunables in one place.
"""

# ── Parallel Processing ───────────────────────────────────────────────────
# Set parallel=False to process files sequentially (safer for debugging,
# lower memory, easier to trace errors).
PARALLEL = True

# Max concurrent workers when parallel=True. Keep at 2 for free-tier RPM
# safety (10-15 RPM for gemini models). Increase to 4+ if using paid tier.
MAX_WORKERS = 2

# ── Model Settings ─────────────────────────────────────────────────────────
DEFAULT_MODEL = "gemma-4-26b-a4b-it"

# Model pool for fallback rotation on 500/503/quota errors.
# On error, the engine switches to the next model in this list.
ALL_MODELS = [
    "gemma-4-26b-a4b-it",
    "gemma-4-31b-it",
]

# Direct fallback chain: if key model fails, try this value next.
FALLBACK_MODELS = {
    "gemma-4-31b-it":      "gemma-4-26b-a4b-it",
    "gemma-4-26b-a4b-it":  "gemma-4-31b-it",
}

# ── Retry & Backoff ───────────────────────────────────────────────────────
MAX_RETRIES = 8             # Per-file retry attempts before giving up
BACKOFF_CAP_SECONDS = 30    # Max wait between retries (exponential backoff cap)

# ── Batch Delays (rate-limit safety between batches) ──────────────────────
# Seconds to wait between processing batches. Set to 0 for no delay.
BATCH_DELAY_SECONDS = 12    # Safe for 10-15 RPM free tier

# ── Context Budgets ───────────────────────────────────────────────────────
# Max tokens/chars for dependency stubs injected into each prompt.
DEP_STUB_BUDGET = 3000

# Max chars for semantic context (RAG) injected into each prompt.
# These values scale based on graph position: leaf=1K, root=2K, mid=3K
SEMANTIC_RESERVE_MIN = 1000
SEMANTIC_RESERVE_MAX = 3000

# ── Chunking ──────────────────────────────────────────────────────────────
# Max chars per chunk when a file exceeds the context budget.
# Files larger than this are split at method boundaries.
FILE_RESERVE = 12000        # ~3000 Java LOC per file

# ── Framework Detection ──────────────────────────────────────────────────
# If True, detect web frameworks (Servlet, Spring) and bypass 1:1 skeleton.
WEB_FRAMEWORK_DETECTION = True

# Python web framework to target when abandoning Java web frameworks.
# Options: "fastapi" (default), "flask", "starlette"
PYTHON_WEB_TARGET = "fastapi"
