"""
llm_transformer.py  (same_language)
"""

import re
import json

from google import genai

try:
    import tree_sitter_java
    from tree_sitter import Language, Parser
    JAVA_LANGUAGE = Language(tree_sitter_java.language())
    _TS_AVAILABLE = True
except Exception as e:
    _TS_AVAILABLE = False
    print(f"[WARNING] tree-sitter-java not available — syntax validation disabled. ({e})")

GEMMA_API_KEY  = "AIzaSyAgMkxYAl8jKEK2IWohdR8uuWlg-U4ifiE"
_genai_client  = genai.Client(api_key=GEMMA_API_KEY)
DEFAULT_MODEL  = "gemma-4-31b-it"

def call_gemma(prompt: str, model: str = DEFAULT_MODEL) -> str:
    system_rules = (
        "You are a Senior Java 21 Architect. Your goal is to evolve legacy code into modern, performance-oriented Java 21+ architecture.\n\n"
        "1. **ARCHITECTURAL EVOLUTION**: Beyond fixing syntax, modernize patterns. Use Virtual Threads (Loom) for executors, "
        "Sequenced Collections (getFirst/getLast), and Pattern Matching for switch.\n"
        "2. **STRICT COMPILATION**: If a called method declares 'throws X', propagate it or catch it. Never drop exception signatures.\n"
        "3. **SEMANTIC REDUCTIONS**: Convert POJOs to records. Refactor legacy loops into Stream API.\n"
        "4. **MODERN VISIBILITY**: Use qualified names (Outer.Nested) for cross-package visibility of nested types.\n"
        "Return ONLY the modernized Java source. No markdown. No explanation."
    )

    full_prompt = f"{system_rules}\n\n{prompt}"
    try:
        full_response = []
        for chunk in _genai_client.models.generate_content_stream(
            model=model,
            contents=full_prompt,
        ):
            if chunk.text:
                full_response.append(chunk.text)
                print(chunk.text, end="", flush=True)
        print()
        return "".join(full_response).strip()
    except Exception as e:
        raise RuntimeError(f"Gemma API failed: {e}")

def validate_java_syntax(source: str) -> tuple[bool, str]:
    if not _TS_AVAILABLE:
        return True, ""
    parser = Parser(JAVA_LANGUAGE)
    tree = parser.parse(source.encode("utf-8"))
    if tree.root_node.has_error:
        node = _find_first_error(tree.root_node)
        msg = f"Syntax error near line {node.start_point[0] + 1}" if node else "Syntax error detected"
        return False, msg
    return True, ""

def _find_first_error(node):
    if node.is_error or node.type == "ERROR":
        return node
    for child in node.children:
        result = _find_first_error(child)
        if result:
            return result
    return None

def clean_llm_output(raw: str) -> str:
    raw = raw.strip()
    # 1. Remove <think> blocks
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    
    # 2. Extract fenced code block
    fence_blocks = list(re.finditer(r"```[^\n]*\n(.*?)```", raw, flags=re.DOTALL))
    if fence_blocks:
        return fence_blocks[-1].group(1).strip()
    return raw.strip()

def extract_license_header(source: str) -> tuple[str, str]:
    stripped = source.lstrip()
    if not stripped.startswith("/*"):
        return "", source
    end_idx = stripped.find("*/")
    if end_idx == -1:
        return "", source
    header    = stripped[: end_idx + 2]
    remainder = stripped[end_idx + 2 :].lstrip("\n")
    header_lower = header.lower()
    if any(kw in header_lower for kw in ["public class", "class ", "interface ", "record ", "package ", "import "]):
        return "", source
    return header, remainder

class LLMTransformer:
    def __init__(self, model: str = DEFAULT_MODEL):
        self.model = model

    def transform(self, prompt: str, file_id: str) -> tuple[str | None, str | None]:
        for attempt in range(1, 3):
            try:
                raw = call_gemma(prompt, self.model)
            except RuntimeError as e:
                return None, str(e)

            source = clean_llm_output(raw)

            if not source:
                if attempt == 1:
                    print(f"  [WARN] Empty response for {file_id}, retrying...")
                    continue
                return None, "LLM returned empty response on both attempts."

            is_valid, error_msg = validate_java_syntax(source)
            if is_valid:
                return source, None

            print(f"  [WARN] Attempt {attempt} syntax error for {file_id}: {error_msg}")
            if attempt == 1:
                print(f"  [INFO] Retrying {file_id}...")
            else:
                return None, f"Syntax validation failed after retry: {error_msg}"

        return None, "Transformation failed after maximum retries."
