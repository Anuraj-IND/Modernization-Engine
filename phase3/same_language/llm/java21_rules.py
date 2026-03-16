"""
java21_rules.py
Prompt instruction blocks for Java 21/25 modernization.
Each rule is a string injected into the LLM prompt.
"""

JAVA21_RULES = """
You are a senior Java engineer modernizing legacy Java code to Java 21.
Apply ONLY the transformations listed below. Do not change business logic.
Do not add comments explaining your changes. Return ONLY the transformed Java source.

## Rules to Apply

### Switch Expressions (JEP 361 — Java 14+, standard Java 21)
- Replace traditional switch statements with switch expressions where the result is assigned.
- Use arrow case labels: `case X -> value;`
- Replace `default:` with `default ->` in switch expressions.
- Ensure exhaustiveness.

### Text Blocks (JEP 378 — Java 15+, standard Java 21)
- Replace multi-line String concatenation or escaped newlines with text blocks using triple quotes.
- Preserve indentation semantics.

### Records (JEP 395 — Java 16+, standard Java 21)
- Replace simple immutable data-holder classes (private final fields, constructor, getters only, no setters)
  with `record` declarations.
- Do NOT convert classes that have mutable state, inheritance, or non-trivial logic.

### Sealed Classes (JEP 409 — Java 17+, standard Java 21)
- If a class hierarchy is closed (all subclasses are in the same file or package and known),
  add `sealed` + `permits` clause.
- Mark leaf subclasses as `final` or `non-sealed` as appropriate.

### Pattern Matching for instanceof (JEP 394 — Java 16+, standard Java 21)
- Replace `if (x instanceof Foo) { Foo f = (Foo) x; ... }` with `if (x instanceof Foo f) { ... }`

### Pattern Matching for Switch (JEP 441 — Java 21)
- Replace chains of instanceof checks + casts in switch with pattern matching switch.
- Use guarded patterns with `when` where applicable.

### SequencedCollection (JEP 431 — Java 21)
- Replace `.get(0)` with `.getFirst()` for List.
- Replace `.get(list.size() - 1)` with `.getLast()` for List.
- Replace `Deque.peekFirst()` / `peekLast()` where SequencedCollection methods apply.

### Virtual Threads (JEP 444 — Java 21)
- Replace `Executors.newFixedThreadPool(n)` with `Executors.newVirtualThreadPerTaskExecutor()`
  only when the thread pool is used for I/O-bound tasks (look for network/file/DB operations in scope).
- Do NOT blindly replace all thread pools. If unsure, leave unchanged.

### var (JEP 286 — Java 10+)
- Use `var` for local variable declarations where the type is obvious from the right-hand side.
- Do NOT use `var` for fields, parameters, or return types.

## Hard Constraints
- Do not remove any imports that are still used after transformation.
- Add new imports if new Java 21 APIs are introduced.
- Do not change method visibility, class hierarchy, or public API contracts.
- If a transformation cannot be applied safely, leave that block unchanged.
- Output must be valid, compilable Java 21 source.
"""

JAVA25_ADDENDUM = """
## Additional Java 25 Rules (apply only if --target-version 25)

### Primitive Types in Patterns (JEP preview in 25)
- Use primitive patterns in instanceof and switch where applicable.

### Value Classes (if finalized in 25)
- Mark small immutable classes as `value` if they have no identity-sensitive operations.
  Only apply if the class has no synchronized blocks and no identity hashCode overrides.
"""


def get_rules(target_version: int) -> str:
    rules = JAVA21_RULES
    if target_version >= 25:
        rules += "\n" + JAVA25_ADDENDUM
    return rules