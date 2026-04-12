"""
ui_screening.py — Pre-LLM screening for dead Java GUI frameworks.

Detects files that are 100% UI-bound (java.applet, java.awt, javax.swing, javafx)
with zero business logic. These files are skipped from LLM processing entirely,
saving 100% of API cost and latency for dead UI files.

Detection strategy (method-level sweep):
1. Has dead UI imports -> candidate for screening
2. Has business logic signals (File, Connection, calculate, etc.) -> SALVAGE, send to LLM
3. ALL methods are UI lifecycle (paint, repaint, init, mouseClicked, etc.) -> PURE UI, skip
4. Mix of UI + business methods -> send to LLM (postprocessor strips UI methods)
"""

import re
from pathlib import Path


# Dead GUI framework imports — triggers screening
DEAD_UI_IMPORTS = re.compile(
    r'import\s+(java\.(awt|applet)|javax\.swing|javafx\.|sun\.awt)\.',
    re.MULTILINE
)

# Business logic signals — if present, file is salvageable
BUSINESS_LOGIC_SIGNALS = re.compile(
    r'(Connection|ResultSet|PreparedStatement|File|InputStream|OutputStream|'
    r'HttpClient|Thread|ExecutorService|calculate|compute|process|validate|'
    r'parse|transform|serialize|encrypt|decrypt|query|insert|update|delete|'
    r'authenticate|authorize|sendEmail|generateReport|export|import)',
    re.IGNORECASE
)

# UI lifecycle / event method patterns
UI_LIFECYCLE_METHODS = re.compile(
    r'(void\s+(paint|repaint|init|start|stop|destroy|mouseClicked|'
    r'mousePressed|actionPerformed|keyPressed|update|mouseReleased|'
    r'mouseEntered|mouseExited|mouseMoved|mouseDragged|'
    r'keyReleased|keyTyped|windowClosing|windowOpened|'
    r'focusGained|focusLost|componentResized)\s*\()'
)

# Known GUI base classes
GUI_BASE_CLASSES = (
    "Applet", "JApplet", "Frame", "JFrame", "Panel", "JPanel",
    "Dialog", "JDialog", "Window", "JWindow", "Canvas",
)


def _is_pure_ui_file(java_source: str) -> bool:
    """
    Return True if the file is 100% UI-bound with NO business logic.

    Safety: a class can `implements ActionListener` AND contain DB logic.
    Only skip if ALL methods are UI lifecycle methods.
    """
    # No dead UI imports -> not a UI file
    if not DEAD_UI_IMPORTS.search(java_source):
        return False

    # Has business logic signals -> salvageable, send to LLM
    if BUSINESS_LOGIC_SIGNALS.search(java_source):
        return False

    # Find all methods
    all_methods = re.findall(
        r'(?:public|private|protected)\s+(?:static\s+)?(?:\w+(?:<[^>]+>)?(?:\[\])?)\s+(\w+)\s*\(',
        java_source
    )
    if not all_methods:
        # No methods at all — if it has GUI imports, it's pure UI
        return True

    # Check if ANY method is NOT a UI lifecycle method
    UI_METHOD_NAMES = [
        "paint", "repaint", "init", "start", "stop", "destroy",
        "mouseClicked", "mousePressed", "actionPerformed", "keyPressed",
        "update", "mouseReleased", "mouseEntered", "mouseExited",
        "mouseMoved", "mouseDragged", "keyReleased", "keyTyped",
        "windowClosing", "windowOpened", "focusGained", "focusLost",
        "componentResized"
    ]
    ui_pattern = re.compile(r'\b(' + '|'.join(UI_METHOD_NAMES) + r')\b')
    non_ui_methods = [m for m in all_methods if not ui_pattern.search(m)]

    return len(non_ui_methods) == 0


def generate_ui_placeholder(output_root: Path, source_path: Path, source_root: Path) -> Path:
    """
    Generate a placeholder file for a pure-UI Java file.
    Returns the path to the placeholder file.
    """
    out_path = output_root / source_path.relative_to(source_root).with_suffix(".py")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        "# [MODERNIZATION ENGINE]: File omitted. Pure UI class removed during backend extraction.\n",
        encoding="utf-8"
    )
    return out_path


def _has_gui_inheritance(java_source: str) -> bool:
    """Check if a class extends a GUI base class."""
    for base in GUI_BASE_CLASSES:
        if re.search(rf'\b(?:class\s+\w+\s+extends\s+|implements\s+.*\b){base}\b', java_source):
            return True
        if re.search(rf'class\s+\w+\s*\(\s*{base}\s*\)', java_source):
            return True
    return False
