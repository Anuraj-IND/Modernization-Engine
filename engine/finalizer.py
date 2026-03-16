
import ast
import sys
import os
from pathlib import Path

class ProjectFinalizer:
    def __init__(self, output_root: str):
        self.root = Path(output_root)
        self.found_modules = set()

    def run_pass(self):
        py_files = list(self.root.glob("**/*.py"))
        for py_file in py_files:
            self._extract_imports(py_file)
        self._write_requirements()
        self._write_readme()
        return f"Phase 4 Complete: Requirements and README generated dynamically."

    def _extract_imports(self, file_path: Path):
        try:
            tree = ast.parse(file_path.read_text())
            for node in ast.walk(tree):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    module = node.names[0].name if isinstance(node, ast.Import) else node.module
                    if module:
                        self.found_modules.add(module.split('.')[0])
        except: pass

    def _get_stdlib_modules(self):
        """Safely merges builtin and stdlib names into a single set."""
        # Convert tuple and frozenset to standard sets before union
        builtins = set(sys.builtin_module_names)
        
        if hasattr(sys, 'stdlib_module_names'):
            return builtins | set(sys.stdlib_module_names)
        
        return builtins

    def _write_requirements(self):
        stdlib = self._get_stdlib_modules()
        
        # 1. Identify modules that aren't in the standard library
        external = {
            mod for mod in self.found_modules 
            if mod not in stdlib and not mod.startswith('_')
        }
        
        # 2. Subtract local modules (files produced in this run)
        local_modules = {p.stem for p in self.root.glob("*.py")}
        external = external - local_modules

        req_file = self.root / "requirements.txt"
        if external:
            req_file.write_text("\n".join(sorted(external)))
        else:
            req_file.write_text("# No external dependencies detected.\n")

    def _write_readme(self):
        readme_content = f"""# Modernized Python Project
## Environment Setup
1. `pip install -r requirements.txt` (if applicable)
2. Check `os.getenv` calls for required environment variables.
"""
        (self.root / "README.md").write_text(readme_content)
