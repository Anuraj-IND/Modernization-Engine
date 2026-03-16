
import ast
import re
from pathlib import Path

class ProjectValidator:
    def __init__(self, output_root: str, project_classes: set[str] = None):
        self.root = Path(output_root)
        self.global_rename_map = {}

    def validate_and_fix(self) -> list[str]:
        py_files = list(self.root.glob("*.py"))
        (self.root / "__init__.py").touch(exist_ok=True)

        # PASS 1: Build a global map across the whole project
        for file in py_files:
            if file.name == "__init__.py": continue
            self._collect_all_methods(file)

        # PASS 2: Apply fixes to every file using the global map
        for file in py_files:
            if file.name == "__init__.py": continue
            self._apply_fixes(file)

        return [f"Auto-refactored {len(self.global_rename_map)} unique methods to snake_case across project."]

    def _collect_all_methods(self, file: Path):
        try:
            tree = ast.parse(file.read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef):
                    name = node.name
                    if name.startswith("__") or name == "main": continue
                    if any(c.isupper() for c in name):
                        snake = self._to_snake(name)
                        if name != snake:
                            self.global_rename_map[name] = snake
        except: pass

    def _apply_fixes(self, file: Path):
        source = file.read_text()
        source = self._remove_self_imports(file, source)
        try:
            tree = ast.parse(source)
            transformer = MethodRenamer(self.global_rename_map)
            new_tree = transformer.visit(tree)
            ast.fix_missing_locations(new_tree)
            
            new_source = ast.unparse(new_tree)
            new_source = self._inject_thread_import(new_source, new_tree)
            file.write_text(new_source)
        except: pass

    def _to_snake(self, name: str) -> str:
        s1 = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", name)
        return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s1).lower()

    def _remove_self_imports(self, file: Path, source: str) -> str:
        module_name = file.stem
        forbidden = f"from .{module_name} import {module_name}"
        return source.replace(forbidden, "")

    def _inject_thread_import(self, source: str, tree: ast.AST) -> str:
        uses_thread = any(isinstance(n, ast.Name) and n.id == "Thread" for n in ast.walk(tree))
        if uses_thread and "from threading import Thread" not in source:
            return "from threading import Thread\n" + source
        return source

class MethodRenamer(ast.NodeTransformer):
    def __init__(self, rename_map: dict[str, str]):
        self.rename_map = rename_map

    def visit_FunctionDef(self, node: ast.FunctionDef):
        if node.name in self.rename_map:
            node.name = self.rename_map[node.name]
        return self.generic_visit(node)

    def visit_Call(self, node: ast.Call):
        if isinstance(node.func, ast.Attribute) and node.func.attr in self.rename_map:
            node.func.attr = self.rename_map[node.func.attr]
        elif isinstance(node.func, ast.Name) and node.func.id in self.rename_map:
            node.func.id = self.rename_map[node.func.id]
        return self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute):
        if node.attr in self.rename_map:
            node.attr = self.rename_map[node.attr]
        return self.generic_visit(node)


