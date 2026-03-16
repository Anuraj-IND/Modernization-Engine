import json
from pathlib import Path
from engine.ir.models import ProjectIR


class IRExporter:

    def __init__(self, project_ir: ProjectIR, output_dir: str):
        self.project_ir = project_ir
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def export(self):
        self._export_ir_registry()
        self._export_dependency_graph()
        self._export_metadata()

    # ----------------------------
    # IR Registry
    # ----------------------------

    def _export_ir_registry(self):
        data = {
            "modules": [m.model_dump() for m in self.project_ir.modules],
            "procedures": [p.model_dump() for p in self.project_ir.procedures],
            "data_structures": [d.model_dump() for d in self.project_ir.data_structures],
        }

        self._write_json("ir_registry.json", data)

    # ----------------------------
    # Dependency Graph
    # ----------------------------

    def _export_dependency_graph(self):
        data = {
            "dependencies": [d.model_dump() for d in self.project_ir.dependencies],
            "call_edges": [c.model_dump() for c in self.project_ir.call_edges],
        }

        self._write_json("dependency_graph.json", data)

    # ----------------------------
    # Project Metadata
    # ----------------------------

    def _export_metadata(self):
        data = {
            "total_modules": getattr(self.project_ir, "total_modules", 0),
            "total_procedures": getattr(self.project_ir, "total_procedures", 0),
            "total_data_structures": getattr(self.project_ir, "total_data_structures", 0),
            "total_dependencies": getattr(self.project_ir, "total_dependencies", 0),
            "language_distribution": getattr(self.project_ir, "language_distribution", {}),
            "entry_points": getattr(self.project_ir, "entry_points", []),
            "cross_language_edges": getattr(self.project_ir, "cross_language_edges", []),
            "circular_dependencies": getattr(self.project_ir, "metadata_cycles", []),
        }

        self._write_json("project_metadata.json", data)

    # ----------------------------
    # Utility
    # ----------------------------

    def _write_json(self, filename: str, data: dict):
        file_path = self.output_dir / filename

        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)