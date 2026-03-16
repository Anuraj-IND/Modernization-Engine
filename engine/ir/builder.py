from typing import List, Dict
from uuid import uuid5, NAMESPACE_DNS

from engine.ir.models import (
    ProjectIR, Module, Procedure, DataStructure,
    DataField, Dependency, CallEdge, Language, DependencyType,
)


class IRBuilder:

    def __init__(self):
        self.project_ir = ProjectIR()

    def build(self, java_data: List[Dict]) -> ProjectIR:
        self._process_java(java_data)
        return self.project_ir

    def _process_java(self, java_data: List[Dict]):
        for file_data in java_data:
            file_path = file_data["file_path"]
            imports   = file_data.get("imports", [])

            for cls in file_data.get("classes", []):
                module_id = self._generate_id(file_path + cls["class_name"])

                self.project_ir.modules.append(Module(
                    module_id = module_id,
                    name      = cls["class_name"],
                    file_path = file_path,
                    language  = Language.JAVA,
                ))

                for imp in imports:
                    imported_class = imp.split(".")[-1]
                    self.project_ir.dependencies.append(Dependency(
                        source_module_id = module_id,
                        target_module_id = imported_class,
                        dependency_type  = DependencyType.IMPORT,
                    ))

                for field in cls.get("fields", []):
                    ds_id = self._generate_id(module_id + field["name"])
                    self.project_ir.data_structures.append(DataStructure(
                        structure_id     = ds_id,
                        name             = field["name"],
                        parent_module_id = module_id,
                        fields           = [DataField(name=field["name"], data_type=field.get("type"))],
                    ))

                for method in cls.get("methods", []):
                    proc_id = self._generate_id(module_id + method["method_name"])
                    self.project_ir.procedures.append(Procedure(
                        procedure_id     = proc_id,
                        name             = method["method_name"],
                        parent_module_id = module_id,
                        parameters       = method.get("parameters", []),
                        return_type      = method.get("return_type"),
                        source_file      = file_path,
                    ))

                    for call in method.get("calls", []):
                        self.project_ir.call_edges.append(CallEdge(
                            caller_procedure_id = proc_id,
                            callee_procedure_id = call,
                        ))

    def _generate_id(self, seed: str) -> str:
        return str(uuid5(NAMESPACE_DNS, seed))