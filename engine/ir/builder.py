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
            package   = file_data.get("package")
            imports   = file_data.get("imports", [])
            classes   = file_data.get("classes", [])
            is_smelly = file_data.get("is_smelly", False)

            if not classes:
                # Absolute last resort fallback
                base_name = file_path.split("/")[-1].split("\\")[-1].replace(".java", "")
                module_id = self._generate_id(file_path + "_fallback")
                self.project_ir.modules.append(Module(
                    module_id    = module_id,
                    name         = base_name,
                    file_path    = file_path,
                    language     = Language.JAVA,
                    package_name = package,
                    is_smelly    = True, # No classes defined means it's definitely smelly
                ))
                self._add_dependencies(module_id, imports)

            for cls in classes:
                module_id = self._generate_id(file_path + cls["class_name"])

                self.project_ir.modules.append(Module(
                    module_id    = module_id,
                    name         = cls["class_name"],
                    file_path    = file_path,
                    language     = Language.JAVA,
                    package_name = package,
                    is_smelly    = is_smelly,
                ))
                self._add_dependencies(module_id, imports)

                # Process fields and methods...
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

    def _add_dependencies(self, module_id: str, imports: List[str]):
        for imp in imports:
            # We store the full import string; resolver will handle wildcard expanding or FQDN matching
            self.project_ir.dependencies.append(Dependency(
                source_module_id = module_id,
                target_module_id = imp,
                dependency_type  = DependencyType.IMPORT,
            ))

    def _generate_id(self, seed: str) -> str:
        return str(uuid5(NAMESPACE_DNS, seed))