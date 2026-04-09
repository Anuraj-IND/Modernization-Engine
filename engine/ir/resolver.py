from typing import Dict, List
from collections import defaultdict

from engine.ir.models import ProjectIR, Dependency, DependencyType


class IRResolver:

    def __init__(self, project_ir: ProjectIR):
        self.project_ir = project_ir
        self.module_map:        Dict[str, str]        = {}  # module_id  → name
        self.procedure_map:     Dict[str, str]        = {}  # proc_id    → name
        self.module_name_to_id: Dict[str, str]        = {}  # name       → module_id
        self.proc_name_to_ids:  Dict[str, List[str]]  = {}  # proc_name  → [proc_ids]

    # ----------------------------
    # Public Entry
    # ----------------------------

    def resolve(self) -> ProjectIR:
        self._index_entities()
        self._resolve_dependencies()
        self._resolve_call_edges()
        self._detect_circular_dependencies()
        return self.project_ir

    # ----------------------------
    # Indexing
    # ----------------------------

    def _index_entities(self):
        # package_name -> [module_ids]
        self.package_to_modules: Dict[str, List[str]] = defaultdict(list)

        for module in self.project_ir.modules:
            self.module_map[module.module_id]    = module.name
            self.module_name_to_id[module.name]  = module.module_id
            if module.package_name:
                self.package_to_modules[module.package_name].append(module.module_id)

        for procedure in self.project_ir.procedures:
            pid  = procedure.procedure_id
            name = procedure.name
            self.procedure_map[pid] = name
            # Build reverse name → [ids] map for call edge resolution
            self.proc_name_to_ids.setdefault(name, []).append(pid)

    # ----------------------------
    # Dependency Resolution
    # ----------------------------

    def _resolve_dependencies(self):
        """
        Resolution Logic:
          1. Implicit Visibility: Link every module to its same-package siblings.
          2. Explicit Imports:
             - Wildcards (.*): Link to all modules in that package.
             - FQDN / Plain name: Resolve to specific module.
          3. Unresolved: Mark EXTERNAL.
        """
        resolved_deps = []

        # 1. Implicit Package Visibility
        for module in self.project_ir.modules:
            if module.package_name and module.package_name in self.package_to_modules:
                for sibling_id in self.package_to_modules[module.package_name]:
                    if sibling_id != module.module_id:
                        resolved_deps.append(Dependency(
                            source_module_id = module.module_id,
                            target_module_id = sibling_id,
                            dependency_type  = DependencyType.IMPORT,
                        ))

        # 2. Explicit Imports
        for dep in self.project_ir.dependencies:
            target = dep.target_module_id

            if target.endswith(".*"):
                # Wildcard: com.foo.* -> all modules in com.foo
                package_name = target[:-2]
                if package_name in self.package_to_modules:
                    for mid in self.package_to_modules[package_name]:
                        if mid != dep.source_module_id:
                            resolved_deps.append(Dependency(
                                source_module_id = dep.source_module_id,
                                target_module_id = mid,
                                dependency_type  = DependencyType.IMPORT,
                            ))
                continue

            # Specific Resolution (FQDN or Class Name)
            # Case A: Already UUID
            if target in self.module_map:
                resolved_deps.append(dep)
                continue

            # Case B: Plain Class Name or FQDN
            base_name = target.split(".")[-1]
            if base_name in self.module_name_to_id:
                dep.target_module_id = self.module_name_to_id[base_name]
                resolved_deps.append(dep)
            else:
                dep.dependency_type = DependencyType.EXTERNAL
                resolved_deps.append(dep)

        # Deduplicate edges (essential due to implicit + explicit overlap)
        seen = set()
        final_deps = []
        for d in resolved_deps:
            edge = (d.source_module_id, d.target_module_id)
            if edge not in seen:
                seen.add(edge)
                final_deps.append(d)

        self.project_ir.dependencies = final_deps

    # ----------------------------
    # Call Edge Resolution
    # ----------------------------

    def _resolve_call_edges(self):
        """
        FIX: builder.py now stores callee_procedure_id as a plain method/function
        NAME (temporary placeholder) instead of a fake UUID.

        Resolution logic:
          1. callee_procedure_id is already a known proc_id (UUID) → keep
          2. callee_procedure_id is a plain name → look up in proc_name_to_ids
             - If exactly one match → resolve to that proc_id
             - If multiple matches (overloads/same name in different classes) →
               create one edge per match (all are plausible call targets)
             - If no match → discard (stdlib / external call)
          3. caller_procedure_id must always be a known proc_id → discard if not
        """
        resolved = []

        for edge in self.project_ir.call_edges:
            # Caller must always be a real known procedure
            if edge.caller_procedure_id not in self.procedure_map:
                continue

            callee = edge.callee_procedure_id

            if callee in self.procedure_map:
                # Already a valid UUID (C intra-module edges may already be correct)
                resolved.append(edge)

            elif callee in self.proc_name_to_ids:
                # Plain name → resolve to all matching procedure IDs
                for real_id in self.proc_name_to_ids[callee]:
                    resolved.append(edge.model_copy(
                        update={"callee_procedure_id": real_id}
                    ))
            # else: external/stdlib call → discard silently

        self.project_ir.call_edges = resolved

    # ----------------------------
    # Cycle Detection (Module Level)
    # ----------------------------

    def _detect_circular_dependencies(self):
        """
        FIX: Only traverse INTERNAL edges (import / include / call) where the
        target is a real known module. Previously included EXTERNAL deps
        (stdlib, third-party) which caused false cycles.

        A dep is internal if:
          1. dependency_type is import, include, or call  (not external)
          2. target_module_id exists in module_map        (is a project file)
        """
        graph: Dict[str, List[str]] = defaultdict(list)

        for dep in self.project_ir.dependencies:
            is_internal = dep.dependency_type.value in ("import", "include", "call")
            target_known = dep.target_module_id in self.module_map

            if is_internal and target_known:
                graph[dep.source_module_id].append(dep.target_module_id)

        visited: set = set()
        stack:   set = set()
        cycles:  list = []

        def dfs(node: str, path: list):
            if node in stack:
                # Found a cycle — extract only the cycle portion of the path
                cycle_start = path.index(node)
                cycles.append(path[cycle_start:] + [node])
                return
            if node in visited:
                return

            visited.add(node)
            stack.add(node)

            for neighbor in graph.get(node, []):
                dfs(neighbor, path + [node])

            stack.remove(node)

        for module_id in list(graph.keys()):
            if module_id not in visited:
                dfs(module_id, [])

        # Deduplicate cycles (same set of nodes reported from different entry points)
        seen_sets = []
        unique_cycles = []
        for cycle in cycles:
            cycle_set = frozenset(cycle)
            if cycle_set not in seen_sets:
                seen_sets.append(cycle_set)
                unique_cycles.append(cycle)

        self.project_ir.metadata_cycles = unique_cycles