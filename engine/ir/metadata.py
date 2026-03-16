from collections import Counter
from engine.ir.models import ProjectIR


class IRMetadataBuilder:

    def __init__(self, project_ir: ProjectIR):
        self.project_ir = project_ir

    def build(self):
        self._compute_counts()
        self._detect_entry_points()
        self._compute_language_distribution()
        self._detect_cross_language_edges()
        return self.project_ir

    # ----------------------------
    # Counts
    # ----------------------------

    def _compute_counts(self):
        self.project_ir.total_modules         = len(self.project_ir.modules)
        self.project_ir.total_procedures      = len(self.project_ir.procedures)
        self.project_ir.total_data_structures = len(self.project_ir.data_structures)
        self.project_ir.total_dependencies    = len(self.project_ir.dependencies)

    # ----------------------------
    # Entry Points
    # ----------------------------

    def _detect_entry_points(self):
        """
        Java : module that contains a procedure named 'main'
        C    : module that contains a function named 'main'
               (a C program has exactly one main() across all .c files)

        Both languages use the same detection rule — any module whose
        procedures include one named exactly 'main'.
        """
        entry_points = []

        # Pre-index: module_id → set of procedure names (faster than O(n²))
        module_procs: dict = {}
        for procedure in self.project_ir.procedures:
            module_procs.setdefault(procedure.parent_module_id, set()).add(
                procedure.name.lower()
            )

        for module in self.project_ir.modules:
            proc_names = module_procs.get(module.module_id, set())

            if "main" in proc_names:
                module.is_entry_point = True
                entry_points.append(module.module_id)

        self.project_ir.entry_points = entry_points

    # ----------------------------
    # Language Distribution
    # ----------------------------

    def _compute_language_distribution(self):
        counter = Counter(m.language.value for m in self.project_ir.modules)
        self.project_ir.language_distribution = dict(counter)

    # ----------------------------
    # Cross-Language Dependencies
    # ----------------------------

    def _detect_cross_language_edges(self):
        module_lang = {m.module_id: m.language.value for m in self.project_ir.modules}
        cross_edges = []

        for dep in self.project_ir.dependencies:
            src_lang = module_lang.get(dep.source_module_id)
            tgt_lang = module_lang.get(dep.target_module_id)

            if src_lang and tgt_lang and src_lang != tgt_lang:
                cross_edges.append({
                    "source": dep.source_module_id,
                    "target": dep.target_module_id,
                })

        self.project_ir.cross_language_edges = cross_edges