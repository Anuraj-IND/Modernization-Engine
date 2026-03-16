import json
from pathlib import Path
from typing import Dict, List, Any, Optional


class IRLoader:
    """
    Loads and indexes IR Registry produced by Phase 1.
    Provides fast lookup by id, name, and language for all entity types.
    """

    def __init__(self, ir_path: str):
        self.ir_path = Path(ir_path)

        if not self.ir_path.exists():
            raise FileNotFoundError(f"IR file not found: {self.ir_path}")

        self.raw_data        = self._load_json()
        self.modules         = self.raw_data.get("modules", [])
        self.procedures      = self.raw_data.get("procedures", [])
        self.data_structures = self.raw_data.get("data_structures", [])

        # Module indexes
        self.module_by_id:        Dict[str, Dict[str, Any]] = {}
        self.module_by_name:      Dict[str, Dict[str, Any]] = {}
        self.modules_by_language: Dict[str, List[Dict[str, Any]]] = {}

        # Procedure indexes
        self.procedure_by_id:          Dict[str, Dict[str, Any]] = {}
        self.procedures_by_module:     Dict[str, List[Dict[str, Any]]] = {}

        # Data structure indexes
        self.data_structure_by_id:     Dict[str, Dict[str, Any]] = {}
        self.data_structures_by_module: Dict[str, List[Dict[str, Any]]] = {}

        self._build_indexes()

    # ─── Internal ─────────────────────────────────────────────────────────────

    def _load_json(self) -> Dict[str, Any]:
        with open(self.ir_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _build_indexes(self):
        for module in self.modules:
            mid  = module.get("module_id")
            name = module.get("name")
            lang = module.get("language")
            if not mid or not name:
                continue
            self.module_by_id[mid]   = module
            self.module_by_name[name] = module
            if lang:
                self.modules_by_language.setdefault(lang, []).append(module)

        for proc in self.procedures:
            pid = proc.get("procedure_id")
            mid = proc.get("parent_module_id")
            if pid:
                self.procedure_by_id[pid] = proc
            if mid:
                self.procedures_by_module.setdefault(mid, []).append(proc)

        for ds in self.data_structures:
            sid = ds.get("structure_id")
            mid = ds.get("parent_module_id")
            if sid:
                self.data_structure_by_id[sid] = ds
            if mid:
                self.data_structures_by_module.setdefault(mid, []).append(ds)

    # ─── Module API ───────────────────────────────────────────────────────────

    def get_all_modules(self) -> List[Dict[str, Any]]:
        return self.modules

    def get_module_by_id(self, module_id: str) -> Optional[Dict[str, Any]]:
        return self.module_by_id.get(module_id)

    def get_module_by_name(self, name: str) -> Optional[Dict[str, Any]]:
        return self.module_by_name.get(name)

    def get_modules_by_language(self, language: str) -> List[Dict[str, Any]]:
        return self.modules_by_language.get(language, [])

    def get_entry_points(self) -> List[Dict[str, Any]]:
        return [m for m in self.modules if m.get("is_entry_point")]

    # ─── Procedure API ────────────────────────────────────────────────────────

    def get_all_procedures(self) -> List[Dict[str, Any]]:
        return self.procedures

    def get_procedure_by_id(self, procedure_id: str) -> Optional[Dict[str, Any]]:
        return self.procedure_by_id.get(procedure_id)

    def get_procedures_for_module(self, module_id: str) -> List[Dict[str, Any]]:
        return self.procedures_by_module.get(module_id, [])

    # ─── Data Structure API ───────────────────────────────────────────────────

    def get_all_data_structures(self) -> List[Dict[str, Any]]:
        return self.data_structures

    def get_data_structure_by_id(self, structure_id: str) -> Optional[Dict[str, Any]]:
        return self.data_structure_by_id.get(structure_id)

    def get_data_structures_for_module(self, module_id: str) -> List[Dict[str, Any]]:
        return self.data_structures_by_module.get(module_id, [])

    # ─── Stats ────────────────────────────────────────────────────────────────

    def stats(self) -> Dict[str, Any]:
        return {
            "total_modules":         len(self.modules),
            "total_procedures":      len(self.procedures),
            "total_data_structures": len(self.data_structures),
            "languages":             list(self.modules_by_language.keys()),
        }