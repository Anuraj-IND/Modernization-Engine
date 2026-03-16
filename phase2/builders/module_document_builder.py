from typing import Dict
from phase2.graph.graph_index import GraphIndex


class ModuleDocumentBuilder:
    """
    Builds one rich structured text document per module.
    These documents are what gets embedded into the vector index.
    Each document is an architectural summary, not raw source code.
    """

    def __init__(self, graph: GraphIndex):
        self.graph = graph

    def build_document(self, module_id: str) -> str:
        module = self.graph.get_module(module_id)
        if not module:
            return ""

        name      = module.get("name", "unknown")
        language  = module.get("language", "unknown")
        file_path = module.get("file_path", "unknown")

        # Use IR loader indexes — module dict's own lists are always []
        procedures      = self.graph.ir.get_procedures_for_module(module_id)
        data_structures = self.graph.ir.get_data_structures_for_module(module_id)

        callers    = self.graph.get_callers(module_id)
        callees    = self.graph.get_callees(module_id)
        is_entry   = self.graph.is_entry_point(module_id)
        in_cycle   = self.graph.is_in_cycle(module_id)
        cycle      = self.graph.get_cycle_cluster(module_id)

        cross_targets = self.graph.get_cross_lang_targets(module_id)
        cross_callers = self.graph.get_cross_lang_callers(module_id)

        doc = []
        doc.append(f"Module: {name}")
        doc.append(f"Language: {language.upper() if language else 'UNKNOWN'}")
        doc.append(f"File Path: {file_path}")
        doc.append("")

        doc.append(f"Entry Point: {is_entry}")
        doc.append(f"Part of Circular Dependency: {in_cycle}")
        if in_cycle and cycle:
            cluster_names = [
                self.graph.get_module_name(mid) or mid
                for mid in cycle
                if mid != module_id
            ]
            doc.append(f"  Cycle Members: {', '.join(cluster_names)}")
        doc.append("")

        # Procedures
        doc.append("Procedures / Paragraphs:")
        if procedures:
            for p in procedures:
                pname  = p.get("name", "unknown")
                params = p.get("parameters", [])
                rtype  = p.get("return_type", "")
                sig = f"  - {pname}"
                if params:
                    sig += f"({', '.join(params)})"
                if rtype:
                    sig += f" → {rtype}"
                doc.append(sig)
        else:
            doc.append("  - None detected")
        doc.append("")

        # Data structures
        doc.append("Data Structures:")
        if data_structures:
            for d in data_structures:
                doc.append(f"  - {d.get('name', 'unknown')}")
                # COBOL fields live inside metadata.fields
                nested = d.get("metadata", {}).get("fields", []) or d.get("fields", [])
                for field in nested:
                    fname  = field.get("name", "?")
                    pic    = field.get("pic") or field.get("data_type", "")
                    usage  = field.get("usage", "")
                    detail = (f" PIC {pic}" if pic else "") + (f" {usage}" if usage else "")
                    doc.append(f"      • {fname}{detail}")
        else:
            doc.append("  - None detected")
        doc.append("")

        # Outbound calls
        doc.append("Calls / Depends On (internal):")
        if callees:
            for target_id in callees:
                target_name = self.graph.get_module_name(target_id) or target_id
                target_lang = self.graph.get_module_language(target_id) or ""
                doc.append(f"  - {target_name} [{target_lang.upper()}]")
        else:
            doc.append("  - None")
        doc.append("")

        # Inbound callers
        doc.append("Called By:")
        if callers:
            for source_id in callers:
                source_name = self.graph.get_module_name(source_id) or source_id
                source_lang = self.graph.get_module_language(source_id) or ""
                doc.append(f"  - {source_name} [{source_lang.upper()}]")
        else:
            doc.append("  - None")
        doc.append("")

        # Cross-language bridges
        doc.append("Cross-Language Links:")
        if cross_targets:
            for tid in cross_targets:
                tname = self.graph.get_module_name(tid) or tid
                tlang = self.graph.get_module_language(tid) or "?"
                doc.append(f"  → {tlang.upper()}: {tname}")
        if cross_callers:
            for cid in cross_callers:
                cname = self.graph.get_module_name(cid) or cid
                clang = self.graph.get_module_language(cid) or "?"
                doc.append(f"  ← {clang.upper()}: {cname}")
        if not cross_targets and not cross_callers:
            doc.append("  - None")
        doc.append("")

        return "\n".join(doc)

    def build_all_documents(self) -> Dict[str, str]:
        """Returns {module_id: document_text} for every module."""
        documents = {}
        for module in self.graph.ir.get_all_modules():
            mid = module["module_id"]
            documents[mid] = self.build_document(mid)
        return documents