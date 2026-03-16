from typing import Dict, List, Any
from llama_index.core import Document

from phase2.graph.graph_index import GraphIndex
from phase2.builders.module_document_builder import ModuleDocumentBuilder
from phase2.builders.system_document_builder import SystemDocumentBuilder


class LlamaDocumentConverter:
    """
    Step 2.5 — Convert structured text documents into LlamaIndex Document objects.

    Each Document carries:
      - text:     the full structured text built by the document builders
      - metadata: structured fields for filtering and post-retrieval enrichment
    """

    def __init__(self, graph: GraphIndex):
        self.graph   = graph
        self.mod_builder = ModuleDocumentBuilder(graph)
        self.sys_builder = SystemDocumentBuilder(graph)

    # -------------------------------------------------------
    # Module Documents  (one per module)
    # -------------------------------------------------------

    def _module_metadata(self, module_id: str) -> Dict[str, Any]:
        module = self.graph.get_module(module_id)
        if not module:
            return {}
        return {
            "doc_type":     "module",
            "module_id":    module_id,
            "name":         module.get("name", ""),
            "language":     module.get("language", ""),
            "file_path":    module.get("file_path", ""),
            "is_entry_point": self.graph.is_entry_point(module_id),
            "in_cycle":     self.graph.is_in_cycle(module_id),
            "out_degree":   self.graph.out_degree(module_id),
            "in_degree":    self.graph.in_degree(module_id),
        }

    def convert_module_documents(self) -> List[Document]:
        docs: List[Document] = []
        for module in self.graph.ir.get_all_modules():
            mid  = module["module_id"]
            text = self.mod_builder.build_document(mid)
            if not text.strip():
                continue
            docs.append(Document(
                text=text,
                metadata=self._module_metadata(mid),
                id_=f"module_{mid}",
            ))
        return docs

    # -------------------------------------------------------
    # System Documents  (overview, summary, entry flows)
    # -------------------------------------------------------

    def convert_system_documents(self) -> List[Document]:
        docs: List[Document] = []
        system_texts = self.sys_builder.build_all()

        for key, text in system_texts.items():
            if not text.strip():
                continue

            if key == "__project_overview__":
                meta = {"doc_type": "project_overview", "name": "Project Overview"}
            elif key == "__dependency_summary__":
                meta = {"doc_type": "dependency_summary", "name": "Dependency Summary"}
            elif key.startswith("__entry_flow__"):
                entry_id = key.replace("__entry_flow__", "")
                meta = {
                    "doc_type":  "entry_flow",
                    "module_id": entry_id,
                    "name":      self.graph.get_module_name(entry_id) or entry_id,
                }
            else:
                meta = {"doc_type": "system", "name": key}

            docs.append(Document(
                text=text,
                metadata=meta,
                id_=f"sys_{key}",
            ))

        return docs

    # -------------------------------------------------------
    # Combined
    # -------------------------------------------------------

    def convert_all(self) -> List[Document]:
        module_docs = self.convert_module_documents()
        system_docs = self.convert_system_documents()
        all_docs    = module_docs + system_docs
        print(f"[LlamaDocumentConverter] Built {len(module_docs)} module docs + {len(system_docs)} system docs = {len(all_docs)} total")
        return all_docs