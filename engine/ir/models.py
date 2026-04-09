from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from enum import Enum


class Language(str, Enum):
    JAVA = "java"


class DependencyType(str, Enum):
    IMPORT   = "import"    # Java import
    INCLUDE  = "include"   # kept for resolver compatibility
    CALL     = "call"      # cross-module call
    EXTERNAL = "external"  # stdlib / unresolved


class Dependency(BaseModel):
    source_module_id: str
    target_module_id: str
    dependency_type:  DependencyType


class CallEdge(BaseModel):
    caller_procedure_id: str
    callee_procedure_id: str


class DataField(BaseModel):
    name:      str
    data_type: Optional[str] = None


class DataStructure(BaseModel):
    structure_id:     str
    name:             str
    parent_module_id: str
    fields:           List[DataField]    = Field(default_factory=list)
    source_file:      Optional[str]      = None
    metadata:         Dict[str, Any]     = Field(default_factory=dict)


class Procedure(BaseModel):
    procedure_id:     str
    name:             str
    parent_module_id: str
    parameters:       List[str]          = Field(default_factory=list)
    return_type:      Optional[str]      = None
    calls:            List[str]          = Field(default_factory=list)
    source_file:      str
    start_line:       Optional[int]      = None
    end_line:         Optional[int]      = None


class Module(BaseModel):
    module_id:       str
    name:            str
    file_path:       str
    language:        Language
    package_name:    Optional[str]       = None
    is_smelly:       bool                = False
    dependencies:    List[str]           = Field(default_factory=list)
    procedures:      List[str]           = Field(default_factory=list)
    data_structures: List[str]           = Field(default_factory=list)
    is_entry_point:  bool                = False


class ProjectIR(BaseModel):
    modules:         List[Module]        = Field(default_factory=list)
    procedures:      List[Procedure]     = Field(default_factory=list)
    data_structures: List[DataStructure] = Field(default_factory=list)
    dependencies:    List[Dependency]    = Field(default_factory=list)
    call_edges:      List[CallEdge]      = Field(default_factory=list)

    total_modules:          int                  = 0
    total_procedures:       int                  = 0
    total_data_structures:  int                  = 0
    total_dependencies:     int                  = 0
    language_distribution:  Dict[str, int]       = Field(default_factory=dict)
    entry_points:           List[str]            = Field(default_factory=list)
    cross_language_edges:   List[Dict[str, Any]] = Field(default_factory=list)
    metadata_cycles:        List[List[str]]      = Field(default_factory=list)