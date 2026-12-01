from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping


KG_SCHEMA_VERSION = "hls-kg-v1"


NODE_TYPES: Dict[str, Dict[str, Any]] = {
    "Kernel": {"layer": "Program", "required": ["kernel_id"]},
    "SourceFile": {"layer": "Program", "required": ["kernel_id", "file_rel"]},
    "Function": {"layer": "Program", "required": ["kernel_id", "name"]},
    "Loop": {"layer": "Program", "required": ["kernel_id", "function", "loop_key"]},
    "Array": {"layer": "Program", "required": ["kernel_id", "function", "name"]},
    "AstNode": {"layer": "Program", "required": ["kernel_id", "file_rel", "ast_type"]},
    "ArrayAccess": {"layer": "Program", "required": ["kernel_id", "function", "array_name"]},
    "Pragma": {"layer": "Program", "required": ["kernel_id", "file_rel", "line"]},
    "CallSite": {"layer": "Program", "required": ["kernel_id", "caller", "callee"]},
    "CodeSpan": {"layer": "Program", "required": ["kernel_id", "file_rel", "line_start"]},
    "Directive": {"layer": "Action", "required": ["kernel_id", "family", "target"]},
    "PragmaFamily": {"layer": "Action", "required": ["family"]},
    "InsertionSlot": {"layer": "Action", "required": ["kernel_id", "file_rel", "line"]},
    "Transformation": {"layer": "Action", "required": ["name"]},
    "DSEPoint": {"layer": "RunQoR", "required": ["kernel_id", "dsepoint_id"]},
    "Run": {"layer": "RunQoR", "required": ["kernel_id", "run_kind", "run_name"]},
    "ToolConfig": {"layer": "RunQoR", "required": ["tool", "device", "clock_period_ns"]},
    "Report": {"layer": "RunQoR", "required": ["kernel_id", "run_id", "report_type"]},
    "Metric": {"layer": "RunQoR", "required": ["run_id", "metric_name"]},
    "QoRDelta": {"layer": "RunQoR", "required": ["kernel_id", "run_id", "baseline_run_id"]},
    "VerificationStatus": {"layer": "RunQoR", "required": ["run_id", "stage"]},
    "GeneratedCandidate": {"layer": "Feedback", "required": ["kernel_id", "candidate_id"]},
    "EvidenceCard": {"layer": "Feedback", "required": ["evidence_id"]},
    "Symptom": {"layer": "Knowledge", "required": ["name"]},
    "Cause": {"layer": "Knowledge", "required": ["name"]},
    "ActionRule": {"layer": "Knowledge", "required": ["name"]},
    "ErrorPattern": {"layer": "Knowledge", "required": ["pattern"]},
    "EvidenceDoc": {"layer": "Knowledge", "required": ["source"]},
}


EDGE_TYPES: Dict[str, Dict[str, Any]] = {
    "CONTAINS": {"src": ["Kernel", "Function", "Loop"], "dst": ["SourceFile", "Function", "Loop", "Array", "CodeSpan"]},
    "AST_PARENT": {"src": ["AstNode", "Function", "Loop", "SourceFile"], "dst": ["AstNode", "Function", "Loop", "ArrayAccess", "CallSite", "Pragma"]},
    "LOOP_NESTED_IN": {"src": ["Loop"], "dst": ["Loop"]},
    "NEXT_SYNTAX": {"src": ["Pragma"], "dst": ["Function", "Loop", "Array", "AstNode"]},
    "BINDS_TO": {"src": ["Pragma"], "dst": ["Function", "Loop", "Array"]},
    "CALLS": {"src": ["Function", "CallSite"], "dst": ["Function"]},
    "READS": {"src": ["Function", "Loop", "ArrayAccess"], "dst": ["Array", "ArrayAccess"]},
    "WRITES": {"src": ["Function", "Loop", "ArrayAccess"], "dst": ["Array", "ArrayAccess"]},
    "APPLIES_TO": {"src": ["Directive"], "dst": ["Function", "Loop", "Array", "InsertionSlot"]},
    "HAS_RUN": {"src": ["DSEPoint"], "dst": ["Run"]},
    "HAS_DIRECTIVE": {"src": ["DSEPoint"], "dst": ["Directive"]},
    "OBSERVED_IN": {"src": ["Directive"], "dst": ["Run"]},
    "HAS_FAMILY": {"src": ["Directive", "InsertionSlot"], "dst": ["PragmaFamily"]},
    "GENERATES_SLOT": {"src": ["Directive", "Transformation"], "dst": ["InsertionSlot"]},
    "TARGETS": {"src": ["InsertionSlot"], "dst": ["Function", "Loop", "Array"]},
    "INSERTS_BEFORE": {"src": ["InsertionSlot"], "dst": ["CodeSpan"]},
    "HAS_METRIC": {"src": ["Run"], "dst": ["Metric"]},
    "PRODUCES_REPORT": {"src": ["Run"], "dst": ["Report"]},
    "USES_CONFIG": {"src": ["Run"], "dst": ["ToolConfig"]},
    "COMPARED_TO_BASELINE": {"src": ["Run"], "dst": ["Run"]},
    "HAS_QOR_DELTA": {"src": ["Run"], "dst": ["QoRDelta"]},
    "HAS_STATUS": {"src": ["Run"], "dst": ["VerificationStatus"]},
    "SUPPORTED_BY": {"src": ["Directive", "InsertionSlot", "ActionRule"], "dst": ["Run", "QoRDelta", "Report", "EvidenceDoc"]},
    "AFFECTS_QOR": {"src": ["Directive"], "dst": ["QoRDelta"]},
    "HAS_OBSERVED_EFFECT": {"src": ["InsertionSlot"], "dst": ["QoRDelta"]},
    "CODE_DATAFLOW_SIMILAR_TO": {"src": ["Loop", "Function"], "dst": ["Loop", "Function"]},
    "SLOT_CONTEXT_SIMILAR_TO": {"src": ["InsertionSlot"], "dst": ["InsertionSlot"]},
    "SIMILAR_SUBGRAPH_TO": {"src": ["InsertionSlot", "Function", "Loop", "Array"], "dst": ["InsertionSlot", "Function", "Loop", "Array"]},
    "STRUCTURALLY_SIMILAR_TO": {"src": ["InsertionSlot", "Function", "Loop", "Array"], "dst": ["InsertionSlot", "Function", "Loop", "Array"]},
    "ACCESS_SIMILAR_TO": {"src": ["InsertionSlot", "Function", "Loop", "Array"], "dst": ["InsertionSlot", "Function", "Loop", "Array"]},
    "PRAGMA_CONTEXT_SIMILAR_TO": {"src": ["InsertionSlot"], "dst": ["InsertionSlot"]},
    "USED_EVIDENCE": {"src": ["GeneratedCandidate"], "dst": ["EvidenceCard"]},
    "FILLED_SLOT": {"src": ["GeneratedCandidate"], "dst": ["InsertionSlot"]},
    "INSERTED": {"src": ["GeneratedCandidate"], "dst": ["Directive"]},
    "PRODUCED": {"src": ["GeneratedCandidate"], "dst": ["Run"]},
    "SYMPTOM_CAUSED_BY": {"src": ["Symptom"], "dst": ["Cause"]},
    "CAUSE_FIXED_BY": {"src": ["Cause"], "dst": ["ActionRule"]},
    "ACTION_HAS_SIDE_EFFECT": {"src": ["ActionRule"], "dst": ["Metric", "Symptom"]},
}


_SAFE_CHARS = re.compile(r"[^A-Za-z0-9_./:-]+")


def slug(value: Any) -> str:
    text = str(value or "").strip()
    text = text.replace("\\", "/")
    text = re.sub(r"\s+", "_", text)
    text = _SAFE_CHARS.sub("_", text)
    text = text.strip("_")
    return text or "unknown"


def short_hash(value: Any, n: int = 10) -> str:
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha1(data.encode("utf-8")).hexdigest()[:n]


class KGId:
    @staticmethod
    def kernel(kernel_id: str) -> str:
        return f"kernel::{slug(kernel_id)}"

    @staticmethod
    def source_file(kernel_id: str, file_rel: str) -> str:
        return f"file::{slug(kernel_id)}::{slug(file_rel)}"

    @staticmethod
    def function(kernel_id: str, name: str) -> str:
        return f"func::{slug(kernel_id)}::{slug(name)}"

    @staticmethod
    def loop(kernel_id: str, function: str, loop_key: str) -> str:
        return f"loop::{slug(kernel_id)}::{slug(function)}::{slug(loop_key)}"

    @staticmethod
    def array(kernel_id: str, function: str, name: str, scope: str = "") -> str:
        suffix = f"::{slug(scope)}" if scope else ""
        return f"array::{slug(kernel_id)}::{slug(function)}::{slug(name)}{suffix}"

    @staticmethod
    def callsite(kernel_id: str, caller: str, callee: str, file_rel: str, line: int) -> str:
        return f"call::{slug(kernel_id)}::{slug(caller)}::{slug(callee)}::{slug(file_rel)}:{int(line)}"

    @staticmethod
    def codespan(kernel_id: str, file_rel: str, line_start: int, line_end: int | None = None) -> str:
        end = int(line_end if line_end is not None else line_start)
        return f"span::{slug(kernel_id)}::{slug(file_rel)}:{int(line_start)}-{end}"

    @staticmethod
    def run(kernel_id: str, run_kind: str, run_name: str) -> str:
        return f"run::{slug(kernel_id)}::{slug(run_kind)}::{slug(run_name)}"

    @staticmethod
    def directive(run_id: str, family: str, target: str, raw: str = "") -> str:
        return f"directive::{slug(run_id)}::{slug(family)}::{slug(target)}::{short_hash(raw or target)}"

    @staticmethod
    def pragma_family(family: str) -> str:
        return f"pragma_family::{slug(str(family).lower())}"

    @staticmethod
    def slot(kernel_id: str, file_rel: str, line: int, slot_kind: str, target: str = "") -> str:
        # Several arrays can share one source line; `target` keeps their slots distinct.
        suffix = f"::{slug(target)}" if target else ""
        return f"slot::{slug(kernel_id)}::{slug(file_rel)}:{int(line)}::{slug(slot_kind)}{suffix}"

    @staticmethod
    def metric(run_id: str, metric_name: str, scope: str = "") -> str:
        suffix = f"::{slug(scope)}" if scope else ""
        return f"metric::{slug(run_id)}::{slug(metric_name)}{suffix}"

    @staticmethod
    def qor_delta(run_id: str, baseline_run_id: str) -> str:
        return f"qor_delta::{slug(run_id)}::vs::{slug(baseline_run_id)}"

    @staticmethod
    def report(run_id: str, report_type: str, path: str = "") -> str:
        return f"report::{slug(run_id)}::{slug(report_type)}::{short_hash(path)}"

    @staticmethod
    def status(run_id: str, stage: str) -> str:
        return f"status::{slug(run_id)}::{slug(stage)}"


@dataclass
class KGNode:
    node_id: str
    type: str
    properties: Dict[str, Any] = field(default_factory=dict)
    provenance: Dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> Dict[str, Any]:
        validate_node_type(self.type)
        return {
            "node_id": self.node_id,
            "type": self.type,
            "properties": dict(self.properties),
            "provenance": dict(self.provenance),
        }


@dataclass
class KGEdge:
    src: str
    dst: str
    type: str
    properties: Dict[str, Any] = field(default_factory=dict)
    provenance: Dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> Dict[str, Any]:
        validate_edge_type(self.type)
        return {
            "src": self.src,
            "dst": self.dst,
            "type": self.type,
            "properties": dict(self.properties),
            "provenance": dict(self.provenance),
        }


def validate_node_type(node_type: str) -> None:
    if node_type not in NODE_TYPES:
        raise ValueError(f"Unknown KG node type: {node_type}")


def validate_edge_type(edge_type: str) -> None:
    if edge_type not in EDGE_TYPES:
        raise ValueError(f"Unknown KG edge type: {edge_type}")


def write_jsonl(path: str | Path, rows: Iterable[Mapping[str, Any]]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def schema_document() -> Dict[str, Any]:
    return {
        "schema_version": KG_SCHEMA_VERSION,
        "node_types": NODE_TYPES,
        "edge_types": EDGE_TYPES,
        "design_principles": [
            "Typed property graph, not a text chunk graph.",
            "Deterministic extraction first; LLM extraction only for documented rules/log explanations.",
            "Every node and edge must carry provenance when available.",
            "Optimization evidence must link Directive, target structure, Run, Metric, and QoRDelta.",
        ],
    }


def id_policy_text() -> str:
    return """HLS KG canonical ID policy
==========================

IDs are deterministic and human-readable where possible. All path separators
are normalized to '/', whitespace is replaced by '_', and unsafe characters are
removed. Existing underscores are preserved to avoid collisions between names
such as attn_breakdown and attn__breakdown. Hash suffixes are used only when
the raw object may not be unique.

Examples:
  Kernel:       kernel::CHStone/mips
  SourceFile:   file::CHStone/mips::mips.c
  Function:     func::CHStone/mips::main
  Loop:         loop::CHStone/mips::main::loop3
  Array:        array::CHStone/mips::main::dmem::local
  Run:          run::CHStone/mips::dsepoint::my_design_opt_xxx
  Directive:    directive::<run_id>::pipeline::mips/loop3::<hash>
  Slot:         slot::CHStone/mips::mips.c:87::loop_header
  Metric:       metric::<run_id>::latency_max
  QoRDelta:     qor_delta::<run_id>::vs::<baseline_run_id>

Do not encode experimental conclusions in IDs. Conclusions belong in node or
edge properties with provenance.
"""


def write_schema_files(out_dir: str | Path) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "schema.json").write_text(
        json.dumps(schema_document(), indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    (out / "id_policy.txt").write_text(id_policy_text(), encoding="utf-8")
    meta_path = out / "kg_meta.json"
    existing: Dict[str, Any] = {}
    if meta_path.exists():
        try:
            existing = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}
    existing.update({"schema_version": KG_SCHEMA_VERSION, "status": "schema_initialized"})
    (out / "kg_meta.json").write_text(
        json.dumps(existing, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
