"""Build and audit the frozen clean-54 HLS evidence graph.

The graph deliberately stores complete historical DSE directives and reports,
but it contains no current-target action slots.  Runtime code must construct
those slots from the target source/report and may use this graph only to
retrieve and bind evidence.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Tuple

from .designpoint_mine import parse_opt_tcl_directives
from .kg_align import align_directive_target, load_jsonl, load_program_lookup
from .kg_ast_tree_sitter import build_program_kg_tree_sitter
from .kg_program import _edge, _node
from .kg_schema import KGId, write_schema_files, write_jsonl
from .kg_similarity import build_similarity_kg
from .kg_slots import build_slot_kg

_SOURCE_PRAGMA = re.compile(
    r"^(?P<file>.+?):(?P<line>\d+):\s*#\s*pragma\s+HLS\s+(?P<body>.+?)\s*$",
    re.IGNORECASE,
)
_PRAGMA_VARIABLE = re.compile(r"\bvariable\s*=\s*([A-Za-z_]\w*)", re.IGNORECASE)
_HLS_PRAGMA_LINE = re.compile(r"^\s*#\s*pragma\s+HLS\b", re.IGNORECASE)


@dataclass(frozen=True)
class HistoricalDirective:
    """One exact historical pragma observation, regardless of its source form."""

    raw: str
    kind: str
    target: str
    file_rel: str
    source_line: int | None = None


def _directive_effect_role(raw: str, family: str) -> str:
    """Classify explicit disable directives as constraints, never mechanisms."""
    if family.lower() == "pipeline" and re.search(r"\bOFF\b", raw, flags=re.IGNORECASE):
        return "constraint"
    return "positive_mechanism"


def _parse_historical_directive(raw: str, directive_path: str) -> HistoricalDirective:
    """Parse one canonical directive without dropping its original representation.

    DSE records can come from an opt.tcl or from an annotated source diff.  The
    latter has a physical source location and therefore must not be fed through
    the Tcl-only parser.
    """
    source_match = _SOURCE_PRAGMA.match(raw.strip())
    if source_match:
        body = source_match.group("body")
        pieces = body.split()
        kind = pieces[0].lower() if pieces else "unknown"
        variable = _PRAGMA_VARIABLE.search(body)
        return HistoricalDirective(
            raw=raw,
            kind=kind,
            target=variable.group(1) if variable else "",
            file_rel=source_match.group("file").replace("\\", "/").lstrip("./"),
            source_line=int(source_match.group("line")),
        )

    parsed = parse_opt_tcl_directives(raw, directive_path)
    if len(parsed) == 1:
        directive = parsed[0]
        return HistoricalDirective(
            raw=raw,
            kind=directive.kind,
            target=directive.target,
            file_rel=directive.file_rel,
        )
    # This graph is the authoritative preservation layer.  Retain an unfamiliar
    # historical record as unbound evidence instead of silently removing it.
    return HistoricalDirective(raw=raw, kind="unknown", target="", file_rel=directive_path)


def _align_source_pragma_line(
    *,
    kernel_id: str,
    family: str,
    target: str,
    file_rel: str,
    source_line: int,
    program_lookup: Dict[str, Any],
    previous_line: int | None = None,
) -> Dict[str, Any]:
    """Bind source-backed historical evidence to its smallest AST owner.

    ``source_line`` is the baseline line of the first statement after the
    pragma and ``previous_line`` that of the last statement before it.  A
    pragma belongs to the loop whose body it sits in, i.e. the smallest loop
    spanning both lines.  Looking at ``source_line`` alone attributes a pragma
    placed just before a nested loop to that nested loop instead of the
    enclosing one; that rule is kept only when ``previous_line`` is unknown.
    """
    wanted_file = Path(file_rel).name
    nodes = program_lookup.get("nodes", {}).values()
    same_file = [
        row
        for row in nodes
        if (row.get("properties") or {}).get("kernel_id") == kernel_id
        and Path(str((row.get("properties") or {}).get("file_rel") or "")).name == wanted_file
    ]
    if family in {"array_partition", "array_reshape", "bind_storage", "resource", "dependence"} and target:
        arrays = [
            row
            for row in same_file
            if row.get("type") == "Array" and (row.get("properties") or {}).get("name") == target
        ]
        if arrays:
            row = min(arrays, key=lambda item: abs(int((item.get("properties") or {}).get("line") or source_line) - source_line))
            return {
                "status": "aligned",
                "target_node": row["node_id"],
                "target_type": "Array",
                "method": "source_pragma_variable",
            }

    loop_candidates = []
    for row in same_file:
        props = row.get("properties") or {}
        if row.get("type") != "Loop":
            continue
        start = int(props.get("line_start") or 0)
        end = int(props.get("line_end") or start)
        first_line = source_line if previous_line is None else min(previous_line, source_line)
        if start <= first_line and source_line <= end:
            loop_candidates.append((max(0, end - start), row))
    if loop_candidates:
        row = min(loop_candidates, key=lambda item: item[0])[1]
        return {
            "status": "aligned",
            "target_node": row["node_id"],
            "target_type": "Loop",
            "method": (
                "source_pragma_line_smallest_loop"
                if previous_line is None
                else "source_pragma_enclosing_loop_body"
            ),
        }

    functions = []
    for row in same_file:
        props = row.get("properties") or {}
        if row.get("type") != "Function":
            continue
        if int(props.get("line_start") or 0) <= source_line <= int(props.get("line_end") or source_line):
            functions.append(row)
    if functions:
        row = min(functions, key=lambda item: int((item.get("properties") or {}).get("line_end") or source_line) - int((item.get("properties") or {}).get("line_start") or source_line))
        return {
            "status": "aligned",
            "target_node": row["node_id"],
            "target_type": "Function",
            "method": "source_pragma_line_function",
        }
    return {
        "status": "unresolved",
        "target_node": "",
        "target_type": "",
        "method": "source_pragma_line_no_match",
        "reason": f"No AST owner for {file_rel}:{source_line}",
    }


@lru_cache(maxsize=512)
def _source_line_map(
    dse_root: str,
    baseline_root: str,
    file_rel: str,
) -> Dict[int, int]:
    """Map DSE-source code lines to baseline-source code lines.

    The clean contract requires source logic equivalence.  The only expected
    textual delta is HLS pragmas, whose insertion shifts physical line numbers.
    Sequence alignment over non-pragma lines restores an evidence location to
    the L1 baseline AST without using any DSE decision to create target slots.
    """
    def find(root: Path, rel: str) -> Path | None:
        direct = root / rel
        if direct.is_file():
            return direct
        matches = list(root.rglob(Path(rel).name))
        return matches[0] if len(matches) == 1 else None

    dse_path = find(Path(dse_root), file_rel)
    baseline_path = find(Path(baseline_root), file_rel)
    if dse_path is None or baseline_path is None:
        return {}
    dse_lines = dse_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    baseline_lines = baseline_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    dse_kept = [(line_no, text.rstrip()) for line_no, text in enumerate(dse_lines, start=1) if not _HLS_PRAGMA_LINE.match(text)]
    baseline_kept = [(line_no, text.rstrip()) for line_no, text in enumerate(baseline_lines, start=1) if not _HLS_PRAGMA_LINE.match(text)]
    matcher = SequenceMatcher(
        a=[text for _, text in dse_kept],
        b=[text for _, text in baseline_kept],
        autojunk=False,
    )
    mapping: Dict[int, int] = {}
    for block in matcher.get_matching_blocks():
        for offset in range(block.size):
            mapping[dse_kept[block.a + offset][0]] = baseline_kept[block.b + offset][0]
    return mapping


def _baseline_anchor_line_for_source_pragma(
    *,
    dse_root: str,
    baseline_root: str,
    file_rel: str,
    pragma_line: int,
) -> int | None:
    """Use the next source statement after a pragma as its stable AST anchor."""
    dse_path = Path(dse_root) / file_rel
    if not dse_path.is_file():
        matches = list(Path(dse_root).rglob(Path(file_rel).name))
        if len(matches) != 1:
            return None
        dse_path = matches[0]
    lines = dse_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    line_map = _source_line_map(dse_root, baseline_root, file_rel)
    for index in range(pragma_line, len(lines)):
        text = lines[index].strip()
        if not text or _HLS_PRAGMA_LINE.match(text):
            continue
        mapped = line_map.get(index + 1)
        if mapped is not None:
            return mapped
    return None


def _baseline_previous_line_for_source_pragma(
    *,
    dse_root: str,
    baseline_root: str,
    file_rel: str,
    pragma_line: int,
) -> int | None:
    """Baseline line of the last source statement before a pragma."""
    dse_path = Path(dse_root) / file_rel
    if not dse_path.is_file():
        matches = list(Path(dse_root).rglob(Path(file_rel).name))
        if len(matches) != 1:
            return None
        dse_path = matches[0]
    lines = dse_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    line_map = _source_line_map(dse_root, baseline_root, file_rel)
    for index in range(min(pragma_line - 1, len(lines)) - 1, -1, -1):
        text = lines[index].strip()
        if not text or _HLS_PRAGMA_LINE.match(text):
            continue
        mapped = line_map.get(index + 1)
        if mapped is not None:
            return mapped
    return None


def _jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _task_records(manifest_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in manifest_rows:
        grouped[str(row["kernel_id"])].append(row)
    records: List[Dict[str, Any]] = []
    for kernel_id, rows in sorted(grouped.items()):
        reference = rows[0]
        env = dict(reference["target_environment"])
        evidence = dict(reference["evidence"])
        signature = json.dumps(
            {
                "source": evidence["baseline_source"],
                "report": evidence["baseline_report"],
                "latency": evidence["baseline_latency_max"],
                "fingerprint": evidence["baseline_source_fingerprint"],
                "top": env["top"],
            },
            sort_keys=True,
        )
        for row in rows[1:]:
            candidate = json.dumps(
                {
                    "source": row["evidence"]["baseline_source"],
                    "report": row["evidence"]["baseline_report"],
                    "latency": row["evidence"]["baseline_latency_max"],
                    "fingerprint": row["evidence"]["baseline_source_fingerprint"],
                    "top": row["target_environment"]["top"],
                },
                sort_keys=True,
            )
            if candidate != signature:
                raise ValueError(f"{kernel_id}: DSE points do not share one canonical baseline")
        records.append(
            {
                "kernel_id": kernel_id,
                "baseline_source": evidence["baseline_source"],
                "dataset_tcl": reference["runner"]["dataset_tcl"],
                "top_func": env["top"],
                "baseline_report": evidence["baseline_report"],
                "baseline_latency_max": evidence["baseline_latency_max"],
                "baseline_source_fingerprint": evidence["baseline_source_fingerprint"],
                "target_environment": env,
            }
        )
    return records


def _metric_node_id(run_id: str, name: str) -> str:
    return KGId.metric(run_id, name)


def _add_metric(
    nodes: Dict[str, Dict[str, Any]],
    edges: Dict[Tuple[str, str, str], Dict[str, Any]],
    *,
    run_id: str,
    kernel_id: str,
    name: str,
    value: Any,
    provenance: Dict[str, Any],
) -> None:
    if value is None:
        return
    metric_id = _metric_node_id(run_id, name)
    nodes[metric_id] = _node(
        metric_id,
        "Metric",
        {"run_id": run_id, "metric_name": name, "value": value},
        provenance,
    )
    edges[(run_id, metric_id, "HAS_METRIC")] = _edge(
        run_id, metric_id, "HAS_METRIC", {"metric_name": name}, provenance
    )


def _canonical_documents_by_id(
    corpus_rows: List[Dict[str, Any]],
    *,
    positive_only: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """Index the frozen corpus by parent ID.

    ``positive_only`` is the clean-54 contract (every point faster than its
    baseline).  The 112-task corpus also keeps verified slower points; with
    ``positive_only=False`` only a valid latency ratio is required.
    """
    minimum_speedup = 1.0 if positive_only else 0.0
    documents: Dict[str, Dict[str, Any]] = {}
    for doc in corpus_rows:
        parent_id = str(doc.get("parent_dsepoint_id") or "")
        if not parent_id or parent_id in documents:
            raise ValueError(f"invalid or duplicate canonical DSE parent: {parent_id!r}")
        if str(doc.get("qor_pair", {}).get("status") or "") != "matched":
            raise ValueError(f"{parent_id}: non-matched QoR document entered frozen corpus")
        if float(doc.get("paired_qor", {}).get("speedup_vs_baseline") or 0.0) <= minimum_speedup:
            raise ValueError(f"{parent_id}: non-positive DSE point entered frozen corpus")
        documents[parent_id] = doc
    return documents


def build_evidence_graph(
    *,
    manifest_path: Path,
    canonical_corpus_path: Path,
    out_dir: Path,
    similarity_top_k: int = 8,
    similarity_threshold: float = 0.58,
    expected_task_count: int | None = 54,
    expected_dsepoint_count: int | None = 214,
    positive_only: bool = True,
) -> Dict[str, Any]:
    """Build L1 baseline AST, L2 DSE/QoR, and L3 structural-similarity layers.

    The defaults are the frozen clean-54 / 214 contract.  The 112-task graph is
    the same build with ``expected_task_count=112, expected_dsepoint_count=624,
    positive_only=False``; pass ``None`` to skip a count gate.
    """
    manifest_rows = _jsonl(manifest_path)
    corpus_rows = _jsonl(canonical_corpus_path)
    documents = _canonical_documents_by_id(corpus_rows, positive_only=positive_only)
    task_records = _task_records(manifest_rows)
    if (expected_task_count is not None and len(task_records) != expected_task_count) or (
        expected_dsepoint_count is not None and len(documents) != expected_dsepoint_count
    ):
        raise ValueError(
            f"expected frozen {expected_task_count}/{expected_dsepoint_count} inputs, "
            f"got {len(task_records)} tasks and {len(documents)} DSE parents"
        )

    manifest_by_parent = {
        f"dsepoint::{row['kernel_id']}::{row['dsepoint_id']}": row for row in manifest_rows
    }
    if set(manifest_by_parent) != set(documents):
        missing_corpus = sorted(set(manifest_by_parent) - set(documents))
        missing_manifest = sorted(set(documents) - set(manifest_by_parent))
        raise ValueError(
            f"manifest/corpus parent mismatch: missing_corpus={missing_corpus[:3]}, "
            f"missing_manifest={missing_manifest[:3]}"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    write_schema_files(out_dir)
    program_stats = build_program_kg_tree_sitter(
        None,
        out_dir,
        task_records=task_records,
    )
    lookup = load_program_lookup(out_dir)
    tasks_by_kernel = {str(record["kernel_id"]): record for record in task_records}

    nodes: Dict[str, Dict[str, Any]] = {}
    edges: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    baseline_run_ids: Dict[str, str] = {}
    for task in task_records:
        kernel_id = str(task["kernel_id"])
        run_id = KGId.run(kernel_id, "baseline", "minimal_pragmas")
        baseline_run_ids[kernel_id] = run_id
        provenance = {
            "source": "baseline_task",
            "baseline_report": task["baseline_report"],
            "baseline_source": task["baseline_source"],
            "baseline_source_fingerprint": task["baseline_source_fingerprint"],
        }
        nodes[run_id] = _node(
            run_id,
            "Run",
            {
                "kernel_id": kernel_id,
                "run_kind": "baseline",
                "run_name": "minimal_pragmas",
                "baseline_variant": "minimal_pragmas",
                "synth_status": True,
            },
            provenance,
        )
        edges[(KGId.kernel(kernel_id), run_id, "CONTAINS")] = _edge(
            KGId.kernel(kernel_id), run_id, "CONTAINS", {"relation": "canonical_baseline_run"}, provenance
        )
        _add_metric(
            nodes,
            edges,
            run_id=run_id,
            kernel_id=kernel_id,
            name="latency_max",
            value=task["baseline_latency_max"],
            provenance=provenance,
        )

    unresolved: List[Dict[str, Any]] = []
    parent_cards: List[Dict[str, Any]] = []
    directive_count = 0
    for parent_id, document in sorted(documents.items()):
        manifest = manifest_by_parent[parent_id]
        kernel_id = str(document["kernel_id"])
        task = tasks_by_kernel[kernel_id]
        paired_qor = dict(document["paired_qor"])
        paths = dict(document.get("provenance", {}).get("paths") or {})
        directive_path = str(paths.get("dse_directives_resolved") or manifest["evidence"]["dse_directives"])
        report_path = str(paths.get("dse_report_resolved") or manifest["evidence"]["dse_report"])
        dsepoint_id = str(document["dsepoint_id"])
        run_id = KGId.run(kernel_id, "dsepoint", dsepoint_id)
        point_provenance = {
            "source": "canonical_dsepoint",
            "canonical_document_sha256": document["canonical_document_sha256"],
            "manifest_entry": manifest["point_provenance"],
            "directive_path": directive_path,
            "report_path": report_path,
            "baseline_source_fingerprint": document["provenance"]["source_fingerprints"]["baseline_logic"],
            "dse_source_fingerprint": document["provenance"]["source_fingerprints"]["dse_logic"],
        }
        nodes[parent_id] = _node(
            parent_id,
            "DSEPoint",
            {
                "kernel_id": kernel_id,
                "dsepoint_id": dsepoint_id,
                "canonical_document_sha256": document["canonical_document_sha256"],
                "source_equivalence": document["provenance"]["source_fingerprints"]["equivalence"],
                "directive_count": len(document["historical_directives"]),
            },
            point_provenance,
        )
        nodes[run_id] = _node(
            run_id,
            "Run",
            {
                "kernel_id": kernel_id,
                "run_kind": "dsepoint",
                "run_name": dsepoint_id,
                "synth_status": True,
                "speedup_vs_baseline": paired_qor["speedup_vs_baseline"],
            },
            point_provenance,
        )
        edges[(parent_id, run_id, "HAS_RUN")] = _edge(parent_id, run_id, "HAS_RUN", {}, point_provenance)
        baseline_run = baseline_run_ids[kernel_id]
        edges[(run_id, baseline_run, "COMPARED_TO_BASELINE")] = _edge(
            run_id, baseline_run, "COMPARED_TO_BASELINE", {}, point_provenance
        )
        qor_id = KGId.qor_delta(run_id, baseline_run)
        nodes[qor_id] = _node(
            qor_id,
            "QoRDelta",
            {
                "kernel_id": kernel_id,
                "run_id": run_id,
                "baseline_run_id": baseline_run,
                "speedup_vs_baseline": paired_qor["speedup_vs_baseline"],
                "latency_improved": float(paired_qor["speedup_vs_baseline"]) > 1.0,
                "baseline_latency_max": paired_qor["baseline_latency_max"],
                "dse_latency_max": paired_qor["dse_latency_max"],
                "baseline_ii_max": paired_qor.get("baseline_ii_max"),
                "dse_ii_max": paired_qor.get("dse_ii_max"),
            },
            point_provenance,
        )
        edges[(run_id, qor_id, "HAS_QOR_DELTA")] = _edge(run_id, qor_id, "HAS_QOR_DELTA", {}, point_provenance)
        edges[(parent_id, qor_id, "HAS_QOR_DELTA")] = _edge(parent_id, qor_id, "HAS_QOR_DELTA", {}, point_provenance)
        report_id = KGId.report(run_id, "csynth", report_path)
        nodes[report_id] = _node(
            report_id,
            "Report",
            {"kernel_id": kernel_id, "run_id": run_id, "report_type": "csynth", "path": report_path},
            point_provenance,
        )
        edges[(run_id, report_id, "PRODUCES_REPORT")] = _edge(run_id, report_id, "PRODUCES_REPORT", {}, point_provenance)
        for name, value in (
            ("latency_max", paired_qor["dse_latency_max"]),
            ("ii_max", paired_qor.get("dse_ii_max")),
        ):
            _add_metric(nodes, edges, run_id=run_id, kernel_id=kernel_id, name=name, value=value, provenance=point_provenance)

        parsed = [
            _parse_historical_directive(raw, directive_path)
            for raw in document["historical_directives"]
        ]
        aligned_targets: List[Dict[str, Any]] = []
        for ordinal, directive in enumerate(parsed):
            directive_count += 1
            directive_id = KGId.directive(run_id, directive.kind, directive.target, directive.raw)
            directive_provenance = {**point_provenance, "raw_directive": directive.raw, "ordinal": ordinal}
            nodes[directive_id] = _node(
                directive_id,
                "Directive",
                {
                    "kernel_id": kernel_id,
                    "run_id": run_id,
                    "family": directive.kind,
                    "target": directive.target,
                    "raw": directive.raw,
                    "source_file": directive.file_rel,
                    "source_line": directive.source_line,
                    "effect_role": _directive_effect_role(directive.raw, directive.kind),
                    "historical_only": True,
                },
                directive_provenance,
            )
            family_id = KGId.pragma_family(directive.kind)
            nodes.setdefault(family_id, _node(family_id, "PragmaFamily", {"family": directive.kind}, {"source": "directive"}))
            edges[(parent_id, directive_id, "HAS_DIRECTIVE")] = _edge(parent_id, directive_id, "HAS_DIRECTIVE", {}, directive_provenance)
            edges[(directive_id, run_id, "OBSERVED_IN")] = _edge(directive_id, run_id, "OBSERVED_IN", {}, directive_provenance)
            edges[(directive_id, family_id, "HAS_FAMILY")] = _edge(directive_id, family_id, "HAS_FAMILY", {}, directive_provenance)
            edges[(directive_id, qor_id, "SUPPORTED_BY")] = _edge(directive_id, qor_id, "SUPPORTED_BY", {"support": "paired_qor"}, directive_provenance)
            edges[(directive_id, qor_id, "AFFECTS_QOR")] = _edge(
                directive_id,
                qor_id,
                "AFFECTS_QOR",
                {"evidence": "paired_canonical_csynth", "speedup_vs_baseline": paired_qor["speedup_vs_baseline"]},
                directive_provenance,
            )
            if directive.source_line is not None:
                baseline_anchor_line = _baseline_anchor_line_for_source_pragma(
                    dse_root=str(manifest["evidence"]["dse_source"]),
                    baseline_root=str(task["baseline_source"]),
                    file_rel=directive.file_rel,
                    pragma_line=directive.source_line,
                )
                baseline_previous_line = (
                    _baseline_previous_line_for_source_pragma(
                        dse_root=str(manifest["evidence"]["dse_source"]),
                        baseline_root=str(task["baseline_source"]),
                        file_rel=directive.file_rel,
                        pragma_line=directive.source_line,
                    )
                    if baseline_anchor_line is not None
                    else None
                )
                alignment = _align_source_pragma_line(
                    kernel_id=kernel_id,
                    family=directive.kind,
                    target=directive.target,
                    file_rel=directive.file_rel,
                    source_line=baseline_anchor_line or directive.source_line,
                    program_lookup=lookup,
                    previous_line=baseline_previous_line,
                )
                alignment["historical_source_line"] = directive.source_line
                alignment["baseline_anchor_line"] = baseline_anchor_line
                alignment["baseline_previous_line"] = baseline_previous_line
            else:
                alignment = align_directive_target(
                    kernel_id=kernel_id,
                    top_func=str(task["top_func"]),
                    family=directive.kind,
                    target=directive.target,
                    raw=directive.raw,
                    program_lookup=lookup,
                )
            if alignment.get("status") == "aligned":
                edges[(directive_id, alignment["target_node"], "APPLIES_TO")] = _edge(
                    directive_id, alignment["target_node"], "APPLIES_TO", alignment, directive_provenance
                )
                aligned_targets.append({"directive_id": directive_id, **alignment})
            else:
                unresolved.append({"parent_dsepoint_id": parent_id, "directive_id": directive_id, **alignment})
        parent_cards.append(
            {
                "parent_dsepoint_id": parent_id,
                "kernel_id": kernel_id,
                "canonical_document_sha256": document["canonical_document_sha256"],
                "historical_directives": document["historical_directives"],
                "paired_qor": paired_qor,
                "aligned_targets": aligned_targets,
                "document_path": str(canonical_corpus_path.resolve()),
                "runtime_contract": "historical_evidence_only_no_target_fill_mapping",
            }
        )

    write_jsonl(out_dir / "run_nodes.jsonl", nodes.values())
    write_jsonl(out_dir / "run_edges.jsonl", edges.values())
    write_jsonl(out_dir / "unresolved_targets.jsonl", unresolved)
    write_jsonl(out_dir / "graph_parent_evidence.jsonl", parent_cards)
    slot_stats = build_slot_kg(out_dir)
    similarity_stats = build_similarity_kg(
        out_dir, top_k=similarity_top_k, threshold=similarity_threshold
    )
    meta_path = out_dir / "kg_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta.update(
        {
            "schema_version": "hls-evidence-kg-v1",
            "canonical_contract": {
                "manifest": str(manifest_path.resolve()),
                "manifest_sha256": _sha256(manifest_path),
                "canonical_corpus": str(canonical_corpus_path.resolve()),
                "canonical_corpus_sha256": _sha256(canonical_corpus_path),
                "task_count": len(task_records),
                "dsepoint_count": len(documents),
            },
            "runtime_contract": {
                "historical_directives_visible_as_evidence": True,
                "target_action_surface_source": "current_target_source_and_baseline_report_only",
                "direct_historical_directive_to_target_fill": "forbidden",
                "graph_role": "retrieval_and_evidence_to_current_slot_binding_only",
            },
            "evidence_graph": {
                "dsepoint_nodes": len(documents),
                "historical_directive_nodes": directive_count,
                "unresolved_historical_directives": len(unresolved),
                "alignment_rate": 1.0 - len(unresolved) / max(1, directive_count),
            },
        }
    )
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {
        "program": program_stats,
        "slots": slot_stats,
        "similarity": similarity_stats,
        "dsepoint_count": len(documents),
        "directive_count": directive_count,
        "unresolved_directive_count": len(unresolved),
    }


def audit_evidence_graph(
    *,
    kg_dir: Path,
    expected_task_count: int = 54,
    expected_dsepoint_count: int = 214,
) -> Dict[str, Any]:
    meta = json.loads((kg_dir / "kg_meta.json").read_text(encoding="utf-8"))
    parents = load_jsonl(kg_dir / "graph_parent_evidence.jsonl")
    run_nodes = load_jsonl(kg_dir / "run_nodes.jsonl")
    slot_nodes = load_jsonl(kg_dir / "slot_nodes.jsonl")
    similarity_edges = load_jsonl(kg_dir / "similarity_edges.jsonl")
    dse_nodes = [row for row in run_nodes if row.get("type") == "DSEPoint"]
    dse_runs = [
        row for row in run_nodes
        if row.get("type") == "Run" and (row.get("properties") or {}).get("run_kind") == "dsepoint"
    ]
    qor_nodes = [row for row in run_nodes if row.get("type") == "QoRDelta"]
    directive_nodes = [row for row in run_nodes if row.get("type") == "Directive"]
    historical_slots_only = all(
        (row.get("properties") or {}).get("slot_source") == "historical_dse" for row in slot_nodes
    )
    expected = dict(meta.get("canonical_contract") or {})
    evidence = dict(meta.get("evidence_graph") or {})
    expected_directive_count = sum(len(row.get("historical_directives") or []) for row in parents)
    cross_task_similarity = sum(
        1
        for edge in similarity_edges
        if (edge.get("properties") or {}).get("source_kernel_id")
        != (edge.get("properties") or {}).get("target_kernel_id")
    )
    audit = {
        "schema_version": "hls-evidence-kg-audit-v1",
        "task_count": expected.get("task_count"),
        "expected_dsepoint_count": expected.get("dsepoint_count"),
        "parent_card_count": len(parents),
        "dsepoint_node_count": len(dse_nodes),
        "dse_run_count": len(dse_runs),
        "qor_delta_count": len(qor_nodes),
        "expected_historical_directive_count": expected_directive_count,
        "historical_directive_node_count": len(directive_nodes),
        "historical_slot_count": len(slot_nodes),
        "historical_slots_only": historical_slots_only,
        "alignment_rate": evidence.get("alignment_rate"),
        "unbound_historical_directive_count": evidence.get("unresolved_historical_directives"),
        "cross_task_similarity_edge_count": cross_task_similarity,
        "runtime_contract": meta.get("runtime_contract"),
    }
    audit["pass"] = (
        audit["task_count"] == expected_task_count
        and audit["expected_dsepoint_count"] == expected_dsepoint_count
        and audit["parent_card_count"] == expected_dsepoint_count
        and audit["dsepoint_node_count"] == expected_dsepoint_count
        and audit["dse_run_count"] == expected_dsepoint_count
        and audit["qor_delta_count"] == expected_dsepoint_count
        and audit["expected_historical_directive_count"] == audit["historical_directive_node_count"]
        and historical_slots_only
        and audit["runtime_contract"].get("direct_historical_directive_to_target_fill") == "forbidden"
    )
    return audit
