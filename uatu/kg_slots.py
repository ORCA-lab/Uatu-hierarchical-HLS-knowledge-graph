from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

from .kg_align import load_jsonl
from .kg_schema import KGEdge, KGId, KGNode, write_jsonl


def _node(node_id: str, node_type: str, props: Dict[str, Any], provenance: Dict[str, Any]) -> Dict[str, Any]:
    return KGNode(node_id=node_id, type=node_type, properties=props, provenance=provenance).to_json()


def _edge(src: str, dst: str, edge_type: str, props: Dict[str, Any] | None = None, provenance: Dict[str, Any] | None = None) -> Dict[str, Any]:
    return KGEdge(src=src, dst=dst, type=edge_type, properties=props or {}, provenance=provenance or {}).to_json()


def _pragma_from_directive(family: str, target: str, raw: str) -> str:
    raw_s = str(raw or "")
    source_pragma = raw_s.split(":", 2)
    if len(source_pragma) == 3 and "#pragma HLS" in source_pragma[2]:
        return source_pragma[2].strip()
    family_s = str(family or "").lower()
    def opt(name: str, default: str) -> str:
        import re
        m = re.search(rf"(?:^|\s)-{name}\s+([^\s]+)", raw_s, flags=re.I)
        return m.group(1) if m else default
    if family_s == "pipeline":
        return f"#pragma HLS PIPELINE II={opt('II', '1')}"
    if family_s == "unroll":
        return f"#pragma HLS UNROLL factor={opt('factor', '2')}"
    if family_s == "array_partition":
        part_type = opt("type", "cyclic")
        return f"#pragma HLS ARRAY_PARTITION variable={target} {part_type} factor={opt('factor', '2')} dim={opt('dim', '1')}"
    if family_s == "array_reshape":
        part_type = opt("type", "cyclic")
        return f"#pragma HLS ARRAY_RESHAPE variable={target} {part_type} factor={opt('factor', '2')} dim={opt('dim', '1')}"
    if family_s == "dataflow":
        return "#pragma HLS DATAFLOW"
    if family_s == "inline":
        return "#pragma HLS INLINE"
    return f"#pragma HLS {family_s.upper()}"


def _slot_kind_for_target(target_type: str) -> str:
    if target_type == "Loop":
        return "loop_header"
    if target_type == "Array":
        return "array_scope"
    if target_type == "Function":
        return "function_entry"
    return "unknown"


def _qor_summary(qrows: List[Dict[str, Any]]) -> Dict[str, Any]:
    speeds: List[float] = []
    improved = 0
    not_improved = 0
    resource_delta: Dict[str, List[float]] = defaultdict(list)
    for row in qrows:
        p = row.get("properties") or {}
        sp = p.get("speedup_vs_baseline")
        if isinstance(sp, (int, float)):
            speeds.append(float(sp))
        if p.get("latency_improved") is True:
            improved += 1
        elif p.get("latency_improved") is False:
            not_improved += 1
        deltas = p.get("deltas") or {}
        for name in ("bram_18k", "dsp", "ff", "lut", "uram", "latency_max", "ii_max"):
            val = deltas.get(name)
            if isinstance(val, (int, float)):
                resource_delta[name].append(float(val))
    delta_summary = {
        name: {
            "mean": sum(vals) / len(vals),
            "min": min(vals),
            "max": max(vals),
        }
        for name, vals in sorted(resource_delta.items())
        if vals
    }
    return {
        "n_qor": improved + not_improved,
        "n_latency_improved": improved,
        "n_latency_not_improved": not_improved,
        "best_speedup": max(speeds) if speeds else None,
        "mean_speedup": (sum(speeds) / len(speeds)) if speeds else None,
        "resource_delta": delta_summary,
    }


def _support_provenance(qrows: List[Dict[str, Any]], run_nodes: Dict[str, Dict[str, Any]], limit: int = 8) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for q in qrows[:limit]:
        qp = q.get("properties") or {}
        run_id = str(qp.get("run_id") or "")
        base_id = str(qp.get("baseline_run_id") or "")
        run = run_nodes.get(run_id, {})
        base = run_nodes.get(base_id, {})
        out.append({
            "qor_delta_id": q.get("node_id"),
            "run_id": run_id,
            "baseline_run_id": base_id,
            "speedup_vs_baseline": qp.get("speedup_vs_baseline"),
            "latency_improved": qp.get("latency_improved"),
            "run_csynth": (run.get("provenance") or {}).get("csynth") or (q.get("provenance") or {}).get("csynth"),
            "baseline_csynth": (base.get("provenance") or {}).get("csynth") or (base.get("provenance") or {}).get("report"),
            "run_dir": (run.get("provenance") or {}).get("dp_dir"),
        })
    return out


def _best_historical_run(qrows: List[Dict[str, Any]], run_ids: List[str]) -> str:
    """Supporting run with the highest paired speedup (ties and no QoR: first ID)."""
    speedups: Dict[str, float] = {}
    for q in qrows:
        qp = q.get("properties") or {}
        sp = qp.get("speedup_vs_baseline")
        if isinstance(sp, (int, float)):
            speedups[str(qp.get("run_id") or "")] = float(sp)
    ranked = sorted(run_ids, key=lambda run_id: (-speedups.get(run_id, float("-inf")), run_id))
    return ranked[0] if ranked else ""


def build_slot_kg(kg_dir: Path) -> Dict[str, int]:
    out = Path(kg_dir)
    program_nodes = {r["node_id"]: r for r in load_jsonl(out / "program_nodes.jsonl")}
    run_nodes = {r["node_id"]: r for r in load_jsonl(out / "run_nodes.jsonl")}
    run_edges = load_jsonl(out / "run_edges.jsonl")
    directive_nodes = {nid: row for nid, row in run_nodes.items() if row.get("type") == "Directive"}
    qor_nodes = {nid: row for nid, row in run_nodes.items() if row.get("type") == "QoRDelta"}
    applies: Dict[str, str] = {}
    observed: Dict[str, str] = {}
    supported: Dict[str, List[str]] = defaultdict(list)
    for e in run_edges:
        if e.get("type") == "APPLIES_TO":
            applies[e["src"]] = e["dst"]
        elif e.get("type") == "OBSERVED_IN":
            observed[e["src"]] = e["dst"]
        elif e.get("type") == "SUPPORTED_BY":
            supported[e["src"]].append(e["dst"])

    slot_groups: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for did, drow in directive_nodes.items():
        target_node = applies.get(did)
        if not target_node or target_node not in program_nodes:
            continue
        dprops = drow.get("properties") or {}
        trow = program_nodes[target_node]
        tprops = trow.get("properties") or {}
        target_type = trow.get("type", "")
        kernel_id = dprops.get("kernel_id") or tprops.get("kernel_id")
        file_rel = tprops.get("file_rel", "")
        line = int(tprops.get("line_start") or tprops.get("line") or 1)
        slot_kind = _slot_kind_for_target(target_type)
        sid = KGId.slot(
            kernel_id,
            file_rel,
            line,
            slot_kind,
            target=str(tprops.get("name") or "") if target_type == "Array" else "",
        )
        g = slot_groups.setdefault((sid, target_node, slot_kind), {
            "slot_id": sid,
            "kernel_id": kernel_id,
            "file_rel": file_rel,
            "line": line,
            "slot_kind": slot_kind,
            "target_node": target_node,
            "target_type": target_type,
            "allowed_families": set(),
            "positive_mechanism_families": set(),
            "candidate_pragmas": set(),
            "supported_by_runs": set(),
            "supported_by_qor": set(),
            "directives": set(),
        })
        fam = str(dprops.get("family") or "").lower()
        target = str(dprops.get("target") or tprops.get("name") or "")
        g["allowed_families"].add(fam)
        if dprops.get("effect_role") != "constraint":
            g["positive_mechanism_families"].add(fam)
        g["candidate_pragmas"].add(_pragma_from_directive(fam, target.split("/")[-1], str(dprops.get("raw") or "")))
        g["directives"].add(did)
        if observed.get(did):
            g["supported_by_runs"].add(observed[did])
        for qid in supported.get(did, []):
            g["supported_by_qor"].add(qid)

    nodes: Dict[str, Dict[str, Any]] = {}
    edges: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    evidence_cards: List[Dict[str, Any]] = []
    for (_sid, target_node, _kind), g in slot_groups.items():
        if g["slot_id"] in nodes:
            # One slot node per target; a shared ID would silently drop a target's slot.
            raise ValueError(f"{g['slot_id']}: slot ID shared by more than one target node")
        qrows = [qor_nodes[qid] for qid in sorted(g["supported_by_qor"]) if qid in qor_nodes]
        qsummary = _qor_summary(qrows)
        props = {
            **{k: v for k, v in g.items() if not isinstance(v, set)},
            "allowed_families": sorted(g["allowed_families"]),
            "positive_mechanism_families": sorted(g["positive_mechanism_families"]),
            "candidate_pragmas": sorted(g["candidate_pragmas"]),
            "supported_by_runs": sorted(g["supported_by_runs"]),
            "supported_by_qor": sorted(g["supported_by_qor"]),
            "directives": sorted(g["directives"]),
            "risk": "medium" if "dataflow" in g["allowed_families"] or "dependence" in g["allowed_families"] else "low",
            "score": 100.0 + 10.0 * len(g["supported_by_runs"]) + 5.0 * len(g["allowed_families"]),
            "qor_summary": qsummary,
            "slot_source": "historical_dse",
        }
        nodes[g["slot_id"]] = _node(g["slot_id"], "InsertionSlot", props, {"source": "kg_slot_builder"})
        edges[(g["slot_id"], target_node, "TARGETS")] = _edge(g["slot_id"], target_node, "TARGETS", {"target_type": g["target_type"]})
        for did in sorted(g["directives"]):
            edges[(did, g["slot_id"], "GENERATES_SLOT")] = _edge(did, g["slot_id"], "GENERATES_SLOT")
        for run_id in sorted(g["supported_by_runs"]):
            edges[(g["slot_id"], run_id, "SUPPORTED_BY")] = _edge(g["slot_id"], run_id, "SUPPORTED_BY", {"support": "historical_run"})
        for qid in sorted(g["supported_by_qor"]):
            if qid in qor_nodes:
                qprops = qor_nodes[qid].get("properties") or {}
                edges[(g["slot_id"], qid, "HAS_OBSERVED_EFFECT")] = _edge(
                    g["slot_id"],
                    qid,
                    "HAS_OBSERVED_EFFECT",
                    {
                        "evidence": "aggregated_directive_target_qor",
                        "speedup_vs_baseline": qprops.get("speedup_vs_baseline"),
                        "latency_improved": qprops.get("latency_improved"),
                    },
                )
        for fam in sorted(g["allowed_families"]):
            edges[(g["slot_id"], KGId.pragma_family(fam), "HAS_FAMILY")] = _edge(g["slot_id"], KGId.pragma_family(fam), "HAS_FAMILY")
        best_run = _best_historical_run(qrows, sorted(g["supported_by_runs"]))
        evidence_cards.append({
            "evidence_id": f"KG_E{len(evidence_cards)+1}",
            "slot_id": g["slot_id"],
            "kernel_id": g["kernel_id"],
            "target_node": target_node,
            "target_type": g["target_type"],
            "candidate_pragmas": sorted(g["candidate_pragmas"])[:8],
            "positive_mechanism_families": sorted(g["positive_mechanism_families"]),
            "supported_by_runs": sorted(g["supported_by_runs"]),
            "supported_by_qor": sorted(g["supported_by_qor"]),
            "qor_summary": qsummary,
            "support_provenance": _support_provenance(qrows, run_nodes),
            "slot_source": "historical_dse",
            "alignment_level": "target_node_aligned",
            "alignment_confidence": 0.95,
            "risk": props["risk"],
            "score": props["score"],
            "best_historical_run": best_run,
        })

    write_jsonl(out / "slot_nodes.jsonl", nodes.values())
    write_jsonl(out / "slot_edges.jsonl", edges.values())
    write_jsonl(out / "evidence_cards.jsonl", evidence_cards)
    meta_path = out / "kg_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    meta.update({"has_slot_graph": True, "slot_graph": {"n_slots": len(nodes), "n_edges": len(edges), "n_evidence_cards": len(evidence_cards)}})
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    return {"n_slots": len(nodes), "n_edges": len(edges), "n_evidence_cards": len(evidence_cards)}
