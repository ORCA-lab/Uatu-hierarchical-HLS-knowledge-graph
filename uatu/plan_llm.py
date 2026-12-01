from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple
from .retrieval import parse_historical_mechanism_evidence


def _extract_json(text: str) -> Optional[Any]:
    text = text or ""
    decoder = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch not in "[{":
            continue
        try:
            obj, _ = decoder.raw_decode(text[i:])
            return obj
        except Exception:
            continue
    return None


def template_portfolio_schema() -> Dict[str, Any]:
    fill_item = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "slot_id": {"type": "string"},
            "pragma": {"type": "string"},
        },
        "required": ["slot_id", "pragma"],
    }
    source_transform_plan = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "kind": {
                "type": "string",
                "enum": [
                    "none",
                    "loop_interchange",
                    "loop_tiling",
                    "local_buffering",
                    "producer_consumer_dataflow",
                    "reduction_tree",
                    "function_inline_boundary",
                ],
            },
            "targets": {"type": "array", "items": {"type": "string"}},
            "parameters": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "name": {"type": "string"},
                        "value": {"type": "string"},
                    },
                    "required": ["name", "value"],
                },
            },
            "legality_checks": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["kind", "targets", "parameters", "legality_checks"],
    }
    variant = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "name": {
                "type": "string",
                "enum": [
                    "minimal_core",
                    "closure_aggressive",
                    "bandwidth_sweep",
                    "structure_or_transform_if_legal",
                    "resource_balanced",
                    "unroll_only_probe",
                    "unroll_memory_support",
                ],
            },
            "fills": {"type": "array", "items": fill_item},
            "rationale": {"type": "string"},
            "frontier_group_ids": {"type": "array", "items": {"type": "string"}},
            "expected_effect": {"type": "string"},
            "source_transform_plan": source_transform_plan,
        },
        "required": [
            "name",
            "fills",
            "rationale",
            "frontier_group_ids",
            "expected_effect",
            "source_transform_plan",
        ],
    }
    return {
        "title": "hls_rag_portfolio_variants_v1",
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "decision": {"type": "string", "enum": ["optimize", "abstain"]},
            "variants": {"type": "array", "items": variant},
            "rationale": {"type": "string"},
            "evidence_ids": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["decision", "variants", "rationale", "evidence_ids"],
    }


def template_single_config_schema(
    config_name: str = "cumulative_qor",
) -> Dict[str, Any]:
    """Strict one-generation, one-complete-configuration contract."""
    variant = template_portfolio_schema()["properties"]["variants"]["items"]
    variant["properties"]["name"]["enum"] = [config_name]
    return {
        "title": f"hls_rag_single_{config_name}_config_v1",
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "decision": {"type": "string", "enum": ["optimize", "abstain"]},
            "config": variant,
            "rationale": {"type": "string"},
            "evidence_ids": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["decision", "config", "rationale", "evidence_ids"],
    }


def extract_evidence_cards(evidence: str, limit: int = 12) -> List[Dict[str, Any]]:
    cards: List[Dict[str, Any]] = []
    for line in (evidence or "").splitlines():
        if "HLS_EVIDENCE_CARD:" not in line:
            continue
        payload = line.split("HLS_EVIDENCE_CARD:", 1)[1].strip()
        try:
            obj = json.loads(payload)
        except Exception:
            continue
        historical_directives = obj.get("historical_directives")
        if historical_directives is None and obj.get("source") in {
            "direct_retrieved_chunks_v1",
            "direct_topk_chunks_v1",
        }:
            historical_directives = []
            for local in obj.get("retrieval_supported_local_evidence") or []:
                for raw_line in str((local or {}).get("text") or "").splitlines():
                    directive = raw_line.strip()
                    if directive.startswith("-"):
                        directive = directive[1:].strip()
                    if (
                        re.search(r"\bset_directive_[A-Za-z_][A-Za-z0-9_]*\b", directive)
                        or re.search(
                            r"#\s*pragma\s+HLS\s+[A-Za-z_][A-Za-z0-9_]*\b",
                            directive,
                            re.IGNORECASE,
                        )
                    ) and directive not in historical_directives:
                        historical_directives.append(directive)
        card = {
            "evidence_id": obj.get("evidence_id"),
            "chunk_id": obj.get("chunk_id"),
            "kernel_id": obj.get("kernel_id"),
            "source": obj.get("source"),
            "doc_kind": obj.get("doc_kind"),
            "evidence_role": obj.get("evidence_role"),
            "source_qor": obj.get("source_qor"),
            "target_applicability": obj.get("target_applicability"),
            "mechanism": obj.get("mechanism"),
            "canonical_action_closure": obj.get("canonical_action_closure"),
            "mechanism_closure_prior": obj.get("mechanism_closure_prior"),
            "qor_reliability": obj.get("qor_reliability"),
            "transfer_score": obj.get("transfer_score"),
            "transfer_contract": obj.get("transfer_contract"),
            "target_type": obj.get("target_type"),
            "target_node": obj.get("target_node"),
            "slot_id": obj.get("slot_id"),
            "qor_label": obj.get("qor_label"),
            "qor_summary": obj.get("qor_summary"),
            "speedup_vs_baseline": obj.get("speedup_vs_baseline"),
            "baseline_latency": obj.get("baseline_latency"),
            "design_latency": obj.get("design_latency"),
            "qor_comparable": obj.get("qor_comparable"),
            "comparability_key": obj.get("comparability_key"),
            "latency": obj.get("latency"),
            "ii": obj.get("ii"),
            "kg_retrieval_score": obj.get("kg_retrieval_score"),
            "candidate_pragmas": obj.get("candidate_pragmas"),
            "target_properties": obj.get("target_properties"),
            "pragma_families": obj.get("pragma_families"),
            "pragma_targets": obj.get("pragma_targets"),
            "loops": obj.get("loops"),
            "arrays": obj.get("arrays"),
            "directives": obj.get("directives"),
            "historical_directives": historical_directives,
            "historical_directive_origin": obj.get("historical_directive_origin"),
            "historical_parent_dsepoint_id": obj.get("historical_parent_dsepoint_id"),
            "historical_kernel_id": obj.get("historical_kernel_id"),
            "paired_qor": obj.get("paired_qor"),
            "qor_pair": obj.get("qor_pair"),
            "factual_parent_summary": obj.get("factual_parent_summary"),
            "retrieval_supported_local_evidence": obj.get(
                "retrieval_supported_local_evidence"
            ),
            "graph_binding": obj.get("graph_binding"),
            "structural_alignment": obj.get("structural_alignment"),
            "kg_aligned_configuration": obj.get("kg_aligned_configuration"),
            "kg_witness_configuration": obj.get("kg_witness_configuration"),
            "kg_variant_relation": obj.get("kg_variant_relation"),
            "code_dataflow_neighbors": obj.get("code_dataflow_neighbors"),
            "slot_context_neighbors": obj.get("slot_context_neighbors"),
            "structural_neighbors": obj.get("structural_neighbors"),
            "support_provenance": obj.get("support_provenance"),
        }
        historical_actions, historical_constraints = (
            parse_historical_mechanism_evidence(
                [str(value) for value in card.get("historical_directives") or []],
                obj.get("historical_directive_baseline_lines"),
            )
        )
        if historical_actions:
            card["historical_mechanism_actions"] = historical_actions
        if historical_constraints:
            card["historical_constraints"] = historical_constraints
        cards.append({k: v for k, v in card.items() if v not in (None, [], {})})
        if len(cards) >= limit:
            break
    return cards


def _pragma_family(s: str) -> str:
    s2 = str(s or "").strip().lower()
    if not s2:
        return ""
    if s2.startswith("#"):
        s2 = re.sub(r"^\s*#\s*pragma\s+hls\s+", "", s2, flags=re.I)
    if s2.startswith("set_directive_"):
        s2 = s2[len("set_directive_"):]
    s2 = s2.replace("-", "_")
    for fam in (
        "array_partition",
        "array_reshape",
        "bind_storage",
        "bind_op",
        "loop_flatten",
        "loop_tripcount",
        "dataflow",
        "pipeline",
        "unroll",
        "inline",
        "dependence",
        "allocation",
        "resource",
        "latency",
    ):
        if re.match(rf"^{re.escape(fam)}(?:\b|[\s_=])", s2):
            return fam
    return re.split(r"[\s_]+", s2, maxsplit=1)[0]


def _candidate_by_family(cands: List[str], family: str) -> Optional[str]:
    fam = _pragma_family(family)
    for c in cands or []:
        if _pragma_family(c) == fam:
            return str(c).strip()
    return None


def _words_for_match(value: Any) -> set[str]:
    text = json.dumps(value, ensure_ascii=False, sort_keys=True) if isinstance(value, (dict, list)) else str(value or "")
    return {w.lower() for w in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text)}


def _jaccard_words(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return float(inter) / float(union or 1)


def _kernel_relevance(current_kernel_id: Any, evidence_kernel_id: Any) -> float:
    cur = str(current_kernel_id or "").strip().lower()
    ev = str(evidence_kernel_id or "").strip().lower()
    if not cur or not ev:
        return 0.0
    if cur == ev:
        return 1.0
    cur_parts = [p for p in re.split(r"[/:_\-.]+", cur) if p]
    ev_parts = [p for p in re.split(r"[/:_\-.]+", ev) if p]
    score = _jaccard_words(set(cur_parts), set(ev_parts))
    if cur_parts and ev_parts and cur_parts[0] == ev_parts[0]:
        score = max(score, 0.45)
    return max(0.0, min(1.0, score))


def _semantic_role_tokens_from_text(text: Any) -> set[str]:
    s = str(text or "").lower()
    toks: set[str] = set()
    groups = {
        "load": ("load", "read", "input", "weights", "weight"),
        "weight": ("weight", "weights", "linear_proj", "skip_proj"),
        "embedding": ("embedding", "node_embedding", "feature", "features"),
        "output": ("dim_out", "output", "out", "store", "write"),
        "accumulate": ("accumulate", "sum", "reduce", "reduction", "partial"),
        "message": ("message", "passing", "edge", "gather", "scatter"),
        "adapter": ("adapter", "convert", "pack", "unpack"),
        "compute": ("compute", "conv", "linear", "matmul", "gemm"),
    }
    for name, keys in groups.items():
        if any(k in s for k in keys):
            toks.add(name)
    toks |= {w for w in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", s) if w in {
        "load", "weights", "weight", "embedding", "accumulate", "gather", "scatter", "message", "compute", "linear", "output", "input"
    }}
    return toks


def _slot_semantic_signature(slot: Dict[str, Any]) -> Dict[str, Any]:
    lf = dict(slot.get("loop_features") or {})
    af = dict(slot.get("array_features") or {})
    text = {
        "file": slot.get("file_rel"),
        "location": slot.get("location") or slot.get("target"),
        "anchor": slot.get("anchor"),
        "role": lf.get("role") or af.get("scope"),
        "tripcount": lf.get("tripcount_expr"),
        "reads": lf.get("array_reads"),
        "writes": lf.get("array_writes"),
        "candidates": slot.get("candidates"),
    }
    roles = _semantic_role_tokens_from_text(text)
    fams = {_pragma_family(c) for c in slot.get("candidates", []) if _pragma_family(c)}
    return {
        "roles": roles,
        "families": fams,
        "depth": lf.get("depth"),
        "trip_tokens": _words_for_match(lf.get("tripcount_expr")),
        "read_tokens": _words_for_match(lf.get("array_reads")),
        "write_tokens": _words_for_match(lf.get("array_writes")),
        "kind": slot.get("kind"),
    }


def _card_semantic_signature(card: Dict[str, Any]) -> Dict[str, Any]:
    props = dict(card.get("target_properties") or {})
    text = {
        "kernel": card.get("kernel_id"),
        "slot": card.get("slot_id"),
        "target": card.get("target_node"),
        "props": props,
        "candidate_pragmas": card.get("candidate_pragmas"),
        "neighbors": card.get("structural_neighbors"),
    }
    roles = _semantic_role_tokens_from_text(text)
    fams = _card_pragma_families(card)
    return {
        "roles": roles,
        "families": fams,
        "depth": props.get("depth"),
        "trip_tokens": _words_for_match(props.get("tripcount_expr")),
        "read_tokens": _words_for_match(props.get("array_reads") or props.get("reads")),
        "write_tokens": _words_for_match(props.get("array_writes") or props.get("writes")),
        "kind": props.get("kind"),
    }


def _card_kernel_id(card: Dict[str, Any]) -> str:
    props = dict(card.get("target_properties") or {})
    if card.get("kernel_id"):
        return str(card.get("kernel_id") or "")
    if props.get("kernel_id"):
        return str(props.get("kernel_id") or "")
    slot_id = str(card.get("slot_id") or "")
    m = re.match(r"slot::(?P<kernel>.+?)::", slot_id)
    if m:
        return m.group("kernel")
    _, kernel_from_target, _ = _split_target_node(card.get("target_node"))
    return kernel_from_target


def _num_similarity(a: Any, b: Any) -> float:
    try:
        af = float(a)
        bf = float(b)
    except Exception:
        return 0.5 if (a is None or b is None) else 0.0
    return 1.0 / (1.0 + abs(af - bf))


def _semantic_signature_similarity(slot_sig: Dict[str, Any], card_sig: Dict[str, Any]) -> float:
    role = _jaccard_words(set(slot_sig.get("roles") or set()), set(card_sig.get("roles") or set()))
    trip = _jaccard_words(set(slot_sig.get("trip_tokens") or set()), set(card_sig.get("trip_tokens") or set()))
    rw = 0.5 * _jaccard_words(set(slot_sig.get("read_tokens") or set()), set(card_sig.get("read_tokens") or set()))
    rw += 0.5 * _jaccard_words(set(slot_sig.get("write_tokens") or set()), set(card_sig.get("write_tokens") or set()))
    depth = _num_similarity(slot_sig.get("depth"), card_sig.get("depth"))
    kind = 1.0 if str(slot_sig.get("kind") or "").lower() == str(card_sig.get("kind") or "").lower() and slot_sig.get("kind") else 0.5
    # For HLS, matching symbolic loop dimensions such as EMB_DIM/dim_out can be
    # as informative as name-level role overlap across related kernels.
    return max(0.0, min(1.0, 0.35 * role + 0.30 * trip + 0.15 * rw + 0.10 * depth + 0.10 * kind))


def _split_target_node(target_node: Any) -> Tuple[str, str, str]:
    parts = str(target_node or "").split("::")
    if len(parts) >= 4 and parts[0] in {"loop", "array", "func", "function"}:
        return parts[0], parts[-2], parts[-1]
    return "", "", ""


def _slot_target_parts(slot: Dict[str, Any]) -> Tuple[str, str]:
    function = str(slot.get("function") or "").strip()
    target = str(slot.get("canonical_target") or slot.get("location") or slot.get("target") or "").strip()
    if not function and "/" in target:
        function = target.split("/", 1)[0]
    loop_or_name = str(slot.get("loop_label") or "").strip()
    if not loop_or_name and "/" in target:
        loop_or_name = target.rsplit("/", 1)[-1]
    if not loop_or_name:
        loop_or_name = str(slot.get("target") or "").strip()
    return function, loop_or_name


def _binding_strength(slot: Dict[str, Any], card: Dict[str, Any]) -> Tuple[str, float]:
    """Typed binding confidence between a mined slot and one KG card.

    Generic labels such as loop1 are only strong when the function also matches.
    This is important for slot-first HLS generation because the LLM may only fill
    listed slots; KG evidence must not make unrelated same-label loops look equal.
    """
    slot_func, slot_leaf = _slot_target_parts(slot)
    slot_func_l = slot_func.lower()
    slot_leaf_l = slot_leaf.lower()
    target = str(slot.get("canonical_target") or slot.get("location") or "").lower()
    cprops = dict(card.get("target_properties") or {})
    ckind, cfunc_from_id, cleaf_from_id = _split_target_node(card.get("target_node"))
    card_func = str(cprops.get("function") or cfunc_from_id or "").strip().lower()
    card_leaf = str(cprops.get("loop_key") or cprops.get("label") or cprops.get("name") or cleaf_from_id or "").strip().lower()
    card_target = f"{card_func}/{card_leaf}" if card_func and card_leaf else ""

    if target and card_target and target == card_target:
        return "exact_target", 0.98
    if card_func and card_leaf and slot_func_l == card_func and slot_leaf_l == card_leaf:
        return "exact_function_leaf", 0.95

    # Array slots often use candidate_targets rather than loop labels.
    if str(card.get("target_type") or "").lower() == "array":
        cand_targets = {str(x).strip().lower() for x in slot.get("candidate_targets", []) if str(x).strip()}
        aliases = {str(x).strip().lower() for x in slot.get("location_aliases", []) if str(x).strip()}
        if card_leaf and card_leaf in (cand_targets | aliases | {slot_leaf_l}):
            if not card_func or not slot_func_l or card_func == slot_func_l:
                return "exact_array", 0.90

    if card_func and slot_func_l == card_func:
        return "same_function", 0.55

    slot_role = str((slot.get("loop_features") or {}).get("role") or (slot.get("array_features") or {}).get("scope") or "").lower()
    card_role = str(cprops.get("role") or cprops.get("scope") or "").lower()
    if slot_role and card_role and slot_role == card_role:
        return "structural_role", 0.35

    # Same bare loop label without function context is weak by design.
    if card_leaf and slot_leaf_l == card_leaf and re.fullmatch(r"loop\d+", slot_leaf_l or ""):
        return "generic_loop_label", 0.08
    if card_leaf and slot_leaf_l == card_leaf:
        return "same_leaf_only", 0.15
    return "weak", 0.02


def _kg_card_qor_evidence(card: Dict[str, Any]) -> Dict[str, Any]:
    source_qor = card.get("source_qor") or {}
    if source_qor:
        return {
            "polarity": source_qor.get("polarity") or "unknown",
            "comparable": source_qor.get("comparable_within_source") is True,
            "speedup": source_qor.get("speedup"),
            "missing_fields": list(source_qor.get("missing_fields") or []),
            "confidence": 1.0 if source_qor.get("comparable_within_source") is True else 0.0,
        }
    q = card.get("qor_summary") or {}
    n_qor = float(q.get("n_qor") or 0.0)
    n_improved = float(q.get("n_latency_improved") or 0.0)
    best_speedup = float(q.get("best_speedup") or 0.0)
    explicit_speedup = card.get("speedup_vs_baseline")
    try:
        explicit_speedup_f = float(explicit_speedup) if explicit_speedup is not None else 0.0
    except (TypeError, ValueError):
        explicit_speedup_f = 0.0
    if best_speedup <= 0.0:
        best_speedup = explicit_speedup_f
    aggregate_comparable = n_qor > 0 and float(q.get("best_speedup") or 0.0) > 0.0
    explicitly_comparable = card.get("qor_comparable") is True
    comparable = aggregate_comparable or explicitly_comparable
    missing_fields: List[str] = []
    if not comparable:
        if card.get("baseline_latency") is None:
            missing_fields.append("baseline_latency")
        if card.get("design_latency") is None and card.get("latency") is None:
            missing_fields.append("design_latency")
        missing_fields.append("comparable_configuration")
    if not comparable:
        polarity = "unknown"
    elif n_improved > 0 or best_speedup > 1.0:
        polarity = "positive"
    elif best_speedup > 0.0 and best_speedup < 1.0:
        polarity = "negative"
    else:
        polarity = "neutral"
    return {
        "polarity": polarity,
        "comparable": comparable,
        "speedup": best_speedup if best_speedup > 0.0 else None,
        "missing_fields": sorted(set(missing_fields)),
        "confidence": 1.0 if comparable else 0.0,
    }


def _target_side_qor_gate(
    slot: Dict[str, Any],
    binding: Dict[str, Any],
    evidence_cards: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Keep cross-kernel QoR as a prior until the target supports its mechanism."""
    source_positive = bool(binding.get("positive_qor"))
    evidence_ids = {str(x) for x in (binding.get("evidence_ids") or []) if str(x)}
    bound_cards = [
        card
        for card in evidence_cards or []
        if not evidence_ids or str(card.get("evidence_id") or card.get("id") or "") in evidence_ids
    ]
    slot_families = {
        _pragma_family(candidate)
        for candidate in (slot.get("candidates") or slot.get("candidate_pragmas") or [])
        if _pragma_family(candidate)
    }
    card_families = set()
    direct_target_evidence = False
    for card in bound_cards:
        card_families.update(_card_pragma_families(card))
        applicability = card.get("target_applicability") or {}
        direct_target_match = applicability.get("direct_target_comparable")
        if direct_target_match is None:
            direct_target_match = applicability.get("same_kernel")
        direct_target_evidence = direct_target_evidence or bool(
            direct_target_match or applicability.get("transfer_validated")
        )

    matched_families = slot_families & card_families
    diagnostic = slot.get("diagnostic_evidence") or {}
    causal_families = set(diagnostic.get("causal_families_supported") or [])
    causal_match = sorted(matched_families & causal_families)
    criticality_gate = diagnostic.get("criticality_gate") or {}
    low_impact_rejected = bool(criticality_gate.get("hard_reject"))
    target_supported = bool(direct_target_evidence or (causal_match and not low_impact_rejected))
    eligible = bool(source_positive and target_supported)
    if not source_positive:
        status = "source_qor_not_positive"
    elif direct_target_evidence:
        status = "direct_or_validated_target_evidence"
    elif low_impact_rejected:
        status = "target_low_top_latency_impact"
    elif causal_match:
        status = "target_diagnostic_causal_match"
    else:
        status = "mechanism_prior_only"
    return {
        "source_positive_qor": source_positive,
        "eligible_positive_qor": eligible,
        "target_supported": target_supported,
        "status": status,
        "matched_families": sorted(matched_families),
        "causal_family_matches": causal_match,
        "criticality_gate": criticality_gate,
        "evidence_ids": sorted(evidence_ids),
    }


def _kg_card_positive_qor(card: Dict[str, Any]) -> Tuple[bool, float, float]:
    q = card.get("qor_summary") or {}
    n_qor = float(q.get("n_qor") or 0.0)
    n_improved = float(q.get("n_latency_improved") or 0.0)
    evidence = _kg_card_qor_evidence(card)
    best_speedup = float(evidence.get("speedup") or 0.0)
    positive = evidence.get("polarity") == "positive"
    improvement_rate = (n_improved / n_qor) if n_qor > 0 else 0.0
    return positive, improvement_rate, best_speedup


def _card_pragma_families(card: Dict[str, Any]) -> set[str]:
    fams = {_pragma_family(c) for c in (card.get("candidate_pragmas") or []) if _pragma_family(c)}
    fams |= {_pragma_family(c) for c in (card.get("pragma_families") or []) if _pragma_family(c)}
    for d in card.get("directives") or []:
        if isinstance(d, dict):
            fams.add(_pragma_family(d.get("kind") or d.get("type") or d.get("raw") or ""))
        else:
            fams.add(_pragma_family(d))
    return {x for x in fams if x}


def _iter_card_neighbors(card: Dict[str, Any]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for key in ("code_dataflow_neighbors", "slot_context_neighbors", "structural_neighbors"):
        value = card.get(key)
        if isinstance(value, list):
            out.extend([x for x in value if isinstance(x, dict)])
        elif isinstance(value, dict):
            out.append(value)
    return out


def _neighbor_slot_line(slot_id: str) -> Tuple[str, int]:
    # Expected KG slot id shape: slot::<kernel_id>::<file_rel>:<line>::<site>.
    m = re.search(r"slot::[^:]+::(?P<file>.+):(?P<line>\d+)::", str(slot_id or ""))
    if not m:
        return "", 0
    return m.group("file").replace("\\", "/"), int(m.group("line"))


def _kg_neighbor_slot_binding(slot: Dict[str, Any], evidence_cards: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not evidence_cards:
        return {"score": 0.0, "confidence": 0.0, "level": "none", "positive_qor": False, "evidence_ids": []}
    slot_file = str(slot.get("file_rel") or "").replace("\\", "/")
    slot_line = int(slot.get("insert_before_line") or 0)
    slot_func, slot_leaf = _slot_target_parts(slot)
    slot_func_l = slot_func.lower()
    slot_leaf_l = slot_leaf.lower()
    slot_fams = {_pragma_family(c) for c in slot.get("candidates", []) if _pragma_family(c)}
    best = {"score": 0.0, "confidence": 0.0, "level": "none", "positive_qor": False, "evidence_ids": []}
    for card in evidence_cards:
        card_fams = _card_pragma_families(card)
        fam_match = bool(slot_fams & card_fams) or not card_fams
        positive, improvement_rate, best_speedup = _kg_card_positive_qor(card)
        for nb in _iter_card_neighbors(card):
            nb_text = json.dumps(nb, ensure_ascii=False, sort_keys=True).lower()
            nb_file, nb_line = _neighbor_slot_line(str(nb.get("slot_id") or nb.get("id") or ""))
            level = "none"
            confidence = 0.0
            if nb_file and slot_file and nb_file == slot_file and nb_line == slot_line:
                level, confidence = "kg_neighbor_exact_slot_line", 0.96
            elif slot_file and slot_file.lower() in nb_text and slot_line and str(slot_line) in nb_text:
                level, confidence = "kg_neighbor_file_line_text", 0.86
            elif slot_func_l and slot_leaf_l and slot_func_l in nb_text and slot_leaf_l in nb_text:
                level, confidence = "kg_neighbor_function_leaf", 0.72
            elif slot_func_l and slot_func_l in nb_text:
                level, confidence = "kg_neighbor_same_function", 0.45
            if confidence <= 0.0:
                continue
            score = 10.0 * confidence
            if fam_match:
                score += 3.0
            if positive:
                score += 2.0 * max(0.25, improvement_rate) + min(2.0, max(0.0, best_speedup - 1.0))
            if score > float(best["score"]):
                best = {
                    "score": round(score, 3),
                    "confidence": round(confidence, 3),
                    "level": level,
                    "positive_qor": bool(positive and fam_match),
                    "evidence_ids": [str(card.get("evidence_id") or "")],
                    "family_match": bool(fam_match),
                    "improvement_rate": round(improvement_rate, 3),
                    "best_speedup": best_speedup or None,
                }
    return best


def _kg_semantic_qor_slot_binding(slot: Dict[str, Any], evidence_cards: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Propagate positive QoR evidence by task and code-structure relevance.

    This is intentionally conservative: exact target matches still dominate, but
    cross-task evidence can support a current slot when the task names are
    related, pragma families match, and semantic/code-structure roles align.
    """
    if not evidence_cards:
        return {"score": 0.0, "confidence": 0.0, "level": "none", "positive_qor": False, "evidence_ids": []}
    slot_sig = _slot_semantic_signature(slot)
    slot_fams = set(slot_sig.get("families") or set())
    current_kernel_id = slot.get("current_kernel_id") or slot.get("kernel_id")
    best = {
        "score": 0.0,
        "confidence": 0.0,
        "level": "none",
        "positive_qor": False,
        "evidence_ids": [],
    }
    for card in evidence_cards:
        positive, improvement_rate, best_speedup = _kg_card_positive_qor(card)
        if not positive:
            continue
        card_sig = _card_semantic_signature(card)
        card_fams = set(card_sig.get("families") or set())
        fam_match = bool(slot_fams & card_fams)
        if not fam_match:
            continue
        task_rel = _kernel_relevance(current_kernel_id, _card_kernel_id(card))
        struct_rel = _semantic_signature_similarity(slot_sig, card_sig)
        slot_roles = set(slot_sig.get("roles") or set())
        card_roles = set(card_sig.get("roles") or set())
        high_value_slot_role = bool(
            ({"load", "weight", "output"} <= slot_roles)
            or ({"accumulate", "output"} <= slot_roles)
            or ({"embedding", "output"} <= slot_roles)
        )
        # Many HLS KG evidence cards only expose target function/loop names, not
        # full array-flow metadata. For related tasks, let a high-value current
        # slot role receive QoR support from same-family positive evidence when
        # the evidence target is at least compute/output/embedding/accumulate
        # related. This keeps the support task- and code-structure-dependent.
        if (
            task_rel >= 0.45
            and high_value_slot_role
            and (card_roles & {"compute", "output", "embedding", "accumulate", "message", "adapter"})
        ):
            struct_rel = max(struct_rel, 0.36)
        # Same benchmark family with a clear semantic-role match is useful even
        # when loop/function names differ across kernels.
        confidence = 0.35 * task_rel + 0.65 * struct_rel
        if task_rel < 0.35 or struct_rel < 0.30 or confidence < 0.38:
            continue
        score = 10.0 * confidence
        score += 3.0
        score += 3.0 * max(0.25, improvement_rate)
        score += min(3.0, max(0.0, float(best_speedup or 0.0) - 1.0))
        if score > float(best["score"]):
            best = {
                "score": round(score, 3),
                "confidence": round(confidence, 3),
                "level": "semantic_task_structure_qor",
                "positive_qor": True,
                "evidence_ids": [str(card.get("evidence_id") or "")],
                "family_match": True,
                "improvement_rate": round(improvement_rate, 3),
                "best_speedup": best_speedup or None,
                "task_relevance": round(task_rel, 3),
                "structure_relevance": round(struct_rel, 3),
                "semantic_roles": sorted(slot_sig.get("roles") or []),
            }
    return best


def _stronger_binding(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    return b if float(b.get("score") or 0.0) > float(a.get("score") or 0.0) else a


def _kg_card_slot_binding(slot: Dict[str, Any], evidence_cards: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Return typed KG binding details for a slot.

    The score is used only for recommendation ordering and prompt features; final
    generated pragmas still must pass exact candidate validation.
    """
    if not evidence_cards:
        return {"score": 0.0, "confidence": 0.0, "level": "none", "positive_qor": False, "evidence_ids": []}
    slot_fams = {_pragma_family(c) for c in slot.get("candidates", []) if _pragma_family(c)}
    best = {"score": 0.0, "confidence": 0.0, "level": "none", "positive_qor": False, "evidence_ids": []}
    for card in evidence_cards:
        card_fams = _card_pragma_families(card)
        fam_match = bool(slot_fams & card_fams)
        level, confidence = _binding_strength(slot, card)
        positive, improvement_rate, best_speedup = _kg_card_positive_qor(card)
        family_score = 4.0 if fam_match else 0.0
        score = 10.0 * confidence + family_score
        if positive and fam_match:
            score += 4.0 * max(0.25, improvement_rate) + min(3.0, max(0.0, best_speedup - 1.0))
        elif positive and confidence >= 0.55:
            score += 1.0
        elif fam_match:
            score += 0.5
        if not fam_match and confidence < 0.90:
            score *= 0.35
        if score > float(best["score"]):
            best = {
                "score": round(score, 3),
                "confidence": round(confidence, 3),
                "level": level,
                "positive_qor": bool(positive and fam_match and confidence >= 0.35),
                "evidence_ids": [str(card.get("evidence_id") or "")],
                "family_match": bool(fam_match),
                "improvement_rate": round(improvement_rate, 3),
                "best_speedup": best_speedup or None,
            }
    return best


def _normalize_pragma_line(line: str, cands: List[str]) -> Optional[str]:
    ln = str(line or "").strip()
    if not ln:
        return None
    if not ln.lower().startswith("#pragma hls"):
        fam = _pragma_family(ln)
        hit = _candidate_by_family(cands, fam)
        if hit:
            return hit
        if fam:
            return f"#pragma HLS {fam.upper()}"
        return None
    fam = _pragma_family(ln)
    hit = _candidate_by_family(cands, fam)
    if hit and (("factor=" not in ln.lower() and "factor=" in hit.lower()) or ("ii=" not in ln.lower() and "ii=" in hit.lower()) or ("dim=" not in ln.lower() and "dim=" in hit.lower())):
        return hit
    if any(tok in ln for tok in ["`", " applied to ", " inside ", " corresponds to ", " description "]):
        return hit or None
    return re.sub(r"\s+", " ", ln)

def _parse_slot_pragma_lines(text: str, allowed_slot_ids: List[str], slot_candidates: Dict[str, List[str]]) -> Dict[str, str]:
    allowed = set(allowed_slot_ids)
    out: Dict[str, List[str]] = {}
    txt = text or ""

    for m in re.finditer(r'"(DP_\d+)"\s*:\s*"((?:\\.|[^"\\])*)"', txt):
        sid = m.group(1).strip()
        if sid not in allowed:
            continue
        raw_value = m.group(2)
        try:
            value = json.loads(f'"{raw_value}"')
        except Exception:
            value = raw_value.replace("\\n", "\n").replace('\\"', '"')
        for raw_line in str(value or "").splitlines():
            pragma = _normalize_pragma_line(raw_line, slot_candidates.get(sid, []))
            if pragma:
                out.setdefault(sid, []).append(pragma)

    for m in re.finditer(r"\|\s*`?(DP_\d+)`?\s*\|\s*`?([^|`\n]+)`?\s*\|", txt):
        sid = m.group(1).strip()
        if sid not in allowed:
            continue
        pragma = _normalize_pragma_line(m.group(2), slot_candidates.get(sid, []))
        if pragma:
            out.setdefault(sid, []).append(pragma)

    for line in txt.splitlines():
        line = line.strip()
        if not line:
            continue
        m = re.search(r"\b(DP_\d+)\b", line)
        if not m:
            continue
        sid = m.group(1)
        if sid not in allowed:
            continue
        if sid in out:
            continue
        pm = re.search(r"(#\s*pragma\s+HLS[^\n|`]+)", line, re.I)
        if pm:
            pragma = _normalize_pragma_line(pm.group(1), slot_candidates.get(sid, []))
            if pragma:
                out.setdefault(sid, []).append(pragma)
                continue
        for fam in ("pipeline", "unroll", "dataflow", "array_partition", "inline", "loop_flatten"):
            if re.search(rf"\b{fam}\b", line, re.I):
                pragma = _normalize_pragma_line(fam, slot_candidates.get(sid, []))
                if pragma:
                    out.setdefault(sid, []).append(pragma)
                break

    return {k: "\n".join(v) for k, v in out.items() if v}


def _fills_list_to_dict(items: Any) -> Dict[str, str]:
    out: Dict[str, List[str]] = {}
    if not isinstance(items, list):
        return {}
    flat: List[Any] = []

    def visit(x: Any) -> None:
        if isinstance(x, list):
            for y in x:
                visit(y)
        else:
            flat.append(x)

    visit(items)
    for item in flat:
        if not isinstance(item, dict):
            continue
        sid = str(item.get("slot_id") or item.get("slot") or "").strip()
        pragma = item.get("pragma") or item.get("pragmas") or item.get("fill") or item.get("line")
        if not sid or pragma is None:
            continue
        if isinstance(pragma, list):
            lines = [str(x).strip() for x in pragma if str(x).strip()]
            pragma_s = "\n".join(lines)
        else:
            pragma_s = str(pragma).strip()
        if pragma_s:
            out.setdefault(sid, []).append(pragma_s)
    return {k: "\n".join(v) for k, v in out.items() if v}


def _pragma_lines_from_value(value: Any) -> List[str]:
    """Normalize one slot's fill payload into pragma lines."""
    if value is None:
        return []
    if isinstance(value, list):
        lines: List[str] = []
        for item in value:
            if isinstance(item, dict):
                item = item.get("pragma") or item.get("pragmas") or item.get("fill") or item.get("line") or item.get("text")
            lines.extend(_pragma_lines_from_value(item))
        return lines
    return [ln.rstrip() for ln in str(value).splitlines() if ln.strip()]
