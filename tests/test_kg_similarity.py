import pytest

from uatu.kg_similarity import (
    _access_similarity,
    _code_dataflow_similarity,
    _jaccard,
    _signature,
    _slot_context_similarity,
    _weighted_mean,
)


def _loop_sig(**overrides):
    sig = {
        "loop_kind": "for",
        "loop_depth": 1,
        "nested_loop_count": 0,
        "tripcount_tokens": {"i", "n"},
        "read_arrays": set(),
        "write_arrays": set(),
        "access_expr_tokens": set(),
        "call_tokens": set(),
        "reduction_like": False,
        "description_tokens": set(),
        "text_tokens": set(),
    }
    sig.update(overrides)
    return sig


def test_jaccard_of_two_empty_sets_is_no_evidence():
    assert _jaccard(set(), set()) is None
    assert _jaccard({"a"}, set()) == 0.0
    assert _jaccard({"a", "b"}, {"b", "c"}) == pytest.approx(1 / 3)


def test_weighted_mean_renormalizes_over_informative_parts():
    assert _weighted_mean([(0.5, 1.0), (0.5, None)]) == pytest.approx(1.0)
    assert _weighted_mean([(0.3, 1.0), (0.1, 0.0), (0.6, None)]) == pytest.approx(0.75)
    assert _weighted_mean([(0.5, None)]) is None


def test_access_similarity_needs_an_array_on_some_side():
    assert _access_similarity(_loop_sig(), _loop_sig()) is None
    read_only_disjoint = _access_similarity(_loop_sig(read_arrays={"x"}), _loop_sig(read_arrays={"y"}))
    assert read_only_disjoint == pytest.approx(0.10 / 0.55)
    same = _access_similarity(
        _loop_sig(read_arrays={"x"}, write_arrays={"y"}), _loop_sig(read_arrays={"x"}, write_arrays={"y"})
    )
    assert same == pytest.approx(1.0)


def test_call_free_loops_get_no_call_context_credit():
    a = _loop_sig(read_arrays={"x"}, write_arrays={"y"}, access_expr_tokens={"x", "i"})
    b = _loop_sig(read_arrays={"p"}, write_arrays={"q"}, access_expr_tokens={"p", "j"})
    sim = _code_dataflow_similarity(a, b)
    assert sim["call_context_similarity"] is None
    assert sim["functional_description_similarity"] is None
    assert sim["evidence_weight"] == pytest.approx(0.24 + 0.30 + 0.20 + 0.08)
    # loop nest 1.0, array r/w 0.1 (role agreement only), access expr 0.0, reduction 1.0
    assert sim["score"] == pytest.approx((0.24 * 1.0 + 0.30 * 0.10 + 0.20 * 0.0 + 0.08 * 1.0) / 0.82)


def test_slot_context_score_ignores_missing_access_evidence():
    base = {
        "target_type": "Function",
        "slot_kind": "function_entry",
        "loop_kind": "",
        "loop_depth": None,
        "tripcount_tokens": set(),
        "read_arrays": set(),
        "write_arrays": set(),
        "families": {"dataflow"},
        "text_tokens": {"function"},
    }
    sim = _slot_context_similarity(dict(base), dict(base))
    assert sim["access_similarity"] is None
    assert sim["evidence_weight"] == pytest.approx(0.65)
    assert sim["structural_similarity"] == pytest.approx(0.75)


def test_slot_text_tokens_exclude_kernel_identity_and_location():
    slot = {
        "node_id": "slot::suiteA/kern::top.cpp:42::loop_header",
        "properties": {
            "kernel_id": "suiteA/kern",
            "target_node": "loop::suiteA/kern::f::L",
            "target_type": "Loop",
            "slot_kind": "loop_header",
            "positive_mechanism_families": ["pipeline"],
        },
    }
    program_nodes = {
        "loop::suiteA/kern::f::L": {
            "node_id": "loop::suiteA/kern::f::L",
            "type": "Loop",
            "properties": {
                "kernel_id": "suiteA/kern",
                "file_rel": "top.cpp",
                "path": "/abs/dir/suiteA/kern/top.cpp",
                "line_start": 42,
                "line_end": 57,
                "body_begin_line": 43,
                "kind": "for",
                "depth": 1,
                "label": "row_loop",
                "tripcount_expr": "i < 128",
            },
        }
    }
    tokens = _signature(slot, program_nodes, [])["text_tokens"]
    assert {"for", "row_loop", "128", "pipeline"} <= tokens
    assert not tokens & {"suitea", "kern", "top", "cpp", "abs", "dir", "42", "57", "43", "kernel_id", "file_rel"}
