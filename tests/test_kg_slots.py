import json

from uatu.kg_align import load_jsonl
from uatu.kg_slots import build_slot_kg


def _node(node_id, node_type, **properties):
    return {"node_id": node_id, "type": node_type, "properties": properties, "provenance": {}}


def _edge(src, dst, edge_type):
    return {"src": src, "dst": dst, "type": edge_type, "properties": {}, "provenance": {}}


def _write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _graph(tmp_path, *, runs):
    """Kernel `k`: one loop and two arrays declared on the same source line.

    `runs` maps a design-point name to its speedup; every run carries one
    directive on the loop and one on each array.
    """
    program = [
        _node("loop::k::f::L", "Loop", kernel_id="k", file_rel="top.cpp", line_start=10, line_end=20),
        _node("array::k::f::A", "Array", kernel_id="k", file_rel="top.cpp", line=5, name="A"),
        _node("array::k::f::B", "Array", kernel_id="k", file_rel="top.cpp", line=5, name="B"),
    ]
    run_nodes, run_edges = [], []
    for name, speedup in runs.items():
        run_id = f"run::k::dsepoint::{name}"
        qor_id = f"qor_delta::{run_id}"
        run_nodes.append(_node(run_id, "Run", kernel_id="k", run_kind="dsepoint"))
        run_nodes.append(
            _node(qor_id, "QoRDelta", kernel_id="k", run_id=run_id, speedup_vs_baseline=speedup, latency_improved=True)
        )
        for family, target in (("pipeline", "loop::k::f::L"), ("array_partition", "array::k::f::A"), ("array_partition", "array::k::f::B")):
            directive_id = f"directive::{run_id}::{family}::{target}"
            run_nodes.append(
                _node(directive_id, "Directive", kernel_id="k", run_id=run_id, family=family, target=target.split("::")[-1], raw="")
            )
            run_edges += [
                _edge(directive_id, target, "APPLIES_TO"),
                _edge(directive_id, run_id, "OBSERVED_IN"),
                _edge(directive_id, qor_id, "SUPPORTED_BY"),
            ]
    _write(tmp_path / "program_nodes.jsonl", program)
    _write(tmp_path / "run_nodes.jsonl", run_nodes)
    _write(tmp_path / "run_edges.jsonl", run_edges)
    return tmp_path


def test_arrays_on_one_line_get_their_own_slot(tmp_path):
    kg_dir = _graph(tmp_path, runs={"p0": 2.0})
    stats = build_slot_kg(kg_dir)
    assert stats["n_slots"] == 3
    assert stats["n_evidence_cards"] == 3
    slots = [row for row in load_jsonl(kg_dir / "slot_nodes.jsonl") if row["type"] == "InsertionSlot"]
    targets = {row["properties"]["target_node"]: row["node_id"] for row in slots}
    assert set(targets) == {"loop::k::f::L", "array::k::f::A", "array::k::f::B"}
    assert targets["array::k::f::A"] != targets["array::k::f::B"]
    assert targets["loop::k::f::L"] == "slot::k::top.cpp:10::loop_header"


def test_card_keeps_every_supporting_run(tmp_path):
    runs = {f"p{i:02d}": 1.0 + i for i in range(12)}
    kg_dir = _graph(tmp_path, runs=runs)
    build_slot_kg(kg_dir)
    for card in load_jsonl(kg_dir / "evidence_cards.jsonl"):
        assert len(card["supported_by_runs"]) == 12
        assert len(card["supported_by_qor"]) == 12


def test_best_historical_run_is_the_fastest_not_the_first_id(tmp_path):
    kg_dir = _graph(tmp_path, runs={"a_first": 1.5, "m_fastest": 9.0, "z_last": 3.0})
    build_slot_kg(kg_dir)
    for card in load_jsonl(kg_dir / "evidence_cards.jsonl"):
        assert card["best_historical_run"] == "run::k::dsepoint::m_fastest"
