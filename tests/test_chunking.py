"""Shared overlap, continuity and final legal-slot reference regressions."""

import pytest
from uatu.build_index import make_chunks_for_doc
from uatu.chunking import _TOKEN_RE, overlapping_chunk_spans
from uatu.plan_llm_compact import _filter_rag_evidence_projection
from uatu.retrieval import pack_direct_topk_chunk_evidence


@pytest.mark.parametrize("structural", [False, True])
def test_overlap_is_exact_bounded_and_covers_the_view(structural):
    text = "## DSE_SOURCE_FILE:kernel.cpp\nvoid top() {\n" + "a[i] += b[i];\n" * 250 + "}\n"
    rows = overlapping_chunk_spans(text, chunk_tokens=500, overlap_tokens=50,
                                   max_chars=3000, code_aware=structural)
    assert len(rows) > 2
    tokens = _TOKEN_RE.findall(text)
    rebuilt = []
    for i, row in enumerate(rows):
        assert row["text"] == text[row["char_start"]:row["char_end"]]
        assert len(row["text"]) <= 3000
        part = _TOKEN_RE.findall(row["text"])
        assert len(part) <= 500
        overlap = row["overlap_previous_tokens"]
        assert 0 <= overlap <= 50
        if i:
            previous = rows[i - 1]
            assert row["token_start"] <= previous["token_end"]
            assert row["token_end"] > previous["token_end"]
            assert overlap > 0
            assert rebuilt[-overlap:] == part[:overlap]
        rebuilt.extend(part[overlap:])
    assert rebuilt == tokens


@pytest.mark.parametrize("view", ["code_aware"])
def test_all_views_expose_continuity_without_fetching_siblings(view):
    pragmas = [f"set_directive_pipeline -II 2 top/L{i}" for i in range(80)]
    text = "KERNEL_ID: sample\n\n## DIRECTIVE_SUMMARY\n" + "\n".join(pragmas)
    doc = {"doc_id": "p0", "parent_dsepoint_id": "p0", "kernel_id": "sample",
           "canonical_document_sha256": "hash", "text": text, "historical_directives": pragmas}
    chunks = make_chunks_for_doc(doc, index_strategy=view, schema="hls", chunk_tokens=500,
                                 overlap_tokens=50, max_section_chars=3000)
    assert len(chunks) > 1
    for i, chunk in enumerate(chunks):
        c = chunk["continuity"]
        assert c["chunk_order"] == i and c["chunk_count"] == len(chunks)
        assert len(_TOKEN_RE.findall(chunk["text"])) <= 500
        assert len(chunk["text"]) <= 3000
        assert c["previous_chunk_id"] == (chunks[i - 1]["chunk_id"] if i else None)
    evidence, records = pack_direct_topk_chunk_evidence(chunks, [1], max_chars=16000, max_chunks=1)
    assert len(records) == 1
    assert '"chunk_order": 1' in evidence and '"view_sha256"' in evidence


def test_sync_removes_only_invalid_bindings_and_their_relations():
    rows = [{"bindings": [{"target_slot_id": "DP_valid", "target_action_key": "valid"},
                           {"target_slot_id": "DP_hidden", "target_action_key": "hidden"}],
             "mechanism_relations": [{"from_target_action_key": "valid", "to_target_action_key": "hidden"}]}]
    out = _filter_rag_evidence_projection(rows, {"DP_valid", "DP_legal_unbound"})
    assert out[0]["mapped_slot_ids"] == ["DP_valid"]
    assert out[0]["mapped_action_count"] == 1
    assert not out[0].get("mechanism_relations")


def test_long_identifier_report_line_does_not_stall_structural_scan():
    text = "## REPORT\n" + "value_with_long_identifier_0001 " * 500 + "\nnext line\n"
    rows = overlapping_chunk_spans(text, chunk_tokens=500, overlap_tokens=50,
                                   max_chars=3000, code_aware=True)
    assert all(len(row["text"]) <= 3000 for row in rows)
