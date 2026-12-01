import hashlib

import pytest
from uatu.run_grid import _verify_task_runtime_expectation


def test_runtime_provenance_uses_ranked_chunks_without_parent_documents():
    chunks = [{"chunk_id": str(i), "parent_dsepoint_id": f"p{i}"} for i in range(3)]
    records = [{"parent_dsepoint_id": f"p{i}"} for i in range(3)]
    expected = {
        "query_sha256": hashlib.sha256(b"q").hexdigest(),
        "context_sha256": hashlib.sha256(b"evidence").hexdigest(),
        "action_surface_sha256": hashlib.sha256(b"{}").hexdigest(),
        "retrieved_parent_ids_top12": ["p0", "p1", "p2"],
        "packed_parent_ids": ["p0", "p1", "p2"],
    }
    kwargs = {"kernel_id": "target", "expected": expected, "query": "q", "target_profile": {},
              "context": "evidence", "chunks": chunks, "ranked_chunk_indices": [0, 1, 2],
              "retrieval_meta": {"context_records": records}}
    _verify_task_runtime_expectation(**kwargs)
    kwargs["ranked_chunk_indices"] = [0, 2, 1]
    with pytest.raises(SystemExit, match="retrieved_parent_ids_top12"):
        _verify_task_runtime_expectation(**kwargs)
