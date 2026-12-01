from uatu.kg_build import (
    _align_source_pragma_line,
    _baseline_anchor_line_for_source_pragma,
    _baseline_previous_line_for_source_pragma,
    _parse_historical_directive,
)


def _node(node_id, node_type, **properties):
    return {"node_id": node_id, "type": node_type, "properties": properties}


def test_parse_source_pragma_preserves_raw_location_and_family():
    raw = "top.cpp:147: #pragma HLS ARRAY_PARTITION variable=buf cyclic factor=4 dim=1"
    directive = _parse_historical_directive(raw, "unused/opt.tcl")
    assert directive.raw == raw
    assert directive.kind == "array_partition"
    assert directive.target == "buf"
    assert directive.file_rel == "top.cpp"
    assert directive.source_line == 147


def test_source_pragma_prefers_smallest_enclosing_loop():
    lookup = {
        "nodes": {
            "outer": _node(
                "outer", "Loop", kernel_id="k", file_rel="top.cpp", line_start=100, line_end=200
            ),
            "inner": _node(
                "inner", "Loop", kernel_id="k", file_rel="top.cpp", line_start=140, line_end=160
            ),
            "fn": _node(
                "fn", "Function", kernel_id="k", file_rel="top.cpp", line_start=90, line_end=220
            ),
        }
    }
    aligned = _align_source_pragma_line(
        kernel_id="k",
        family="pipeline",
        target="",
        file_rel="dir/top.cpp",
        source_line=147,
        program_lookup=lookup,
    )
    assert aligned["status"] == "aligned"
    assert aligned["target_node"] == "inner"
    assert aligned["method"] == "source_pragma_line_smallest_loop"


def test_source_pragma_line_is_mapped_to_baseline_after_insertions(tmp_path):
    baseline = tmp_path / "baseline"
    dse = tmp_path / "dse"
    baseline.mkdir()
    dse.mkdir()
    (baseline / "top.cpp").write_text("for (int i = 0; i < n; ++i) {\n  sum += a[i];\n}\n")
    (dse / "top.cpp").write_text(
        "for (int i = 0; i < n; ++i) {\n#pragma HLS PIPELINE II=1\n  sum += a[i];\n}\n"
    )
    assert _baseline_anchor_line_for_source_pragma(
        dse_root=str(dse),
        baseline_root=str(baseline),
        file_rel="top.cpp",
        pragma_line=2,
    ) == 2


def _nested_lookup():
    # for outer {            line 10
    #   <pragma A>
    #   for inner {          line 11
    #     <pragma B>
    #     body;              line 12
    #   }                    line 13
    #   <pragma C>
    # }                      line 14
    return {
        "nodes": {
            "outer": _node("outer", "Loop", kernel_id="k", file_rel="top.cpp", line_start=10, line_end=14),
            "inner": _node("inner", "Loop", kernel_id="k", file_rel="top.cpp", line_start=11, line_end=13),
            "fn": _node("fn", "Function", kernel_id="k", file_rel="top.cpp", line_start=9, line_end=15),
        }
    }


def _owner(previous_line, next_line):
    return _align_source_pragma_line(
        kernel_id="k",
        family="pipeline",
        target="",
        file_rel="top.cpp",
        source_line=next_line,
        previous_line=previous_line,
        program_lookup=_nested_lookup(),
    )


def test_pragma_before_a_nested_loop_belongs_to_the_enclosing_loop():
    aligned = _owner(previous_line=10, next_line=11)  # pragma A
    assert aligned["target_node"] == "outer"
    assert aligned["method"] == "source_pragma_enclosing_loop_body"
    # Without the preceding statement the old next-statement rule picks the nested loop.
    assert _owner(previous_line=None, next_line=11)["target_node"] == "inner"


def test_pragma_inside_or_after_a_nested_loop():
    assert _owner(previous_line=11, next_line=12)["target_node"] == "inner"  # pragma B
    assert _owner(previous_line=13, next_line=14)["target_node"] == "outer"  # pragma C


def test_pragma_before_the_outermost_loop_belongs_to_the_function():
    aligned = _owner(previous_line=9, next_line=10)
    assert aligned["target_node"] == "fn"
    assert aligned["target_type"] == "Function"


def test_previous_statement_line_is_mapped_to_baseline(tmp_path):
    baseline = tmp_path / "baseline"
    dse = tmp_path / "dse"
    baseline.mkdir()
    dse.mkdir()
    (baseline / "top.cpp").write_text(
        "for (int i = 0; i < n; ++i) {\n  for (int j = 0; j < m; ++j) {\n    s += a[i][j];\n  }\n}\n"
    )
    (dse / "top.cpp").write_text(
        "for (int i = 0; i < n; ++i) {\n#pragma HLS PIPELINE II=2\n\n  for (int j = 0; j < m; ++j) {\n"
        "#pragma HLS UNROLL\n    s += a[i][j];\n  }\n}\n"
    )
    kwargs = dict(dse_root=str(dse), baseline_root=str(baseline), file_rel="top.cpp")
    assert _baseline_previous_line_for_source_pragma(pragma_line=2, **kwargs) == 1
    assert _baseline_anchor_line_for_source_pragma(pragma_line=2, **kwargs) == 2
    assert _baseline_previous_line_for_source_pragma(pragma_line=5, **kwargs) == 2
    assert _baseline_anchor_line_for_source_pragma(pragma_line=5, **kwargs) == 3
