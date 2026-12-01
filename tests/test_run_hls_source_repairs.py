from pathlib import Path

from uatu import run_hls


GIN_UNREPAIRED_SOURCE = """\
void GIN_compute_graphs(bool reload_weights[], int num_graphs) {
    for (int graph = 0, weights_ndx = -1; graph < num_graphs; graph++) {
        bool reload_weights_graph = reload_weights[graph];

        load_graph();
    }
}
"""


class _FailedProcess:
    pid = 1

    def wait(self, timeout=None):
        return 1


def test_candidate_override_is_repaired_after_staging(tmp_path, monkeypatch):
    kernel_dir = tmp_path / "kernel"
    source = kernel_dir / "src" / "GIN_compute.cc"
    source.parent.mkdir(parents=True)
    source.write_text(GIN_UNREPAIRED_SOURCE, encoding="utf-8")

    dataset_tcl = kernel_dir / "dataset_hls.tcl"
    dataset_tcl.write_text(
        "open_project project\n"
        "set_top GIN_compute_graphs\n"
        "add_files src/GIN_compute.cc\n"
        "open_solution solution1\n"
        "csynth_design\n"
        "exit\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(run_hls.subprocess, "Popen", lambda *args, **kwargs: _FailedProcess())
    monkeypatch.setattr(run_hls, "_find_settings", lambda _root: None)
    monkeypatch.setattr(run_hls, "_vitis_hls_bin", lambda _root: "vitis_hls")

    ok, run_dir, _metrics, _log, _report, meta = run_hls.run_vitis_hls(
        kernel_id="flowgnn/gin",
        kernel_dir=str(kernel_dir),
        dataset_tcl=str(dataset_tcl),
        directives=[],
        code_overrides={"src/GIN_compute.cc": GIN_UNREPAIRED_SOURCE},
        run_key="candidate-source-repair-order",
        work_root=str(tmp_path / "runs"),
        vitis_root="",
        reuse_cache=False,
        verification_mode="synth_only",
    )

    assert not ok
    staged_source = (Path(run_dir) / "src" / "GIN_compute.cc").read_text(encoding="utf-8")
    assert "if (reload_weights_graph)" in staged_source
    assert "node_mlp_1_weights[weights_ndx]" in staged_source
    assert [item["type"] for item in meta["applied_source_repairs"]] == [
        "restore_flowgnn_gin_weight_reload"
    ]
    override_meta = meta["code_overrides"]["src/GIN_compute.cc"]
    assert override_meta["repaired_after_override"] is True
    assert override_meta["sha_final"] != override_meta["sha_after"]


def test_external_sourced_driver_uses_target_environment_and_relative_source(tmp_path, monkeypatch):
    baseline = tmp_path / "baseline"
    source = baseline / "source"
    source.mkdir(parents=True)
    baseline_source = "void vadd() {}\n"
    generated_source = "#pragma HLS INLINE\nvoid vadd() {}\n"
    (source / "combined.cpp").write_text(baseline_source, encoding="utf-8")
    driver = baseline / "dataset_hls.tcl"
    driver.write_text("source hls.tcl\n", encoding="utf-8")
    (baseline / "hls.tcl").write_text(
        "open_project project\n"
        "set_top vadd\n"
        "add_files {source/combined.cpp}\n"
        "open_solution solution1\n"
        "set_part {xcu280-fsvh2892-2L-e}\n"
        "create_clock -period 10\n"
        "csynth_design\n"
        "exit\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(run_hls.subprocess, "Popen", lambda *args, **kwargs: _FailedProcess())
    monkeypatch.setattr(run_hls, "_find_settings", lambda _root: None)
    monkeypatch.setattr(run_hls, "_vitis_hls_bin", lambda _root: "vitis_hls")

    ok, run_dir, _metrics, _log, _report, _meta = run_hls.run_vitis_hls(
        kernel_id="Vitis-HLS-Introductory-Examples-flatten/using_fifos",
        kernel_dir=str(source),
        dataset_tcl=str(driver),
        directives=[],
        code_overrides={"combined.cpp": generated_source},
        run_key="external-sourced-driver-target-environment",
        work_root=str(tmp_path / "runs"),
        vitis_root="",
        reuse_cache=False,
        verification_mode="synth_only",
        target_environment={
            "part": "xcu250-figd2104-2L-e",
            "clock_target_ns": 10.0,
            "top": "vadd",
        },
        preflight_only=True,
    )

    assert ok
    staged = Path(run_dir)
    assert (staged / "source" / "combined.cpp").is_file()
    assert (staged / "source" / "combined.cpp").read_text(encoding="utf-8") == generated_source
    assert (staged / "combined.cpp").read_text(encoding="utf-8") == baseline_source
    staged_driver = (staged / "hls.tcl").read_text(encoding="utf-8")
    assert "set_part {xcu250-figd2104-2L-e}" in staged_driver
    assert "set_top vadd" in staged_driver
    override = _meta["code_overrides"]["combined.cpp"]
    assert override["target_rel"] == "source/combined.cpp"
    assert override["tcl_direct_synthesis_input"] is True
    assert _meta["synthesis_source_identity_gate"]["passed"] is True
    assert _meta["preflight_passed"] is True


def test_override_target_resolution_rejects_ambiguous_tcl_sources(tmp_path):
    run_dir = tmp_path / "run"
    (run_dir / "a").mkdir(parents=True)
    (run_dir / "b").mkdir(parents=True)
    root_source = run_dir / "top.cpp"
    source_a = run_dir / "a" / "top.cpp"
    source_b = run_dir / "b" / "top.cpp"
    for path in (root_source, source_a, source_b):
        path.write_text("void top() {}\n", encoding="utf-8")

    resolved, audit = run_hls._resolve_code_override_targets(
        run_dir,
        {"top.cpp": "void top() { int x = 1; }\n"},
        [source_a, source_b],
    )

    assert resolved == {}
    assert audit["top.cpp"]["ok"] is False
    assert len(audit["top.cpp"]["candidate_paths"]) == 2


def test_synthesis_source_identity_gate_rejects_hash_mismatch(tmp_path):
    source = tmp_path / "source" / "top.cpp"
    source.parent.mkdir(parents=True)
    source.write_text("void top() {}\n", encoding="utf-8")

    gate = run_hls._synthesis_source_identity_gate(
        tmp_path,
        {
            "top.cpp": {
                "target_path": str(source),
                "sha_final": "not-the-source-hash",
            }
        },
        [source],
    )

    assert gate["passed"] is False
    assert gate["direct_source_override_count"] == 1
    assert gate["failures"][0]["override_rel"] == "top.cpp"


def test_tcl_source_collection_includes_local_include_closure(tmp_path):
    top = tmp_path / "top.c"
    child = tmp_path / "child.c"
    header = tmp_path / "defs.h"
    top.write_text('#include "child.c"\nvoid top() {}\n', encoding="utf-8")
    child.write_text('#include "defs.h"\n', encoding="utf-8")
    header.write_text("#define N 4\n", encoding="utf-8")

    sources = run_hls._collect_final_synthesis_sources(tmp_path, "add_files top.c\n")

    assert sources == sorted([top.resolve(), child.resolve(), header.resolve()], key=str)


def test_non_synthesis_slot_annotation_override_is_ignored(tmp_path):
    top = tmp_path / "top.cpp"
    driver = tmp_path / "driver.c"
    top.write_text("void top() {}\n", encoding="utf-8")
    driver.write_text("void start() {}\n", encoding="utf-8")

    resolved, audit = run_hls._resolve_code_override_targets(
        tmp_path,
        {"driver.c": "// RAG_SLOT:DP_0001\nvoid start() {}\n"},
        [top],
    )

    assert resolved == {}
    assert audit["driver.c"]["ok"] is True
    assert audit["driver.c"]["ignored"] is True
