from pathlib import Path

from uatu.csynth_parse import find_sibling_vitis_log


def test_find_sibling_vitis_log_uses_only_the_report_run_root(tmp_path: Path) -> None:
    report = tmp_path / "baseline" / "project" / "solution1" / "syn" / "report" / "top_csynth.rpt"
    report.parent.mkdir(parents=True)
    report.write_text("report", encoding="utf-8")
    log = tmp_path / "baseline" / "vitis_hls_stdout.log"
    log.write_text("baseline log", encoding="utf-8")
    (tmp_path / "vitis_hls_stdout.log").write_text("wrong run", encoding="utf-8")

    assert find_sibling_vitis_log(str(report)) == str(log)


def test_find_sibling_vitis_log_does_not_search_outside_report_run(tmp_path: Path) -> None:
    report = tmp_path / "baseline" / "project" / "solution1" / "syn" / "report" / "top_csynth.rpt"
    report.parent.mkdir(parents=True)
    report.write_text("report", encoding="utf-8")
    (tmp_path / "vitis_hls_stdout.log").write_text("other run", encoding="utf-8")

    assert find_sibling_vitis_log(str(report)) is None
