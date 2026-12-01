from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, List
import re
import xml.etree.ElementTree as ET
from pathlib import Path

@dataclass
class CsynthMetrics:
    top: str
    clock_target_ns: Optional[float]
    clock_est_ns: Optional[float]
    latency_min: Optional[int]
    latency_max: Optional[int]
    ii_min: Optional[int]
    ii_max: Optional[int]
    bram_18k: Optional[int]
    dsp: Optional[int]
    ff: Optional[int]
    lut: Optional[int]
    uram: Optional[int]
    loops: List[str]

def _pi(s: str) -> Optional[int]:
    s = s.strip()
    if s in ("-", "N/A", ""):
        return None
    try:
        return int(float(s))
    except Exception:
        return None

def _pf(s: str) -> Optional[float]:
    s = s.strip()
    if s in ("-", "N/A", ""):
        return None
    try:
        return float(s)
    except Exception:
        return None

def xml_loop_metrics(path: str) -> list[dict]:
    root = ET.parse(path).getroot()
    rows = []
    for node in root.findall("PerformanceEstimates/SummaryOfLoopLatency/*"):
        def number(name: str, bound: str = "max", node: ET.Element = node) -> int | None:
            field = node.find(name)
            if field is None:
                return None
            return _pi(field.findtext(f"range/{bound}") or field.text or "")

        rows.append({"loop": node.tag, "latency_min": number("Latency", "min"),
                     "latency_max": number("Latency"), "achieved_ii": number("PipelineII"),
                     "tripcount": number("TripCount"), "iteration_latency": number("PipelineDepth")})
    return rows


def parse_csynth(path: str) -> CsynthMetrics:
    text = Path(path).read_text(encoding="utf-8", errors="ignore")
    if Path(path).suffix.lower() == ".xml":
        root = ET.fromstring(text)
        def value(section: str, name: str) -> str:
            return root.findtext(f"{section}/{name}", default="").strip()

        latency = "PerformanceEstimates/SummaryOfOverallLatency"
        resources = "AreaEstimates/Resources"
        return CsynthMetrics(
            top=value("UserAssignments", "TopModelName") or "unknown_top",
            clock_target_ns=_pf(value("UserAssignments", "TargetClockPeriod")),
            clock_est_ns=_pf(value("PerformanceEstimates/SummaryOfTimingAnalysis", "EstimatedClockPeriod")),
            latency_min=_pi(value(latency, "Best-caseLatency")),
            latency_max=_pi(value(latency, "Worst-caseLatency")),
            ii_min=_pi(value(latency, "Interval-min")),
            ii_max=_pi(value(latency, "Interval-max")),
            bram_18k=_pi(value(resources, "BRAM_18K")),
            dsp=_pi(value(resources, "DSP")),
            ff=_pi(value(resources, "FF")), lut=_pi(value(resources, "LUT")),
            uram=_pi(value(resources, "URAM")),
            loops=sorted(node.tag for node in root.findall("PerformanceEstimates/SummaryOfLoopLatency/*")),
        )

    m = re.search(r"==\s*Vitis HLS Report for\s*'([^']+)'", text)
    top = m.group(1) if m else "unknown_top"

    clock_target = clock_est = None
    m = re.search(r"\|ap_clk\s*\|\s*([0-9.]+)\s*ns\|\s*([0-9.]+)\s*ns\|", text)
    if m:
        clock_target = _pf(m.group(1))
        clock_est = _pf(m.group(2))

    latency_min = latency_max = ii_min = ii_max = None
    m = re.search(r"\+\s*Latency:\s*\n\s*\*\s*Summary:\s*\n(?P<blk>(?:.|\n)*?)(?:\+\s*Detail:|\n\s*==\s*Utilization Estimates)", text)
    if m:
        blk = m.group("blk")
        row = re.search(r"\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*[^\n]*\|\s*(\d+)\s*\|\s*(\d+)\s*\|", blk)
        if row:
            latency_min = _pi(row.group(1))
            latency_max = _pi(row.group(2))
            ii_min = _pi(row.group(3))
            ii_max = _pi(row.group(4))

    bram = dsp = ff = lut = uram = None
    m = re.search(r"\|Total\s*\|\s*([0-9-]+)\s*\|\s*([0-9-]+)\s*\|\s*([0-9-]+)\s*\|\s*([0-9-]+)\s*\|\s*([0-9-]+)\s*\|", text)
    if m:
        bram = _pi(m.group(1))
        dsp = _pi(m.group(2))
        ff = _pi(m.group(3))
        lut = _pi(m.group(4))
        uram = _pi(m.group(5))

    loops: List[str] = []
    for lm in re.finditer(r"\|\s*-\s*([A-Za-z_]\w*)\s*\|", text):
        loops.append(lm.group(1))
    loops = sorted(set(loops))

    return CsynthMetrics(
        top=top,
        clock_target_ns=clock_target,
        clock_est_ns=clock_est,
        latency_min=latency_min,
        latency_max=latency_max,
        ii_min=ii_min,
        ii_max=ii_max,
        bram_18k=bram,
        dsp=dsp,
        ff=ff,
        lut=lut,
        uram=uram,
        loops=loops,
    )

def _set_top_from_run_tcl(root_dir: Path) -> Optional[str]:
    run_tcl = root_dir / "run.tcl"
    if not run_tcl.exists():
        return None
    text = run_tcl.read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"(?m)^\s*set_top\s+([A-Za-z_]\w*)\s*(?:#.*)?$", text)
    return m.group(1) if m else None


def find_csynth_report(root_dir: str) -> Optional[str]:
    p = Path(root_dir)
    cands = list(p.rglob("*_csynth.rpt"))
    if not cands:
        return None
    top = _set_top_from_run_tcl(p)
    if top:
        top_name = f"{top}_csynth.rpt"
        top_cands = [x for x in cands if x.name == top_name]
        if top_cands:
            top_cands.sort(key=lambda x: x.stat().st_mtime, reverse=True)
            return str(top_cands[0])
    cands.sort(key=lambda x: x.stat().st_mtime, reverse=True)
    return str(cands[0])


def find_sibling_vitis_log(report_path: str) -> Optional[str]:
    """Return the log from the same Vitis run as a csynth report, when present.

    A standard run stores its report at
    ``<run>/project/<solution>/syn/report/*_csynth.rpt`` and its synthesis log
    at ``<run>/vitis_hls_stdout.log``.  This deliberately does not search
    beyond that run root: diagnostics must come from the exact baseline run,
    never from a similarly named DSE run.
    """
    report = Path(report_path)
    if not report.is_file():
        return None
    for parent in report.parents:
        if parent.name != "project":
            continue
        run_root = parent.parent
        for name in ("vitis_hls_stdout.log", "vitis_hls.log"):
            candidate = run_root / name
            if candidate.is_file():
                return str(candidate)
        return None
    return None
