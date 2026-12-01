from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Dict, Iterable, Optional


_SOURCE_SUFFIXES = {".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx"}
_GENERATED_DIRS = {
    "dse_baseline_project",
    "hls_prj",
    "project_1",
    "solution",
    "syn",
    "impl",
    "testbench",
}


def _normalized_logic_text(text: str) -> str:
    lines = []
    for line in text.splitlines():
        if re.match(r"\s*#\s*pragma\s+HLS\b", line, flags=re.I):
            continue
        if "DP_" in line and re.search(r"(?:design\s*point|pragma|slot)", line, flags=re.I):
            continue
        lines.append(line)
    normalized = "\n".join(lines)
    normalized = re.sub(r"/\*.*?\*/", "", normalized, flags=re.S)
    normalized = re.sub(r"//[^\n]*", "", normalized)
    return re.sub(r"\s+", "", normalized)


def _logic_source_files(root: Path) -> Iterable[Path]:
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in _SOURCE_SUFFIXES:
            continue
        try:
            relative_parts = path.relative_to(root).parts
        except ValueError:
            continue
        if any(part in _GENERATED_DIRS for part in relative_parts):
            continue
        yield path


def normalized_source_fingerprint(root: Path) -> str:
    """Hash source logic while ignoring HLS pragmas and template markers."""
    records = []
    for path in _logic_source_files(root.resolve()):
        normalized = _normalized_logic_text(path.read_text(encoding="utf-8", errors="ignore"))
        records.append((path.name, hashlib.sha256(normalized.encode("utf-8")).hexdigest()))
    if not records:
        return ""
    payload = "\n".join(f"{name}\0{digest}" for name, digest in sorted(records))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def active_hls_pragma_configuration(root: Path) -> Dict[str, object]:
    """Fingerprint the active source pragmas that define the HLS baseline."""
    records = []
    source_file_count = 0
    for path in _logic_source_files(root.resolve()):
        source_file_count += 1
        relative = str(path.relative_to(root.resolve())).replace("\\", "/")
        in_block_comment = False
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            stripped = line.strip()
            if in_block_comment:
                if "*/" in stripped:
                    in_block_comment = False
                continue
            if stripped.startswith("/*"):
                if "*/" not in stripped:
                    in_block_comment = True
                continue
            if stripped.startswith("//"):
                continue
            if not re.match(r"#\s*pragma\s+HLS\b", stripped, flags=re.I):
                continue
            normalized = re.sub(r"\s+", " ", stripped)
            records.append(f"{relative}\0{normalized}")
    if source_file_count == 0:
        return {"fingerprint": "", "active_pragma_count": 0}
    payload = "\n".join(sorted(records)) if records else "<no-active-hls-pragmas>"
    return {
        "fingerprint": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
        "active_pragma_count": len(records),
    }


def paired_baseline_source_root(report_path: Path) -> Optional[Path]:
    """Locate the source root used to synthesize a paired DSE baseline report."""
    report = report_path.resolve()
    for ancestor in (report.parent, *report.parents):
        if (ancestor / "dse_baseline_run.tcl").is_file():
            return ancestor
    parent = report.parent
    if normalized_source_fingerprint(parent):
        return parent
    return None
