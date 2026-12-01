from __future__ import annotations

import argparse
import hashlib
import json
import re
import shlex
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

try:
    from .csynth_parse import parse_csynth
    from .evidence_comparability import (
        active_hls_pragma_configuration,
        normalized_source_fingerprint,
        paired_baseline_source_root,
    )
    from .path_aliases import resolve_benchmark_path
except Exception:  # pragma: no cover
    from csynth_parse import parse_csynth
    from evidence_comparability import (
        active_hls_pragma_configuration,
        normalized_source_fingerprint,
        paired_baseline_source_root,
    )
    from path_aliases import resolve_benchmark_path

TEXT_EXT = {".tcl", ".c", ".cc", ".cpp", ".cxx", ".h", ".hpp", ".md", ".txt", ".rpt", ".log"}
CODE_EXT = {".c", ".cc", ".cpp", ".cxx", ".h", ".hpp"}
DEFAULT_MAX_CLOSURE_ACTIONS = 20

_DIRECTIVE_OPTION_VALUE_FLAGS = {
    "-ii",
    "-factor",
    "-dim",
    "-type",
    "-mode",
    "-core",
    "-impl",
    "-latency",
    "-limit",
    "-instances",
    "-operation",
    "-variable",
    "-port",
    "-bundle",
    "-function",
    "-label",
}
_IDENTIFIER_PARAMETER_KINDS = {
    "variable": "ARRAY",
    "port": "ARRAY",
    "bundle": "BUNDLE",
    "function": "FUNC",
    "label": "LOOP",
}
_MEMORY_FAMILIES = {
    "array_partition",
    "array_reshape",
    "bind_storage",
    "resource",
    "stream",
}
_SCHEDULE_FAMILIES = {"pipeline", "loop_flatten", "loop_merge", "latency"}
_PARALLELISM_FAMILIES = {"unroll"}
_TASK_PARALLELISM_FAMILIES = {"dataflow", "inline"}


def read_text(path: Path, max_chars: int = 0) -> str:
    try:
        txt = path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return ""
    if max_chars and len(txt) > max_chars:
        txt = txt[:max_chars] + "\n[TRUNCATED]\n"
    return txt


def one_line(text: str, max_chars: int = 200) -> str:
    text = re.sub(r"\s+", " ", (text or "").strip())
    return text[:max_chars]


def parse_top_func_from_tcl(text: str) -> Optional[str]:
    m = re.search(r"(?:^|\n)\s*set_top\s+([A-Za-z_]\w*)\b", text)
    return m.group(1) if m else None


def parse_add_files_from_tcl(text: str) -> List[str]:
    files: List[str] = []
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        m = re.match(r"add_files\s+(.*)$", s)
        if not m:
            continue
        rest = m.group(1).strip()
        rest = re.sub(r"\s+-cflags\s+.*$", "", rest)
        rest = rest.strip()
        if rest.startswith("{") and rest.endswith("}"):
            rest = rest[1:-1].strip()
        toks = re.findall(r'"([^"]+)"|\{([^}]+)\}|([^\s]+)', rest)
        for a, b, c in toks:
            tok = a or b or c
            tok = tok.strip()
            if tok:
                files.append(tok)
    return files


def find_kernel_dirs(baseline_root: Path) -> List[Tuple[str, Path]]:
    out: List[Tuple[str, Path]] = []
    baseline_root = resolve_benchmark_path(baseline_root)
    if not baseline_root.exists():
        return out
    for suite_dir in sorted(baseline_root.iterdir()):
        if not suite_dir.is_dir():
            continue
        for kernel_dir in sorted(suite_dir.iterdir()):
            if not kernel_dir.is_dir():
                continue
            has_signal = any(
                (kernel_dir / name).exists()
                for name in ("hls.tcl", "dataset_hls.tcl", "run_hls.tcl", "script.tcl")
            )
            if has_signal:
                out.append((f"{suite_dir.name}/{kernel_dir.name}", kernel_dir))
    return out


def normalize_dsepoint_kernel_name(name: str) -> str:
    if "__" in name:
        return name.split("__", 1)[0]
    return name


def find_dsepoint_groups(dsepoint_root: Path) -> List[Tuple[str, str, Path]]:
    out: List[Tuple[str, str, Path]] = []
    dsepoint_root = resolve_benchmark_path(dsepoint_root)
    if not dsepoint_root.exists():
        return out
    for suite_dir in sorted(dsepoint_root.iterdir()):
        if not suite_dir.is_dir():
            continue
        for group_dir in sorted(suite_dir.iterdir()):
            if not group_dir.is_dir():
                continue
            if not any(p.is_dir() for p in group_dir.iterdir()):
                continue
            kernel = normalize_dsepoint_kernel_name(group_dir.name)
            out.append((f"{suite_dir.name}/{kernel}", group_dir.name, group_dir))
    return out


def extract_report_environment(csynth_path: Optional[Path]) -> Dict[str, Optional[object]]:
    metrics = extract_metrics_dict(csynth_path)
    if csynth_path and csynth_path.suffix.lower() == ".xml":
        root = ET.parse(csynth_path).getroot()
        version = root.findtext("ReportVersion/Version")
        return {
            "tool_version": version, "tool_version_full": version,
            "part": root.findtext("UserAssignments/Part"),
            "product_family": root.findtext("UserAssignments/ProductFamily"),
            "clock_target_ns": metrics.get("clock_target_ns"), "top": metrics.get("top"),
        }
    raw = read_text(csynth_path, max_chars=5000) if csynth_path else ""

    def field(pattern: str) -> Optional[str]:
        match = re.search(pattern, raw, flags=re.I | re.M)
        return match.group(1).strip() if match else None

    version = field(r"^\s*\*\s*Version:\s*([^\n]+)")
    version_id = version.split("(", 1)[0].strip() if version else None
    return {
        "tool_version": version_id,
        "tool_version_full": version,
        "part": field(r"^\s*\*\s*Target device:\s*([^\n]+)"),
        "product_family": field(r"^\s*\*\s*Product family:\s*([^\n]+)"),
        "clock_target_ns": metrics.get("clock_target_ns"),
        "top": metrics.get("top"),
    }


def _environment_fingerprint(environment: Dict[str, Optional[object]]) -> str:
    fields = {
        key: environment.get(key)
        for key in ("tool_version", "part", "clock_target_ns", "top")
    }
    return hashlib.sha256(
        json.dumps(fields, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:16]


def validate_baseline_report(path: Path, top: str, environment: dict) -> None:
    """Reject unusable frozen baselines before retrieval or execution."""
    metrics = parse_csynth(str(path))
    if metrics.latency_max is None or metrics.latency_max <= 0:
        raise ValueError(f"Invalid baseline latency_max in {path}: {metrics.latency_max}")
    if metrics.top != top:
        raise ValueError(f"Baseline top mismatch in {path}: {metrics.top!r} != {top!r}")
    actual = extract_report_environment(path)
    matched, reasons = _environment_match(actual, environment or actual)
    if not matched:
        raise ValueError(f"Baseline environment mismatch in {path}: {reasons}")


def _environment_match(
    baseline: Dict[str, Optional[object]],
    design: Dict[str, Optional[object]],
) -> Tuple[bool, List[str]]:
    missing: List[str] = []
    mismatched: List[str] = []
    for key in ("tool_version", "part", "clock_target_ns", "top"):
        baseline_value = baseline.get(key)
        design_value = design.get(key)
        if baseline_value is None or design_value is None:
            missing.append(key)
            continue
        if key == "clock_target_ns":
            try:
                # Vitis reports the effective period rounded to two decimals
                # (for example, a requested 10/3 ns is reported as 3.33 ns).
                # Treat that documented report rounding as equivalent, while
                # still rejecting materially different target clocks.
                equal = abs(float(baseline_value) - float(design_value)) <= 0.01
            except (TypeError, ValueError):
                equal = False
        else:
            equal = str(baseline_value).strip().lower() == str(design_value).strip().lower()
        if not equal:
            mismatched.append(key)
    reasons = [f"missing:{key}" for key in missing] + [f"mismatch:{key}" for key in mismatched]
    return not reasons, reasons


def _baseline_report_candidate(
    path: Path,
    *,
    kernel_id: str,
    group_name: str = "",
    baseline_variant: str = "benchmark_baseline",
    source: str = "baseline_tree",
    source_fingerprint: str = "",
) -> Dict[str, object]:
    resolved = path.resolve()
    environment = extract_report_environment(resolved)
    return {
        "kernel_id": kernel_id,
        "group_name": group_name,
        "report_path": str(resolved),
        "baseline_variant": baseline_variant,
        "source": source,
        "source_fingerprint": source_fingerprint,
        "environment": environment,
        "environment_fingerprint": _environment_fingerprint(environment),
        "metrics": extract_metrics_dict(resolved),
    }


def load_baseline_report_manifest(path: Optional[Path]) -> Dict[str, List[Dict[str, object]]]:
    by_kernel: Dict[str, List[Dict[str, object]]] = {}
    if path is None:
        return by_kernel
    manifest = path.resolve()
    if not manifest.is_file():
        raise FileNotFoundError(f"missing baseline report manifest: {manifest}")
    for line_number, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        kernel_id = str(row.get("kernel_id") or "").strip()
        report_raw = str(row.get("report_path") or row.get("baseline_rpt") or "").strip()
        if not kernel_id or not report_raw:
            raise ValueError(f"invalid baseline manifest row {line_number}: kernel_id/report_path required")
        report_path = Path(report_raw)
        if not report_path.is_absolute():
            cwd_candidate = (Path.cwd() / report_path).resolve()
            manifest_candidate = (manifest.parent / report_path).resolve()
            report_path = cwd_candidate if cwd_candidate.is_file() else manifest_candidate
        if not report_path.is_file():
            raise FileNotFoundError(f"missing baseline report at row {line_number}: {report_path}")
        candidate = _baseline_report_candidate(
            report_path,
            kernel_id=kernel_id,
            group_name=str(row.get("group_name") or ""),
            baseline_variant=str(row.get("baseline_variant") or "dse_environment_baseline"),
            source="explicit_manifest",
            source_fingerprint=str(row.get("source_fingerprint") or ""),
        )
        by_kernel.setdefault(kernel_id, []).append(candidate)
    return by_kernel


def extract_metrics_dict(csynth_path: Optional[Path]) -> Dict[str, Optional[object]]:
    if not csynth_path or not csynth_path.exists():
        return {
            "top": None,
            "clock_target_ns": None,
            "clock_est_ns": None,
            "latency_min": None,
            "latency_max": None,
            "ii_min": None,
            "ii_max": None,
            "bram_18k": None,
            "dsp": None,
            "ff": None,
            "lut": None,
            "uram": None,
            "loops": [],
        }
    try:
        m = parse_csynth(str(csynth_path))
    except Exception:
        return {
            "top": None,
            "clock_target_ns": None,
            "clock_est_ns": None,
            "latency_min": None,
            "latency_max": None,
            "ii_min": None,
            "ii_max": None,
            "bram_18k": None,
            "dsp": None,
            "ff": None,
            "lut": None,
            "uram": None,
            "loops": [],
        }
    return {
        "top": m.top,
        "clock_target_ns": m.clock_target_ns,
        "clock_est_ns": m.clock_est_ns,
        "latency_min": m.latency_min,
        "latency_max": m.latency_max,
        "ii_min": m.ii_min,
        "ii_max": m.ii_max,
        "bram_18k": m.bram_18k,
        "dsp": m.dsp,
        "ff": m.ff,
        "lut": m.lut,
        "uram": m.uram,
        "loops": m.loops,
    }


def fmt_num(v: Optional[object]) -> str:
    return "NA" if v is None else str(v)


def fmt_delta(base: Optional[object], cur: Optional[object]) -> str:
    if base is None or cur is None:
        return "NA"
    try:
        return str(cur - base)
    except Exception:
        return "NA"


def join_lines(lines: Iterable[str]) -> str:
    return "\n".join(x for x in lines if x is not None and x != "")


def load_baseline_kernel_info(kernel_id: str, kernel_dir: Path, max_source_chars: int, max_report_chars: int) -> Dict[str, object]:
    dataset_tcl = kernel_dir / "dataset_hls.tcl"
    dataset_txt = read_text(dataset_tcl, max_chars=0)
    hls_tcl = kernel_dir / "hls.tcl"
    hls_tcl_txt = read_text(hls_tcl, max_chars=0)

    top_func = parse_top_func_from_tcl(dataset_txt) or parse_top_func_from_tcl(hls_tcl_txt)
    declared_files = parse_add_files_from_tcl(dataset_txt)

    source_files: List[Path] = []
    declared_candidates = []
    for rel in declared_files:
        p = kernel_dir / rel
        if p.exists() and p.suffix.lower() in CODE_EXT:
            declared_candidates.append(p)
    if declared_candidates:
        source_files = sorted(set(declared_candidates), key=lambda p: str(p))
    else:
        source_files = sorted([p for p in kernel_dir.iterdir() if p.is_file() and p.suffix.lower() in CODE_EXT], key=lambda p: str(p))

    baseline_reports = sorted(kernel_dir.rglob("*_csynth.rpt"))
    baseline_csynth = baseline_reports[0] if baseline_reports else None
    baseline_metrics = extract_metrics_dict(baseline_csynth)

    source_sections: List[str] = []
    for src in source_files:
        raw = read_text(src, max_chars=max_source_chars)
        source_sections.append(join_lines([
            f"## SOURCE_FILE::{src.name}",
            raw,
        ]))

    baseline_report_raw = read_text(baseline_csynth, max_chars=max_report_chars) if baseline_csynth else ""

    return {
        "kernel_id": kernel_id,
        "kernel_dir": kernel_dir,
        "top_func": top_func,
        "dataset_tcl": dataset_tcl if dataset_tcl.exists() else None,
        "dataset_tcl_text": read_text(dataset_tcl, max_chars=max_report_chars) if dataset_tcl.exists() else "",
        "hls_tcl": hls_tcl if hls_tcl.exists() else None,
        "hls_tcl_text": read_text(hls_tcl, max_chars=max_report_chars) if hls_tcl.exists() else "",
        "source_files": source_files,
        "source_sections": source_sections,
        "baseline_csynth": baseline_csynth,
        "baseline_reports": [
            _baseline_report_candidate(path, kernel_id=kernel_id)
            for path in baseline_reports
        ],
        "baseline_metrics": baseline_metrics,
        "baseline_report_raw": baseline_report_raw,
    }


def parse_opt_tcl(opt_tcl_path: Path, max_chars: int) -> Dict[str, object]:
    raw = read_text(opt_tcl_path, max_chars=max_chars)
    lines = raw.splitlines()
    logical_lines: List[str] = []
    buf = ""
    for line in lines:
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if buf:
            buf += " " + s
        else:
            buf = s
        if buf.endswith("\\"):
            buf = buf[:-1].rstrip()
            continue
        logical_lines.append(buf)
        buf = ""
    if buf:
        logical_lines.append(buf)

    directives: List[str] = []
    types: List[str] = []
    targets: List[str] = []
    for line in logical_lines:
        if not line.startswith("set_directive_"):
            continue
        directives.append(line)
        m = re.match(r"set_directive_([A-Za-z_]\w*)", line)
        if m:
            types.append(m.group(1))
        tm = re.search(r'(?:\{([^}]*)\}|"([^"]*)"|([^\s]+))\s*$', line)
        target = (tm.group(1) or tm.group(2) or tm.group(3) or "").strip() if tm else ""
        if target:
            targets.append(target)

    type_counts = Counter(types)
    return {
        "raw": raw,
        "directives": directives,
        "directive_count": len(directives),
        "directive_types": sorted(type_counts.keys()),
        "directive_type_counts": dict(sorted(type_counts.items())),
        "directive_targets": sorted(set(targets)),
    }


def _strip_tcl_token(token: str) -> str:
    return str(token or "").strip().strip("{}\"'")


def _directive_parts(line: str) -> Tuple[str, Dict[str, object], List[str]]:
    try:
        tokens = shlex.split(line, posix=True)
    except ValueError:
        tokens = line.split()
    if not tokens:
        return "", {}, []
    match = re.match(r"set_directive_([A-Za-z_]\w*)", tokens[0])
    family = match.group(1).lower() if match else ""
    parameters: Dict[str, object] = {}
    positional: List[str] = []
    index = 1
    while index < len(tokens):
        token = tokens[index]
        lowered = token.lower()
        if lowered.startswith("-"):
            key = lowered.lstrip("-")
            if lowered in _DIRECTIVE_OPTION_VALUE_FLAGS and index + 1 < len(tokens):
                value: object = _strip_tcl_token(tokens[index + 1])
                if str(value).isdigit():
                    value = int(str(value))
                parameters[key] = value
                index += 2
                continue
            parameters[key] = True
            index += 1
            continue
        positional.append(_strip_tcl_token(token))
        index += 1
    return family, parameters, [token for token in positional if token]


def _closure_role(family: str) -> str:
    if family in _SCHEDULE_FAMILIES:
        return "schedule"
    if family in _PARALLELISM_FAMILIES:
        return "parallelism"
    if family in _MEMORY_FAMILIES:
        return "banking"
    if family in _TASK_PARALLELISM_FAMILIES:
        return "task_parallelism"
    if family == "interface":
        return "interface"
    return "resource_or_structure"


def canonicalize_action_closure(
    directives: List[str],
    *,
    max_actions: int = DEFAULT_MAX_CLOSURE_ACTIONS,
) -> Dict[str, object]:
    """Convert one DSE config into an anonymous, role-level action graph."""

    loop_tokens: Dict[str, str] = {}
    array_tokens: Dict[str, str] = {}
    function_tokens: Dict[str, str] = {}
    bundle_tokens: Dict[str, str] = {}

    def alias(table: Dict[str, str], value: str, prefix: str) -> str:
        normalized = str(value or "").strip()
        if not normalized:
            return ""
        if normalized not in table:
            table[normalized] = f"{prefix}_{len(table)}"
        return table[normalized]

    parsed: List[Dict[str, object]] = []
    family_counts: Counter = Counter()
    role_counts: Counter = Counter()
    for source_index, directive in enumerate(directives):
        family, parameters, positional = _directive_parts(directive)
        if not family:
            continue
        if family == "unroll" and parameters.get("factor") == 1:
            continue
        role = _closure_role(family)
        scope_raw = positional[-2] if family in _MEMORY_FAMILIES | {"interface"} and len(positional) >= 2 else ""
        target_raw = positional[-1] if positional else ""
        if role in {"schedule", "parallelism"}:
            target_kind = "loop"
            target_token = alias(loop_tokens, target_raw, "LOOP")
            scope_token = alias(function_tokens, target_raw.split("/", 1)[0], "FUNC") if target_raw else ""
        elif role in {"banking", "interface"}:
            target_kind = "array_or_port"
            target_token = alias(array_tokens, target_raw, "ARRAY")
            scope_token = alias(function_tokens, scope_raw, "FUNC")
        else:
            target_kind = "function_or_region"
            target_token = alias(function_tokens, target_raw, "FUNC")
            scope_token = target_token
        canonical_parameters: Dict[str, object] = {}
        for key, value in parameters.items():
            identifier_kind = _IDENTIFIER_PARAMETER_KINDS.get(str(key))
            if identifier_kind == "ARRAY":
                canonical_parameters[key] = alias(array_tokens, str(value), "ARRAY")
            elif identifier_kind == "FUNC":
                canonical_parameters[key] = alias(function_tokens, str(value), "FUNC")
            elif identifier_kind == "LOOP":
                canonical_parameters[key] = alias(loop_tokens, str(value), "LOOP")
            elif identifier_kind == "BUNDLE":
                canonical_parameters[key] = alias(bundle_tokens, str(value), "BUNDLE")
            else:
                canonical_parameters[key] = value
        family_counts[family] += 1
        role_counts[role] += 1
        parsed.append({
            "source_index": source_index,
            "role": role,
            "family": family,
            "target_kind": target_kind,
            "target_token": target_token,
            "scope_token": scope_token,
            "parameters": canonical_parameters,
        })

    role_order = {
        "schedule": 0,
        "parallelism": 1,
        "banking": 2,
        "task_parallelism": 3,
        "resource_or_structure": 4,
        "interface": 5,
    }
    ordered = sorted(parsed, key=lambda item: (role_order.get(str(item["role"]), 9), int(item["source_index"])))
    if max_actions > 0 and len(ordered) > max_actions:
        represented = []
        represented_source_ids = set()
        for role, _rank in sorted(role_order.items(), key=lambda item: item[1]):
            representative = next((item for item in ordered if item["role"] == role), None)
            if representative is None:
                continue
            represented.append(representative)
            represented_source_ids.add(int(representative["source_index"]))
            if len(represented) >= max_actions:
                break
        for item in ordered:
            if len(represented) >= max_actions:
                break
            if int(item["source_index"]) in represented_source_ids:
                continue
            represented.append(item)
            represented_source_ids.add(int(item["source_index"]))
        represented.sort(
            key=lambda item: (role_order.get(str(item["role"]), 9), int(item["source_index"]))
        )
    else:
        represented = ordered
    for index, action in enumerate(represented):
        action["action_id"] = f"A{index:02d}"

    schedule_targets = {
        str(action.get("target_token") or "")
        for action in ordered
        if action.get("role") == "schedule" and action.get("target_token")
    }
    parallel_targets = {
        str(action.get("target_token") or "")
        for action in ordered
        if action.get("role") == "parallelism" and action.get("target_token")
    }
    loop_targets = schedule_targets | parallel_targets
    array_targets = {
        str(action.get("target_token") or "")
        for action in ordered
        if action.get("role") in {"banking", "interface"} and action.get("target_token")
    }
    structure_signature = {
        "loop_target_count": len(loop_targets),
        "array_target_count": len(array_targets),
        "function_scope_count": len(function_tokens),
        "same_loop_schedule_parallelism_count": len(schedule_targets & parallel_targets),
        "role_action_counts": dict(sorted(role_counts.items())),
    }

    dependencies: List[Dict[str, object]] = []
    schedule_by_target = {
        str(action["target_token"]): action
        for action in represented
        if action["role"] == "schedule" and action.get("target_token")
    }
    banking_actions = [action for action in represented if action["role"] == "banking"]
    parallel_actions = [action for action in represented if action["role"] == "parallelism"]
    task_actions = [action for action in represented if action["role"] == "task_parallelism"]
    for action in parallel_actions:
        schedule = schedule_by_target.get(str(action.get("target_token") or ""))
        if schedule:
            dependencies.append({
                "from": schedule["action_id"],
                "to": action["action_id"],
                "relation": "schedule_then_parallelism_same_loop",
                "conditional": False,
            })
        compatible_banks = [
            bank for bank in banking_actions
            if not action.get("scope_token")
            or not bank.get("scope_token")
            or action.get("scope_token") == bank.get("scope_token")
        ]
        for bank in compatible_banks[:4]:
            dependencies.append({
                "from": action["action_id"],
                "to": bank["action_id"],
                "relation": "parallelism_requires_bandwidth_if_accessed",
                "conditional": True,
            })
    for action in task_actions:
        for schedule in [item for item in represented if item["role"] == "schedule"][:4]:
            dependencies.append({
                "from": schedule["action_id"],
                "to": action["action_id"],
                "relation": "scheduled_stage_enables_task_parallelism",
                "conditional": True,
            })

    return {
        "schema_version": "canonical_action_role_closure_v1",
        "source_directive_count": len(directives),
        "canonical_non_default_count": len(ordered),
        "represented_action_count": len(represented),
        "max_actions": max_actions,
        "truncated": len(represented) < len(ordered),
        "role_order": ["schedule", "parallelism", "banking", "task_parallelism"],
        "family_counts": dict(sorted(family_counts.items())),
        "role_counts": dict(sorted(role_counts.items())),
        "structure_signature": structure_signature,
        "actions": represented,
        "dependencies": dependencies[:32],
    }


def match_environment_baseline(
    *,
    design_report: Optional[Path],
    group_name: str,
    candidates: List[Dict[str, object]],
) -> Tuple[Optional[Dict[str, object]], Dict[str, object]]:
    design_environment = extract_report_environment(design_report)
    eligible = [
        candidate for candidate in candidates
        if not candidate.get("group_name") or candidate.get("group_name") == group_name
    ]
    mismatch_reasons: List[str] = []
    for candidate in eligible:
        matched, reasons = _environment_match(
            dict(candidate.get("environment") or {}),
            design_environment,
        )
        if matched:
            baseline_report = Path(str(candidate.get("report_path") or ""))
            baseline_source_root = (
                paired_baseline_source_root(baseline_report)
                if baseline_report.is_file()
                else None
            )
            baseline_source_fingerprint = str(
                candidate.get("source_fingerprint")
                or (
                    normalized_source_fingerprint(baseline_source_root)
                    if baseline_source_root
                    else ""
                )
            )
            baseline_hls_pragma_configuration = (
                active_hls_pragma_configuration(baseline_source_root)
                if baseline_source_root
                else {"fingerprint": "", "active_pragma_count": 0}
            )
            return candidate, {
                "status": "matched",
                "reason": "exact_tool_part_clock_top_match",
                "design_environment": design_environment,
                "baseline_environment": candidate.get("environment"),
                "design_environment_fingerprint": _environment_fingerprint(design_environment),
                "baseline_environment_fingerprint": candidate.get("environment_fingerprint"),
                "baseline_variant": candidate.get("baseline_variant"),
                "baseline_report": candidate.get("report_path"),
                "baseline_source_fingerprint": baseline_source_fingerprint,
                "baseline_hls_pragma_configuration": baseline_hls_pragma_configuration,
            }
        mismatch_reasons.extend(str(reason) for reason in reasons)
    reason = "no_baseline_report" if not eligible else "no_exact_environment_match"
    return None, {
        "status": "unmatched",
        "reason": reason,
        "mismatch_fields": sorted(set(mismatch_reasons)),
        "design_environment": design_environment,
        "design_environment_fingerprint": _environment_fingerprint(design_environment),
        "candidate_count": len(eligible),
    }


def summarize_report_text(name: str, raw: str) -> str:
    if not raw.strip():
        return f"{name}: missing"
    lines = [ln.rstrip() for ln in raw.splitlines() if ln.strip()]
    kept: List[str] = []
    patterns = [
        r"latency",
        r"interval",
        r"ii\b",
        r"clock",
        r"slack",
        r"wns",
        r"tns",
        r"lut",
        r"ff\b",
        r"dsp",
        r"bram",
        r"uram",
        r"power",
        r"total",
        r"utilization",
    ]
    pats = [re.compile(p, re.I) for p in patterns]
    for ln in lines[:250]:
        if any(p.search(ln) for p in pats):
            kept.append(ln)
        if len(kept) >= 20:
            break
    if not kept:
        kept = lines[:12]
    return f"{name}:\n" + "\n".join(kept)


def build_baseline_doc(info: Dict[str, object], max_source_chars: int, max_report_chars: int) -> Dict[str, object]:
    kernel_id = str(info["kernel_id"])
    top_func = info.get("top_func") or "unknown_top"
    metrics = info.get("baseline_metrics", {}) or {}
    source_files = [p.name for p in info.get("source_files", [])]
    header_lines = [
        "SOURCE: baseline",
        f"KERNEL_ID: {kernel_id}",
        "DOC_KIND: baseline_bundle",
        f"TOP_FUNC: {top_func}",
        f"SOURCE_FILE_COUNT: {len(source_files)}",
        f"SOURCE_FILES: {', '.join(source_files[:8])}",
        f"BASELINE_LATENCY_MAX: {fmt_num(metrics.get('latency_max'))}",
        f"BASELINE_II_MAX: {fmt_num(metrics.get('ii_max'))}",
        f"BASELINE_BRAM_18K: {fmt_num(metrics.get('bram_18k'))}",
        f"BASELINE_DSP: {fmt_num(metrics.get('dsp'))}",
        f"BASELINE_FF: {fmt_num(metrics.get('ff'))}",
        f"BASELINE_LUT: {fmt_num(metrics.get('lut'))}",
        f"BASELINE_URAM: {fmt_num(metrics.get('uram'))}",
        f"LOOPS: {', '.join((metrics.get('loops') or [])[:20])}",
        f"DATASET_TCL: {info['dataset_tcl'].name if info.get('dataset_tcl') else 'missing'}",
        f"HLS_TCL: {info['hls_tcl'].name if info.get('hls_tcl') else 'missing'}",
        f"BASELINE_CSYNTH: {info['baseline_csynth'].name if info.get('baseline_csynth') else 'missing'}",
    ]
    body_parts = [
        join_lines([
            "BASELINE_EVIDENCE:",
            f"top={fmt_num(metrics.get('top'))}",
            f"clock_target_ns={fmt_num(metrics.get('clock_target_ns'))}",
            f"clock_est_ns={fmt_num(metrics.get('clock_est_ns'))}",
            f"latency_min={fmt_num(metrics.get('latency_min'))}",
            f"latency_max={fmt_num(metrics.get('latency_max'))}",
            f"ii_min={fmt_num(metrics.get('ii_min'))}",
            f"ii_max={fmt_num(metrics.get('ii_max'))}",
            f"bram_18k={fmt_num(metrics.get('bram_18k'))}",
            f"dsp={fmt_num(metrics.get('dsp'))}",
            f"ff={fmt_num(metrics.get('ff'))}",
            f"lut={fmt_num(metrics.get('lut'))}",
            f"uram={fmt_num(metrics.get('uram'))}",
            f"loops={', '.join((metrics.get('loops') or [])[:40])}",
        ]),
        join_lines(["## DATASET_HLS_TCL", str(info.get("dataset_tcl_text", ""))]),
        join_lines(["## HLS_TCL", str(info.get("hls_tcl_text", ""))]),
    ]
    body_parts.extend(info.get("source_sections", []))
    body_parts.append(join_lines(["## BASELINE_CSYNTH_RAW", str(info.get("baseline_report_raw", ""))]))

    return {
        "doc_id": f"baseline::{kernel_id}::baseline_bundle",
        "kernel_id": kernel_id,
        "doc_kind": "baseline_bundle",
        "text": join_lines(header_lines) + "\n\n" + "\n\n".join(x for x in body_parts if x.strip()),
    }


def report_paths_for_design_point(dp_dir: Path) -> Dict[str, Optional[Path]]:
    out: Dict[str, Optional[Path]] = {
        "opt_tcl": dp_dir / "opt.tcl",
        "csynth": None,
        "utilization": None,
        "timing": None,
        "slack": None,
        "power": None,
        "export_impl": None,
    }
    for p in sorted(dp_dir.glob("*.rpt")):
        name = p.name.lower()
        if name.endswith("_csynth.rpt") or name == "csynth.rpt":
            out["csynth"] = p
        elif name == "utilization.rpt":
            out["utilization"] = p
        elif name == "timing.rpt":
            out["timing"] = p
        elif name == "slack.rpt":
            out["slack"] = p
        elif name == "power.rpt":
            out["power"] = p
        elif name == "export_impl.rpt":
            out["export_impl"] = p
    if out["csynth"] is None:
        cands = sorted(dp_dir.rglob("*_csynth.rpt"))
        out["csynth"] = cands[0] if cands else None
    return out


def build_dsepoint_doc(
    *,
    kernel_id: str,
    group_name: str,
    dp_dir: Path,
    baseline_info: Optional[Dict[str, object]],
    max_report_chars: int,
    max_opt_chars: int,
    baseline_report_candidates: Optional[List[Dict[str, object]]] = None,
    max_closure_actions: int = DEFAULT_MAX_CLOSURE_ACTIONS,
) -> Dict[str, object]:
    top_func = None
    if baseline_info is not None:
        top_func = baseline_info.get("top_func")

    paths = report_paths_for_design_point(dp_dir)
    opt_info = parse_opt_tcl(paths["opt_tcl"], max_chars=max_opt_chars) if paths["opt_tcl"] and paths["opt_tcl"].exists() else {
        "raw": "",
        "directives": [],
        "directive_count": 0,
        "directive_types": [],
        "directive_type_counts": {},
        "directive_targets": [],
    }
    dp_metrics = extract_metrics_dict(paths["csynth"])
    candidates = list(baseline_report_candidates or [])
    if baseline_info is not None:
        candidates.extend(list(baseline_info.get("baseline_reports") or []))
    matched_baseline, qor_pair = match_environment_baseline(
        design_report=paths["csynth"],
        group_name=group_name,
        candidates=candidates,
    )
    baseline_metrics: Dict[str, Optional[object]] = (
        dict(matched_baseline.get("metrics") or {}) if matched_baseline else {}
    )
    closure = canonicalize_action_closure(
        list(opt_info["directives"]),
        max_actions=max_closure_actions,
    )

    report_raw = {k: read_text(v, max_chars=max_report_chars) if v else "" for k, v in paths.items() if k != "opt_tcl"}

    type_counts = opt_info["directive_type_counts"]
    key_directives = "; ".join(opt_info["directives"][:max_closure_actions])
    key_targets = ", ".join(opt_info["directive_targets"][:8])

    header_lines = [
        "SOURCE: dsepoint",
        f"KERNEL_ID: {kernel_id}",
        "DOC_KIND: dsepoint",
        f"DSEPOINT_ID: {dp_dir.name}",
        f"DSEPOINT_GROUP: {group_name}",
        f"TOP_FUNC: {top_func or fmt_num(dp_metrics.get('top'))}",
        f"QOR_PAIR_STATUS: {qor_pair['status']}",
        f"QOR_PAIR_REASON: {qor_pair['reason']}",
        f"QOR_PAIR_JSON: {json.dumps(qor_pair, ensure_ascii=False, sort_keys=True, separators=(',', ':'))}",
        f"BASELINE_LATENCY_MAX: {fmt_num(baseline_metrics.get('latency_max'))}",
        f"DESIGN_LATENCY_MAX: {fmt_num(dp_metrics.get('latency_max'))}",
        f"DELTA_LATENCY_MAX: {fmt_delta(baseline_metrics.get('latency_max'), dp_metrics.get('latency_max'))}",
        f"BASELINE_II_MAX: {fmt_num(baseline_metrics.get('ii_max'))}",
        f"DESIGN_II_MAX: {fmt_num(dp_metrics.get('ii_max'))}",
        f"DELTA_II_MAX: {fmt_delta(baseline_metrics.get('ii_max'), dp_metrics.get('ii_max'))}",
        f"BASELINE_LUT: {fmt_num(baseline_metrics.get('lut'))}",
        f"DESIGN_LUT: {fmt_num(dp_metrics.get('lut'))}",
        f"DELTA_LUT: {fmt_delta(baseline_metrics.get('lut'), dp_metrics.get('lut'))}",
        f"BASELINE_DSP: {fmt_num(baseline_metrics.get('dsp'))}",
        f"DESIGN_DSP: {fmt_num(dp_metrics.get('dsp'))}",
        f"DELTA_DSP: {fmt_delta(baseline_metrics.get('dsp'), dp_metrics.get('dsp'))}",
        f"DIRECTIVE_COUNT: {opt_info['directive_count']}",
        f"DIRECTIVE_TYPES: {', '.join(opt_info['directive_types'])}",
        f"DIRECTIVE_TARGETS: {one_line(key_targets, 300)}",
        f"KEY_DIRECTIVES: {one_line(key_directives, 4000)}",
        "CANONICAL_ACTION_CLOSURE_JSON: "
        + json.dumps(closure, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
    ]

    evidence_lines = [
        "DSEPOINT_EVIDENCE:",
        f"dsepoint_id={dp_dir.name}",
        f"group={group_name}",
        f"kernel_id={kernel_id}",
        f"top_func={top_func or fmt_num(dp_metrics.get('top'))}",
        f"directive_count={opt_info['directive_count']}",
        f"directive_types={', '.join(opt_info['directive_types'])}",
        f"directive_type_counts={json.dumps(type_counts, ensure_ascii=False)}",
        f"baseline_latency_max={fmt_num(baseline_metrics.get('latency_max'))}",
        f"design_latency_max={fmt_num(dp_metrics.get('latency_max'))}",
        f"delta_latency_max={fmt_delta(baseline_metrics.get('latency_max'), dp_metrics.get('latency_max'))}",
        f"baseline_ii_max={fmt_num(baseline_metrics.get('ii_max'))}",
        f"design_ii_max={fmt_num(dp_metrics.get('ii_max'))}",
        f"delta_ii_max={fmt_delta(baseline_metrics.get('ii_max'), dp_metrics.get('ii_max'))}",
        f"baseline_bram_18k={fmt_num(baseline_metrics.get('bram_18k'))}",
        f"design_bram_18k={fmt_num(dp_metrics.get('bram_18k'))}",
        f"delta_bram_18k={fmt_delta(baseline_metrics.get('bram_18k'), dp_metrics.get('bram_18k'))}",
        f"baseline_dsp={fmt_num(baseline_metrics.get('dsp'))}",
        f"design_dsp={fmt_num(dp_metrics.get('dsp'))}",
        f"delta_dsp={fmt_delta(baseline_metrics.get('dsp'), dp_metrics.get('dsp'))}",
        f"baseline_ff={fmt_num(baseline_metrics.get('ff'))}",
        f"design_ff={fmt_num(dp_metrics.get('ff'))}",
        f"delta_ff={fmt_delta(baseline_metrics.get('ff'), dp_metrics.get('ff'))}",
        f"baseline_lut={fmt_num(baseline_metrics.get('lut'))}",
        f"design_lut={fmt_num(dp_metrics.get('lut'))}",
        f"delta_lut={fmt_delta(baseline_metrics.get('lut'), dp_metrics.get('lut'))}",
        f"baseline_uram={fmt_num(baseline_metrics.get('uram'))}",
        f"design_uram={fmt_num(dp_metrics.get('uram'))}",
        f"delta_uram={fmt_delta(baseline_metrics.get('uram'), dp_metrics.get('uram'))}",
        f"baseline_clock_est_ns={fmt_num(baseline_metrics.get('clock_est_ns'))}",
        f"design_clock_est_ns={fmt_num(dp_metrics.get('clock_est_ns'))}",
        f"delta_clock_est_ns={fmt_delta(baseline_metrics.get('clock_est_ns'), dp_metrics.get('clock_est_ns'))}",
        "directives:",
    ]
    evidence_lines.extend(f"- {d}" for d in opt_info["directives"])
    evidence_lines.extend([
        "metrics_summary:",
        f"- top={fmt_num(dp_metrics.get('top'))}",
        f"- clock_target_ns={fmt_num(dp_metrics.get('clock_target_ns'))}",
        f"- clock_est_ns={fmt_num(dp_metrics.get('clock_est_ns'))}",
        f"- latency_min={fmt_num(dp_metrics.get('latency_min'))}",
        f"- latency_max={fmt_num(dp_metrics.get('latency_max'))}",
        f"- ii_min={fmt_num(dp_metrics.get('ii_min'))}",
        f"- ii_max={fmt_num(dp_metrics.get('ii_max'))}",
        f"- bram_18k={fmt_num(dp_metrics.get('bram_18k'))}",
        f"- dsp={fmt_num(dp_metrics.get('dsp'))}",
        f"- ff={fmt_num(dp_metrics.get('ff'))}",
        f"- lut={fmt_num(dp_metrics.get('lut'))}",
        f"- uram={fmt_num(dp_metrics.get('uram'))}",
        f"- loops={', '.join((dp_metrics.get('loops') or [])[:40])}",
    ])

    report_summary_parts = [
        summarize_report_text("csynth", report_raw.get("csynth", "")),
        summarize_report_text("utilization", report_raw.get("utilization", "")),
        summarize_report_text("timing", report_raw.get("timing", "")),
        summarize_report_text("slack", report_raw.get("slack", "")),
        summarize_report_text("power", report_raw.get("power", "")),
        summarize_report_text("export_impl", report_raw.get("export_impl", "")),
    ]

    body_parts = [
        join_lines(evidence_lines),
        "## DIRECTIVE_SUMMARY\n" + join_lines([
            f"directive_count={opt_info['directive_count']}",
            f"directive_types={', '.join(opt_info['directive_types'])}",
            f"directive_type_counts={json.dumps(type_counts, ensure_ascii=False)}",
            f"directive_targets={', '.join(opt_info['directive_targets'][:50])}",
            "directives:",
            *[f"- {d}" for d in opt_info['directives']],
        ]),
        "## REPORT_SUMMARY\n" + "\n\n".join(report_summary_parts),
        "## OPT_TCL_RAW\n" + str(opt_info["raw"]),
        "## CSYNTH_RAW\n" + report_raw.get("csynth", ""),
        "## UTILIZATION_RAW\n" + report_raw.get("utilization", ""),
        "## TIMING_RAW\n" + report_raw.get("timing", ""),
        "## SLACK_RAW\n" + report_raw.get("slack", ""),
        "## POWER_RAW\n" + report_raw.get("power", ""),
        "## EXPORT_IMPL_RAW\n" + report_raw.get("export_impl", ""),
    ]

    return {
        "doc_id": f"dsepoint::{kernel_id}::{dp_dir.name}",
        "kernel_id": kernel_id,
        "doc_kind": "dsepoint",
        "dsepoint_id": dp_dir.name,
        "qor_pair": qor_pair,
        "canonical_action_closure": closure,
        "text": join_lines(header_lines) + "\n\n" + "\n\n".join(x for x in body_parts if x.strip()),
    }


def build_structured_corpus(
    *,
    baseline_root: Path,
    dsepoint_root: Path,
    out_path: Path,
    max_source_chars: int,
    max_report_chars: int,
    max_opt_chars: int,
    baseline_report_manifest: Optional[Path] = None,
    max_closure_actions: int = DEFAULT_MAX_CLOSURE_ACTIONS,
) -> None:
    baseline_map: Dict[str, Dict[str, object]] = {}
    manifest_reports = load_baseline_report_manifest(baseline_report_manifest)
    docs: List[Dict[str, object]] = []

    for kernel_id, kernel_dir in find_kernel_dirs(baseline_root):
        info = load_baseline_kernel_info(kernel_id, kernel_dir, max_source_chars=max_source_chars, max_report_chars=max_report_chars)
        baseline_map[kernel_id] = info
        docs.append(build_baseline_doc(info, max_source_chars=max_source_chars, max_report_chars=max_report_chars))

    for kernel_id, group_name, group_dir in find_dsepoint_groups(dsepoint_root):
        baseline_info = baseline_map.get(kernel_id)
        for dp_dir in sorted([p for p in group_dir.iterdir() if p.is_dir()], key=lambda p: p.name):
            opt_tcl = dp_dir / "opt.tcl"
            report_count = len(list(dp_dir.glob("*.rpt"))) + len(list(dp_dir.rglob("*_csynth.rpt")))
            if not opt_tcl.exists() and report_count == 0:
                continue
            docs.append(build_dsepoint_doc(
                kernel_id=kernel_id,
                group_name=group_name,
                dp_dir=dp_dir,
                baseline_info=baseline_info,
                baseline_report_candidates=manifest_reports.get(kernel_id, []),
                max_report_chars=max_report_chars,
                max_opt_chars=max_opt_chars,
                max_closure_actions=max_closure_actions,
            ))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for doc in docs:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")
    print(f"OK. structured docs={len(docs)} -> {out_path}")


def build_legacy_corpus(dataset_root: Path, out_path: Path, max_chars: int, include_ext: Optional[set[str]]) -> None:
    n = 0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for p in dataset_root.rglob("*"):
            if not p.is_file():
                continue
            ext = p.suffix.lower()
            if ext not in TEXT_EXT:
                continue
            if include_ext is not None and ext not in include_ext:
                continue
            rel = str(p.relative_to(dataset_root)).replace("\\", "/")
            txt = read_text(p, max_chars)
            if not txt.strip():
                continue
            header = f"FILE: {rel}\nFILE_TYPE: {ext}\n"
            parts = rel.split("/")
            if len(parts) >= 2:
                header += f"KERNEL_ID: {parts[0]}/{parts[1]}\n"
            f.write(json.dumps({"doc_id": rel, "text": header + "\n" + txt}, ensure_ascii=False) + "\n")
            n += 1
    print(f"OK. legacy docs={n} -> {out_path}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_root", default=None, help="Legacy mode: scan one directory and emit one doc per file")
    ap.add_argument("--baseline_root", default=None, help="Structured mode: baseline root")
    ap.add_argument("--dsepoint_root", default=None, help="Structured mode: dsepoint root")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_chars", type=int, default=40000, help="Legacy mode per-file truncation")
    ap.add_argument("--max_source_chars", type=int, default=30000)
    ap.add_argument("--max_report_chars", type=int, default=12000)
    ap.add_argument("--max_opt_chars", type=int, default=16000)
    ap.add_argument(
        "--baseline_report_manifest",
        default="",
        help="Optional JSONL mapping kernel/group to same-environment baseline csynth reports.",
    )
    ap.add_argument("--max_closure_actions", type=int, default=DEFAULT_MAX_CLOSURE_ACTIONS)
    ap.add_argument("--include_ext", default=None)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    out_path = Path(args.out)

    include = None
    if args.include_ext:
        include = {e.strip().lower() for e in args.include_ext.split(",") if e.strip()}

    baseline_root = args.baseline_root
    dsepoint_root = args.dsepoint_root
    if baseline_root or dsepoint_root:
        if not baseline_root or not dsepoint_root:
            raise SystemExit("Structured mode requires both --baseline_root and --dsepoint_root")
        build_structured_corpus(
            baseline_root=Path(baseline_root),
            dsepoint_root=Path(dsepoint_root),
            out_path=out_path,
            max_source_chars=args.max_source_chars,
            max_report_chars=args.max_report_chars,
            max_opt_chars=args.max_opt_chars,
            baseline_report_manifest=(Path(args.baseline_report_manifest) if args.baseline_report_manifest else None),
            max_closure_actions=args.max_closure_actions,
        )
        return

    if not args.dataset_root:
        raise SystemExit("Provide either --dataset_root (legacy mode) or both --baseline_root/--dsepoint_root (structured mode)")
    build_legacy_corpus(Path(args.dataset_root), out_path, max_chars=args.max_chars, include_ext=include)


if __name__ == "__main__":
    main()
