from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional


NUMBER_RE = re.compile(
    r"(?<![A-Za-z_])"
    r"[-+]?(?:"
    r"(?:\d+\.\d*|\.\d+)(?:[eE][-+]?\d+)?"
    r"|"
    r"\d+(?:[eE][-+]?\d+)"
    r"|"
    r"\d+"
    r")"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalized_structure(text: str) -> str:
    masked = NUMBER_RE.sub("<NUM>", text)
    return " ".join(masked.split())


def _numbers(text: str) -> List[float]:
    return [float(token) for token in NUMBER_RE.findall(text)]


def compare_text_outputs(
    candidate_text: str,
    golden_text: str,
    *,
    eps_abs: float,
    eps_rel: float,
) -> Dict[str, Any]:
    candidate_structure = _normalized_structure(candidate_text)
    golden_structure = _normalized_structure(golden_text)
    structure_match = candidate_structure == golden_structure
    candidate_values = _numbers(candidate_text)
    golden_values = _numbers(golden_text)
    count_match = len(candidate_values) == len(golden_values)

    max_abs = 0.0
    max_rel = 0.0
    mismatch_count = 0
    first_mismatch: Optional[Dict[str, Any]] = None
    if count_match:
        for index, (candidate, golden) in enumerate(zip(candidate_values, golden_values)):
            if not (math.isfinite(candidate) and math.isfinite(golden)):
                equal = candidate == golden
                abs_error = 0.0 if equal else float("inf")
                rel_error = 0.0 if equal else float("inf")
            else:
                abs_error = abs(candidate - golden)
                rel_error = abs_error / (abs(golden) + max(float(eps_abs), 1e-12))
                equal = abs_error <= float(eps_abs) or rel_error <= float(eps_rel)
            max_abs = max(max_abs, abs_error)
            max_rel = max(max_rel, rel_error)
            if not equal:
                mismatch_count += 1
                if first_mismatch is None:
                    first_mismatch = {
                        "index": index,
                        "candidate": candidate,
                        "golden": golden,
                        "abs_error": abs_error,
                        "rel_error": rel_error,
                    }

    passed = bool(structure_match and count_match and mismatch_count == 0)
    return {
        "pass": passed,
        "structure_match": structure_match,
        "numeric_count_match": count_match,
        "candidate_numeric_count": len(candidate_values),
        "golden_numeric_count": len(golden_values),
        "mismatch_count": mismatch_count,
        "max_abs_error": max_abs if count_match else None,
        "max_rel_error": max_rel if count_match else None,
        "first_mismatch": first_mismatch,
        "eps_abs": float(eps_abs),
        "eps_rel": float(eps_rel),
    }


def load_manifest(path: str | Path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _find_candidate_output(run_dir: Path, output: Dict[str, Any]) -> Optional[Path]:
    relative_glob = str(output.get("candidate_glob") or "").strip()
    if relative_glob:
        matches = sorted(path for path in run_dir.glob(relative_glob) if path.is_file())
        if matches:
            return matches[0]
    basename = str(output.get("basename") or "").strip()
    if not basename:
        return None
    matches = sorted(
        (path for path in run_dir.rglob(basename) if path.is_file()),
        key=lambda path: (
            0 if "/csim/build/" in path.as_posix() else 1,
            len(path.parts),
            path.as_posix(),
        ),
    )
    return matches[0] if matches else None


def compare_run_outputs(
    *,
    kernel_id: str,
    run_dir: str | Path,
    manifest_path: str | Path,
) -> Dict[str, Any]:
    manifest_path = Path(manifest_path).resolve()
    manifest = load_manifest(manifest_path)
    task = (manifest.get("tasks") or {}).get(kernel_id)
    if not isinstance(task, dict):
        return {
            "available": False,
            "pass": None,
            "reason": "kernel not present in differential manifest",
            "kernel_id": kernel_id,
        }
    if task.get("mode") == "self_checking":
        return {
            "available": False,
            "pass": None,
            "reason": "task uses native self-checking testbench",
            "kernel_id": kernel_id,
        }

    run_dir = Path(run_dir).resolve()
    output_results: List[Dict[str, Any]] = []
    for output in task.get("outputs") or []:
        golden_rel = str(output.get("golden") or "")
        golden = (manifest_path.parent / golden_rel).resolve()
        candidate = _find_candidate_output(run_dir, output)
        if candidate is None or not golden.is_file():
            output_results.append(
                {
                    "pass": False,
                    "basename": output.get("basename"),
                    "candidate": str(candidate) if candidate else None,
                    "golden": str(golden),
                    "reason": "candidate or golden output missing",
                }
            )
            continue
        comparison = compare_text_outputs(
            candidate.read_text(encoding="utf-8", errors="ignore"),
            golden.read_text(encoding="utf-8", errors="ignore"),
            eps_abs=float(output.get("eps_abs", task.get("eps_abs", 1e-5))),
            eps_rel=float(output.get("eps_rel", task.get("eps_rel", 1e-4))),
        )
        output_results.append(
            {
                **comparison,
                "basename": output.get("basename"),
                "candidate": str(candidate),
                "golden": str(golden),
                "candidate_sha256": sha256_file(candidate),
                "golden_sha256": sha256_file(golden),
            }
        )

    available = bool(output_results)
    passed = available and all(row.get("pass") is True for row in output_results)
    max_abs_values = [
        float(row["max_abs_error"])
        for row in output_results
        if isinstance(row.get("max_abs_error"), (int, float))
    ]
    max_rel_values = [
        float(row["max_rel_error"])
        for row in output_results
        if isinstance(row.get("max_rel_error"), (int, float))
    ]
    return {
        "available": available,
        "pass": passed,
        "kernel_id": kernel_id,
        "outputs": output_results,
        "max_abs_error": max(max_abs_values) if max_abs_values else None,
        "max_rel_error": max(max_rel_values) if max_rel_values else None,
        "coverage": 1.0 if passed else 0.0,
        "reason": "all outputs match golden" if passed else "one or more outputs differ",
    }
