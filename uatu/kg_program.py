from __future__ import annotations
from pathlib import Path
from typing import Any, Dict, Iterable, Tuple
from .kg_schema import KGEdge, KGId, KGNode


def _find_kernel_dirs(baseline_root: Path) -> Iterable[Tuple[str, Path]]:
    root = Path(baseline_root)
    seen: set[Path] = set()
    scripts = sorted(list(root.rglob("hls.tcl")) + list(root.rglob("dataset_hls.tcl")) + list(root.rglob("hls_template.tcl")))
    for script in scripts:
        kdir = script.parent
        if kdir in seen:
            continue
        seen.add(kdir)
        try:
            rel = str(kdir.relative_to(root)).replace("\\", "/")
        except Exception:
            rel = kdir.name
        if rel and not rel.startswith("."):
            yield rel, kdir


def _dataset_tcl_for_kernel(kernel_dir: Path) -> Path:
    for name in ("hls.tcl", "dataset_hls.tcl", "hls_template.tcl"):
        p = kernel_dir / name
        if p.exists():
            return p
    return kernel_dir / "hls.tcl"


def _top_func_from_tcl(path: Path) -> str:
    if not path.exists():
        return ""
    text = path.read_text(encoding="utf-8", errors="ignore")
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) >= 2 and parts[0] == "set_top":
            return parts[1]
    return ""


def _node(node_id: str, node_type: str, props: Dict[str, Any], provenance: Dict[str, Any]) -> Dict[str, Any]:
    return KGNode(node_id=node_id, type=node_type, properties=props, provenance=provenance).to_json()


def _edge(src: str, dst: str, edge_type: str, props: Dict[str, Any] | None = None, provenance: Dict[str, Any] | None = None) -> Dict[str, Any]:
    return KGEdge(src=src, dst=dst, type=edge_type, properties=props or {}, provenance=provenance or {}).to_json()


def _span_node(kernel_id: str, file_rel: str, line_start: int, line_end: int, kind: str) -> Dict[str, Any]:
    return _node(
        KGId.codespan(kernel_id, file_rel, line_start, line_end),
        "CodeSpan",
        {
            "kernel_id": kernel_id,
            "file_rel": file_rel,
            "line_start": int(line_start),
            "line_end": int(line_end),
            "span_kind": kind,
        },
        {"source": "baseline_source", "file": file_rel, "line_start": int(line_start), "line_end": int(line_end)},
    )
