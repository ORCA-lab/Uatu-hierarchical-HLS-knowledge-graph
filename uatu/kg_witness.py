"""Verified witnesses: the target kernel's own verified design points on its action surface.

Three uses of the evidence graph, each switched on separately by run_grid:

* witness surface (``annotate_witness_slots``): every mined slot that a verified
  design point of the target kernel places a directive on is marked with the
  verified values.  The planner then keeps such slots on the action surface and
  admits the verified values into the slot's parameter envelope, so a verified
  configuration can be expressed in full.  Values come from configurations that
  synthesized on this kernel; nothing is chosen by QoR.
* verified region (``annotate_verified_region``): per loop nest, the effective
  replication of every verified design point of the kernel (product of UNROLL
  factors along a loop path, loops below a pipelined loop counted as fully
  unrolled, as Vitis does), so the prompt can state how far the verified
  configurations go on each nest.
* witness fills (``witness_configuration``): a shown same-program design point
  rendered as fills on the target's slot ids, with the directives that have no
  slot on this surface listed separately.  The planner checks every fill against
  the final slot list and parameter envelopes.

Analysis behind these choices: analysis/expressibility_gap.py,
analysis/chimera_dominance.py, analysis/copy_provenance.py.
"""

from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple

from .kg_aligned import _ARRAY_FAMILIES
from .kg_structure import StructureIndex


def kernel_design_points(store: Dict[str, Any], kernel: str) -> List[str]:
    return sorted(pid for pid, point in store["design_points"].items() if point["kernel_id"] == kernel)


def canonical_pragma(row: Dict[str, Any]) -> Optional[str]:
    """The historical directive as a source pragma for the target's slot."""
    family, params = row["family"], row["params"]
    if family == "pipeline":
        return "#pragma HLS PIPELINE off" if params.get("off") else f"#pragma HLS PIPELINE II={int(params.get('ii') or 1)}"
    if family == "unroll":
        return f"#pragma HLS UNROLL factor={int(params['factor'])}" if params.get("factor") else "#pragma HLS UNROLL"
    if family == "loop_flatten":
        return "#pragma HLS LOOP_FLATTEN off" if params.get("off") else "#pragma HLS LOOP_FLATTEN"
    if family in _ARRAY_FAMILIES:
        if not row.get("array"):
            return None
        name = "ARRAY_PARTITION" if family == "array_partition" else "ARRAY_RESHAPE"
        kind = params.get("type") or ("complete" if not params.get("factor") else "cyclic")
        text = f"#pragma HLS {name} variable={row['array']} type={kind}"
        if params.get("factor") and kind != "complete":
            text += f" factor={int(params['factor'])}"
        if params.get("dim") is not None:
            text += f" dim={int(params['dim'])}"
        return text
    if family == "dataflow":
        return "#pragma HLS DATAFLOW"
    if family == "inline":
        return "#pragma HLS INLINE off" if "off" in row["pragma"].lower() else "#pragma HLS INLINE"
    return None


_REACHABILITY: Dict[Tuple[int, str], Tuple[bool, set]] = {}


def _dead_code(store: Dict[str, Any], index: StructureIndex, kernel: str) -> Tuple[bool, set]:
    """(reachability trusted, functions the top function never calls) for ``kernel``.

    The program layer's call graph misses some calls (CHStone sources call their
    real top through wrappers it does not resolve).  It is trusted only when some
    design point of the kernel puts a loop directive in code it marks as reachable;
    then directives in uncalled code are no-ops for synthesis.
    """
    key = (id(store), kernel)
    if key not in _REACHABILITY:
        sigs = [index.signatures[n] for n in index.loops_by_kernel.get(kernel, [])]
        live_functions = {s.function for s in sigs if s.reachable_from_top}
        dead_functions = {s.function for s in sigs if not s.reachable_from_top} - live_functions
        trusted = any(
            row["owner_type"] == "Loop"
            and row["owner_node"] in index.signatures
            and index.signatures[row["owner_node"]].reachable_from_top
            for pid in kernel_design_points(store, kernel)
            for row in store["directives"].get(pid, [])
        )
        _REACHABILITY[key] = (trusted, dead_functions if trusted else set())
    return _REACHABILITY[key]


# ---------------------------------------------------------------------------
# verified region: effective replication per loop nest
# ---------------------------------------------------------------------------

def nest_replication(index: StructureIndex, kernel: str, loop_values: Dict[str, Dict[str, Any]]) -> Dict[str, int]:
    """Root loop node -> effective replication of its nest under ``loop_values``.

    Replication along a path is the product of UNROLL factors (full unroll = trip
    count); every loop below a pipelined loop counts as fully unrolled.  The
    nest's value is the largest path product.  Partition-induced automatic
    unrolling is not modelled.
    """
    sigs = index.signatures

    def walk(node: str, pipelined_above: bool) -> Optional[int]:
        sig = sigs[node]
        value = loop_values.get(node, {})
        if pipelined_above:
            factor = sig.trip
        else:
            unroll = value.get("unroll")
            factor = (sig.trip if unroll == "full" else min(int(unroll), sig.trip or int(unroll))) if unroll else 1
        if factor is None:
            return None
        piped = pipelined_above or bool(value.get("pipeline"))
        below = [walk(child, piped) for child in sig.children if child in sigs]
        if any(b is None for b in below):
            return None
        return int(factor) * (max(below) if below else 1)

    out: Dict[str, int] = {}
    for node in index.loops_by_kernel.get(kernel, []):
        sig = sigs[node]
        if sig.parent or not sig.reachable_from_top:
            continue
        value = walk(node, False)
        if value is not None:
            out[node] = value
    return out
