# uatu/template_apply.py
from __future__ import annotations

import re
from typing import Dict, Tuple

_SLOT_RE = re.compile(r"^\s*//\s*RAG_SLOT:([A-Za-z0-9_]+)\s*$")


def apply_fills(template_text: str, fills: Dict[str, str]) -> Tuple[str, Dict[str, int]]:
    """
    Replace slot markers with inserted pragma lines.
    Keeps the marker line (comment) for traceability.

    Returns:
      new_text, applied_counts (slot_id -> n_lines)
    """
    out_lines = []
    applied: Dict[str, int] = {}
    for ln in template_text.splitlines():
        m = _SLOT_RE.match(ln)
        if not m:
            out_lines.append(ln)
            continue
        slot_id = m.group(1)
        ins = fills.get(slot_id, "")
        if ins:
            ins_lines = [x.rstrip() for x in ins.splitlines() if x.strip()]
            for pl in ins_lines:
                out_lines.append(pl)
            applied[slot_id] = len(ins_lines)
        out_lines.append(ln)  # keep marker
    return "\n".join(out_lines) + ("\n" if template_text.endswith("\n") else ""), applied
