from __future__ import annotations

import re
from typing import Dict, Optional


def _log_has_compile_explosion(text: str) -> bool:
    lower = text.lower()
    if "more than 200000 instructions" in lower:
        return True
    for m in re.finditer(r"there were\s+([0-9][0-9,]*)\s+instructions", text, flags=re.I):
        try:
            if int(m.group(1).replace(",", "")) >= 200000:
                return True
        except ValueError:
            continue
    return False


def classify_hls_log(text: str, *, timed_out: bool = False, rc: Optional[int] = None, verification_mode: str = "") -> Dict[str, object]:
    lower = text.lower()
    compile_explosion = _log_has_compile_explosion(text)
    if compile_explosion and timed_out:
        return {
            "failure_stage": "compile_explosion",
            "failure_reason_short": "large_intermediate_design_timeout",
            "compile_explosion_warning": True,
        }
    if timed_out:
        return {"failure_stage": "timeout", "failure_reason_short": "vitis_hls_timeout"}
    if re.search(r"csim_design' failed|csim failed|csim done with [1-9][0-9]* errors|info:\s*fail\b", text, flags=re.I):
        return {"failure_stage": "csim", "failure_reason_short": "csim_failed"}
    if "expected expression" in lower or "expected ';'" in lower or "expected ';' at end of declaration" in lower:
        return {"failure_stage": "syntax", "failure_reason_short": "hls_c_syntax_error"}
    if "failed dataflow checking" in lower or "single reader and a single writer" in lower:
        return {"failure_stage": "dataflow", "failure_reason_short": "dataflow_legality_failed"}
    if "pre-synthesis failed" in lower or "source synthesis" in lower:
        return {"failure_stage": "synth", "failure_reason_short": "source_synthesis_failed"}
    if rc not in (None, 0):
        if compile_explosion:
            return {
                "failure_stage": "compile_explosion",
                "failure_reason_short": "large_intermediate_design",
                "compile_explosion_warning": True,
            }
        return {"failure_stage": "hls", "failure_reason_short": f"vitis_hls_rc_{rc}"}
    if compile_explosion:
        return {"failure_stage": "", "failure_reason_short": "", "compile_explosion_warning": True}
    return {"failure_stage": "", "failure_reason_short": ""}
