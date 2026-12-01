from __future__ import annotations

import argparse
import json
import re
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


RESERVED = {"if", "for", "while", "switch", "catch"}
MARKER_FMT = "// __INSERT_PRAGMA_HERE__ {slot_id}\n"


DIRECTIVE_SPEC = {
    "pipeline": {
        "cmd": "set_directive_pipeline",
        "mode": "location_only",
        "allow": {"function", "loop"},
    },
    "unroll": {
        "cmd": "set_directive_unroll",
        "mode": "location_only",
        "allow": {"loop"},
    },
    "loop_flatten": {
        "cmd": "set_directive_loop_flatten",
        "mode": "location_only",
        "allow": {"loop"},
    },
    "latency": {
        "cmd": "set_directive_latency",
        "mode": "location_only",
        "allow": {"function", "loop"},
    },
    "inline": {
        "cmd": "set_directive_inline",
        "mode": "location_only",
        "allow": {"function"},
    },
    "dataflow": {
        "cmd": "set_directive_dataflow",
        "mode": "location_only",
        "allow": {"function"},
    },
    "array_partition": {
        "cmd": "set_directive_array_partition",
        "mode": "location_var",
        "allow": {"variable"},
    },
    "array_reshape": {
        "cmd": "set_directive_array_reshape",
        "mode": "location_var",
        "allow": {"variable"},
    },
    "bind_storage": {
        "cmd": "set_directive_bind_storage",
        "mode": "location_var",
        "allow": {"variable"},
    },
}


def strip_comments_keep_layout(text: str) -> str:
    def repl_block(m: re.Match[str]) -> str:
        s = m.group(0)
        return "".join("\n" if c == "\n" else " " for c in s)

    def repl_line(m: re.Match[str]) -> str:
        s = m.group(0)
        return "".join("\n" if c == "\n" else " " for c in s)

    text = re.sub(r"/\*.*?\*/", repl_block, text, flags=re.S)
    text = re.sub(r"//[^\n]*", repl_line, text)
    return text


def build_line_starts(text: str) -> List[int]:
    starts = [0]
    for i, ch in enumerate(text):
        if ch == "\n":
            starts.append(i + 1)
    return starts


def line_of_pos(line_starts: List[int], pos: int) -> int:
    return bisect_right(line_starts, pos)


def indent_of_line(lines: List[str], line_no: int) -> str:
    if line_no < 1 or line_no > len(lines):
        return ""
    m = re.match(r"\s*", lines[line_no - 1])
    return m.group(0) if m else ""


def next_nonempty_indent(lines: List[str], from_line: int, fallback: str = "    ") -> str:
    for i in range(from_line, min(from_line + 8, len(lines) + 1)):
        s = lines[i - 1].rstrip("\n")
        if s.strip():
            return indent_of_line(lines, i)
    return fallback


def find_matching(text: str, open_pos: int, open_ch: str, close_ch: str) -> int:
    assert text[open_pos] == open_ch
    depth = 0
    for i in range(open_pos, len(text)):
        c = text[i]
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return i
    raise ValueError(f"Unmatched {open_ch} at pos {open_pos}")


def tcl_quote(v: Any) -> str:
    s = str(v)
    if re.fullmatch(r"[A-Za-z0-9_./:+-]+", s):
        return s
    return "{" + s + "}"


FUNC_RE = re.compile(
    r"""
    (?P<prefix>[A-Za-z_~][\w:\<\>\s\*&,\[\]]*?)
    \b(?P<name>[A-Za-z_]\w*)
    \s*
    \(
        (?P<params>[^;{}]*)
    \)
    \s*
    \{
    """,
    re.X | re.S,
)

LOOP_RE = re.compile(r"(?:(?P<label>[A-Za-z_]\w*)\s*:\s*)?(?P<kw>for|while)\s*\(", re.M)

ARRAY_DECL_RE = re.compile(
    r"""
    \b
    (?:extern\s+)?(?:static\s+)?(?:const\s+)?(?:volatile\s+)?
    (?:unsigned\s+|signed\s+)?
    [A-Za-z_]\w*(?:\s*::\s*[A-Za-z_]\w*)*
    (?:\s*<[^;{}()]*>)?
    (?:\s+[\w:\<\>\*&]+)*
    \s+
    (?P<name>[A-Za-z_]\w*)
    \s*
    (?P<dims>(?:\[[^\]]*\])+)
    \s*
    (?:=\s*[^;]*)?
    ;
    """,
    re.X | re.M,
)


def extract_functions(stripped: str, line_starts: List[int]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for m in FUNC_RE.finditer(stripped):
        name = m.group("name")
        if name in RESERVED:
            continue
        open_brace = m.end() - 1
        close_brace = find_matching(stripped, open_brace, "{", "}")
        out.append(
            {
                "name": name,
                "start_pos": m.start(),
                "open_brace": open_brace,
                "close_brace": close_brace,
                "brace_line": line_of_pos(line_starts, open_brace),
            }
        )
    return out


def _blank_out_ranges_keep_newlines(text: str, ranges: List[Tuple[int, int]]) -> str:
    if not ranges:
        return text
    chars = list(text)
    for lo, hi in ranges:
        lo = max(0, lo)
        hi = min(len(chars), hi)
        for i in range(lo, hi):
            if chars[i] != "\n":
                chars[i] = " "
    return "".join(chars)


def extract_global_arrays(
    stripped: str,
    funcs: List[Dict[str, Any]],
    line_starts: List[int],
    lines: List[str],
) -> List[Dict[str, Any]]:
    ranges = [(f["start_pos"], f["close_brace"] + 1) for f in funcs]
    outside = _blank_out_ranges_keep_newlines(stripped, ranges)

    arrs: List[Dict[str, Any]] = []
    for m in ARRAY_DECL_RE.finditer(outside):
        name = m.group("name")
        line_no = line_of_pos(line_starts, m.start())
        decl_line = lines[line_no - 1] if 1 <= line_no <= len(lines) else ""
        if re.match(r"\s*extern\b", decl_line):
            continue
        arrs.append(
            {
                "variable": name,
                "decl_line": line_no,
                "anchor_text": decl_line.rstrip("\n"),
            }
        )
    return arrs


def extract_loops(
    stripped: str,
    func: Dict[str, Any],
    line_starts: List[int],
    lines: List[str],
    *,
    require_label: bool = True,
) -> List[Dict[str, Any]]:
    loops: List[Dict[str, Any]] = []
    body_start = func["open_brace"] + 1
    body_end = func["close_brace"]

    for m in LOOP_RE.finditer(stripped, body_start, body_end):
        kw_start = m.start("kw")
        label = m.group("label")
        if require_label and not label:
            continue

        header_line = line_of_pos(line_starts, kw_start)
        loop_indent = indent_of_line(lines, header_line)
        pre_insert_after_line = max(0, header_line - 1)

        paren_open = stripped.find("(", kw_start, body_end)
        if paren_open < 0:
            continue
        try:
            paren_close = find_matching(stripped, paren_open, "(", ")")
        except ValueError:
            continue

        j = paren_close + 1
        while j < body_end and stripped[j].isspace():
            j += 1

        has_braced_body = j < body_end and stripped[j] == "{"
        brace_line: Optional[int] = None
        body_indent: Optional[str] = None
        if has_braced_body:
            try:
                _ = find_matching(stripped, j, "{", "}")
            except ValueError:
                has_braced_body = False

        if has_braced_body:
            brace_line = line_of_pos(line_starts, j)
            body_indent = next_nonempty_indent(
                lines,
                brace_line + 1,
                indent_of_line(lines, brace_line) + "    ",
            )

        loops.append(
            {
                "label": label,
                "start_pos": kw_start,
                "header_line": header_line,
                "anchor_text": lines[header_line - 1].rstrip("\n"),
                "pre_insert_after_line": pre_insert_after_line,
                "pre_indent": loop_indent,
                "has_braced_body": has_braced_body,
                "body_insert_after_line": brace_line,
                "body_indent": body_indent,
            }
        )

    loops.sort(key=lambda x: x["start_pos"])
    for lp in loops:
        leaf = lp["label"] if lp["label"] else "UNLABELED"
        lp["location"] = f"{func['name']}/{leaf}"
    return loops


def extract_local_arrays(
    stripped: str,
    func: Dict[str, Any],
    line_starts: List[int],
    lines: List[str],
) -> List[Dict[str, Any]]:
    arrs: List[Dict[str, Any]] = []
    body_start = func["open_brace"] + 1
    body_end = func["close_brace"]

    for m in ARRAY_DECL_RE.finditer(stripped, body_start, body_end):
        line_no = line_of_pos(line_starts, m.start())
        arrs.append(
            {
                "variable": m.group("name"),
                "insert_after_line": line_no,
                "anchor_text": lines[line_no - 1].rstrip("\n"),
                "indent": indent_of_line(lines, line_no),
                "location": func["name"],
            }
        )
    return arrs


def make_slot_id(n: int) -> str:
    return f"SLOT_{n:04d}"


def _function_body_text(stripped: str, func: Dict[str, Any]) -> str:
    return stripped[func["open_brace"] + 1 : func["close_brace"]]


def _is_used_in_function(stripped_func_body: str, var_name: str) -> bool:
    return re.search(r"\b" + re.escape(var_name) + r"\b", stripped_func_body) is not None


def _capability_from_raw_slot(raw: Dict[str, Any]) -> Dict[str, Any]:
    cap: Dict[str, Any] = {
        "kind": raw["kind"],
        "location": raw["location"],
        "site": raw["site"],
    }
    if "variable" in raw:
        cap["variable"] = raw["variable"]
    if "decl_line" in raw:
        cap["decl_line"] = raw["decl_line"]
    return cap


def _slot_directive_names(capabilities: List[Dict[str, Any]]) -> List[str]:
    allowed = set()
    for directive, spec in DIRECTIVE_SPEC.items():
        for cap in capabilities:
            if cap["kind"] in spec["allow"]:
                allowed.add(directive)
                break
    return sorted(allowed)


def merge_physical_slots(raw_slots: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    groups: Dict[Tuple[int, str], Dict[str, Any]] = {}
    order: List[Tuple[int, str]] = []

    for raw in raw_slots:
        key = (int(raw["insert_after_line"]), raw["indent"])
        cap = _capability_from_raw_slot(raw)
        if key not in groups:
            groups[key] = {
                "insert_after_line": int(raw["insert_after_line"]),
                "anchor_text": raw["anchor_text"],
                "indent": raw["indent"],
                "sites": [],
                "capabilities": [],
            }
            order.append(key)

        slot = groups[key]
        if cap["site"] not in slot["sites"]:
            slot["sites"].append(cap["site"])
        if cap not in slot["capabilities"]:
            slot["capabilities"].append(cap)

    merged: List[Dict[str, Any]] = []
    for i, key in enumerate(order, 1):
        slot = groups[key]
        slot["slot_id"] = make_slot_id(i)
        slot["allowed_directives"] = _slot_directive_names(slot["capabilities"])
        slot["kinds"] = sorted({cap["kind"] for cap in slot["capabilities"]})
        merged.append(slot)
    return merged


def _build_slots_from_source_text(
    source_text: str,
    source_name: str,
    top_func: Optional[str] = None,
    *,
    include_unlabeled_loops: bool = False,
) -> Dict[str, Any]:
    lines = source_text.splitlines(keepends=True)
    stripped = strip_comments_keep_layout(source_text)
    line_starts = build_line_starts(stripped)

    funcs = extract_functions(stripped, line_starts)
    if not funcs:
        raise RuntimeError("No function definitions found.")

    if top_func:
        func = next((f for f in funcs if f["name"] == top_func), None)
        if func is None:
            raise RuntimeError(f"Top function '{top_func}' not found.")
    else:
        func = funcs[0]

    raw_slots: List[Dict[str, Any]] = []
    func_indent = next_nonempty_indent(lines, func["brace_line"] + 1, "    ")
    func_anchor = lines[func["brace_line"] - 1].rstrip("\n")
    raw_slots.append(
        {
            "kind": "function",
            "location": func["name"],
            "insert_after_line": func["brace_line"],
            "anchor_text": func_anchor,
            "indent": func_indent,
            "site": "function_entry",
        }
    )

    globals_ = extract_global_arrays(stripped, funcs, line_starts, lines)
    func_body = _function_body_text(stripped, func)
    for g in globals_:
        v = g["variable"]
        if not _is_used_in_function(func_body, v):
            continue
        raw_slots.append(
            {
                "kind": "variable",
                "location": func["name"],
                "variable": v,
                "insert_after_line": func["brace_line"],
                "anchor_text": func_anchor,
                "indent": func_indent,
                "site": "global_variable_in_function_scope",
                "decl_line": g["decl_line"],
            }
        )

    loops = extract_loops(
        stripped,
        func,
        line_starts,
        lines,
        require_label=(not include_unlabeled_loops),
    )
    for lp in loops:
        raw_slots.append(
            {
                "kind": "loop",
                "location": lp["location"],
                "insert_after_line": lp["pre_insert_after_line"],
                "anchor_text": lp["anchor_text"],
                "indent": lp["pre_indent"],
                "site": "loop_header",
            }
        )
        if lp["has_braced_body"] and lp["body_insert_after_line"] is not None:
            raw_slots.append(
                {
                    "kind": "loop",
                    "location": lp["location"],
                    "insert_after_line": lp["body_insert_after_line"],
                    "anchor_text": lp["anchor_text"],
                    "indent": lp["body_indent"] or lp["pre_indent"],
                    "site": "loop_body_begin",
                }
            )

    arrays = extract_local_arrays(stripped, func, line_starts, lines)
    for arr in arrays:
        raw_slots.append(
            {
                "kind": "variable",
                "location": arr["location"],
                "variable": arr["variable"],
                "insert_after_line": arr["insert_after_line"],
                "anchor_text": arr["anchor_text"],
                "indent": arr["indent"],
                "site": "local_array_decl",
            }
        )

    return {
        "source_file": source_name,
        "top_function": func["name"],
        "slot_model": "physical_marker_with_capabilities",
        "slots": merge_physical_slots(raw_slots),
    }


def build_slots(
    src_path: str,
    top_func: Optional[str] = None,
    *,
    include_unlabeled_loops: bool = False,
) -> Dict[str, Any]:
    src = Path(src_path).read_text(encoding="utf-8", errors="ignore")
    return _build_slots_from_source_text(
        src,
        str(src_path),
        top_func=top_func,
        include_unlabeled_loops=include_unlabeled_loops,
    )


def render_marked_source_text(source_text: str, slot_db: Dict[str, Any]) -> str:
    lines = source_text.splitlines(keepends=True)
    inserts: Dict[int, List[str]] = defaultdict(list)
    for s in slot_db["slots"]:
        inserts[int(s["insert_after_line"])] += [s["indent"] + MARKER_FMT.format(slot_id=s["slot_id"])]

    out: List[str] = []
    if 0 in inserts:
        out.extend(inserts[0])
    for i, line in enumerate(lines, 1):
        out.append(line)
        if i in inserts:
            out.extend(inserts[i])
    return "".join(out)


def write_marked_source(src_path: str, slot_db: Dict[str, Any], out_path: str) -> None:
    src = Path(src_path).read_text(encoding="utf-8", errors="ignore")
    Path(out_path).write_text(render_marked_source_text(src, slot_db), encoding="utf-8")


def _legacy_slot_to_capabilities(slot: Dict[str, Any]) -> List[Dict[str, Any]]:
    cap: Dict[str, Any] = {
        "kind": slot["kind"],
        "location": slot["location"],
        "site": slot.get("site", "legacy"),
    }
    if "variable" in slot:
        cap["variable"] = slot["variable"]
    return [cap]


def slot_capabilities(slot: Dict[str, Any]) -> List[Dict[str, Any]]:
    if "capabilities" in slot:
        return list(slot["capabilities"])
    return _legacy_slot_to_capabilities(slot)


def render_options(options: Dict[str, Any]) -> str:
    if not options:
        return ""
    parts: List[str] = []
    for k, v in options.items():
        flag = "-" + str(k)
        if isinstance(v, bool):
            if v:
                parts.append(flag)
        else:
            parts.append(flag)
            parts.append(tcl_quote(v))
    return " ".join(parts)


def _pick_location_capability(slot: Dict[str, Any], spec: Dict[str, Any], item: Dict[str, Any], slot_id: str) -> Dict[str, Any]:
    caps = [c for c in slot_capabilities(slot) if c["kind"] in spec["allow"]]
    target_location = item.get("location") or item.get("target_location")
    if target_location:
        caps = [c for c in caps if c["location"] == target_location]
    if len(caps) == 1:
        return caps[0]
    if not caps:
        raise RuntimeError(f"Directive '{item.get('directive')}' is not allowed on slot {slot_id}.")
    choices = sorted({c['location'] for c in caps})
    raise RuntimeError(
        f"Slot {slot_id} matches multiple targets for directive '{item.get('directive')}'. "
        f"Specify 'location' (or 'target_location'). Choices: {choices}"
    )


def _pick_variable_capability(slot: Dict[str, Any], spec: Dict[str, Any], item: Dict[str, Any], slot_id: str) -> Dict[str, Any]:
    caps = [c for c in slot_capabilities(slot) if c["kind"] in spec["allow"]]
    target_var = item.get("variable") or item.get("target_variable")
    target_location = item.get("location") or item.get("target_location")
    if target_location:
        caps = [c for c in caps if c["location"] == target_location]
    if target_var:
        caps = [c for c in caps if c.get("variable") == target_var]
    if len(caps) == 1:
        return caps[0]
    if not caps:
        raise RuntimeError(
            f"Directive '{item.get('directive')}' is not allowed on slot {slot_id} with the requested variable/location."
        )
    vars_available = sorted({c.get('variable', '<none>') for c in caps})
    raise RuntimeError(
        f"Slot {slot_id} has multiple variable targets for directive '{item.get('directive')}'. "
        f"Specify 'variable' (or 'target_variable'). Choices: {vars_available}"
    )


def plan_to_directives(plan: List[Dict[str, Any]], slot_db: Dict[str, Any]) -> List[Dict[str, Any]]:
    slot_map = {s["slot_id"]: s for s in slot_db.get("slots", [])}
    out: List[Dict[str, Any]] = []
    for item in plan:
        slot_id = item.get("slot_id")
        directive = item.get("directive")
        options = item.get("options", {}) if isinstance(item.get("options", {}), dict) else {}
        if not slot_id or slot_id not in slot_map or directive not in DIRECTIVE_SPEC:
            continue
        slot = slot_map[slot_id]
        spec = DIRECTIVE_SPEC[directive]
        if spec["mode"] == "location_only":
            cap = _pick_location_capability(slot, spec, item, str(slot_id))
            out.append({"type": directive, "location": cap["location"], "options": options})
        elif spec["mode"] == "location_var":
            cap = _pick_variable_capability(slot, spec, item, str(slot_id))
            out.append({"type": directive, "location": cap["location"], "variable": cap["variable"], "options": options})
    return out


def render_opt_tcl(slots_json: str, llm_json: str, out_tcl: str) -> None:
    slot_db = json.loads(Path(slots_json).read_text(encoding="utf-8"))
    llm_path = Path(llm_json)
    if not llm_path.exists():
        raise RuntimeError(
            f"LLM plan file not found: {llm_json}. "
            "The main pipeline does not require calling hls_slot_flow.py render manually. "
            "If you are debugging manually, create a JSON array plan first, e.g. [] for an empty plan."
        )
    plan = json.loads(llm_path.read_text(encoding="utf-8"))
    if isinstance(plan, dict) and isinstance(plan.get("plan"), list):
        plan = plan["plan"]
    if not isinstance(plan, list):
        raise RuntimeError("LLM output must be a JSON array or an object with a 'plan' array.")
    directives = plan_to_directives(plan, slot_db)
    lines: List[str] = []
    for d in directives:
        spec = DIRECTIVE_SPEC[d["type"]]
        cmd = spec["cmd"]
        opt_str = render_options(d.get("options", {}))
        pieces = [cmd]
        if opt_str:
            pieces.append(opt_str)
        pieces.append(d["location"])
        if spec["mode"] == "location_var":
            pieces.append(d["variable"])
        lines.append(" ".join(pieces))
    Path(out_tcl).write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_mark = sub.add_parser("mark")
    p_mark.add_argument("--src", required=True)
    p_mark.add_argument("--top-func", default=None)
    p_mark.add_argument("--out-marked", required=True)
    p_mark.add_argument("--out-slots", required=True)
    p_mark.add_argument(
        "--include-unlabeled-loops",
        action="store_true",
        help="Include unlabeled loops in slot discovery (may not be usable for Tcl directives).",
    )

    p_render = sub.add_parser("render")
    p_render.add_argument("--slots", required=True)
    p_render.add_argument("--llm-json", required=True)
    p_render.add_argument("--out-tcl", required=True)

    args = ap.parse_args()
    if args.cmd == "mark":
        slot_db = build_slots(
            args.src,
            args.top_func,
            include_unlabeled_loops=bool(args.include_unlabeled_loops),
        )
        Path(args.out_slots).write_text(json.dumps(slot_db, indent=2, ensure_ascii=False), encoding="utf-8")
        write_marked_source(args.src, slot_db, args.out_marked)
    elif args.cmd == "render":
        render_opt_tcl(args.slots, args.llm_json, args.out_tcl)


if __name__ == "__main__":
    main()
