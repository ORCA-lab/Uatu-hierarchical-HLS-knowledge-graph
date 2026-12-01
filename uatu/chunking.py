from __future__ import annotations

import re
from typing import Any, Dict, List

_TOKEN_RE = re.compile(r"[A-Za-z_]\w*|\d+\.\d+|\d+|==|!=|<=|>=|->|::|[^\s]", re.S)
_SECTION_RE = re.compile(r"(?m)^##\s+([A-Za-z0-9_:/.\-]+)\s*$")
_FUNC_LINE_RE = re.compile(r"^\s*(?:[A-Za-z_][\w:<>,*&\s]+\s+)+([A-Za-z_]\w*)\s*\([^;{}]*\)\s*(?:const\s*)?\{")


def approximate_token_count(text: str) -> int:
    """Count the deterministic lexical tokens used by the chunk builders."""

    return len(_TOKEN_RE.findall(text or ""))


def overlapping_chunk_spans(
    text: str, *, chunk_tokens: int, overlap_tokens: int, max_chars: int,
    code_aware: bool = False,
) -> List[Dict[str, Any]]:
    """Return exact view slices with bounded, complete-line overlap.

    All views use the same limits. Code-aware windows may end at a nearby
    section/function boundary after reaching 80 percent of the token budget.
    Only a line that cannot fit by itself is split inside the line.
    """
    if not 0 <= overlap_tokens < chunk_tokens or max_chars <= 0:
        raise ValueError("Require 0 <= overlap < chunk_tokens and positive max_chars")
    tokens = list(_TOKEN_RE.finditer(text))
    if not tokens:
        return []
    line_starts = {0}
    structural_starts = set()
    for i in range(1, len(tokens)):
        if "\n" in text[tokens[i - 1].end():tokens[i].start()]:
            line_starts.add(i)
            line_end = text.find("\n", tokens[i].start())
            line = text[tokens[i].start():line_end if line_end >= 0 else len(text)]
            function_start = "(" in line and "{" in line and bool(_FUNC_LINE_RE.match(line))
            if (line.startswith("## ") or function_start or line.strip() == "}"):
                structural_starts.add(i)
    line_starts.add(len(tokens))
    rows = []
    start = 0
    while start < len(tokens):
        end = min(start + chunk_tokens, len(tokens))
        while end > start and tokens[end - 1].end() - tokens[start].start() > max_chars:
            end -= 1
        if end == start:
            raise ValueError("One lexical token exceeds the shared character budget")
        if end < len(tokens):
            breaks = [i for i in structural_starts if start + int(chunk_tokens * .8) <= i <= end]
            lines = [i for i in line_starts if start < i <= end]
            end = max(breaks) if breaks else max(lines) if lines else end
        a, b = tokens[start].start(), tokens[end - 1].end()
        previous = rows[-1] if rows else None
        rows.append({"text": text[a:b], "char_start": a, "char_end": b,
                     "token_start": start, "token_end": end,
                     "overlap_previous_tokens": max(0, previous["token_end"] - start) if previous else 0,
                     "overlap_previous_chars": max(0, previous["char_end"] - a) if previous else 0})
        if end == len(tokens):
            break
        candidates = [i for i in line_starts if max(start + 1, end - overlap_tokens) <= i < end]
        start = min(candidates) if candidates else end
    return rows


def chunk_by_token_and_char_count(
    text: str,
    *,
    chunk_tokens: int,
    overlap_tokens: int,
    max_chars: int,
) -> List[str]:
    """Window text under both lexical-token and embedding payload limits."""

    if chunk_tokens <= overlap_tokens:
        raise ValueError("chunk_tokens must be > overlap_tokens")
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    matches = list(_TOKEN_RE.finditer(text or ""))
    if not matches:
        return [text + ("\n" if text and not text.endswith("\n") else "")]
    chunks: List[str] = []
    start_tok = 0
    while start_tok < len(matches):
        end_tok = min(len(matches), start_tok + chunk_tokens)
        while (
            end_tok > start_tok + 1
            and matches[end_tok - 1].end() - matches[start_tok].start() > max_chars
        ):
            end_tok -= 1
        start_char = matches[start_tok].start()
        end_char = matches[end_tok - 1].end()
        piece = text[start_char:end_char].strip()
        if piece:
            chunks.append(piece + "\n")
        if end_tok >= len(matches):
            break
        next_start = max(start_tok + 1, end_tok - overlap_tokens)
        start_tok = next_start
    return chunks


def split_hls_sections(text: str) -> List[Dict[str, str]]:
    """Split corpus body into named HLS sections while preserving headings."""
    matches = list(_SECTION_RE.finditer(text or ""))
    if not matches:
        body = (text or "").strip()
        return [{"section": "BODY", "text": body + "\n"}] if body else []
    sections: List[Dict[str, str]] = []
    if matches[0].start() > 0:
        pre = text[: matches[0].start()].strip()
        if pre:
            sections.append({"section": "PREFACE", "text": pre + "\n"})
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        section = m.group(1).strip()
        chunk = text[m.start() : end].strip()
        if chunk:
            sections.append({"section": section, "text": chunk + "\n"})
    return sections


def _section_kind(section: str) -> str:
    s = section.lower()
    if "source_file" in s:
        return "source"
    if "tcl" in s:
        return "tcl"
    if "directive" in s or "opt" in s:
        return "directive"
    if "summary" in s or "evidence" in s:
        return "summary"
    if "raw" in s or "report" in s or "csynth" in s or "timing" in s or "utilization" in s:
        return "report"
    return "text"


def _split_source_functions(section_text: str) -> List[Dict[str, str]]:
    lines = (section_text or "").splitlines()
    starts: List[tuple[int, str]] = []
    for i, line in enumerate(lines):
        if len(line) > 300 or line.lstrip().startswith(("#", "//")):
            continue
        m = _FUNC_LINE_RE.match(line)
        if m:
            starts.append((i, m.group(1)))
    if len(starts) <= 1:
        return []
    chunks: List[Dict[str, str]] = []
    prefix = "\n".join(lines[: starts[0][0]]).strip()
    if prefix:
        chunks.append({"function": "", "text": prefix + "\n"})
    for i, (start, name) in enumerate(starts):
        end = starts[i + 1][0] if i + 1 < len(starts) else len(lines)
        body = "\n".join(lines[start:end]).strip()
        if body:
            chunks.append({"function": name, "text": body + "\n"})
    return chunks


def chunk_code_aware_records(
    text: str,
    *,
    chunk_tokens: int = 1000,
    overlap_tokens: int = 100,
    max_section_chars: int = 6000,
) -> List[Dict[str, Any]]:
    """Build token-bounded chunks while preserving HLS structural boundaries.

    Sections and source functions are atomic when they fit. Oversized atoms are
    split with the same token window used for plain text; adjacent small
    atoms are then packed in document order up to the shared token limit. This
    avoids both semantic boundary cuts and the tiny-chunk fragmentation caused
    by treating every section as an independent retrieval unit.
    """

    if chunk_tokens <= overlap_tokens:
        raise ValueError("chunk_tokens must be > overlap_tokens")
    if max_section_chars <= 0:
        raise ValueError("max_section_chars must be positive")

    atoms: List[Dict[str, Any]] = []
    for section in split_hls_sections(text):
        section_name = section["section"]
        section_text = section["text"]
        kind = _section_kind(section_name)
        # Chunking is a retrieval-unit decision, not an evidence-admission
        # decision.  Keeping raw reports here prevents flat and code-aware
        # views from silently seeing different DSE facts.  Parent hydration
        # later controls what fits in the generation context.
        split_units: List[Dict[str, str]]
        if kind == "source":
            split_units = _split_source_functions(section_text) or [{"function": "", "text": section_text}]
        else:
            split_units = [{"function": "", "text": section_text}]
        for unit in split_units:
            pieces = [unit["text"]]
            if (
                approximate_token_count(unit["text"]) > chunk_tokens
                or len(unit["text"]) > max_section_chars
            ):
                pieces = chunk_by_token_and_char_count(
                    unit["text"],
                    chunk_tokens=chunk_tokens,
                    overlap_tokens=overlap_tokens,
                    max_chars=max_section_chars,
                )
            for p in pieces:
                atoms.append({
                    "text": p,
                    "chunk_type": kind,
                    "section": section_name,
                    "function": unit.get("function", ""),
                })

    if not atoms:
        return [{
            "text": text + "\n",
            "chunk_type": "text",
            "section": "BODY",
            "function": "",
        }]

    records: List[Dict[str, Any]] = []
    pending: List[Dict[str, Any]] = []
    pending_tokens = 0

    def flush() -> None:
        nonlocal pending, pending_tokens
        if not pending:
            return
        kinds = list(dict.fromkeys(str(item["chunk_type"]) for item in pending))
        sections = list(dict.fromkeys(str(item["section"]) for item in pending))
        functions = list(
            dict.fromkeys(
                str(item.get("function") or "")
                for item in pending
                if str(item.get("function") or "")
            )
        )
        records.append({
            "text": "\n\n".join(str(item["text"]).strip() for item in pending) + "\n",
            "chunk_type": kinds[0] if len(kinds) == 1 else "mixed",
            "section": "+".join(sections),
            "function": "+".join(functions),
        })
        pending = []
        pending_tokens = 0

    for atom in atoms:
        atom_tokens = approximate_token_count(str(atom["text"]))
        pending_chars = sum(len(str(item["text"])) for item in pending)
        if pending and (
            pending_tokens + atom_tokens > chunk_tokens
            or pending_chars + len(str(atom["text"])) + 2 > max_section_chars
        ):
            flush()
        pending.append(atom)
        pending_tokens += atom_tokens
        if pending_tokens >= chunk_tokens:
            flush()
    flush()
    return records

def add_hls_tags(header: str, body: str) -> str:
    loops = sorted(set(re.findall(r"\b(loop\d+)\b", body)))
    tags = []
    if loops:
        tags.append("LOOPS: " + ", ".join(loops[:20]))
    if "set_directive_pipeline" in body or "pipeline" in body:
        tags.append("HAS_PIPELINE")
    if "set_directive_dataflow" in body or "dataflow" in body:
        tags.append("HAS_DATAFLOW")
    if "set_directive_array_partition" in body or "array_partition" in body or "partition" in body:
        tags.append("HAS_PARTITION")
    if "csynth" in body.lower() or "Latency" in body or "Utilization" in body:
        tags.append("HAS_CSYNTH")
    if tags:
        return header + "\nHLS_TAGS: " + " | ".join(tags) + "\n"
    return header + "\n"
