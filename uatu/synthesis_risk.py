"""Pre-verification synthesis-risk estimation (Uatu C3).

For a candidate (the transformed source with its inserted pragmas) the estimator returns

    u0 = (legality_flag, log(1 + L0) + log(E))

compared lexicographically: source-level legality warnings come first, then a numeric score built
from the baseline synthesis latency ``L0`` and the pragma-induced hardware expansion ``E >= 1``.
``E`` combines only source-supported factors: explicit UNROLL / ARRAY_PARTITION / ARRAY_RESHAPE
factors, constant trip counts of fully unrolled loops, products along genuinely nested unrolled
loops, inner-loop trip counts under a pipelined scope, and resolved complete-array dimensions.
Unknown bounds stay unknown; nothing here reads a synthesis outcome.

A candidate is flagged high risk when ``u0 >= tau`` (lexicographic).  ``tau`` is calibrated on
labelled executions under a false-positive-rate cap (``calibrate_threshold``).
"""
from __future__ import annotations

import ast
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import tree_sitter_cpp
from tree_sitter import Language, Parser

Score = Tuple[int, float]
SOURCE_SUFFIXES = {".c", ".cc", ".cpp", ".h", ".hpp"}


def hls_pragmas(text: str) -> List[str]:
    """HLS pragmas of a source text, comments removed, whitespace normalized."""
    clean = re.sub(r"/\*.*?\*/|//[^\n]*", "", text, flags=re.DOTALL)
    return [re.sub(r"\s+", " ", s.strip()) for s in re.findall(r"^\s*(#\s*pragma\s+HLS\s+[^\n]+)", clean, re.MULTILINE)]


def added_pragmas(candidate_texts: Iterable[str], baseline_texts: Iterable[str]) -> List[str]:
    """Pragmas present in the candidate sources and absent from the baseline sources (multiset difference)."""
    current = [p for text in candidate_texts for p in hls_pragmas(text)]
    baseline = [p for text in baseline_texts for p in hls_pragmas(text)]
    return sorted((Counter(current) - Counter(baseline)).elements())


def max_explicit_factor(pragmas: Iterable[str]) -> int:
    """Largest explicit ``factor=`` among UNROLL / ARRAY_PARTITION / ARRAY_RESHAPE pragmas (at least 1)."""
    factors = [1]
    for pragma in pragmas:
        family = re.search(r"^\s*#\s*pragma\s+HLS\s+(UNROLL|ARRAY_PARTITION|ARRAY_RESHAPE)\b", pragma, re.IGNORECASE)
        if not family:
            continue
        match = re.search(r"\bfactor\s*=\s*(\d+)\b", pragma, re.IGNORECASE)
        if match and int(match.group(1)) >= 1:
            factors.append(int(match.group(1)))
    return max(factors)


def walk(node):
    yield node
    for child in node.named_children:
        yield from walk(child)


def parents(node):
    node = node.parent
    while node:
        yield node
        node = node.parent


def owner(node, kinds):
    return next((p for p in parents(node) if p.type in kinds), None)


def integer(expression, constants):
    try:
        tree = ast.parse(expression.strip(), mode='eval').body
        def value(n):
            if isinstance(n, ast.Constant) and type(n.value) is int:
                return n.value
            if isinstance(n, ast.Name):
                return constants[n.id]
            if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.UAdd, ast.USub)):
                return value(n.operand) * (-1 if isinstance(n.op, ast.USub) else 1)
            if isinstance(n, ast.BinOp):
                a, b = value(n.left), value(n.right)
                if isinstance(n.op, ast.Add):
                    return a + b
                if isinstance(n.op, ast.Sub):
                    return a - b
                if isinstance(n.op, ast.Mult):
                    return a * b
                if isinstance(n.op, (ast.Div, ast.FloorDiv)) and b and a >= 0 and b > 0:
                    return a // b
            raise ValueError('unsupported_expression')
        return value(tree)
    except (SyntaxError, ValueError, KeyError, TypeError, RecursionError):
        return None


def constants_from(texts):
    definitions = {}
    for text in texts:
        depth = 0
        for line in re.sub(r'/\*.*?\*/|//[^\n]*', '', text, flags=re.DOTALL).splitlines():
            if re.match(r'\s*#\s*(if|ifdef|ifndef)\b', line):
                depth += 1
            if re.match(r'\s*#\s*endif\b', line):
                depth = max(0, depth - 1)
            if depth:
                continue
            m = re.match(r'\s*#\s*define\s+(\w+)\s+([^\n]+)$', line)
            if not m:
                m = re.match(r'\s*(?:static\s+)?(?:const|constexpr)\s+(?:unsigned\s+)?int\s+(\w+)\s*=\s*([^;]+);', line)
            if m:
                definitions.setdefault(m[1], set()).add(m[2].strip())
    unique = {k: next(iter(v)) for k, v in definitions.items() if len(v) == 1}
    resolved = {}
    for _ in range(len(unique) + 1):
        prior = len(resolved)
        for key, expression in unique.items():
            v = integer(expression, resolved)
            if v is not None:
                resolved[key] = v
        if len(resolved) == prior:
            break
    return resolved


def tripcount(header, constants):
    m = re.match(r'\s*for\s*\(([^;]+);([^;]+);([^)]*)\)', header)
    if not m:
        return None
    init = re.search(r'\b(\w+)\s*=\s*(.+)$', m[1])
    if not init:
        return None
    iv = init[1]
    cond = re.fullmatch(r'\s*' + re.escape(iv) + r'\s*(<=|<)\s*(.+?)\s*', m[2])
    step = m[3].replace(' ', '')
    if step in [iv + '++', '++' + iv]:
        stride = 1
    elif step.startswith(iv + '+='):
        stride = integer(step[len(iv) + 2:], constants)
    else:
        return None
    low = integer(init[2], constants)
    high = integer(cond[2], constants) if cond else None
    if low is None or high is None or stride is None or stride <= 0:
        return None
    return max(0, (high - low + (cond[1] == '<=') + stride - 1) // stride)


def analyze_sources(texts, added_pragmas, explicit_factor):
    parser = Parser(Language(tree_sitter_cpp.language()))
    constants = constants_from(texts.values())
    selected = Counter(re.sub(r'\s+', ' ', p.strip()) for p in added_pragmas)
    evidence, violations, unknown = [], [], []
    maximum = explicit_factor
    for path, text in texts.items():
        source = text.encode()
        tree = parser.parse(source)
        nodes = list(walk(tree.root_node))
        def raw(n, source=source):
            return source[n.start_byte:n.end_byte].decode()
        added = []
        for n in nodes:
            if n.type != 'preproc_call':
                continue
            line = re.sub(r'\s+', ' ', raw(n).strip())
            if selected[line] > 0:
                selected[line] -= 1
                added.append((n, line))
        if not added:
            continue
        stripped = re.sub(r'^[ \t]*#\s*pragma\s+HLS[^\n]*', lambda m: ' ' * len(m[0].encode()), text, flags=re.MULTILINE)
        if tree.root_node.has_error:
            clean_tree = parser.parse(stripped.encode())
            if not clean_tree.root_node.has_error:
                # Label/pragma/loop is accepted by HLS but not this grammar.
                # Only a pragma interrupting an actual statement is a guard.
                statements = [s for s in walk(clean_tree.root_node) if s.type in {'declaration', 'expression_statement', 'return_statement'}]
                for n, line in added:
                    if any(s.start_byte < n.start_byte < s.end_byte for s in statements):
                        violations.append({'check': 'pragma_inside_statement', 'file': path, 'line': n.start_point[0] + 1, 'pragma': line})
                unknown.append({'file': path, 'reason': 'generic_pragma_parse_error_not_legality_proof'})
            unknown.append({'file': path, 'reason': 'parse_errors_skip_structural_inference'})
            continue
        arrays = []
        for n in nodes:
            if n.type != 'array_declarator' or n.parent.type == 'array_declarator':
                continue
            name = re.match(r'\s*(\w+)\s*\[', raw(n))
            if name:
                arrays.append((name[1], n, re.findall(r'\[([^\]]*)\]', raw(n))))
        loops = [n for n in nodes if n.type == 'for_statement']
        tc = {n.id: tripcount(raw(n), constants) for n in loops}
        unroll, pipelines = {}, []
        for n, line in added:
            if any(p.type.startswith('preproc_') for p in parents(n)):
                unknown.append({'file': path, 'line': n.start_point[0] + 1, 'reason': 'conditional_preprocessing'})
                continue
            fn = owner(n, {'function_definition'})
            location = {'file': path, 'line': n.start_point[0] + 1, 'pragma': line}
            if fn is None:
                violations.append({**location, 'check': 'pragma_outside_function'})
                continue
            scope = owner(n, {'for_statement', 'while_statement', 'do_statement', 'function_definition'})
            if re.search(r'\bUNROLL\b', line, re.IGNORECASE) and not re.search(r'\b(off|region)\b', line, re.IGNORECASE):
                factor = re.search(r'\bfactor\s*=\s*(\w+)', line, re.IGNORECASE)
                v = integer(factor[1], constants) if factor else tc.get(scope.id)
                if scope.type == 'for_statement' and v is not None and v > 0:
                    unroll[scope.id] = min(v, tc[scope.id]) if tc.get(scope.id) else v
                    evidence.append({**location, 'kind': 'unroll', 'factor': unroll[scope.id], 'loop_line': scope.start_point[0] + 1})
                else:
                    unknown.append({**location, 'reason': 'unroll_bound_or_scope_unresolved'})
            if re.search(r'\bPIPELINE\b', line, re.IGNORECASE) and not re.search(r'\boff\b', line, re.IGNORECASE):
                pipelines.append(scope)
            if re.search(r'\bARRAY_(PARTITION|RESHAPE)\b', line, re.IGNORECASE):
                variable = re.search(r'\bvariable\s*=\s*(\w+)\b', line)
                if not variable:
                    continue
                matches = [(a, node, dims) for a, node, dims in arrays if a == variable[1]
                           and owner(node, {'function_definition'}) in [None, fn]]
                block = owner(n, {'compound_statement'})
                before = [a for a in matches if a[1].start_byte < n.start_byte
                          and (owner(a[1], {'compound_statement'}) in [None, block]
                               or owner(a[1], {'parameter_declaration'}) is not None)]
                after = [a for a in matches if a[1].start_byte > n.start_byte and owner(a[1], {'compound_statement'}) == block]
                if not before and len(after) == 1:
                    violations.append({**location, 'check': 'array_pragma_before_declaration', 'variable': variable[1], 'declaration_line': after[0][1].start_point[0] + 1})
                visible = before if len(before) == 1 else []
                if re.search(r'\bcomplete\b', line, re.IGNORECASE):
                    dim = re.search(r'\bdim\s*=\s*(\d+)', line)
                    axis = int(dim[1]) if dim else 1
                    dims = visible[0][2] if visible else []
                    chosen = dims if axis == 0 else dims[axis - 1:axis] if 1 <= axis <= len(dims) else []
                    sizes = [integer(d, constants) for d in chosen]
                    if sizes and all(v is not None and v > 0 for v in sizes):
                        v = math.prod(sizes)
                        maximum = max(maximum, v)
                        evidence.append({**location, 'kind': 'complete_array', 'factor': v, 'dimensions': chosen})
                    else:
                        unknown.append({**location, 'reason': 'array_extent_or_binding_unresolved'})
            if re.search(r'\bDATAFLOW\b', line, re.IGNORECASE):
                block = owner(n, {'compound_statement'})
                if block is None:
                    continue
                writers = {}
                for child in block.named_children:
                    if child.type != 'for_statement':
                        continue
                    body = raw(child)
                    names = set(re.findall(r'\b(\w+)\s*(?:\[[^\]\n]+\]\s*)+(?:\+=|-=|\*=|/=|=(?!=))', body))
                    for name in names:
                        outer = [a for a in arrays if a[0] == name and a[1].start_byte < child.start_byte
                                 and owner(a[1], {'function_definition'}) in [None, fn]]
                        shadow = [a for a in arrays if a[0] == name and child.start_byte <= a[1].start_byte < child.end_byte]
                        if outer and not shadow:
                            writers.setdefault(name, []).append(child.start_point[0] + 1)
                for name, sites in writers.items():
                    if len(sites) > 1:
                        violations.append({**location, 'check': 'dataflow_separate_loop_writers', 'variable': name, 'loop_lines': sites})
        for loop in loops:
            chain = [loop, *[p for p in parents(loop) if p.type == 'for_statement']]
            own = math.prod(unroll.get(p.id, 1) for p in chain)
            maximum = max(maximum, own)
            for pipeline in pipelines:
                descendants = [p for p in chain if pipeline.start_byte < p.start_byte and p.end_byte <= pipeline.end_byte]
                if not descendants:
                    continue
                values = [tc.get(p.id) for p in descendants]
                if all(v is not None and v > 0 for v in values):
                    v = math.prod(values) * unroll.get(pipeline.id, 1)
                    maximum = max(maximum, v)
                    evidence.append({'file': path, 'kind': 'pipeline_descendant_path', 'pipeline_line': pipeline.start_point[0] + 1,
                                     'loop_lines': [p.start_point[0] + 1 for p in descendants], 'tripcounts': values, 'factor': v})
                else:
                    unknown.append({'file': path, 'line': pipeline.start_point[0] + 1, 'reason': 'pipeline_descendant_bound_unknown'})
    return {'effective_factor': maximum, 'legality_flag': bool(violations), 'violations': violations,
            'expansion_evidence': evidence, 'unknown': unknown, 'constants': constants}


def risk_score(texts: Dict[str, str], pragmas: Sequence[str], baseline_latency: float) -> Dict[str, Any]:
    """Score one candidate.

    texts             candidate source files {path: text} (pragmas already inserted)
    pragmas           the pragmas the candidate adds to the baseline
    baseline_latency  maximum latency of the baseline synthesis report (cycles), > 0
    """
    if not baseline_latency or baseline_latency <= 0:
        raise ValueError("baseline latency must be positive")
    explicit = max_explicit_factor(pragmas)
    evidence = analyze_sources(texts, pragmas, explicit)
    score: Score = (int(evidence["legality_flag"]), math.log1p(baseline_latency) + math.log(evidence["effective_factor"]))
    return {
        "score": score,
        "baseline_latency": baseline_latency,
        "max_explicit_factor": explicit,
        "effective_factor": evidence["effective_factor"],
        "violations": evidence["violations"],
        "expansion_evidence": evidence["expansion_evidence"],
        "unknown": evidence["unknown"],
    }


def score_run_dir(run_dir: str | Path, baseline_dir: str | Path, baseline_latency: float) -> Dict[str, Any]:
    """Score a materialized candidate run directory against the baseline source tree.

    The synthesized source files are the ones the run's DONE.json lists (``tcl_synthesis_sources``);
    each is paired with the file of the same relative path under ``baseline_dir`` (or its ``source/``).
    """
    import json

    run, base = Path(run_dir), Path(baseline_dir)
    done = json.loads((run / "DONE.json").read_text())
    paths = [run / p for p in done["tcl_synthesis_sources"] if Path(p).suffix in SOURCE_SUFFIXES]
    current, baseline = [], []
    for path in paths:
        rel = path.relative_to(run)
        options = list(dict.fromkeys(p.resolve() for p in (base / rel, base / "source" / rel) if p.is_file()))
        if len(options) != 1:
            raise ValueError(f"baseline file for {rel} is missing or ambiguous")
        current.append(path.read_text())
        baseline.append(options[0].read_text())
    added = added_pragmas(current, baseline)
    if not added:
        raise ValueError("the candidate adds no pragma")
    out = risk_score({str(p): p.read_text() for p in paths}, added, baseline_latency)
    out["added_pragmas"] = added
    out["hls_wall_time_s"] = done.get("hls_wall_time_s")
    return out


def calibrate_threshold(examples: Sequence[Dict[str, Any]], fpr_cap: float = 0.10) -> Optional[Score]:
    """Smallest threshold whose false-positive rate on the labelled examples stays within the cap.

    examples: rows with ``score`` (as returned by ``risk_score``) and ``label`` (1 = synthesis failed,
    0 = synthesis passed).  Returns None when no threshold satisfies the cap.
    """
    passed = [tuple(r["score"]) for r in examples if r["label"] == 0]
    for score in sorted({tuple(r["score"]) for r in examples}):
        if sum(s >= score for s in passed) <= math.floor(fpr_cap * len(passed) + 1e-12):
            return score
    return None


def is_high_risk(score: Sequence[float], threshold: Optional[Sequence[float]]) -> bool:
    return threshold is not None and tuple(score) >= tuple(threshold)


def detection_metrics(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Failure-detection summary for rows with ``label`` and ``flag``."""
    tp = sum(r["label"] == 1 and r["flag"] for r in rows)
    fp = sum(r["label"] == 0 and r["flag"] for r in rows)
    positives = sum(r["label"] for r in rows)
    negatives = len(rows) - positives
    return {
        "n": len(rows), "failures": positives, "caught": tp, "missed": positives - tp, "false_alarms": fp,
        "successes": negatives,
        "recall": tp / positives if positives else None,
        "precision": tp / (tp + fp) if tp + fp else None,
        "fpr": fp / negatives if negatives else None,
    }
