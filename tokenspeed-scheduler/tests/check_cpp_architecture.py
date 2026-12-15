# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Deterministic C++ architecture checks for tokenspeed-scheduler.

Checks enforced on ``tokenspeed-scheduler/csrc`` without requiring C++ type
inference (checks that depend on resolved C++ types belong in the C++ type
system or Clang AST / clang-tidy rather than lexical Python heuristics):

1. ``layer-include``: enforces a strict unidirectional layer DAG across
   ``csrc/`` (resolving both file-relative and root-relative quote includes,
   failing closed on unregistered layers) and keeps ``prefix_matcher.h``
   independent of ``boundary_tree.h``. ``scheduler/operations/`` holds
   split-out ``Scheduler`` method definitions and belongs to the ``scheduler``
   layer, while ``scheduler/outside_events/`` stays a strictly lower data-only
   layer.
2. ``hand-rolled-ceil-div``: rejects ``(a + b - 1) / b`` outside ``utils.h``
   in favor of overflow-safe ``CeilDiv``. Grouping parentheses are normalized
   and an addend must match the divisor after ``/`` so non-ceil expressions
   such as ``(offset + length - 1) / page_size`` are not flagged.

The ratchet baseline tracks counts per ``(rule, file, symbol)`` key: fixing
one violation and introducing another with the same key in the same file keeps
the count unchanged, so reviewers should inspect diffs alongside baseline
updates.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

SCHEDULER_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSRC_ROOT = SCHEDULER_ROOT / "csrc"
DEFAULT_BASELINE_PATH = (
    Path(__file__).resolve().with_name("cpp_architecture_baseline.json")
)

CPP_SUFFIXES = frozenset({".h", ".hpp", ".cc", ".cpp"})

# Strict DAG of allowed cross-layer include edges. ``scheduler/operations/`` is
# classified into ``scheduler`` because its ``.cpp`` files define ``Scheduler``
# member functions directly.
ALLOWED_LAYER_DEPS: dict[str, frozenset[str]] = {
    "root": frozenset(),
    "core": frozenset({"root"}),
    "resource": frozenset({"core", "root"}),
    "cache/core": frozenset({"core", "root"}),
    "cache/prefix": frozenset({"cache/core", "core", "root"}),
    "cache/allocator": frozenset({"cache/core", "cache/prefix", "core", "root"}),
    "cache/group": frozenset(
        {"cache/allocator", "cache/core", "cache/prefix", "core", "root"}
    ),
    "cache/coordinator": frozenset(
        {
            "cache/allocator",
            "cache/core",
            "cache/group",
            "cache/prefix",
            "core",
            "root",
        }
    ),
    "cache/tier": frozenset(
        {
            "cache/allocator",
            "cache/coordinator",
            "cache/core",
            "cache/group",
            "cache/prefix",
            "core",
            "resource",
            "root",
        }
    ),
    "fsm": frozenset(
        {
            "cache/allocator",
            "cache/coordinator",
            "cache/core",
            "cache/group",
            "cache/prefix",
            "cache/tier",
            "core",
            "resource",
            "root",
        }
    ),
    "scheduler/outside_events": frozenset({"cache/core", "cache/tier", "core", "root"}),
    "scheduler": frozenset(
        {
            "cache/allocator",
            "cache/coordinator",
            "cache/core",
            "cache/group",
            "cache/prefix",
            "cache/tier",
            "core",
            "fsm",
            "resource",
            "root",
            "scheduler/outside_events",
        }
    ),
}

INCLUDE_RE = re.compile(r'^\s*#include\s+"([^"]+)"')
ONE_LITERAL_RE = re.compile(r"^1[uUlL]*$")
CAST_PREFIX_RE = re.compile(
    r"(?:(?:static_cast|const_cast|reinterpret_cast)\s*<[^<>]*>\s*|"
    + r"\b(?:(?:std::)?(?:u?int(?:8|16|32|64)_t|size_t|ptrdiff_t)|int|long|unsigned)\s*)"
)
DIVISOR_CAST_PREFIX_RE = re.compile(
    r"^(?:(?:static_cast|const_cast|reinterpret_cast)\s*<[^<>]*>\s*|"
    + r"(?:std::)?(?:u?int(?:8|16|32|64)_t|size_t|ptrdiff_t)\s*)"
)
DIVIDEND_PRECEDING_KEYWORDS = frozenset(
    {"return", "co_return", "case", "else", "throw", "and", "or", "not"}
)
SCALAR_CAST_TYPES = frozenset(
    {
        "int",
        "long",
        "unsigned",
        "int8_t",
        "int16_t",
        "int32_t",
        "int64_t",
        "uint8_t",
        "uint16_t",
        "uint32_t",
        "uint64_t",
        "size_t",
        "ptrdiff_t",
    }
)
TRAILING_CAST_RE = re.compile(
    r"(?:static_cast|const_cast|reinterpret_cast)\s*<[^<>]*>\s*$"
)


@dataclass(frozen=True)
class Finding:
    rule: str
    rel_path: str
    line: int
    symbol: str
    snippet: str
    guidance: str

    @property
    def baseline_key(self) -> str:
        return f"{self.rule}|{self.rel_path}|{self.symbol}"


@dataclass
class _ParenFrame:
    open_index: int
    open_line: int
    is_single_expr: bool = True


def classify_layer(rel_path: str) -> str:
    """Map a csrc-relative path to its architectural layer."""
    parts = Path(rel_path).parts
    if len(parts) == 1:
        return "root"
    if parts[0] == "cache":
        if len(parts) == 2:
            return "cache/group"
        return f"cache/{parts[1]}"
    if parts[0] == "scheduler" and len(parts) > 2 and parts[1] == "outside_events":
        return "scheduler/outside_events"
    return parts[0]


def strip_line_comments(lines: list[str]) -> list[str]:
    """Return code-only text per line with // and /* */ comments blanked out."""
    code_lines: list[str] = []
    in_block = False
    for line in lines:
        out: list[str] = []
        i = 0
        n = len(line)
        in_string = False
        while i < n:
            if in_block:
                if i + 1 < n and line[i : i + 2] == "*/":
                    in_block = False
                    i += 2
                else:
                    i += 1
                continue
            ch = line[i]
            if in_string:
                out.append(ch)
                if ch == "\\" and i + 1 < n:
                    out.append(line[i + 1])
                    i += 2
                    continue
                if ch == '"':
                    in_string = False
                i += 1
                continue
            if ch == '"':
                in_string = True
                out.append(ch)
                i += 1
                continue
            if i + 1 < n and line[i : i + 2] == "//":
                break
            if i + 1 < n and line[i : i + 2] == "/*":
                in_block = True
                i += 2
                continue
            out.append(ch)
            i += 1
        code_lines.append("".join(out))
    return code_lines


def blank_string_and_char_literals(code_text: str) -> str:
    """Replace string and char literal bodies with spaces, preserving newlines."""
    out: list[str] = []
    i = 0
    n = len(code_text)
    in_string = False
    in_char = False
    while i < n:
        ch = code_text[i]
        if ch == "\n":
            in_string = False
            in_char = False
            out.append(ch)
            i += 1
            continue
        if in_string:
            if ch == "\\" and i + 1 < n:
                out.append(" ")
                out.append("\n" if code_text[i + 1] == "\n" else " ")
                i += 2
                continue
            out.append('"' if ch == '"' else " ")
            if ch == '"':
                in_string = False
            i += 1
            continue
        if in_char:
            if ch == "\\" and i + 1 < n:
                out.append(" ")
                out.append("\n" if code_text[i + 1] == "\n" else " ")
                i += 2
                continue
            out.append("'" if ch == "'" else " ")
            if ch == "'":
                in_char = False
            i += 1
            continue
        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
            continue
        if ch == "'":
            prev_ch = code_text[i - 1] if i > 0 else ""
            if not (prev_ch.isalnum() or prev_ch == "_"):
                in_char = True
            out.append(ch)
            i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def resolve_quote_include(
    include_rel: str, src_path: Path, csrc_root: Path
) -> str | None:
    """Resolve a C++ quote include to a csrc-relative POSIX path, or None.

    Quote includes search the including file's directory first and then the
    include search root (``csrc_root``).
    """
    resolved_root = csrc_root.resolve()
    candidates = (src_path.parent / include_rel, resolved_root / include_rel)
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved.is_file() and resolved.is_relative_to(resolved_root):
            return resolved.relative_to(resolved_root).as_posix()
    return None


def _strip_outer_parens(expr: str) -> str:
    """Strip balanced outer grouping parentheses around ``expr``."""
    cur = expr.strip()
    while cur.startswith("(") and cur.endswith(")"):
        depth = 0
        wraps_whole = True
        for idx, ch in enumerate(cur):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and idx != len(cur) - 1:
                    wraps_whole = False
                    break
        if not wraps_whole:
            break
        cur = cur[1:-1].strip()
    return cur


def _find_matching_delim(text: str, open_pos: int, open_ch: str, close_ch: str) -> int:
    """Return index of matching ``close_ch`` for ``open_ch`` at ``open_pos``, or -1."""
    depth = 0
    for idx in range(open_pos, len(text)):
        if text[idx] == open_ch:
            depth += 1
        elif text[idx] == close_ch:
            depth -= 1
            if depth == 0:
                return idx
    return -1


def _has_top_level_compound_op(expr: str) -> bool:
    """Return True if ``expr`` has a top-level operator (including ``<<``/``>>`` shifts)."""
    depth_paren = 0
    depth_bracket = 0
    depth_brace = 0
    depth_angle = 0
    i = 0
    n = len(expr)
    while i < n:
        ch = expr[i]
        if ch == "(":
            depth_paren += 1
        elif ch == ")":
            depth_paren = max(0, depth_paren - 1)
        elif ch == "[":
            depth_bracket += 1
        elif ch == "]":
            depth_bracket = max(0, depth_bracket - 1)
        elif ch == "{":
            depth_brace += 1
        elif ch == "}":
            depth_brace = max(0, depth_brace - 1)
        elif depth_paren == 0 and depth_bracket == 0 and depth_brace == 0:
            two = expr[i : i + 2]
            if two == "->":
                i += 2
                continue
            if depth_angle > 0:
                if ch == "<":
                    depth_angle += 1
                elif ch == ">":
                    depth_angle -= 1
                i += 1
                continue
            if two in {"<<", "<=", ">>", ">=", "==", "!=", "&&", "||"}:
                return True
            if ch == "<":
                depth_angle += 1
            elif ch in {">", "+", "-", "*", "/", "%", "&", "|", "^", "?"}:
                return True
        i += 1
    return False


def _strip_balanced_casts(expr: str) -> str:
    """Unwrap balanced scalar cast wrappers without corrupting surrounding factors."""
    cur = _strip_outer_parens(expr)
    out: list[str] = []
    i = 0
    n = len(cur)
    while i < n:
        match = CAST_PREFIX_RE.match(cur, i)
        if match is not None and (
            i == 0 or not (cur[i - 1].isalnum() or cur[i - 1] in {"_", ":"})
        ):
            open_pos = match.end()
            if open_pos < n and cur[open_pos] in {"(", "{"}:
                open_ch = cur[open_pos]
                close_ch = ")" if open_ch == "(" else "}"
                close_pos = _find_matching_delim(cur, open_pos, open_ch, close_ch)
                if close_pos > open_pos:
                    inner = _strip_balanced_casts(cur[open_pos + 1 : close_pos])
                    is_whole_expr = i == 0 and close_pos == n - 1
                    if not is_whole_expr and _has_top_level_compound_op(inner):
                        out.append(f"({inner})")
                    else:
                        out.append(inner)
                    i = close_pos + 1
                    continue
        out.append(cur[i])
        i += 1
    return _strip_outer_parens("".join(out))


def _normalize_operand(expr: str) -> str:
    """Normalize an operand for ceil-div addend/divisor comparison."""
    return re.sub(r"\s+", "", _strip_balanced_casts(expr))


def _split_top_level_additive(expr: str) -> list[tuple[str, str]]:
    """Split ``expr`` into top-level ``(sign, term)`` additive pieces."""
    cur = _strip_outer_parens(expr)
    if not cur:
        return []
    raw_terms: list[tuple[str, str]] = []
    depth_paren = 0
    depth_bracket = 0
    depth_brace = 0
    depth_angle = 0
    sign = "+"
    start = 0
    i = 0
    n = len(cur)
    while i < n:
        ch = cur[i]
        if ch == "(":
            depth_paren += 1
        elif ch == ")":
            depth_paren = max(0, depth_paren - 1)
        elif ch == "[":
            depth_bracket += 1
        elif ch == "]":
            depth_bracket = max(0, depth_bracket - 1)
        elif ch == "{":
            depth_brace += 1
        elif ch == "}":
            depth_brace = max(0, depth_brace - 1)
        elif depth_paren == 0 and depth_bracket == 0 and depth_brace == 0:
            two = cur[i : i + 2]
            if two == "->":
                i += 2
                continue
            if depth_angle > 0:
                if ch == "<":
                    depth_angle += 1
                elif ch == ">":
                    depth_angle -= 1
                i += 1
                continue
            # Operators with lower precedence than `+`/`-` (shifts, comparisons,
            # bitwise/logical ops, ternary) mean this group is not a plain sum.
            if two in {"<<", ">>", "<=", ">=", "==", "!=", "&&", "||"}:
                return []
            if ch in {"&", "|", "^", "?"}:
                return []
            if ch == ":" and two != "::" and (i == 0 or cur[i - 1] != ":"):
                return []
            if ch == "<":
                depth_angle += 1
            elif ch == ">":
                return []
            elif ch in {"+", "-"}:
                if i + 1 < n and cur[i + 1] == ch:
                    i += 2
                    continue
                piece = cur[start:i].strip()
                if piece:
                    raw_terms.append((sign, piece))
                    sign = ch
                    start = i + 1
        i += 1
    tail = cur[start:].strip()
    if tail:
        raw_terms.append((sign, tail))
    return raw_terms


def _flatten_additive_terms(expr: str) -> list[tuple[str, str]]:
    """Recursively unwrap grouping parentheses on positive additive terms."""
    flattened: list[tuple[str, str]] = []
    for term_sign, piece in _split_top_level_additive(expr):
        stripped = _strip_outer_parens(piece)
        if term_sign == "+" and stripped != piece:
            flattened.extend(_flatten_additive_terms(stripped))
        else:
            flattened.append((term_sign, stripped))
    return flattened


def _terms_match_ceil_div(terms: list[tuple[str, str]], norm_divisor: str) -> bool:
    """Return True if ``terms`` has >=2 positive terms, a ``- 1``, and ``norm_divisor``."""
    if len(terms) < 3:
        return False
    has_minus_one = any(
        sign == "-" and ONE_LITERAL_RE.match(_normalize_operand(term))
        for sign, term in terms
    )
    if not has_minus_one:
        return False
    positive_terms = [_normalize_operand(term) for sign, term in terms if sign == "+"]
    return len(positive_terms) >= 2 and norm_divisor in positive_terms


def _try_consume_template_args(text: str, open_angle: int) -> int | None:
    """If ``text[open_angle:]`` starts ``<template-args>(``, return index after ``>``."""
    n = len(text)
    if (
        open_angle >= n
        or text[open_angle] != "<"
        or text[open_angle : open_angle + 2] in {"<<", "<="}
    ):
        return None
    depth = 0
    i = open_angle
    while i < n:
        two = text[i : i + 2]
        if two in {"&&", "||", "==", "!=", "->", "<<", "<=", ">="}:
            return None
        ch = text[i]
        if ch in {";", "{", "}", "?"}:
            return None
        if ch == "<":
            depth += 1
        elif ch == ">":
            depth -= 1
            if depth == 0:
                j = i + 1
                while j < n and text[j].isspace():
                    j += 1
                return i + 1 if j < n and text[j] == "(" else None
        i += 1
    return None


def _extract_divisor_expr(clean_code: str, start: int) -> str:
    """Read the primary/postfix/cast divisor operand starting after ``/``."""
    n = len(clean_code)
    i = start
    while i < n and clean_code[i].isspace():
        i += 1
    if i >= n:
        return ""
    expr_start = i

    # Consume an optional cast prefix such as `static_cast<std::int64_t>` or `std::size_t`.
    cast_prefix = DIVISOR_CAST_PREFIX_RE.match(clean_code[i:])
    if cast_prefix is not None:
        after_prefix = i + cast_prefix.end()
        if after_prefix < n and clean_code[after_prefix] in {"(", "{"}:
            i = after_prefix

    def _consume_balanced(pos: int, open_ch: str, close_ch: str) -> int:
        end = _find_matching_delim(clean_code, pos, open_ch, close_ch)
        return end + 1 if end >= 0 else n

    if i < n and clean_code[i] == "(":
        i = _consume_balanced(i, "(", ")")
    elif i < n and clean_code[i] == "{":
        i = _consume_balanced(i, "{", "}")
    else:
        while i < n:
            if clean_code[i].isalnum() or clean_code[i] == "_":
                i += 1
            elif clean_code[i : i + 2] == "::":
                i += 2
            else:
                break

    # Consume postfix member access, template calls, calls, and subscripts
    # (`std::get<0>(sizes)`, `a.b()->c[0]`).
    while i < n:
        if clean_code[i] == ".":
            i += 1
            while i < n and (clean_code[i].isalnum() or clean_code[i] == "_"):
                i += 1
        elif clean_code[i : i + 2] == "->":
            i += 2
            while i < n and (clean_code[i].isalnum() or clean_code[i] == "_"):
                i += 1
        elif clean_code[i] == "<":
            after_angles = _try_consume_template_args(clean_code, i)
            if after_angles is None:
                break
            i = after_angles
        elif clean_code[i] == "(":
            i = _consume_balanced(i, "(", ")")
        elif clean_code[i] == "[":
            i = _consume_balanced(i, "[", "]")
        elif clean_code[i] == "{":
            i = _consume_balanced(i, "{", "}")
        else:
            break

    return clean_code[expr_start:i].strip()


def _is_blocked_before_cast_or_paren(prefix: str) -> bool:
    """Return True if ``prefix`` ends with an operator that makes the RHS non-dividend."""
    stripped = prefix.rstrip()
    if not stripped:
        return False
    return stripped[-1] in {"/", "*", "%", "."} or stripped.endswith("->")


def _is_standalone_dividend_paren(clean_code: str, open_index: int) -> bool:
    """Return False when ``(`` is a call/macro argument list or RHS of ``*``/``/``/``%``."""
    end = open_index
    while end > 0 and clean_code[end - 1].isspace():
        end -= 1
    if end == 0:
        return True
    prefix = clean_code[max(0, end - 128) : end]
    if not prefix:
        return True

    cast_match = TRAILING_CAST_RE.search(prefix)
    if cast_match is not None:
        return not _is_blocked_before_cast_or_paren(prefix[: cast_match.start()])

    prev_ch = prefix[-1]
    if prev_ch in {"/", "*", "%"}:
        return False
    if prev_ch.isalnum() or prev_ch == "_":
        start = len(prefix) - 1
        while start > 0 and (prefix[start - 1].isalnum() or prefix[start - 1] == "_"):
            start -= 1
        token = prefix[start:]
        before = prefix[:start].rstrip()
        if token in DIVIDEND_PRECEDING_KEYWORDS:
            return not (
                before.endswith(".") or before.endswith("->") or before.endswith("::")
            )
        if token in SCALAR_CAST_TYPES:
            if before.endswith("std::"):
                before = before[: -len("std::")].rstrip()
            elif before.endswith("::"):
                return False
            return not _is_blocked_before_cast_or_paren(before)
        return False
    return True


def find_hand_rolled_ceil_div_lines(clean_code: str) -> list[int]:
    """Return 1-based line numbers of hand-rolled ``(a + b - 1) / b`` expressions.

    Normalizes grouping parentheses (``((a + b) - 1) / b``, ``((a + b - 1)) / b``,
    ``(a + b - (1)) / b``) and verifies that an actual addition has a positive
    addend matching the divisor after ``/`` so non-ceil expressions like
    ``(offset + length - 1) / page_size`` and ``(page_size - offset - 1) / page_size``
    are not flagged.
    """
    matched_lines: list[int] = []
    stack: list[_ParenFrame] = []
    line = 1
    i = 0
    n = len(clean_code)

    while i < n:
        ch = clean_code[i]
        if ch == "\n":
            line += 1
            i += 1
            continue
        if ch == "(":
            stack.append(_ParenFrame(open_index=i, open_line=line))
        elif ch in {",", ";"} and stack:
            stack[-1].is_single_expr = False
        elif ch == ")" and stack:
            frame = stack.pop()
            if not frame.is_single_expr:
                i += 1
                continue
            j = i + 1
            while j < n and clean_code[j].isspace():
                j += 1
            if j >= n or clean_code[j] != "/" or clean_code[j : j + 2] == "/=":
                i += 1
                continue
            if not _is_standalone_dividend_paren(clean_code, frame.open_index):
                i += 1
                continue
            divisor = _extract_divisor_expr(clean_code, j + 1)
            norm_divisor = _normalize_operand(divisor)
            if not norm_divisor:
                i += 1
                continue
            inner = clean_code[frame.open_index + 1 : i]
            raw_terms = _split_top_level_additive(inner)
            if _terms_match_ceil_div(raw_terms, norm_divisor) or _terms_match_ceil_div(
                _flatten_additive_terms(inner), norm_divisor
            ):
                matched_lines.append(frame.open_line)
        i += 1

    return matched_lines


def scan_csrc(csrc_root: Path) -> list[Finding]:
    """Scan all C++ sources under ``csrc_root`` and return deterministic findings."""
    findings: list[Finding] = []
    files = sorted(
        path
        for path in csrc_root.rglob("*")
        if path.is_file() and path.suffix in CPP_SUFFIXES
    )
    for path in files:
        rel_path = path.relative_to(csrc_root).as_posix()
        src_layer = classify_layer(rel_path)
        raw_lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
        code_lines = strip_line_comments(raw_lines)
        clean_code = blank_string_and_char_literals("\n".join(code_lines))

        # Rule 1: strict unidirectional layer DAG + BoundaryTree match guard.
        allowed = ALLOWED_LAYER_DEPS.get(src_layer)
        if allowed is None:
            findings.append(
                Finding(
                    rule="layer-include",
                    rel_path=rel_path,
                    line=1,
                    symbol=src_layer,
                    snippet=raw_lines[0].strip() if raw_lines else "",
                    guidance=(
                        f"Layer '{src_layer}' is not registered in ALLOWED_LAYER_DEPS. "
                        "Add it to tokenspeed-scheduler/tests/check_cpp_architecture.py "
                        "with its allowed outgoing layer edges."
                    ),
                )
            )
        else:
            for lineno, (raw_line, code_line) in enumerate(
                zip(raw_lines, code_lines), start=1
            ):
                inc_match = INCLUDE_RE.match(code_line)
                if inc_match is None:
                    continue
                include_rel = resolve_quote_include(inc_match.group(1), path, csrc_root)
                if include_rel is None:
                    continue
                snippet = raw_line.strip()
                if (
                    rel_path == "cache/prefix/prefix_matcher.h"
                    and include_rel == "cache/prefix/boundary_tree.h"
                ):
                    findings.append(
                        Finding(
                            rule="layer-include",
                            rel_path=rel_path,
                            line=lineno,
                            symbol=include_rel,
                            snippet=snippet,
                            guidance=(
                                "Prefix matching must never read BoundaryTree "
                                "(see csrc/cache/prefix/boundary_tree.h). "
                                "Query the flat PrefixCacheIndex instead."
                            ),
                        )
                    )
                    continue
                dst_layer = classify_layer(include_rel)
                if dst_layer != src_layer and dst_layer not in allowed:
                    allowed_list = ", ".join(sorted(allowed)) or "(none)"
                    findings.append(
                        Finding(
                            rule="layer-include",
                            rel_path=rel_path,
                            line=lineno,
                            symbol=include_rel,
                            snippet=snippet,
                            guidance=(
                                f"Layer '{src_layer}' may not depend on "
                                f"'{dst_layer}' (allowed: {allowed_list}). "
                                "Move shared pure types/constants down to "
                                "cache/core/ or core/, or invert control via "
                                "an explicit interface."
                            ),
                        )
                    )

        # Rule 2: forbid hand-rolled (a + b - 1) / b outside utils.h.
        if rel_path != "utils.h":
            for ceil_lineno in find_hand_rolled_ceil_div_lines(clean_code):
                findings.append(
                    Finding(
                        rule="hand-rolled-ceil-div",
                        rel_path=rel_path,
                        line=ceil_lineno,
                        symbol="ceil-div",
                        snippet=raw_lines[ceil_lineno - 1].strip(),
                        guidance=(
                            "Do not hand-write `(a + b - 1) / b`, which can overflow "
                            "near INT32_MAX / INT64_MAX. Use `CeilDiv(a, b)` from "
                            "csrc/utils.h."
                        ),
                    )
                )

    return findings


def count_by_key(findings: list[Finding]) -> dict[str, int]:
    counts = Counter(f.baseline_key for f in findings)
    return dict(sorted(counts.items()))


def load_baseline(path: Path) -> dict[str, int]:
    if not path.is_file():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Baseline file {path} must contain a JSON object")
    return {str(k): int(v) for k, v in raw.items()}


def write_baseline(path: Path, counts: dict[str, int]) -> None:
    path.write_text(
        json.dumps(counts, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def evaluate(
    findings: list[Finding], baseline: dict[str, int]
) -> tuple[list[Finding], dict[str, tuple[int, int]]]:
    """Compare findings against a ratchet baseline.

    Returns ``(regressions, shrunk_entries)`` where ``regressions`` lists all
    findings whose baseline key exceeded its allowed count, and
    ``shrunk_entries`` maps keys whose count dropped below baseline to
    ``(actual, allowed)``.
    """
    actual_counts = count_by_key(findings)
    exceeded_keys = {
        key for key, actual in actual_counts.items() if actual > baseline.get(key, 0)
    }
    regressions = [f for f in findings if f.baseline_key in exceeded_keys]
    shrunk: dict[str, tuple[int, int]] = {}
    for key, allowed in sorted(baseline.items()):
        actual = actual_counts.get(key, 0)
        if actual < allowed:
            shrunk[key] = (actual, allowed)
    return regressions, shrunk


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check tokenspeed-scheduler C++ architecture invariants."
    )
    parser.add_argument(
        "--csrc-root",
        type=Path,
        default=DEFAULT_CSRC_ROOT,
        help="Path to tokenspeed-scheduler/csrc directory.",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=DEFAULT_BASELINE_PATH,
        help="Path to JSON ratchet baseline file.",
    )
    parser.add_argument(
        "--update-baseline",
        action="store_true",
        help="Overwrite the baseline file with current findings.",
    )
    args = parser.parse_args(argv)

    findings = scan_csrc(args.csrc_root)
    if args.update_baseline:
        counts = count_by_key(findings)
        write_baseline(args.baseline, counts)
        print(
            f"Updated {args.baseline} with {sum(counts.values())} findings "
            f"across {len(counts)} baseline keys."
        )
        return 0

    baseline = load_baseline(args.baseline)
    regressions, shrunk = evaluate(findings, baseline)

    if regressions:
        actual_counts = count_by_key(regressions)
        print(
            "tokenspeed-scheduler C++ architecture check failed:",
            file=sys.stderr,
        )
        for finding in regressions:
            allowed = baseline.get(finding.baseline_key, 0)
            actual = actual_counts[finding.baseline_key]
            print(
                f"  [{finding.rule}] {finding.rel_path}:{finding.line} "
                f"(count {actual} > baseline {allowed})\n"
                f"    code: {finding.snippet}\n"
                f"    fix:  {finding.guidance}",
                file=sys.stderr,
            )
        return 1

    if shrunk:
        script_rel = Path(__file__).resolve().relative_to(SCHEDULER_ROOT.parent)
        print(
            f"Note: {len(shrunk)} architecture baseline entries improved. "
            f"Run `python3 {script_rel} --update-baseline` to tighten the ratchet.",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
