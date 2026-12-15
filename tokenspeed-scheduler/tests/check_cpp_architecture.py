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

"""Deterministic C++ architecture and anti-pattern checks for tokenspeed-scheduler.

Checks enforced on ``tokenspeed-scheduler/csrc``:
1. ``layer-include``: enforces a strict unidirectional layer DAG across
   ``csrc/`` (resolving both root-relative and file-relative quote includes)
   and keeps ``prefix_matcher.h`` independent of ``boundary_tree.h``.
   ``scheduler/operations/`` holds split-out ``Scheduler`` method definitions
   and belongs to the ``scheduler`` layer, while ``scheduler/outside_events/``
   stays a strictly lower data-only layer.
2. ``hand-rolled-ceil-div``: rejects ``(a + b - 1) / b`` outside ``utils.h``
   in favor of overflow-safe ``CeilDiv``.
3. ``pointer-unordered-iteration``: rejects range-for iteration over
   pointer-keyed ``unordered_map`` / ``unordered_set`` containers (including
   nested containers and ``using`` aliases) unless justified with an
   ``ORDER_INDEPENDENT:`` comment (protects mirrored-rank determinism).
4. ``request-mutable-escape``: ratchets mutable ``GetIf<...>`` and
   ``AdmissionResourcesPtr()`` calls outside ``request.h`` and ``fsm/`` while
   allowing read-only ``const`` bindings and ``const Request`` receivers.

Scope and limitations:
- This script is a fast, stdlib-only lexical/bracket scanner rather than a
  full Clang AST pass. Complex preprocessor macros, cross-file type aliases,
  or indirect pointer aliasing can escape heuristic detection.
- The ratchet baseline tracks counts per ``(rule, file, symbol)`` key: fixing
  one violation and adding a new one with the same key in the same file keeps
  the count unchanged, so reviewers should still inspect diffs alongside
  ``--update-baseline`` changes.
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
CEIL_DIV_MINUS_ONE_RE = re.compile(
    r"(?<!-)-\s*(?:\(\s*1(?:[uUlL]*)\s*\)|1(?:[uUlL]*))\s*$"
)
UNORDERED_START_RE = re.compile(r"\b(?:std::(?:pmr::)?)?unordered_(?:map|set)\s*<")
USING_ALIAS_RE = re.compile(r"\busing\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*$")
IDENT_DECL_RE = re.compile(
    r"^(?:\s*(?:const|volatile|mutable|constexpr|&{1,2}|\*|\[\s*\]))*\s*"
    r"([A-Za-z_][A-Za-z0-9_]*)\b"
)
FOR_START_RE = re.compile(r"\bfor\s*\(")
RANGE_VIEW_CALL_RE = re.compile(
    r"^(?:std::as_const|as_const|(?:std::)?(?:ranges::)?views::(?:keys|values))\s*\((.*)\)$",
    re.DOTALL,
)
MEMBER_PREFIX_RE = re.compile(
    r"^(?:this\s*->|(?:[A-Za-z_][A-Za-z0-9_]*\s*(?:\.|->)\s*)+)"
)
SIMPLE_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
SUBSCRIPT_GROUP_RE = re.compile(
    r"^([A-Za-z_][A-Za-z0-9_]*)((?:\s*(?:\[[^\]]*\]|\.at\s*\([^)]*\)))+)$"
)
CLASS_OR_STRUCT_HEADER_RE = re.compile(r"\b(?:class|struct)\b")
REQUEST_ESCAPE_CALL_RE = re.compile(r"\b(AdmissionResourcesPtr\s*\(|GetIf\s*<)")
RECEIVER_IDENT_RE = re.compile(r"(?:^|[^.\w>])([A-Za-z_][A-Za-z0-9_]*)\s*(?:->|\.)\s*$")
CONST_REQUEST_DECL_RE = re.compile(
    r"(?:\bconst\s+(?:tokenspeed::)?Request\s*[*&]|"
    r"\b(?:tokenspeed::)?Request\s+const\s*[*&])\s*"
    r"(?:const\s+)?([A-Za-z_][A-Za-z0-9_]*)\b"
)
EXPLICIT_CONST_SCALAR_DECL_RE = re.compile(
    r"^\s*(?:constexpr\s+)?const\s+"
    r"(?:bool|char|signed|unsigned|short|int|long|float|double|"
    r"(?:std::)?(?:u?int(?:8|16|32|64)_t|size_t|ptrdiff_t))\b"
)

CPP_KEYWORDS = frozenset(
    {
        "alignas",
        "alignof",
        "auto",
        "bool",
        "break",
        "case",
        "catch",
        "char",
        "class",
        "const",
        "constexpr",
        "continue",
        "decltype",
        "default",
        "delete",
        "do",
        "double",
        "else",
        "enum",
        "explicit",
        "extern",
        "false",
        "float",
        "for",
        "friend",
        "goto",
        "if",
        "inline",
        "int",
        "long",
        "mutable",
        "namespace",
        "new",
        "noexcept",
        "nullptr",
        "operator",
        "private",
        "protected",
        "public",
        "return",
        "short",
        "signed",
        "sizeof",
        "static",
        "struct",
        "switch",
        "template",
        "this",
        "throw",
        "true",
        "try",
        "typedef",
        "typename",
        "union",
        "unsigned",
        "using",
        "virtual",
        "void",
        "volatile",
        "while",
    }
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


def _line_number_at(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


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


def find_hand_rolled_ceil_div_lines(clean_code: str) -> list[int]:
    """Return 1-based line numbers of hand-rolled ``(a + b - 1) / b`` expressions.

    Uses a balanced-parenthesis scan over comment- and literal-stripped code so
    nested casts/calls (``(static_cast<std::int64_t>(n) + g - 1) / g``),
    redundant outer parentheses (``((a + b - 1)) / b``), parenthesized ones
    (``(a + b - (1)) / b``), and multi-line expressions are detected in O(N).
    """
    matched_lines: list[int] = []
    # Each entry: [open_index, open_line, has_top_level_plus, is_single_expr]
    stack: list[list[int | bool]] = []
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
            stack.append([i, line, False, True])
        elif ch in {",", ";"} and stack:
            stack[-1][3] = False
        elif ch == "+" and stack:
            prev_ch = clean_code[i - 1] if i > 0 else ""
            next_ch = clean_code[i + 1] if i + 1 < n else ""
            if prev_ch != "+" and next_ch not in {"+", "="}:
                stack[-1][2] = True
        elif ch == ")" and stack:
            open_idx, open_line, has_plus, is_single_expr = stack.pop()
            if has_plus and is_single_expr:
                inner = clean_code[int(open_idx) + 1 : i]
                if CEIL_DIV_MINUS_ONE_RE.search(inner):
                    j = i + 1
                    outer_idx = len(stack) - 1
                    prev_open = int(open_idx)
                    # Unwrap redundant outer parentheses like ((a + b - 1)) / b.
                    while True:
                        while j < n and clean_code[j].isspace():
                            j += 1
                        if (
                            j < n
                            and clean_code[j] == ")"
                            and outer_idx >= 0
                            and clean_code[
                                int(stack[outer_idx][0]) + 1 : prev_open
                            ].strip()
                            == ""
                        ):
                            prev_open = int(stack[outer_idx][0])
                            outer_idx -= 1
                            j += 1
                            continue
                        break
                    if j < n and clean_code[j] == "/":
                        matched_lines.append(int(open_line))
        i += 1

    return matched_lines


def _scan_template_args(text: str, open_angle: int) -> tuple[str, int] | None:
    """Return ``(first_template_arg, close_angle_index)`` for ``<...>``."""
    angle_depth = 0
    paren_depth = 0
    bracket_depth = 0
    first_arg_end: int | None = None
    i = open_angle
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "(":
            paren_depth += 1
        elif ch == ")":
            paren_depth = max(0, paren_depth - 1)
        elif ch == "[":
            bracket_depth += 1
        elif ch == "]":
            bracket_depth = max(0, bracket_depth - 1)
        elif ch == "<":
            if paren_depth == 0 and bracket_depth == 0:
                angle_depth += 1
        elif ch == ">":
            if paren_depth == 0 and bracket_depth == 0:
                angle_depth -= 1
                if angle_depth == 0:
                    end_first = first_arg_end if first_arg_end is not None else i
                    return text[open_angle + 1 : end_first], i
        elif (
            ch == ","
            and angle_depth == 1
            and paren_depth == 0
            and bracket_depth == 0
            and first_arg_end is None
        ):
            first_arg_end = i
        elif ch in {";", "{", "}"}:
            return None
        i += 1
    return None


def _enclosing_template_depth(text: str, pos: int) -> int:
    """Count unmatched ``<`` opening brackets before ``pos`` in the same decl."""
    depth = 0
    paren_depth = 0
    bracket_depth = 0
    i = pos - 1
    while i >= 0:
        ch = text[i]
        if ch in {";", "{", "}", "="}:
            break
        if ch == ")":
            paren_depth += 1
        elif ch == "(":
            if paren_depth == 0:
                break
            paren_depth -= 1
        elif ch == "]":
            bracket_depth += 1
        elif ch == "[":
            if bracket_depth == 0:
                break
            bracket_depth -= 1
        elif paren_depth == 0 and bracket_depth == 0:
            if ch == ">":
                if i > 0 and text[i - 1] == "-":
                    i -= 2
                    continue
                depth -= 1
            elif ch == "<":
                depth += 1
        i -= 1
    return max(0, depth)


def _advance_past_enclosing_angles(text: str, pos: int, depth: int) -> int | None:
    """Advance from ``pos`` past ``depth`` unmatched ``>`` template closings."""
    remaining = depth
    paren_depth = 0
    bracket_depth = 0
    i = pos
    n = len(text)
    while i < n and remaining > 0:
        ch = text[i]
        if ch == "(":
            paren_depth += 1
        elif ch == ")":
            paren_depth = max(0, paren_depth - 1)
        elif ch == "[":
            bracket_depth += 1
        elif ch == "]":
            bracket_depth = max(0, bracket_depth - 1)
        elif paren_depth == 0 and bracket_depth == 0:
            if ch == "<":
                remaining += 1
            elif ch == ">":
                remaining -= 1
                if remaining == 0:
                    return i
        elif ch in {";", "{", "}"}:
            return None
        i += 1
    return None


def _decl_prefix_before(text: str, pos: int) -> str:
    i = pos - 1
    while i >= 0 and text[i] not in {";", "{", "}", "\n"}:
        i -= 1
    return text[i + 1 : pos]


def _extract_declared_name(text: str, after_type_pos: int) -> str | None:
    match = IDENT_DECL_RE.match(text[after_type_pos:])
    if match is None:
        return None
    name = match.group(1)
    if name in CPP_KEYWORDS:
        return None
    return name


def _build_brace_tree(
    clean_code: str,
) -> tuple[list[int], dict[int, bool], dict[int, int]]:
    """Precompute open-brace parents, class/struct flags, and matching close braces."""
    parent: dict[int, int] = {}
    is_class_scope: dict[int, bool] = {}
    close_of: dict[int, int] = {}
    stack: list[int] = []
    seg_start = 0
    for i, ch in enumerate(clean_code):
        if ch == "{":
            raw_before = clean_code[seg_start:i]
            split_idx = max(raw_before.rfind(";"), raw_before.rfind("}"))
            header = raw_before[split_idx + 1 :] if split_idx >= 0 else raw_before
            parent[i] = stack[-1] if stack else -1
            is_class_scope[i] = CLASS_OR_STRUCT_HEADER_RE.search(header) is not None
            stack.append(i)
            seg_start = i + 1
        elif ch == "}":
            if stack:
                open_pos = stack.pop()
                close_of[open_pos] = i
            seg_start = i + 1
    open_braces_sorted = sorted(parent.keys())
    return open_braces_sorted, is_class_scope, close_of


def _scope_path_at(
    pos: int, open_braces_sorted: list[int], close_of: dict[int, int]
) -> tuple[int, ...]:
    """Return tuple of enclosing ``{`` positions active at ``pos``."""
    active: list[int] = []
    for ob in open_braces_sorted:
        if ob >= pos:
            break
        cb = close_of.get(ob)
        if cb is None or pos < cb:
            active.append(ob)
    return tuple(active)


def _decl_in_scope(
    decl_pos: int,
    decl_path: tuple[int, ...],
    use_pos: int,
    use_path: tuple[int, ...],
    is_class_scope: dict[int, bool],
) -> bool:
    """Return True if a declaration at ``decl_pos`` is lexically visible at ``use_pos``."""
    if len(decl_path) > len(use_path) or use_path[: len(decl_path)] != decl_path:
        return False
    if decl_pos < use_pos:
        return True
    # C++ class/struct members declared after inline methods are still visible
    # throughout the enclosing class body.
    return bool(decl_path) and is_class_scope.get(decl_path[-1], False)


@dataclass(frozen=True)
class _PtrContainerDecl:
    name: str
    nesting_depth: int
    pos: int
    scope_path: tuple[int, ...]


def extract_pointer_unordered_decls(
    clean_code: str,
    open_braces_sorted: list[int],
    close_of: dict[int, int],
) -> list[_PtrContainerDecl]:
    """Return scoped declarations for pointer-keyed unordered containers.

    ``nesting_depth`` counts how many outer template layers wrap the
    pointer-keyed ``unordered_{map,set}`` (0 for ``unordered_set<Node*>``,
    1 for ``array<unordered_set<Node*>, N>``, 2 for
    ``array<array<unordered_set<Node*>, M>, N>``).
    """
    decls: list[_PtrContainerDecl] = []
    # alias name -> nesting_depth
    aliases: dict[str, int] = {}

    for match in UNORDERED_START_RE.finditer(clean_code):
        open_angle = match.end() - 1
        scanned = _scan_template_args(clean_code, open_angle)
        if scanned is None:
            continue
        first_arg, close_angle = scanned
        # Only pointer-keyed containers have heap-address-dependent hash order.
        if "*" not in first_arg:
            continue

        outer_depth = _enclosing_template_depth(clean_code, match.start())
        if outer_depth > 0:
            outer_close = _advance_past_enclosing_angles(
                clean_code, close_angle + 1, outer_depth
            )
            if outer_close is None:
                continue
            prefix = _decl_prefix_before(clean_code, match.start())
            using_match = re.search(r"\busing\s+([A-Za-z_][A-Za-z0-9_]*)\s*=", prefix)
            if using_match is not None:
                aliases[using_match.group(1)] = outer_depth
            else:
                name = _extract_declared_name(clean_code, outer_close + 1)
                if name is not None:
                    decls.append(
                        _PtrContainerDecl(
                            name=name,
                            nesting_depth=outer_depth,
                            pos=match.start(),
                            scope_path=_scope_path_at(
                                match.start(), open_braces_sorted, close_of
                            ),
                        )
                    )
        else:
            prefix = _decl_prefix_before(clean_code, match.start())
            using_match = USING_ALIAS_RE.search(prefix)
            if using_match is not None:
                aliases[using_match.group(1)] = 0
            else:
                name = _extract_declared_name(clean_code, close_angle + 1)
                if name is not None:
                    decls.append(
                        _PtrContainerDecl(
                            name=name,
                            nesting_depth=0,
                            pos=match.start(),
                            scope_path=_scope_path_at(
                                match.start(), open_braces_sorted, close_of
                            ),
                        )
                    )

    for alias, depth in sorted(aliases.items()):
        alias_decl_re = re.compile(
            rf"(?<!using\s)\b(?:const\s+)?{re.escape(alias)}"
            r"(?:\s*(?:const|volatile|&{1,2}|\*))*\s+([A-Za-z_][A-Za-z0-9_]*)\b"
        )
        for m in alias_decl_re.finditer(clean_code):
            before = _decl_prefix_before(clean_code, m.start())
            if re.search(rf"\busing\s+{re.escape(alias)}\s*$", before):
                continue
            name = m.group(1)
            if name not in CPP_KEYWORDS:
                decls.append(
                    _PtrContainerDecl(
                        name=name,
                        nesting_depth=depth,
                        pos=m.start(),
                        scope_path=_scope_path_at(
                            m.start(), open_braces_sorted, close_of
                        ),
                    )
                )

    return decls


def _split_top_level(expr: str, sep: str) -> list[str]:
    parts: list[str] = []
    depth_paren = 0
    depth_bracket = 0
    depth_angle = 0
    start = 0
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
        elif ch == "<":
            depth_angle += 1
        elif ch == ">":
            if i > 0 and expr[i - 1] == "-":
                i += 1
                continue
            depth_angle = max(0, depth_angle - 1)
        elif ch == sep and depth_paren == 0 and depth_bracket == 0 and depth_angle == 0:
            if sep == "|" and (
                (i + 1 < n and expr[i + 1] == "|") or (i > 0 and expr[i - 1] == "|")
            ):
                i += 1
                continue
            parts.append(expr[start:i])
            start = i + 1
        i += 1
    parts.append(expr[start:])
    return parts


def _unwrap_range_expr(expr: str) -> str:
    """Strip view/const wrappers, pipes, outer parens, and pointer derefs."""
    cur = expr.strip()
    while True:
        prev = cur
        # C++20 range adaptor pipe: `map | std::views::keys`.
        pipe_parts = _split_top_level(cur, "|")
        if len(pipe_parts) > 1:
            cur = pipe_parts[0].strip()
        # Outer parentheses.
        if cur.startswith("(") and cur.endswith(")"):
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
            if wraps_whole:
                cur = cur[1:-1].strip()
        # Functional view/const wrappers: std::views::keys(map), std::as_const(map).
        view_match = RANGE_VIEW_CALL_RE.match(cur)
        if view_match is not None:
            cur = view_match.group(1).strip()
        # Leading pointer dereference: *map.
        if cur.startswith("*"):
            cur = cur[1:].strip()
        if cur == prev:
            break
    # Strip member prefixes: this->map, state.map, ptr->map.
    cur = MEMBER_PREFIX_RE.sub("", cur).strip()
    return cur


def _extract_range_for_parts(for_header: str) -> tuple[str, str] | None:
    """Return ``(loop_var_decl, range_expr)`` for a C++ range-based ``for`` header."""
    # Ignore any C++20 init-statement before the last top-level semicolon.
    semi_parts = _split_top_level(for_header, ";")
    if len(semi_parts) >= 3:
        # Classic 3-clause for (init; cond; step).
        return None
    clause = semi_parts[-1]
    depth_paren = 0
    depth_bracket = 0
    depth_angle = 0
    colon_pos: int | None = None
    i = 0
    n = len(clause)
    while i < n:
        ch = clause[i]
        if ch == "(":
            depth_paren += 1
        elif ch == ")":
            depth_paren = max(0, depth_paren - 1)
        elif ch == "[":
            depth_bracket += 1
        elif ch == "]":
            depth_bracket = max(0, depth_bracket - 1)
        elif ch == "<":
            depth_angle += 1
        elif ch == ">":
            if i > 0 and clause[i - 1] == "-":
                i += 1
                continue
            depth_angle = max(0, depth_angle - 1)
        elif ch == ":" and depth_paren == 0 and depth_bracket == 0 and depth_angle == 0:
            if (i + 1 < n and clause[i + 1] == ":") or (i > 0 and clause[i - 1] == ":"):
                i += 1
                continue
            colon_pos = i
            break
        i += 1
    if colon_pos is None:
        return None
    return clause[:colon_pos].strip(), clause[colon_pos + 1 :].strip()


def _count_subscripts(subscript_tail: str) -> int:
    """Count top-level ``[...]`` or ``.at(...)`` indexing operations."""
    count = 0
    i = 0
    n = len(subscript_tail)
    while i < n:
        ch = subscript_tail[i]
        if ch.isspace():
            i += 1
            continue
        if ch == "[":
            depth = 0
            while i < n:
                if subscript_tail[i] == "[":
                    depth += 1
                elif subscript_tail[i] == "]":
                    depth -= 1
                    if depth == 0:
                        count += 1
                        i += 1
                        break
                i += 1
            continue
        if subscript_tail.startswith(".at", i):
            open_p = subscript_tail.find("(", i + 3)
            if open_p < 0:
                break
            depth = 0
            i = open_p
            while i < n:
                if subscript_tail[i] == "(":
                    depth += 1
                elif subscript_tail[i] == ")":
                    depth -= 1
                    if depth == 0:
                        count += 1
                        i += 1
                        break
                i += 1
            continue
        break
    return count


def _resolve_target_var(
    target: str,
    use_pos: int,
    use_path: tuple[int, ...],
    decls: list[_PtrContainerDecl],
    is_class_scope: dict[int, bool],
) -> tuple[str, int] | None:
    """Return ``(var_name, effective_depth)`` if ``target`` refers to a tracked container."""
    var_name: str | None = None
    subscripts = 0
    if SIMPLE_IDENT_RE.match(target):
        var_name = target
    else:
        sub_match = SUBSCRIPT_GROUP_RE.match(target)
        if sub_match is not None:
            var_name = sub_match.group(1)
            subscripts = _count_subscripts(sub_match.group(2))
    if var_name is None:
        return None

    best: _PtrContainerDecl | None = None
    for decl in decls:
        if decl.name != var_name:
            continue
        if not _decl_in_scope(
            decl.pos, decl.scope_path, use_pos, use_path, is_class_scope
        ):
            continue
        if best is None or len(decl.scope_path) >= len(best.scope_path):
            best = decl
    if best is None:
        return None
    effective_depth = best.nesting_depth - subscripts
    if effective_depth < 0:
        return None
    return var_name, effective_depth


def find_pointer_unordered_iterations(
    clean_code: str,
    raw_lines: list[str],
    decls: list[_PtrContainerDecl],
    open_braces_sorted: list[int],
    is_class_scope: dict[int, bool],
    close_of: dict[int, int],
) -> list[tuple[int, str]]:
    """Return ``(line, var_name)`` for unannotated pointer-unordered range-fors."""
    if not decls:
        return []
    active_decls = list(decls)
    hits: list[tuple[int, str]] = []
    n = len(clean_code)
    for match in FOR_START_RE.finditer(clean_code):
        open_paren = match.end() - 1
        depth = 0
        close_paren: int | None = None
        i = open_paren
        while i < n:
            ch = clean_code[i]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    close_paren = i
                    break
            i += 1
        if close_paren is None:
            continue
        parts = _extract_range_for_parts(clean_code[open_paren + 1 : close_paren])
        if parts is None:
            continue
        loop_decl, range_expr = parts
        if not range_expr:
            continue
        target = _unwrap_range_expr(range_expr)
        for_path = _scope_path_at(match.start(), open_braces_sorted, close_of)
        resolved = _resolve_target_var(
            target, match.start(), for_path, active_decls, is_class_scope
        )
        if resolved is None:
            continue
        matched_var, effective_depth = resolved
        if effective_depth > 0:
            # Iterating an outer container (e.g. `for (auto& level : levels)`
            # where `levels` has depth 1, or `for (auto& row : aged_)` where
            # `aged_` has depth 2) binds the loop variable at depth - 1 inside
            # the loop's body.
            elem_match = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*$", loop_decl)
            if elem_match is not None and elem_match.group(1) not in CPP_KEYWORDS:
                j = close_paren + 1
                while j < n and clean_code[j].isspace():
                    j += 1
                if j < n and clean_code[j] == "{":
                    body_path = (*for_path, j)
                    active_decls.append(
                        _PtrContainerDecl(
                            name=elem_match.group(1),
                            nesting_depth=effective_depth - 1,
                            pos=match.start(),
                            scope_path=body_path,
                        )
                    )
            continue

        lineno = _line_number_at(clean_code, match.start())
        raw_line = raw_lines[lineno - 1]
        prev_raw = raw_lines[lineno - 2] if lineno >= 2 else ""
        if (
            "ORDER_INDEPENDENT:" not in raw_line
            and "ORDER_INDEPENDENT:" not in prev_raw
        ):
            hits.append((lineno, matched_var))
    return hits


def _enclosing_scope_texts(clean_code: str, pos: int) -> list[str]:
    """Return text chunks lexically in scope at ``pos``, innermost last.

    Closed sibling ``{ ... }`` bodies (and their preceding ``(...)`` headers)
    are excluded so declarations from earlier functions or sibling blocks never
    bleed into ``pos``.
    """
    # Stack frames: [header_text, own_body_fragments]
    stack: list[tuple[str, list[str]]] = [("", [])]
    seg_start = 0
    i = 0
    while i < pos:
        ch = clean_code[i]
        if ch == "{":
            raw_before = clean_code[seg_start:i]
            # Split raw_before into statements belonging to the parent scope and
            # the header of this new block (after the last `;` or `}` in it).
            split_idx = max(raw_before.rfind(";"), raw_before.rfind("}"))
            if split_idx >= 0:
                stack[-1][1].append(raw_before[: split_idx + 1])
                header = raw_before[split_idx + 1 :]
            else:
                header = raw_before
            stack.append((header, []))
            seg_start = i + 1
        elif ch == "}":
            if len(stack) > 1:
                stack.pop()
            seg_start = i + 1
        i += 1
    stack[-1][1].append(clean_code[seg_start:pos])

    chunks: list[str] = []
    for header, body_parts in stack:
        if header.strip():
            chunks.append(header)
        body = "".join(body_parts)
        if body.strip():
            chunks.append(body)
    return chunks


def _is_const_request_receiver(clean_code: str, call_pos: int) -> bool:
    """Return True if the call's receiver is lexically a ``const Request*`` or ``const Request&``."""
    prefix = clean_code[:call_pos]
    recv_match = RECEIVER_IDENT_RE.search(prefix)
    if recv_match is None:
        return False
    receiver = recv_match.group(1)
    # Match any declaration of `receiver` (including `auto& receiver`,
    # `const auto& receiver`, `Request* receiver`, `const Request* receiver`)
    # so inner shadowing bindings override outer `const Request*` declarations.
    any_decl_re = re.compile(
        rf"(?:^|[;,(]\s*)" rf"([^;,(]*?)\b{re.escape(receiver)}\b\s*(?:[=;,):{{])"
    )
    const_state: bool | None = None
    for chunk in _enclosing_scope_texts(clean_code, call_pos):
        for m in any_decl_re.finditer(chunk):
            decl_head = m.group(1).strip()
            if not decl_head or decl_head.startswith(("return", "if", "while")):
                continue
            full_decl = f"{decl_head} {receiver}"
            if CONST_REQUEST_DECL_RE.search(full_decl):
                const_state = True
            elif re.search(r"\b(?:auto|Request|unique_ptr|shared_ptr)\b", decl_head):
                const_state = False
    return const_state is True


def _extract_statement_prefix(clean_code: str, call_pos: int) -> str:
    """Return the multi-line statement prefix before ``call_pos``."""
    paren_depth = 0
    bracket_depth = 0
    i = call_pos - 1
    while i >= 0:
        ch = clean_code[i]
        if ch == ")":
            paren_depth += 1
        elif ch == "(":
            if paren_depth == 0:
                return clean_code[i + 1 : call_pos]
            paren_depth -= 1
        elif ch == "]":
            bracket_depth += 1
        elif ch == "[":
            if bracket_depth == 0:
                return clean_code[i + 1 : call_pos]
            bracket_depth -= 1
        elif paren_depth == 0 and bracket_depth == 0 and ch in {";", "{", "}"}:
            return clean_code[i + 1 : call_pos]
        i -= 1
    return clean_code[:call_pos]


def _find_top_level_assignment_lhs(stmt_prefix: str) -> str | None:
    """Return LHS text before a top-level ``=`` in ``stmt_prefix``, or None."""
    paren_depth = 0
    bracket_depth = 0
    angle_depth = 0
    n = len(stmt_prefix)
    for i, ch in enumerate(stmt_prefix):
        if ch == "(":
            paren_depth += 1
        elif ch == ")":
            paren_depth = max(0, paren_depth - 1)
        elif ch == "[":
            bracket_depth += 1
        elif ch == "]":
            bracket_depth = max(0, bracket_depth - 1)
        elif ch == "<":
            angle_depth += 1
        elif ch == ">":
            if i > 0 and stmt_prefix[i - 1] == "-":
                continue
            angle_depth = max(0, angle_depth - 1)
        elif ch == "=" and paren_depth == 0 and bracket_depth == 0 and angle_depth == 0:
            prev_ch = stmt_prefix[i - 1] if i > 0 else ""
            next_ch = stmt_prefix[i + 1] if i + 1 < n else ""
            if prev_ch not in {"=", "!", "<", ">"} and next_ch != "=":
                return stmt_prefix[:i].strip()
    return None


def _is_const_pointee_or_ref_lhs(lhs: str) -> bool:
    """Return True for ``const T*``, ``T const*``, ``const T&``, ``T const&``.

    Rejects ``const auto p`` (which deduces ``T* const``, still mutable!).
    """
    ptr_or_ref = max(lhs.rfind("*"), lhs.rfind("&"))
    if ptr_or_ref < 0:
        return False
    before_sigil = lhs[:ptr_or_ref]
    return re.search(r"\bconst\b", before_sigil) is not None


def _call_ends_with_member_deref(
    clean_code: str, call_pos: int, is_get_if: bool
) -> bool:
    """Return True if ``GetIf<...>()`` or ``AdmissionResourcesPtr()`` is followed by ``->``."""
    i = call_pos
    n = len(clean_code)
    if is_get_if:
        open_angle = clean_code.find("<", i)
        if open_angle < 0:
            return False
        scanned = _scan_template_args(clean_code, open_angle)
        if scanned is None:
            return False
        i = scanned[1] + 1
    open_paren = clean_code.find("(", i)
    if open_paren < 0:
        return False
    depth = 0
    close_paren: int | None = None
    while open_paren < n:
        ch = clean_code[open_paren]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                close_paren = open_paren
                break
        open_paren += 1
    if close_paren is None:
        return False
    j = close_paren + 1
    while j < n and clean_code[j].isspace():
        j += 1
    return clean_code[j : j + 2] == "->"


def find_request_mutable_escapes(clean_code: str) -> list[tuple[int, str]]:
    """Return ``(line, symbol)`` for mutable ``GetIf`` / ``AdmissionResourcesPtr`` calls."""
    hits: list[tuple[int, str]] = []
    for match in REQUEST_ESCAPE_CALL_RE.finditer(clean_code):
        call_pos = match.start()
        is_get_if = match.group(1).startswith("GetIf")
        symbol = "GetIf-non-const" if is_get_if else "AdmissionResourcesPtr"

        if _is_const_request_receiver(clean_code, call_pos):
            continue

        stmt_prefix = _extract_statement_prefix(clean_code, call_pos)
        lhs = _find_top_level_assignment_lhs(stmt_prefix)
        if lhs is not None:
            if _is_const_pointee_or_ref_lhs(lhs):
                continue
            if _call_ends_with_member_deref(
                clean_code, call_pos, is_get_if
            ) and EXPLICIT_CONST_SCALAR_DECL_RE.match(lhs):
                continue

        hits.append((_line_number_at(clean_code, call_pos), symbol))
    return hits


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
        code_text = "\n".join(code_lines)
        clean_code = blank_string_and_char_literals(code_text)

        # Rule 1: strict unidirectional layer DAG + BoundaryTree match guard.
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
            allowed = ALLOWED_LAYER_DEPS.get(src_layer)
            if (
                dst_layer != src_layer
                and allowed is not None
                and dst_layer not in allowed
            ):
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

        # Rule 3: guard range-for over pointer-keyed unordered containers.
        open_braces_sorted, is_class_scope, close_of = _build_brace_tree(clean_code)
        ptr_decls = extract_pointer_unordered_decls(
            clean_code, open_braces_sorted, close_of
        )
        for iter_lineno, var in find_pointer_unordered_iterations(
            clean_code,
            raw_lines,
            ptr_decls,
            open_braces_sorted,
            is_class_scope,
            close_of,
        ):
            findings.append(
                Finding(
                    rule="pointer-unordered-iteration",
                    rel_path=rel_path,
                    line=iter_lineno,
                    symbol=var,
                    snippet=raw_lines[iter_lineno - 1].strip(),
                    guidance=(
                        f"Iterating over pointer-keyed unordered "
                        f"container '{var}' depends on heap address order "
                        "and can diverge across mirrored ranks. Iterate an "
                        "insertion-ordered container or document why order "
                        "cannot affect outcomes with "
                        "`// ORDER_INDEPENDENT: <reason>`."
                    ),
                )
            )

        # Rule 4: ratchet mutable Request backdoors outside request.h and fsm/.
        if rel_path != "scheduler/request.h" and not rel_path.startswith("fsm/"):
            for escape_lineno, symbol in find_request_mutable_escapes(clean_code):
                guidance = (
                    "Avoid mutating Request resources through "
                    "`AdmissionResourcesPtr()` outside csrc/fsm/. Bind to "
                    "`const auto*` for read-only inspection, or express "
                    "state transitions as explicit FSM events via "
                    "`request.Apply(...)`."
                    if symbol == "AdmissionResourcesPtr"
                    else (
                        "Avoid non-const `GetIf<State>()` outside csrc/fsm/. "
                        "Bind to `const auto*` / `const auto&` (or call on a "
                        "`const Request*`) for read-only inspection, or route "
                        "mutations through an explicit FSM event via "
                        "`request.Apply(...)`."
                    )
                )
                findings.append(
                    Finding(
                        rule="request-mutable-escape",
                        rel_path=rel_path,
                        line=escape_lineno,
                        symbol=symbol,
                        snippet=raw_lines[escape_lineno - 1].strip(),
                        guidance=guidance,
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
        print(
            f"Note: {len(shrunk)} architecture baseline entries improved. "
            f"Run `python3 {Path(__file__).relative_to(SCHEDULER_ROOT.parent)} "
            "--update-baseline` to tighten the ratchet.",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
