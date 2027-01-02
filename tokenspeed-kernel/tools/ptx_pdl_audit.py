#!/usr/bin/env python3
"""Advisory control-flow audit for an explicit, caller-selected PTX ordering contract.

This helper uses only the Python standard library. It parses a selected PTX
function body, builds basic blocks and a CFG for supported control flow, and
checks an explicit ordering contract (for example the opt-in PDL
wait-before-release contract from PR #5088, or the tcgen05.alloc-after-
griddepcontrol.wait contract proposed in RFC #5117).

Wait-before-dependent-release is NOT a universal PDL correctness requirement;
it applies only to kernels whose caller contract requires every CTA to wait
before releasing dependents.

This tool is advisory only. It is not a PTX validator, does not inspect SASS,
does not model memory consistency or warp-level semantics, and does not prove
kernel correctness.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import deque
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Iterable


class AuditStatus(str, Enum):
    """Distinct advisory verdicts emitted by the audit."""

    NO_FINDING = "NO_FINDING"
    WARNING = "WARNING"
    INCONCLUSIVE = "INCONCLUSIVE"


@dataclass(frozen=True)
class OrderingContract:
    """Explicit caller-selected ordering contract."""

    name: str
    wait_opcode: str
    release_opcode: str
    summary: str
    notes: str


CONTRACTS: dict[str, OrderingContract] = {
    "pdl-wait-before-release": OrderingContract(
        name="pdl-wait-before-release",
        wait_opcode="griddepcontrol.wait",
        release_opcode="griddepcontrol.launch_dependents",
        summary=(
            "Every reachable griddepcontrol.launch_dependents must be preceded "
            "by an unpredicated griddepcontrol.wait on every path."
        ),
        notes=(
            "Opt-in kernel-specific contract (e.g. RMHA FlashAttentionDecodeSm100Bias, "
            "PR #5088). This is NOT a universal PDL correctness requirement; kernels "
            "whose dependent launch does not read upstream data before waiting may "
            "legitimately launch dependents before griddepcontrol.wait."
        ),
    ),
    "tcgen05-alloc-after-gdc-wait": OrderingContract(
        name="tcgen05-alloc-after-gdc-wait",
        wait_opcode="griddepcontrol.wait",
        release_opcode="tcgen05.alloc",
        summary=(
            "Every reachable tcgen05.alloc (including qualified variants such as "
            "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32) must be "
            "preceded by an unpredicated griddepcontrol.wait on every path."
        ),
        notes=(
            "Explicit tcgen05-ordering contract proposed in RFC #5117 to flag "
            "TMEM allocation before griddepcontrol.wait (avoiding overlapping "
            "launches holding TMEM columns, as seen in kda/fused_verify_window.py). "
            "This is an advisory overlap/stall check, not a PTX ISA legality proof."
        ),
    ),
}


@dataclass(frozen=True)
class Instruction:
    line: int
    text: str
    opcode: str
    predicated: bool
    operands: str
    predicate_name: str | None = None
    predicate_negated: bool = False


@dataclass(frozen=True)
class CfgEdge:
    target: int
    kind: str  # "taken", "fallthrough", "next"
    pred_constraint: tuple[str, bool] | None = None


@dataclass(frozen=True)
class UnsupportedControlFlow:
    block_index: int
    instruction: Instruction
    reason: str
    witness_path: tuple[WitnessStep, ...] = ()


@dataclass(frozen=True)
class BasicBlock:
    index: int
    instructions: tuple[Instruction, ...]
    edges: tuple[CfgEdge, ...]
    unsupported_cf: tuple[UnsupportedControlFlow, ...] = ()

    @property
    def successors(self) -> tuple[int, ...]:
        """Unique outgoing basic-block indices in stable order."""
        return tuple(dict.fromkeys(edge.target for edge in self.edges))


@dataclass(frozen=True)
class WitnessStep:
    block_index: int
    line: int
    text: str
    edge: str


@dataclass(frozen=True)
class AuditFinding:
    status: AuditStatus
    instruction: Instruction
    witness_path: tuple[WitnessStep, ...]
    reason: str


@dataclass(frozen=True)
class AuditResult:
    status: AuditStatus
    contract_name: str | None
    wait_opcode: str
    release_opcode: str
    blocks: tuple[BasicBlock, ...]
    findings: tuple[AuditFinding, ...]
    reachable_unsupported_cf: tuple[UnsupportedControlFlow, ...]
    unreachable_unsupported_cf: tuple[UnsupportedControlFlow, ...]
    notes: tuple[str, ...] = ()

    @property
    def violations(self) -> tuple[Instruction, ...]:
        """Instructions with confirmed WARNING status, ordered by source line."""
        return tuple(
            finding.instruction
            for finding in self.findings
            if finding.status is AuditStatus.WARNING
        )

    @property
    def warnings(self) -> tuple[AuditFinding, ...]:
        return tuple(
            finding
            for finding in self.findings
            if finding.status is AuditStatus.WARNING
        )

    @property
    def inconclusive_findings(self) -> tuple[AuditFinding, ...]:
        return tuple(
            finding
            for finding in self.findings
            if finding.status is AuditStatus.INCONCLUSIVE
        )


# PTX opcodes may include '::' qualifiers (e.g. tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32,
# tcgen05.fence::before_thread_sync, fence.proxy.async.shared::cta, ld.global.L1::evict_first.b32).
_INSTRUCTION = re.compile(
    r"^(?P<pred>@(?P<neg>!)?(?P<pname>[%\w.$]+)\s+)?"
    r"(?P<opcode>[\w.]+(?:::[\w.]+)*)"
    r"(?=$|\s)(?P<operands>.*)$"
)
_LABEL = re.compile(r"^([A-Za-z_.$][\w.$]*)\s*:(?!:)\s*(.*)$")
_LABEL_REF = re.compile(r"^[A-Za-z_.$][\w.$]*$")
_IDENT = re.compile(r"[%\w.$]+")
_COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/", re.DOTALL)
_FUNCTION = re.compile(r"\.entry\s+([\w.$]+)|\.func(?:\s+\([^)]*\))?\s+([\w.$]+)")

_DIRECT_BRANCH_OPS = frozenset({"bra", "bra.uni"})
_TERMINATOR_OPS = frozenset({"ret", "ret.uni", "exit"})
# Semicolon-terminated PTX directives that may span multiple lines.
# Newline-terminated directives (such as .loc, .file, .version, .target,
# .address_size, .maxntid, .reqntid, .minnctapersm, .maxnreg, .noreturn)
# must skip only the remainder of the current line.
_SEMICOLON_DIRECTIVES = frozenset(
    {
        ".reg",
        ".sreg",
        ".const",
        ".global",
        ".local",
        ".param",
        ".shared",
        ".tex",
        ".surf",
        ".sampler",
        ".branchtargets",
        ".calltargets",
        ".callprototype",
        ".pragma",
        ".extern",
        ".alias",
        ".visible",
        ".common",
        ".weak",
    }
)
_LINKAGE_DIRECTIVES = frozenset({".visible", ".weak", ".extern", ".common"})
_HEADER_MARKER = re.compile(r"(?:\.entry|\.func)\b|\{")
# Opcodes that do not write to predicate registers in operand 0.
_NON_PRED_WRITE_PREFIXES = (
    "bra",
    "brx",
    "ret",
    "exit",
    "trap",
    "brkpt",
    "griddepcontrol",
    "fence",
    "membar",
    "nop",
)
_MAX_REFINED_STATES = 20_000


def opcode_matches(opcode: str, pattern: str) -> bool:
    """Match an exact PTX opcode or a dot-qualified variant of pattern."""
    return opcode == pattern or opcode.startswith(pattern + ".")


def _strip_comments(source: str) -> str:
    """Remove // and /* ... */ comments while preserving line numbers."""
    stripped = _COMMENT.sub(lambda match: re.sub(r"[^\n]", " ", match.group(0)), source)
    if "/*" in stripped:
        raise ValueError("unterminated block comment in PTX input")
    return stripped


def _select_function(source: str, function_name: str | None) -> str:
    """Return one PTX function body (preserving line numbers) so local labels cannot collide."""
    stripped = _strip_comments(source)
    matches = list(_FUNCTION.finditer(stripped))
    if not matches:
        if function_name is not None:
            raise ValueError(f"function {function_name!r} not found")
        return stripped

    definitions: list[tuple[str, int, int]] = []
    declarations: set[str] = set()
    for match in matches:
        name = match.group(1) or match.group(2)
        header_end = match.end()
        open_brace = stripped.find("{", header_end)
        if open_brace >= 0 and ";" not in stripped[header_end:open_brace]:
            definitions.append((name, header_end, open_brace))
        else:
            declarations.add(name)

    if function_name is None:
        if len(definitions) == 1:
            function_name = definitions[0][0]
        elif len(definitions) > 1:
            raise ValueError("PTX has multiple functions; select one with --function")
        else:
            raise ValueError("PTX has no function definitions")

    selected = next(
        (
            (header_end, open_brace)
            for name, header_end, open_brace in definitions
            if name == function_name
        ),
        None,
    )
    if selected is None:
        if function_name in declarations:
            raise ValueError(f"function {function_name!r} has no body")
        raise ValueError(f"function {function_name!r} not found")

    _, open_brace = selected

    depth = 0
    for position in range(open_brace, len(stripped)):
        char = stripped[position]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                line_prefix = "\n" * stripped[: open_brace + 1].count("\n")
                return line_prefix + stripped[open_brace + 1 : position]
    raise ValueError(f"function {function_name!r} has an unterminated body")


def _emit_instruction(
    statement: str, line_number: int, instructions: list[Instruction]
) -> None:
    text = statement.strip()
    if not text or text.startswith(".") or text in ("{", "}"):
        return
    match = _INSTRUCTION.match(text)
    if match is None:
        instructions.append(
            Instruction(
                line=line_number,
                text=text,
                opcode="<unparsed>",
                predicated=False,
                operands="",
            )
        )
        return
    pred_name = match.group("pname")
    instructions.append(
        Instruction(
            line=line_number,
            text=text,
            opcode=match.group("opcode"),
            predicated=pred_name is not None,
            operands=match.group("operands").strip(),
            predicate_name=pred_name,
            predicate_negated=bool(match.group("neg")),
        )
    )


def parse_ptx(source: str) -> tuple[list[Instruction], dict[str, int]]:
    """Parse PTX statements and labels while retaining source line numbers."""
    stripped = _strip_comments(source)
    instructions: list[Instruction] = []
    labels: dict[str, int] = {}
    pending = ""
    pending_line = 0
    skipping_directive = False

    def flush_pending() -> None:
        nonlocal pending, pending_line
        if pending.strip():
            _emit_instruction(pending, pending_line, instructions)
        pending = ""
        pending_line = 0

    for line_number, raw_line in enumerate(stripped.splitlines(), start=1):
        segment = raw_line.strip()
        while segment:
            if skipping_directive:
                semi = segment.find(";")
                if semi < 0:
                    segment = ""
                else:
                    segment = segment[semi + 1 :].strip()
                    skipping_directive = False
                continue

            if not pending:
                label_match = _LABEL.match(segment)
                if label_match:
                    labels[label_match.group(1)] = len(instructions)
                    segment = label_match.group(2).strip()
                    continue
                if segment.startswith("."):
                    directive = segment.split(None, 1)[0].split(";", 1)[0]
                    semi = segment.find(";")
                    if semi < 0:
                        if directive in _SEMICOLON_DIRECTIVES and not (
                            directive in _LINKAGE_DIRECTIVES
                            and _HEADER_MARKER.search(segment)
                        ):
                            skipping_directive = True
                        segment = ""
                    else:
                        segment = segment[semi + 1 :].strip()
                    continue
                if segment[0] in ("{", "}"):
                    segment = segment[1:].strip()
                    continue

            semi = segment.find(";")
            if semi >= 0:
                piece = segment[:semi].strip()
                if pending:
                    combined = f"{pending} {piece}".strip()
                    line_for_stmt = pending_line
                    pending = ""
                    pending_line = 0
                else:
                    combined = piece
                    line_for_stmt = line_number
                _emit_instruction(combined, line_for_stmt, instructions)
                segment = segment[semi + 1 :].strip()
            else:
                if pending:
                    pending = f"{pending} {segment}".strip()
                else:
                    pending = segment
                    pending_line = line_number
                segment = ""

    flush_pending()
    return instructions, labels


def _pred_constraint(
    instruction: Instruction, *, execute: bool
) -> tuple[str, bool] | None:
    """Return (predicate_name, required_value) to execute or skip instruction."""
    if not instruction.predicated or instruction.predicate_name is None:
        return None
    return (instruction.predicate_name, execute != instruction.predicate_negated)


def _classify_direct_branch(
    instruction: Instruction, labels: dict[str, int]
) -> tuple[str | None, str | None]:
    """Return (target_label, unsupported_reason) for a bra/bra.uni instruction."""
    raw = instruction.operands.strip()
    if not raw:
        return None, "branch target is missing"
    if "," in raw:
        return None, "multi-operand branch target is not modeled"
    if raw.startswith("%") or not _LABEL_REF.match(raw):
        return None, f"indirect branch target {raw!r} is not modeled"
    if raw not in labels:
        return None, f"branch target {raw!r} is undefined"
    return raw, None


def build_cfg(
    instructions: Iterable[Instruction], labels: dict[str, int]
) -> tuple[BasicBlock, ...]:
    """Build basic blocks and edges for PTX control flow.

    Predicated branches and predicated terminators (``@%p exit``, ``@%p ret``,
    ``@%p ret.uni``) keep a fallthrough edge. Unpredicated ``bra``, ``bra.uni``,
    ``ret``, ``ret.uni``, and ``exit`` do not fall through. Unsupported control
    flow (``call*``, ``brx*``, indirect/unresolved ``bra*``, unknown ``ret*``,
    ``trap``, unparsed statements) is attached to its basic block instead of
    raising or being silently ignored so reachability determines whether it
    causes an INCONCLUSIVE verdict.
    """
    items = tuple(instructions)
    if not items:
        return ()

    leaders = {0}
    for position, instruction in enumerate(items):
        op = instruction.opcode
        if op in _DIRECT_BRANCH_OPS:
            target, _ = _classify_direct_branch(instruction, labels)
            if target is not None and labels[target] < len(items):
                leaders.add(labels[target])
            if position + 1 < len(items):
                leaders.add(position + 1)
        elif op in _TERMINATOR_OPS:
            if position + 1 < len(items):
                leaders.add(position + 1)
        elif (
            opcode_matches(op, "bra")
            or opcode_matches(op, "brx")
            or opcode_matches(op, "ret")
            or op == "trap"
        ):
            if position + 1 < len(items):
                leaders.add(position + 1)

    starts = sorted(leaders)
    ranges = [
        (start, starts[i + 1] if i + 1 < len(starts) else len(items))
        for i, start in enumerate(starts)
    ]
    block_for_instruction: dict[int, int] = {}
    for block_index, (start, end) in enumerate(ranges):
        for position in range(start, end):
            block_for_instruction[position] = block_index

    blocks: list[BasicBlock] = []
    for block_index, (start, end) in enumerate(ranges):
        body = items[start:end]
        last = body[-1]
        next_block = block_index + 1 if block_index + 1 < len(ranges) else None
        edges: list[CfgEdge] = []
        unsupported: list[UnsupportedControlFlow] = []

        for instruction in body:
            op = instruction.opcode
            if op == "<unparsed>":
                unsupported.append(
                    UnsupportedControlFlow(
                        block_index,
                        instruction,
                        "unrecognized PTX statement could not be modeled",
                    )
                )
            elif opcode_matches(op, "call"):
                unsupported.append(
                    UnsupportedControlFlow(
                        block_index,
                        instruction,
                        "call instruction body is not modeled",
                    )
                )

        last_op = last.opcode
        if last_op in _DIRECT_BRANCH_OPS:
            target, reason = _classify_direct_branch(last, labels)
            if target is not None:
                target_pos = labels[target]
                if target_pos < len(items):
                    edges.append(
                        CfgEdge(
                            target=block_for_instruction[target_pos],
                            kind="taken",
                            pred_constraint=_pred_constraint(last, execute=True),
                        )
                    )
            else:
                unsupported.append(
                    UnsupportedControlFlow(
                        block_index, last, reason or "branch target is not modeled"
                    )
                )
            if last.predicated and next_block is not None:
                edges.append(
                    CfgEdge(
                        target=next_block,
                        kind="fallthrough",
                        pred_constraint=_pred_constraint(last, execute=False),
                    )
                )
        elif last_op in _TERMINATOR_OPS:
            if last.predicated and next_block is not None:
                edges.append(
                    CfgEdge(
                        target=next_block,
                        kind="fallthrough",
                        pred_constraint=_pred_constraint(last, execute=False),
                    )
                )
        elif opcode_matches(last_op, "bra") or opcode_matches(last_op, "brx"):
            unsupported.append(
                UnsupportedControlFlow(
                    block_index,
                    last,
                    f"unsupported branch instruction {last_op!r} is not modeled",
                )
            )
            if last.predicated and next_block is not None:
                edges.append(
                    CfgEdge(
                        target=next_block,
                        kind="fallthrough",
                        pred_constraint=_pred_constraint(last, execute=False),
                    )
                )
        elif opcode_matches(last_op, "ret"):
            unsupported.append(
                UnsupportedControlFlow(
                    block_index,
                    last,
                    f"unsupported return variant {last_op!r} is not modeled",
                )
            )
            if last.predicated and next_block is not None:
                edges.append(
                    CfgEdge(
                        target=next_block,
                        kind="fallthrough",
                        pred_constraint=_pred_constraint(last, execute=False),
                    )
                )
        elif last_op == "trap":
            unsupported.append(
                UnsupportedControlFlow(
                    block_index,
                    last,
                    "trap control flow is not modeled",
                )
            )
            if last.predicated and next_block is not None:
                edges.append(
                    CfgEdge(
                        target=next_block,
                        kind="fallthrough",
                        pred_constraint=_pred_constraint(last, execute=False),
                    )
                )
        elif next_block is not None:
            edges.append(CfgEdge(target=next_block, kind="next"))

        blocks.append(BasicBlock(block_index, body, tuple(edges), tuple(unsupported)))
    return tuple(blocks)


def _reachable_block_paths(
    blocks: tuple[BasicBlock, ...],
) -> dict[int, tuple[WitnessStep, ...]]:
    """BFS from block 0 returning a shortest block-level path to each reachable block."""
    paths: dict[int, tuple[WitnessStep, ...]] = {0: ()}
    queue = deque([0])
    while queue:
        block_index = queue.popleft()
        block = blocks[block_index]
        last = block.instructions[-1]
        for edge in block.edges:
            if edge.target in paths:
                continue
            step = WitnessStep(block_index, last.line, last.text, edge.kind)
            paths[edge.target] = (*paths[block_index], step)
            queue.append(edge.target)
    return paths


def _find_syntactic_bypass_witness(
    blocks: tuple[BasicBlock, ...],
    wait_opcode: str,
    target_block: int,
    target_offset: int,
) -> tuple[WitnessStep, ...] | None:
    """BFS over (block_index, instr_offset, waited) to find a syntactic bypass witness."""
    State = tuple[int, int, bool]
    start: State = (0, 0, False)
    visited: set[State] = {start}
    parent: dict[State, tuple[State | None, WitnessStep | None]] = {start: (None, None)}
    queue = deque([start])

    def reconstruct(state: State, final_step: WitnessStep) -> tuple[WitnessStep, ...]:
        steps: list[WitnessStep] = [final_step]
        cur: State | None = state
        while cur is not None:
            prev, step = parent[cur]
            if step is not None:
                steps.append(step)
            cur = prev
        steps.reverse()
        return tuple(steps)

    while queue:
        state = queue.popleft()
        block_index, offset, waited = state
        block = blocks[block_index]
        instruction = block.instructions[offset]

        if block_index == target_block and offset == target_offset and not waited:
            return reconstruct(
                state,
                WitnessStep(block_index, instruction.line, instruction.text, "target"),
            )

        is_wait = opcode_matches(instruction.opcode, wait_opcode)
        next_waited_options: list[tuple[bool, str | None]] = []
        if is_wait:
            if instruction.predicated:
                next_waited_options.append((waited, "skipped_wait"))
                next_waited_options.append((True, "executed_wait"))
            else:
                next_waited_options.append((True, "executed_wait"))
        else:
            next_waited_options.append((waited, None))

        for next_waited, wait_tag in next_waited_options:
            if next_waited:
                # Once an unpredicated wait (or executed predicated wait) has run on
                # this path, it can no longer contribute to a bypass witness.
                continue
            if offset + 1 < len(block.instructions):
                nxt = (block_index, offset + 1, next_waited)
                if nxt not in visited:
                    visited.add(nxt)
                    step = (
                        WitnessStep(
                            block_index, instruction.line, instruction.text, wait_tag
                        )
                        if wait_tag == "skipped_wait"
                        else None
                    )
                    parent[nxt] = (state, step)
                    queue.append(nxt)
            else:
                for edge in block.edges:
                    nxt = (edge.target, 0, next_waited)
                    if nxt not in visited:
                        visited.add(nxt)
                        step_kind = (
                            f"{wait_tag}+{edge.kind}"
                            if wait_tag == "skipped_wait"
                            else edge.kind
                        )
                        step = WitnessStep(
                            block_index, instruction.line, instruction.text, step_kind
                        )
                        parent[nxt] = (state, step)
                        queue.append(nxt)
    return None


def _is_constraint_bearing(
    instruction: Instruction, wait_opcode: str, release_opcode: str
) -> bool:
    """Return True if a predicated instruction constrains control flow, waits, or targets."""
    op = instruction.opcode
    return (
        op in _TERMINATOR_OPS
        or op == "trap"
        or opcode_matches(op, "bra")
        or opcode_matches(op, "brx")
        or opcode_matches(op, "ret")
        or opcode_matches(op, wait_opcode)
        or opcode_matches(op, release_opcode)
    )


def _relevant_predicates(
    blocks: tuple[BasicBlock, ...],
    reachable: Iterable[int],
    wait_opcode: str,
    release_opcode: str,
) -> frozenset[str]:
    counts: dict[str, int] = {}
    for block_index in reachable:
        for instruction in blocks[block_index].instructions:
            if instruction.predicate_name is not None and _is_constraint_bearing(
                instruction, wait_opcode, release_opcode
            ):
                counts[instruction.predicate_name] = (
                    counts.get(instruction.predicate_name, 0) + 1
                )
    return frozenset(name for name, count in counts.items() if count >= 2)


def _written_predicates(
    instruction: Instruction, relevant_preds: frozenset[str]
) -> frozenset[str]:
    """Conservatively return relevant predicate registers instruction may overwrite."""
    if not relevant_preds:
        return frozenset()
    op = instruction.opcode
    if opcode_matches(op, "call"):
        return relevant_preds
    if any(opcode_matches(op, prefix) for prefix in _NON_PRED_WRITE_PREFIXES):
        return frozenset()
    if not instruction.operands:
        return frozenset()
    first_operand = instruction.operands.split(",", 1)[0]
    found = {name for name in _IDENT.findall(first_operand) if name in relevant_preds}
    return frozenset(found)


Env = tuple[tuple[str, bool], ...]


def _apply_constraint(
    env: Env, constraint: tuple[str, bool] | None, relevant_preds: frozenset[str]
) -> tuple[Env | None, str | None]:
    """Apply a predicate constraint; return (new_env, contradicting_pred_name)."""
    if constraint is None:
        return env, None
    name, required = constraint
    if name not in relevant_preds:
        return env, None
    for bound_name, bound_value in env:
        if bound_name == name:
            if bound_value == required:
                return env, None
            return None, name
    return tuple(sorted((*env, (name, required)))), None


def _drop_preds(env: Env, written: frozenset[str]) -> Env:
    if not env or not written:
        return env
    return tuple(item for item in env if item[0] not in written)


def _find_predicate_refined_bypass(
    blocks: tuple[BasicBlock, ...],
    wait_opcode: str,
    target_block: int,
    target_offset: int,
    relevant_preds: frozenset[str],
) -> tuple[str, tuple[WitnessStep, ...] | None, frozenset[str]]:
    """Check whether a bypass witness survives simple single-predicate tracking.

    Tracks block-entry states ``(block_index, env)`` by stepping through each
    basic block in a single transition so straight-line blocks do not consume
    extra budget.

    Returns (outcome, witness_path, contradicting_preds) where outcome is one of:
    - "feasible": a bypassing witness with no contradictory unchanged predicates;
    - "contradicted": all syntactic bypasses contradict unchanged predicates;
    - "budget_exceeded": state cap reached before ruling out a feasible bypass.
    """
    State = tuple[int, Env]
    start: State = (0, ())
    visited: set[State] = {start}
    parent: dict[State, tuple[State | None, tuple[WitnessStep, ...]]] = {
        start: (None, ())
    }
    queue = deque([start])
    contradictions: set[str] = set()

    def reconstruct(
        state: State, extra_steps: tuple[WitnessStep, ...]
    ) -> tuple[WitnessStep, ...]:
        chunks: list[tuple[WitnessStep, ...]] = [extra_steps]
        cur: State | None = state
        while cur is not None:
            prev, steps = parent[cur]
            if steps:
                chunks.append(steps)
            cur = prev
        chunks.reverse()
        return tuple(step for chunk in chunks for step in chunk)

    while queue:
        if len(visited) > _MAX_REFINED_STATES:
            return "budget_exceeded", None, frozenset(contradictions)
        state = queue.popleft()
        block_index, env = state
        block = blocks[block_index]
        block_steps: list[WitnessStep] = []
        blocked_by_wait = False
        last_was_skipped_wait = False

        for offset, instruction in enumerate(block.instructions):
            last_was_skipped_wait = False
            if block_index == target_block and offset == target_offset:
                exec_env, contra = _apply_constraint(
                    env, _pred_constraint(instruction, execute=True), relevant_preds
                )
                if exec_env is not None:
                    final = WitnessStep(
                        block_index, instruction.line, instruction.text, "target"
                    )
                    return (
                        "feasible",
                        reconstruct(state, (*block_steps, final)),
                        frozenset(),
                    )
                if contra is not None:
                    contradictions.add(contra)

            if opcode_matches(instruction.opcode, wait_opcode):
                if instruction.predicated:
                    skip_env, contra = _apply_constraint(
                        env,
                        _pred_constraint(instruction, execute=False),
                        relevant_preds,
                    )
                    if skip_env is None:
                        if contra is not None:
                            contradictions.add(contra)
                        blocked_by_wait = True
                        break
                    env = skip_env
                    if offset + 1 < len(block.instructions):
                        block_steps.append(
                            WitnessStep(
                                block_index,
                                instruction.line,
                                instruction.text,
                                "skipped_wait",
                            )
                        )
                    else:
                        last_was_skipped_wait = True
                else:
                    # Executing an unpredicated wait cannot yield a bypass.
                    blocked_by_wait = True
                    break
            else:
                written = _written_predicates(instruction, relevant_preds)
                if written:
                    env = _drop_preds(env, written)

        if blocked_by_wait:
            continue

        last = block.instructions[-1]
        for edge in block.edges:
            edge_env, contra = _apply_constraint(
                env, edge.pred_constraint, relevant_preds
            )
            if edge_env is None:
                if contra is not None:
                    contradictions.add(contra)
                continue
            nxt = (edge.target, edge_env)
            if nxt not in visited:
                visited.add(nxt)
                step_kind = (
                    f"skipped_wait+{edge.kind}" if last_was_skipped_wait else edge.kind
                )
                edge_step = WitnessStep(block_index, last.line, last.text, step_kind)
                parent[nxt] = (state, (*block_steps, edge_step))
                queue.append(nxt)

    return "contradicted", None, frozenset(contradictions)


def audit_ordering(
    source: str,
    *,
    wait_opcode: str | None = None,
    release_opcode: str | None = None,
    contract: str | None = None,
    function_name: str | None = None,
) -> AuditResult:
    """Audit an explicit ordering contract on one PTX function body.

    Either ``contract`` (a key in ``CONTRACTS``) or both ``wait_opcode`` and
    ``release_opcode`` must be provided.
    """
    notes: list[str] = []
    if contract is not None:
        if wait_opcode is not None or release_opcode is not None:
            raise ValueError(
                "specify either contract or wait_opcode/release_opcode, not both"
            )
        if contract not in CONTRACTS:
            available = ", ".join(sorted(CONTRACTS))
            raise ValueError(
                f"unknown contract {contract!r}; expected one of: {available}"
            )
        spec = CONTRACTS[contract]
        wait_op = spec.wait_opcode
        release_op = spec.release_opcode
        contract_name: str | None = spec.name
    else:
        if not wait_opcode or not release_opcode:
            raise ValueError(
                "either contract or both wait_opcode and release_opcode are required"
            )
        wait_op = wait_opcode
        release_op = release_opcode
        contract_name = None

    body = _select_function(source, function_name)
    instructions, labels = parse_ptx(body)
    blocks = build_cfg(instructions, labels)
    if not blocks:
        raise ValueError("no PTX instructions found")

    reachable_paths = _reachable_block_paths(blocks)
    reachable_blocks = sorted(reachable_paths)

    reachable_unsupported: list[UnsupportedControlFlow] = []
    unreachable_unsupported: list[UnsupportedControlFlow] = []
    for block in blocks:
        if block.index in reachable_paths:
            for item in block.unsupported_cf:
                step = WitnessStep(
                    block.index,
                    item.instruction.line,
                    item.instruction.text,
                    "unsupported",
                )
                reachable_unsupported.append(
                    UnsupportedControlFlow(
                        block_index=item.block_index,
                        instruction=item.instruction,
                        reason=item.reason,
                        witness_path=(*reachable_paths[block.index], step),
                    )
                )
        else:
            unreachable_unsupported.extend(block.unsupported_cf)

    # May-bypass dataflow over (block_index, waited_state).
    # Keeping both False and True ensures a waited visit to a conditional join
    # never masks a non-waited visit arriving on another path.
    incoming: list[set[bool]] = [set() for _ in blocks]
    incoming[0].add(False)
    worklist = [0]
    bypassed_targets: dict[tuple[int, int], Instruction] = {}
    while worklist:
        block_index = worklist.pop()
        states = set(incoming[block_index])
        for offset, instruction in enumerate(blocks[block_index].instructions):
            if opcode_matches(instruction.opcode, release_op) and False in states:
                bypassed_targets[(block_index, offset)] = instruction
            if opcode_matches(instruction.opcode, wait_op):
                if instruction.predicated:
                    states.add(True)
                else:
                    states = {True}
        for successor in blocks[block_index].successors:
            merged = incoming[successor] | states
            if merged != incoming[successor]:
                incoming[successor] = merged
                worklist.append(successor)

    relevant_preds = _relevant_predicates(blocks, reachable_blocks, wait_op, release_op)
    findings: list[AuditFinding] = []
    for (block_index, offset), instruction in sorted(
        bypassed_targets.items(),
        key=lambda pair: (pair[1].line, pair[0][0], pair[0][1]),
    ):
        syntactic_witness = _find_syntactic_bypass_witness(
            blocks, wait_op, block_index, offset
        )
        assert syntactic_witness is not None
        outcome, refined_witness, contradictions = _find_predicate_refined_bypass(
            blocks, wait_op, block_index, offset, relevant_preds
        )
        if outcome == "feasible" and refined_witness is not None:
            findings.append(
                AuditFinding(
                    status=AuditStatus.WARNING,
                    instruction=instruction,
                    witness_path=refined_witness,
                    reason=(
                        f"candidate path reaches {instruction.opcode} without an "
                        f"unpredicated {wait_op} (potential contract violation, "
                        f"not a proven GPU concurrency bug)"
                    ),
                )
            )
        elif outcome == "contradicted":
            pred_list = ", ".join(sorted(contradictions)) or "predicate"
            findings.append(
                AuditFinding(
                    status=AuditStatus.INCONCLUSIVE,
                    instruction=instruction,
                    witness_path=syntactic_witness,
                    reason=(
                        f"syntactic CFG bypass contradicts unchanged predicate(s) "
                        f"({pred_list}); path feasibility is not proved by this "
                        f"lightweight audit"
                    ),
                )
            )
        else:
            findings.append(
                AuditFinding(
                    status=AuditStatus.INCONCLUSIVE,
                    instruction=instruction,
                    witness_path=syntactic_witness,
                    reason=(
                        "predicate-refined search exceeded state budget before "
                        "ruling out a bypassing path"
                    ),
                )
            )

    if any(f.status is AuditStatus.WARNING for f in findings):
        status = AuditStatus.WARNING
    elif findings or reachable_unsupported:
        status = AuditStatus.INCONCLUSIVE
    else:
        status = AuditStatus.NO_FINDING

    if unreachable_unsupported:
        notes.append(
            f"ignored {len(unreachable_unsupported)} unreachable unsupported "
            f"control-flow statement(s)"
        )

    return AuditResult(
        status=status,
        contract_name=contract_name,
        wait_opcode=wait_op,
        release_opcode=release_op,
        blocks=blocks,
        findings=tuple(findings),
        reachable_unsupported_cf=tuple(reachable_unsupported),
        unreachable_unsupported_cf=tuple(unreachable_unsupported),
        notes=tuple(notes),
    )


def _format_witness(path: tuple[WitnessStep, ...]) -> list[str]:
    return [
        f"    - [bb{step.block_index}] line {step.line}: {step.text} ({step.edge})"
        for step in path
    ]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Advisory PTX control-flow audit for an explicit, caller-selected ordering "
            "contract. Wait-before-dependent-release is NOT a universal PDL correctness "
            "requirement. This tool is not formal verification."
        )
    )
    parser.add_argument("ptx", type=Path, nargs="?", help="PTX file to inspect")
    parser.add_argument(
        "--list-contracts",
        action="store_true",
        help="list built-in explicit ordering contracts and exit",
    )
    parser.add_argument(
        "--function", help="PTX entry/function name (required for multi-function files)"
    )
    parser.add_argument(
        "--contract",
        choices=sorted(CONTRACTS),
        help="explicit named ordering contract to check",
    )
    parser.add_argument(
        "--wait-op",
        help="custom contract prerequisite/wait opcode (requires --release-op)",
    )
    parser.add_argument(
        "--release-op",
        help="custom contract target/release opcode (requires --wait-op)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.list_contracts:
        for spec in CONTRACTS.values():
            print(f"{spec.name}: {spec.wait_opcode} before {spec.release_opcode}")
            print(f"  {spec.summary}")
            print(f"  {spec.notes}")
        return 0

    if args.ptx is None:
        parser.error("the following arguments are required: ptx")
    if args.contract is None and not (args.wait_op and args.release_op):
        parser.error(
            "select an explicit contract with --contract "
            f"({', '.join(sorted(CONTRACTS))}) or specify both --wait-op and --release-op; "
            "wait-before-dependent-release is not assumed to be universal for PDL"
        )
    if args.contract is not None and (args.wait_op or args.release_op):
        parser.error("use either --contract or --wait-op/--release-op, not both")

    try:
        result = audit_ordering(
            args.ptx.read_text(encoding="utf-8"),
            wait_opcode=args.wait_op,
            release_opcode=args.release_op,
            contract=args.contract,
            function_name=args.function,
        )
    except (OSError, ValueError) as error:
        print(f"ptx-pdl-audit: error: {error}", file=sys.stderr)
        return 2

    label = result.contract_name or f"{result.wait_opcode} -> {result.release_opcode}"
    print(
        f"PTX advisory audit [{result.status.value}] "
        f"(contract: {label}, {len(result.blocks)} basic blocks)"
    )

    for finding in result.findings:
        print(
            f"{finding.status.value}: {args.ptx}:{finding.instruction.line}: "
            f"{finding.instruction.text}"
        )
        print(f"  reason: {finding.reason}")
        if finding.witness_path:
            heading = (
                "  witness path:"
                if finding.status is AuditStatus.WARNING
                else "  syntactic witness path:"
            )
            print(heading)
            for line in _format_witness(finding.witness_path):
                print(line)

    for item in result.reachable_unsupported_cf:
        print(
            f"INCONCLUSIVE: {args.ptx}:{item.instruction.line}: "
            f"{item.instruction.text}"
        )
        print(f"  reason: {item.reason}")
        if item.witness_path:
            print("  reachability path:")
            for line in _format_witness(item.witness_path):
                print(line)

    for note in result.notes:
        print(f"note: {note}")

    if result.status is AuditStatus.WARNING:
        print(
            "Advisory finding (WARNING): potential contract violation found; "
            "this does not prove a GPU concurrency bug or runtime failure."
        )
        return 1
    if result.status is AuditStatus.INCONCLUSIVE:
        print(
            "Advisory finding (INCONCLUSIVE): contract ordering could not be "
            "established or refuted by this lightweight audit."
        )
        return 3

    print(
        "NO_FINDING: no reachable path to the target opcode bypasses an "
        f"unpredicated {result.wait_opcode} under this contract."
    )
    print("This result is advisory and does not establish kernel correctness.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
