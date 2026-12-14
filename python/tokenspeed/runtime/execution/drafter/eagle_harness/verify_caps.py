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

"""EAGLE-Harness verify width tables.

Whether a narrower verify pays depends on the target, the draft head, the
GPU and the batch's context: the share of accepted tokens the narrower width
keeps, against how much faster its rounds run. A verify width table
(:class:`WTable`, the Verify CAP matrix) caps each tree round's verify width
per (live batch size, mean cached length bucket). It is built offline, before
serving: ``measure_run`` measures the cost data, a serving run with
``TOKENSPEED_EAGLE_HARNESS_ACCEPT_STATS`` (which turns the table off) logs
the acceptance curves, and ``offline_w build`` scores each width by accepted tokens per
round millisecond and writes ``<speculative-data-path>/w_table_h<W>.json``
for verify window ``W`` (``--speculative-num-draft-tokens``).

A drafter's table, the first that applies:

1. ``TOKENSPEED_EAGLE_HARNESS_W_TABLE`` when set: inline JSON or a JSON
   file's path; empty for none (full-width verifies).
2. None while ``TOKENSPEED_EAGLE_HARNESS_ACCEPT_STATS`` calibrates: the
   acceptance curves are measured at the full width.
3. The run directory's table of the verify window
   (``<speculative-data-path>/w_table_h<W>.json``, :func:`run_dir_w_table`),
   else its window-free one (``w_table.json``, :data:`RUN_DIR_W_TABLE`).
4. The shipped table of the (target, verify window, GPU)
   (:data:`MEASURED_W_TABLES`).
5. The run directory's table of another window (the nearest wider one,
   else the widest narrower one).
6. None: every round verifies its full width (the drafter warns that the
   run directory has no table).

A table that names another verify window (``"window"``) than the server's
runs with its caps limited to the narrower of the two windows: a server
limited to window 16 runs a window-32 table with its 32s clamped to 16, and
a server at window 32 runs a window-16 table at most at 16 (it scored no
wider width). The server logs it.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import re

import torch

__all__ = [
    "MEASURED_W_TABLES",
    "RUN_DIR_W_TABLE",
    "VerifyCaps",
    "WTable",
    "gpu_arch",
    "parse_w_table",
    "resolve_verify_caps",
    "run_dir_w_table",
    "target_key",
    "w_table_caps",
]

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class WTable:
    """Verify width caps per live batch size and mean cached length bucket.

    ``rows`` holds (batch size, caps per bucket) sorted by batch size: a
    batch of ``bs`` requests reads the row of the largest batch size not
    above ``bs`` (the nearest lower measured one; no cap below the first),
    and a round whose mean cached length is ``L`` reads that row's entry
    ``L // step``, its last for longer contexts.

    An entry of 0 is W=0: rounds of that batch size and context draft
    nothing and verify each request's root alone (:meth:`w0`; ``[0]``: at
    every context). The host decides W=0 before the round, from its batch's
    mean prompt length (the drafter). Where a round drafts at a W=0 entry
    (device-chained rounds, full-window-only verifies, or a batch the host
    put in a drafting round), it reads the nearest lower row's entry there
    (no cap below the first).

    ``window`` is the verify window it was built for (None: any).

    Its JSON (``TOKENSPEED_EAGLE_HARNESS_W_TABLE``, ``w_table_h<W>.json``):
    ``{"step": 1024, "caps": {"BS": [W_0, W_1, ...], ...}}``, optionally
    with ``"window": W`` and a ``"meta"`` object (provenance, ignored).
    """

    step: int
    rows: tuple[tuple[int, tuple[int, ...]], ...]
    window: int | None = None

    def __post_init__(self) -> None:
        if self.step < 1:
            raise ValueError(f"verify width table: step {self.step} is not >= 1")
        if not self.rows:
            raise ValueError("verify width table: no batch size")
        sizes = [bs for bs, _ in self.rows]
        if sizes != sorted(set(sizes)):
            raise ValueError(f"verify width table: batch sizes {sizes} unsorted")
        for bs, widths in self.rows:
            if bs < 1 or not widths or min(widths) < 0:
                raise ValueError(
                    f"verify width table: batch {bs}: needs BS >= 1 and caps >= 0"
                    " (0: W=0)"
                )
        if self.window is not None and self.window < 1:
            raise ValueError(f"verify width table: window {self.window} is not >= 1")

    @classmethod
    def from_json(cls, data: dict) -> WTable:
        """A table from its JSON object.

        Raises:
            ValueError: ``data`` is not ``{"step": S, "caps": {"BS": [W,
                ...]}}`` (plus ``"window"`` and ``"meta"``) with integers
                ``S, BS >= 1`` (and window) and ``W >= 0``.
        """
        if not isinstance(data, dict) or set(data) - {"step", "caps", "window", "meta"}:
            raise ValueError(
                "verify width table: a JSON object of step, caps (window and meta)"
            )
        step, caps = data.get("step"), data.get("caps")
        if not _is_int(step) or not isinstance(caps, dict):
            raise ValueError("verify width table: needs an integer step and caps")
        window = data.get("window")
        if window is not None and not _is_int(window):
            raise ValueError("verify width table: an integer window")
        rows = []
        for bs, widths in caps.items():
            if not str(bs).isdigit() or not isinstance(widths, list):
                raise ValueError(f"verify width table: entry {bs!r}: BS: [W, ...]")
            if not all(_is_int(w) for w in widths):
                raise ValueError(f"verify width table: batch {bs}: integer caps")
            rows.append((int(bs), tuple(widths)))
        return cls(step=step, rows=tuple(sorted(rows)), window=window)

    def to_json(self) -> dict:
        """The table's JSON object (no meta)."""
        data = {"step": self.step, "caps": {str(bs): list(w) for bs, w in self.rows}}
        if self.window is not None:
            data["window"] = self.window
        return data

    @property
    def w0_from(self) -> int:
        """The smallest batch size with a W=0 entry (0: none)."""
        for bs, widths in self.rows:
            if min(widths) == 0:
                return bs
        return 0

    def widths(self, bs: int) -> tuple[int, ...] | None:
        """The row ``bs`` requests read, per context bucket (None: no cap)."""
        found = None
        for first_bs, widths in self.rows:
            if first_bs > bs:
                break
            found = widths
        return found

    def _entry(self, widths: tuple[int, ...], cached_len: int) -> int:
        return widths[min(cached_len // self.step, len(widths) - 1)]

    def w0(self, bs: int, cached_len: int) -> bool:
        """Whether rounds of ``bs`` requests at mean cached length
        ``cached_len`` are W=0."""
        widths = self.widths(bs)
        return widths is not None and self._entry(widths, cached_len) == 0

    def cap(self, bs: int, cached_len: int, verify_num: int) -> int:
        """The verify width cap of a drafting round of ``bs`` requests at mean
        cached length ``cached_len`` and verify window ``verify_num``: a W=0
        entry reads as the nearest lower row's there."""
        for first_bs, widths in reversed(self.rows):
            if first_bs <= bs and self._entry(widths, cached_len) > 0:
                return min(self._entry(widths, cached_len), verify_num)
        return verify_num

    def summary(self) -> str:
        """The rows, one ``BS:[W, ...]`` each."""
        return " ".join(f"{bs}:{list(w)}" for bs, w in self.rows)


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def parse_w_table(spec: str) -> WTable | None:
    """``TOKENSPEED_EAGLE_HARNESS_W_TABLE``: inline JSON (``{...}``) or a
    JSON file's path (empty: none).

    Raises:
        ValueError: Not a table (:meth:`WTable.from_json`).
        OSError: The file does not read.
    """
    spec = spec.strip()
    if not spec:
        return None
    if not spec.startswith("{"):
        with open(spec) as f:
            spec = f.read()
    try:
        data = json.loads(spec)
    except json.JSONDecodeError as e:
        raise ValueError(f"verify width table: not JSON ({e})") from None
    return WTable.from_json(data)


def _interval_middle(interval: int, step: int) -> int:
    """A cost interval's middle cached length: begin_round's interval of a
    mean cached length ``L`` is ``clamp(L // step - 1, 0, n - 1)``, so
    interval 0 holds ``[0, 2 step)`` and interval ``i`` ``[(i + 1) step,
    (i + 2) step)``."""
    return step if interval == 0 else (2 * interval + 3) * step // 2


def w_table_caps(
    table: WTable,
    max_bs: int,
    verify_num: int,
    cost_steps: list[int],
    cost_intervals: list[int],
) -> list[list[int]]:
    """``table``'s caps per live batch size 0..max_bs and cost context
    interval, which the policy resolves a round's context to (its columns:
    the most intervals any batch size's cost data has). Batch size ``bs``
    reads its cost data's (``cache_length_step`` ``cost_steps[bs - 1]``,
    ``cost_intervals[bs - 1]`` intervals) interval at its middle; the
    intervals past its cost data repeat its last (begin_round clamps), so a
    table resolves contexts as far as the cost data measured."""
    num_intervals = max(cost_intervals)
    caps = [[verify_num] * num_intervals]
    for bs in range(1, max_bs + 1):
        row = []
        for interval in range(num_intervals):
            i = min(interval, cost_intervals[bs - 1] - 1)
            row.append(
                table.cap(bs, _interval_middle(i, cost_steps[bs - 1]), verify_num)
            )
        caps.append(row)
    return caps


# The run directory's window-free verify width table (before per-window
# tables; a table without "window" runs at any verify window).
RUN_DIR_W_TABLE = "w_table.json"


def run_dir_w_table(window: int) -> str:
    """The run directory's verify width table file of verify ``window``
    (offline_w build's default output)."""
    return f"w_table_h{window}.json"


# (target model_type, hidden size, layers, verify window, GPU arch) -> verify
# width table measured (offline_w build). Built with every served batch in a
# CUDA graph (--max-cudagraph-capture-size 256): at the default of 80 the
# batches above it run eagerly (or are not admitted), so their W=0 rows run
# no W=0 round.
MEASURED_W_TABLES: dict[tuple[str, int, int, int, str], WTable] = {
    # Qwen3.8-27B + EAGLE-4 draft (H16), MI355X, built from cost data to 16k
    # tokens and the curves of a chat (60 rounds, c1-c256) and an 8k-prefix
    # (c32, c64) benchmark: width 8 from 24 requests at every context (below,
    # width 16 accepts 15-17% more tokens for 7-14% longer rounds; from 24,
    # width 8 keeps 75-85% of them for 21-32% shorter rounds). W=0 from 128
    # requests below 1k tokens of context: the default build of these
    # curves makes it W=0 from 96 below 3k, but a build from coding and math
    # curves alone makes it this, which serves those 2-3.5% faster at 128
    # requests (the chat benchmarks within 1.5%); W=0 loses 22-26% at 15k.
    ("qwen3_5_text", 5120, 64, 16, "gfx950"): WTable.from_json(
        {"step": 1024, "caps": {"24": [8], "128": [0, 8]}}
    ),
    # The same with H32, the same benchmarks: width 32 below 5 requests
    # (2-17% more tokens per round time than width 16), 16 from 5 and 8
    # from 16 at every context (from 16, width 8 keeps 83-99% of width 16's
    # tokens for 21-52% shorter rounds); offline_w's buckets
    # below 12 requests, few rounds each, smoothed to the majority width.
    # W=0 from 192 requests below 8k tokens of context (+42% at none, +8%
    # at 7k; the cost data ends at 8k there); at 96 and 128 it loses (1-31%).
    ("qwen3_5_text", 5120, 64, 32, "gfx950"): WTable.from_json(
        {
            "step": 1024,
            "caps": {"5": [16], "16": [8], "192": [0, 0, 0, 0, 0, 0, 0, 0, 8]},
            "window": 32,
        }
    ),
}


@dataclasses.dataclass(frozen=True)
class VerifyCaps:
    """A drafter's verify width table ``w_table`` (None: no cap) and where it
    came from (``env``, ``accept_stats``, ``run_dir``, ``measured`` or
    ``none``)."""

    w_table: WTable | None
    source: str


def target_key(hf_text_config) -> tuple[str, int, int]:
    """A target's (model_type, hidden size, layers) for the measured table."""
    return (
        str(getattr(hf_text_config, "model_type", "") or ""),
        int(getattr(hf_text_config, "hidden_size", 0) or 0),
        int(getattr(hf_text_config, "num_hidden_layers", 0) or 0),
    )


def gpu_arch(device: torch.device | str) -> str:
    """The GPU architecture (``gfx950``, ``sm_90``; empty off the GPU)."""
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        return ""
    props = torch.cuda.get_device_properties(device)
    arch = getattr(props, "gcnArchName", "") or ""
    return arch.split(":")[0] if arch else f"sm_{props.major}{props.minor}"


def _fit_window(table: WTable | None, window: int, where: str) -> WTable | None:
    """``table`` to run at verify ``window``: as it is when it names no
    window or that one; else its caps limited to the narrower of its window
    and ``window`` (a narrower server window clamps a wider table's caps,
    and a table never scored widths past its own window), logged."""
    if table is None or table.window in (None, window):
        return table
    limit = min(table.window, window)
    rows = [(bs, tuple(min(w, limit) for w in widths)) for bs, widths in table.rows]
    if table.window < window and rows[0][0] > 1:
        rows.insert(0, (1, (limit,)))
    # A narrower server window is the user's limit; a wider one leaves widths unscored.
    log = logger.info if window < table.window else logger.warning
    log(
        f"EAGLE-Harness verify width table ({where}) was built for verify window "
        f"{table.window}, the server verifies {window} "
        f"(--speculative-num-draft-tokens): rounds verify at most {limit}"
    )
    return WTable(step=table.step, rows=tuple(rows), window=window)


def _other_window_tables(run_dir: str, window: int) -> list[tuple[int, str]]:
    """The run directory's tables of other verify windows, the nearest wider
    window first, then the narrower ones widest first."""
    found = []
    for name in os.listdir(run_dir):
        match = re.fullmatch(r"w_table_h([1-9]\d*)\.json", name)
        if match and int(match.group(1)) != window:
            found.append((int(match.group(1)), os.path.join(run_dir, name)))
    found.sort(key=lambda found: (found[0] < window, abs(found[0] - window)))
    return found


def resolve_verify_caps(
    target: tuple[str, int, int] | tuple[()],
    window: int,
    arch: str,
    run_dir: str = "",
) -> VerifyCaps:
    """The verify width table of ``target`` (:func:`target_key`) at verify
    ``window`` on ``arch`` with cost data in ``run_dir``: the environment's,
    else none while ``TOKENSPEED_EAGLE_HARNESS_ACCEPT_STATS`` calibrates,
    else the run directory's (that window's, else the window-free one), else
    the shipped one, else the run directory's of another window, else none.

    A table of another verify window runs with its caps limited to the
    narrower window (:func:`_fit_window`); the run directory's tables of
    other windows (``w_table_h<W'>.json``) come after the shipped table.

    Raises:
        ValueError: A table (the environment's or the run directory's,
            also one of another window it falls back to) is not one
            (:func:`parse_w_table`).
        OSError: The environment's table file does not read.
    """
    # Imported here: env imports server_args, which imports the config that
    # imports this module.
    from tokenspeed.runtime.utils.env import envs

    table_env = envs.TOKENSPEED_EAGLE_HARNESS_W_TABLE
    if table_env.is_set():
        table = parse_w_table(table_env.get())
        return VerifyCaps(_fit_window(table, window, "the environment's"), "env")
    if envs.TOKENSPEED_EAGLE_HARNESS_ACCEPT_STATS.get():
        return VerifyCaps(None, "accept_stats")
    if run_dir:
        for name in (run_dir_w_table(window), RUN_DIR_W_TABLE):
            path = os.path.join(run_dir, name)
            if os.path.isfile(path):
                table = _fit_window(parse_w_table(path), window, path)
                return VerifyCaps(table, "run_dir")
    measured = MEASURED_W_TABLES.get((*target, window, arch))
    if measured is not None:
        return VerifyCaps(measured, "measured")
    if run_dir and os.path.isdir(run_dir):
        for table_window, path in _other_window_tables(run_dir, window):
            table = parse_w_table(path)
            if table.window is None:
                table = dataclasses.replace(table, window=table_window)
            return VerifyCaps(_fit_window(table, window, path), "run_dir")
    return VerifyCaps(None, "none")
