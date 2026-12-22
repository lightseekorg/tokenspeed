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
   file's path; empty for none (uncapped verifies).
2. None while ``TOKENSPEED_EAGLE_HARNESS_ACCEPT_STATS`` calibrates: the
   acceptance curves are measured uncapped.
3. The run directory's table of the verify window
   (``<speculative-data-path>/w_table_h<W>.json``, :func:`run_dir_w_table`),
   else its window-free one (``w_table.json``, :data:`RUN_DIR_W_TABLE`).
4. The shipped table of the (target, verify window, GPU)
   (:data:`MEASURED_W_TABLES`).
5. The run directory's table of another window (the nearest wider one,
   else the widest narrower one).
6. None: every round verifies uncapped (the drafter warns that the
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
    mean context length estimated from the block tables' pages (the
    drafter). Where a round drafts at a W=0 entry
    (device-chained rounds, full-window-only verifies, or a batch the host
    put in a drafting round), it reads the nearest lower row's entry there
    (no cap below the first).

    ``window`` is the verify window it was built for (None: any).
    ``capture_size`` is the ``--max-cudagraph-capture-size`` its W=0 rounds
    were timed at (None: unknown): batches within it on one-row decode
    graphs, batches past it eagerly (:meth:`w0_priced_past`).

    Its JSON (``TOKENSPEED_EAGLE_HARNESS_W_TABLE``, ``w_table_h<W>.json``):
    ``{"step": 1024, "caps": {"BS": [W_0, W_1, ...], ...}}``, optionally
    with ``"window": W``, ``"capture_size": C`` and a ``"meta"`` object
    (provenance, ignored).
    """

    step: int
    rows: tuple[tuple[int, tuple[int, ...]], ...]
    window: int | None = None
    capture_size: int | None = None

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
        if self.capture_size is not None and self.capture_size < 1:
            raise ValueError(
                f"verify width table: capture size {self.capture_size} is not >= 1"
            )

    @classmethod
    def from_json(cls, data: dict) -> WTable:
        """A table from its JSON object.

        Raises:
            ValueError: ``data`` is not ``{"step": S, "caps": {"BS": [W,
                ...]}}`` (plus ``"window"``, ``"capture_size"`` and
                ``"meta"``) with integers ``S, BS >= 1`` (and window and
                capture size) and ``W >= 0``.
        """
        keys = {"step", "caps", "window", "capture_size", "meta"}
        if not isinstance(data, dict) or set(data) - keys:
            raise ValueError(
                "verify width table: a JSON object of step, caps (window, "
                "capture_size and meta)"
            )
        step, caps = data.get("step"), data.get("caps")
        if not _is_int(step) or not isinstance(caps, dict):
            raise ValueError("verify width table: needs an integer step and caps")
        window, capture_size = data.get("window"), data.get("capture_size")
        if window is not None and not _is_int(window):
            raise ValueError("verify width table: an integer window")
        if capture_size is not None and not _is_int(capture_size):
            raise ValueError("verify width table: an integer capture_size")
        rows = []
        for bs, widths in caps.items():
            if not str(bs).isdigit() or not isinstance(widths, list):
                raise ValueError(f"verify width table: entry {bs!r}: BS: [W, ...]")
            if not all(_is_int(w) for w in widths):
                raise ValueError(f"verify width table: batch {bs}: integer caps")
            rows.append((int(bs), tuple(widths)))
        return cls(
            step=step,
            rows=tuple(sorted(rows)),
            window=window,
            capture_size=capture_size,
        )

    def to_json(self) -> dict:
        """The table's JSON object (no meta)."""
        data = {"step": self.step, "caps": {str(bs): list(w) for bs, w in self.rows}}
        if self.window is not None:
            data["window"] = self.window
        if self.capture_size is not None:
            data["capture_size"] = self.capture_size
        return data

    @property
    def w0_from(self) -> int:
        """The smallest batch size with a W=0 entry (0: none)."""
        for bs, widths in self.rows:
            if min(widths) == 0:
                return bs
        return 0

    def w0_between(self, low: int, high: int) -> bool:
        """Whether a batch of ``low`` to ``high`` requests may read a row with
        a W=0 entry: each row serves its batch size up to the next row's."""
        ends = [bs - 1 for bs, _ in self.rows[1:]] + [high]
        return any(
            min(widths) == 0 and bs <= high and end >= low
            for (bs, widths), end in zip(self.rows, ends)
        )

    def w0_priced_past(self, graphed: int, max_bs: int) -> bool:
        """Whether a batch of ``graphed`` + 1 to ``max_bs`` requests (past
        the largest decode graph a server captures, up to its largest batch)
        may read a W=0 entry timed on a one-row decode graph (within
        ``capture_size``; False when unknown): it would run eagerly."""
        if self.capture_size is None:
            return False
        high = min(self.capture_size, max_bs)
        return high > graphed and self.w0_between(graphed + 1, high)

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


def w_table_caps(table: WTable, max_bs: int, verify_num: int) -> list[list[int]]:
    """``table``'s caps (:meth:`WTable.cap`) per live batch size 0..max_bs
    (0: none) and context bucket ``b`` (mean cached lengths ``[b step, (b +
    1) step)``; the columns: the most buckets a row has, the last also
    every longer context). The policy reads a round's (batch size, mean
    cached length // step) entry."""
    num_buckets = max(len(widths) for _, widths in table.rows)
    caps = [[verify_num] * num_buckets]
    for bs in range(1, max_bs + 1):
        caps.append(
            [table.cap(bs, b * table.step, verify_num) for b in range(num_buckets)]
        )
    return caps


# The run directory's window-free verify width table (before per-window
# tables; a table without "window" runs at any verify window).
RUN_DIR_W_TABLE = "w_table.json"


def run_dir_w_table(window: int) -> str:
    """The run directory's verify width table file of verify ``window``
    (offline_w build's default output)."""
    return f"w_table_h{window}.json"


# (target model_type, hidden size, layers, verify window, GPU arch) -> verify
# width table measured (offline_w build, verbatim unless its comment says
# otherwise), each at the capture size (--max-cudagraph-capture-size) its
# comment states: batches within it were timed on decode graphs, batches
# past it eagerly, as they serve.
MEASURED_W_TABLES: dict[tuple[str, int, int, int, str], WTable] = {
    # Qwen3.8-27B + EAGLE-4 draft (H16), MI355X, at capture size 256
    # (--max-num-seqs 256), built from cost data to 16k tokens (8k from 192
    # requests) and the curves of a chat (60 rounds, c1-c256) and an
    # 8k-prefix (c32, c64) benchmark: width 16 below 24 requests (0.3-18%
    # ahead of 8), at 24 below 7k tokens of context (within 1.1% of 8), and
    # at 128 from 6k (within 0.2%); 8 elsewhere (3-17% ahead of 16 from 32 to
    # 96 requests, within 0.9% at 128). W=0 from 192 requests below 6k tokens
    # of context (+30% at 192 and +26% at 256 with no context; run eagerly
    # at the default capture size of 80, +21% and +30%); at 96 it loses 10%.
    # The build's W=0 at 128 below 2k (+3.5% with no context, a tie at 1k)
    # is width 8 here: run eagerly, it is 21% slower than width 8.
    ("qwen3_5_text", 5120, 64, 16, "gfx950"): WTable.from_json(
        {
            "step": 1024,
            "caps": {
                "24": [16, 16, 16, 16, 16, 16, 16, 8],
                "32": [8],
                "128": [8, 8, 8, 8, 8, 8, 16],
                "192": [0, 0, 0, 0, 0, 0, 8],
            },
            "window": 16,
            "capture_size": 256,
        }
    ),
    # The same with H32 at capture size 80 (window 32 runs out of memory
    # capturing at 256), the same benchmarks: width 32 below 4 requests and
    # at 5, 16 at 4 (3-9% ahead of the other), 16 from 6 to 31 and 8 from 32
    # at every context (8 also at 3 requests from 14k, 12 from 1k and 24 from
    # 11k, within 2.3% of 16). W=0 from 192 requests below 7k tokens of
    # context (+79% at 192 and +26% at 256 with no context); at 96 and 128
    # it loses 7-28%.
    ("qwen3_5_text", 5120, 64, 32, "gfx950"): WTable.from_json(
        {
            "step": 1024,
            "caps": {
                "3": [32] * 14 + [8],
                "4": [16],
                "5": [32],
                "6": [16],
                "12": [16, 8],
                "16": [16],
                "24": [16] * 11 + [8],
                "32": [8],
                "192": [0, 0, 0, 0, 0, 0, 0, 8],
            },
            "window": 32,
            "capture_size": 80,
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
    return dataclasses.replace(table, rows=tuple(rows), window=window)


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
