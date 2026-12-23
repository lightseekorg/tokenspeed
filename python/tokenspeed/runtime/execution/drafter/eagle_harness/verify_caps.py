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

"""EAGLE-Harness verify width tables (W tables): verify width caps per live batch
size and mean cached length bucket, built offline by ``offline_w build``."""

from __future__ import annotations

import dataclasses
import json
import logging
import os

import torch

__all__ = [
    "MEASURED_W_TABLES",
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
    """Verify width caps: a batch reads the row of the largest batch size not above
    it (no cap below the first), a round at mean cached length L that row's entry
    L // step (its last for longer contexts). JSON: ``{"step": S, "caps": {"BS":
    [W, ...]}}``, optionally ``"window"`` (the verify window it was built for) and
    ``"meta"`` (ignored)."""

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
            if bs < 1 or not widths or min(widths) < 1:
                raise ValueError(
                    f"verify width table: batch {bs}: needs BS >= 1 and caps >= 1"
                )
        if self.window is not None and self.window < 1:
            raise ValueError(f"verify width table: window {self.window} is not >= 1")

    @classmethod
    def from_json(cls, data: dict) -> WTable:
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
        data = {"step": self.step, "caps": {str(bs): list(w) for bs, w in self.rows}}
        if self.window is not None:
            data["window"] = self.window
        return data

    def widths(self, bs: int) -> tuple[int, ...] | None:
        found = None
        for first_bs, widths in self.rows:
            if first_bs > bs:
                break
            found = widths
        return found

    def cap(self, bs: int, cached_len: int, verify_num: int) -> int:
        widths = self.widths(bs)
        if widths is None:
            return verify_num
        return min(widths[min(cached_len // self.step, len(widths) - 1)], verify_num)

    def summary(self) -> str:
        return " ".join(f"{bs}:{list(w)}" for bs, w in self.rows)


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def parse_w_table(spec: str) -> WTable | None:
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
    num_buckets = max(len(widths) for _, widths in table.rows)
    caps = [[verify_num] * num_buckets]
    for bs in range(1, max_bs + 1):
        caps.append(
            [table.cap(bs, b * table.step, verify_num) for b in range(num_buckets)]
        )
    return caps


def run_dir_w_table(window: int) -> str:
    return f"w_table_h{window}.json"


# (target model_type, hidden size, layers, verify window, GPU arch) -> W table
# (offline_w build). Batches within the --max-cudagraph-capture-size noted were
# timed on decode graphs, the rest eagerly, as they serve.
MEASURED_W_TABLES: dict[tuple[str, int, int, int, str], WTable] = {
    # Qwen3.8-27B + EAGLE-4 at window 16, MI355X, capture size 256 (every batch on
    # decode graphs); chat c1-c256 and 8k-prefix c32/c64 curves: 16 below 12
    # requests (8 at some contexts for 5-7), 8 from 12.
    ("qwen3_5_text", 5120, 64, 16, "gfx950"): WTable.from_json(
        {
            "step": 1024,
            "caps": {
                "5": [16] * 8 + [8, 16, 16, 8],
                "6": [16, 16, 8],
                "7": [16] * 7 + [8],
                "8": [16],
                "12": [8],
            },
            "window": 16,
        }
    ),
    # The same at window 32 and capture size 80 (256 runs out of memory capturing);
    # its logs also booked unsettled rounds, so its margins are less exact.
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
            },
            "window": 32,
        }
    ),
}


@dataclasses.dataclass(frozen=True)
class VerifyCaps:
    w_table: WTable | None
    source: str


def target_key(hf_text_config) -> tuple[str, int, int]:
    return (
        str(getattr(hf_text_config, "model_type", "") or ""),
        int(getattr(hf_text_config, "hidden_size", 0) or 0),
        int(getattr(hf_text_config, "num_hidden_layers", 0) or 0),
    )


def gpu_arch(device: torch.device | str) -> str:
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        return ""
    props = torch.cuda.get_device_properties(device)
    arch = getattr(props, "gcnArchName", "") or ""
    return arch.split(":")[0] if arch else f"sm_{props.major}{props.minor}"


def _fit_window(table: WTable | None, window: int, where: str) -> WTable | None:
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


def resolve_verify_caps(
    target: tuple[str, int, int] | tuple[()],
    window: int,
    arch: str,
    run_dir: str = "",
) -> VerifyCaps:
    """The first that applies: TOKENSPEED_EAGLE_HARNESS_W_TABLE, none while the
    acceptance curves are measured, the run directory's w_table_h<W>.json (W: the
    verify window), the shipped table, else none. A table of another window is
    clamped to the narrower."""
    # Imported here: env -> server_args -> config imports this module.
    from tokenspeed.runtime.utils.env import envs

    table_env = envs.TOKENSPEED_EAGLE_HARNESS_W_TABLE
    if table_env.is_set():
        table = parse_w_table(table_env.get())
        return VerifyCaps(_fit_window(table, window, "the environment's"), "env")
    if envs.TOKENSPEED_EAGLE_HARNESS_ACCEPT_STATS.get():
        return VerifyCaps(None, "accept_stats")
    path = os.path.join(run_dir, run_dir_w_table(window)) if run_dir else ""
    if path and os.path.isfile(path):
        return VerifyCaps(_fit_window(parse_w_table(path), window, path), "run_dir")
    measured = MEASURED_W_TABLES.get((*target, window, arch))
    if measured is not None:
        return VerifyCaps(measured, "measured")
    return VerifyCaps(None, "none")
