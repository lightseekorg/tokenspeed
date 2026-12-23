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

"""Opt-in full-logit evidence at the real sampling and prefill boundaries.

Device copies are captured with decode graphs; serialization is performed only
from the live execution boundary. This diagnostic intentionally waits for its
copies and is not a performance measurement mode.
"""

from __future__ import annotations

import hashlib
import json
import os
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

if TYPE_CHECKING:
    from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )


class LogitsObserver:
    def __init__(self, directory: str, mode: str, tp_size: int):
        if mode not in ("rollout", "prefill") or tp_size < 1:
            raise ValueError("Explicit rollout/prefill mode and positive TP required")
        self.directory = Path(directory)
        self.mode = mode
        self.tp_size = tp_size
        self.buffers: dict[int, torch.Tensor] = {}
        self.prefill: torch.Tensor | None = None
        self.last_rows = 0
        self.sequence = 0
        self.active = False

    def sample(
        self,
        logits: torch.Tensor,
        *,
        memory_saver: TorchMemorySaverAdapter | None = None,
    ) -> None:
        rows = logits.shape[0]
        if rows not in self.buffers:
            # Warmup and eager execution can allocate buffers that outlive the
            # step. Graph replay keeps their addresses across weights release.
            region = (
                nullcontext()
                if memory_saver is None
                else memory_saver.named_region("runtime_states")
            )
            with region:
                self.buffers[rows] = torch.empty_like(logits)
        target = self.buffers[rows]
        if target.shape != logits.shape or target.dtype != logits.dtype:
            raise RuntimeError("Observed vocabulary geometry changed")
        target.copy_(logits)
        self.last_rows = rows

    def full_prefill(self, logits: torch.Tensor) -> None:
        self.prefill = logits.clone()

    def finish(
        self,
        forward_op,
        positions,
        output_tokens,
        output_lengths,
        graph_bs,
        *,
        output_layout: ForwardOutputLayout | None = None,
        query_start_loc: torch.Tensor | None = None,
    ):
        rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
        prefill = self.prefill
        self.prefill = None
        if rank % self.tp_size or not forward_op.request_ids:
            return
        accepted = output_lengths.detach().cpu().reshape(-1).tolist()
        if not any(accepted):
            return
        from safetensors.torch import save_file

        extends = forward_op.num_extends()
        lengths = list(forward_op.input_lengths)
        positions = positions.detach().cpu().tolist()
        tokens = output_tokens.detach().cpu().reshape(-1).tolist()
        query_starts = (
            query_start_loc.detach().cpu().tolist()
            if query_start_loc is not None
            else None
        )
        full_prefill = self.mode == "prefill" and extends > 0
        if full_prefill:
            if prefill is None:
                raise RuntimeError("Full prefill logits were not captured")
            logits = prefill.detach().cpu()
        else:
            logits = self.buffers[self.last_rows].detach().cpu()
        # CPU copies above wait on the execution stream; the next replay may
        # now reuse every captured device buffer without changing these rows.
        offset = 0
        for row, (rid, length) in enumerate(
            zip(forward_op.request_ids, lengths, strict=True)
        ):
            if not length or not accepted[row]:
                offset += length
                continue
            output_row = (
                row if output_layout is None else output_layout.token_offset(row)
            )
            request_id = str(rid)
            if Path(request_id).name != request_id or request_id in (".", ".."):
                raise ValueError("Request ID is not a safe artifact component")
            target = self.directory / request_id / f"rank-{rank}"
            target.mkdir(parents=True, exist_ok=True)
            phase = "prefill" if row < extends else "decode"
            count = int(accepted[row])
            emitted_tokens = [int(t) for t in tokens[output_row : output_row + count]]
            if full_prefill:
                tensor = logits[offset : offset + length]
                row_positions = positions[offset : offset + length]
            else:
                logit_start = (
                    int(query_starts[row - extends])
                    if query_starts is not None and row >= extends
                    else output_row
                )
                tensor = logits[logit_start : logit_start + count]
                if row >= extends and (
                    (output_layout is not None and output_layout.decode_width > 1)
                    or length > 1
                ):
                    row_positions = positions[offset : offset + count]
                else:
                    row_positions = [positions[offset + length - 1]]
            name = f"{self.sequence:06d}-{phase}.safetensors"
            path = target / name
            if path.exists():
                raise FileExistsError(path)
            save_file({"logits": tensor.contiguous()}, str(path))
            record = {
                "request_id": str(rid),
                "rank": rank,
                "dp_rank": rank // self.tp_size,
                "phase": phase,
                "positions": row_positions,
                "input_length": length,
                "sampled_token_id": emitted_tokens[0],
                "sampled_token_ids": emitted_tokens,
                "accepted_tokens": count,
                "graph_bs": graph_bs,
                "dtype": str(tensor.dtype),
                "native_dtype": str(tensor.dtype),
                "raw_fp32_source": tensor.dtype == torch.float32,
                "shape": list(tensor.shape),
                "file": name,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            with (target / "rows.jsonl").open("a") as stream:
                stream.write(json.dumps(record) + "\n")
            offset += length
        self.sequence += 1


_directory = os.environ.get("TOKENSPEED_LOGITS_CAPTURE_DIR")
OBSERVER = (
    LogitsObserver(
        _directory,
        os.environ["TOKENSPEED_LOGITS_CAPTURE_MODE"],
        int(os.environ["TOKENSPEED_LOGITS_CAPTURE_TP"]),
    )
    if _directory
    else None
)
