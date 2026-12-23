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

import hashlib
import json
import runpy
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

from tokenspeed.runtime.execution import logits_observer
from tokenspeed.runtime.execution.logits_observer import LogitsObserver
from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout


@dataclass
class ForwardBatch:
    request_ids: tuple[str, ...]
    input_lengths: tuple[int, ...]
    extends: int

    def num_extends(self):
        return self.extends


def test_logits_observer_disabled_without_capture_dir(monkeypatch):
    monkeypatch.delenv("TOKENSPEED_LOGITS_CAPTURE_DIR", raising=False)
    monkeypatch.delenv("TOKENSPEED_LOGITS_CAPTURE_MODE", raising=False)
    monkeypatch.delenv("TOKENSPEED_LOGITS_CAPTURE_TP", raising=False)
    assert runpy.run_path(logits_observer.__file__)["OBSERVER"] is None


@pytest.mark.parametrize("mode", ["rollout", "prefill"])
def test_logits_observer_capture_round_trip(mode, tmp_path, monkeypatch):
    monkeypatch.setenv("TOKENSPEED_LOGITS_CAPTURE_DIR", str(tmp_path))
    monkeypatch.setenv("TOKENSPEED_LOGITS_CAPTURE_MODE", mode)
    monkeypatch.setenv("TOKENSPEED_LOGITS_CAPTURE_TP", "1")
    observer = runpy.run_path(logits_observer.__file__)["OBSERVER"]
    if mode == "rollout":
        batch = ForwardBatch(("decode",), (1,), 0)
        graph_bs = 2
        layout = ForwardOutputLayout(0, 0, 1, 1)
        logits = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        expected = {"decode": ("decode", [6], 2, logits[:1].clone())}
        observer.sample(torch.zeros(1, 3))
        observer.sample(logits)
        logits.zero_()
        positions = torch.tensor([6])
        tokens = torch.tensor([2])
        lengths = torch.tensor([1])
    else:
        batch = ForwardBatch(("prefill", "incomplete", "decode"), (2, 1, 1), 2)
        graph_bs = None
        layout = ForwardOutputLayout(2, 1, 1, 1)
        logits = torch.arange(12, dtype=torch.float32).reshape(4, 3)
        expected = {
            "prefill": ("prefill", [3, 4], 1, logits[:2].clone()),
            "decode": ("decode", [9], 2, logits[3:].clone()),
        }
        observer.full_prefill(logits)
        observer.sample(logits[[1, 3]])
        logits.zero_()
        positions = torch.tensor([3, 4, 5, 9])
        tokens = torch.tensor([1, 2])
        lengths = torch.tensor([1, 0, 1])

    observer.finish(batch, positions, tokens, lengths, graph_bs, output_layout=layout)

    assert {directory.name for directory in tmp_path.iterdir()} == set(expected)
    for rid, (phase, row_positions, token, tensor) in expected.items():
        rank_dir = tmp_path / rid / "rank-0"
        (record,) = [
            json.loads(line)
            for line in (rank_dir / "rows.jsonl").read_text().splitlines()
        ]
        name = f"000000-{phase}.safetensors"
        artifact = rank_dir / name
        assert record == {
            "request_id": rid,
            "rank": 0,
            "dp_rank": 0,
            "phase": phase,
            "positions": row_positions,
            "input_length": len(row_positions),
            "sampled_token_id": token,
            "sampled_token_ids": [token],
            "accepted_tokens": 1,
            "graph_bs": graph_bs,
            "dtype": "torch.float32",
            "native_dtype": "torch.float32",
            "raw_fp32_source": True,
            "shape": list(tensor.shape),
            "file": name,
            "sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
        }
        torch.testing.assert_close(load_file(artifact)["logits"], tensor)


@pytest.mark.parametrize("packed", [False, True], ids=["native", "packed"])
def test_dflash_rollout_captures_accepted_prefixes(tmp_path, packed):
    observer = LogitsObserver(tmp_path, "rollout", 1)
    batch = ForwardBatch(("first", "second"), (8, 8), 0)
    layout = ForwardOutputLayout(0, 0, 2, 8)
    query_start_loc = torch.tensor([0, 3, 5]) if packed else None
    rows = 6 if packed else 16
    dtype = torch.float32 if packed else torch.bfloat16
    logits = torch.arange(rows * 4, dtype=dtype).reshape(rows, 4)
    observer.sample(torch.zeros(2, 4))
    observer.sample(logits)
    output_tokens = torch.arange(16) + 100
    observer.finish(
        batch,
        torch.cat((torch.arange(8) + 11, torch.arange(8) + 29)),
        output_tokens,
        torch.tensor([3, 2]),
        graph_bs=2,
        output_layout=layout,
        query_start_loc=query_start_loc,
    )

    for rid, position, count, token_start, logit_start in (
        ("first", 11, 3, 0, 0),
        ("second", 29, 2, 8, 3 if packed else 8),
    ):
        rank_dir = tmp_path / rid / "rank-0"
        record = json.loads((rank_dir / "rows.jsonl").read_text())
        tokens = output_tokens[token_start : token_start + count].tolist()
        # This is the per-request contract of extract_rollout_tokens.
        assert record["positions"] == list(range(position, position + count))
        assert record["shape"][0] == len(record["positions"])
        assert record["sampled_token_ids"] == tokens
        assert record["sampled_token_id"] == tokens[0]
        assert record["accepted_tokens"] == count
        assert record["graph_bs"] == 2
        assert record["native_dtype"] == record["dtype"] == str(dtype)
        assert record["raw_fp32_source"] is packed
        torch.testing.assert_close(
            load_file(rank_dir / record["file"])["logits"],
            logits[logit_start : logit_start + count],
            rtol=0,
            atol=0,
        )


def _check_logits_capture_release_resume(tmp_path):
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    saver = TorchMemorySaverAdapter.create(enable=True, device="cuda")
    observer = LogitsObserver(tmp_path, "rollout", 1)
    with saver.named_region("executor_inputs"):
        logits = torch.arange(6, device="cuda", dtype=torch.float32).view(2, 3)
    observer.sample(logits[:1], memory_saver=saver)
    observer.sample(logits, memory_saver=saver)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        observer.sample(logits, memory_saver=saver)
    graph.replay()

    addresses = {rows: buffer.data_ptr() for rows, buffer in observer.buffers.items()}
    reference = {rows: buffer.cpu() for rows, buffer in observer.buffers.items()}
    for _ in range(2):
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        saver.pause(tag="weights")
        torch.cuda.empty_cache()
        ordinary = sum(
            segment["total_size"]
            for segment in torch.cuda.memory_snapshot()
            if segment["device"] == torch.cuda.current_device()
            and tuple(segment["segment_pool_id"]) == (0, 0)
        )
        assert ordinary == 0
        saver.resume(tag="weights")
        for rows, buffer in observer.buffers.items():
            assert buffer.data_ptr() == addresses[rows]
            torch.testing.assert_close(buffer.cpu(), reference[rows], rtol=0, atol=0)
        logits.add_(1)
        graph.replay()
        reference[2].add_(1)
        torch.testing.assert_close(
            observer.buffers[2].cpu(), reference[2], rtol=0, atol=0
        )


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires CUDA memory-saver hooks",
)
def test_logits_capture_buffers_survive_weights_release(tmp_path):
    memory_saver = pytest.importorskip("torch_memory_saver")
    with memory_saver.configure_subprocess():
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; from test.runtime.test_logits_observer import "
                "_check_logits_capture_release_resume; "
                "_check_logits_capture_release_resume(sys.argv[1])",
                str(tmp_path),
            ],
            cwd=Path(__file__).resolve().parents[2],
            check=True,
            timeout=120,
        )
