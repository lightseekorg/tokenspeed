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

"""MXFP4 and MXFP8 MegaMoE numerics, uneven/empty EP owners and CUDA graph replay.

Run with pytest for EP1, or torchrun --standalone --nproc-per-node=2 -m pytest.
The heterogeneous replay case records the actual symmetric-memory tensor and
process group around its blocking initialization, before graph capture.
"""

import json
import os
from functools import partial

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from tokenspeed_kernel.numerics.torch.quantization import (
    dequantize_fp8_groups,
    dequantize_mxfp4,
    fake_quantize_fp8_groups,
)
from tokenspeed_kernel.ops.moe import (
    deep_gemm,
    moe_apply,
    moe_plan,
    moe_process_weights,
)
from torch import nn

pytestmark = pytest.mark.skipif(
    not deep_gemm._HAS_DEEP_GEMM, reason="Blackwell and tokenspeed-deepgemm required"
)


@pytest.fixture(scope="module")
def group(tmp_path_factory):
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
    torch.cuda.set_device(device)
    # Bind NCCL before symmetric-memory rendezvous and graph capture.
    if "RANK" in os.environ:
        dist.init_process_group("nccl", device_id=device)
    else:
        path = tmp_path_factory.mktemp("deepgemm") / "rendezvous"
        dist.init_process_group(
            "nccl", init_method=f"file://{path}", rank=0, world_size=1, device_id=device
        )
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    yield dist.group.WORLD
    torch.backends.cuda.matmul.allow_tf32 = previous
    dist.destroy_process_group()


def _fp8(x):
    """MXFP8 round trip of the staged activations (amax floor 1e-4)."""
    return fake_quantize_fp8_groups(
        x, 32, power_of_two_scale=True, min_scale=1e-4 / 448
    )


class Experts(nn.Module):
    def __init__(self, group, mxfp8):
        super().__init__()
        self.tp_size = 1
        self.num_experts = 8
        self.num_local_experts = 8 // group.size()
        self.hidden_size, self.intermediate_size = 512, 256
        self.top_k = 2
        self.swiglu_arg = None
        self._moe_backend_state = None
        torch.manual_seed(731)

        def codes(rows, columns):
            if mxfp8:
                return torch.randint(-6, 7, (8, rows, columns), device="cuda").to(
                    torch.float8_e4m3fn
                )
            return torch.randint(
                0, 256, (8, rows, columns // 2), dtype=torch.uint8, device="cuda"
            )

        self.dequantize = (
            partial(dequantize_fp8_groups, group_size=32) if mxfp8 else dequantize_mxfp4
        )
        self.reference_weights = (
            codes(512, 512),
            torch.randint(120, 123, (8, 512, 16), dtype=torch.uint8, device="cuda"),
            codes(512, 256),
            torch.randint(120, 123, (8, 512, 8), dtype=torch.uint8, device="cuda"),
        )
        start = group.rank() * self.num_local_experts
        scale_suffix = "_scale_inv" if mxfp8 else "_scale"
        for name, value in zip(
            (
                "w13_weight",
                f"w13_weight{scale_suffix}",
                "w2_weight",
                f"w2_weight{scale_suffix}",
            ),
            self.reference_weights,
        ):
            self.register_parameter(
                name,
                nn.Parameter(
                    value[start : start + self.num_local_experts].clone(),
                    requires_grad=False,
                ),
            )

    def reference(self, x, ids, scores):
        w13, sf13, w2, sf2 = self.reference_weights
        result = torch.zeros_like(x, dtype=torch.float32)
        xq = _fp8(x.float())
        for expert in range(8):
            rows, slots = torch.where(ids == expert)
            if not rows.numel():
                continue
            gate, up = (
                (xq[rows] @ self.dequantize(w13[expert], sf13[expert]).T)
                .to(torch.bfloat16)
                .float()
                .chunk(2, -1)
            )
            # DeepGEMM rounds FC1 to BF16 and applies routing weights before
            # quantizing the intermediate activation for FC2.
            inter = _fp8(F.silu(gate) * up * scores[rows, slots, None])
            value = inter @ self.dequantize(w2[expert], sf2[expert]).T
            result.index_add_(0, rows, value)
        return result


@pytest.mark.parametrize("mxfp8", [False, True], ids=["mxfp4", "mxfp8"])
def test_uneven_empty_and_graph_replay(group, mxfp8):
    experts = Experts(group, mxfp8)
    plan = moe_plan(
        "fp8" if mxfp8 else "mxfp4",
        activation="silu",
        routing_mode="precomputed_topk",
        a2a_backend="none",
        ep_size=group.size(),
        ispp=256,
        hidden=512,
        swiglu_form=None,
        activation_clamped=False,
        expert_id_repeats=False,
        fp8_scale_block_shape=(1, 32) if mxfp8 else None,
        num_experts=8,
        top_k=2,
        process_group=group,
        persistent_max_num_tokens_per_gpu=64,
        fast_math=True,
        combine_order="rank",
        features=frozenset(),
        solution="mega_moe",
    )
    moe_process_weights(plan, experts)
    assert experts._moe_backend_state.num_shared_experts == 0
    plan["warmup"](plan, experts)
    for rows in (7, 0, 1, 31, 3):
        n = rows if group.rank() == 0 else rows + 3
        x = torch.randn(n, 512, device="cuda", dtype=torch.bfloat16) * 0.25
        ids = torch.stack(
            (
                torch.arange(n, device="cuda") % 8,
                (torch.arange(n, device="cuda") + 3) % 8,
            ),
            -1,
        ).int()
        scores = torch.tensor([0.3, 0.7], device="cuda").expand(n, 2).contiguous()
        expected = experts.reference(x, ids, scores)
        run = partial(
            moe_apply,
            plan,
            x,
            experts,
            None,
            scores,
            ids,
            max_num_tokens_per_gpu=rows + 3,
            do_finalize=True,
            routing_staged=False,
        )
        actual = run()
        torch.cuda.synchronize()
        assert actual.shape == x.shape
        if n:
            torch.testing.assert_close(actual.float(), expected, atol=0.002, rtol=0.02)
            assert (actual.float() - expected).norm() / expected.norm() < 0.01
        graph = torch.cuda.CUDAGraph()
        dist.barrier()
        with torch.cuda.graph(graph):
            captured = run()
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(captured, actual, atol=0, rtol=0)


def _trace_symmetric_rendezvous(monkeypatch):
    import torch.distributed._symmetric_memory as symm_mem

    rendezvous = symm_mem.rendezvous
    sequence = 0

    def traced(tensor, group):
        nonlocal sequence
        sequence += 1
        # Read the allocation that DeepGEMM actually passes to Torch. Tensor
        # and process-group metadata require no device wait or new collective.
        record = {
            "sequence": sequence,
            "rank": group.rank(),
            "world_size": group.size(),
            "group_name": group.group_name,
            "group_ranks": dist.get_process_group_ranks(group),
            "group_backend": dist.get_backend(group),
            "symmetric_backend": symm_mem.get_backend(tensor.device),
            "shape": list(tensor.shape),
            "stride": list(tensor.stride()),
            "dtype": str(tensor.dtype),
            "device": str(tensor.device),
            "nbytes": tensor.numel() * tensor.element_size(),
            "storage_nbytes": tensor.untyped_storage().nbytes(),
            "storage_offset": tensor.storage_offset(),
            "torch_version": torch.__version__,
        }
        print(
            f"[mega-moe-rendezvous] {json.dumps(record | {'phase': 'enter'})}",
            flush=True,
        )
        result = rendezvous(tensor, group=group)
        print(
            f"[mega-moe-rendezvous] {json.dumps(record | {'phase': 'returned'})}",
            flush=True,
        )
        return result

    monkeypatch.setattr(symm_mem, "rendezvous", traced)


def test_heterogeneous_dp_graph_replay_with_shared_expert(group, monkeypatch):
    if group.size() != 2:
        pytest.skip("launch with torchrun --standalone --nproc-per-node=2")

    _trace_symmetric_rendezvous(monkeypatch)
    experts = Experts(group, mxfp8=False)
    plan = moe_plan(
        "mxfp4",
        activation="silu",
        routing_mode="precomputed_topk",
        a2a_backend="none",
        ep_size=group.size(),
        ispp=256,
        hidden=512,
        swiglu_form=None,
        activation_clamped=False,
        expert_id_repeats=False,
        num_experts=8,
        top_k=2,
        process_group=group,
        persistent_max_num_tokens_per_gpu=256,
        fast_math=True,
        combine_order="rank",
        features=frozenset(),
        solution="mega_moe",
    )
    moe_process_weights(plan, experts)

    generator = torch.Generator(device="cuda").manual_seed(991)
    shared_gate_up = (torch.randn(512, 512, device="cuda", generator=generator) * 2).to(
        torch.float8_e4m3fn
    )
    shared_down = (torch.randn(512, 256, device="cuda", generator=generator) * 2).to(
        torch.float8_e4m3fn
    )
    shared_gate_up_scale = torch.randint(
        120, 123, (512, 16), dtype=torch.uint8, device="cuda", generator=generator
    )
    shared_down_scale = torch.randint(
        120, 123, (512, 8), dtype=torch.uint8, device="cuda", generator=generator
    )
    shared_reference_weights = tuple(
        tensor.clone()
        for tensor in (
            shared_gate_up,
            shared_gate_up_scale,
            shared_down,
            shared_down_scale,
        )
    )
    assert deep_gemm.fuse_deep_gemm_mxfp4_mega_moe_shared_expert(
        plan,
        experts,
        shared_gate_up,
        shared_gate_up_scale,
        shared_down,
        shared_down_scale,
    )
    assert experts._moe_backend_state.num_shared_experts == 1

    # Exercise this build's tile transitions without fixing its heuristic.
    block_ms = {
        rows: deep_gemm.get_block_m_for_mega_moe(2, 8, 256, rows, 2, "fp8xfp4")
        for rows in range(1, 257)
    }
    transitions = [
        (rows - 1, rows)
        for rows in range(2, 257)
        if block_ms[rows] != block_ms[rows - 1]
    ][:2]
    if not transitions:
        pytest.skip("installed MegaMoE has no BLOCK_M transition within capacity")

    # Each rank has its own token bucket at every replay position; rank 0 also
    # exercises an empty local shard while rank 1 remains active.
    pairs = [pair for low, high in transitions for pair in ((low, high), (high, low))]
    pairs.append((0, transitions[-1][1]))
    rows_by_rank = tuple(tuple(pair[rank] for pair in pairs) for rank in range(2))
    ref_gate_up, ref_gate_up_scale, ref_down, ref_down_scale = shared_reference_weights
    cases = []
    for index, rows in enumerate(rows_by_rank[group.rank()]):
        seed = 1000 + group.rank() * 10 + index
        generator = torch.Generator(device="cuda").manual_seed(seed)
        x = (
            torch.randn(
                rows, 512, device="cuda", dtype=torch.bfloat16, generator=generator
            )
            * 0.25
        )
        token_ids = torch.arange(rows, device="cuda")
        ids = torch.stack((token_ids % 8, (token_ids + 3) % 8), -1).int()
        scores = torch.tensor([0.3, 0.7], device="cuda").expand(rows, 2).contiguous()
        routed = experts.reference(x, ids, scores)
        xq = _fp8(x.float())
        gate, up = (
            (xq @ dequantize_fp8_groups(ref_gate_up, ref_gate_up_scale, 32).T)
            .to(torch.bfloat16)
            .float()
            .chunk(2, -1)
        )
        # DeepGEMM rounds the linear accumulators to BF16, then keeps the
        # SwiGLU result in FP32 until its per-row FP8 scale and cast.
        shared_inter = _fp8(F.silu(gate) * up)
        shared = shared_inter @ dequantize_fp8_groups(ref_down, ref_down_scale, 32).T
        expected = routed + shared

        run = partial(
            moe_apply,
            plan,
            x,
            experts,
            None,
            scores,
            ids,
            max_num_tokens_per_gpu=256,
            do_finalize=True,
            routing_staged=False,
        )
        eager = run()
        torch.cuda.synchronize()
        torch.testing.assert_close(eager.float(), expected, atol=0.002, rtol=0.02)
        graph = torch.cuda.CUDAGraph()
        dist.barrier(group=group)
        with torch.cuda.graph(graph):
            captured = run()
        # Captured graphs borrow these external input addresses. The partial
        # owns x/scores/ids until every graph has finished replaying.
        cases.append((graph, captured, eager, expected, run))

    # Replay the same fixed-capacity symmetric buffer through larger and
    # smaller local shapes without host barriers between layers/rounds.
    snapshots = []
    for case in (*cases, *reversed(cases)):
        graph, captured, eager, expected, _run = case
        graph.replay()
        snapshots.append((captured.clone(), eager, expected))
    torch.cuda.synchronize()
    for actual, eager, expected in snapshots:
        torch.testing.assert_close(actual.float(), expected, atol=0.002, rtol=0.02)
        torch.testing.assert_close(actual, eager, atol=0.002, rtol=0.02)
