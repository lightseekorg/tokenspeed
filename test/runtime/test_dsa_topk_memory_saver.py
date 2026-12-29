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

"""GPU release/resume checks for the DSA top-k persistent buffers."""

import gc
import subprocess
import sys
from functools import partial
from pathlib import Path
from test.ci_system.ci_register import register_cuda_ci

import pytest
import torch

register_cuda_ci(est_time=120, suite="runtime-1gpu")


def _ordinary_bytes() -> int:
    """Bytes held by ordinary Torch CUDA allocator segments on this device."""
    return sum(
        segment["total_size"]
        for segment in torch.cuda.memory_snapshot()
        if segment["device"] == torch.cuda.current_device()
        and tuple(segment["segment_pool_id"]) == (0, 0)
    )


def _check_workspace_survives_release() -> None:
    """Release and resume the GVR workspace and DeepGEMM cached constant buffers
    allocated under the memory saver."""
    import tokenspeed_kernel.workspace as workspace
    from tokenspeed_kernel.ops.sampling import vocab_shard_topk
    from tokenspeed_kernel.ops.tuning import kernel_warmup
    from tokenspeed_kernel.platform import ArchVersion, current_platform, pdl_enabled
    from tokenspeed_kernel.selection import select_kernel
    from tokenspeed_kernel.signature import dense_tensor_format, format_signature

    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    saver = TorchMemorySaverAdapter.create(enable=True, device="cuda")
    # What ModelExecutor registers before warmup and capture.
    workspace.set_zeroed_state_region(partial(saver.named_region, "workspace"))
    workspace.register_workspace_region(partial(saver.named_region, "workspace"))
    device = torch.device("cuda", torch.cuda.current_device())
    width, q_len_per_req, topk = 1 << 17, 1, 2048
    with saver.named_region("executor_inputs"):
        generator = torch.Generator(device="cuda").manual_seed(5)
        # Several rows of each length take GVR's multi-CTA plans, which use the
        # workspace, and the single-CTA ones.
        lengths = [width, 70_000, 9000, 3000] * 4
        seq_lens = torch.tensor(lengths, dtype=torch.int32, device="cuda")
        logits = torch.randn(len(lengths), width, device="cuda", generator=generator)
        out = torch.empty(len(lengths), topk, dtype=torch.int32, device="cuda")
        row_starts = torch.zeros_like(seq_lens)
        prefill_out = torch.empty_like(out)
        # Exercises GVR's shared workspace through the vocabulary selection path.
        shard = torch.randn(
            64, 25256, dtype=torch.bfloat16, device="cuda", generator=generator
        )
        pairs = torch.empty((64, 32), device="cuda")
        expected_ids = shard.argsort(dim=1, descending=True, stable=True)[:, :16].cpu()

    if current_platform().arch_version in (
        ArchVersion(10, 0),
        ArchVersion(10, 3),
        ArchVersion(10, 7),
    ):
        selected = select_kernel(
            "sampling",
            "vocab_shard_topk",
            format_signature(logits=dense_tensor_format(shard.dtype)),
            traits={
                "n": shard.shape[1],
                "k": 16,
                "softcap": False,
                "softcap_form": None,
                "vocab_mask": False,
                "values_out": False,
                "halo_out": False,
            },
        )
        assert selected.name == "cute_dsl_gvr_vocab_shard_topk"

    def select_vocab() -> None:
        vocab_shard_topk(
            shard,
            16,
            None,
            0,
            pairs,
            softcap=None,
            softcap_form=None,
            vocab_mask=None,
            values_out=None,
            halo_out=None,
        )
        assert torch.equal(pairs[:, 16:].long().cpu(), expected_ids)

    # First touch comes from vocabulary selection before DSA is imported, so
    # lazy workspace registration via add_state_region_setter is exercised too.
    with kernel_warmup(enabled=True):
        select_vocab()

    from tokenspeed_kernel.ops.attention.dsa import deep_gemm as dsa_deep_gemm
    from tokenspeed_kernel.ops.attention.dsa import gvr_topk

    # Exercise lazy allocation + growth of DeepGEMM persistent constant buffers.
    req_rows = dsa_deep_gemm._request_rows(16, device, 4)
    if req_rows is not None:
        req_rows = dsa_deep_gemm._request_rows(64, device, 4)
        req_rows_ptr = req_rows.data_ptr()
        want_req_rows = req_rows.cpu()
    else:
        req_rows_ptr = None
        want_req_rows = None

    from tokenspeed_kernel.ops.attention import dsa as dsa_ops

    dcp_plan = None
    multicast_ptr = None
    if current_platform().is_blackwell:
        from tokenspeed.runtime.layers.attention.backends.paged.dsa import DSABackend
        from tokenspeed.runtime.layers.attention.configs.base import AttnConfig
        from tokenspeed.runtime.layers.attention.configs.dsa import DSAConfig

        spec = DSAConfig(
            backend_name="dsa",
            num_attention_heads=96,
            num_kv_heads=1,
            head_dim=576,
            attn_tp_size=1,
            kv_lora_rank=512,
            qk_nope_head_dim=128,
            qk_rope_head_dim=64,
            v_head_dim=128,
            kv_cache_dim=576,
            scaling=192**-0.5,
            index_topk=2048,
            index_head_dim=128,
            index_n_heads=32,
            index_k_format="mxfp4",
            indexer_logits_dtype=torch.bfloat16,
        )
        config = AttnConfig(
            device="cuda",
            dtype=torch.bfloat16,
            kv_cache_dtype=torch.float8_e4m3fn,
            kv_cache_quant_method="none",
            context_len=4096,
            max_bs=2,
            max_resident_requests=2,
            components=(spec,),
            speculative_num_draft_tokens=6,
        )
        # The first eight-row KVP tile grows the buffer shared by both providers.
        small_starts = gvr_topk._zero_row_starts(4, device)
        with saver.named_region("runtime_states"):
            backend = DSABackend(config, spec, kernel_page_size=64)
            backend.init_cuda_graph_state(max_bs=2)
            pages = torch.arange(128, dtype=torch.int32, device=device).view(2, 64)
            backend.refresh_decode_metadata(2, 2, seq_lens[:2].clamp_max(4096), pages)
            table = backend.forward_decode_metadata.page_table
            token_rows = dsa_deep_gemm._logits_block_table(table, 6)
            assert token_rows.data_ptr() == table.data_ptr()
            table_ptr = table.data_ptr()
            expected_pages = pages.cpu()
            dcp_q = torch.zeros(8, 32, 128, device=device, dtype=torch.bfloat16)
            dcp_weights = torch.ones(8, 32, device=device)
            dcp_cache = torch.zeros(3 * 64, 132, device=device, dtype=torch.uint8)
            dcp_cache.view(3, 64 * 132)[:, 64 * 128 :] = 127
            dcp_table = torch.full((2, 8), -1, device=device, dtype=torch.int32)
            dcp_table[:, 0] = torch.tensor([1, 2], device=device)
            dcp_requests = torch.arange(8, device=device, dtype=torch.int32) // 4
            dcp_lengths = torch.tensor(
                [61, 62, 63, 64] * 2, device=device, dtype=torch.int32
            )
            candidates = dsa_ops.DSAIndexCandidatePages.for_decode(
                dcp_table, dcp_requests, dcp_lengths, query_group_size=4, page_size=64
            )

            # 16 heads select DeepGEMM and 32 select the TRT-LLM paged scorer.
            def prepare(heads):
                return dsa_ops.plan_dsa_decode_index_candidates(
                    dcp_q[:, :heads],
                    dcp_weights[:, :heads],
                    dcp_cache,
                    candidates,
                    page_size=64,
                    topk=512,
                    index_k_format="fp8_scaled",
                    logits_dtype=torch.float32,
                )

            dcp_plan = prepare(16)
            decode_plan = prepare(32)
            _, dcp_schedule = dcp_plan.schedule
            decode_schedule = decode_plan.schedule
            if current_platform().arch_version == ArchVersion(10, 3):
                from tokenspeed_kernel.ops.attention.dsa._cute_dsl.multicast import (
                    _multicast_mqa_plan,
                )

                dg = dsa_deep_gemm.deep_gemm
                budget = dg.get_num_sms()
                with _multicast_mqa_plan(decode_plan) as (rows, plan):
                    expected_sms = 144 if budget == 152 else budget
                    assert dg.get_num_sms() == expected_sms
                    assert rows is candidates.scoring_lengths
                    assert plan.shape == (expected_sms + 1, 2)
                    multicast_ptr = plan.data_ptr()
                    expected_multicast = plan.cpu()
                assert dg.get_num_sms() == budget
                assert dcp_schedule.shape == (budget + 1, 2)

    def select_dcp():
        if dcp_plan is None:
            return
        # Prefill first uses four zero starts, then DCP grows the buffer to eight.
        prefill, lens = dsa_ops.dsa_prefill_topk(
            dcp_q[:4],
            dcp_weights[:4],
            torch.arange(64, 128, device=device),
            row_starts[:4],
            dcp_lengths[:4],
            index_k_cache=dcp_cache,
            page_size=64,
            topk=512,
            softmax_scale=1.0,
            candidate_lens_cpu=torch.tensor([61, 62, 63, 64]),
            batch_invariant=False,
            slot_order="selection",
            logits_dtype=torch.float32,
            solution="deep_gemm",
        )
        assert torch.equal(lens, dcp_lengths[:4])
        assert torch.equal(prefill[-1, :64].sort().values.cpu(), torch.arange(64))
        positions, scores = dsa_ops.dsa_index_candidates(
            dcp_q[:, :16],
            dcp_weights[:, :16],
            dcp_cache,
            dcp_table,
            dcp_requests,
            dcp_lengths,
            logits_dtype=torch.float32,
            page_size=64,
            topk=512,
            softmax_scale=1.0,
            initial_tokens=0,
            local_tokens=0,
            solution="deep_gemm",
            plan=dcp_plan,
        )
        decode_positions, decode_scores = dsa_ops.dsa_index_candidates(
            dcp_q,
            dcp_weights,
            dcp_cache,
            dcp_table,
            dcp_requests,
            dcp_lengths,
            plan=decode_plan,
            logits_dtype=torch.float32,
            page_size=64,
            topk=512,
            softmax_scale=1.0,
            initial_tokens=0,
            local_tokens=0,
            solution="trtllm_cutedsl",
        )
        assert torch.equal(
            positions.sort(dim=1).values, decode_positions.sort(dim=1).values
        )
        assert torch.equal(scores.sort(dim=1).values, decode_scores.sort(dim=1).values)
        for row, length in enumerate([61, 62, 63, 64] * 2):
            live = positions[row] >= 0
            assert torch.equal(
                positions[row][live].sort().values.cpu(),
                torch.arange(length, dtype=torch.int32),
            )
            assert (scores[row][live] == 0).all()

    if dcp_plan is not None:
        dcp_plan_ptr = dcp_schedule.data_ptr()
        expected_dcp_plan = dcp_schedule.cpu()
        decode_ptr = decode_schedule.data_ptr()
        expected_decode = decode_schedule.cpu()

    def select() -> torch.Tensor:
        select_vocab()
        select_dcp()
        if dcp_plan is not None:
            assert dcp_schedule.data_ptr() == dcp_plan_ptr
            assert torch.equal(dcp_schedule.cpu(), expected_dcp_plan)
            assert decode_schedule.data_ptr() == decode_ptr
            assert torch.equal(decode_schedule.cpu(), expected_decode)
        if multicast_ptr is not None:
            with _multicast_mqa_plan(decode_plan) as (_, plan):
                assert plan.data_ptr() == multicast_ptr
                assert torch.equal(plan.cpu(), expected_multicast)
            assert dg.get_num_sms() == budget
        # Rows [0, length) select the same keys as the decode rows.
        gvr_topk.gvr_prefill_topk(
            logits,
            row_starts,
            seq_lens,
            max_row_keys=width,
            out=prefill_out,
            deterministic=False,
        )
        gvr_topk.gvr_decode_topk(
            logits,
            seq_lens,
            q_len_per_req=q_len_per_req,
            max_seq_len=width,
            out=out,
            deterministic=False,
        )
        expected = torch.stack((prefill_out, out)).sort(dim=2).values.cpu()
        gvr_topk.gvr_decode_topk(
            logits,
            seq_lens,
            q_len_per_req=q_len_per_req,
            max_seq_len=width,
            out=out,
            deterministic=True,
        )
        assert torch.equal(out.cpu(), expected[0])
        return expected

    # Warmup has no explicit CUDA ordinal; selection gets one from the logits.
    # Both must use the same workspace in the memory saver's region.
    with kernel_warmup(enabled=True):
        gvr_topk.warmup_gvr_prefill_topk(
            topk,
            logits.dtype,
            torch.device("cuda"),
            pdl=pdl_enabled(),
            deterministic=False,
        )
        expected = select()
    if dcp_plan is not None:
        starts_ptr = gvr_topk._zero_row_starts(4, device).data_ptr()
        assert starts_ptr != small_starts.data_ptr()
        assert gvr_topk._zero_row_starts(8, device).data_ptr() == starts_ptr
    for row, length in enumerate(lengths):
        want = logits[row, :length].topk(topk).indices.sort().values.cpu()
        assert torch.equal(expected[0, row], want.to(torch.int32)), row
        assert torch.equal(expected[1, row], want.to(torch.int32)), row
    try:
        for _ in range(3):
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            saver.pause()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            ordinary_bytes = _ordinary_bytes()
            assert ordinary_bytes == 0, ordinary_bytes
            saver.resume()
            if dcp_plan is not None:
                assert token_rows.data_ptr() == table.data_ptr() == table_ptr
                assert torch.equal(token_rows[::6, :64].cpu(), expected_pages)
                starts = gvr_topk._zero_row_starts(8, device)
                assert starts.data_ptr() == starts_ptr
                assert not starts.any()
                assert not small_starts.any()
            # A workspace that lost its zeros miscounts the multi-CTA rows.
            assert torch.equal(select(), expected)
            if req_rows_ptr is not None:
                resumed_rows = dsa_deep_gemm._request_rows(64, device, 4)
                assert resumed_rows is not None
                assert resumed_rows.data_ptr() == req_rows_ptr
                assert torch.equal(resumed_rows.cpu(), want_req_rows)
    finally:
        workspace.register_workspace_region(None)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires native CUDA VMM memory-saver hooks",
)
def test_topk_workspace_survives_release() -> None:
    memory_saver = pytest.importorskip("torch_memory_saver")
    from tokenspeed_kernel.ops.attention.dsa import gvr_topk

    if not gvr_topk.has_gvr_topk():
        pytest.skip("GVR top-k runs on SM 10.0, 10.3 and 10.7")
    # Preload hooks must be installed before CUDA initializes in the child.
    with memory_saver.configure_subprocess():
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from test.runtime.test_dsa_topk_memory_saver import "
                "_check_workspace_survives_release; "
                "_check_workspace_survives_release()",
            ],
            cwd=Path(__file__).resolve().parents[2],
            check=True,
            timeout=600,
        )


_DECODE_ROWS, _DECODE_TOPK, _DECODE_Q_LEN = 288, 2048, 6


def _decode_round(layer, extend_rows: int, requests: int):
    """One decode (no extend rows) or mixed round's decode top-k."""
    from types import SimpleNamespace

    from tokenspeed.runtime.models import glm5

    seq_lens = torch.full((requests,), 4096, dtype=torch.int32, device="cuda")
    rows = extend_rows + requests * _DECODE_Q_LEN
    metadata = SimpleNamespace(
        _dsa_seq_lens_2d=seq_lens.repeat_interleave(_DECODE_Q_LEN).unsqueeze(1),
        _dsa_plan=None,
    )
    ctx = SimpleNamespace(
        attn_backend=SimpleNamespace(
            forward_decode_metadata=metadata, cache_placement=lambda layer: None
        ),
        token_to_kv_pool=SimpleNamespace(
            get_index_k_buffer=lambda layer_id: torch.zeros(
                64, 132, dtype=torch.uint8, device="cuda"
            )
        ),
        num_extends=int(extend_rows > 0),
    )
    output = glm5.GlmDsaIndexerOutput(
        query=torch.zeros(rows, 4, 128, dtype=torch.bfloat16, device="cuda"),
        key=torch.empty(0, device="cuda"),
        weights=torch.zeros(rows, 4, device="cuda"),
    )
    return layer._compute_decode_topk_indices_portable(
        indexer_output=output,
        ctx=ctx,
        seq_lens=seq_lens,
        page_table=torch.zeros((requests, 64), dtype=torch.int32, device="cuda"),
        q_len_per_req=_DECODE_Q_LEN,
        decode_start=extend_rows,
        num_decode_tokens=requests * _DECODE_Q_LEN,
        topk=_DECODE_TOPK,
    )


def _check_decode_topk_workspaces_survive_release() -> None:
    """Release and resume the decode top-k selections a DSA layer reserves
    before its first forward. Decode rounds and mixed rounds whose extend and
    decode rows grow all select into the reserved rows: no ordinary segment,
    the same storage, and the selections restored."""
    from types import SimpleNamespace

    from tokenspeed.runtime.models import glm5
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    written = [0]

    def select(q, weights, seq_lens, page_table, *, out, lens_out, **kwargs):
        out.fill_(written[0])
        lens_out.fill_(written[0])

    # The selection kernel, which needs a real plan; the test is about storage.
    glm5.dsa_decode_topk = select
    saver = TorchMemorySaverAdapter.create(enable=True, device="cuda")
    layer = object.__new__(glm5.GlmDsaSparseAttentionMixin)
    layer.index_topk = _DECODE_TOPK
    layer.indexer_logits_dtype = torch.float32
    layer.attn_mqa = SimpleNamespace(layer_id=3)
    layer.indexer = SimpleNamespace(weights_softmax_scale=0.25)
    layer._decode_topk_indices_buffer = None
    layer._decode_topk_lens_buffer = None
    device = torch.device("cuda", torch.cuda.current_device())
    # As startup reserves it, before cache planning.
    with saver.named_region("runtime_states"):
        nbytes = layer.reserve_decode_topk_workspace(_DECODE_ROWS, device)
    assert nbytes == _DECODE_ROWS * (_DECODE_TOPK + 1) * 4
    reserved = (layer._decode_topk_indices_buffer, layer._decode_topk_lens_buffer)
    pointers = tuple(tensor.data_ptr() for tensor in reserved)
    # A decode round, then mixed rounds whose extend and decode rows grow.
    rounds = ((0, 8), (8192, 2), (4096, 47), (8192, 48))
    for cycle, (extend_rows, requests) in enumerate(rounds, start=1):
        written[0] = cycle
        record = _decode_round(layer, extend_rows, requests)
        rows = requests * _DECODE_Q_LEN
        assert record.row_start == extend_rows
        assert record.topk_indices.data_ptr() == pointers[0]
        assert record.topk_lens.data_ptr() == pointers[1]
        del record
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        saver.pause()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        ordinary_bytes = _ordinary_bytes()
        assert ordinary_bytes == 0, ordinary_bytes
        saver.resume()
        assert tuple(tensor.data_ptr() for tensor in reserved) == pointers
        assert bool((reserved[0][:rows] == cycle).all())
        assert bool((reserved[1][:rows] == cycle).all())


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires native CUDA VMM memory-saver hooks",
)
def test_decode_topk_workspaces_survive_release() -> None:
    memory_saver = pytest.importorskip("torch_memory_saver")
    # Preload hooks must be installed before CUDA initializes in the child.
    with memory_saver.configure_subprocess():
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from test.runtime.test_dsa_topk_memory_saver import "
                "_check_decode_topk_workspaces_survive_release; "
                "_check_decode_topk_workspaces_survive_release()",
            ],
            cwd=Path(__file__).resolve().parents[2],
            check=True,
            timeout=600,
        )
