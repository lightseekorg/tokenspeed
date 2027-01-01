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

"""Exercise TokenSpeed allocation owners with the standalone saver on an NPU."""

import os

import pytest


@pytest.mark.skipif(
    os.environ.get("RUN_NPU_MEMORY_SAVER_TESTS") != "1",
    reason="requires RUN_NPU_MEMORY_SAVER_TESTS=1 and an exclusively assigned NPU",
)
@pytest.mark.parametrize("graph_policy", ["discard", "cpu_backup"])
def test_runtime_owners_survive_memory_release(graph_policy):
    import torch

    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("requires an NPU")
    pytest.importorskip("torch_npu_memory_saver")

    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
        initialize_communication,
    )

    torch.npu.set_device(0)
    saver = TorchMemorySaverAdapter.create(enable=True, device="npu")
    workspace_saver = TorchMemorySaverAdapter.create(enable=True, device="npu")
    communication = []
    model = torch.nn.Module()
    with saver.region(tag="weights", enable_cpu_backup=False):
        model.weight = torch.nn.Parameter(torch.ones(128, device="npu"))
    with saver.region(tag="kv_cache", enable_cpu_backup=False):
        kv = torch.zeros(128, device="npu")
    with saver.named_region("attention_state"):
        constant = torch.full((128,), 7.0, device="npu")
        with workspace_saver.named_region("workspace"):
            workspace = torch.full((128,), 3.0, device="npu")
            initialize_communication(
                lambda: communication.append(torch.full((128,), 11.0, device="npu"))
            )
        assert communication == []
    (comm_buffer,) = communication

    graph = torch.npu.NPUGraph()
    inputs = torch.arange(128, device="npu", dtype=torch.float32)
    expected = torch.arange(128, dtype=torch.float32).square() + 10
    for _ in range(3):
        inputs * inputs + constant + workspace
    torch.npu.synchronize()

    try:
        with saver.npu_graph(
            graph,
            pool=None,
            stream=torch.npu.Stream(),
            tag="acl_graph",
            policy=graph_policy,
            pool_scope="decode",
            auto_dispatch_capture=True,
        ):
            output = inputs * inputs + constant + workspace
        saver.validate_startup(
            models=[("target", model)], kv_regions={"arena": kv}, graphs=[graph]
        )
        model.unmanaged = torch.nn.Parameter(torch.ones(128, device="npu"))
        with pytest.raises(RuntimeError, match="target.unmanaged.*bypassed"):
            saver.validate_startup(
                models=[("target", model)], kv_regions={"arena": kv}, graphs=[graph]
            )
        del model.unmanaged

        graph.replay()
        torch.npu.synchronize()
        torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)
        tensors = (constant, workspace, output)
        addresses = [tensor.data_ptr() for tensor in tensors]
        output_ptr = output.data_ptr()
        for _ in range(3):
            saver.pause("acl_graph")
            # The saver can retain pools from earlier captures in this process.
            (output_block,) = [
                block
                for block in saver.stats()["blocks"]
                if 0 <= output_ptr - int(block["ptr"], 16) < block["aligned_bytes"]
            ]
            assert output_block["tag"] == "acl_graph"
            assert not output_block["mapped"] and not output_block["physical_live"]
            assert output_block["backup_valid"] == (graph_policy == "cpu_backup")
            saver.pause("kv_cache")
            saver.pause("weights")
            torch.testing.assert_close(comm_buffer.cpu(), torch.full((128,), 11.0))
            saver.resume("weights")
            saver.resume("acl_graph")
            if graph_policy == "cpu_backup":
                # Check restored bytes before replay can regenerate the output.
                torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)
            torch.testing.assert_close(constant.cpu(), torch.full((128,), 7.0))
            torch.testing.assert_close(workspace.cpu(), torch.full((128,), 3.0))
            saver.resume("kv_cache")
            graph.replay()
            torch.npu.synchronize()
            assert [tensor.data_ptr() for tensor in tensors] == addresses
            torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)
    finally:
        saver.resume()
        graph.reset()
        torch.npu.synchronize()


@pytest.mark.skipif(
    os.environ.get("RUN_NPU_MEMORY_SAVER_TESTS") != "1",
    reason="requires RUN_NPU_MEMORY_SAVER_TESTS=1 and an exclusively assigned NPU",
)
def test_moe_workspace_uses_ascend_pool(monkeypatch):
    import torch

    pytest.importorskip("torch_npu")
    from tokenspeed.runtime.layers.moe.expert import MoELayer
    from tokenspeed.runtime.utils.env import global_server_args_dict
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    torch.npu.set_device(0)
    monkeypatch.setitem(global_server_args_dict, "enable_memory_saver", True)
    monkeypatch.setitem(global_server_args_dict, "device", "npu")
    saver = TorchMemorySaverAdapter.create(enable=True, device="npu")

    def prepare_input_buffers(plan, layer):
        # Supply a minimal kernel plan with the same four-view factory as MegaMoE.
        storage = torch.arange(32, dtype=torch.float32, device="npu").view(4, 8)
        return lambda rows, capacity: tuple(row[:rows] for row in storage)

    experts = MoELayer.__new__(MoELayer)
    torch.nn.Module.__init__(experts)
    experts.plan = {"prepare_input_buffers": prepare_input_buffers}
    experts._input_buffer_factory = None
    views = experts.input_buffers(4, 8)
    ptr = views[0].untyped_storage().data_ptr()

    def backing():
        return next(
            b
            for b in saver.stats()["blocks"]
            if 0 <= ptr - int(b["ptr"], 16) < b["aligned_bytes"]
        )

    expected = torch.stack([v.cpu() for v in views])
    assert backing()["policy"] == "backup"
    assert backing()["tag"] == "weights"
    try:
        saver.pause("weights")
        assert not backing()["mapped"] and backing()["backup_valid"]
        saver.resume("weights")
        result = experts.input_buffers(4, 8)
        assert result[0].untyped_storage().data_ptr() == ptr
        torch.testing.assert_close(torch.stack([v.cpu() for v in result]), expected)
    finally:
        saver.resume("weights")


@pytest.mark.skipif(
    os.environ.get("RUN_NPU_MEMORY_SAVER_TESTS") != "1",
    reason="requires RUN_NPU_MEMORY_SAVER_TESTS=1 and an exclusively assigned NPU",
)
def test_npu_host_transfer_staging_uses_discardable_kv_pool():
    import torch

    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("requires an NPU")
    pytest.importorskip("torch_npu_memory_saver")

    from tokenspeed_kernel.ops.kvcache import host_transfer

    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    torch.npu.set_device(0)
    saver = TorchMemorySaverAdapter.create(enable=True, device="npu")
    payload = 4096
    with saver.region(tag="kv_cache", enable_cpu_backup=False):
        device_buf = torch.zeros(payload * 4, dtype=torch.uint8, device="npu")
    with saver.named_region("cache_transfer"):
        geometry = host_transfer.build_host_transfer_geometry(
            rows=((0, 0, 0, payload, payload, 0, 1, payload),),
            layer_slices=((0, 1),),
            group_packing=(1,),
            host_group_packing=(1,),
            host_lcm_block_bytes=payload,
            num_host_lcm_blocks=2,
            num_device_lcm_blocks=3,
            num_device_buffers=1,
        ).bind(device_buf.device, non_blocking=False)

    def _alloc_staging(nbytes: int, target_device: torch.device) -> torch.Tensor:
        with saver.region(tag="kv_cache", enable_cpu_backup=False):
            return torch.empty(nbytes, dtype=torch.uint8, device=target_device)

    staging = host_transfer.StagingBuffer(allocator=_alloc_staging, default_bytes=65536)
    staging_ptr = staging.acquire(payload, device_buf.device).data_ptr()
    host = torch.zeros(payload * 2, dtype=torch.uint8, pin_memory=True)
    workspace = host_transfer.HostTransferWorkspace()
    workspace.bind_staging_buffer(staging)
    stream = torch.npu.Stream()
    with torch.npu.stream(stream), saver.named_region("cache_transfer"):
        workspace.prepare_backend((device_buf,), host, backend="auto")
    stream.synchronize()

    try:
        for cycle in range(2):
            saver.pause("kv_cache")
            matching = [
                block
                for block in saver.stats()["blocks"]
                if 0 <= staging_ptr - int(block["ptr"], 16) < block["aligned_bytes"]
            ]
            assert len(matching) == 1
            assert matching[0]["tag"] == "kv_cache"
            assert not matching[0]["mapped"] and not matching[0]["physical_live"]
            assert not matching[0]["backup_valid"]
            saver.resume("kv_cache")

            pattern = (
                torch.arange(payload, dtype=torch.int64)
                .add(cycle * 37 + 1)
                .remainder(251)
                .to(torch.uint8)
            )
            num_blocks, _ = workspace.load_block_transfers(
                ((0, 1, 1),), geometry=geometry
            )
            with torch.npu.stream(stream):
                device_buf[payload : 2 * payload].copy_(pattern, non_blocking=False)
                with saver.named_region("cache_transfer"):
                    workspace.commit_block_transfers(
                        num_blocks, device_buf.device, non_blocking=True
                    )
            host_transfer.transfer_cache_blocks(
                "d2h",
                (device_buf,),
                host,
                geometry,
                workspace,
                stream,
                num_blocks=num_blocks,
                geometry_offset=0,
                num_geometry_rows=1,
                backend="auto",
                grid_cap=None,
                layer_ready_flags=None,
            )
            with torch.npu.stream(stream):
                device_buf[payload : 2 * payload].zero_()
            host_transfer.transfer_cache_blocks(
                "h2d",
                (device_buf,),
                host,
                geometry,
                workspace,
                stream,
                num_blocks=num_blocks,
                geometry_offset=0,
                num_geometry_rows=1,
                backend="auto",
                grid_cap=None,
                layer_ready_flags=None,
            )
            stream.synchronize()
            assert torch.equal(host[:payload], pattern)
            assert torch.equal(device_buf[payload : 2 * payload].cpu(), pattern)
    finally:
        saver.resume("kv_cache")


@pytest.mark.skipif(
    os.environ.get("RUN_NPU_MEMORY_SAVER_TESTS") != "1",
    reason="requires an exclusively assigned NPU",
)
def test_v41_joined_query_weights_release_and_resume():
    import torch

    pytest.importorskip("torch_npu")
    pytest.importorskip("torch_npu_memory_saver")
    from tokenspeed_kernel.ops.gemm import dsv4_linear_fp32, fp8_projection

    from tokenspeed.runtime.models.deepseek_v41 import (
        _join_projection_rows,
        _pack_query_weight_scales,
    )
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    torch.npu.set_device(0)
    saver = TorchMemorySaverAdapter.create(enable=True, device="npu")
    width = 128
    with saver.region(tag="weights", enable_cpu_backup=True):
        weights, scales = [], []
        for sign in (1, -1):
            weights.append(
                torch.nn.Parameter(
                    (sign * torch.eye(width)).to(torch.float8_e4m3fn).npu(),
                    requires_grad=False,
                )
            )
            scales.append(
                torch.nn.Parameter(
                    torch.full(
                        (width, width // 32), 127, dtype=torch.uint8, device="npu"
                    ),
                    requires_grad=False,
                )
            )
        weight = _join_projection_rows(*weights, None)
        scale = _pack_query_weight_scales(scales, None)
        bf16_params = [
            torch.nn.Parameter(
                (sign * torch.eye(width)).bfloat16().npu(), requires_grad=False
            )
            for sign in (1, -1)
        ]
        compressor = _join_projection_rows(*bf16_params, None)
    bf16_input = torch.arange(width, dtype=torch.bfloat16).repeat(3, 1)
    bf16_device_input = bf16_input.npu()
    bf16_expected = torch.cat((bf16_input, -bf16_input), dim=1).float()
    values = torch.ones((3, width), dtype=torch.float8_e4m3fn, device="cpu").npu()
    activation_scale = torch.full(
        (3, width // 64), 0x7F7F, dtype=torch.int16, device="npu"
    )
    expected = torch.cat(
        (torch.ones((3, width)), -torch.ones((3, width))), dim=-1
    ).bfloat16()
    ptrs = (weight.data_ptr(), scale.data_ptr(), compressor.data_ptr())
    for _ in range(3):
        result = fp8_projection(values, activation_scale, weight, scale, None)
        torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
        actual = dsv4_linear_fp32(bf16_device_input, compressor)
        torch.testing.assert_close(actual.cpu(), bf16_expected, rtol=0, atol=0)
        assert bf16_params[1].data_ptr() == compressor[width:].data_ptr()
        del result, actual
        torch.npu.synchronize()
        try:
            saver.pause("weights")
            blocks = saver.stats()["blocks"]
            for ptr in ptrs:
                (block,) = [
                    b
                    for b in blocks
                    if 0 <= ptr - int(b["ptr"], 16) < b["aligned_bytes"]
                ]
                assert block["tag"] == "weights" and block["backup_valid"]
                assert not block["mapped"] and not block["physical_live"]
        finally:
            saver.resume("weights")
        assert (weight.data_ptr(), scale.data_ptr(), compressor.data_ptr()) == ptrs
        torch.testing.assert_close(
            weights[1].view(torch.uint8).cpu(),
            (-torch.eye(width)).to(torch.float8_e4m3fn).view(torch.uint8),
            rtol=0,
            atol=0,
        )


@pytest.mark.skipif(
    os.environ.get("RUN_NPU_MEMORY_SAVER_TESTS") != "1",
    reason="requires RUN_NPU_MEMORY_SAVER_TESTS=1 and an exclusively assigned NPU",
)
def test_v41_prefill_rope_table_survives_weight_release(monkeypatch):
    import torch

    pytest.importorskip("torch_npu")
    pytest.importorskip("torch_npu_memory_saver")
    from tokenspeed.runtime.configs.deepseek_v41_config import DeepseekV41TextConfig
    from tokenspeed.runtime.models.deepseek_v41 import DeepseekV41RotaryEmbedding
    from tokenspeed.runtime.utils.env import global_server_args_dict
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    device = torch.device("npu", 0)
    torch.npu.set_device(device)
    monkeypatch.setitem(global_server_args_dict, "enable_memory_saver", True)
    saver = TorchMemorySaverAdapter.create(enable=True, device=device.type)
    config = DeepseekV41TextConfig(
        max_position_embeddings=129, qk_rope_head_dim=64, rope_theta=10000.0
    )
    rope = DeepseekV41RotaryEmbedding(config, compress_ratio=0)
    table = rope.prepare_prefill_table(device)
    second = DeepseekV41RotaryEmbedding(config, compress_ratio=0)
    address = table.data_ptr()
    assert second.prepare_prefill_table(device).data_ptr() == address
    expected = table.cpu()
    try:
        for _ in range(2):
            saver.pause("weights")
            (block,) = (
                block
                for block in saver.stats()["blocks"]
                if 0 <= address - int(block["ptr"], 16) < block["aligned_bytes"]
            )
            assert block["backup_valid"] and not block["physical_live"]
            saver.resume("weights")
            assert table.data_ptr() == address
            torch.testing.assert_close(table.cpu(), expected, rtol=0, atol=0)
    finally:
        saver.resume()


@pytest.mark.skipif(
    os.environ.get("RUN_NPU_MEMORY_SAVER_TESTS") != "1",
    reason="requires RUN_NPU_MEMORY_SAVER_TESTS=1 and an exclusively assigned NPU",
)
@pytest.mark.parametrize("groups", [1, 2])
def test_output_projection_scales_refresh_and_resume(monkeypatch, groups):
    import torch
    from tokenspeed_kernel.ops.gemm import (
        fp8_projection,
        grouped_fp8_projection,
        prepare_fp8_projection,
        prepare_grouped_fp8_projection,
        quantize_grouped_fp8_projection_input,
    )

    pytest.importorskip("torch_npu_memory_saver")
    from tokenspeed.runtime.models.deepseek_v41 import (
        _refresh_output_projection_scales,
        global_server_args_dict,
    )
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    monkeypatch.setitem(global_server_args_dict, "enable_memory_saver", True)
    torch.npu.set_device(0)
    saver = TorchMemorySaverAdapter.create(enable=True, device="npu")
    width = 256
    weight = torch.eye(width).repeat(groups, 1).to(torch.float8_e4m3fn).npu()
    raw = torch.empty((groups * width, width // 32), dtype=torch.uint8, device="npu")
    codes, scales = quantize_grouped_fp8_projection_input(
        torch.ones((3, groups, width), dtype=torch.bfloat16, device="npu")
    )
    if groups == 1:
        view = prepare_fp8_projection(weight, raw)

        def project(sf):
            return fp8_projection(codes[:, 0], scales[:, 0], weight, sf, None)

    else:
        view = prepare_grouped_fp8_projection(weight, raw, groups)

        def project(sf):
            return grouped_fp8_projection(
                codes, scales, weight.view(groups, width, width), sf, None
            )

    rows = torch.arange(raw.size(0))[:, None]
    cols = torch.arange(raw.size(1))[None, :]
    cached = None
    ptr = None
    for update in range(2):
        raw.copy_((125 + (rows + 2 * cols + update) % 5).to(torch.uint8))
        cached = _refresh_output_projection_scales(view, cached)
        if ptr is not None:
            assert cached.data_ptr() == ptr
        ptr = cached.data_ptr()
        expected = project(view).cpu()
        saver.pause("weights")
        try:
            entry = next(
                b
                for b in saver.stats()["blocks"]
                if 0 <= ptr - int(b["ptr"], 16) < b["aligned_bytes"]
            )
            assert entry["tag"] == "weights" and entry["backup_valid"]
            assert not entry["mapped"] and not entry["physical_live"]
        finally:
            saver.resume("weights")
        assert cached.data_ptr() == ptr
        torch.testing.assert_close(cached.cpu(), view.cpu(), rtol=0, atol=0)
        torch.testing.assert_close(project(cached).cpu(), expected, rtol=0, atol=0)


@pytest.mark.skipif(
    os.environ.get("RUN_NPU_MEMORY_SAVER_TESTS") != "1",
    reason="requires RUN_NPU_MEMORY_SAVER_TESTS=1 and an exclusively assigned NPU",
)
@pytest.mark.parametrize("policy", ["discard", "cpu_backup"])
def test_deepinfer_packed_verify_survives_graph_and_weight_release(policy):
    import torch

    pytest.importorskip("torch_npu")
    pytest.importorskip("torch_npu_memory_saver")
    if not torch.npu.is_available():
        pytest.skip("requires an NPU")
    from test.runtime.sampling.test_deepinfer import _backend, _info, _scores, _state

    from tokenspeed_kernel.ops.attention.dsv41 import verify_layout

    from tokenspeed.runtime.layers.logits_processor_output import LogitsProcessorOutput
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    torch.npu.set_device(0)
    saver = TorchMemorySaverAdapter.create(enable=True, device="npu")
    with saver.named_region("runtime_states"):
        backend = _backend("npu", "null", 4, logprobs=False)
        info = _info("npu", [1, 2], [23, 19])
        info.draft_probs = _state("npu", 4).draft_probs
        info.draft_probs.zero_()
        info.draft_probs[:, :-1, 0] = 1
        history = torch.zeros(2, 3, device="npu")
        rows = torch.empty(5, dtype=torch.int64, device="npu")
        indptr = torch.empty(3, dtype=torch.int64, device="npu")
        counts = torch.empty(2, dtype=torch.int64, device="npu")
        valid = torch.empty((), dtype=torch.bool, device="npu")
        window = torch.zeros(2, 4, dtype=torch.int32, device="npu")
        logits = _scores("npu", 5, [0.0])
    backend.prepare_step([1, 2], [1, 2], [SamplingParams(seed=i) for i in (21, 43)], 4)

    def layout():
        verify_layout(
            history,
            query_capacity=5,
            rows_out=rows,
            indptr_out=indptr,
            counts_out=counts,
            valid_out=valid,
            latest_scores=None,
            request_slots=None,
            active_count=None,
        )

    def verify():
        return backend.verify(
            LogitsProcessorOutput(logits),
            info,
            window,
            tree=None,
            query_start_loc=indptr,
        )

    stream = torch.npu.Stream()
    decode, allocation = torch.npu.NPUGraph(), torch.npu.NPUGraph()
    for _ in range(3):
        layout()
        verify()
    torch.npu.synchronize()
    try:
        with saver.npu_graph(
            decode,
            pool=None,
            stream=stream,
            tag="acl_graph",
            policy=policy,
            pool_scope="decode",
            auto_dispatch_capture=True,
        ):
            tokens, lengths = verify()
        with saver.npu_graph(
            allocation,
            pool=decode.pool(),
            stream=stream,
            tag="acl_graph",
            policy=policy,
            pool_scope="decode",
            auto_dispatch_capture=False,
        ):
            layout()
        tensors = (history, indptr, rows, info.draft_probs, tokens, lengths)
        addresses = [t.data_ptr() for t in tensors]
        for winner in range(2):
            history.fill_(-12)
            history[winner].fill_(12)
            torch.npu.synchronize()
            saver.pause("acl_graph")
            saver.pause("weights")
            for block in saver.stats()["blocks"]:
                if block["tag"] in ("weights", "acl_graph"):
                    assert not block["physical_live"]
            saver.resume("weights")
            saver.resume("acl_graph")
            allocation.replay()
            decode.replay()
            torch.npu.synchronize()
            assert [t.data_ptr() for t in tensors] == addresses
            assert lengths.tolist() == ([4, 1] if winner == 0 else [1, 4])
            assert valid.item() and not tokens.any()
    finally:
        saver.resume()
        allocation.reset()
        decode.reset()
        torch.npu.synchronize()
