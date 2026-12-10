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

"""GPU release/resume checks for the hyper-connection mix's persistent workspaces."""

import subprocess
import sys
from pathlib import Path
from test.ci_system.ci_register import register_cuda_ci
from test.runtime.memory_saver_gpu import (
    ordinary_bytes,
    run_in_saver_child,
    segment_pools,
)

import pytest
import torch

register_cuda_ci(
    est_time=30, suite="runtime-1gpu", exclusive_gpu="measures device-wide free memory"
)


def _check_mix_workspaces_survive_release(
    hc_count: int,
    hidden_size: int,
    lowrank: int,
    phases: tuple[tuple[int, bool, bool], ...],
) -> None:
    """Release and resume eager-grown and warmed fused mix workspaces on CUDA."""
    from tokenspeed_kernel.ops.residual import cute_fused
    from tokenspeed_kernel.ops.tuning import kernel_warmup
    from tokenspeed_kernel.platform import ArchVersion, current_platform
    from tokenspeed_kernel.selection import kernel_override

    from tokenspeed.runtime.layers.hyperconnection import (
        GatedResidualSimple,
        HyperConnectionConfig,
        register_workspace_region,
    )
    from tokenspeed.runtime.utils.env import global_server_args_dict
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    global_server_args_dict["enable_memory_saver"] = True
    saver = TorchMemorySaverAdapter.create(enable=True, device="cuda")
    # The executor registers the process's workspace region through the same call.
    register_workspace_region(saver)
    config = HyperConnectionConfig(
        hc_count=hc_count, hidden_size=hidden_size, hc_lowrank=lowrank
    )
    wide = hc_count * hidden_size
    projection_rows = lowrank + hc_count
    # Backed-up weights let resumed forwards reuse the loaded parameters.
    with saver.region(tag="weights", enable_cpu_backup=True), torch.device("cuda"):
        mixer = GatedResidualSimple(config).to(torch.bfloat16)
        generator = torch.Generator(device="cuda").manual_seed(83)
        projection = (
            torch.randn(
                projection_rows, wide, dtype=torch.bfloat16, generator=generator
            )
            * 0.01
        )
        up = (
            torch.randn(wide, lowrank, dtype=torch.bfloat16, generator=generator) * 0.01
        )
        param = mixer.mix_inject_proj.weight
        param.weight_loader(param, projection[:lowrank], "mix")
        param.weight_loader(param, projection[lowrank:], "inject")
        up_param = mixer.input_mix_weight_up.weight
        up_param.weight_loader(up_param, up)
        del projection, up
    with saver.named_region("executor_inputs"):
        hyper_input = torch.randn(
            256, wide, dtype=torch.bfloat16, device="cuda", generator=generator
        )
    with saver.named_region("workspace"):
        probe = torch.empty(1, device="cuda")
    # The pool that named workspace allocations land in.
    workspace_pools = segment_pools([probe.data_ptr()])

    @torch.inference_mode()
    def forward(rows: int, warm: bool) -> tuple[torch.Tensor, torch.Tensor]:
        fused = "cute_fused_hyperconnection_mix"
        with kernel_override("residual", "hyperconnection_mix", fused):
            with kernel_warmup(enabled=warm):
                mixed, residuals = mixer.mix(hyper_input[:rows], normalized=None)
        return mixed.cpu(), residuals[2].cpu()

    sm107_qwen = (hc_count, hidden_size, lowrank) == (4, 2560, 320) and (
        current_platform().arch_version == ArchVersion(10, 7)
    )
    streaming = cute_fused._SM107_HC_STREAM_GROUPS
    dims = (hc_count, hidden_size, lowrank, projection_rows)
    expected: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    # Phases: (rows, kernel warmup walks every row count, layouts grow).
    for rows, warm, grows in phases:
        layouts = len(cute_fused._WORKSPACES)
        expected[rows] = forward(rows, warm)
        assert (len(cute_fused._WORKSPACES) > layouts) == grows
        if sm107_qwen and not warm and cute_fused._streams_in_one_round(rows, *dims):
            # SM107 grows the streaming layout lazily once it fits one resident round.
            assert cute_fused._model_tactic(rows, *dims)[-1] == streaming
        tensors = {
            tensor.data_ptr(): tensor
            for workspace in cute_fused._WORKSPACES.values()
            for tensor in workspace
        }
        assert segment_pools(list(tensors)) == workspace_pools
        if lowrank > 6 * 64:
            assert any(
                partials.dtype == torch.float32
                and partials.data_ptr() != activation.data_ptr()
                for activation, partials, _ in cute_fused._WORKSPACES.values()
            )
        workspace_bytes = sum(t.numel() * t.element_size() for t in tensors.values())
        for _ in range(3):
            torch.cuda.synchronize()
            retained = [(t, t.data_ptr(), t.cpu()) for t in tensors.values()]
            torch.cuda.empty_cache()
            free_before = torch.cuda.mem_get_info()[0]
            saver.pause()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            assert torch.cuda.mem_get_info()[0] - free_before >= workspace_bytes
            ordinary = ordinary_bytes()
            assert ordinary == 0, ordinary
            saver.resume()
            for tensor, pointer, reference in retained:
                assert tensor.data_ptr() == pointer
                torch.testing.assert_close(tensor.cpu(), reference, rtol=0, atol=0)
            for count, outputs in expected.items():
                torch.testing.assert_close(
                    forward(count, False), outputs, rtol=0, atol=0
                )


@torch.inference_mode()
def _check_packed_prefill_weights_survive_release(hidden: int, rank: int) -> None:
    from tokenspeed_kernel.selection import kernel_override

    from tokenspeed.runtime.execution.context import ForwardContext
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
    from tokenspeed.runtime.layers.hyperconnection import (
        GatedResidualSimple,
        HyperConnectionConfig,
        prepare_gated_residual_prefill_weights,
        register_workspace_region,
    )
    from tokenspeed.runtime.utils.env import global_server_args_dict
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    global_server_args_dict["enable_memory_saver"] = True
    saver = TorchMemorySaverAdapter.create(enable=True, device="cuda")
    register_workspace_region(saver)
    rows, branches = 16000, 4
    width = branches * hidden
    config = HyperConnectionConfig(
        hc_count=branches, hidden_size=hidden, hc_lowrank=rank
    )
    ctx = ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        bs=1,
        num_extends=1,
        input_num_tokens=rows,
        forward_mode=ForwardMode.EXTEND,
        output_layout=ForwardOutputLayout(1, 1, 0, 1),
    )
    with kernel_override(
        "residual", "gated_residual_prefill", "cute_dsl_gated_residual_prefill"
    ):
        with saver.region(tag="weights", enable_cpu_backup=True), torch.device("cuda"):
            first, second = (GatedResidualSimple(config).bfloat16() for _ in range(2))
            for site in (first, second):
                site.process_weights_after_loading(site)
            prepare_gated_residual_prefill_weights([first, second])
        packed = (
            first.prefill_projection,
            second.prefill_projection,
            first.hc_norm.prefill_gemma_weight,
            second.hc_norm.prefill_gemma_weight,
        )
        for left, right in (packed[:2], packed[2:]):
            assert (
                left.untyped_storage().data_ptr() == right.untyped_storage().data_ptr()
            )
            assert right.data_ptr() == left.data_ptr() + left.nbytes
        pointers = [tensor.data_ptr() for tensor in packed]
        # A live partial reload refreshes the affected rows and leaves other
        # sites, native rounded weights and the captured addresses intact.
        original = second.prefill_projection.cpu()
        projection = first.mix_inject_proj.weight
        for shard, begin, end in (("inject", rank, rank + branches), ("mix", 0, rank)):
            update = torch.randn(end - begin, width, dtype=torch.bfloat16) * 0.01
            projection.weight_loader(projection, update, shard)
            torch.testing.assert_close(
                first.prefill_projection[begin:end].cpu(), update, rtol=0, atol=0
            )
        assert first.prefill_projection[rank + branches :].count_nonzero().item() == 0
        torch.testing.assert_close(
            second.prefill_projection.cpu(), original, rtol=0, atol=0
        )
        norm = first.hc_norm.weight
        update = torch.full((width,), 2**-9, dtype=torch.bfloat16)
        norm.weight_loader(norm, update)
        torch.testing.assert_close(
            first.hc_norm.gemma_weight.cpu(), update + 1, rtol=0, atol=0
        )
        torch.testing.assert_close(packed[2].cpu(), update.float() + 1, rtol=0, atol=0)
        with saver.named_region("executor_inputs"):
            residual = torch.randn(rows, width, dtype=torch.bfloat16, device="cuda")
            block = torch.randn(rows, hidden, dtype=torch.bfloat16, device="cuda")
            logits = torch.randn(rows, branches, dtype=torch.bfloat16, device="cuda")

        def forward():
            mixed, state = first.combine_mix(block, (residual, residual, logits), ctx)
            state = first.norm_for(state[0], state)
            sliced = first.norm_for(state[0][3:8], state)
            torch.testing.assert_close(sliced.gate, state.gate[3:8], rtol=0, atol=0)
            torch.testing.assert_close(
                sliced.inject_logits, state.inject_logits[3:8], rtol=0, atol=0
            )
            # Successive fused sites consume the actual FP32 gate. If the
            # state loses it, rounding the logits first changes these bytes.
            chained, next_state = second.combine_mix(mixed, state, ctx)
            expected = torch.addcmul(
                state.hyper_input[:8].view(8, branches, hidden).float(),
                mixed[:8, None, :].float(),
                state.gate[:8, :, None],
            )
            torch.testing.assert_close(
                next_state[0][:8], expected.flatten(1).bfloat16(), rtol=0, atol=0
            )
            return chained[:8].cpu(), next_state[2][:8].cpu()

        expected = forward()
        values = [tensor.cpu() for tensor in packed]
        for _ in range(2):
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            saver.pause(tag="weights")
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            assert ordinary_bytes() == 0
            saver.resume(tag="weights")
            assert [tensor.data_ptr() for tensor in packed] == pointers
            for tensor, reference in zip(packed, values, strict=True):
                torch.testing.assert_close(tensor.cpu(), reference, rtol=0, atol=0)
            torch.testing.assert_close(forward(), expected, rtol=0, atol=0)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires native CUDA VMM memory-saver hooks",
)
@pytest.mark.parametrize(
    "case",
    [
        # Eager growth at 1 and 200 rows, then the startup warmup's 1..256 rows.
        "4, 2560, 320, ((1, False, True), (200, False, True), (1, True, True))",
        # Reduction groups keep fp32 partials apart from the activation storage.
        "4, 8192, 1024, ((1, False, True), (128, False, True))",
    ],
    ids=["model", "separate-partials"],
)
def test_mix_workspaces_survive_release_and_later_growth(case: str) -> None:
    memory_saver = pytest.importorskip("torch_memory_saver")
    from tokenspeed_kernel.ops.residual import cute_fused

    if not cute_fused.supports_fused_hc(torch.device("cuda")):
        pytest.skip("requires six resident Blackwell clusters and CuTe")
    # Preload hooks must be installed before CUDA initializes in the child.
    with memory_saver.configure_subprocess():
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from test.runtime.test_hyperconnection_memory_saver import "
                "_check_mix_workspaces_survive_release; "
                f"_check_mix_workspaces_survive_release({case})",
            ],
            cwd=Path(__file__).resolve().parents[2],
            check=True,
            timeout=600,
        )


def _check_gfx950_mix_workspaces_survive_release(
    hidden_size: int, lowrank: int, phases: tuple[tuple[int, bool], ...]
) -> None:
    """Release and resume the gfx950 split-K mix workspaces, including later growth."""
    from tokenspeed_kernel.selection import kernel_override
    from tokenspeed_kernel_amd.ops.gfx950 import hyperconnection

    from tokenspeed.runtime.layers.hyperconnection import (
        GatedResidualSimple,
        HyperConnectionConfig,
        register_workspace_region,
    )
    from tokenspeed.runtime.utils.env import global_server_args_dict
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    global_server_args_dict["enable_memory_saver"] = True
    saver = TorchMemorySaverAdapter.create(enable=True, device="cuda")
    # The executor registers the process's workspace region through the same call.
    register_workspace_region(saver)
    hc_count = 4
    config = HyperConnectionConfig(
        hc_count=hc_count, hidden_size=hidden_size, hc_lowrank=lowrank
    )
    wide = hc_count * hidden_size
    projection_rows = lowrank + hc_count
    with saver.region(tag="weights", enable_cpu_backup=True), torch.device("cuda"):
        mixer = GatedResidualSimple(config).to(torch.bfloat16)
        generator = torch.Generator(device="cuda").manual_seed(83)
        projection = (
            torch.randn(
                projection_rows, wide, dtype=torch.bfloat16, generator=generator
            )
            * 0.01
        )
        up = (
            torch.randn(wide, lowrank, dtype=torch.bfloat16, generator=generator) * 0.01
        )
        param = mixer.mix_inject_proj.weight
        param.weight_loader(param, projection[:lowrank], "mix")
        param.weight_loader(param, projection[lowrank:], "inject")
        up_param = mixer.input_mix_weight_up.weight
        up_param.weight_loader(up_param, up)
        del projection, up
    assert mixer.packed_up_weight is not None
    with saver.named_region("executor_inputs"):
        hyper_input = torch.randn(
            hyperconnection.MAX_ROWS,
            wide,
            dtype=torch.bfloat16,
            device="cuda",
            generator=generator,
        )
    with saver.named_region("workspace"):
        probe = torch.empty(1, device="cuda")
    workspace_pools = segment_pools([probe.data_ptr()])

    @torch.inference_mode()
    def forward(rows: int) -> tuple[torch.Tensor, torch.Tensor]:
        with kernel_override(
            "residual", "hyperconnection_mix", "gluon_hyperconnection_mix_gfx950"
        ):
            mixed, residuals = mixer.mix(hyper_input[:rows], normalized=None)
        return mixed.cpu(), residuals[2].cpu()

    expected: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    # Phases: (rows, whether a workspace for a new row bucket is created).
    for rows, grows in phases:
        layouts = len(hyperconnection._workspaces)
        expected[rows] = forward(rows)
        assert (len(hyperconnection._workspaces) > layouts) == grows
        tensors = {
            tensor.data_ptr(): tensor
            for workspace in hyperconnection._workspaces.values()
            for tensor in workspace
        }
        # Every workspace, the ones grown after a resume included, sits in the
        # named workspace pool, so none of them pins an ordinary segment.
        assert segment_pools(list(tensors)) == workspace_pools
        workspace_bytes = sum(t.numel() * t.element_size() for t in tensors.values())
        for _ in range(3):
            torch.cuda.synchronize()
            # Raw bytes: the split partials start uninitialized, NaN patterns included.
            # The decode pair's up weight layout was packed with the weights.
            retained = [
                (t, t.data_ptr(), t.cpu().view(torch.uint8))
                for t in (*tensors.values(), mixer.packed_up_weight)
            ]
            torch.cuda.empty_cache()
            free_before = torch.cuda.mem_get_info()[0]
            saver.pause()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            assert torch.cuda.mem_get_info()[0] - free_before >= workspace_bytes
            assert ordinary_bytes() == 0, ordinary_bytes()
            saver.resume()
            for tensor, pointer, reference in retained:
                assert tensor.data_ptr() == pointer
                assert torch.equal(tensor.cpu().view(torch.uint8), reference)
            for count, outputs in expected.items():
                torch.testing.assert_close(forward(count), outputs, rtol=0, atol=0)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is None,
    reason="requires gfx950 hyper-connection kernels",
)
@pytest.mark.parametrize(
    "case",
    [
        # Rows 1 build the 32-row bucket's workspace; rows 40 reach the 256-row
        # bucket's only after the first release and resume.
        "2048, 256, ((1, True), (40, True), (1, False))",
    ],
    ids=["h2048-r256"],
)
def test_gfx950_mix_workspaces_survive_release_and_later_growth(case: str) -> None:
    from tokenspeed_kernel.platform import current_platform

    if not current_platform().is_cdna4:
        pytest.skip("requires a gfx950 device")
    run_in_saver_child(
        "test.runtime.test_hyperconnection_memory_saver:"
        f"_check_gfx950_mix_workspaces_survive_release({case})"
    )


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is not None
    or torch.cuda.get_device_capability() not in {(10, 0), (10, 3), (10, 7)},
    reason="requires SM100/SM103/SM107 and native CUDA memory-saver hooks",
)
@pytest.mark.parametrize(("hidden", "rank"), [(2560, 320), (2048, 256)])
def test_packed_prefill_weights_survive_release(hidden, rank) -> None:
    memory_saver = pytest.importorskip("torch_memory_saver")
    with memory_saver.configure_subprocess():
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from test.runtime.test_hyperconnection_memory_saver import "
                "_check_packed_prefill_weights_survive_release; "
                f"_check_packed_prefill_weights_survive_release({hidden}, {rank})",
            ],
            cwd=Path(__file__).resolve().parents[2],
            check=True,
            timeout=600,
        )
