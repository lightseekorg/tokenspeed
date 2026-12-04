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

register_cuda_ci(est_time=30, suite="runtime-1gpu")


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
            retained = [
                (t, t.data_ptr(), t.cpu().view(torch.uint8)) for t in tensors.values()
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
        "2560, 320, ((3, True), (192, True))",
    ],
    ids=["h2048-r256", "h2560-r320"],
)
def test_gfx950_mix_workspaces_survive_release_and_later_growth(case: str) -> None:
    from tokenspeed_kernel.platform import current_platform

    if not current_platform().is_cdna4:
        pytest.skip("requires a gfx950 device")
    run_in_saver_child(
        "test.runtime.test_hyperconnection_memory_saver:"
        f"_check_gfx950_mix_workspaces_survive_release({case})"
    )
