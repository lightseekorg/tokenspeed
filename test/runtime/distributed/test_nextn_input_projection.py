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

"""The input of the DeepSeek, GLM-MoE-DSA and GLM-5.3-Flash NextN drafts over
a real group of four or eight ranks: each rank gathers its rows from the draft's whole
token table, normalizes the eh_proj input window its row-parallel shard
multiplies, and the group sums the partials, on its own or inside the
decoder's opening norm (``project_nextn_input``).

Against the eager reference (the gather, both norms, their concatenation and
the whole projection) every rank's rows agree within the BF16 rounding of
the ranks' partial products, every rank holds the same rows, the zero residual
stays zero, and on CDNA4 the partial is reduced in place (no staging copy) by
kernels that the startup compiled.
"""

import contextlib
import importlib.util
import sys
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=150, suite="runtime-4gpu", exclusive_group="process-groups")

_KERNEL_TEST_UTILS = (
    Path(__file__).resolve().parents[3] / "tokenspeed-kernel/test/utils.py"
)

WORLDS = (4, 8)
# Enough of both to shard over eight ranks.
HEADS, MOE_WIDTH = 8, 256
# Rows whose all-reduce the opening norm fuses, as GLM-5.3 is served.
FUSED_ROWS = 256
HIDDEN = {"deepseek_v3": 7168, "glm_moe_dsa": 6144, "glm53_flash": 4096}


def _no_all_reduce_compile():
    """A context in which the kernel of a longer prompt's all-reduce must not
    compile. NVIDIA reduces without one."""
    from tokenspeed_kernel.platform import current_platform

    if not current_platform().is_cdna4:
        return contextlib.nullcontext()
    from tokenspeed_kernel.ops.communication._iris.all_reduce import iris_pull_twoshot

    spec = importlib.util.spec_from_file_location(
        "kernel_test_utils", _KERNEL_TEST_UTILS
    )
    utils = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(utils)
    return utils.assert_no_triton_compile(iris_pull_twoshot)


def _draft_model(kind, mapping):
    return _draft(kind, mapping).model


def _draft(kind, mapping):
    """The tiny test model of a draft at the served hidden size, with heads to
    shard over every group."""
    from test.runtime.models.test_glm53_flash_models import _tiny_config
    from test.runtime.test_nextn_draft_weights import draft_config

    from tokenspeed.runtime.models.deepseek_nextn import DeepseekV3ForCausalLMNextN
    from tokenspeed.runtime.models.glm53_flash_nextn import (
        Glm53FlashForConditionalGenerationNextN,
    )
    from tokenspeed.runtime.models.glm_moe_dsa_nextn import GlmMoeDsaForCausalLMNextN

    if kind == "glm53_flash":
        config = _tiny_config()
        config.text_config.hidden_size = HIDDEN[kind]
        config.text_config.moe_intermediate_size = MOE_WIDTH
        config.text_config.num_attention_heads = HEADS
        config.text_config.num_key_value_heads = HEADS
        return Glm53FlashForConditionalGenerationNextN(config, mapping)
    cls = {
        "deepseek_v3": DeepseekV3ForCausalLMNextN,
        "glm_moe_dsa": GlmMoeDsaForCausalLMNextN,
    }[kind]
    config = draft_config(
        kind,
        hidden_size=HIDDEN[kind],
        moe_intermediate_size=MOE_WIDTH,
        num_attention_heads=HEADS,
        num_key_value_heads=HEADS,
    )
    return cls(config, mapping)


def _decoder_input(model, kind, ids, positions, captured):
    """The decoder's ``(hidden_states, residual)``, as the draft's forward
    makes them."""
    if kind == "glm53_flash":
        return model.project_embedding_and_hidden(ids, captured, ctx=None)
    # GLM-MoE-DSA zeroes the embedding at position 0.
    window = model.eh_proj_input(
        ids, positions if kind == "glm_moe_dsa" else None, captured
    )
    return model.project_input(window, None)


def _kernel_names(fn):
    from torch.profiler import ProfilerActivity, profile

    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    return {
        event.name
        for event in prof.events()
        if event.device_type == torch.autograd.DeviceType.CUDA
    }


def _worker(rank, rendezvous, kind, world):
    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    from tokenspeed_kernel.platform import current_platform

    from tokenspeed.runtime.distributed.comm_backend.auto import AutoBackend
    from tokenspeed.runtime.distributed.comm_backend.registry import set_global_backend
    from tokenspeed.runtime.distributed.comm_ops import prepare_all_reduce_runtime
    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.distributed.process_group_manager import (
        process_group_manager,
    )
    from tokenspeed.runtime.layers.layernorm import RMSNorm
    from tokenspeed.runtime.model_loader.utils import set_default_torch_dtype
    from tokenspeed.runtime.utils.env import global_server_args_dict

    hidden_size = HIDDEN[kind]
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl",
        init_method=rendezvous,
        rank=rank,
        world_size=world,
        device_id=device,
        timeout=timedelta(seconds=300),
    )
    try:
        group = tuple(range(world))
        coordination = dist.new_group(backend="gloo", timeout=timedelta(seconds=300))
        process_group_manager.register_process_group("nccl", group, dist.group.WORLD)
        process_group_manager.register_process_group("gloo", group, coordination)
        backend = AutoBackend()
        backend.configure(use_pynccl=False)
        set_global_backend(backend)
        # Only AMD reductions need preparation.
        prepared = prepare_all_reduce_runtime([group], torch.bfloat16, backend=None)
        assert prepared == current_platform().is_amd

        mapping = Mapping(rank=rank, world_size=world)
        global_server_args_dict.update(
            mapping=mapping,
            attention_backend="dsa",
            ep_num_redundant_experts=0,
            tp_batch_invariant="none",
            numerics="auto",
            comm_fusion_max_num_tokens=FUSED_ROWS,
        )
        # The loader builds models with the checkpoint's dtype as default.
        with set_default_torch_dtype(torch.bfloat16):
            draft = _draft(kind, mapping)
        model = draft.model
        generator = torch.Generator().manual_seed(0)  # the same on every rank
        vocab = model.embed_tokens.weight.shape[0]
        table = torch.randn(vocab, hidden_size, generator=generator).bfloat16()
        enorm = (torch.rand(hidden_size, generator=generator) + 0.5).bfloat16()
        hnorm = (torch.rand(hidden_size, generator=generator) + 0.5).bfloat16()
        weight = (
            torch.randn(hidden_size, 2 * hidden_size, generator=generator) / 64
        ).bfloat16()
        for module in (model.embed_tokens, model.enorm, model.hnorm, model.eh_proj):
            module.to(device=device, dtype=torch.bfloat16)
        model.embed_tokens.weight.data.copy_(table)
        model.enorm.weight.data.copy_(enorm)
        model.hnorm.weight.data.copy_(hnorm)
        # The row-parallel shard: this rank's input columns.
        model.eh_proj.weight_loader(model.eh_proj.weight, weight)
        reference_enorm = RMSNorm(hidden_size, eps=model.enorm.variance_epsilon)
        reference_hnorm = RMSNorm(hidden_size, eps=model.hnorm.variance_epsilon)
        reference_enorm.to(device=device, dtype=torch.bfloat16).weight.data.copy_(enorm)
        reference_hnorm.to(device=device, dtype=torch.bfloat16).weight.data.copy_(hnorm)
        table, weight = table.to(device), weight.to(device)

        input_norm = model.decoder.comm_manager.input_layernorm
        input_norm.to(device=device, dtype=torch.bfloat16)
        input_norm.weight.data.copy_(enorm)
        model.zero_residual = model.zero_residual.to(device)

        def check(got, want, error, what):
            diff = (got.float() - want.float()).abs()
            assert bool((diff <= error).all()), f"{what}: {float(diff.max())}"
            gathered = [torch.empty_like(got) for _ in group]
            dist.all_gather(gathered, got)
            assert all(torch.equal(g, got) for g in gathered), what

        # Without the fused all-reduce + norm, and with it: the decoder's
        # opening norm then completes the sum (its residual is zero). Without it
        # a chunk that the norm could take needs an all-reduce of its own.
        for fusion, chunk, most in (
            (False, FUSED_ROWS, FUSED_ROWS),
            (True, 8 * FUSED_ROWS, FUSED_ROWS + 1),
        ):
            global_server_args_dict["enable_allreduce_fusion"] = fusion
            draft.warmup_prefill_boundaries(chunk)
            for rows in (1, 6, 16, most):
                ids = torch.randint(0, vocab, (rows,), generator=generator).to(device)
                captured = 4 * torch.randn(rows, hidden_size, generator=generator)
                captured = captured.bfloat16().to(device)
                positions = torch.arange(rows, device=device)
                embeds = table[ids]
                if kind == "glm_moe_dsa":
                    embeds[0] = 0

                def front():
                    hidden, residual = _decoder_input(
                        model, kind, ids, positions, captured
                    )
                    return model.decoder.comm_manager.input_reduce_norm(
                        hidden, residual, ctx=None
                    )

                with _no_all_reduce_compile():
                    normed, residual_out = front()
                linear = torch.nn.functional.linear
                columns = torch.cat(
                    (reference_enorm(embeds), reference_hnorm(captured)), dim=-1
                )
                want = linear(columns, weight)
                torch.cuda.synchronize()

                # Each rank rounds its partial rows to BF16, however little of
                # them is left in the sum. Two more roundings, of the sum and of
                # the reference, and two of their norms.
                shards = zip(columns.chunk(world, -1), weight.chunk(world, -1))
                partials = sum(linear(c, w).float().abs() for c, w in shards)

                def error(roundings):
                    size = partials + roundings * want.float().abs()
                    return 2.0**-8 * size + 2.0**-10

                scale = input_norm.weight / want.float().square().mean(-1, True).sqrt()
                what = f"fusion={fusion} rows={rows}"
                check(residual_out, want, error(2), f"{what} output")
                check(normed, input_norm(want), error(4) * scale, f"{what} norm")
                if current_platform().is_cdna4:
                    kernels = _kernel_names(front)
                    assert not any("copyBuffer" in k for k in kernels), sorted(kernels)
                    # Where they are fused the norm's launch is the all-reduce.
                    fused = fusion and rows <= FUSED_ROWS
                    assert fused == any(
                        "lamport_residual_rmsnorm" in k for k in kernels
                    ), sorted(kernels)
        # The fused reductions read the zero rows and write none of them.
        assert not model.zero_residual.any()
        dist.barrier(group=coordination)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world", WORLDS)
@pytest.mark.parametrize("kind", list(HIDDEN))
def test_nextn_input_projection_over_a_group(tmp_path, kind, world):
    if not torch.cuda.is_available() or torch.cuda.device_count() < world:
        pytest.skip(f"requires {world} GPUs")
    mp.spawn(
        _worker,
        args=(f"file://{tmp_path / 'rendezvous'}", kind, world),
        nprocs=world,
        join=True,
    )
