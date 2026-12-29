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

"""GLM-5.3-Flash's MTP front over a real four-rank group: each rank gathers
its rows from the draft's whole token table, normalizes the eh_proj input
window its row-parallel shard multiplies, and the group sums the partials.

Against the eager reference (the gather, both norms, their concatenation and
the whole projection) every rank's rows agree within the BF16 rounding of
the four partial products, every rank holds the same rows, and on CDNA4 the
partial is reduced in place (no staging copy).
"""

import sys
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, suite="runtime-4gpu", exclusive_group="process-groups")

WORLD = 4
HIDDEN = 4096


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


def _worker(rank, rendezvous):
    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    from test.runtime.models.test_glm53_flash_models import _tiny_config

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
    from tokenspeed.runtime.models.glm53_flash_nextn import (
        Glm53FlashForConditionalGenerationNextN,
    )
    from tokenspeed.runtime.utils.env import global_server_args_dict

    device = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl",
        init_method=rendezvous,
        rank=rank,
        world_size=WORLD,
        device_id=device,
        timeout=timedelta(seconds=300),
    )
    try:
        group = tuple(range(WORLD))
        coordination = dist.new_group(backend="gloo", timeout=timedelta(seconds=300))
        process_group_manager.register_process_group("nccl", group, dist.group.WORLD)
        process_group_manager.register_process_group("gloo", group, coordination)
        backend = AutoBackend()
        backend.configure(use_pynccl=False)
        set_global_backend(backend)
        assert prepare_all_reduce_runtime([group], torch.bfloat16, backend=None)

        mapping = Mapping(rank=rank, world_size=WORLD)
        global_server_args_dict.update(
            mapping=mapping, attention_backend="dsa", ep_num_redundant_experts=0
        )
        # The tiny test model at GLM-5.3-Flash's hidden size, with heads to
        # shard over four ranks.
        config = _tiny_config()
        config.text_config.hidden_size = HIDDEN
        config.text_config.num_attention_heads = WORLD
        config.text_config.num_key_value_heads = WORLD
        # The loader builds models with the checkpoint's dtype as default.
        with set_default_torch_dtype(torch.bfloat16):
            model = Glm53FlashForConditionalGenerationNextN(config, mapping).model
        generator = torch.Generator().manual_seed(0)  # the same on every rank
        vocab = model.embed_tokens.weight.shape[0]
        table = torch.randn(vocab, HIDDEN, generator=generator).bfloat16()
        enorm = (torch.rand(HIDDEN, generator=generator) + 0.5).bfloat16()
        hnorm = (torch.rand(HIDDEN, generator=generator) + 0.5).bfloat16()
        weight = (torch.randn(HIDDEN, 2 * HIDDEN, generator=generator) / 64).bfloat16()
        for module in (model.embed_tokens, model.enorm, model.hnorm, model.eh_proj):
            module.to(device=device, dtype=torch.bfloat16)
        model.embed_tokens.weight.data.copy_(table)
        model.enorm.weight.data.copy_(enorm)
        model.hnorm.weight.data.copy_(hnorm)
        # The row-parallel shard: this rank's input columns.
        model.eh_proj.weight_loader(model.eh_proj.weight, weight)
        reference_enorm = RMSNorm(HIDDEN, eps=model.enorm.variance_epsilon)
        reference_hnorm = RMSNorm(HIDDEN, eps=model.hnorm.variance_epsilon)
        reference_enorm.to(device=device, dtype=torch.bfloat16).weight.data.copy_(enorm)
        reference_hnorm.to(device=device, dtype=torch.bfloat16).weight.data.copy_(hnorm)
        table, weight = table.to(device), weight.to(device)

        input_norm = model.decoder.comm_manager.input_layernorm
        input_norm.to(device=device, dtype=torch.bfloat16)
        input_norm.weight.data.copy_(enorm)
        if model.zero_residual is not None:
            model.zero_residual = model.zero_residual.to(device)

        def check(got, want, what):
            # Four BF16 partials, each one rounding, then the sum's rounding.
            diff = (got.float() - want.float()).abs()
            bound = 4 * want.float().abs() * 2.0**-8 + 2.0**-6
            assert bool((diff <= bound).all()), f"{what}: {float(diff.max())}"
            gathered = [torch.empty_like(got) for _ in group]
            dist.all_gather(gathered, got)
            assert all(torch.equal(g, got) for g in gathered), what

        # Without the fused all-reduce + norm, and with it: the decoder's
        # opening norm then completes the sum (its residual is zero).
        for fusion in (False, True):
            global_server_args_dict["enable_allreduce_fusion"] = fusion
            for rows in (1, 6, 16):
                ids = torch.randint(0, vocab, (rows,), generator=generator).to(device)
                captured = 4 * torch.randn(rows, HIDDEN, generator=generator)
                captured = captured.bfloat16().to(device)

                def front():
                    hidden, residual = model.project_embedding_and_hidden(
                        ids, captured, ctx=None
                    )
                    return model.decoder.comm_manager.input_reduce_norm(
                        hidden, residual, ctx=None
                    )

                normed, residual_out = front()
                want = torch.nn.functional.linear(
                    torch.cat(
                        (reference_enorm(table[ids]), reference_hnorm(captured)),
                        dim=-1,
                    ),
                    weight,
                )
                torch.cuda.synchronize()
                check(residual_out, want, f"fusion={fusion} rows={rows} output")
                check(normed, input_norm(want), f"fusion={fusion} rows={rows} norm")
                if current_platform().is_cdna4:
                    kernels = _kernel_names(front)
                    assert not any("copyBuffer" in k for k in kernels), sorted(kernels)
                    # With the fusion the norm's launch is the all-reduce.
                    assert fusion == any(
                        "lamport_residual_rmsnorm" in k for k in kernels
                    ), sorted(kernels)
        dist.barrier(group=coordination)
    finally:
        dist.destroy_process_group()


def test_glm53_flash_nextn_front_over_four_ranks(tmp_path):
    if not torch.cuda.is_available() or torch.cuda.device_count() < WORLD:
        pytest.skip(f"requires {WORLD} GPUs")
    mp.spawn(
        _worker,
        args=(f"file://{tmp_path / 'rendezvous'}",),
        nprocs=WORLD,
        join=True,
    )
