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

"""Private FlashInfer TRT-LLM entrypoints with model-specific tactic policies.

Keep the upstream routing, tuner and GEMM implementations. FlashInfer's routing
producers initialize expert-tile padding. Two Qwen3.8 decode shapes and the
Kimi-K3 TP8 decode shapes past 128 rows narrow the valid MoE tactics to tile 32;
on SM107, Kimi-K3's 65 to 256 rows narrow them to tile 16 instead.
A cache-key hook applies that policy to the target profile for this private
runner only. The installed package and upstream JIT artifacts remain untouched.
"""

from __future__ import annotations

import functools
import hashlib
import inspect
import types
from dataclasses import replace
from pathlib import Path

from tokenspeed_kernel.platform import ArchVersion, current_platform


def _patched_sources_spec(transforms: dict, tag: str, *args, **kwargs):
    """Stock TRT-LLM MoE JIT spec whose sources are ``transforms``-ed.

    ``transforms`` maps JIT source file names to source transforms. The module
    is named after ``tag`` and the transformed sources' digest.
    """
    from filelock import FileLock
    from flashinfer.jit import env as jit_env
    from flashinfer.jit.fused_moe import gen_trtllm_gen_fused_moe_sm100_module

    spec = gen_trtllm_gen_fused_moe_sm100_module(*args, **kwargs)
    patched = {}
    for filename, transform in transforms.items():
        paths = [Path(path) for path in spec.sources if Path(path).name == filename]
        if len(paths) != 1:
            raise RuntimeError("Unsupported FlashInfer TRT-LLM JIT source list")
        patched[paths[0]] = transform(paths[0].read_text())
    # In JIT source order, so one transformed source keeps its digest.
    sources = "".join(patched.get(Path(path), "") for path in spec.sources)
    digest = hashlib.sha256(sources.encode()).hexdigest()[:16]
    name = f"tokenspeed_{spec.name}_{tag}_{digest}"
    directory = jit_env.FLASHINFER_GEN_SRC_DIR / name
    directory.mkdir(parents=True, exist_ok=True)
    # Concurrent TP workers produce identical content; never rewrite a source
    # another worker's compiler may currently be reading.
    with FileLock(str(directory / "source.lock")):
        for path, source in patched.items():
            target = directory / path.name
            if not target.exists():
                target.write_text(source)
            elif target.read_text() != source:
                raise RuntimeError(f"FlashInfer {tag} adapter source-cache mismatch")
    return replace(
        spec,
        name=name,
        sources=[
            directory / Path(path).name if Path(path) in patched else path
            for path in spec.sources
        ],
    )


def _patched_launcher_spec(transform, tag: str, *args, **kwargs):
    """Stock TRT-LLM MoE JIT spec whose launcher source is ``transform``-ed."""
    return _patched_sources_spec(
        {"trtllm_fused_moe_kernel_launcher.cu": transform}, tag, *args, **kwargs
    )


def _clone(function, namespace):
    raw = inspect.unwrap(function)
    clone = types.FunctionType(
        raw.__code__, namespace, raw.__name__, raw.__defaults__, raw.__closure__
    )
    clone.__kwdefaults__ = raw.__kwdefaults__
    clone.__annotations__ = raw.__annotations__
    clone.__qualname__ = raw.__qualname__
    return clone


def _register_private(
    register, name, *args, prefix="tokenspeed_flashinfer_route_init", **kwargs
):
    namespace, separator, operator = name.partition("::")
    if namespace != "flashinfer" or not separator:
        raise RuntimeError(f"Unexpected FlashInfer operator name: {name}")
    return register(f"{prefix}::{operator}", *args, **kwargs)


def _is_qwen38_decode_shape(
    *,
    num_tokens: int,
    top_k: int,
    num_experts: int,
    num_local_experts: int,
    hidden_size: int,
    intermediate_size: int,
    nvfp4: bool,
) -> bool:
    return (
        nvfp4
        and top_k == 10
        and num_experts == 512
        and (
            (num_local_experts == 128 and 1 <= num_tokens <= 32)
            # TP1 buckets 128 to 512: skewed decode routes favor tile 32 (README).
            or (num_local_experts == 512 and 128 <= num_tokens <= 512)
        )
        and hidden_size == 2560
        and intermediate_size == 640
    )


def _kimi_k3_decode_tile(
    *,
    num_tokens: int,
    top_k: int,
    num_experts: int,
    num_local_experts: int,
    hidden_size: int,
    intermediate_size: int,
    mxfp4: bool,
    sm107: bool,
) -> int | None:
    """The tile TP8 Kimi-K3 routed experts keep in a decode token bucket, or None."""
    if not (
        mxfp4
        and top_k == 16
        and num_experts == 896
        and num_local_experts == 896
        and hidden_size == 3584
        and intermediate_size == 384
    ):
        return None
    # SM107 decode steps measured fastest with tile 16 over 65 to 256 rows (README).
    if sm107 and 65 <= num_tokens <= 256:
        return 16
    # TP8 Kimi-K3 routed experts in the 256 and 512 token buckets (129 to 512
    # decode rows). A few experts take 40% to 50% of the rows, so tile 32
    # streams their weights fewer times than the tiles tuned on balanced routes.
    if 256 <= num_tokens <= 512:
        return 32
    return None


def _prefer_tile(tactics, tile: int):
    """Keep the valid ``tile`` tactics of a shape whose policy prefers them."""
    # FlashInfer 0.7 returns tvm_ffi.Array tactics; element 0 is tile_tokens_dim.
    selected = [tactic for tactic in tactics if int(tactic[0]) == tile]
    return selected or tactics


def _require_tactic_hooks(runner_type: type) -> None:
    for name in ("get_cache_key_extras", "get_valid_tactics"):
        if not any(name in vars(base) for base in runner_type.__mro__):
            raise RuntimeError(
                f"FlashInfer MoE runner no longer defines {name}; "
                "review the private tile policy adapter."
            )


def _install_profile_cache_key(tuner_type: type, runner_type: type) -> None:
    # FlashInfer's extras hook receives caller inputs on lookup and synthesized
    # inputs on store. Its key builder is the point where both have the target
    # profile, including bucket mapping for the final serving lookup.
    original = tuner_type._get_cache_key.__func__
    if tuple(inspect.signature(original).parameters) != (
        "cls",
        "custom_op",
        "runner",
        "input_shapes",
        "tuning_config",
        "extras",
        "nearest_profile",
    ):
        raise RuntimeError(
            "Unsupported FlashInfer cache-key builder; review the profile adapter."
        )

    @functools.wraps(original)
    def profile_cache_key(
        cls,
        custom_op,
        runner,
        input_shapes,
        tuning_config,
        extras=(),
        nearest_profile=None,
    ):
        key = original(
            cls,
            custom_op,
            runner,
            input_shapes,
            tuning_config,
            extras,
            nearest_profile=nearest_profile,
        )
        if isinstance(runner, runner_type):
            return runner.cache_key_for_profile(key)
        return key

    tuner_type._get_cache_key = classmethod(profile_cache_key)


def _require_runner_rebinding(namespace: dict) -> None:
    names = (
        "trtllm_fp4_block_scale_moe",
        "trtllm_fp4_block_scale_routed_moe",
        "get_trtllm_moe_sm100_module",
        "_get_trtllm_moe_sm100_module_impl",
        "_build_trtllm_moe_namespace",
    )
    for name in names:
        if name in namespace:
            function = inspect.unwrap(namespace[name])
            if (
                "TrtllmMoERunner" in function.__code__.co_names
                and function.__globals__ is namespace
            ):
                return
    raise RuntimeError(
        "FlashInfer MoE entrypoints no longer construct TrtllmMoERunner "
        "through cloned globals; review the private tile policy adapter."
    )


@functools.cache
def _entrypoints():
    from flashinfer.fused_moe import core
    from flashinfer.fused_moe.shared.inputs import MoeRunnerInputs
    from flashinfer.tllm_enums import DtypeTrtllmGen

    _require_tactic_hooks(core.TrtllmMoERunner)

    class TokenSpeedFP4MoERunner(core.TrtllmMoERunner):
        """Keep TokenSpeed's MoE tactic policy separate from upstream tuning caches."""

        def _tile_policy(self, num_tokens: int) -> tuple[int, str] | None:
            """(tile, cache-key tag) of the tile policy matching this shape, or None."""
            shape = dict(
                num_tokens=num_tokens,
                top_k=self.top_k,
                num_experts=self.num_experts,
                num_local_experts=self.num_local_experts,
                hidden_size=self.hidden_size,
                intermediate_size=self.intermediate_size,
            )
            if _is_qwen38_decode_shape(
                **shape, nvfp4=self.dtype_weights == DtypeTrtllmGen.E2m1
            ):
                return 32, "tokenspeed-qwen38-tile32-v1"
            tile = _kimi_k3_decode_tile(
                **shape,
                mxfp4=self.dtype_weights == DtypeTrtllmGen.MxE2m1,
                sm107=current_platform().arch_version == ArchVersion(10, 7),
            )
            if tile is not None:
                return tile, f"tokenspeed-kimi-k3-tile{tile}-v1"
            return None

        def cache_key_for_profile(self, key):
            hidden_index = MoeRunnerInputs._FIELDS.index("hidden_states")
            policy = self._tile_policy(key.nearest_profile[hidden_index][0])
            if policy is None:
                return key
            return replace(key, extras=(*key.extras, policy[1]))

        def get_valid_tactics(self, inputs, profile):
            tactics = super().get_valid_tactics(inputs, profile)
            num_tokens = MoeRunnerInputs.from_list(inputs).hidden_states.shape[0]
            policy = self._tile_policy(num_tokens)
            if policy is not None:
                return _prefer_tile(tactics, policy[0])
            return tactics

    _install_profile_cache_key(core.AutoTuner, TokenSpeedFP4MoERunner)
    namespace = dict(vars(core))
    namespace["TrtllmMoERunner"] = TokenSpeedFP4MoERunner
    for name in ("register_custom_op", "register_fake_op"):
        namespace[name] = functools.partial(_register_private, getattr(core, name))
    # The runner builder's nested operators must resolve this private runner and registrar.
    namespace["_build_trtllm_moe_namespace"] = _clone(
        core._build_trtllm_moe_namespace, namespace
    )
    # Rebind the public dispatch and cached module factory, retaining the
    # upstream operator signatures and fake implementations.
    namespace["_get_trtllm_moe_sm100_module_impl"] = functools.cache(
        _clone(core._get_trtllm_moe_sm100_module_impl, namespace)
    )
    namespace["get_trtllm_moe_sm100_module"] = _clone(
        core.get_trtllm_moe_sm100_module, namespace
    )
    for name in (
        "trtllm_fp4_block_scale_moe",
        "trtllm_fp4_block_scale_routed_moe",
        "trtllm_fp4_block_scale_moe_routing_tile_n",
    ):
        namespace[name] = _clone(getattr(core, name), namespace)
    _require_runner_rebinding(namespace)
    return namespace


def allocate_routing_slot(ids, weights, *, num_experts, tile_n):
    """Allocate single-tile TRT-LLM routing outputs for a TokenSpeed producer.

    ids and weights carry one row per token and one column per selected expert.
    The slot retains the supplied weights. Its remaining fields are int32 tensors
    on the same device, including the sentinel after the last permuted row.
    """
    return _allocate_routing_storage(ids, weights, num_experts, tile_n, 1)


def allocate_dual_domain_routing(ids, weights, *, num_experts, tile_n):
    """Allocate joined routing storage and two zero-copy FlashInfer body slots.

    Each body sees local expert IDs for one half of the global expert range.
    Both borrow the same top-k weights and inverse map for the final reduction.
    """
    if num_experts < 2 or num_experts % 2:
        raise ValueError("dual-domain routing requires two equal expert ranges")
    storage = _allocate_routing_storage(ids, weights, num_experts // 2, tile_n, 2)

    def half(tensor, domain):
        return tensor.view(2, -1)[domain]

    slots = tuple(
        replace(
            storage,
            total_num_padded_tokens=half(storage.total_num_padded_tokens, i),
            permuted_idx_to_token_idx=half(storage.permuted_idx_to_token_idx, i),
            cta_idx_xy_to_batch_idx=half(storage.cta_idx_xy_to_batch_idx, i),
            cta_idx_xy_to_mn_limit=half(storage.cta_idx_xy_to_mn_limit, i),
            expert_count_histogram=half(storage.expert_count_histogram, i),
            num_tokens_per_expert=half(storage.num_tokens_per_expert, i),
            num_non_exiting_ctas=half(storage.num_non_exiting_ctas, i),
        )
        for i in range(2)
    )
    return storage, slots


def _allocate_routing_storage(ids, weights, experts_per_domain, tile_n, domains):
    import torch
    from flashinfer.fused_moe.core import TrtllmMoERoutingMetadataSlot

    routes = ids.numel()
    # One tile per reachable expert, then any remaining completely filled tiles.
    reached = min(experts_per_domain, routes)
    max_tiles = reached + (routes - reached) // tile_n

    def ints(per_domain):
        return ids.new_empty(per_domain * domains, dtype=torch.int32)

    return TrtllmMoERoutingMetadataSlot(
        tile_n=tile_n,
        total_num_padded_tokens=ints(1),
        expanded_idx_to_permuted_idx=ids.new_empty(routes, dtype=torch.int32),
        permuted_idx_to_token_idx=ints(max_tiles * tile_n + 1),
        expert_weights=weights,
        expert_count_histogram=ints(max(2 * experts_per_domain, 512)),
        num_tokens_per_expert=ints(experts_per_domain),
        cta_idx_xy_to_batch_idx=ints(max_tiles),
        cta_idx_xy_to_mn_limit=ints(max_tiles),
        num_non_exiting_ctas=ints(1),
    )


def private_fp4_moe_module():
    """Return the module whose runner owns TokenSpeed's FromLogits tactic policy."""
    return _entrypoints()["get_trtllm_moe_sm100_module"]()


def trtllm_fp4_block_scale_moe(*args, **kwargs):
    """Run FlashInfer FP4 MoE from logits with initialized routing padding.

    Arguments and returned tensors follow FlashInfer's same-named API.
    """
    return _entrypoints()["trtllm_fp4_block_scale_moe"](*args, **kwargs)


def trtllm_fp4_block_scale_routed_moe(*args, **kwargs):
    """Run FlashInfer FP4 MoE from precomputed routing with initialized padding.

    Arguments and returned tensors follow FlashInfer's same-named API.
    """
    return _entrypoints()["trtllm_fp4_block_scale_routed_moe"](*args, **kwargs)


def trtllm_fp4_block_scale_moe_routing_tile_n(*args, **kwargs):
    """The routing tile ``trtllm_fp4_block_scale_routed_moe`` runs with these arguments.

    Arguments and the result follow FlashInfer's same-named API, looked up in
    this module's tactic cache.
    """
    return _entrypoints()["trtllm_fp4_block_scale_moe_routing_tile_n"](*args, **kwargs)
