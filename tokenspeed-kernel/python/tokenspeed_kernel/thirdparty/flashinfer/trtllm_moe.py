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
Kimi-K3 TP8 decode shapes past 128 rows narrow the valid MoE tactics to tile 32.
A cache-key hook applies that policy to the target profile for this private
runner only. The installed package and upstream JIT artifacts remain untouched.

Tuning also skips tactics whose FC1 or FC2 kernel runs a multi-CTA cluster on
trtllm-gen's dynamic persistent scheduler. Such a kernel can retire one CTA of
a cluster while its peer still signals it, which faults with "Cluster target
block not present" (CUDA_EXCEPTION_17) every few million launches under steady
decode (flashinfer-ai/flashinfer#6298). The cache key carries this policy, so
tactics tuned before it re-tune. Only MXFP8 x MXFP4 tuning on SM107 keeps them,
the one combination verified so far rather than the only one the fault spares:
in FlashInfer 0.7.6's sm107a cubins (batched GEMM e28a3f0), every 2-CTA
cluster-persistent FC1 and FC2 kernel of that pair waits on its remotely
signalled barriers before it exits, which the fdba669 cubins of 0.7.2 do not,
and every such tactic matches the reference at Kimi-K3.1 TP8 shapes from 1 to
16384 tokens.
"""

from __future__ import annotations

import functools
import hashlib
import inspect
import re
import types
from dataclasses import replace
from pathlib import Path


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


def _is_kimi_k3_decode_shape(
    *,
    num_tokens: int,
    top_k: int,
    num_experts: int,
    num_local_experts: int,
    hidden_size: int,
    intermediate_size: int,
    mxfp4: bool,
) -> bool:
    # TP8 Kimi-K3 routed experts in the 256 and 512 token buckets (129 to 512
    # decode rows). A few experts take 40% to 50% of the rows, so tile 32
    # streams their weights fewer times than the tiles tuned on balanced routes.
    return (
        mxfp4
        and 256 <= num_tokens <= 512
        and top_k == 16
        and num_experts == 896
        and num_local_experts == 896
        and hidden_size == 3584
        and intermediate_size == 384
    )


def _prefer_tile_32(tactics):
    """Keep the valid tile-32 tactics of a shape whose policy prefers them."""
    # FlashInfer 0.7 returns tvm_ffi.Array tactics; element 0 is tile_tokens_dim.
    selected = [tactic for tactic in tactics if int(tactic[0]) == 32]
    return selected or tactics


# trtllm-gen's TileScheduler::Persistent, the dynamic (cluster launch control) scheduler.
_DYNAMIC_PERSISTENT_SCHEDULER = 1
_CLUSTER_POLICY_TAG = "tokenspeed-no-cluster-persistent-v1"
_SM107_MXFP4_CLUSTER_POLICY_TAG = "tokenspeed-sm107-mxfp4-cluster-persistent-v1"


def _cluster_persistent_verified(
    dtype_act: str, dtype_weights: str, capability: tuple[int, int]
) -> bool:
    """Whether tuning keeps cluster-persistent tactics for these dtypes and device.

    Args:
        dtype_act: ``DtypeTrtllmGen`` name of the activations.
        dtype_weights: ``DtypeTrtllmGen`` name of the weights.
        capability: CUDA compute capability of the device.

    Returns:
        True only for MXFP8 x MXFP4 on SM107, the verified combination.
    """
    return (dtype_act, dtype_weights, capability) == ("MxE4m3", "MxE2m1", (10, 7))


def _cluster_persistent_configs(metainfo: str) -> frozenset[int]:
    """Batched-GEMM configs that run a multi-CTA cluster on the dynamic persistent scheduler.

    Args:
        metainfo: Text of the ``flashinferMetaInfo.h`` a TRT-LLM MoE module
            compiles; its list order is the config index the module uses.

    Returns:
        Indices of those configs in the list.
    """
    length = re.search(r"tllmGenBatchedGemmListLen = (\d+);", metainfo)
    entries = re.split(r"^\{nullptr, 0, ", metainfo, flags=re.M)[1:]
    if length is None or len(entries) != int(length[1]):
        raise RuntimeError(
            "Unsupported flashinferMetaInfo.h list; review the cluster tactic filter."
        )
    configs = set()
    for index, entry in enumerate(entries):
        fields = dict(
            re.findall(
                r"/\* (mClusterDim[XYZ]|mTileScheduler) \*/ (?:gemm::TileScheduler\()?(\d+)",
                entry,
            )
        )
        if len(fields) != 4:
            raise RuntimeError(
                "Unsupported flashinferMetaInfo.h entry; review the cluster tactic filter."
            )
        cluster = (
            int(fields["mClusterDimX"])
            * int(fields["mClusterDimY"])
            * int(fields["mClusterDimZ"])
        )
        if (
            cluster > 1
            and int(fields["mTileScheduler"]) == _DYNAMIC_PERSISTENT_SCHEDULER
        ):
            configs.add(index)
    return frozenset(configs)


@functools.cache
def _module_cluster_persistent_configs(enable_rubin: bool) -> frozenset[int]:
    """``_cluster_persistent_configs`` of the TRT-LLM MoE module FlashInfer loads."""
    from flashinfer.jit.fused_moe import gen_trtllm_gen_fused_moe_sm100_module

    spec = gen_trtllm_gen_fused_moe_sm100_module(enable_rubin=enable_rubin)
    # The first include directory holds the arch-filtered header the module compiles.
    header = Path(spec.extra_include_dirs[0]) / "flashinferMetaInfo.h"
    return _cluster_persistent_configs(header.read_text())


def _without_cluster_persistent(tactics, space, configs: frozenset[int]):
    """Drop the tactics of ``space`` whose FC1 or FC2 config is in ``configs``."""
    unsafe = {
        tactic.tactic
        for tactic in space.all_tactics()
        if tactic.fc1 in configs or tactic.fc2 in configs
    }
    # FlashInfer 0.7 returns tvm_ffi.Array tactics of (tile_tokens_dim, config_index).
    return [
        tactic for tactic in tactics if (int(tactic[0]), int(tactic[1])) not in unsafe
    ]


def _require_tactic_hooks(runner_type: type) -> None:
    for name in ("get_cache_key_extras", "get_valid_tactics"):
        if not any(name in vars(base) for base in runner_type.__mro__):
            raise RuntimeError(
                f"FlashInfer MoE runner no longer defines {name}; "
                "review the private tile-32 adapter."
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
        "through cloned globals; review the private tile-32 adapter."
    )


@functools.cache
def _entrypoints():
    import torch
    from flashinfer.fused_moe import core
    from flashinfer.fused_moe.shared.inputs import MoeRunnerInputs
    from flashinfer.tllm_enums import DtypeTrtllmGen

    _require_tactic_hooks(core.TrtllmMoERunner)

    class TokenSpeedFP4MoERunner(core.TrtllmMoERunner):
        """Keep TokenSpeed's MoE tactic policy separate from upstream tuning caches."""

        def _tile_32_tag(self, num_tokens):
            """The cache-key tag of the tile-32 policy matching this shape, or None."""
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
                return "tokenspeed-qwen38-tile32-v1"
            if _is_kimi_k3_decode_shape(
                **shape, mxfp4=self.dtype_weights == DtypeTrtllmGen.MxE2m1
            ):
                return "tokenspeed-kimi-k3-tile32-v1"
            return None

        def _keeps_cluster_persistent(self, capability: tuple[int, int]) -> bool:
            """Whether tuning keeps cluster-persistent tactics on this device."""
            return _cluster_persistent_verified(
                self.dtype_act.name, self.dtype_weights.name, capability
            )

        def cache_key_for_profile(self, key):
            hidden_index = MoeRunnerInputs._FIELDS.index("hidden_states")
            tag = self._tile_32_tag(key.nearest_profile[hidden_index][0])
            policy = (
                _SM107_MXFP4_CLUSTER_POLICY_TAG
                if self._keeps_cluster_persistent(torch.cuda.get_device_capability())
                else _CLUSTER_POLICY_TAG
            )
            extras = (*key.extras, policy)
            if tag is not None:
                extras = (*extras, tag)
            return replace(key, extras=extras)

        def get_valid_tactics(self, inputs, profile):
            tactics = super().get_valid_tactics(inputs, profile)
            capability = torch.cuda.get_device_capability()
            if tactics and not self._keeps_cluster_persistent(capability):
                # Same module choice as FlashInfer's get_trtllm_moe_sm100_module.
                tactics = _without_cluster_persistent(
                    tactics,
                    self.get_factorized_tactic_space(inputs),
                    _module_cluster_persistent_configs(capability == (10, 7)),
                )
            num_tokens = MoeRunnerInputs.from_list(inputs).hidden_states.shape[0]
            if self._tile_32_tag(num_tokens) is not None:
                return _prefer_tile_32(tactics)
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
    for name in ("trtllm_fp4_block_scale_moe", "trtllm_fp4_block_scale_routed_moe"):
        namespace[name] = _clone(getattr(core, name), namespace)
    _require_runner_rebinding(namespace)
    return namespace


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
