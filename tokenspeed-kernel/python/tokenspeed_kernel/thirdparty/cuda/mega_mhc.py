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

"""Optional DeepGEMM shifted mHC adapter, with caller-owned BF16 outputs."""

import inspect
import re
import typing
from functools import lru_cache

import torch
from tokenspeed_kernel.platform import pdl_enabled, prepare_cuda_toolkit_env
from tokenspeed_kernel.thirdparty.cuda._deep_gemm_workspace import (
    DeepGemmStreamWorkspace,
)

_stream_workspace = DeepGemmStreamWorkspace("mega_mhc")


@lru_cache(maxsize=1)
def _api():
    prepare_cuda_toolkit_env()
    import deep_gemm

    if not callable(getattr(deep_gemm, "mega_mhc", None)):
        raise ImportError("Installed DeepGEMM does not expose mega_mhc")
    return deep_gemm


@lru_cache(maxsize=1)
def is_mega_mhc_available() -> bool:
    try:
        _api()
    except (ImportError, OSError):
        return False
    return True


# The mega_mhc keywords that write MegaMoE's staging buffers.
_DIRECT_STAGING_KEYWORDS = ("y_routed_sf", "y_shared_sf", "shared_sf_block_m")


@lru_cache(maxsize=1)
def is_mega_mhc_direct_staging_available() -> bool:
    """Whether the installed DeepGEMM mega_mhc takes MegaMoE staging targets."""
    if not is_mega_mhc_available():
        return False
    fn = _api().mega_mhc
    try:
        params = inspect.signature(fn, follow_wrapped=True).parameters
    except (TypeError, ValueError):
        # Native bindings may not expose a signature.
        params = None
    if params is not None:
        if all(name in params for name in _DIRECT_STAGING_KEYWORDS):
            return True
        if not any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
            return False
    # A wrapper taking **kwargs, or a nanobind/pybind11 binding, lists the
    # keywords its native function takes in its docstring.
    docs = [fn.__doc__ or ""]
    wrapped = getattr(fn, "__wrapped__", None)
    if wrapped is not None:
        docs.append(wrapped.__doc__ or "")
    text = "\n".join(docs)
    return all(
        re.search(rf"\b{name}\b", text) is not None for name in _DIRECT_STAGING_KEYWORDS
    )


@lru_cache(maxsize=1)
def is_mega_mhc_optional_y_bf16_available() -> bool:
    """Whether the installed DeepGEMM mega_mhc accepts ``y_bf16=None``."""
    if not is_mega_mhc_available():
        return False
    fn = _api().mega_mhc
    try:
        params = inspect.signature(fn, follow_wrapped=True).parameters
    except (TypeError, ValueError):
        params = None
    if params is not None and "y_bf16" in params:
        if params["y_bf16"].default is None:
            return True
        ann = params["y_bf16"].annotation
        if ann is not inspect.Parameter.empty:
            ann_str = str(ann)
            return (
                type(None) in typing.get_args(ann)
                or "Optional[" in ann_str
                or "None" in ann_str
            )
    docs = [fn.__doc__ or ""]
    wrapped = getattr(fn, "__wrapped__", None)
    if wrapped is not None:
        docs.append(wrapped.__doc__ or "")
    text = "\n".join(docs)
    return (
        re.search(
            r"\by_bf16\s*:\s*"
            r"(?:(?:typing\.)?Optional\[|None\s*\||[^,)\n]*\|\s*None|[^,)\n]*=\s*None)",
            text,
        )
        is not None
    )


def _launch(
    x,
    residual,
    pre,
    post,
    comb,
    weight,
    scale,
    base,
    rms_eps,
    hc_eps,
    sinkhorn_iters,
    norm_weight,
    norm_eps,
    quantize_fp8,
    store_y_bf16,
    direct_targets,
):
    if not store_y_bf16 and not quantize_fp8:
        raise ValueError("store_y_bf16=False requires FP8 quantization")
    api = _api()
    if api.get_pdl() != pdl_enabled():
        api.set_pdl(pdl_enabled())
    new_residual = torch.empty_like(residual)
    y = torch.empty_like(x) if store_y_bf16 else None
    new_pre, new_post, new_comb = (
        torch.empty_like(tensor) for tensor in (pre, post, comb)
    )
    tokens, hidden = x.shape
    y_fp8 = y_sf = None
    direct_kwargs = {}
    if direct_targets is not None:
        # MegaMoE's symmetric buffer takes the codes, the routed scales
        # row-major and the shared expert's scales for its BLOCK_M.
        y_fp8, y_routed_sf, y_shared_sf, shared_sf_block_m = direct_targets
        direct_kwargs = {
            "y_routed_sf": y_routed_sf,
            "y_shared_sf": y_shared_sf,
            "shared_sf_block_m": int(shared_sf_block_m),
        }
    elif quantize_fp8:
        # Packed group-32 scales, MN-major with the token count padded to four
        # so every column starts 16-byte aligned for TMA.
        y_fp8 = torch.empty_like(x, dtype=torch.float8_e4m3fn)
        y_sf = torch.empty(
            hidden // 128, (tokens + 3) // 4 * 4, dtype=torch.int32, device=x.device
        ).mT[:tokens]

    def call_mega_mhc() -> None:
        """Invoke DeepGEMM ``mega_mhc`` with caller-owned output tensors."""
        api.mega_mhc(
            x=x,
            residual=residual,
            shifted_prev_mix=pre.unsqueeze(-1),
            post_mix=post.unsqueeze(-1),
            comb_res_mix=comb,
            fn=weight,
            mix_scales=scale,
            mix_bases=base,
            hc_mult=4,
            hc_norm_eps=rms_eps,
            hc_pre_eps=hc_eps,
            hc_post_scale=2.0,
            sinkhorn_eps=hc_eps,
            num_sinkhorn_iters=sinkhorn_iters,
            rmsnorm_weight=norm_weight,
            rmsnorm_eps=norm_eps,
            rmsnorm_scale=1.0,
            new_residual=new_residual,
            new_prev_mix=new_pre.unsqueeze(-1),
            new_post_mix=new_post.unsqueeze(-1),
            new_comb_res_mix=new_comb,
            y_bf16=y,
            y_fp8=y_fp8,
            y_gemm_sf=y_sf,
            **direct_kwargs,
        )

    _stream_workspace.launch(x.device, call_mega_mhc)
    if direct_targets is not None:
        y_sf = direct_targets[1]
    return new_residual, y, new_pre, new_post, new_comb, y_fp8, y_sf


def shifted_post_pre_norm(
    x,
    residual,
    pre,
    post,
    comb,
    weight,
    scale,
    base,
    rms_eps,
    hc_eps,
    sinkhorn_iters,
    norm_weight,
    norm_eps,
):
    """Return new residual, normalized input and next pre/post/comb coefficients.

    Inputs follow ``try_mhc_shifted_post_pre_norm``. Warm up the capture stream
    before recording. DeepGEMM advances the split-barrier epoch on each launch,
    including graph replays.
    No input is mutated, and no output is retained outside this invocation.
    """
    return _launch(
        x,
        residual,
        pre,
        post,
        comb,
        weight,
        scale,
        base,
        rms_eps,
        hc_eps,
        sinkhorn_iters,
        norm_weight,
        norm_eps,
        False,
        True,
        None,
    )[:5]


def shifted_post_pre_norm_quantize_fp8(
    x,
    residual,
    pre,
    post,
    comb,
    weight,
    scale,
    base,
    rms_eps,
    hc_eps,
    sinkhorn_iters,
    norm_weight,
    norm_eps,
    *,
    store_y_bf16: bool,
    y_fp8_out=None,
    y_routed_sf_out=None,
    y_shared_sf_out=None,
    shared_sf_block_m=None,
):
    """Run shifted post/pre-norm join with FP8 codes and group-32 scales.

    Args:
        x: Contiguous BF16 sublayer output ``[T, H]``.
        residual: Contiguous BF16 residual streams ``[T, 4, H]``.
        pre: Contiguous FP32 carried pre-mix ``[T, 4]``.
        post: Contiguous FP32 post-mix ``[T, 4]``.
        comb: Contiguous FP32 combine mix ``[T, 4, 4]``.
        weight: Contiguous FP32 mixer projection ``[24, 4 * H]``.
        scale: Contiguous FP32 HC scales ``[3]``.
        base: Contiguous FP32 HC biases ``[24]``.
        rms_eps: Epsilon for coefficient RMS normalization.
        hc_eps: Epsilon for pre-mix and Sinkhorn normalization.
        sinkhorn_iters: Positive number of Sinkhorn iterations.
        norm_weight: Contiguous BF16 RMSNorm weight ``[H]``.
        norm_eps: Input RMSNorm epsilon.
        store_y_bf16: Whether to allocate and write BF16 normalized input.
            When False, ``y_bf16=None`` is passed to ``deep_gemm.mega_mhc``.
        y_fp8_out: Optional MegaMoE E4M3 codes destination ``[T, H]``.
        y_routed_sf_out: Optional MegaMoE routed scales destination.
        y_shared_sf_out: Optional MegaMoE shared scales destination.
        shared_sf_block_m: Optional MegaMoE ``BLOCK_M`` tile height.

    Returns:
        7-tuple ``(new_residual, y, new_pre, new_post, new_comb, y_fp8, y_sf)``
        where ``y`` is None when ``store_y_bf16=False``. ``y_fp8`` is E4M3
        ``[T, H]`` and ``y_sf`` is int32 ``[T, H // 128]`` packed group-32
        UE8M0 scales, strided ``(1, T padded to 4)`` for ``fp8_projection``,
        or the caller's MegaMoE codes and routed scales when staging targets
        are supplied.
    """
    supplied = (y_fp8_out, y_routed_sf_out, y_shared_sf_out, shared_sf_block_m)
    if any(v is not None for v in supplied) and any(v is None for v in supplied):
        raise ValueError("MegaMoE staging targets must be supplied together")
    direct_targets = None
    if shared_sf_block_m is not None:
        if not is_mega_mhc_direct_staging_available():
            raise RuntimeError(
                "Installed DeepGEMM mega_mhc cannot write MegaMoE staging buffers"
            )
        direct_targets = supplied
    new_residual, y, new_pre, new_post, new_comb, y_fp8, y_sf = _launch(
        x,
        residual,
        pre,
        post,
        comb,
        weight,
        scale,
        base,
        rms_eps,
        hc_eps,
        sinkhorn_iters,
        norm_weight,
        norm_eps,
        True,
        store_y_bf16,
        direct_targets,
    )
    return new_residual, y, new_pre, new_post, new_comb, y_fp8, y_sf
