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
import threading
from collections.abc import Callable
from functools import lru_cache

import torch
from tokenspeed_kernel.platform import pdl_enabled, prepare_cuda_toolkit_env
from tokenspeed_kernel.workspace import persistent_workspace_region

# Process-wide DeepGEMM stream-barrier registry: DeepGEMM caches one split
# barrier per (device, cuda_stream) in its C++ state, so each stream's first
# launch runs inside persistent_workspace_region.
_stream_lock = threading.Lock()
_initialized_streams: set[tuple[int, int]] = set()


def _launch_in_stream_workspace(
    device: torch.device, launch: Callable[[], None]
) -> None:
    """Run ``launch`` inside the workspace region on a stream's first call.

    DeepGEMM caches one split barrier per CUDA stream on that stream's first
    ``mega_mhc`` launch. Running that launch inside
    ``persistent_workspace_region`` keeps the barrier's address and contents
    across memory releases instead of pinning an ordinary allocator segment.
    """
    device_index = (
        device.index if device.index is not None else torch.cuda.current_device()
    )
    stream_key = (device_index, int(torch.cuda.current_stream(device).cuda_stream))
    if stream_key in _initialized_streams:
        launch()
        return
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "mega_mhc needs an uncaptured launch on this CUDA stream before "
            "graph capture, so its per-stream barrier is allocated in the "
            "workspace region"
        )
    with _stream_lock:
        if stream_key in _initialized_streams:
            launch()
            return
        with persistent_workspace_region():
            launch()
        _initialized_streams.add(stream_key)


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
    direct_targets,
):
    api = _api()
    if api.get_pdl() != pdl_enabled():
        api.set_pdl(pdl_enabled())
    new_residual, y = torch.empty_like(residual), torch.empty_like(x)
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

    _launch_in_stream_workspace(x.device, call_mega_mhc)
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
    y_fp8_out=None,
    y_routed_sf_out=None,
    y_shared_sf_out=None,
    shared_sf_block_m=None,
):
    """Shifted post/pre-norm join that also returns FP8 codes and scales.

    The extra outputs are E4M3 ``[T,H]`` codes and int32 ``[T,H/128]`` packed
    group-32 UE8M0 scales, strided ``(1, T padded to 4)``: the layout
    ``fp8_projection`` reads. The BF16 input is returned as well. Given the
    MegaMoE destinations (``try_mhc_shifted_post_pre_norm_quantize_fp8``),
    the codes and both scale layouts are written there instead, and the
    codes and routed scales are returned.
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
        direct_targets,
    )
    return new_residual, y, new_pre, new_post, new_comb, y_fp8, y_sf
