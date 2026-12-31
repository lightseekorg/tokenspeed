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

"""cached_launch launches exactly the kernel Triton's own run would select."""

import gc
import weakref

import pytest
import torch
from utils import (
    assert_no_triton_compile,
    is_amd,
    is_cdna4,
    launched_constexpr,
    recorded_kernel_launches,
    recorded_triton_launches,
)

if not is_amd():
    pytest.skip("AMD GPU is required", allow_module_level=True)

from tokenspeed_kernel.ops.activation.triton import (  # noqa: E402
    _silu_and_mul_kernel,
    silu_and_mul,
)
from tokenspeed_kernel.ops.quantization.triton import (  # noqa: E402
    _silu_and_mul_fp8_group32_ue8m0,
    triton_silu_and_mul_fp8_group32_ue8m0,
)
from tokenspeed_kernel_amd._triton import gl, gluon, tl, triton  # noqa: E402
from tokenspeed_kernel_amd.launch_cache import cached_launch  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.quantization import (  # noqa: E402
    gluon_quantize_fp8_group32_ue8m0_gfx950,
    launch_gluon_quantize_fp8_group32_ue8m0_gfx950,
)
from tokenspeed_kernel_amd.ops.gfx950.transform.hadamard import (  # noqa: E402
    gluon_hadamard_transform_128_gfx950,
    launch_gluon_hadamard_transform_128_gfx950,
)


@cached_launch
@triton.jit
def _scaled_copy_kernel(
    src,
    dst,
    bias,
    num_elements,
    src_offset,
    scale,
    FLAG: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < num_elements
    values = tl.load(src + src_offset + offsets, mask=mask).to(tl.float32)
    if bias is not None:
        values += tl.load(bias + offsets, mask=mask).to(tl.float32)
    if FLAG:
        values = values * scale
    tl.store(dst + offsets, values.to(dst.dtype.element_ty), mask=mask)


@cached_launch
@gluon.jit
def _gluon_copy_kernel(src, dst, num_elements, BLOCK: gl.constexpr):
    layout: gl.constexpr = gl.BlockedLayout([1], [64], [4], [0])
    offsets = gl.program_id(0) * BLOCK + gl.arange(0, BLOCK, layout)
    mask = offsets < num_elements
    gl.store(dst + offsets, gl.load(src + offsets, mask=mask), mask=mask)


@cached_launch
@triton.jit
def _hooked_copy_kernel(src, dst, num_elements, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < num_elements
    tl.store(dst + offsets, tl.load(src + offsets, mask=mask), mask=mask)


def _expected_kernel(kernel, grid, *args, **kwargs):
    """The compiled kernel Triton's run selects for these arguments."""
    return kernel.warmup(*args, grid=grid, **kwargs)


def _reference(src, bias, num_elements, src_offset, scale, flag):
    values = src.view(-1)[src_offset : src_offset + num_elements].float()
    if bias is not None:
        values = values + bias.view(-1)[:num_elements].float()
    if flag:
        values = values * scale
    return values


def _launch_cases(device):
    """Argument variants that change Triton's specialization of some argument."""
    n = 1000
    small = torch.randn(4096, dtype=torch.bfloat16, device=device)
    bias = torch.randn(4096, dtype=torch.bfloat16, device=device)
    # A view whose pointer is 2 bytes past a 16-byte boundary: no "D".
    unaligned = small[1:]
    parameter = torch.nn.Parameter(small.clone(), requires_grad=False)
    # A view into a storage beyond the 2 GB buffer range: no "S".
    big = torch.empty(2**31 + 4096, dtype=torch.uint8, device=device)
    big_view = big[: 2 * 4096].view(torch.bfloat16)
    big_view.copy_(small)
    return [
        dict(src=small, bias=None, n=n, src_offset=0, scale=2.0, flag=True),
        dict(src=small, bias=bias, n=n, src_offset=0, scale=0.5, flag=True),
        dict(src=small, bias=bias, n=n, src_offset=0, scale=0.5, flag=False),
        dict(src=unaligned, bias=None, n=n, src_offset=0, scale=2.0, flag=True),
        dict(src=parameter, bias=None, n=n, src_offset=0, scale=2.0, flag=True),
        dict(src=big_view, bias=None, n=n, src_offset=0, scale=2.0, flag=True),
        # Integer specialization classes: 1, multiples of 16, others, > int32.
        dict(src=small, bias=None, n=1, src_offset=0, scale=2.0, flag=True),
        dict(src=small, bias=None, n=1024, src_offset=16, scale=2.0, flag=True),
        dict(src=small, bias=None, n=999, src_offset=3, scale=2.0, flag=True),
    ]


def _launch(case, dst, **options):
    args = (
        case["src"],
        dst,
        case["bias"],
        case["n"],
        case["src_offset"],
        case["scale"],
    )
    grid = (triton.cdiv(case["n"], 256),)
    expected = _expected_kernel(
        _scaled_copy_kernel, grid, *args, FLAG=case["flag"], BLOCK=256, **options
    )
    launched = _scaled_copy_kernel[grid](*args, FLAG=case["flag"], BLOCK=256, **options)
    return expected, launched


def test_hits_launch_the_kernel_triton_selects():
    device = torch.device("cuda")
    cases = _launch_cases(device)
    dst = torch.empty(4096, dtype=torch.float32, device=device)
    for _ in range(2):  # first pass fills the launch keys, second hits them
        for case in cases:
            dst.zero_()
            expected, launched = _launch(case, dst)
            assert launched is expected
            torch.cuda.synchronize()
            reference = _reference(
                case["src"],
                case["bias"],
                case["n"],
                case["src_offset"],
                case["scale"],
                case["flag"],
            )
            torch.testing.assert_close(dst[: case["n"]], reference, atol=0, rtol=0)


def test_specialization_changes_select_new_kernels():
    device = torch.device("cuda")
    small = torch.randn(4096, dtype=torch.bfloat16, device=device)
    big = torch.empty(2**31 + 4096, dtype=torch.uint8, device=device)
    big_view = big[: 2 * 4096].view(torch.bfloat16)
    dst = torch.empty(4096, dtype=torch.float32, device=device)
    variants = {
        "aligned": small,
        "unaligned": small[1:],
        "beyond_buffer_range": big_view,
    }
    kernels = {}
    for name, src in variants.items():
        case = dict(src=src, bias=None, n=1000, src_offset=0, scale=1.0, flag=False)
        expected, launched = _launch(case, dst)
        assert launched is expected
        kernels[name] = launched
    # Each variant compiles its own binary; a cached key must never reuse one.
    assert len({id(kernel) for kernel in kernels.values()}) == len(kernels)


def test_int64_arguments_get_their_own_key():
    device = torch.device("cuda")
    src = torch.randn(4096, dtype=torch.bfloat16, device=device)
    dst = torch.empty(4096, dtype=torch.float32, device=device)
    _launch(dict(src=src, bias=None, n=1000, src_offset=16, scale=1.0, flag=False), dst)
    # An offset past int32 makes Triton compile an i64 argument. Launching it
    # would read out of bounds, so compare the keys and Triton's selections.
    keys = [
        _scaled_copy_kernel._bind(
            src, dst, None, 1000, offset, 1.0, FLAG=False, BLOCK=256
        )[0]
        for offset in (16, 2**31 + 16)
    ]
    assert keys[0] != keys[1]
    selected = [
        _expected_kernel(
            _scaled_copy_kernel,
            (4,),
            src,
            dst,
            None,
            1000,
            offset,
            1.0,
            FLAG=False,
            BLOCK=256,
        )
        for offset in (16, 2**31 + 16)
    ]
    assert selected[0] is not selected[1]


def test_launch_options_are_part_of_the_key():
    device = torch.device("cuda")
    src = torch.randn(4096, dtype=torch.bfloat16, device=device)
    dst = torch.empty(4096, dtype=torch.float32, device=device)
    case = dict(src=src, bias=None, n=1000, src_offset=0, scale=1.0, flag=False)
    expected_4, launched_4 = _launch(case, dst, num_warps=4)
    expected_8, launched_8 = _launch(case, dst, num_warps=8)
    assert launched_4 is expected_4
    assert launched_8 is expected_8
    assert launched_4 is not launched_8


def test_dict_launch_options_key_by_their_items():
    from tokenspeed_kernel_amd._extern import extern_compile_options

    device = torch.device("cuda")
    src = torch.randn(4096, dtype=torch.bfloat16, device=device)
    dst = torch.empty(4096, dtype=torch.bfloat16, device=device)
    expected = _gluon_copy_kernel.warmup(
        src, dst, 1000, grid=(4,), BLOCK=256, **extern_compile_options()
    )
    for _ in range(2):
        launched = _gluon_copy_kernel[(4,)](
            src, dst, 1000, BLOCK=256, **extern_compile_options()
        )
        assert launched is expected


def test_repeat_launches_do_not_compile():
    device = torch.device("cuda")
    src = torch.randn(4096, dtype=torch.bfloat16, device=device)
    dst = torch.empty(4096, dtype=torch.bfloat16, device=device)
    _gluon_copy_kernel[(4,)](src, dst, 1000, BLOCK=256)
    with assert_no_triton_compile(_gluon_copy_kernel):
        for num_elements in (999, 1000, 1001, 1003):
            _gluon_copy_kernel[(4,)](src, dst, num_elements, BLOCK=256)
    torch.cuda.synchronize()
    torch.testing.assert_close(dst[:1003], src[:1003], atol=0, rtol=0)


def test_launch_hooks_see_cached_launches():
    device = torch.device("cuda")
    src = torch.randn(4096, dtype=torch.bfloat16, device=device)
    dst = torch.empty(4096, dtype=torch.bfloat16, device=device)
    _gluon_copy_kernel[(4,)](src, dst, 1000, BLOCK=256)
    with recorded_triton_launches() as names:
        for _ in range(3):
            _gluon_copy_kernel[(4,)](src, dst, 1000, BLOCK=256)
    assert names == ["_gluon_copy_kernel"] * 3


def test_recorded_launches_name_the_selected_binary():
    """Tests observe which binary a cached launch selected through the launch
    hook, as they would for a kernel launched through JITFunction.run."""
    device = torch.device("cuda")
    src = torch.randn(4096, dtype=torch.bfloat16, device=device)
    dst = torch.empty(4096, dtype=torch.float32, device=device)
    case = dict(src=src, bias=None, n=1000, src_offset=0, scale=1.0, flag=False)
    with recorded_kernel_launches(_scaled_copy_kernel) as (launched,):
        expected_off, _ = _launch(case, dst)  # a miss, then hits
        _launch(case, dst)
        expected_on, _ = _launch(dict(case, flag=True), dst)
    assert launched == [expected_off, expected_off, expected_on]
    assert launched_constexpr(_scaled_copy_kernel, launched[0], "FLAG") is False
    assert launched_constexpr(_scaled_copy_kernel, launched[2], "FLAG") is True
    assert launched[0].metadata.num_warps == 4


def _hadamard(x):
    return launch_gluon_hadamard_transform_128_gfx950(x, scale=0.5)


def _silu_and_mul_fp8(x):
    return triton_silu_and_mul_fp8_group32_ue8m0(x, limit=None)


@pytest.mark.skipif(not is_cdna4(), reason="GFX950 kernels")
@pytest.mark.parametrize(
    ("op", "kernel"),
    [
        (
            launch_gluon_quantize_fp8_group32_ue8m0_gfx950,
            gluon_quantize_fp8_group32_ue8m0_gfx950,
        ),
        (_hadamard, gluon_hadamard_transform_128_gfx950),
        (_silu_and_mul_fp8, _silu_and_mul_fp8_group32_ue8m0),
        (silu_and_mul, _silu_and_mul_kernel),
    ],
)
def test_prefill_kernels_repeat_the_first_launch(op, kernel):
    """A prefill op's repeat launch selects the binary of its first launch and
    returns the same bits, also after a launch on other rows."""
    x = torch.randn(64, 1024, dtype=torch.bfloat16, device="cuda")
    other = torch.randn(64, 1024, dtype=torch.bfloat16, device="cuda")
    kernel.device_caches.clear()  # the first launch takes Triton's run
    with recorded_kernel_launches(kernel) as (launched,):
        first, between, repeat = op(x), op(other), op(x)
    assert len(launched) == 3
    # The launches took the cached path, which builds the binder.
    assert kernel._bind is not None
    assert launched[1] is launched[0] and launched[2] is launched[0]
    if isinstance(first, torch.Tensor):
        first, between, repeat = (first,), (between,), (repeat,)
    for a, b in zip(first, repeat, strict=True):
        torch.testing.assert_close(b, a, atol=0, rtol=0)
    assert not torch.equal(between[0], first[0])


def test_cleared_device_caches_retire_cached_launches():
    device = torch.device("cuda")
    src = torch.randn(4096, dtype=torch.bfloat16, device=device)
    dst = torch.empty(4096, dtype=torch.bfloat16, device=device)
    first = _gluon_copy_kernel[(4,)](src, dst, 1000, BLOCK=256)
    _gluon_copy_kernel.device_caches.clear()
    again = _gluon_copy_kernel[(4,)](src, dst, 1000, BLOCK=256)
    # The launch went back through Triton, which loaded a fresh kernel.
    assert again is not first
    assert again is _gluon_copy_kernel[(4,)](src, dst, 1000, BLOCK=256)


def test_cleared_device_caches_release_their_kernels():
    """After device_caches is cleared and the kernel launches again, no
    launch entry keeps the old binaries alive."""
    device = torch.device("cuda")
    src = torch.randn(4096, dtype=torch.bfloat16, device=device)
    dst = torch.empty(4096, dtype=torch.bfloat16, device=device)
    # 1024 elements, a multiple of 16, specialize apart from 1000.
    old = [
        weakref.ref(_gluon_copy_kernel[(4,)](src, dst, n, BLOCK=256))
        for n in (1000, 1024)
    ]
    assert old[0]() is not old[1]()
    _gluon_copy_kernel.device_caches.clear()
    _gluon_copy_kernel[(4,)](src, dst, 1000, BLOCK=256)
    gc.collect()
    assert [ref() for ref in old] == [None, None]


def test_a_stages_inspection_hook_keys_cached_launches():
    """A process-wide stages inspection hook, such as the one Petit's library
    linker installs, keeps repeat launches on the cache: they launch the
    kernel warmup selects with the hook, and a new hook hash gets its own key
    and compile."""
    device = torch.device("cuda")
    src = torch.randn(4096, dtype=torch.bfloat16, device=device)
    dst = torch.empty(4096, dtype=torch.bfloat16, device=device)
    digest = "0"

    def hook(*args):
        # Triton calls it with no arguments for its key, then with the
        # compile stages to inspect.
        if not args:
            return "launch-cache-test", digest

    def launch():
        return _hooked_copy_kernel[(4,)](src, dst, 1000, BLOCK=256)

    def selected():
        return _expected_kernel(_hooked_copy_kernel, (4,), src, dst, 1000, BLOCK=256)

    previous = triton.knobs.runtime.add_stages_inspection_hook
    triton.knobs.runtime.add_stages_inspection_hook = hook
    try:
        first = launch()
        assert first is selected()
        with assert_no_triton_compile(_hooked_copy_kernel):
            assert all(launch() is first for _ in range(3))
        # The launches took the cached path, which builds the binder.
        assert _hooked_copy_kernel._bind is not None
        digest = "1"
        rehashed = launch()
        assert rehashed is not first
        assert rehashed is selected()
    finally:
        triton.knobs.runtime.add_stages_inspection_hook = previous
    torch.cuda.synchronize()
    torch.testing.assert_close(dst[:1000], src[:1000], atol=0, rtol=0)


def test_callable_grid_receives_bound_arguments():
    device = torch.device("cuda")
    src = torch.randn(4096, dtype=torch.bfloat16, device=device)
    dst = torch.zeros(4096, dtype=torch.bfloat16, device=device)
    seen = []

    def grid(meta):
        seen.append(meta["num_elements"])
        return (triton.cdiv(meta["num_elements"], meta["BLOCK"]),)

    for num_elements in (1000, 1000, 2000):
        _gluon_copy_kernel[grid](src, dst, num_elements, BLOCK=256)
    torch.cuda.synchronize()
    assert seen == [1000, 1000, 2000]
    torch.testing.assert_close(dst[:2000], src[:2000], atol=0, rtol=0)


def test_rejects_non_jit_objects():
    with pytest.raises(TypeError, match="triton.jit or gluon.jit"):
        cached_launch(lambda: None)
