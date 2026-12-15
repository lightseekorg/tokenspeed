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

"""Dense large-M warp pipeline projection coverage on gfx1250."""

import pytest
import torch
from utils import assert_no_triton_compile, is_cdna5

if not is_cdna5():
    pytest.skip("AMD CDNA5 is required", allow_module_level=True)

from tokenspeed_kernel import compile_monitor
from tokenspeed_kernel_amd.ops.gfx1250.gemm.fp16 import mm as mm_mod
from tokenspeed_kernel_amd.ops.gfx1250.gemm.fp16.mm import (
    _wmma_tdm_dense_largem_warp_pipeline_kernel,
    gluon_mm_a16w16_gfx1250,
    gluon_mm_a16w16_largem_gfx1250,
    use_gluon_largem_gfx1250,
)


def _project(a, b):
    """Run into a NaN-filled buffer and check nothing past the output moved."""
    m, n = a.shape[0], b.shape[0]
    storage = torch.full((m * n + 4096,), float("nan"), device="cuda", dtype=a.dtype)
    out = storage[: m * n].view(m, n)
    actual = gluon_mm_a16w16_largem_gfx1250(a, b, out=out)
    assert actual.data_ptr() == out.data_ptr()
    assert torch.isnan(storage[m * n :]).all()
    return actual


# Ragged M and N edges (2112 = 8.25 tiles), an odd K-tile count (4224 / 128),
# and full tiles. The last case is a ragged M edge whose last row of 2x2
# clusters holds one valid row, leaving half of those CTAs without rows, at a
# size the MI450 simulator lane can run.
@pytest.mark.parametrize(
    "m,n,k",
    [(4097, 2112, 7168), (4352, 7168, 4224), (4096, 3072, 512), (4097, 3072, 512)],
)
def test_largem_warp_pipeline_matches_torch(m, n, k):
    torch.manual_seed(m + n + k)
    a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) / k**0.5
    actual = _project(a, b)
    expected = (a.float() @ b.float().T).to(torch.bfloat16)
    torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1e-2)


# Narrow outputs whose 128 x 64 dense tiles fit one wave: the shared expert
# gate/up, a ragged 2112-wide qkv-a and a 12-K-tile projection.
@pytest.mark.parametrize(
    "m,n,k",
    [(512, 1536, 7168), (1280, 1536, 7168), (777, 2112, 7168), (896, 2304, 1536)],
)
def test_largem_narrow_output_runs_dense_tiles(monkeypatch, m, n, k):
    def largem_launch(*args):
        raise AssertionError("expected the dense tiles")

    monkeypatch.setattr(mm_mod, "_launch_largem", largem_launch)
    torch.manual_seed(m + n + k)
    a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) / k**0.5
    actual = _project(a, b)
    expected = (a.float() @ b.float().T).to(torch.bfloat16)
    torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1e-2)


def test_largem_short_k_keeps_largem_tiles(monkeypatch):
    launches = []
    launch = mm_mod._launch_largem
    monkeypatch.setattr(
        mm_mod, "_launch_largem", lambda *args: launches.append(launch(*args))
    )
    torch.manual_seed(512)
    a = torch.randn(512, 512, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(3072, 512, device="cuda", dtype=torch.bfloat16) / 512**0.5
    actual = _project(a, b)
    assert len(launches) == 1
    torch.testing.assert_close(actual, a @ b.T, atol=1e-2, rtol=1e-2)


# Outputs one wave of the dense kernel's 128 x 128 tiles covers: the
# 6288-wide qkvfab through 640 rows, o_proj at 512, a ragged 3648-wide MLA
# qkv-a and a short-K projection.
@pytest.mark.parametrize(
    "m,n,k",
    [
        (512, 6288, 7168),
        (640, 6288, 7168),
        (512, 7168, 1536),
        (640, 3648, 7168),
        (512, 3072, 512),
    ],
)
def test_largem_one_wave_runs_dense_128_tiles(monkeypatch, m, n, k):
    class NoLaunch:
        def __getitem__(self, grid):
            raise AssertionError("expected the dense 128 x 128 tiles")

    assert mm_mod._largem_warp_pipeline_cluster(m, n) is None
    monkeypatch.setattr(mm_mod, "_wmma_tdm_dense_largem_kernel", NoLaunch())
    torch.manual_seed(m + n + k)
    a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) / k**0.5
    actual = _project(a, b)
    expected = (a.float() @ b.float().T).to(torch.bfloat16)
    torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1e-2)


# Past one wave of the dense kernel's 128 x 128 tiles, while one wave of
# 128-row warp pipeline tiles holds the output: qkvfab from 641 rows, latent
# up and the shared down through 1152, a short reduction, ragged rows and
# 7168 x 3584 at 1280 rows, which the 256-row clusters ran before.
@pytest.mark.parametrize(
    "m,n,k",
    [
        (641, 6288, 7168),
        (1024, 6288, 7168),
        (1280, 6288, 7168),
        (1152, 7168, 3584),
        (1024, 7168, 768),
        (1000, 6288, 7168),
        (1280, 3584, 7168),
    ],
)
def test_largem_one_wave_of_128_row_tiles_keeps_the_largem_tiles_bits(
    monkeypatch, m, n, k
):
    """The wave runs the warp pipeline kernel on 128-row tiles and a
    three-slot K ring, and every output has the bits of the large-M kernel's
    128 x 128 tiles, which ran these outputs before."""
    grids = []
    kernel = _wmma_tdm_dense_largem_warp_pipeline_kernel

    class Recorder:
        def __getitem__(self, grid):
            grids.append(grid)
            return kernel[grid]

    assert mm_mod._largem_small_wave(m, n, k)
    monkeypatch.setattr(
        mm_mod, "_wmma_tdm_dense_largem_warp_pipeline_kernel", Recorder()
    )
    torch.manual_seed(m + n + k)
    a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) / k**0.5
    actual = _project(a, b)
    assert grids == [(-(-m // 128) * -(-n // 256),)]
    expected = torch.empty_like(actual)
    mm_mod._launch_largem_tiles(a, b, expected)
    torch.testing.assert_close(actual, expected, atol=0.0, rtol=0.0)
    torch.testing.assert_close(
        actual, (a.float() @ b.float().T).to(torch.bfloat16), atol=1e-2, rtol=1e-2
    )


@pytest.mark.parametrize(
    "m,n,k",
    [
        (640, 6288, 7168),
        (1024, 3584, 7168),
        (1281, 6288, 7168),
        (1280, 7168, 3584),
        (1024, 7168, 256),
        (1024, 1408, 7168),
    ],
)
def test_largem_128_row_wave_leaves_the_other_outputs(m, n, k):
    """One dense wave, more than one wave of 128-row tiles, a reduction
    shorter than the ring and a narrow output keep their kernels."""
    assert not mm_mod._largem_small_wave(m, n, k)


def test_largem_shared_gate_up_leaves_long_batches_to_hipblaslt():
    assert use_gluon_largem_gfx1250(4095, 7168, 1536)
    assert not use_gluon_largem_gfx1250(4096, 7168, 1536)
    assert use_gluon_largem_gfx1250(8192, 7168, 6288)


# Below 4096 rows: wide K3 outputs take the warp pipeline kernel in the cluster
# padding them to the fewest waves (a 2 x 2 cluster pads the 6288-wide qkvfab
# at 2304 rows to 260 CTAs), outputs it would leave under half the CUs keep
# the 128 x 128 kernel.
@pytest.mark.parametrize(
    "m,n,cluster",
    [
        (1536, 7168, (2, 2)),
        (2304, 6288, (2, 1)),
        (2304, 7168, (1, 2)),
        (2800, 5888, (1, 1)),
        (2048, 3584, None),
        (3072, 1536, None),
        (4096, 1536, (2, 2)),
    ],
)
def test_largem_warp_pipeline_cluster(m, n, cluster):
    assert mm_mod._largem_warp_pipeline_cluster(m, n) == cluster


# 8192 rows run 2 x 2 clusters in whole waves 2048 columns at a time; at most
# 256 columns past them go to dense tiles. Wider remainders, exact widths and
# rows whose dense tiles would overflow one wave keep every column.
@pytest.mark.parametrize(
    "m,n,k,bulk_n",
    [
        (8192, 6288, 7168, 6144),
        (7937, 6288, 7168, 6144),
        (8192, 2112, 7168, 2048),
        (8192, 2304, 1536, 2048),
        (8192, 7168, 1536, 7168),
        (8192, 6144, 7168, 6144),
        (4096, 6288, 7168, 6288),
        (16384, 6288, 7168, 6288),
    ],
)
def test_largem_warp_pipeline_bulk_n(m, n, k, bulk_n):
    assert mm_mod._largem_warp_pipeline_bulk_n(m, n, k, (2, 2)) == bulk_n


# Under 512 rows past the most 256-row tiles one round fewer of warp pipeline
# CTAs holds run on their own on reductions from 768 deep, outputs under 4096
# columns only from 3584 deep: qkvfab past 2560 rows, MLA qkv-a (one round
# through 4096 rows) past 4096 and 8192, latent up, o_proj and shared down
# past 2304. So does qkvfab's 512-row tail at 3072 rows, and a longer tail
# that one wave of 128-row warp pipeline tiles holds, which then takes as many
# rows as the wave has room for (latent up 3072 rows as 2048 + 1024). Other
# tails, single rounds, shallower reductions and narrow shallow outputs keep
# one launch.
@pytest.mark.parametrize(
    "m,n,k,lead",
    [
        (2576, 6288, 7168, 2560),
        (3071, 6288, 7168, 2560),
        (3072, 6288, 7168, 2560),
        (3328, 6288, 7168, 2048),
        (5120, 6288, 7168, 3840),
        (5376, 6288, 7168, 4096),
        (2560, 6288, 7168, 2560),
        (8480, 6288, 7168, 8192),
        (3072, 3648, 7168, 3072),
        (2816, 7168, 3584, 1792),
        (3072, 7168, 3584, 2048),
        (3328, 7168, 1536, 2304),
        (5120, 3648, 7168, 3072),
        (4112, 3648, 7168, 4096),
        (8480, 3648, 7168, 8192),
        (2560, 7168, 3584, 2304),
        (2560, 7168, 1536, 2304),
        (2560, 7168, 768, 2304),
        (4352, 7168, 4224, 4352),
        (8208, 7168, 1536, 8208),
        (8480, 2304, 1536, 8480),
        (5376, 3072, 512, 5376),
    ],
)
def test_largem_warp_pipeline_lead(m, n, k, lead):
    cluster = mm_mod._largem_warp_pipeline_cluster(m, n)
    assert mm_mod._warp_pipeline_lead(m, n, k, cluster) == lead


@pytest.mark.parametrize("m,n", [(2816, 6288), (8480, 3648)])
def test_largem_row_tail_matches_launches_of_its_own(m, n):
    k = 7168
    torch.manual_seed(m + n)
    a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) / k**0.5
    lead = mm_mod._warp_pipeline_lead(
        m, n, k, mm_mod._largem_warp_pipeline_cluster(m, n)
    )
    assert lead < m
    actual = _project(a, b)
    expected = (a.float() @ b.float().T).to(torch.bfloat16)
    torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1e-2)
    head = gluon_mm_a16w16_largem_gfx1250(a[:lead], b)
    rest = mm_mod.gluon_wmma_tdm_dense_gfx1250(a[lead:], b, split_k=None)
    torch.testing.assert_close(actual[:lead], head, atol=0, rtol=0)
    torch.testing.assert_close(actual[lead:], rest, atol=0, rtol=0)


@pytest.mark.parametrize(
    "m,n,k", [(3072, 7168, 3584), (3328, 6288, 7168), (5376, 7168, 1536)]
)
def test_largem_row_tail_on_128_row_tiles_keeps_one_launch_bits(monkeypatch, m, n, k):
    """A tail one wave of 128-row warp pipeline tiles holds runs there, the
    rows before it as a launch of their own, and every row has the bits the
    cluster tiles give the whole output in one launch."""
    lead = mm_mod._warp_pipeline_lead(
        m, n, k, mm_mod._largem_warp_pipeline_cluster(m, n)
    )
    assert lead < m and mm_mod._largem_small_wave(m - lead, n, k)
    torch.manual_seed(m + n + k)
    a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) / k**0.5
    actual = _project(a, b)
    head = gluon_mm_a16w16_largem_gfx1250(a[:lead], b)
    rest = torch.empty((m - lead, n), device="cuda", dtype=torch.bfloat16)
    mm_mod._launch_largem_tiles(a[lead:], b, rest)
    torch.testing.assert_close(actual[:lead], head, atol=0, rtol=0)
    torch.testing.assert_close(actual[lead:], rest, atol=0, rtol=0)
    monkeypatch.setattr(mm_mod, "_warp_pipeline_lead", lambda m, n, k, cluster: m)
    torch.testing.assert_close(actual, _project(a, b), atol=0, rtol=0)


def test_largem_qkvfab_largem_row_tail_keeps_one_launch_bits(monkeypatch):
    m, n, k = 3072, 6288, 7168
    torch.manual_seed(m + n)
    a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) / k**0.5
    grids = []
    kernel = mm_mod._wmma_tdm_dense_largem_kernel

    class Recorder:
        def __getitem__(self, grid):
            grids.append(grid)
            return kernel[grid]

    monkeypatch.setattr(mm_mod, "_wmma_tdm_dense_largem_kernel", Recorder())
    actual = _project(a, b)
    assert grids == [(4 * 50,)]
    monkeypatch.setattr(mm_mod, "_warp_pipeline_lead", lambda m, n, k, c: m)
    whole = _project(a, b)
    torch.testing.assert_close(actual, whole, atol=0, rtol=0)


@pytest.mark.parametrize("m,n,k", [(8192, 6288, 7168), (7937, 2304, 1536)])
def test_largem_warp_pipeline_wave_tail_matches_torch(monkeypatch, m, n, k):
    torch.manual_seed(m + n + k)
    a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) / k**0.5
    bulk_n = mm_mod._largem_warp_pipeline_bulk_n(m, n, k, (2, 2))
    assert bulk_n < n
    actual = _project(a, b)
    expected = (a.float() @ b.float().T).to(torch.bfloat16)
    torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1e-2)
    # The leading columns keep the bits of the warp pipeline run over all.
    monkeypatch.setattr(mm_mod, "_largem_warp_pipeline_bulk_n", lambda m, n, k, c: n)
    whole = _project(a, b)
    torch.testing.assert_close(actual[:, :bulk_n], whole[:, :bulk_n], atol=0, rtol=0)


@pytest.mark.parametrize(
    "m,n,k", [(1537, 7168, 768), (2304, 6288, 1024), (2800, 5888, 1024)]
)
def test_largem_warp_pipeline_below_wide_m_matches_torch(m, n, k):
    torch.manual_seed(m + n + k)
    a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) / k**0.5
    _wmma_tdm_dense_largem_warp_pipeline_kernel.device_caches.clear()
    actual = mm_mod.gluon_mm_a16w16_gfx1250(a, b, torch.bfloat16)
    assert _wmma_tdm_dense_largem_warp_pipeline_kernel.device_caches
    expected = (a.float() @ b.float().T).to(torch.bfloat16)
    torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1e-2)


def test_largem_warp_pipeline_row_counts_reuse_compilation():
    torch.manual_seed(1250)
    k, n = 1536, 2304
    a = torch.randn(8192, k, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) / k**0.5
    _project(a[:4096], b)
    with assert_no_triton_compile(_wmma_tdm_dense_largem_warp_pipeline_kernel):
        for rows in (4097, 6096, 8144, 8192):
            actual = _project(a[:rows], b)
            torch.testing.assert_close(actual, a[:rows] @ b.T, atol=1e-2, rtol=1e-2)


def test_largem_warp_pipeline_compiles_under_compile_monitor():
    # Serving installs the compile monitor, whose JIT hooks serialize every
    # launch argument; the kernel must compile with them in place.
    torch.manual_seed(7)
    a = torch.randn(4096, 512, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(3072, 512, device="cuda", dtype=torch.bfloat16) / 512**0.5
    _wmma_tdm_dense_largem_warp_pipeline_kernel.device_caches.clear()
    compile_monitor.install_compile_monitor("warn")
    try:
        actual = _project(a, b)
    finally:
        compile_monitor.uninstall_compile_monitor()
    torch.testing.assert_close(actual, a @ b.T, atol=1e-2, rtol=1e-2)


def test_largem_warp_pipeline_fp32_output_row_strided_a():
    # The general BF16 GEMM reaches the warp pipeline kernel too: FP32 output and
    # activations with a row stride wider than K.
    m, n, k = 4160, 1536, 1024
    torch.manual_seed(4160)
    storage = torch.randn(m, 2 * k, device="cuda", dtype=torch.bfloat16)
    a = storage[:, k:]
    b = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) / k**0.5
    _wmma_tdm_dense_largem_warp_pipeline_kernel.device_caches.clear()
    actual = gluon_mm_a16w16_gfx1250(a, b, torch.float32)
    # The FP32-output specialization was compiled, so this shape ran here.
    assert _wmma_tdm_dense_largem_warp_pipeline_kernel.device_caches
    assert actual.dtype == torch.float32
    expected = a.double() @ b.double().T
    torch.testing.assert_close(actual.double(), expected, atol=2e-4, rtol=2e-4)
