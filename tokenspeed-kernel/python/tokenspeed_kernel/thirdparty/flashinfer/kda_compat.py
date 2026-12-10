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

"""Private FlashInfer KDA chain with ordered TMEM output reads and reuse."""

import importlib.util
import sys
from functools import cache
from types import ModuleType


@cache
def get_kda_module() -> ModuleType:
    """Keep the pinned native chain's output handoff ordered across warps."""
    import cutlass
    import cutlass.cute as cute
    import flashinfer
    from flashinfer.kda_kernels import kda_chunked_bt16 as native

    if flashinfer.__version__ != "0.7.7":
        raise RuntimeError("The KDA output ordering patch requires FlashInfer 0.7.7")
    # Compile a private copy so other FlashInfer users keep their own entrypoints.
    spec = importlib.util.spec_from_file_location(
        f"{native.__package__}._tokenspeed_kda", native.__file__
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    load_output = module.tcgen05_chain_load_qstate_output_tmem
    prims = module.prims

    @cute.jit
    def ordered_output(
        tmem_raw_addr,
        o_smem,
        warp_idx,
        lane,
        o_stage_base,
        qstate_acc_stage,
        scale: cutlass.Float32,
        output_dtype: cutlass.Constexpr,
    ):
        # The caller waited for the MMA commit on a different warp. Order the
        # asynchronous TMEM read after that wait, then before the ready arrival
        # that permits the issuer to reuse this accumulator slot.
        prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
        load_output(
            tmem_raw_addr,
            o_smem,
            warp_idx,
            lane,
            o_stage_base,
            qstate_acc_stage,
            scale,
            output_dtype,
        )
        prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)

    module.tcgen05_chain_load_qstate_output_tmem = ordered_output
    return module
