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

"""Isolated M96 overlay. Generate a specialized subclass of the pinned GVR.

Keep the original launcher, cache and selector untouched for the control and
for any shape outside BF16 M96/K2048 DCP decode. No source checkout edits.
"""

import hashlib
import re
import sys
from pathlib import Path

KERNEL = (
    "tokenspeed_kernel/thirdparty/cute_dsl/gvr_topk/gvr_topk_decode_self_sampling.py"
)
DISPATCH = "tokenspeed_kernel/ops/attention/dsa/deep_gemm.py"
WARMUP = "tokenspeed_kernel/ops/attention/dsa/cute_dsl.py"
HASHES = {
    KERNEL: "80af25dd081e5528c012f5d9fe89c904ec41fe4ddf500124c1860225d17d75b2",
    WARMUP: "3aa46a84385738ba608b0db1f59cfa73bc6e06e4965576585e1b5e724b0976f7",
    DISPATCH: "75d8ffabc11069578fd523b6279a9ee5222902bb9fe4c4162ad83cfc6a6289d0",
}

STORE = """
class GvrDcpKernel(GvrMainKernel):
    @cute.jit
    def _write_candidate(self, logits, virtual, values, out, row, n_row, dst, off, value=None):
        # The KVP caller always uses zero row starts; offsets are local tokens.
        logical = cutlass.Int32(-1)
        score = cutlass.Float32(-float("inf"))
        if off >= cutlass.Int32(0) and off < n_row:
            if cutlass.const_expr(value is None):
                score = cutlass.Float32(logits[row, off])
            else:
                score = cutlass.Float32(value)
            if score > cutlass.Float32(-float("inf")):
                logical = virtual[row, off >> cutlass.Int32(6)] * cutlass.Int32(64) + (off & cutlass.Int32(63))
            else:
                score = cutlass.Float32(-float("inf"))
        out[row, dst] = logical
        values[row, dst] = cutlass.BFloat16(score)

"""

EPILOGUE = """
        if cutlass.const_expr(self.staged_k > 0):
            cute.arch.barrier()
            for item in cutlass.range_constexpr(2):
                dst4 = tidx + cutlass.Int32(item * 1024)
                off4 = out_row[dst4]
                self._write_candidate(logits, virtual, values, out, row, n_row, dst4, off4)

"""

COMPILE = """

def _compile_dcp96(tpl, pdl, mode):
    assert tpl[0] == 1024 and not tpl[5]
    kern = GvrDcpKernel(*tpl[:6], varlen=True, hint_free=True, prefill=True,
                        dtype=cutlass.BFloat16, pdl=pdl,
                        staged_k=2048 if mode == "stage" else 0)
    assert kern.vstg and not kern.v16 and not kern.split
    kern.direct = mode != "stage"
    kern.reuse = mode == "reuse"
    def tensor(dtype, shape, align=16):
        return _crt.make_fake_compact_tensor(dtype, shape,
            stride_order=tuple(reversed(range(len(shape)))), assumed_align=align)
    return cute.compile(
        kern, tensor(cutlass.BFloat16, (96, cute.sym_int())),
        tensor(Int32, (96,), 4), tensor(Int32, (96, 2048)),
        tensor(Int32, (96, cute.sym_int())), tensor(cutlass.BFloat16, (96, 2048)),
        tensor(Int32, (cute.sym_int(),)), *([Int32(0)] * 11),
        tensor(Int32, (96,), 4), *([Int32(0)] * 5),
        stream=_crt.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi")
"""

DISPATCH_HELPER = """

_dcp96_mode = "base"
_dcp96_plans = {}
_dcp96_hits = {}
_dcp96_reported = False


def _plan_dcp96(d, pdl, mode):
    from tokenspeed_kernel.ops.attention.dsa.cute_dsl import _gvr_host as host
    key = (d, pdl, mode)
    if key not in _dcp96_plans:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("GVR DCP96 needs eager warmup before capture")
        sms, sm = host._unpack_device_profile(host._device_profile_key(d))
        wave = host._prefill_wave_sms(sms, sm)
        assert host._prefill_tier(96, 32768, 2048, wave) == 0
        plan = host._route_streaming_16bit(host._prefill_tier_rows(wave)[0],
            32768, 32768, 2048, True, torch.bfloat16, sms, sm, wave_budget=wave)
        assert plan["kernel"] == "main" and plan["rt"]["R"] == 1
        fn = host._device()._compile_dcp96(tuple(plan["tpl"]), pdl, mode)
        # Reuse the pinned launcher's sampling controls rather than approximating them.
        _, _, bounds, tail = host._prefill_launcher(0, 2048, 32768, torch.bfloat16,
                                                  False, False, sms, sm, pdl=pdl)
        _dcp96_plans[key] = fn, bounds, tail
        print("GVR96_PLAN", mode, plan["tpl"], pdl, flush=True)
    return _dcp96_plans[key]


def _run_dcp96(logits, virtual, lengths, scores_out, mode):
    global _dcp96_reported
    from tokenspeed_kernel.ops.attention.dsa.cute_dsl import _gvr_host as host, gvr_workspace
    fn, bounds, tail = _plan_dcp96(logits.get_device(), pdl_enabled(), mode)
    logical = torch.empty((96, 2048), dtype=torch.int32, device=logits.device)
    ws = host.kernel_view(gvr_workspace(logits.device))
    fn(logits, lengths.reshape(-1), logical, virtual, scores_out, ws,
       0, logits.stride(0), 2048, *bounds, 1, 0, 0, 0, 0, 0,
       _zero_row_starts(96, logits.device), *tail)
    _dcp96_hits[mode] = _dcp96_hits.get(mode, 0) + 1
    if not _dcp96_reported and torch.cuda.is_current_stream_capturing():
        print(f"GVR96_CAPTURE {torch.distributed.get_rank()} {mode} {virtual.shape[1]}", flush=True)
        _dcp96_reported = True
    return logical, scores_out
"""

HOOK = """        if (_dcp96_mode != "base" and topk == 2048 and page_size == 64
                and scores.shape[0] == 96 and scores.shape[1] >= 32768
                and scores.dtype == torch.bfloat16 and not initial_tokens and not local_tokens
                and positions.shape == (96, scores.shape[1] // 64)
                and positions.is_contiguous() and positions.dtype == torch.int32
                and lengths.is_contiguous() and lengths.dtype == torch.int32
                and scores_out is not None and scores_out.shape == (96, 2048)
                and scores_out.is_contiguous() and scores_out.dtype == torch.bfloat16
                and positions.data_ptr() % 16 == 0 and scores_out.data_ptr() % 16 == 0):
            return _run_dcp96(gvr_rows, positions, lengths, scores_out, _dcp96_mode)
"""


def specialization(text):
    # Reuse the exact selection code from this revision, including its slow
    # refinement and fallback arms. Only redirect the final offset stores.
    start = text.index("    @cute.jit\n    def _ballot_pair_emit(")
    end = text.index(
        "\n# ---------------------------------------------------------------------------\n# compile cache",
        start,
    )
    body = text[start:end]
    a = body.index(
        "        if cutlass.const_expr(self.staged_k > 0):\n            cute.arch.barrier()"
    )
    b = body.index("    # host launcher", a)
    body = body[:a] + EPILOGUE + body[b:]
    body = body.replace(
        "        out: cute.Tensor,\n",
        "        out: cute.Tensor,\n"
        "        virtual: cute.Tensor,\n        values: cute.Tensor,\n",
    )
    body = body.replace(
        "            out,\n            ws,",
        "            out,\n            virtual,\n            values,\n            ws,",
    )
    assert body.count("virtual: cute.Tensor") == 2 and "            virtual,\n" in body
    body = body.replace(
        "out_row, s_scal, lane\n",
        "out_row, s_scal, lane, logits, virtual, values, out, row, n_row\n",
    )
    body, n = re.subn(
        r"(\bout_row,\s*s_scal,\s*lane,)(?=\s*\))",
        r"\1 logits, virtual, values, out, row, n_row,",
        body,
    )
    assert n == 6, n

    # Keep the existing stores for the staged specialization. Three main
    # winner paths have a lossless FP32 expansion of the BF16 score in xv.
    def emit(match):
        indent, dst, off = match.groups()
        args = f"logits, virtual, values, out, row, n_row, {dst}, {off}"
        if dst == "p" and off == "idv - s_lead[0]":
            return (
                f"{indent}if cutlass.const_expr(self.reuse):\n"
                f"{indent}    self._write_candidate({args}, xv)\n"
                f"{indent}elif cutlass.const_expr(self.direct):\n"
                f"{indent}    self._write_candidate({args})\n"
                f"{indent}else:\n    {match[0]}"
            )
        return (
            f"{indent}if cutlass.const_expr(self.direct):\n"
            f"{indent}    self._write_candidate({args})\n"
            f"{indent}else:\n    {match[0]}"
        )

    body, stores = re.subn(r"^( +)out_row\[([^\]]+)\] = (.+)$", emit, body, flags=re.M)
    assert stores == 18 and body.count("self.reuse") == 3, stores
    return STORE + body + COMPILE


def apply(root, check=False, serving=False):
    sources = {}
    for name, digest in HASHES.items():
        path = root / name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
        source = path.read_text()
        if name == KERNEL:
            source += specialization(source)
        elif name == WARMUP:
            if not serving:
                continue
            mark = "            topk, _GVR_PREFILL_WARMUP_COLUMNS, dtype=dtype, pdl=pdl\n        )"
            assert source.count(mark) == 1
            source = source.replace(
                mark,
                mark + """
        if dtype == torch.bfloat16 and topk == 2048:
            from tokenspeed_kernel.ops.attention.dsa.deep_gemm import _plan_dcp96
            _plan_dcp96(torch.cuda.current_device(), pdl, "stage")
""",
            )
        else:
            mark = "        # Each row's candidates are its [0, length) range."
            assert source.count(mark) == 1
            source = source.replace(mark, HOOK + mark) + DISPATCH_HELPER
            if serving:
                source += '\n_dcp96_mode = "stage"\n'
        compile(source, name, "exec")
        sources[path] = source
    if not check:
        assert root.resolve().parent == Path("/tmp") and root.name.startswith(
            "ts-main."
        )
        for path, source in sources.items():
            assert path.resolve().is_relative_to(root.resolve())
            path.write_text(source)


if __name__ == "__main__":
    apply(Path(sys.argv[1]), serving="--serve" in sys.argv[2:])
