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

"""M96: lossless two-digit BF16 OwnedSelect on an isolated overlay."""

import hashlib
import sys
from pathlib import Path

OWN = "tokenspeed_kernel/ops/attention/dsa/_cute_dsl/owned_selection.py"
DIGEST = "13761b96b4b3a16244eb341a4a716d698e697786d1ef699892401d69a3d087c9"


def specialize(src, bits):
    # _live_key normalizes signed zeros and masks NaNs/-inf. Its low 16
    # bits are all zeros or all ones for BF16: the sign determines them.
    # Discard them in BOTH the selection and the tie scan.
    low = 16 - bits
    a = src.index("class OwnedSelect:")
    b = src.index("\ndef _fake", a)
    body = src[a:b].replace("class OwnedSelect:", f"class OwnedSelectBF{bits}:")
    body = body.replace(
        "key = _live_key(raw[i])", "key = _live_key(raw[i]) >> Uint32(16)"
    )
    body = body.replace(
        "key = _live_key(scores[rank, row, first + e])",
        "key = _live_key(scores[rank, row, first + e]) >> Uint32(16)",
    )
    assert body.count(">> Uint32(16)") == 3
    a = body.index("        self.digit(hist, info, keys, 21,")
    b = body.index("        # The ties at", a)
    body = (
        body[:a]
        + f"""        self.digit(hist, info, keys, {low}, {2**bits-1}, 32, Uint32(0), tid)
        need = cutlass.min(Uint32(info[4]), Uint32(W))
        topdown(hist, {2**bits}, need, info, scan, tid, warp, lane)
        c0 = Uint32(info[2])
        need -= Uint32(info[3])
        self.digit(hist, info, keys, 0, {2**low-1}, {low}, c0, tid)
        topdown(hist, {2**low}, need, info, scan, tid, warp, lane)
        threshold = (c0 << Uint32({low})) | Uint32(info[2])
"""
        + body[b:]
    )
    return body.replace("tid, BINS, THREADS", "tid, mask + 1, THREADS")


def apply(root, bits=0, check=False):
    file = root / OWN
    assert hashlib.sha256(file.read_bytes()).hexdigest() == DIGEST
    src = file.read_text()
    variants = (bits,) if bits else (10, 11)
    assert set(variants) <= {10, 11}
    extra = "\n".join(specialize(src, i) for i in variants)
    a = src.index("def compile_owned_select(")
    b = src.index("\ndef owned_selection_supported", a)
    comp = src[a:b].replace("def compile_owned_select(", "def _compile96(bits, ")
    comp = comp.replace("OwnedSelect(degree,", "_classes96[bits](degree,")
    assert "_classes96[bits]" in comp
    src += f"""\n{extra}
_classes96 = {{{", ".join(f"{i}: OwnedSelectBF{i}" for i in variants)}}}
_radix96 = {bits}
_hits96 = 0
_announced96 = False

@functools.lru_cache(None)
{comp}
"""
    mark = "        compile_owned_select(degree, width, page_size, scores.dtype, pdl_enabled())("
    assert src.count(mark) == 1
    src = src.replace(
        mark,
        """        global _hits96, _announced96
        choose = compile_owned_select
        if (_radix96 and (degree,width,page_size)==(4,2048,64)
                and scores.shape[1]==96 and scores.dtype==torch.bfloat16):
            choose = functools.partial(_compile96, _radix96)
            _hits96 += 1
            if not _announced96 and torch.cuda.is_current_stream_capturing():
                print(f"RADIX96_CAPTURE {torch.distributed.get_rank()} {_radix96}", flush=True)
                _announced96 = True
        choose(degree, width, page_size, scores.dtype, pdl_enabled())(""",
    )
    compile(src, OWN, "exec")
    if not check:
        assert root.resolve().parent == Path("/tmp") and root.name.startswith(
            "ts-main."
        )
        assert file.resolve().is_relative_to(root.resolve())
        file.write_text(src)


if __name__ == "__main__":
    apply(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 0)
