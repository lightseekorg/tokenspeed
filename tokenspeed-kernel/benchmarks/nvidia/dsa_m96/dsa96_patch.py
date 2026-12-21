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

"""Use the same 128-SM MQA scoring plan for both service variants."""

from lean96 import once


def mqa(src):
    # Use a dedicated cached metadata tensor per pages object. Don't populate
    # its ordinary scoring_plan with a different grid size.
    src = once(
        src,
        "            plan = pages.scoring_plan",
        """            if (pages.kernel == "deep_gemm_dsa_index_candidates_mxfp4"
                    and pages.decode_page_size == 64 and query_group_size == 6
                    and pages.pages.shape == (96,16386) and topk == 2048
                    and scores_out is not None and scores_out.dtype == torch.bfloat16
                    and deep_gemm.get_num_sms() == 152):
                plan = getattr(pages, "_mqa128", None)
                if plan is None:
                    if deep_gemm.get_pdl() != pdl_enabled():
                        deep_gemm.set_pdl(pdl_enabled())
                    plan = deep_gemm.get_paged_mqa_logits_metadata(
                        scoring_lengths, page_size, 128,
                        indices=_request_rows(96, scoring_lengths.device, 6))
                    assert plan.shape == (129,2)
                    object.__setattr__(pages, "_mqa128", plan)
                use128 = True
            else:
                plan = pages.scoring_plan""",
    )
    pos = src.index("    def _deep_gemm_dsa_index_candidates_impl(")
    start = src.index("        if pages is None:", pos)
    src = src[:start] + "        use128 = False\n" + src[start:]
    a = src.index("        logits = deep_gemm.fp8_fp4_paged_mqa_logits(", pos)
    b = src.index("        return _select_dcp_index_candidates(", a)
    # Only the synchronous host enqueue changes the library setting; replays
    # require no Python or global state change. Isolated one-worker/GPU job.
    call = "".join("    " + l for l in src[a:b].splitlines(True))
    src = (
        src[:a]
        + """        if use128:
            previous = deep_gemm.get_num_sms()
            deep_gemm.set_num_sms(128)
        try:
"""
        + call
        + """        finally:
            if use128:
                deep_gemm.set_num_sms(previous)
        global _mqa96_reported
        if use128 and not _mqa96_reported and torch.cuda.is_current_stream_capturing():
            print(f"MQA96_CAPTURE {torch.distributed.get_rank()} 128", flush=True)
            _mqa96_reported = True
"""
        + src[b:]
    )
    return src + "\n_mqa96_reported=False\n"
