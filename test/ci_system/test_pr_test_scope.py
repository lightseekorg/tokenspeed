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

from pr_test_scope import extra_changes


def test_description_lines_name_extra_changed_paths():
    description = (
        "## Summary\n"
        "Touches the MoE dispatch.\n"
        "CI-Extra-Changes: tokenspeed-kernel/python/tokenspeed_kernel/ops/moe\n"
        "  CI-Extra-Changes:   tokenspeed-kernel/test/ops/test_gemm.py  \n"
        "CI-Extra-Changes:\n"
        "Not CI-Extra-Changes: python/tokenspeed/x.py\n"
    )

    assert extra_changes(description) == [
        "tokenspeed-kernel/python/tokenspeed_kernel/ops/moe",
        "tokenspeed-kernel/test/ops/test_gemm.py",
    ]
