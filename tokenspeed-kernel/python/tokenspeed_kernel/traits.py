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

"""Shared kernel trait names, importable without loading operator implementations."""

SLOT_ORDERS = ("selection", "sorted")
CANDIDATE_LENS_CPU_FEATURE = "candidate_lens_cpu"
ROW_STARTS_CPU_FEATURE = "row_starts_cpu"
# A DSA top-k leaf that picks tied keys in the order of FlashInfer's
# deterministic top-k and emits each row in ascending position order. Only a
# caller that requires the feature gets such a leaf.
FLASHINFER_TIE_ORDER_FEATURE = "flashinfer_tie_order"
INDEX_K_WORKSPACE_ROWS_FEATURE = "index_k_workspace_rows"
COMBINE_ORDERS = ("rank", "slot")
