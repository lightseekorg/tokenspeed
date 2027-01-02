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

"""GLM-5.4 checkpoint dimensions and their TP8 shards.

Model dimensions come from `GlmLoopConfig.text_config`. The parallel
and quantization settings supply the TP size and MXFP8 group size.
"""

from tokenspeed_kernel_amd._triton import gl

WORLD = 8  # Attention, dense FFN and MoE tensor parallel size.
HIDDEN = 6144  # hidden_size
HEADS = 64 // WORLD  # num_attention_heads / attention TP
Q_LORA = 2048  # q_lora_rank
KV_LORA = 512  # kv_lora_rank
NOPE = 192  # qk_nope_head_dim
ROPE = 64  # qk_rope_head_dim
VALUE = 256  # v_head_dim
EXPERTS = 256  # n_routed_experts (EP1)
TOP_K = 8  # num_experts_per_tok
ROUTED_INTER = 2048 // WORLD  # moe_intermediate_size / MoE TP
SHARED_INTER = ROUTED_INTER  # n_shared_experts = 1
INDEX_HEADS = 32  # index_n_heads (replicated)
INDEX_HEAD_DIM = 128  # index_head_dim
INDEX_TOP_K = 2048  # index_topk
WINDOW_SLOTS = 512  # Row width of the loop window's slot table.
MXFP8_GROUP = 32  # MXFP8 weight_block_size[1] ([1, 32]).

# The FFN stages' block of a projection (M x N x K) and their dimensions.
_BM = gl.constexpr(16)
_BN = gl.constexpr(64)
_BK = gl.constexpr(256)
_H = gl.constexpr(HIDDEN)
_I = gl.constexpr(ROUTED_INTER)
_E = gl.constexpr(EXPERTS)
_TOP = gl.constexpr(TOP_K)
