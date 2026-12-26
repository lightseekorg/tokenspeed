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

"""Registration shims for AMD Gluon sampling kernels."""

from __future__ import annotations

import torch
from tokenspeed_kernel.ops.tuning import is_warming_up
from tokenspeed_kernel.platform import ArchVersion, CapabilityRequirement
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures
from tokenspeed_kernel.workspace import add_state_region_setter

try:
    from tokenspeed_kernel_amd._scratch import set_scratch_region
    from tokenspeed_kernel_amd.ops.gfx950.sampling.argmax import (
        launch_gluon_argmax_gfx950 as _argmax_gfx950_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.sampling.argmax import (
        launch_gluon_vocab_parallel_argmax_keys_gfx950 as _vocab_parallel_argmax_keys_gfx950_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.sampling.argmax import (
        supports_gluon_argmax_gfx950 as _supports_argmax_gfx950,
    )
    from tokenspeed_kernel_amd.ops.gfx950.sampling.eagle4_candidate import (
        launch_gluon_eagle4_candidate_tail_gfx950 as _eagle4_candidate_tail_gfx950_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.sampling.eagle4_candidate import (
        launch_gluon_eagle4_shard_topk_gfx950 as _eagle4_shard_topk_gfx950_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx1250.sampling.argmax import (
        launch_gluon_argmax_gfx1250 as _argmax_gfx1250_impl,
    )
except ImportError as exc:
    # Keep the message only: an exception object carries its traceback, which
    # pins every frame that was importing at the time for the process lifetime.
    _IMPORT_ERROR_MESSAGE = str(exc)
    _argmax_gfx950_impl = None
    _argmax_gfx1250_impl = None
    _vocab_parallel_argmax_keys_gfx950_impl = None
    _supports_argmax_gfx950 = None
    _eagle4_candidate_tail_gfx950_impl = None
    _eagle4_shard_topk_gfx950_impl = None
else:
    _IMPORT_ERROR_MESSAGE = None


if _IMPORT_ERROR_MESSAGE is None:
    # The argmax kernels' cached scratch follows the zeroed-state region.
    add_state_region_setter(set_scratch_region)

    @register_kernel(
        "sampling",
        "argmax",
        name="gluon_argmax_gfx950",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=format_signatures(
            "logits", "dense", {torch.float16, torch.bfloat16, torch.float32}
        ),
        priority=Priority.SPECIALIZED,
    )
    def gluon_argmax_gfx950(
        logits: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return _argmax_gfx950_impl(logits, out=out, warm_variants=is_warming_up())

    @register_kernel(
        "sampling",
        "argmax",
        name="gluon_argmax_gfx1250",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(12, 5),
            max_arch_version=ArchVersion(12, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=format_signatures(
            "logits", "dense", {torch.float16, torch.bfloat16, torch.float32}
        ),
        priority=Priority.SPECIALIZED,
    )
    def gluon_argmax_gfx1250(
        logits: torch.Tensor,
        *,
        out: torch.Tensor | None,
    ) -> torch.Tensor:
        """Reduce ``(M, N)`` logits into optional int32/int64 ``(M,)`` out.

        Returns out when supplied, otherwise a newly allocated int64 tensor.
        """
        return _argmax_gfx1250_impl(logits, out=out)

    _GFX950 = CapabilityRequirement(
        min_arch_version=ArchVersion(9, 5),
        max_arch_version=ArchVersion(9, 5),
        vendors=frozenset({"amd"}),
    )

    @register_kernel(
        "sampling",
        "eagle4_shard_topk",
        name="gluon_eagle4_shard_topk_gfx950",
        solution="gluon",
        capability=_GFX950,
        signatures=format_signatures("scores", "dense", {torch.bfloat16}),
        priority=Priority.SPECIALIZED,
    )
    def gluon_eagle4_shard_topk_gfx950(
        scores: torch.Tensor, k: int, vocab_start: int, global_ids: torch.Tensor
    ) -> None:
        _eagle4_shard_topk_gfx950_impl(scores, k, vocab_start, global_ids)

    @register_kernel(
        "sampling",
        "eagle4_candidate_tail",
        name="gluon_eagle4_candidate_tail_gfx950",
        solution="gluon",
        capability=_GFX950,
        signatures=format_signatures("cand_logits", "dense", {torch.bfloat16}),
        priority=Priority.SPECIALIZED,
    )
    def gluon_eagle4_candidate_tail_gfx950(
        cand_logits: torch.Tensor,
        cand_tokens: torch.Tensor,
        top_k: int,
        logits_out: torch.Tensor,
        tokens_out: torch.Tensor,
        topk_probs: torch.Tensor | None,
        topk_tokens: torch.Tensor | None,
    ) -> None:
        _eagle4_candidate_tail_gfx950_impl(
            cand_logits,
            cand_tokens,
            top_k,
            logits_out,
            tokens_out,
            topk_probs,
            topk_tokens,
        )

    @register_kernel(
        "sampling",
        "vocab_parallel_argmax_keys",
        name="gluon_vocab_parallel_argmax_keys_gfx950",
        solution="gluon",
        capability=_GFX950,
        signatures=format_signatures(
            "logits", "dense", {torch.float16, torch.bfloat16, torch.float32}
        ),
        priority=Priority.SPECIALIZED,
    )
    def gluon_vocab_parallel_argmax_keys_gfx950(
        logits: torch.Tensor, *, vocab_offset: int, out: torch.Tensor
    ) -> torch.Tensor:
        """The Gluon argmax storing each row's key, in one launch; shards the
        Gluon argmax does not take (fewer than 4096 columns) run the argmax
        and the key packing."""
        if not _supports_argmax_gfx950(logits):
            from tokenspeed_kernel.ops.sampling.triton.vocab_parallel_argmax import (
                vocab_parallel_argmax_keys,
            )

            return vocab_parallel_argmax_keys(
                logits, vocab_offset=vocab_offset, out=out
            )
        return _vocab_parallel_argmax_keys_gfx950_impl(
            logits,
            vocab_offset=vocab_offset,
            out=out,
            warm_variants=is_warming_up(),
        )

else:

    def gluon_argmax_gfx950(
        logits: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        raise ImportError(
            f"gluon_argmax_gfx950 requires tokenspeed-kernel-amd: {_IMPORT_ERROR_MESSAGE}"
        )

    def gluon_argmax_gfx1250(
        logits: torch.Tensor,
        *,
        out: torch.Tensor | None,
    ) -> torch.Tensor:
        raise ImportError(
            f"gluon_argmax_gfx1250 requires tokenspeed-kernel-amd: {_IMPORT_ERROR_MESSAGE}"
        )

    def gluon_eagle4_shard_topk_gfx950(
        scores: torch.Tensor, k: int, vocab_start: int, global_ids: torch.Tensor
    ) -> None:
        raise ImportError(
            "gluon_eagle4_shard_topk_gfx950 requires tokenspeed-kernel-amd: "
            f"{_IMPORT_ERROR_MESSAGE}"
        )

    def gluon_eagle4_candidate_tail_gfx950(
        cand_logits: torch.Tensor,
        cand_tokens: torch.Tensor,
        top_k: int,
        logits_out: torch.Tensor,
        tokens_out: torch.Tensor,
        topk_probs: torch.Tensor | None,
        topk_tokens: torch.Tensor | None,
    ) -> None:
        raise ImportError(
            "gluon_eagle4_candidate_tail_gfx950 requires tokenspeed-kernel-amd: "
            f"{_IMPORT_ERROR_MESSAGE}"
        )

    def gluon_vocab_parallel_argmax_keys_gfx950(
        logits: torch.Tensor, *, vocab_offset: int, out: torch.Tensor
    ) -> torch.Tensor:
        raise ImportError(
            "gluon_vocab_parallel_argmax_keys_gfx950 requires tokenspeed-kernel-amd: "
            f"{_IMPORT_ERROR_MESSAGE}"
        )


__all__ = [
    "gluon_argmax_gfx950",
    "gluon_argmax_gfx1250",
    "gluon_eagle4_candidate_tail_gfx950",
    "gluon_eagle4_shard_topk_gfx950",
    "gluon_vocab_parallel_argmax_keys_gfx950",
]
