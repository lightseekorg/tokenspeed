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

from collections.abc import Sequence

import torch


class PrefillSamplingState:
    """Batch-row state for provisional samples discarded by the scheduler."""

    def __init__(self, count_weights: torch.Tensor | None) -> None:
        self._count_weights = count_weights
        self._pending: frozenset[int] = frozenset()
        self._incomplete: frozenset[int] = frozenset()

    @property
    def has_incomplete_rows(self) -> bool:
        """Return whether any row in the current batch has zero count weight."""
        return bool(self._incomplete)

    def set_chunks(
        self,
        prefix_lengths: Sequence[int],
        input_lengths: Sequence[int],
        prompt_lengths: Sequence[int],
    ) -> None:
        self._pending = frozenset(
            row
            for row, (prefix, current, prompt) in enumerate(
                zip(prefix_lengths, input_lengths, prompt_lengths, strict=True)
            )
            if prefix + current < prompt
        )

    def prepare(self, *, capture: bool) -> None:
        incomplete = frozenset() if capture else self._pending
        self._pending = frozenset()
        if incomplete != self._incomplete:
            if self._count_weights is not None:
                # Restore previously masked rows, including any now used as padding.
                self._count_weights.fill_(1)
                for row in incomplete:
                    self._count_weights[row].zero_()
            self._incomplete = incomplete

    def generator_for_row(
        self, row: int, generator: torch.Generator
    ) -> torch.Generator:
        return generator.clone_state() if row in self._incomplete else generator
