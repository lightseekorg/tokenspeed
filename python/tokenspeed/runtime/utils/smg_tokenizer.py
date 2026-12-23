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

"""The gateway's tokenizer, for what the engine reads from a vocabulary at startup."""

from __future__ import annotations

import os


class SmgTokenizer:
    """A checkpoint's tokenizer as SMG loads it, behind the methods the
    engine calls on a Hugging Face tokenizer for token lookups.

    The ids are the gateway's own, so a marker the engine resolves here is
    the token the gateway sends. A token the vocabulary lacks is ``None``,
    not the unknown token's id. A tiktoken vocabulary spells only its
    special tokens, so its other ids have no token text here and the
    grammar compiler's vocabulary still comes from the Hugging Face
    tokenizer (``grammar_vocabulary``).
    """

    def __init__(self, path: str):
        from smg.tokenizer import Tokenizer

        self.path = path
        self._tokenizer = Tokenizer(path)
        # Engram reads single-token text through the fast-tokenizer backend.
        self.backend_tokenizer = self

    def __len__(self) -> int:
        return len(self._tokenizer)

    def id_to_token(self, token_id: int) -> str | None:
        return self._tokenizer.id_to_token(token_id)

    def convert_tokens_to_ids(self, tokens: str | list[str]):
        if isinstance(tokens, str):
            return self._tokenizer.token_to_id(tokens)
        return [self._tokenizer.token_to_id(token) for token in tokens]

    def convert_ids_to_tokens(self, ids: list[int]) -> list[str | None]:
        return [self._tokenizer.id_to_token(token_id) for token_id in ids]

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return self._tokenizer.encode(text, add_special_tokens=add_special_tokens)

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return self._tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)


def grammar_vocabulary(
    tokenizer,
    smg_tokenizer: SmgTokenizer | None,
    vocab_size: int | None,
    stop_token_ids: list[int] | None = None,
):
    """The grammar compiler's vocabulary (xgrammar's ``TokenizerInfo``) of
    ``vocab_size`` tokens.

    A ``tokenizer.json`` checkpoint's comes from ``smg_tokenizer``, with the
    vocabulary type that file declares, as xgrammar's Hugging Face integration
    reads both from the fast ``tokenizer``. Any other vocabulary, and one whose
    token spellings disagree with the declared type (which that integration
    settles by encoding), comes from the Hugging Face ``tokenizer``.
    """
    from xgrammar import TokenizerInfo

    path = os.path.join(smg_tokenizer.path, "tokenizer.json") if smg_tokenizer else ""
    if getattr(tokenizer, "is_fast", False) and os.path.isfile(path):
        size = vocab_size or len(smg_tokenizer)
        encoded_vocab = [smg_tokenizer.id_to_token(i) or "" for i in range(size)]
        with open(path, encoding="utf-8") as file:
            metadata = TokenizerInfo._detect_metadata_from_hf(file.read())
        spelled = TokenizerInfo._detect_vocab_type_from_vocab(
            {token: i for i, token in enumerate(encoded_vocab) if token}
        )
        if spelled in (None, metadata["vocab_type"]):
            if stop_token_ids is None and tokenizer.eos_token_id is not None:
                stop_token_ids = [tokenizer.eos_token_id]
            return TokenizerInfo(
                encoded_vocab,
                vocab_type=metadata["vocab_type"],
                vocab_size=size,
                stop_token_ids=stop_token_ids,
                add_prefix_space=metadata["add_prefix_space"],
            )
    return TokenizerInfo.from_huggingface(
        tokenizer, vocab_size=vocab_size, stop_token_ids=stop_token_ids
    )
