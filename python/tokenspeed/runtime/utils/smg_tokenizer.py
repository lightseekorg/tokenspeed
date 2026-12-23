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

import json
import os

# The turn-final markers, by name. Muse's <|eom|> only ends a channel, not the turn.
_TURN_FINAL_STOP_TOKEN_TEXTS = ("<|eom_id|>", "<|eot|>")


def _byte_level_spellings() -> list[str]:
    """Each byte's character in a byte-level (GPT-2) vocabulary's token text."""
    kept = [*range(0x21, 0x7F), *range(0xA1, 0xAD), *range(0xAE, 0x100)]
    spellings = [""] * 256
    shifted = 0
    for byte in range(256):
        if byte in kept:
            spellings[byte] = chr(byte)
        else:
            spellings[byte] = chr(256 + shifted)
            shifted += 1
    return spellings


class SmgTokenizer:
    """A checkpoint's tokenizer as SMG loads it, behind the methods the
    engine calls on a Hugging Face tokenizer.

    The ids are the gateway's own, so a marker the engine resolves here is
    the token the gateway sends. A token the vocabulary lacks is ``None``,
    not the unknown token's id.

    Args:
        path: The directory of the tokenizer's files.
        eos_token: The end-of-sequence token to use instead of the
            checkpoint's; it must be in the vocabulary.

    Attributes:
        path: The directory of the tokenizer's files.
        eos_token_id: The end-of-sequence token's id; None unless the caller
            or the checkpoint declares the token, where SMG falls back to
            ``<|endoftext|>``.
        additional_stop_token_ids: The ids of the turn-final markers in the
            vocabulary; None when it has none.
    """

    def __init__(self, path: str, eos_token: str | None = None):
        from smg.tokenizer import Tokenizer

        self.path = path
        self._tokenizer = Tokenizer(path)
        # Engram reads single-token text through the fast-tokenizer backend.
        self.backend_tokenizer = self
        if eos_token is not None:
            self.eos_token_id = self._tokenizer.token_to_id(str(eos_token))
            if self.eos_token_id is None:
                raise ValueError(
                    f"eos_token {str(eos_token)!r} is not in the vocabulary of {path}"
                )
        else:
            self.eos_token_id = (
                self._tokenizer.eos_token_id if self._declares_eos_token() else None
            )
        stop_ids = {
            self._tokenizer.token_to_id(token) for token in _TURN_FINAL_STOP_TOKEN_TEXTS
        } - {None}
        self.additional_stop_token_ids = stop_ids or None

    def _declares_eos_token(self) -> bool:
        for name in ("tokenizer_config.json", "special_tokens_map.json"):
            try:
                with open(os.path.join(self.path, name), encoding="utf-8") as file:
                    if json.load(file).get("eos_token") is not None:
                        return True
            except FileNotFoundError:
                pass
        return False

    def __len__(self) -> int:
        return len(self._tokenizer)

    def get_vocab(self) -> dict[str, int]:
        """Each token text and its id; a tiktoken vocabulary spells only the
        tokens that are valid UTF-8."""
        tokens = self.convert_ids_to_tokens(range(len(self)))
        return {token: i for i, token in enumerate(tokens) if token is not None}

    def id_to_token(self, token_id: int) -> str | None:
        return self._tokenizer.id_to_token(token_id)

    def convert_tokens_to_ids(self, tokens: str | list[str]):
        if isinstance(tokens, str):
            return self._tokenizer.token_to_id(tokens)
        return [self._tokenizer.token_to_id(token) for token in tokens]

    def convert_ids_to_tokens(self, ids) -> list[str | None]:
        return [self._tokenizer.id_to_token(token_id) for token_id in ids]

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return self._tokenizer.encode(text, add_special_tokens=add_special_tokens)

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return self._tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)

    def grammar_vocabulary(
        self, vocab_size: int | None, stop_token_ids: list[int] | None = None
    ):
        """The grammar compiler's vocabulary (xgrammar's ``TokenizerInfo``) of
        ``vocab_size`` tokens, as xgrammar's Hugging Face integration builds
        it from the checkpoint's own tokenizer.

        A ``tokenizer.json`` vocabulary has the type that file declares,
        unless its token spellings say otherwise. A tiktoken vocabulary's
        tokens are raw bytes, spelled byte-level here.
        """
        from xgrammar import TokenizerInfo, VocabType

        size = vocab_size or len(self)
        if stop_token_ids is None and self.eos_token_id is not None:
            stop_token_ids = [self.eos_token_id]
        path = os.path.join(self.path, "tokenizer.json")
        if os.path.isfile(path):
            encoded_vocab = [
                token or "" for token in self.convert_ids_to_tokens(range(size))
            ]
            with open(path, encoding="utf-8") as file:
                metadata = TokenizerInfo._detect_metadata_from_hf(file.read())
            spelled = TokenizerInfo._detect_vocab_type_from_vocab(
                {token: i for i, token in enumerate(encoded_vocab) if token}
            )
            if spelled not in (None, metadata["vocab_type"]):
                metadata = {
                    "vocab_type": spelled,
                    "add_prefix_space": TokenizerInfo._detect_add_prefix_space_by_encoding(
                        self, spelled
                    ),
                }
        else:
            spellings = _byte_level_spellings()
            encoded_vocab = []
            for token_id in range(size):
                token = self._tokenizer.token_bytes(token_id)
                if token is None:
                    encoded_vocab.append(self._tokenizer.id_to_token(token_id) or "")
                else:
                    encoded_vocab.append("".join(spellings[byte] for byte in token))
            metadata = {"vocab_type": VocabType.BYTE_LEVEL, "add_prefix_space": False}
        return TokenizerInfo(
            encoded_vocab,
            vocab_type=metadata["vocab_type"],
            vocab_size=size,
            stop_token_ids=stop_token_ids,
            add_prefix_space=metadata["add_prefix_space"],
        )
