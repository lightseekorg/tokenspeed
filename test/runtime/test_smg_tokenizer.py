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

"""The engine's startup lookups read the same vocabulary through SMG's
tokenizer as through the Hugging Face one."""

import os
import sys

import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast
from xgrammar import TokenizerInfo

from tokenspeed.runtime.grammar.reasoning_structural_tag import reasoning_grammar
from tokenspeed.runtime.models.deepseek_v41_engram import build_compressed_token_map
from tokenspeed.runtime.utils.smg_tokenizer import SmgTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=5, suite="runtime-1gpu")

_VOCAB = ["<unk>", "a", "Ġa", "A", "Ġ", "Ċ", "é", "Ã"]
_SPECIAL = ["<think>", "</think>", "<eos>"]


def test_smg_tokenizer_matches_the_hugging_face_tokenizer(tmp_path):
    backend = Tokenizer(
        models.BPE({token: i for i, token in enumerate(_VOCAB)}, [], unk_token="<unk>")
    )
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    backend.add_special_tokens(_SPECIAL)
    backend.save(str(tmp_path / "tokenizer.json"))
    hf = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>")
    smg = SmgTokenizer(str(tmp_path))

    assert len(smg) == len(hf) == len(_VOCAB) + len(_SPECIAL)
    # A token the vocabulary lacks is None, where Hugging Face gives the
    # unknown token's id; neither is the token, which is what callers check.
    assert smg.convert_tokens_to_ids("<missing>") is None
    assert hf.convert_tokens_to_ids("<missing>") == 0
    for parser in ("qwen3", "deepseek_v41"):
        assert reasoning_grammar(parser, smg) == reasoning_grammar(parser, hf)
    assert reasoning_grammar("qwen3", smg).markers == (len(_VOCAB), len(_VOCAB) + 1)
    assert build_compressed_token_map(smg) == build_compressed_token_map(hf)
    # A grammar's vocabulary read with SMG is the one read from Hugging Face.
    eos = [hf.convert_tokens_to_ids("<eos>")]
    assert (
        smg.grammar_vocabulary(len(hf), eos).serialize_json()
        == TokenizerInfo.from_huggingface(
            hf, vocab_size=len(hf), stop_token_ids=eos
        ).serialize_json()
    )


def test_a_tiktoken_vocabulary_reaches_the_grammar_compiler_as_its_bytes(tmp_path):
    # " a", an incomplete UTF-8 sequence, and a special token.
    (tmp_path / "tiktoken.model").write_text("IGE= 0\nw6k= 1\nww== 2\n")
    (tmp_path / "tokenizer_config.json").write_text(
        '{"added_tokens_decoder": {"3": {"content": "<eos>", "special": true}},'
        ' "eos_token": "<eos>"}'
    )
    smg = SmgTokenizer(str(tmp_path))

    vocabulary = smg.grammar_vocabulary(None)

    assert vocabulary.decoded_vocab == [b" a", b"\xc3\xa9", b"\xc3", b"<eos>"]
    assert vocabulary.stop_token_ids == [smg.eos_token_id] == [3]


def test_a_declared_eos_token_replaces_the_checkpoints(tmp_path):
    (tmp_path / "tiktoken.model").write_text("IGE= 0\n")
    (tmp_path / "tokenizer_config.json").write_text(
        '{"added_tokens_decoder": {"1": {"content": "<eos>", "special": true},'
        ' "2": {"content": "<end>", "special": true}}, "eos_token": "<eos>"}'
    )

    assert SmgTokenizer(str(tmp_path)).eos_token_id == 1
    assert SmgTokenizer(str(tmp_path), eos_token="<end>").eos_token_id == 2
    with pytest.raises(ValueError, match="'<missing>' is not in the vocabulary"):
        SmgTokenizer(str(tmp_path), eos_token="<missing>")
