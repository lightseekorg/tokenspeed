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

"""The structural tags the engine defers a request's JSON schema with: the
templates ``reasoning_grammar`` gives the host, with the schema in the slot
the host fills and the template it picks for the prompt, and the bounded tag
that also holds the reasoning block to a request's ``thinking_budget``."""

from __future__ import annotations

import json
import os
import sys

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import AutoTokenizer, PreTrainedTokenizerFast

from tokenspeed.runtime.grammar.reasoning_structural_tag import (
    ReasoningGrammar,
    reasoning_block_markers,
    reasoning_grammar,
)

# CI registration (AST-parsed, runtime no-op).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=60, suite="runtime-1gpu")

xgrammar = pytest.importorskip("xgrammar")

_SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
}
_MESSAGES = [
    {"role": "user", "content": "What is the capital of France? Reply in JSON."}
]
_ANSWER = '{"answer": "Paris"}'
_WRONG_ANSWER = '{"answer": 1}'


class _NoTokenizer:
    """A tokenizer with no marker tokens: ``reasoning_grammar``'s markers are
    then None."""

    def convert_tokens_to_ids(self, token):
        return None

    def convert_ids_to_tokens(self, ids):
        return [None for _ in ids]

    def encode(self, text, add_special_tokens=True):
        return []


class _MarkerTokenizer:
    def convert_tokens_to_ids(self, token):
        return {"<think>": 1, "</think>": 2, "<｜DSML｜ calls>": 3}.get(token)

    def convert_ids_to_tokens(self, ids):
        tokens = {1: "<think>", 2: "</think>", 3: "<｜DSML｜ calls>"}
        return [tokens.get(token_id) for token_id in ids]

    def encode(self, text, add_special_tokens=True):
        return []


def _host_tag(grammar: ReasoningGrammar, prompt_ids: list[int]) -> str:
    """The tag the host admits a request with ``_SCHEMA`` under (the
    ingress's ``ReasoningGrammar::defer_schema``): the continuing one when
    the last block marker in the prompt is the opener, or without markers."""
    opened = True
    if grammar.markers is not None:
        opened = False
        for token_id in reversed(prompt_ids):
            if token_id in grammar.markers:
                opened = token_id == grammar.markers[0]
                break
    tag = grammar.continues if opened else grammar.may_open
    return tag.replace(grammar.schema_slot, json.dumps(_SCHEMA), 1)


@pytest.mark.parametrize("parser", ["deepseek_v31", "deepseek_v41"])
def test_deepseek_reasoning_parser_wraps_json_schema_after_thinking(parser):
    grammar = reasoning_grammar(parser, _NoTokenizer())

    payload = json.loads(_host_tag(grammar, []))
    elements = payload["format"]["elements"]
    assert payload["type"] == "structural_tag"
    assert payload["format"]["type"] == "sequence"
    assert elements[0]["type"] == "tag"
    assert elements[0]["begin"] in ("", "<think>")
    assert elements[0]["end"] == "</think>"
    assert elements[-1]["type"] == "json_schema"
    assert elements[-1]["json_schema"] == _SCHEMA


def test_deepseek_v41_marks_the_tool_block_as_an_implicit_reasoning_closer():
    grammar = reasoning_grammar("deepseek_v41", _MarkerTokenizer())

    assert grammar.markers == (1, 2)
    assert grammar.implicit_closer == (3,)
    assert reasoning_grammar("deepseek_v31", _MarkerTokenizer()).implicit_closer == ()


class _GreedyTokenizer:
    """A byte-level tokenizer over a small vocabulary. Text is matched greedily,
    longest token first, as BPE merges do, so a token at the edge of a word
    absorbs the text next to it. A space is spelled "Ġ", a newline "Ċ"."""

    def __init__(self, tokens: list[str]):
        self._tokens = tokens
        self._ids = {token: index for index, token in enumerate(tokens)}
        self._longest = max(map(len, tokens))

    def tokenize(self, text):
        text = text.replace(" ", "Ġ").replace("\n", "Ċ")
        pieces, start = [], 0
        while start < len(text):
            for end in range(min(len(text), start + self._longest), start, -1):
                if text[start:end] in self._ids:
                    pieces.append(text[start:end])
                    start = end
                    break
            else:
                raise ValueError(f"no token spells {text[start]!r}")
        return pieces

    def encode(self, text, add_special_tokens=True):
        return [self._ids[piece] for piece in self.tokenize(text)]

    def convert_tokens_to_ids(self, token):
        return self._ids.get(token)

    def convert_ids_to_tokens(self, ids):
        return [self._tokens[token_id] for token_id in ids]

    def decode(self, ids):
        text = "".join(self.convert_ids_to_tokens(ids))
        return text.replace("Ġ", " ").replace("Ċ", "\n")


def _contains(ids: list[int], sequence: tuple[int, ...]) -> bool:
    width = len(sequence)
    return any(tuple(ids[i : i + width]) == sequence for i in range(len(ids)))


# Where DeepSeek V4.1 writes its tool block opener, "<" merges with the text
# before it (".<", "Ġ<") and ">" with the newline after it (">Ċ"): the opener
# is not the token sequence its text gives alone.
_OPENER_CONTEXTS = [
    'need the tool</think>\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="get_weather">',
    "need the tool.<｜DSML｜ calls>\n<｜DSML｜ invoke",
    "need the tool <｜DSML｜ calls>\n<｜DSML｜ invoke",
]
_DSML_TOKENS = [
    "<think>",
    "</think>",
    "<",
    "｜DSML｜",
    "Ġcalls",
    ">",
    ">Ċ",
    "Ġ<",
    ".<",
    "ĊĊ",
    "Ċ",
    "Ġinvoke",
    "Ġname",
    '="',
    "get",
    "_",
    "weather",
    '">',
    "need",
    "Ġthe",
    "Ġtool",
    ".",
]


def test_deepseek_v41_implicit_closer_is_found_where_the_model_writes_the_opener():
    tokenizer = _GreedyTokenizer(_DSML_TOKENS)
    closer = reasoning_grammar("deepseek_v41", tokenizer).implicit_closer

    assert closer == tuple(tokenizer.encode("｜DSML｜ calls"))
    for text in _OPENER_CONTEXTS:
        assert _contains(tokenizer.encode(text), closer), text
    # The bare marker is not what the model writes, which is why it is not matched.
    bare = tuple(tokenizer.encode("<｜DSML｜ calls>"))
    assert not _contains(tokenizer.encode(_OPENER_CONTEXTS[0]), bare)
    # Reasoning that never opens a tool block does not match.
    assert not _contains(tokenizer.encode("need the tool"), closer)


def test_deepseek_v41_implicit_closer_is_found_in_the_real_tokenizers_encoding():
    tokenizer = AutoTokenizer.from_pretrained("deepseek-ai/DeepSeek-V4.1-Flash")
    closer = reasoning_grammar("deepseek_v41", tokenizer).implicit_closer

    assert closer
    for text in _OPENER_CONTEXTS:
        ids = tokenizer.encode(text, add_special_tokens=False)
        assert _contains(ids, closer), (text, tokenizer.convert_ids_to_tokens(ids))


def test_qwen3_reasoning_parser_uses_xgrammar_0_2_builtin_name():
    grammar = reasoning_grammar("qwen3", _NoTokenizer())

    payload = json.loads(_host_tag(grammar, []))
    elements = payload["format"]["elements"]
    assert payload["format"]["type"] == "sequence"
    assert elements[-1]["type"] == "json_schema"
    assert elements[-1]["json_schema"] == _SCHEMA


def test_inkling_reasoning_parser_wraps_json_schema_in_content_text_block():
    grammar = reasoning_grammar("inkling", _NoTokenizer())

    # One layout whatever the prompt: the prompt never opens a block.
    assert grammar.continues == grammar.may_open
    payload = json.loads(_host_tag(grammar, []))
    elements = payload["format"]["elements"]
    assert payload["type"] == "structural_tag"
    assert payload["format"]["type"] == "sequence"
    assert elements[0]["type"] == "star"
    assert elements[0]["content"]["type"] == "tag"
    assert elements[0]["content"]["begin"] == "<|content_thinking|>"
    assert elements[0]["content"]["content"]["type"] == "any_text"
    assert elements[0]["content"]["end"] == "<|end_message|>"
    assert elements[1]["type"] == "tag"
    assert elements[1]["begin"] == "<|content_text|>"
    assert elements[1]["content"]["type"] == "json_schema"
    assert elements[1]["content"]["json_schema"] == _SCHEMA
    assert elements[1]["end"] == "<|end_message|>"


def test_hy4_reasoning_parser_detects_suffixed_think_markers():
    class _Hy4Tokenizer:
        def get_vocab(self):
            return {
                "<think:opensource>": 10,
                "</think:opensource>": 11,
                "hello": 12,
            }

        def convert_tokens_to_ids(self, token):
            return self.get_vocab().get(token)

        def convert_ids_to_tokens(self, ids):
            inv = {v: k for k, v in self.get_vocab().items()}
            return [inv.get(i) for i in ids]

    tok = _Hy4Tokenizer()
    assert reasoning_block_markers("hy_v4", tok) == (
        "<think:opensource>",
        "</think:opensource>",
    )
    grammar = reasoning_grammar("hy_v4", tok)
    assert grammar is not None
    assert grammar.markers == (10, 11)
    assert grammar.bounded is not None
    bounded_payload = json.loads(
        grammar.bounded.replace(grammar.budget_slot, "16", 1).replace(
            grammar.schema_slot, json.dumps(_SCHEMA), 1
        )
    )
    assert bounded_payload["format"]["elements"][0]["end"] == {
        "type": "token",
        "token": 11,
    }

    # Prompt ended inside <think:opensource> -> continues thinking then JSON.
    cont_tag = _host_tag(grammar, [12, 10])
    assert _accepts(cont_tag, "reasoning text</think:opensource>" + _ANSWER)
    assert not _accepts(cont_tag, _ANSWER)

    # Prompt ended with </think:opensource> (no_think) -> optional think or direct JSON.
    closed_tag = _host_tag(grammar, [12, 10, 11])
    assert _accepts(closed_tag, _ANSWER)
    assert _accepts(closed_tag, "<think:opensource>hi</think:opensource>" + _ANSWER)
    assert not _accepts(closed_tag, _WRONG_ANSWER)


def test_hy4_reasoning_parser_prefers_suffixed_markers_deterministically(tmp_path):
    class _MixedVocabTokenizer:
        def __init__(self):
            self.vocab_calls = 0
            self._entries = [
                ("<think>", 1),
                ("</think>", 2),
                ("<think:opensource>", 10),
                ("</think:opensource>", 11),
                ("hello", 12),
            ]
            self._lookup = dict(self._entries)
            self._inv = {v: k for k, v in self._entries}

        def get_vocab(self):
            self.vocab_calls += 1
            entries = (
                self._entries
                if self.vocab_calls % 2 == 1
                else list(reversed(self._entries))
            )
            return dict(entries)

        def convert_tokens_to_ids(self, token):
            return self._lookup.get(token)

        def convert_ids_to_tokens(self, ids):
            return [self._inv.get(i) for i in ids]

    tok = _MixedVocabTokenizer()
    assert reasoning_block_markers("hy_v4", tok) == (
        "<think:opensource>",
        "</think:opensource>",
    )
    assert reasoning_block_markers("hy_v4", tok) == (
        "<think:opensource>",
        "</think:opensource>",
    )

    tok.vocab_calls = 0
    grammar = reasoning_grammar("hy_v4", tok)
    assert grammar is not None
    assert grammar.markers == (10, 11)
    assert grammar.bounded is not None
    assert tok.vocab_calls == 1

    # When chat_template explicitly uses only bare <think> / </think>, honor it.
    tok.chat_template = "{% if thinking %}<think>{{ content }}</think>{% endif %}"
    assert reasoning_block_markers("hy_v4", tok) == ("<think>", "</think>")

    # When multiple suffixed pairs exist in the vocab, prefer the pair used by chat_template.
    tok._entries.extend([("<think:aaa>", 20), ("</think:aaa>", 21)])
    tok._lookup.update({"<think:aaa>": 20, "</think:aaa>": 21})
    tok._inv.update({20: "<think:aaa>", 21: "</think:aaa>"})
    tok.chat_template = "{{ '<think:opensource>' }}{{ '</think:opensource>' }}"
    assert reasoning_block_markers("hy_v4", tok) == (
        "<think:opensource>",
        "</think:opensource>",
    )
    assert reasoning_block_markers("hy4", tok) == (
        "<think:opensource>",
        "</think:opensource>",
    )

    # Generation template that only appends a unique opener (<think>) selects bare markers.
    tok.chat_template = "{{ '<|assistant|><think>\\n' }}"
    assert reasoning_block_markers("hy_v4", tok) == ("<think>", "</think>")

    # Ambiguous openers without closers fall back deterministically to min(suffixed).
    tok.chat_template = "{{ '<think>' if bare else '<think:opensource>' }}"
    assert reasoning_block_markers("hy_v4", tok) == ("<think:aaa>", "</think:aaa>")

    # An explicit --chat-template override file takes precedence over tokenizer.chat_template.
    tok.chat_template = "{{ '<think:opensource>' }}{{ '</think:opensource>' }}"
    override_file = tmp_path / "override_bare.jinja"
    override_file.write_text("{{ '<|assistant|><think>\\n' }}", encoding="utf-8")
    assert reasoning_block_markers("hy4", tok, chat_template=str(override_file)) == (
        "<think>",
        "</think>",
    )

    # Inline Jinja templates (including >4096-byte strings that exceed Linux PATH_MAX
    # / NAME_MAX if passed to stat()) work directly without OSError(ENAMETOOLONG),
    # while missing file paths fail explicitly instead of silently falling back.
    long_inline = "{# " + ("x" * 5000) + " #}{{ '<|assistant|><think>\\n' }}"
    assert reasoning_block_markers("hy4", tok, chat_template=long_inline) == (
        "<think>",
        "</think>",
    )
    with pytest.raises(FileNotFoundError, match="Chat template file not found"):
        reasoning_block_markers(
            "hy4", tok, chat_template=str(tmp_path / "missing_on_replica.jinja")
        )

    # Explicit overrides whose resolved markers cannot round-trip to single token IDs
    # in the checkpoint vocabulary fail explicitly instead of losing prompt boundary
    # tracking and thinking-budget enforcement.
    from tokenspeed.runtime.grammar.reasoning_structural_tag import (
        hy4_think_markers_from_vocab,
    )

    assert hy4_think_markers_from_vocab(
        {"<think:opensource>", "</think:opensource>"},
        default_template="{{ '<|assistant|><think>\\n' }}",
    ) == ("<think>", "</think>")
    assert hy4_think_markers_from_vocab(
        {"<think>", "</think>"},
        default_template="{{ '<|assistant|><think:opensource>\\n' }}",
    ) == ("<think:opensource>", "</think:opensource>")

    suffixed_only_tok = _BlockTokenizer("<think:opensource>", "</think:opensource>")
    with pytest.raises(ValueError, match="single token IDs"):
        reasoning_block_markers(
            "hy_v4", suffixed_only_tok, chat_template=str(override_file)
        )
    with pytest.raises(ValueError, match="single token IDs"):
        reasoning_block_markers(
            "hy_v4",
            suffixed_only_tok,
            chat_template="{{ '<|assistant|><think:6124c78e>\\n' }}",
        )
    bare_only_tok = _BlockTokenizer("<think>", "</think>")
    with pytest.raises(ValueError, match="single token IDs"):
        reasoning_block_markers(
            "hy_v4",
            bare_only_tok,
            chat_template="{{ '<|assistant|><think:opensource>\\n' }}",
        )

    # JSON overrides extract only the string or ``chat_template`` field as SMG does,
    # ignoring unrelated keys such as ``added_tokens_decoder`` bare markers.
    tok.chat_template = "{{ '<|assistant|><think>\\n' }}"
    json_cfg = tmp_path / "tokenizer_config.json"
    json_cfg.write_text(
        json.dumps(
            {
                "chat_template": "{{ '<|assistant|><think:opensource>\\n' }}",
                "added_tokens_decoder": {
                    "1": {"content": "<think>"},
                    "2": {"content": "</think>"},
                },
            }
        ),
        encoding="utf-8",
    )
    assert reasoning_block_markers("hy_v4", tok, chat_template=str(json_cfg)) == (
        "<think:opensource>",
        "</think:opensource>",
    )

    json_str = tmp_path / "chat_template.json"
    json_str.write_text(
        json.dumps("{{ '<|assistant|><think:opensource>\\n' }}"),
        encoding="utf-8",
    )
    assert reasoning_block_markers("hy_v4", tok, chat_template=str(json_str)) == (
        "<think:opensource>",
        "</think:opensource>",
    )

    bad_json = tmp_path / "bad_template.json"
    bad_json.write_text(json.dumps({"other": "value"}), encoding="utf-8")
    with pytest.raises(ValueError, match="chat_template"):
        reasoning_block_markers("hy_v4", tok, chat_template=str(bad_json))

    # Checkpoint default chat_template without an explicit override must also
    # round-trip to single token IDs on the engine tokenizer.
    bare_only_with_bad_default = _BlockTokenizer("<think>", "</think>")
    bare_only_with_bad_default.chat_template = (
        "{{ '<|assistant|><think:opensource>\\n' }}"
    )
    with pytest.raises(ValueError, match="single token IDs"):
        reasoning_block_markers("hy_v4", bare_only_with_bad_default)
    with pytest.raises(ValueError, match="single token IDs"):
        reasoning_grammar("hy_v4", bare_only_with_bad_default)

    # Named template lists and dicts ignore unrelated custom entries and fall back
    # to tool_use only when default is absent.
    tok.chat_template = [
        {"name": "custom_rag", "template": "{{ '<think>' }}"},
        {"name": "tool_use", "template": "{{ '<think:opensource>' }}"},
    ]
    assert reasoning_block_markers("hy_v4", tok) == (
        "<think:opensource>",
        "</think:opensource>",
    )
    tok.chat_template = {
        "custom_rag": "{{ '<think>' }}",
        "tool_use": "{{ '<think:opensource>' }}",
    }
    assert reasoning_block_markers("hy_v4", tok) == (
        "<think:opensource>",
        "</think:opensource>",
    )


def test_a_parser_without_a_template_defers_nothing():
    assert reasoning_grammar("passthrough", _NoTokenizer()) is None


@pytest.mark.parametrize(
    "parser",
    [
        "qwen3",
        "qwen3_thinking",
        "deepseek_r1",
        "deepseek_v31",
        "deepseek_v41",
        "glm45",
        "kimi",
        "kimi_k25",
        "minimax",
    ],
)
def test_reasoning_block_markers(parser):
    assert reasoning_block_markers(parser) == ("<think>", "</think>")


def _accepts(structural_tag: str, reply: str) -> bool:
    compiler = xgrammar.GrammarCompiler(xgrammar.TokenizerInfo([]), cache_enabled=False)
    matcher = xgrammar.GrammarMatcher(
        compiler.compile_structural_tag(structural_tag),
        terminate_without_stop_token=True,
    )
    return matcher.accept_string(reply) and matcher.is_terminated()


# (model, reasoning parser, chat template options, accepted replies, refused
# replies). The Qwen3 tag puts "\n\n" after </think>; the DeepSeek tags do not.
_CASES = [
    # Hybrid Qwen3, thinking on: the prompt ends with "<|im_start|>assistant\n"
    # and the model opens <think> itself.
    (
        "Qwen/Qwen3-30B-A3B",
        "qwen3",
        {"enable_thinking": True},
        ["<think>\nParis.\n</think>\n\n" + _ANSWER, _ANSWER],
        ["Paris.\n</think>\n\n" + _ANSWER, _WRONG_ANSWER],
    ),
    # Hybrid Qwen3, thinking off: the prompt ends with "<think>\n\n</think>\n\n".
    (
        "Qwen/Qwen3-30B-A3B",
        "qwen3",
        {"enable_thinking": False},
        [_ANSWER],
        [_WRONG_ANSWER],
    ),
    # Thinking-only Qwen3: the prompt ends with "<think>\n".
    (
        "Qwen/Qwen3-4B-Thinking-2507",
        "qwen3_thinking",
        {},
        ["Paris.\n</think>\n\n" + _ANSWER],
        [_ANSWER],
    ),
    # DeepSeek-R1-0528: the prompt ends with "<｜Assistant｜>".
    (
        "deepseek-ai/DeepSeek-R1-0528",
        "deepseek_r1",
        {},
        ["<think>\nParis.\n</think>" + _ANSWER, _ANSWER],
        ["Paris.\n</think>" + _ANSWER, _WRONG_ANSWER],
    ),
    # DeepSeek-V3.1, thinking on: the prompt ends with "<think>".
    (
        "deepseek-ai/DeepSeek-V3.1",
        "deepseek_v31",
        {"thinking": True},
        ["Paris.\n</think>" + _ANSWER],
        [_ANSWER],
    ),
    # DeepSeek-V3.1, thinking off: the prompt ends with "</think>".
    (
        "deepseek-ai/DeepSeek-V3.1",
        "deepseek_v31",
        {"thinking": False},
        [_ANSWER],
        [_WRONG_ANSWER],
    ),
]


@pytest.mark.parametrize("model, parser, options, accepted, refused", _CASES)
def test_json_schema_wrap_follows_the_prompt(model, parser, options, accepted, refused):
    tokenizer = AutoTokenizer.from_pretrained(model)
    prompt = tokenizer.apply_chat_template(
        _MESSAGES, tokenize=False, add_generation_prompt=True, **options
    )
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)

    grammar = reasoning_grammar(parser, tokenizer)
    assert grammar.markers == tuple(
        tokenizer.convert_tokens_to_ids(["<think>", "</think>"])
    )
    structural_tag = _host_tag(grammar, prompt_ids)

    for reply in accepted:
        assert _accepts(structural_tag, reply), reply
    for reply in refused:
        assert not _accepts(structural_tag, reply), reply


def test_json_schema_wrap_assumes_open_reasoning_without_marker_tokens():
    # "<think>" is several GPT-2 tokens, so the prompt ids cannot show where
    # the block opens; the wrap assumes the prompt opened it, as before.
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    prompt_ids = tokenizer.encode("Q: capital of France?\nA: <think>\n")

    grammar = reasoning_grammar("qwen3", tokenizer)
    assert grammar.markers is None
    structural_tag = _host_tag(grammar, prompt_ids)

    assert _accepts(structural_tag, "Paris.\n</think>\n\n" + _ANSWER)
    assert not _accepts(structural_tag, _ANSWER)


@pytest.fixture
def longcat_tokenizer():
    # A real tokenizer with a small vocabulary; no model download is needed.
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(
            WordLevel(
                {"[UNK]": 0, "<longcat_think>": 1, "</longcat_think>": 2},
                unk_token="[UNK]",
            )
        ),
        unk_token="[UNK]",
    )
    return tokenizer


def test_longcat_reasoning_usage_has_token_boundaries(longcat_tokenizer):
    grammar = reasoning_grammar("longcat_xml", longcat_tokenizer)
    assert grammar is not None
    assert grammar.markers == (1, 2)
    assert grammar.implicit_closer == ()


@pytest.mark.parametrize(
    "prompt_ids,accepted,refused",
    [
        ([1], ["thinking</longcat_think>" + _ANSWER], [_ANSWER]),
        (
            [1, 2],
            [_ANSWER, "<longcat_think>thinking</longcat_think>" + _ANSWER],
            ["thinking</longcat_think>" + _ANSWER],
        ),
        (
            [],
            [_ANSWER, "<longcat_think>thinking</longcat_think>" + _ANSWER],
            ["thinking</longcat_think>" + _ANSWER],
        ),
    ],
)
def test_longcat_schema_waits_for_reasoning(
    longcat_tokenizer, prompt_ids, accepted, refused
):
    grammar = reasoning_grammar("longcat_xml", longcat_tokenizer)
    assert grammar is not None
    tag = _host_tag(grammar, prompt_ids)
    for reply in accepted:
        assert _accepts(tag, reply), reply
        assert not _accepts(tag, reply.replace(_ANSWER, _WRONG_ANSWER))
    for reply in refused:
        assert not _accepts(tag, reply), reply


def test_longcat_unknown_tokens_are_not_reasoning_markers():
    # A tokenizer for another model maps both tags to its unknown token.
    longcat_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]")),
        unk_token="[UNK]",
    )
    grammar = reasoning_grammar("longcat_xml", longcat_tokenizer)
    assert grammar is not None
    assert grammar.markers is None


def test_ergo_schema_follows_the_prompt_thinking_setting():
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(
            WordLevel({"[UNK]": 0, "<ctrl1>": 1, "<ctrl2>": 2}, unk_token="[UNK]")
        ),
        unk_token="[UNK]",
    )
    grammar = reasoning_grammar("ergo", tokenizer)
    assert grammar.markers == (1, 2)

    opened = _host_tag(grammar, [1])
    closed = _host_tag(grammar, [1, 2])
    assert _accepts(opened, "thought<ctrl2>" + _ANSWER)
    assert not _accepts(opened, _ANSWER)
    assert not _accepts(opened, "thought<ctrl2>" + _WRONG_ANSWER)
    assert _accepts(closed, _ANSWER)
    assert not _accepts(closed, "<ctrl1>thought<ctrl2>" + _ANSWER)


class _BlockTokenizer:
    """A tokenizer whose only block markers are ``opener`` (id 1) and
    ``closer`` (id 2)."""

    def __init__(self, opener: str, closer: str):
        self._ids = {opener: 1, closer: 2}

    def get_vocab(self):
        return dict(self._ids)

    def convert_tokens_to_ids(self, token):
        return self._ids.get(token)

    def convert_ids_to_tokens(self, ids):
        names = {token_id: name for name, token_id in self._ids.items()}
        return [names.get(token_id) for token_id in ids]

    def encode(self, text, add_special_tokens=True):
        return []


# Ids 1 and 2 are the block's markers. "<" and "</" are the prefixes of the
# closer's text, which a block ended by its text would still allow.
_VOCAB = [
    "[UNK]",
    "OPEN",
    "CLOSE",
    "a",
    "b",
    "<",
    "</",
    "{",
    "}",
    '"',
    ":",
    " ",
    "\n\n",
    "answer",
    "Paris",
    "</s>",
]
_OPEN, _CLOSE, _GAP, _EOS = 1, 2, 12, len(_VOCAB) - 1
_THINKING_PARSERS = [
    ("ergo", "<ctrl1>", "<ctrl2>"),
    ("longcat_xml", "<longcat_think>", "</longcat_think>"),
    ("hy_v4", "<think>", "</think>"),
    ("hy_v4", "<think:opensource>", "</think:opensource>"),
    ("deepseek_r1", "<think>", "</think>"),
    ("deepseek_v31", "<think>", "</think>"),
    ("deepseek_v41", "<think>", "</think>"),
    ("kimi", "<think>", "</think>"),
    ("kimi_k25", "<think>", "</think>"),
    ("minimax", "<think>", "</think>"),
    ("qwen3", "<think>", "</think>"),
    ("qwen3_thinking", "<think>", "</think>"),
    ("glm45", "<think>", "</think>"),
]


def _bounded_matcher(parser: str, vocab: list[str], budget: int):
    """A matcher for the bounded tag the host builds, over ``vocab`` (its ids 1
    and 2 are the block's opener and closer)."""
    pytest.importorskip("torch")
    grammar = reasoning_grammar(parser, _BlockTokenizer(vocab[1], vocab[2]))
    assert grammar is not None and grammar.bounded is not None
    tag = grammar.bounded.replace(grammar.budget_slot, str(budget), 1).replace(
        grammar.schema_slot, json.dumps(_SCHEMA), 1
    )
    info = xgrammar.TokenizerInfo(
        vocab, vocab_type=xgrammar.VocabType.RAW, stop_token_ids=[len(vocab) - 1]
    )
    matcher = xgrammar.GrammarMatcher(
        xgrammar.GrammarCompiler(info, cache_enabled=False).compile_structural_tag(tag)
    )

    def allowed() -> set[int]:
        bitmask = xgrammar.allocate_token_bitmask(1, len(vocab))
        matcher.fill_next_token_bitmask(bitmask)
        return {
            token_id
            for token_id in range(len(vocab))
            if (bitmask[0, token_id // 32].item() >> (token_id % 32)) & 1
        }

    return matcher, allowed


def _budgeted_matcher(parser: str, opener: str, closer: str, budget: int):
    """The same over ``_VOCAB``, with its markers replaced."""
    vocab = list(_VOCAB)
    vocab[1], vocab[2] = opener, closer
    return _bounded_matcher(parser, vocab, budget)


@pytest.mark.parametrize("parser,opener,closer", _THINKING_PARSERS)
def test_a_thinking_budget_leaves_only_the_closer_once_it_is_spent(
    parser, opener, closer
):
    matcher, allowed = _budgeted_matcher(parser, opener, closer, budget=2)
    everything = set(range(len(_VOCAB))) - {_EOS}
    assert 2 in allowed() and 5 in allowed() and 6 in allowed()
    assert matcher.accept_token(3)
    assert 2 in allowed()
    assert matcher.accept_token(4)
    # Spent: the closer alone, not "<" or "</".
    assert allowed() == {2}
    assert not matcher.accept_token(3)
    assert matcher.accept_token(2)
    assert 2 not in allowed() and allowed() <= everything
    matcher.rollback(2)
    assert allowed() >= {2, 3}


def test_thinking_budget_matcher_requires_native_adaptive_verify():
    from test.runtime.test_dflash_adaptive_verify import controller_for

    from tokenspeed.runtime.execution.drafter.dflash_verify import (
        DFlashVerifyState,
    )
    from tokenspeed.runtime.execution.drafter.verify_calibration import (
        VerifyCalibration,
    )
    from tokenspeed.runtime.grammar.capturable_grammar import GrammarStepInputs
    from tokenspeed.runtime.sampling.packed_verify import packed_sampling_supported
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams

    # This routing test needs an active matcher, not the newer structural-tag
    # compiler. A bounded EBNF also works with older xgrammar releases.
    info = xgrammar.TokenizerInfo(_VOCAB, stop_token_ids=[_EOS])
    compiled = xgrammar.GrammarCompiler(info).compile_grammar(
        'root ::= ("a" | "b") "CLOSE"'
    )
    matcher = xgrammar.GrammarMatcher(compiled)
    assert matcher.accept_token(3)
    assert not matcher.accept_token(4)
    # The request has no schema/regex/tag option; only its actual matcher vetoes.
    sp = SamplingParams(temperature=0.0, thinking_budget=1)
    assert packed_sampling_supported(sp, allow_filters=True)
    state = DFlashVerifyState(width=4, max_bs=1, device="cpu", single_rank=True)
    controller = controller_for(state)
    controller.costs.install(
        "default",
        (VerifyCalibration(1, 1, 100, 4, 10.0, ((2, 0.1),), 8),),
        policy_ms=0.0,
    )
    for _ in range(3):
        controller.prepare_requests(["r"], [0], num_extends=0)
        controller.feedback.publish(
            controller.feedback.snapshot(), [[0.0] * 3], context_lengths=[64]
        )
    assert (
        state.select(
            controller,
            actual_bs=1,
            graph_bs=1,
            native_required=GrammarStepInputs([None]).has_matchers,
        )
        is not None
    )
    assert (
        state.select(
            controller,
            actual_bs=1,
            graph_bs=1,
            native_required=GrammarStepInputs([matcher]).has_matchers,
        )
        is None
    )


@pytest.mark.parametrize("parser,opener,closer", _THINKING_PARSERS)
@pytest.mark.parametrize("budget", [0, 1])
def test_a_thinking_budget_of_zero_or_one_closes_the_block_at_that_token(
    parser, opener, closer, budget
):
    matcher, allowed = _budgeted_matcher(parser, opener, closer, budget=budget)
    for _ in range(budget):
        assert matcher.accept_token(3)
    assert allowed() == {_CLOSE}
    assert matcher.accept_token(_CLOSE)


@pytest.mark.parametrize("parser,opener,closer", _THINKING_PARSERS)
def test_the_answer_after_a_forced_closer_is_the_schema_and_then_ends(
    parser, opener, closer
):
    matcher, allowed = _budgeted_matcher(parser, opener, closer, budget=1)
    assert matcher.accept_token(3) and matcher.accept_token(_CLOSE)
    # Some parsers require "\n\n" after the closer.
    if _GAP in allowed() and 7 not in allowed():
        assert matcher.accept_token(_GAP)
    assert 7 in allowed()
    for token in (7, 9, 13, 9, 10, 9, 14, 9, 8):
        assert matcher.accept_token(token), token
    assert _EOS in allowed()
    assert matcher.accept_token(_EOS)
    assert matcher.is_terminated()


@pytest.mark.parametrize("parser,opener,closer", _THINKING_PARSERS)
def test_a_closer_the_model_writes_before_the_budget_is_spent_frees_the_answer(
    parser, opener, closer
):
    matcher, allowed = _budgeted_matcher(parser, opener, closer, budget=5)
    assert matcher.accept_token(3)
    assert matcher.accept_token(_CLOSE)
    if _GAP in allowed() and 7 not in allowed():
        assert matcher.accept_token(_GAP)
    for token in (7, 9, 13, 9, 10, 9, 14, 14, 14, 14, 14, 14, 14, 9, 8):
        assert matcher.accept_token(token), token


def test_the_bounded_block_cannot_spell_the_closer_out_of_other_tokens():
    """A reasoning parser reads the answer's text: a closer spelled with
    several tokens would end the block early there while the grammar is still
    inside it, and the answer would stop being JSON."""
    # The pieces can compose "</longcat_think>"; the vocabulary's single closer
    # token is the only way the block may end.
    pieces = ["<", "/", "long", "cat_think", ">"]
    vocab = ["[UNK]", "<longcat_think>", "</longcat_think>", *pieces, "a", "</s>"]
    close = 2
    matcher, allowed = _bounded_matcher("longcat_xml", vocab, budget=20)
    for piece in pieces[:-1]:
        token = vocab.index(piece)
        assert token in allowed(), piece
        assert matcher.accept_token(token), piece
    # The last piece would complete the closer's text, so it is refused, while
    # the closer itself may still end the block at any point.
    assert vocab.index(">") not in allowed()
    assert close in allowed()


def test_a_schema_request_treats_the_tool_opener_as_the_unbounded_tag_does():
    """With a ``json_schema`` the budget lives in the structural tag, which does
    not end the block at the tool opener: the schema's answer follows the
    closer. The bounded tag must read the opener exactly as the unbounded tag
    of the same request does, and still leave only the closer once spent."""
    pytest.importorskip("torch")
    vocab = ["[UNK]", "<think>", "</think>", "｜DSML｜", "Ġcalls", "a", "</s>"]
    grammar = reasoning_grammar("deepseek_v41", _GreedyTokenizer(vocab))
    assert grammar is not None and grammar.bounded is not None
    assert grammar.implicit_closer == (3, 4)
    info = xgrammar.TokenizerInfo(
        vocab, vocab_type=xgrammar.VocabType.RAW, stop_token_ids=[len(vocab) - 1]
    )
    compiler = xgrammar.GrammarCompiler(info, cache_enabled=False)
    schema = json.dumps(_SCHEMA)
    budget = 6
    tags = {
        "bounded": grammar.bounded.replace(grammar.budget_slot, str(budget), 1),
        "unbounded": grammar.continues,
    }
    matchers = {
        name: xgrammar.GrammarMatcher(
            compiler.compile_structural_tag(tag.replace(grammar.schema_slot, schema, 1))
        )
        for name, tag in tags.items()
    }

    def allowed(matcher) -> set[int]:
        bitmask = xgrammar.allocate_token_bitmask(1, len(vocab))
        matcher.fill_next_token_bitmask(bitmask)
        return {
            token_id
            for token_id in range(len(vocab))
            if (bitmask[0, token_id // 32].item() >> (token_id % 32)) & 1
        }

    for token in grammar.implicit_closer:
        for name, matcher in matchers.items():
            assert token in allowed(matcher), (name, token)
            assert matcher.accept_token(token), (name, token)
    # Four tokens of the budget are left: the closer is not forced yet.
    assert allowed(matchers["bounded"]) > {2}
    for _ in range(budget - len(grammar.implicit_closer)):
        assert matchers["bounded"].accept_token(vocab.index("a"))
    assert allowed(matchers["bounded"]) == {2}


def test_a_thinking_budget_needs_markers_that_are_single_tokens():
    assert reasoning_grammar("qwen3", _NoTokenizer()).bounded is None
    assert reasoning_grammar("longcat_xml", _NoTokenizer()).bounded is None
