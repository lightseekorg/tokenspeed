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

"""Compose xgrammar structural tags that defer constraint enforcement
past the model's reasoning channel.

Given a tokenspeed ``--reasoning-parser`` name and any xgrammar content
format (``JSONSchemaFormat``, ``RegexFormat``, ``GrammarFormat``, …),
``structural_tag_for_reasoning_response()`` produces an xgrammar
structural-tag JSON string that:

1. Uses xgrammar's ``get_builtin_structural_tag`` template for the
   matching model family (so the channel layout matches the model's
   chat-template expectations exactly).
2. Substitutes the response-channel content (default ``any_text``) with
   the supplied content format, so the constraint only kicks in inside
   that channel — reasoning content stays free-form.
3. Picks the template's reasoning mode: a chat template may open the
   reasoning block in the prompt (``...<think>\\n``) or leave it to the
   model, depending on the model and on options such as
   ``enable_thinking``.

This avoids the channel-preamble corruption that activating any grammar
at token 0 would cause for reasoning models (the model emits
``<|channel|>analysis<|message|>...`` etc. before the response, and a
naïve grammar would reject those tokens).

The engine applies it to a request's ``json_schema`` at admission (the
host's ingress), whatever frontend sent the request: ``reasoning_grammar``
gives the host the tags for both modes, with a slot for the schema, and the
reasoning block's marker ids, from which the host tells the mode by the
prompt. The host also uses those ids to count cumulative reasoning usage;
that accounting stays enabled when ``--grammar-backend none`` disables
schema constraints. DeepSeek V4.1's tool-block opener is an additional
implicit reasoning closer.
"""

from __future__ import annotations

import dataclasses
import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from tokenspeed.runtime.grammar.inkling2_json import (
    MessageBoundary,
    inkling2_boundary,
    inkling2_structural_tag,
)

# Engine reasoning_parser name → xgrammar builtin model template. ts serve
# translates these names only for the gateway. Unmapped parsers fall through
# to the unwrapped json_schema constraint.
# gpt-oss / harmony is intentionally absent: smg's Harmony Responses path
# wraps the schema in a structural tag itself, so the engine never sees
# json_schema for that family.
_REASONING_PARSER_TO_XGRAMMAR_MODEL: dict[str, str] = {
    "deepseek_r1": "deepseek_r1",
    "deepseek_v31": "deepseek_v3_2",
    "deepseek_v41": "deepseek_v3_2",
    "kimi": "kimi",
    "kimi_k25": "kimi",
    "minimax": "minimax",
    "qwen3": "qwen_3",
    "qwen3_thinking": "qwen_3",
    "glm45": "glm_4_7",
}

_DELIMITED_REASONING = {
    "ergo": ("<ctrl1>", "<ctrl2>"),
    "longcat_xml": ("<longcat_think>", "</longcat_think>"),
}


_HY4_THINK_OPEN_RE = re.compile(r"<think(:[^\s>]+)?>")
_HY4_HYTK_RE = re.compile(r"\{%-?\s*set\s+HYTK\s*=\s*(['\"])([^'\"]*)\1\s*-?%\}")
_HY4_PARSER_NAMES = frozenset({"hy_v4", "hy4"})


def _is_inline_chat_template(chat_template: str) -> bool:
    return (
        "\n" in chat_template
        or "{{" in chat_template
        or "{%" in chat_template
        or "{#" in chat_template
    )


def _decode_json_chat_template(raw: str, source: str) -> str:
    try:
        parsed = json.loads(raw)
    except ValueError as exc:
        raise ValueError(
            f"Failed to parse JSON chat template {source!r}: {exc}"
        ) from exc
    if isinstance(parsed, str) and parsed:
        return parsed
    if isinstance(parsed, dict):
        template = parsed.get("chat_template")
        if isinstance(template, str) and template:
            return template
    raise ValueError(
        f"JSON chat template {source!r} must be a non-empty string or an object "
        "with a non-empty string 'chat_template' field"
    )


def resolve_chat_template_text(chat_template: str | None) -> str | None:
    """Resolve an inline Jinja template or file override to template text.

    Explicit file paths are distinguished from inline templates so missing or
    unreadable files fail startup instead of falling back to the filename
    string. ``.json`` files follow SMG's string or ``{"chat_template": str}``
    decoding rules so unrelated JSON keys (such as ``added_tokens_decoder``)
    do not pollute marker matching.
    """
    if not chat_template:
        return None
    if _is_inline_chat_template(chat_template):
        return chat_template
    path = Path(chat_template)
    if not path.exists():
        raise FileNotFoundError(f"Chat template file not found: {chat_template}")
    raw = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        return _decode_json_chat_template(raw, chat_template)
    return raw


def _match_hy4_template_markers(
    template: str,
    suffixed: list[tuple[str, str]],
    has_bare: bool,
) -> tuple[str, str] | None:
    suffixed_complete = [
        pair for pair in suffixed if pair[0] in template and pair[1] in template
    ]
    bare_complete = has_bare and "<think>" in template and "</think>" in template
    if suffixed_complete:
        return min(suffixed_complete)
    if bare_complete:
        return ("<think>", "</think>")

    all_pairs = [*suffixed, *([("<think>", "</think>")] if has_bare else [])]
    opener_matches = [pair for pair in all_pairs if pair[0] in template]
    if len(opener_matches) == 1:
        return opener_matches[0]

    hytk_values = {m.group(2) for m in _HY4_HYTK_RE.finditer(template)}
    if len(hytk_values) == 1:
        suffix = next(iter(hytk_values))
        if not suffix and has_bare:
            return ("<think>", "</think>")
        candidate = (f"<think{suffix}>", f"</think{suffix}>")
        if candidate in suffixed:
            return candidate
    return None


def hy4_template_think_markers(template: str) -> tuple[str, str] | None:
    """Extract unambiguous HY4 ``<think...>`` / ``</think...>`` markers from template text."""
    openers = {m.group(0) for m in _HY4_THINK_OPEN_RE.finditer(template)}
    suffixed = [
        (tok, f"</think{tok[len('<think') : -1]}>")
        for tok in openers
        if tok != "<think>"
    ]
    has_bare = "<think>" in openers or "</think>" in template
    matched = _match_hy4_template_markers(template, suffixed, has_bare)
    if matched is not None:
        return matched
    hytk_values = {m.group(2) for m in _HY4_HYTK_RE.finditer(template)}
    if len(hytk_values) == 1:
        suffix = next(iter(hytk_values))
        return (f"<think{suffix}>", f"</think{suffix}>")
    return None


def _resolve_template_against_vocab(
    template: str,
    suffixed: list[tuple[str, str]],
    has_bare: bool,
) -> tuple[str, str] | None:
    if suffixed or has_bare:
        matched = _match_hy4_template_markers(template, suffixed, has_bare)
        if matched is not None:
            return matched
    return hy4_template_think_markers(template)


def hy4_think_markers_from_vocab(
    vocab: Iterable[str],
    *,
    override_template: str | None = None,
    default_template: str | None = None,
) -> tuple[str, str]:
    """Resolve HY4 think markers from vocabulary tokens and optional templates."""
    vocab_set = vocab if isinstance(vocab, (set, frozenset, dict)) else set(vocab)
    suffixed: list[tuple[str, str]] = []
    has_bare = False
    for token in vocab_set:
        if match := _HY4_THINK_OPEN_RE.fullmatch(token):
            suffix = match.group(1) or ""
            closer = f"</think{suffix}>"
            if closer in vocab_set:
                if suffix:
                    suffixed.append((token, closer))
                else:
                    has_bare = True
    if override_template is not None:
        matched = _resolve_template_against_vocab(override_template, suffixed, has_bare)
        if matched is not None:
            return matched
    if default_template is not None:
        matched = _resolve_template_against_vocab(default_template, suffixed, has_bare)
        if matched is not None:
            return matched
    if suffixed:
        return min(suffixed)
    if has_bare:
        return ("<think>", "</think>")
    return ("<think>", "</think>")


def _single_token_ids(tokenizer, markers: tuple[str, ...]) -> tuple[int, ...] | None:
    ids = [tokenizer.convert_tokens_to_ids(marker) for marker in markers]
    if not all(isinstance(i, int) for i in ids):
        return None
    if list(tokenizer.convert_ids_to_tokens(ids)) != list(markers):
        return None
    return tuple(ids)


def _extract_tokenizer_default_template(tok_template: Any) -> str | None:
    if isinstance(tok_template, str) and tok_template:
        return tok_template
    if isinstance(tok_template, dict):
        default = tok_template.get("default")
        if isinstance(default, str) and default:
            return default
        return next(
            (v for v in tok_template.values() if isinstance(v, str) and v), None
        )
    if isinstance(tok_template, list):
        first: str | None = None
        for entry in tok_template:
            if (
                isinstance(entry, dict)
                and isinstance(entry.get("template"), str)
                and entry["template"]
            ):
                if entry.get("name") == "default":
                    return entry["template"]
                if first is None:
                    first = entry["template"]
        return first
    return None


def _hy4_think_markers(
    tokenizer: Any | None, *, chat_template: str | None = None
) -> tuple[str, str]:
    """Return HY4's ``<think...>`` / ``</think...>`` markers from ``tokenizer``.

    Public HY4 / Hy4-flash checkpoints suffix structural tokens (such as
    ``<think:opensource>`` / ``</think:opensource>``), while unsuffixed
    checkpoints use ``<think>`` / ``</think>``. When both appear in the
    vocabulary, prefer an explicit ``chat_template`` override, then
    ``tokenizer.chat_template`` (matching complete pairs first, then a unique
    opener), falling back to suffixed pairs deterministically.
    """
    override_text = resolve_chat_template_text(chat_template)
    if hasattr(tokenizer, "get_vocab"):
        vocab = tokenizer.get_vocab()
        default_tpl = _extract_tokenizer_default_template(
            getattr(tokenizer, "chat_template", None)
        )
        markers = hy4_think_markers_from_vocab(
            vocab,
            override_template=override_text,
            default_template=default_tpl,
        )
        if override_text is not None:
            if hasattr(tokenizer, "convert_tokens_to_ids") and hasattr(
                tokenizer, "convert_ids_to_tokens"
            ):
                ok = _single_token_ids(tokenizer, markers) is not None
            else:
                ok = markers[0] in vocab and markers[1] in vocab
            if not ok:
                raise ValueError(
                    f"HY4 chat_template override resolved reasoning markers {markers!r} "
                    "that do not round-trip to single token IDs in the tokenizer vocabulary"
                )
        return markers
    if override_text is not None:
        if hasattr(tokenizer, "convert_tokens_to_ids") and hasattr(
            tokenizer, "convert_ids_to_tokens"
        ):
            markers = hy4_template_think_markers(override_text) or (
                "<think>",
                "</think>",
            )
            if _single_token_ids(tokenizer, markers) is None:
                raise ValueError(
                    f"HY4 chat_template override resolved reasoning markers {markers!r} "
                    "that do not round-trip to single token IDs in the tokenizer vocabulary"
                )
            return markers
        matched = hy4_template_think_markers(override_text)
        if matched is not None:
            return matched
    return ("<think>", "</think>")


def _structural_tag_for_inkling(content_format: Any) -> str:
    """Build Inkling's reasoning/content structural tag.

    The prompt already ends with ``<|message_model|>``. Generation should then
    contain zero or more reasoning blocks followed by the constrained answer
    inside the text content block.
    """
    from xgrammar.structural_tag import (
        AnyTextFormat,
        SequenceFormat,
        StarFormat,
        StructuralTag,
        TagFormat,
    )

    reasoning_block = TagFormat(
        begin="<|content_thinking|>",
        content=AnyTextFormat(),
        end="<|end_message|>",
    )
    response_block = TagFormat(
        begin="<|content_text|>",
        content=content_format,
        end="<|end_message|>",
    )
    tag = StructuralTag(
        format=SequenceFormat(
            elements=[
                StarFormat(content=reasoning_block),
                response_block,
            ]
        )
    )
    return tag.model_dump_json(by_alias=True)


def _structural_tag_for_delimited_reasoning(
    content_format: Any, markers: tuple[str, str], *, prompt_opens_reasoning: bool
) -> str:
    """Constrain the answer after a free-form block enclosed by two markers."""
    from xgrammar.structural_tag import (
        AnyTextFormat,
        OptionalFormat,
        SequenceFormat,
        StructuralTag,
        TagFormat,
    )

    reasoning = TagFormat(
        begin="" if prompt_opens_reasoning else markers[0],
        content=AnyTextFormat(),
        end=markers[1],
    )
    tag = StructuralTag(
        format=SequenceFormat(
            elements=[
                (
                    reasoning
                    if prompt_opens_reasoning
                    else OptionalFormat(content=reasoning)
                ),
                content_format,
            ]
        )
    )
    return tag.model_dump_json(by_alias=True)


def reasoning_block_markers(
    reasoning_parser: str,
    tokenizer: Any | None = None,
    *,
    chat_template: str | None = None,
) -> tuple[str, str] | None:
    """Return the strings that open and close the reasoning block.

    For example ``("<think>", "</think>")``. They are read from xgrammar's
    builtin template in ``"auto"`` mode, or the model-specific layout.
    Returns ``None`` when neither supplies a pair of markers.
    """
    if reasoning_parser in _DELIMITED_REASONING:
        return _DELIMITED_REASONING[reasoning_parser]
    if reasoning_parser in _HY4_PARSER_NAMES:
        return _hy4_think_markers(tokenizer, chat_template=chat_template)
    model = _REASONING_PARSER_TO_XGRAMMAR_MODEL.get(reasoning_parser)
    if model is None:
        return None

    import xgrammar

    fmt = xgrammar.get_builtin_structural_tag(model=model, reasoning="auto").format
    # Layout: [optional(reasoning block), response], where the block is a
    # tag, or a sequence that starts with the tag.
    if fmt.type != "sequence" or not fmt.elements:
        return None
    if fmt.elements[0].type != "optional":
        return None
    block = fmt.elements[0].content
    if block.type == "sequence" and block.elements:
        block = block.elements[0]
    if block.type != "tag" or not block.begin or not block.end:
        return None
    return block.begin, block.end


def structural_tag_for_reasoning_response(
    reasoning_parser: str,
    content_format: Any,
    *,
    prompt_opens_reasoning: bool,
    tokenizer: Any | None = None,
    block_markers: tuple[str, str] | None = None,
    chat_template: str | None = None,
) -> str | None:
    """Build a JSON-serialized xgrammar tag for reasoning and response content.

    ``content_format`` is any xgrammar content Format instance —
    ``JSONSchemaFormat``, ``RegexFormat``, ``GrammarFormat``, etc. It
    replaces the response channel's default ``any_text``.

    ``prompt_opens_reasoning`` says whether the prompt ends inside an open
    reasoning block. If it does, the reply continues that block (xgrammar's
    ``"enabled"`` mode). If not, the reply may open the block itself or
    answer directly (``"auto"``). Ergo's thinking-off prompt already contains both
    reasoning markers, so its reply starts directly in the content format.

    Returns ``None`` if ``reasoning_parser`` has no supported layout —
    the caller should leave the user's constraint unchanged in that case.
    """
    if reasoning_parser in _DELIMITED_REASONING:
        if reasoning_parser == "ergo" and not prompt_opens_reasoning:
            # Ergo's thinking-off prompt already includes both markers.
            from xgrammar.structural_tag import StructuralTag

            return StructuralTag(format=content_format).model_dump_json(by_alias=True)
        return _structural_tag_for_delimited_reasoning(
            content_format,
            _DELIMITED_REASONING[reasoning_parser],
            prompt_opens_reasoning=prompt_opens_reasoning,
        )
    if reasoning_parser in _HY4_PARSER_NAMES:
        markers = block_markers or _hy4_think_markers(
            tokenizer, chat_template=chat_template
        )
        return _structural_tag_for_delimited_reasoning(
            content_format,
            markers,
            prompt_opens_reasoning=prompt_opens_reasoning,
        )
    if reasoning_parser == "inkling":
        return _structural_tag_for_inkling(content_format)
    if reasoning_parser == "inkling2":
        # reasoning_grammar picks this or an answer continuation by the prompt's end.
        return inkling2_structural_tag(content_format, continue_final_message=False)

    model = _REASONING_PARSER_TO_XGRAMMAR_MODEL.get(reasoning_parser)
    if model is None:
        return None

    import xgrammar

    tag = xgrammar.get_builtin_structural_tag(
        model=model, reasoning="enabled" if prompt_opens_reasoning else "auto"
    )
    fmt = tag.format

    # Track whether the substitution actually landed. If it didn't
    # (template shape changed in a future xgrammar release, response
    # slot moved, etc.) we MUST NOT return the tag with the user's
    # constraint silently dropped — return None so the caller falls
    # back to the unwrapped constraint and the user gets the
    # constraint they asked for (at the cost of channel-preamble
    # corruption on reasoning models).
    substituted = False

    if fmt.type == "tags_with_separator":
        # harmony: the builtin template uses ``tags_with_separator``
        # which allows the model to repeat ``analysis sep final``
        # cycles indefinitely — and after the first JSON it does,
        # producing trailing ``<|end|><|start|>assistant…`` plus a
        # second JSON that the reasoning parser concatenates,
        # breaking ``json.loads``. ``stop_after_first=True`` is
        # *worse*: it ends after the FIRST tag (analysis only), so
        # ``content`` ends up empty.
        #
        # Instead we replace the format with a fixed sequence of
        # exactly one analysis tag, the literal separator, and one
        # final tag carrying the user's content. The matcher
        # forbids any further channel re-open after the final tag's
        # ``<|end|>``, so the model stops cleanly.
        from xgrammar.structural_tag import (
            ConstStringFormat,
            SequenceFormat,
            TagFormat,
        )

        analysis_tag: TagFormat | None = None
        final_tag: TagFormat | None = None
        for t in fmt.tags:
            if t.begin == "<|channel|>analysis<|message|>":
                analysis_tag = t
            elif t.begin == "<|channel|>final<|message|>":
                final_tag = t
        if analysis_tag is not None and final_tag is not None:
            final_tag.content = content_format
            tag.format = SequenceFormat(
                elements=[
                    analysis_tag,
                    ConstStringFormat(value=fmt.separator),
                    final_tag,
                ]
            )
            substituted = True
    elif fmt.type == "sequence":
        # qwen / deepseek_r1 / glm47 / kimi / minimax: the layout is
        # ``[reasoning_tag, response_any_text]``. Anchor on the LAST
        # element (the response) so the reasoning tag is never replaced
        # — even if xgrammar later inserts pre-reasoning preamble
        # elements.
        last_idx = len(fmt.elements) - 1
        if (
            last_idx >= 0
            and getattr(fmt.elements[last_idx], "type", None) == "any_text"
        ):
            fmt.elements[last_idx] = content_format
            substituted = True

    if not substituted:
        # Either the format type isn't one we know how to handle, or
        # the response slot wasn't where we expected. Bail out so the
        # user's constraint isn't silently dropped.
        return None

    return tag.model_dump_json(by_alias=True)


# The JSON schema a template's answer carries until the host puts a
# request's schema there: an object no request sends.
_SCHEMA_SLOT = {"__tokenspeed_reasoning_schema__": True}


# The bounded tag's budget until the host substitutes the request's.
_BUDGET_SLOT = 2_147_483_647


def _bound_reasoning_block(tag: str, closer: str, closer_id: int) -> str:
    """``tag`` with its reasoning block (the tag ending in ``closer``) held to
    ``_BUDGET_SLOT`` tokens and ended by the single token ``closer_id``.

    The block's text version of it, ``any_text``, excludes the closer's
    spelling: an ``any_tokens`` block would let the model spell the closer out
    of several tokens, and a reasoning parser reading the text would end the
    block early. The token end keeps the closer a single sampled token."""

    def blocks_ending_in(node):
        if isinstance(node, dict):
            if node.get("type") == "tag" and node.get("end") == closer:
                yield node
            for child in node.values():
                yield from blocks_ending_in(child)
        elif isinstance(node, list):
            for child in node:
                yield from blocks_ending_in(child)

    structural_tag = json.loads(tag)
    blocks = list(blocks_ending_in(structural_tag["format"]))
    if len(blocks) != 1 or blocks[0]["content"]["type"] != "any_text":
        raise RuntimeError(
            f"the structural tag has {len(blocks)} blocks ending in {closer!r}; "
            "a thinking budget needs exactly one, holding free text"
        )
    blocks[0]["content"] = {
        "type": "any_text",
        "excludes": [closer],
        "max_tokens": _BUDGET_SLOT,
    }
    blocks[0]["end"] = {"type": "token", "token": closer_id}
    return json.dumps(structural_tag, ensure_ascii=False, separators=(",", ":"))


@dataclasses.dataclass(frozen=True)
class ReasoningGrammar:
    """How the engine lets a request's JSON schema wait for the reasoning
    block (``--reasoning-parser``): structural tags whose answer is
    ``schema_slot``, which the host replaces with the request's schema.

    Attributes:
        continues: The tag for a reply that continues a reasoning block the
            prompt opened.
        may_open: The tag for a reply that may open the block itself or
            answer directly.
        schema_slot: The JSON text in both tags that the schema replaces.
        bounded: ``continues`` with the block held to ``budget_slot``
            tokens, for a request with a ``thinking_budget``. None when
            ``markers`` is None.
        budget_slot: The number in ``bounded`` that the budget replaces.
        markers: The block's opener and closer token ids, which tell
            whether a prompt ends inside the block: it does when the last of
            them in the prompt is the opener. None when they are not single
            tokens; every prompt then counts as having opened the block.
        implicit_closer: The token ids of a marker that ends reasoning without
            a closing marker (DeepSeek V4.1's tool block opener, from its
            "｜DSML｜ calls" text: the "<" and ">" around it merge with the
            neighbouring text and are not matched), in order, or (). The
            engine ends the block and its budget there too.
        boundary: For a model that writes each block's header itself
            (Inkling2), where a prompt may end, in place of ``markers``:
            ``continues`` then continues an empty answer header and
            ``may_open`` follows a closed message.
    """

    continues: str
    may_open: str
    schema_slot: str
    bounded: str | None
    budget_slot: str
    markers: tuple[int, int] | None
    implicit_closer: tuple[int, ...]
    boundary: MessageBoundary | None


def _reasoning_marker_ids(
    reasoning_parser: str,
    tokenizer,
    *,
    block_markers: tuple[str, str] | None = None,
) -> tuple[int, int] | None:
    markers = (
        block_markers
        if block_markers is not None
        else reasoning_block_markers(reasoning_parser, tokenizer)
    )
    if markers is None:
        return None
    ids = _single_token_ids(tokenizer, markers)
    return (ids[0], ids[1]) if ids is not None else None


# DeepSeek V4.1's tool block opener. Where the model writes it, its "<" and ">"
# merge with the text next to them (">" and the newline after it are one token,
# "<" joins a preceding "." or space), so the opener is not the token sequence
# its own text gives in isolation. The text between them is the part no
# neighbour changes.
_DSML_OPENER = "<｜DSML｜ calls>"
_DSML_OPENER_CORE = "｜DSML｜ calls"


def _reasoning_implicit_closer(reasoning_parser: str, tokenizer) -> tuple[int, ...]:
    """The token ids of a marker that ends the block without the closer, or ().

    DeepSeek V4.1 may write a tool block straight after thinking. Its opener
    is one token on some vocabularies; on others only the text between its
    "<" and ">" has tokens that do not depend on the neighbours, and that text
    is what is matched.
    """
    if reasoning_parser != "deepseek_v41":
        return ()
    ids = _single_token_ids(tokenizer, (_DSML_OPENER,))
    if ids is not None:
        return ids
    ids = tuple(
        tokenizer.convert_tokens_to_ids(piece)
        for piece in tokenizer.tokenize(_DSML_OPENER_CORE)
    )
    if not ids or any(not isinstance(i, int) for i in ids):
        return ()
    # Decoded, not joined from the token strings: a byte-level vocabulary
    # spells a space as "Ġ" there.
    if tokenizer.decode(list(ids)) != _DSML_OPENER_CORE:
        return ()
    return ids


def reasoning_grammar(
    reasoning_parser: str,
    tokenizer,
    *,
    chat_template: str | None = None,
) -> ReasoningGrammar | None:
    """The engine's ``ReasoningGrammar`` for ``reasoning_parser``, or None
    when xgrammar has no template for it: a JSON schema then constrains the
    whole reply.

    The engine's ``--reasoning-parser`` enables this configuration; setting a
    frontend parser alone does not enable the engine counter. Single-token
    markers also enable host-side usage accounting, independently of schema
    constraints, including with ``--grammar-backend none``. The host excludes
    prompt tokens and delimiters, continues a prompt-opened reasoning block,
    and counts committed reasoning tokens even without a generated closer.
    """
    from xgrammar.structural_tag import JSONSchemaFormat

    block_markers = reasoning_block_markers(
        reasoning_parser, tokenizer, chat_template=chat_template
    )
    tags = [
        structural_tag_for_reasoning_response(
            reasoning_parser,
            JSONSchemaFormat(json_schema=_SCHEMA_SLOT),
            prompt_opens_reasoning=opens,
            tokenizer=tokenizer,
            block_markers=block_markers,
            chat_template=chat_template,
        )
        for opens in (True, False)
    ]
    boundary = None
    if reasoning_parser == "inkling2":
        boundary = inkling2_boundary(tokenizer)
        tags[0] = inkling2_structural_tag(
            JSONSchemaFormat(json_schema=_SCHEMA_SLOT), continue_final_message=True
        )
    if None in tags:
        return None
    schema_slot = json.dumps(_SCHEMA_SLOT, separators=(",", ":"))
    for tag in tags:
        if tag.count(schema_slot) != 1:
            raise RuntimeError(
                f"reasoning-parser={reasoning_parser}: the structural tag "
                f"carries the schema slot {tag.count(schema_slot)} times"
            )
    markers = _reasoning_marker_ids(
        reasoning_parser, tokenizer, block_markers=block_markers
    )
    bounded = None
    if markers is not None:
        assert block_markers is not None
        bounded = _bound_reasoning_block(tags[0], block_markers[1], markers[1])
        for slot in (schema_slot, str(_BUDGET_SLOT)):
            if bounded.count(slot) != 1:
                raise RuntimeError(
                    f"reasoning-parser={reasoning_parser}: the bounded structural "
                    f"tag carries {slot} {bounded.count(slot)} times"
                )
    return ReasoningGrammar(
        continues=tags[0],
        may_open=tags[1],
        schema_slot=schema_slot,
        bounded=bounded,
        budget_slot=str(_BUDGET_SLOT),
        markers=markers,
        implicit_closer=_reasoning_implicit_closer(reasoning_parser, tokenizer),
        boundary=boundary,
    )
