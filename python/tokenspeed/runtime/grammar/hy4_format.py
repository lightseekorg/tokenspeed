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

"""Authoritative HY4 reasoning and tool-marker resolution shared by engine and CLI."""

from __future__ import annotations

import contextlib
import dataclasses
import errno
import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

HY4_PARSER_NAMES = frozenset({"hy_v4", "hy4"})
OPENSOURCE_THINK_MARKERS = ("<think:opensource>", "</think:opensource>")
BARE_THINK_MARKERS = ("<think>", "</think>")

_JINJA_COMMENT_RE = re.compile(r"\{#.*?#\}", re.DOTALL)
_HY4_THINK_OPEN_RE = re.compile(r"<think(:[^\s>'\"]+)?>")
_HY4_TOOL_OPEN_RE = re.compile(r"<tool_calls?(:[^\s>'\"]+)?>")
_HY4_HYTK_RE = re.compile(r"\{%-?\s*set\s+HYTK\s*=\s*(['\"])([^'\"]*)\1\s*-?%\}")


@dataclasses.dataclass(frozen=True)
class Hy4CheckpointTemplates:
    """Templates discovered from a checkpoint directory in SMG precedence order."""

    default_template: str | None
    tool_use_template: str | None


def strip_jinja_comments(template: str) -> str:
    """Remove Jinja ``{# ... #}`` comments without executing template code."""
    return _JINJA_COMMENT_RE.sub("", template)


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
    if isinstance(parsed, str) and parsed.strip():
        return parsed
    if isinstance(parsed, dict):
        template = parsed.get("chat_template")
        if isinstance(template, str) and template.strip():
            return template
    raise ValueError(
        f"JSON chat template {source!r} must be a non-empty string or an object "
        "with a non-empty string 'chat_template' field"
    )


def resolve_chat_template_text(chat_template: str | None) -> str | None:
    """Resolve an explicit ``--chat-template`` file path or inline Jinja string.

    ``None`` means no explicit override was provided. Empty strings and empty
    template files are rejected explicitly so misconfigurations never silently
    fall back to checkpoint defaults.
    """
    if chat_template is None:
        return None
    if not chat_template.strip():
        raise ValueError("Explicit --chat-template must not be empty")
    if (
        "\n" not in chat_template
        and "\r" not in chat_template
        and "\x00" not in chat_template
    ):
        path = Path(chat_template)
        try:
            is_file = path.is_file()
        except OSError as exc:
            if exc.errno not in (errno.ENAMETOOLONG, errno.EINVAL):
                raise
            is_file = False
        if is_file:
            raw = path.read_text(encoding="utf-8")
            if path.suffix.lower() == ".json":
                return _decode_json_chat_template(raw, chat_template)
            if not raw.strip():
                raise ValueError(f"Chat template file {chat_template!r} is empty")
            return raw
    if _is_inline_chat_template(chat_template):
        return chat_template
    raise FileNotFoundError(f"Chat template file not found: {chat_template}")


def extract_config_chat_templates(config: dict[str, Any]) -> Hy4CheckpointTemplates:
    """Extract ``(default, tool_use)`` templates from ``tokenizer_config.json``."""
    cfg_tpl = config.get("chat_template")
    if isinstance(cfg_tpl, str) and cfg_tpl.strip():
        return Hy4CheckpointTemplates(default_template=cfg_tpl, tool_use_template=None)
    if isinstance(cfg_tpl, dict):
        default_tpl = cfg_tpl.get("default")
        tool_use_tpl = cfg_tpl.get("tool_use")
        return Hy4CheckpointTemplates(
            default_template=(
                default_tpl
                if isinstance(default_tpl, str) and default_tpl.strip()
                else None
            ),
            tool_use_template=(
                tool_use_tpl
                if isinstance(tool_use_tpl, str) and tool_use_tpl.strip()
                else None
            ),
        )
    if isinstance(cfg_tpl, list):
        default_tpl = None
        tool_use_tpl = None
        for entry in cfg_tpl:
            if (
                isinstance(entry, dict)
                and isinstance(entry.get("template"), str)
                and entry["template"].strip()
            ):
                name = entry.get("name")
                if name == "default":
                    default_tpl = entry["template"]
                elif name == "tool_use":
                    tool_use_tpl = entry["template"]
        return Hy4CheckpointTemplates(
            default_template=default_tpl, tool_use_template=tool_use_tpl
        )
    return Hy4CheckpointTemplates(default_template=None, tool_use_template=None)


def extract_tokenizer_default_template(tok_template: Any) -> str | None:
    """Extract the effective default template from a ``tokenizer.chat_template`` attribute."""
    templates = extract_config_chat_templates({"chat_template": tok_template})
    return templates.default_template or templates.tool_use_template


def read_checkpoint_chat_templates(tokenizer_dir: str | Path) -> Hy4CheckpointTemplates:
    """Read a checkpoint directory's chat templates in SMG's authoritative order.

    1. ``chat_template.jinja``
    2. ``tokenizer_config.json`` (``default`` / ``tool_use``)
    3. ``chat_template.json`` (only when neither of the above exists)
    """
    root = Path(tokenizer_dir)
    jinja_path = root / "chat_template.jinja"
    if jinja_path.is_file():
        with contextlib.suppress(OSError):
            content = jinja_path.read_text(encoding="utf-8")
            if content.strip():
                return Hy4CheckpointTemplates(
                    default_template=content, tool_use_template=None
                )

    cfg_path = root / "tokenizer_config.json"
    if cfg_path.is_file():
        with contextlib.suppress(OSError, ValueError):
            parsed = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                templates = extract_config_chat_templates(parsed)
                if templates.default_template or templates.tool_use_template:
                    return templates

    json_path = root / "chat_template.json"
    if json_path.is_file():
        with contextlib.suppress(OSError, ValueError):
            legacy = resolve_chat_template_text(str(json_path))
            if legacy:
                return Hy4CheckpointTemplates(
                    default_template=legacy, tool_use_template=None
                )

    return Hy4CheckpointTemplates(default_template=None, tool_use_template=None)


def _unique_hytk_suffix(code: str) -> str | None:
    values = {m.group(2) for m in _HY4_HYTK_RE.finditer(code)}
    return next(iter(values)) if len(values) == 1 else None


def hy4_template_think_markers(template: str) -> tuple[str, str] | None:
    """Extract unambiguous HY4 ``<think...>`` / ``</think...>`` markers from template text.

    Raises ``ValueError`` if the template references multiple conflicting HY4
    think marker formats that cannot be disambiguated by a single ``HYTK`` setting.
    """
    cleaned = strip_jinja_comments(template)
    openers = sorted({m.group(0) for m in _HY4_THINK_OPEN_RE.finditer(cleaned)})
    hytk_suffix = _unique_hytk_suffix(cleaned)
    if len(openers) > 1:
        if hytk_suffix is not None:
            hytk_open = f"<think{hytk_suffix}>"
            if hytk_open in openers:
                return (hytk_open, f"</think{hytk_suffix}>")
        raise ValueError(
            "Chat template contains multiple conflicting HY4 reasoning openers: "
            f"{openers!r}; pass an explicit '--chat-template' selecting one format"
        )
    if len(openers) == 1:
        opener = openers[0]
        return (opener, f"</think{opener[len('<think') : -1]}>")
    if hytk_suffix is not None:
        return (f"<think{hytk_suffix}>", f"</think{hytk_suffix}>")
    return None


def hy4_template_tool_suffix(template: str) -> str | None:
    """Extract unambiguous HY4 ``<tool_call...>`` / ``<tool_calls...>`` suffix from template text.

    Returns ``None`` when no HY4 tool markers appear. Raises ``ValueError`` if
    multiple conflicting suffixes appear without a single disambiguating ``HYTK``.
    """
    cleaned = strip_jinja_comments(template)
    suffixes = {m.group(1) or "" for m in _HY4_TOOL_OPEN_RE.finditer(cleaned)}
    hytk_suffix = _unique_hytk_suffix(cleaned)
    if len(suffixes) == 1:
        return next(iter(suffixes))
    if len(suffixes) > 1:
        if hytk_suffix is not None and hytk_suffix in suffixes:
            return hytk_suffix
        raise ValueError(
            "Chat template contains multiple conflicting HY4 tool marker suffixes: "
            f"{sorted(suffixes)!r}; pass an explicit '--chat-template' selecting one format"
        )
    if hytk_suffix is not None:
        return hytk_suffix
    return None


def hy4_vocab_think_pairs(vocab: Iterable[str]) -> list[tuple[str, str]]:
    """Return sorted complete ``(<think...>, </think...>)`` pairs present in ``vocab``."""
    vocab_set = vocab if isinstance(vocab, (set, frozenset, dict)) else set(vocab)
    pairs: set[tuple[str, str]] = set()
    for token in vocab_set:
        if match := _HY4_THINK_OPEN_RE.fullmatch(token):
            suffix = match.group(1) or ""
            closer = f"</think{suffix}>"
            if closer in vocab_set:
                pairs.add((token, closer))
    return sorted(pairs)


def hy4_think_markers_from_vocab(
    vocab: Iterable[str],
    *,
    override_template: str | None = None,
    default_template: str | None = None,
) -> tuple[str, str]:
    """Resolve HY4 think markers from templates first, then vocabulary.

    Rejects ambiguous multi-suffix vocabularies instead of arbitrarily picking
    a lexicographically earliest suffix.
    """
    for template in (override_template, default_template):
        if template is not None:
            matched = hy4_template_think_markers(template)
            if matched is not None:
                return matched

    pairs = hy4_vocab_think_pairs(vocab)
    if not pairs:
        return BARE_THINK_MARKERS
    if len(pairs) == 1:
        return pairs[0]
    suffixed = [pair for pair in pairs if pair != BARE_THINK_MARKERS]
    if suffixed == [OPENSOURCE_THINK_MARKERS]:
        return OPENSOURCE_THINK_MARKERS
    raise ValueError(
        "Tokenizer vocabulary contains ambiguous HY4 reasoning markers "
        f"{pairs!r} and no chat template disambiguates them; pass an explicit "
        "'--chat-template' to select the active format"
    )


def hy4_tool_suffix_from_template_and_vocab(
    template: str | None, vocab: Iterable[str]
) -> str | None:
    """Resolve HY4 tool marker suffix from template text, falling back to vocabulary."""
    if template is not None:
        suffix = hy4_template_tool_suffix(template)
        if suffix is not None:
            return suffix
    vocab_set = vocab if isinstance(vocab, (set, frozenset, dict)) else set(vocab)
    suffixes: set[str] = set()
    for token in vocab_set:
        if match := _HY4_TOOL_OPEN_RE.fullmatch(token):
            suffixes.add(match.group(1) or "")
    if not suffixes:
        return None
    if len(suffixes) == 1:
        return next(iter(suffixes))
    if suffixes == {"", ":opensource"}:
        return ":opensource"
    raise ValueError(
        f"Tokenizer vocabulary contains ambiguous HY4 tool marker suffixes {sorted(suffixes)!r}"
    )


def single_token_ids(
    tokenizer: Any,
    markers: tuple[str, ...],
    *,
    verify_encode: bool = False,
) -> tuple[int, ...] | None:
    """Return single-token IDs for ``markers`` when they round-trip cleanly.

    When ``verify_encode=True`` and ``tokenizer`` exposes ``encode``, also
    verifies that encoding each marker without special tokens produces the
    exact single token ID (and decodes back to the marker when ``decode`` is
    available).
    """
    ids = [tokenizer.convert_tokens_to_ids(marker) for marker in markers]
    if not all(isinstance(i, int) and not isinstance(i, bool) for i in ids):
        return None
    if list(tokenizer.convert_ids_to_tokens(ids)) != list(markers):
        return None
    if verify_encode and hasattr(tokenizer, "encode"):
        for marker, tok_id in zip(markers, ids):
            try:
                encoded = list(tokenizer.encode(marker, add_special_tokens=False))
            except TypeError:
                encoded = list(tokenizer.encode(marker))
            if encoded != [tok_id]:
                return None
            if hasattr(tokenizer, "decode"):
                try:
                    decoded = tokenizer.decode([tok_id], skip_special_tokens=False)
                except TypeError:
                    decoded = tokenizer.decode([tok_id])
                if decoded != marker:
                    return None
    return tuple(ids)


def resolve_checkpoint_primary_templates(
    templates: Hy4CheckpointTemplates, *, check_think_conflict: bool = True
) -> tuple[str | None, str | None]:
    """Return ``(primary_think_template, primary_tool_template)`` from checkpoint templates.

    Raises ``ValueError`` when ``check_think_conflict=True`` and both ``default``
    and ``tool_use`` templates specify conflicting HY4 reasoning markers.
    """
    default_tpl = templates.default_template
    tool_use_tpl = templates.tool_use_template
    if (
        check_think_conflict
        and default_tpl is not None
        and tool_use_tpl is not None
        and default_tpl != tool_use_tpl
    ):
        default_markers = hy4_template_think_markers(default_tpl)
        tool_markers = hy4_template_think_markers(tool_use_tpl)
        if (
            default_markers is not None
            and tool_markers is not None
            and default_markers != tool_markers
        ):
            raise ValueError(
                "Checkpoint default and tool_use chat templates resolve conflicting "
                f"HY4 reasoning markers ({default_markers!r} vs {tool_markers!r}); "
                "pass an explicit '--chat-template' override"
            )
    return default_tpl or tool_use_tpl, tool_use_tpl or default_tpl


def validate_hy4_single_token_markers(
    tokenizer: Any | None,
    markers: tuple[str, str],
    *,
    vocab: Any | None = None,
) -> None:
    """Ensure resolved HY4 markers round-trip as single token IDs in ``tokenizer``."""
    if tokenizer is None:
        return
    if hasattr(tokenizer, "convert_tokens_to_ids") and hasattr(
        tokenizer, "convert_ids_to_tokens"
    ):
        ok = single_token_ids(tokenizer, markers, verify_encode=True) is not None
    elif vocab is not None:
        ok = markers[0] in vocab and markers[1] in vocab
    else:
        return
    if not ok:
        raise ValueError(
            f"HY4 reasoning markers {markers!r} do not round-trip to single "
            "token IDs in the tokenizer vocabulary"
        )


def resolve_hy4_think_markers(
    tokenizer: Any | None, *, chat_template: str | None = None
) -> tuple[str, str]:
    """Resolve HY4 think markers for the serving tokenizer and optional override.

    Uses ``tokenizer.path`` (present on ``SmgTokenizer``) to read the exact
    on-disk templates SMG loads, falling back to ``tokenizer.chat_template``
    when no on-disk directory is attached.
    """
    override_text = resolve_chat_template_text(chat_template)
    vocab = (
        tokenizer.get_vocab()
        if tokenizer is not None and hasattr(tokenizer, "get_vocab")
        else None
    )

    if override_text is not None:
        if vocab is not None:
            markers = hy4_think_markers_from_vocab(
                vocab, override_template=override_text
            )
        else:
            markers = hy4_template_think_markers(override_text) or BARE_THINK_MARKERS
        validate_hy4_single_token_markers(tokenizer, markers, vocab=vocab)
        return markers

    tok_path = getattr(tokenizer, "path", None) if tokenizer is not None else None
    if isinstance(tok_path, (str, Path)) and Path(tok_path).is_dir():
        templates = read_checkpoint_chat_templates(tok_path)
    elif tokenizer is not None:
        templates = Hy4CheckpointTemplates(
            default_template=extract_tokenizer_default_template(
                getattr(tokenizer, "chat_template", None)
            ),
            tool_use_template=None,
        )
    else:
        templates = Hy4CheckpointTemplates(
            default_template=None, tool_use_template=None
        )

    primary_tpl, _ = resolve_checkpoint_primary_templates(
        templates, check_think_conflict=True
    )

    if vocab is not None:
        markers = hy4_think_markers_from_vocab(vocab, default_template=primary_tpl)
    else:
        markers = (
            hy4_template_think_markers(primary_tpl) if primary_tpl is not None else None
        ) or BARE_THINK_MARKERS
    validate_hy4_single_token_markers(tokenizer, markers, vocab=vocab)
    return markers


def _fast_tokenizer_single_tokens(fast_tok: Any, vocab_map: dict[str, int]) -> set[str]:
    single: set[str] = set()
    for token, tok_id in vocab_map.items():
        if (
            fast_tok.token_to_id(token) != tok_id
            or fast_tok.id_to_token(tok_id) != token
        ):
            continue
        if _HY4_THINK_OPEN_RE.fullmatch(token) or (
            token.startswith("</think") and token.endswith(">")
        ):
            enc = fast_tok.encode(token, add_special_tokens=False)
            if (
                list(enc.ids) != [tok_id]
                or fast_tok.decode([tok_id], skip_special_tokens=False) != token
            ):
                continue
        single.add(token)
    return single


def _smg_tokenizer_single_tokens(tok: Any, vocab_map: dict[str, int]) -> set[str]:
    single: set[str] = set()
    for token, tok_id in vocab_map.items():
        if (
            tok.convert_tokens_to_ids(token) != tok_id
            or tok.id_to_token(tok_id) != token
        ):
            continue
        if _HY4_THINK_OPEN_RE.fullmatch(token) or (
            token.startswith("</think") and token.endswith(">")
        ):
            if list(tok.encode(token, add_special_tokens=False)) != [tok_id]:
                continue
            if hasattr(tok, "decode"):
                try:
                    decoded = tok.decode([tok_id], skip_special_tokens=False)
                except TypeError:
                    decoded = tok.decode([tok_id])
                if decoded != token:
                    continue
        single.add(token)
    return single


def load_serving_tokenizer_vocab(tokenizer_dir: str) -> tuple[set[str], set[str]]:
    """Return ``(vocab_tokens, single_roundtrip_tokens)`` using the serving tokenizer.

    Prefers ``SmgTokenizer`` when ``smg`` is installed, then Hugging Face
    ``tokenizers.Tokenizer``, and finally explicit integer entries from minimal
    ``tokenizer.json`` fixtures without inventing synthetic token IDs.
    """
    try:
        from tokenspeed.runtime.utils.smg_tokenizer import SmgTokenizer
    except ImportError:
        SmgTokenizer = None  # type: ignore[assignment]

    if SmgTokenizer is not None:
        try:
            tok = SmgTokenizer(tokenizer_dir)
            vocab_map = tok.get_vocab()
            return set(vocab_map), _smg_tokenizer_single_tokens(tok, vocab_map)
        except ImportError:
            pass
        except (
            Exception
        ):  # noqa: BLE001 - minimal synthetic fixtures lack full SMG tables
            pass

    tok_json_path = Path(tokenizer_dir) / "tokenizer.json"
    if tok_json_path.is_file():
        try:
            from tokenizers import Tokenizer as FastTokenizer
        except ImportError:
            FastTokenizer = None  # type: ignore[assignment]

        if FastTokenizer is not None:
            try:
                fast_tok = FastTokenizer.from_file(str(tok_json_path))
                vocab_map = fast_tok.get_vocab(with_added_tokens=True)
                return set(vocab_map), _fast_tokenizer_single_tokens(
                    fast_tok, vocab_map
                )
            except (
                Exception
            ):  # noqa: BLE001 - minimal unit-test tokenizer.json fixtures
                pass

        with contextlib.suppress(OSError, ValueError):
            data = json.loads(tok_json_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                tok_to_id: dict[str, int] = {}
                id_to_tok: dict[int, str] = {}
                model_obj = data.get("model")
                model_vocab = (
                    model_obj.get("vocab") if isinstance(model_obj, dict) else None
                )
                if isinstance(model_vocab, dict):
                    for tok_text, tok_id in model_vocab.items():
                        if (
                            isinstance(tok_text, str)
                            and isinstance(tok_id, int)
                            and not isinstance(tok_id, bool)
                        ):
                            tok_to_id[tok_text] = tok_id
                            id_to_tok[tok_id] = tok_text
                added_tokens = data.get("added_tokens")
                if isinstance(added_tokens, list):
                    for entry in added_tokens:
                        if not isinstance(entry, dict):
                            continue
                        content = entry.get("content")
                        tok_id = entry.get("id")
                        if (
                            isinstance(content, str)
                            and isinstance(tok_id, int)
                            and not isinstance(tok_id, bool)
                        ):
                            tok_to_id[content] = tok_id
                            id_to_tok[tok_id] = content
                vocab = set(tok_to_id)
                single = {
                    token
                    for token, tok_id in tok_to_id.items()
                    if id_to_tok.get(tok_id) == token
                }
                return vocab, single

    return set(), set()
