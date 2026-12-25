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

"""Base causal language model: model + lm_head + logits_processor."""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

import torch
from torch import nn

from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.layers.linear import ReplicatedLinear
from tokenspeed.runtime.layers.logits_processor import LogitsMetadata, LogitsProcessor
from tokenspeed.runtime.layers.quantization import QuantizationConfig
from tokenspeed.runtime.layers.vocab_parallel_embedding import ParallelLMHead
from tokenspeed.runtime.model_loader.weight_utils import (
    default_weight_loader,
    non_unit_kv_scale_message,
    record_non_unit_kv_scales,
)
from tokenspeed.runtime.models.base.transformer_model import BaseTransformerModel
from tokenspeed.runtime.utils import add_prefix

if TYPE_CHECKING:
    from tokenspeed.runtime.configs.protocols import ConfigLike as PretrainedConfig
    from tokenspeed.runtime.layers.moe import MoECheckpointLoader


def _record_loaded_names(load_weights: Callable) -> Callable:
    """Track physical parameter writes and the canonical source stream.

    A delegating override and its ``super()`` loader share one stream. Only
    the outermost wrapper checks source names; inner loaders may rename them
    to fused or rank-local parameter names before loading.
    """

    @functools.wraps(load_weights)
    def wrapper(self: BaseCausalLM, *args: Any, **kwargs: Any) -> Any:
        depth = self._weight_update_load_depth
        self._weight_update_load_depth = depth + 1
        checked_stream = None
        try:
            if depth == 0:
                rejected = self._weight_update_non_unit_kv_scales
                complete = self._weight_update_required_names is not None
                normalize = self.canonical_checkpoint_items
                if rejected is not None or complete or normalize is not None:
                    weights = args[0] if args else kwargs["weights"]
                    if normalize is not None:
                        weights = normalize(weights)
                    if complete:
                        weights = self._record_weight_update_sources(weights)
                    if rejected is not None:
                        weights = record_non_unit_kv_scales(weights, rejected)
                    weights = iter(weights)
                    if complete:
                        checked_stream = weights
                    if args:
                        args = (weights, *args[1:])
                    else:
                        kwargs["weights"] = weights
            loaded = load_weights(self, *args, **kwargs)
            if checked_stream is not None:
                # Receiving every required name is not sufficient if a loader
                # returned early and left part of its input unconsumed.
                sentinel = object()
                if next(checked_stream, sentinel) is not sentinel:
                    raise ValueError(
                        f"{type(self).__name__}: load_weights did not consume "
                        "the complete checkpoint stream"
                    )
            if isinstance(loaded, set):
                self.record_loaded_weights(loaded)
            return loaded
        except BaseException:
            if self._weight_update_required_names is not None:
                self._weight_update_load_failed = True
            raise
        finally:
            self._weight_update_load_depth = depth

    return wrapper


def _derive_once(post_load_weights: Callable) -> Callable:
    """Defer a ``post_load_weights`` override while a session is active."""

    @functools.wraps(post_load_weights)
    def wrapper(self: BaseCausalLM, *args: Any, **kwargs: Any) -> None:
        if self._weight_update_active:
            self._weight_update_derive_pending = True
            return
        post_load_weights(self, *args, **kwargs)

    return wrapper


def tied_lm_head_logits_processor(
    processor_cls: type[LogitsProcessor],
    config: PretrainedConfig,
    mapping: Mapping,
    *,
    do_argmax: bool,
) -> LogitsProcessor:
    """The logits processor of an LM head tied to the vocab-parallel embedding.

    The head is the embedding, vocab-sharded over attention TP, and the ranks
    of that group hold the same rows with or without attention DP, so the
    vocabulary is gathered over it as without DP. ``mapping.lm_head``
    (replicated under attention DP by default) does not describe this head.

    Raises:
        ValueError: ``mapping.lm_head`` is vocab-sharded over a group other
            than attention TP (``--lm-head-tp-size``), which cannot reshard
            the embedding.
    """
    attn, lm_head = mapping.attn, mapping.lm_head
    if lm_head.has_tp and lm_head.tp_group != attn.tp_group:
        raise ValueError(
            "a tied LM head is the embedding, sharded over the attention TP "
            f"group; --lm-head-tp-size {lm_head.tp_size} cannot reshard it "
            f"(attention TP {attn.tp_size})"
        )
    return processor_cls(
        config,
        skip_all_gather=False,
        do_argmax=do_argmax,
        tp_rank=attn.tp_rank,
        tp_size=attn.tp_size,
        tp_group=attn.tp_group,
        attn_tp_size=attn.tp_size,
        dp_lm_head_tp=False,
    )


@dataclass(frozen=True)
class RoutedExpertShape:
    """The routed-expert shape a model passes to MoELayer, reported before the
    model is built by its ``get_routed_expert_shape(config)`` classmethod.

    Attributes:
        num_experts: Routed experts per MoE layer, across all EP ranks.
        top_k: Routed experts each token is sent to.
        hidden_size: Width of the routed experts' input and output rows; a
            latent MoE's routed width, not the model's hidden size.
        intermediate_size: Each routed expert's intermediate width.
    """

    num_experts: int
    top_k: int
    hidden_size: int
    intermediate_size: int


class BaseCausalLM(nn.Module):
    """Model + lm_head + logits_processor, plus the live weight-update session.

    Weight-loading contract for subclasses:

    * ``load_weights(weights)`` consumes a (possibly partial) checkpoint
      stream, ends by calling ``post_load_weights()`` and returns the
      ``named_parameters()`` names that received data (``set[str]``) when it
      can tell; the base class records the returned names for the session.
    * ``post_load_weights()`` derives state from the loaded parameters. It
      must be safe to re-run: write into derived tensors that already exist
      (``bind_or_copy``; captured CUDA graphs hold their addresses) and apply
      one-shot in-place transforms only to parameters that were reloaded
      (``_weight_update_loaded_names``; None means the initial load).

    An RL trainer rewrites the parameters of a serving model in place through
    many partial ``load_weights`` calls (one per NCCL broadcast, or whatever
    chunking the Model Updater SDK streams), so the per-call derivation would
    run once per chunk on a half-updated model. ``begin_weight_update`` /
    ``end_weight_update`` bracket the update: ``__init_subclass__`` wraps
    every subclass-defined ``post_load_weights`` so that, while the session
    is active, it only marks the derivation pending, and ``end_weight_update``
    runs it exactly once over the whole update. Overrides therefore need no
    session awareness of their own; subclasses that keep pairing state across
    chunks (a fused parameter assembled from several checkpoint tensors)
    extend ``begin_weight_update`` / ``end_weight_update`` /
    ``abort_weight_update`` to reset and verify it. The session also screens
    every chunk for KV-cache scales other than one and rejects the update at
    its end (``end_weight_update``), the check the initial load applies to
    the checkpoint, whoever drives the ``load_weights`` calls.

    A complete session also checks the canonical source names consumed by
    the outermost loader against ``required_weight_update_names``. Every
    required source must arrive exactly once; the session validates all
    models before any post-load derivation. The model declares discard
    support separately and lists its non-checkpoint preserved tensors in
    ``weight_discard_preserved_tensors``. A quantized model additionally needs
    its resolved ``QuantizationConfig`` to opt in to discard: every complete
    update must regenerate encoded weights and scales in their original storage.

    The session fields are class-level defaults so a subclass that builds
    itself without ``BaseCausalLM.__init__`` (the speculative drafts) still
    takes part in sessions.
    """

    model_cls: type[BaseTransformerModel]
    logits_processor_cls: ClassVar[type[LogitsProcessor]] = LogitsProcessor
    # Whether the model's MoE layers route through the process-global expert
    # placement (redundant replicas, load counters; ``moe/expert_location.py``)
    # and its loader fills every placed slot. ``build_expert_placement``
    # refuses the placement flags for a model that does not, so a placement
    # is never installed only to be ignored.
    supports_expert_placement: ClassVar[bool] = False
    # Whether the placed layers route rank-local rows through their own EP transport.
    expert_placement_local_rows: ClassVar[bool] = False
    # A heterogeneous draft that handles placement, load counters and weight moves.
    supports_draft_eplb: ClassVar[bool] = False
    # Stateless target rows may be independently packed; stateful attention
    # and sampling support are checked separately.
    supports_packed_verify: ClassVar[bool] = False
    # Opt in only when complete checkpoint loading and non-parameter state
    # restoration are both defined for this model.
    supports_weight_discard: ClassVar[bool] = False
    # Opt in only when ``self.model`` returns the taps ``layers_to_capture`` names (EAGLE3, DFLASH).
    supports_aux_capture: ClassVar[bool] = False

    @property
    def routed_experts_weights_of_layer(self) -> dict[int, list[torch.Tensor]]:
        """Each MoE layer's slot tensors, ``[num_local_slots, ...]`` in slot order.

        The online expert rebalance (``--enable-eplb``) moves these between
        slots and reserves a staging buffer of one layer's worth at startup.
        Keyed by the placement's layer id. Every model that opts in to expert
        placement provides it; the processed parameters (quantized weights and
        scales included) are what moves, so nothing is re-derived.

        One shape for every MoE model: a read-only property collecting each
        MoE block's ``get_moe_routed_weights()``. It is never assigned (an
        assignment to a setter-less property raises at load time).
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not expose its routed expert weights per "
            "layer; --enable-eplb needs routed_experts_weights_of_layer"
        )

    # Live weight-update session (see the class docstring). Declared here
    # with defaults and assigned again in ``__init__``.
    _weight_update_active: bool = False
    # Parameter names ``load_weights`` touched during the active session;
    # None outside a session (the initial load touches everything).
    _weight_update_loaded_names: set[str] | None = None
    # A ``post_load_weights`` call was deferred by the session.
    _weight_update_derive_pending: bool = False
    # KV-cache scales other than one seen by this session's ``load_weights``
    # calls (KV caches are written and read at unit scale); None outside a
    # session, where the loader screens the checkpoint itself.
    _weight_update_non_unit_kv_scales: list[str] | None = None
    # Canonical checkpoint names, distinct from the physical parameter names
    # above. Complete sessions require each source exactly once.
    _weight_update_required_names: set[str] | None = None
    _weight_update_source_names: set[str] | None = None
    _weight_update_redundant_names: frozenset[str] = frozenset()
    _weight_update_load_failed: bool = False
    _weight_update_load_depth: int = 0

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        load_weights = cls.__dict__.get("load_weights")
        if inspect.isfunction(load_weights):
            cls.load_weights = _record_loaded_names(load_weights)
        post_load_weights = cls.__dict__.get("post_load_weights")
        if inspect.isfunction(post_load_weights):
            cls.post_load_weights = _derive_once(post_load_weights)

    def __init__(
        self,
        config: PretrainedConfig,
        mapping: Mapping,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        encoder_only: bool = False,
    ) -> None:

        super().__init__()
        self.config = config
        self.mapping = mapping
        self.quant_config = quant_config
        self.capture_aux_hidden_states: bool = False
        self._weight_update_active = False
        self._weight_update_loaded_names = None
        self._weight_update_derive_pending = False
        self._weight_update_non_unit_kv_scales = None
        self._weight_update_required_names = None
        self._weight_update_source_names = None
        self._weight_update_redundant_names = frozenset()
        self._weight_update_load_failed = False
        self._weight_update_load_depth = 0

        self.encoder_only = encoder_only
        if encoder_only:
            # Vision-only role (EPD encode): never allocate the LM / lm_head /
            # logits processor (the LM allocation is the OOM at encode TP=1).
            # self.config is already set above for the vision path
            # (separate_deepstack_embeds needs self.config.hidden_size).
            self.model = None
            self.lm_head = None
            self.logits_processor = None
        else:
            self.model = self.resolve_model(config, mapping, quant_config, prefix)
            if mapping.is_last_pp_rank:
                self.lm_head = self.resolve_lm_head(config, quant_config, prefix)
                self.logits_processor = self.resolve_logits_processor(config)
            else:
                # Mid-pipeline stages emit hidden states, never logits.
                self.lm_head = None
                self.logits_processor = None
        self.post_init()

    def resolve_model(
        self,
        config: PretrainedConfig,
        mapping: Mapping,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ) -> BaseTransformerModel:

        return self.model_cls(
            config,
            mapping=mapping,
            quant_config=quant_config,
            prefix=add_prefix("model", prefix),
        )

    def resolve_lm_head(
        self,
        config: PretrainedConfig,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ) -> nn.Module:

        if getattr(config, "tie_word_embeddings", False):
            return self.model.embed_tokens

        # mapping.lm_head follows attention TP without attention DP and is
        # replicated (tp 1) under it unless --lm-head-tp-size widens it.
        if self.mapping.attn.has_dp and not self.mapping.lm_head.has_tp:
            return ReplicatedLinear(
                config.hidden_size,
                config.vocab_size,
                bias=False,
                quant_config=quant_config,
                prefix=add_prefix("lm_head", prefix),
            )

        return ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=add_prefix("lm_head", prefix),
            tp_rank=self.mapping.lm_head.tp_rank,
            tp_size=self.mapping.lm_head.tp_size,
            tp_group=self.mapping.lm_head.tp_group,
        )

    def resolve_logits_processor(self, config: PretrainedConfig) -> LogitsProcessor:

        if getattr(config, "tie_word_embeddings", False):
            return tied_lm_head_logits_processor(
                self.logits_processor_cls, config, self.mapping, do_argmax=False
            )
        return self.logits_processor_cls(
            config,
            skip_all_gather=self.mapping.attn.has_dp,
            tp_rank=self.mapping.lm_head.tp_rank,
            tp_size=self.mapping.lm_head.tp_size,
            tp_group=self.mapping.lm_head.tp_group,
            attn_tp_size=self.mapping.attn.tp_size,
            dp_lm_head_tp=self.mapping.attn.has_dp and self.mapping.lm_head.has_tp,
        )

    def post_init(self) -> None:
        """Hook for subclasses that need derived state after shared modules exist."""

    def require_aux_capture(self) -> None:
        """Refuse a capture request this model's forward would silently ignore."""
        if not self.supports_aux_capture:
            raise NotImplementedError(
                f"{type(self).__name__} does not return aux hidden states, so "
                "EAGLE3 and DFLASH drafts cannot attach to it"
            )

    def stores_capture_taps(self, ctx: ForwardContext) -> bool:
        """Whether this forward stores the draft's taps itself (for example in
        its decode monokernels), so that a draft's capture sink must not read
        them as the forward produces them."""
        return False

    def set_eagle3_layers_to_capture(self, layer_ids: list[int] | None = None) -> None:

        self.require_aux_capture()
        if layer_ids is None:
            num_layers = self.config.num_hidden_layers
            capture_layers = [2, num_layers // 2, num_layers - 3]
        else:
            capture_layers = self._capture_indices("EAGLE3", layer_ids)
        self.capture_aux_hidden_states = True
        self.model.layers_to_capture = capture_layers

    def set_dflash_layers_to_capture(self, layer_ids: list[int]) -> None:
        """Capture the target hidden states a DFLASH/DSpark draft consumes.

        Each forward that wants the taps handed over as they are produced
        attaches a ``ctx.target_capture_sink``; otherwise they are only
        collected.
        """

        self.require_aux_capture()
        capture_layers = self._capture_indices("DFLASH", layer_ids)
        self.capture_aux_hidden_states = True
        self.model.layers_to_capture = capture_layers
        # The draft concatenates captures in ascending layer order.
        self.model._dflash_capture_idx_map = {
            layer_idx: i for i, layer_idx in enumerate(capture_layers)
        }

    def _capture_indices(self, draft: str, layer_ids: list[int]) -> list[int]:
        """Map a draft's target layer ids to the forward's capture indices.

        Checkpoints name layer *outputs*, but a layer captures the residual
        entering it -- hence the ``+ 1`` shift. The last layer's output enters
        no layer: it is the final norm's residual, captured after the loop at
        index ``num_layers + 1``. Returns the indices in ascending order, the
        order in which the forward appends the taps.
        """
        num_layers = len(self.model.layers)
        if len(set(layer_ids)) != len(layer_ids):
            raise ValueError(f"{draft} target layer ids must be unique.")
        invalid = [val for val in layer_ids if val < 0 or val >= num_layers]
        if invalid:
            raise ValueError(
                f"{draft} target layer ids must map to capturable target layer "
                f"outputs. Got invalid ids {invalid}; valid range is "
                f"[0, {num_layers - 1}] for {num_layers} target layers."
            )
        return sorted(
            val + 1 if val + 1 < num_layers else num_layers + 1 for val in layer_ids
        )

    @torch.no_grad()
    def forward(
        self,
        ctx: ForwardContext,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:

        model_kwargs = self.prepare_model_kwargs(ctx, input_ids, kwargs)

        hidden_states, aux_hidden_states = self.model(
            input_ids,
            positions,
            ctx,
            **model_kwargs,
        )
        if not self.mapping.is_last_pp_rank:
            # Mid-pipeline stage: the executor sends this boundary state to
            # the next stage; there are no logits here.
            return hidden_states
        return self.exit_logits(input_ids, hidden_states, aux_hidden_states, ctx)

    def exit_logits(
        self,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        ctx: ForwardContext,
    ):
        """The model exit: prompt logprobs, sampled-row selection, the LM head.

        ``hidden_states`` are the rows this rank computed -- under query
        context parallelism its shard (``ctx.query_shard``). The logits
        processor scores the planned prompt rows on them, then selects the
        sampled rows (one per request; gathered across the group in request
        order on a shard) for the LM head; a full-hidden capture for the
        drafter stays the rows as given, which is the drafter's extend input.
        """
        return self.logits_processor(
            input_ids,
            hidden_states,
            self.lm_head,
            LogitsMetadata.from_forward_context(ctx),
            aux_hidden_states,
        )

    def prepare_model_kwargs(
        self, ctx: ForwardContext, input_ids: torch.Tensor, kwargs: dict
    ) -> dict:
        """Hook for subclasses to pass model-specific tensors."""
        model_kwargs = {}
        for key in ("input_embeds", "inputs_embeds", "pp_inbound"):
            if kwargs.get(key) is not None:
                model_kwargs[key] = kwargs[key]
        return model_kwargs

    # Weight loading.

    # Models with alternate checkpoint namespaces use the same names for
    # tensor writes, complete-update accounting and safetensors shape checks.
    canonical_checkpoint_items: ClassVar[
        Callable[[Iterable[tuple[str, Any]]], Iterable[tuple[str, Any]]] | None
    ] = None

    def get_stacked_params_mapping(self) -> list[tuple[str, str, int | str]]:

        return []

    def get_skip_weight_names(self) -> list[str]:

        return ["rotary_emb.inv_freq"]

    def get_expert_checkpoint_loader(self) -> MoECheckpointLoader | None:
        """The loader for this rank's routed experts, or None without experts."""

        return None

    @_record_loaded_names
    def load_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]], **kwargs: Any
    ) -> set[str]:
        """Load a (possibly partial) stream of checkpoint tensors.

        Returns the names of the parameters that received data; see the
        class docstring for the session contract.
        """

        stacked_params_mapping = self.get_stacked_params_mapping()
        skip_patterns = self.get_skip_weight_names()
        params_dict: dict[str, nn.Parameter] = dict(self.named_parameters())
        expert_loader = self.get_expert_checkpoint_loader()
        loaded: set[str] = set()

        for name, loaded_weight in weights:

            if any(pattern in name for pattern in skip_patterns):
                continue

            if expert_loader is not None and expert_loader.is_expert_checkpoint_weight(
                name
            ):
                # Experts this rank does not match belong to another EP rank.
                if expert_loader.matches(name):
                    loaded.add(expert_loader.load(name, loaded_weight))
                continue

            for param_name, weight_name, shard_id in stacked_params_mapping:

                if weight_name not in name:
                    continue

                name = name.replace(weight_name, param_name)

                if name.endswith(".bias") and name not in params_dict:
                    continue

                if name not in params_dict:
                    continue

                param = params_dict[name]
                param.weight_loader(param, loaded_weight, shard_id)
                loaded.add(name)

                break

            else:

                if name.endswith(".bias") and name not in params_dict:
                    continue

                if name not in params_dict:
                    continue

                param = params_dict[name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, loaded_weight)
                loaded.add(name)

        self.post_load_weights()
        return loaded

    # Live weight updates (see the class docstring).

    def required_weight_update_names(self) -> set[str]:
        """Canonical checkpoint names required for a complete model update.

        Models that support discarding weights return their rank-local source
        contract, excluding aliases loaded by another model in the session.
        These names precede any loader renaming or fused-parameter mapping.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not support complete weight updates"
        )

    def weight_discard_preserved_tensors(self) -> tuple[torch.Tensor, ...]:
        """Non-checkpoint tensors that must survive discarded weight storage.

        An opted-in model lists only immutable state that cannot be rebuilt
        from the new weights. Model parameters and reconstructible derived
        tensors must not be retained as a CPU weight backup.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not support weight discard"
        )

    def weight_discard_redundant_checkpoint_names(self) -> frozenset[str]:
        """Optional checkpoint aliases that do not own independent storage."""
        return frozenset()

    def weight_discard_ignored_disk_checkpoint_names(self) -> frozenset[str]:
        """Names a full disk checkpoint may carry without a local writer."""
        return frozenset()

    def reloadable_post_load_hooks(self) -> frozenset[Any]:
        """Return startup hooks and MoE preprocessors safe to refresh in place during disk weight updates."""
        return frozenset()

    def allow_redundant_checkpoint_names(self, names: frozenset[str]) -> None:
        """Allow extra source names to occur once without writing a parameter."""
        required = self._weight_update_required_names
        if required is None:
            raise RuntimeError("Checkpoint aliases require a complete weight update")
        if required & names:
            raise ValueError("Required checkpoint sources cannot also be aliases")
        self._weight_update_redundant_names |= names

    def _record_weight_update_sources(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> Iterable[tuple[str, torch.Tensor]]:
        required = self._weight_update_required_names
        received = self._weight_update_source_names
        assert required is not None and received is not None
        for name, tensor in weights:
            if name not in required and name not in self._weight_update_redundant_names:
                raise ValueError(
                    f"{type(self).__name__}: unexpected checkpoint weight {name!r}"
                )
            if name in received:
                raise ValueError(
                    f"{type(self).__name__}: duplicate checkpoint weight {name!r}"
                )
            received.add(name)
            if name in self._weight_update_redundant_names:
                continue
            yield name, tensor

    def _validate_weight_update_complete(self) -> None:
        required = self._weight_update_required_names
        if required is None:
            return
        if self._weight_update_load_failed:
            raise ValueError(
                f"{type(self).__name__}: a complete weight update failed while loading"
            )
        assert self._weight_update_source_names is not None
        missing = required - self._weight_update_source_names
        if missing:
            raise ValueError(
                f"{type(self).__name__}: missing checkpoint weights: {sorted(missing)}"
            )

    def weight_update_rejection(self, *, distributed: bool) -> str | None:
        """Return a refusal before cache flush, or None to continue admission.

        This local check must not mutate state or perform collectives.
        Only trainer broadcasts set distributed, regardless of model topology.
        """
        return None

    def begin_weight_update(self) -> None:
        """Enter a live weight-update session.

        Raises:
            RuntimeError: A session is already active.
        """
        if self._weight_update_active:
            raise RuntimeError(
                f"{type(self).__name__}: a weight-update session is already active"
            )
        self._weight_update_active = True
        self._weight_update_loaded_names = set()
        self._weight_update_derive_pending = False
        self._weight_update_non_unit_kv_scales = []
        self._weight_update_required_names = None
        self._weight_update_source_names = None
        self._weight_update_redundant_names = frozenset()
        self._weight_update_load_failed = False
        self._weight_update_load_depth = 0

    def end_weight_update(self) -> None:
        """Leave the session and run the deferred derivation once.

        ``post_load_weights`` runs only if a chunk asked for it, and with
        ``_weight_update_loaded_names`` still populated so a model can
        restrict derivations that are not idempotent to the parameters this
        update actually replaced. The session is closed whether or not the
        derivation raises. An update that streamed a KV-cache scale other
        than one is still loaded to completion and derived, so the model
        stays consistent, and then rejected.

        Raises:
            RuntimeError: No session is active.
            ValueError: The update carried a KV-cache scale other than one.
        """
        if not self._weight_update_active:
            raise RuntimeError(
                f"{type(self).__name__}: no weight-update session is active"
            )
        try:
            self._validate_weight_update_complete()
        except BaseException:
            self.abort_weight_update()
            raise
        # Leave the session first: the ``post_load_weights`` wrapper defers
        # only while one is active.
        self._weight_update_active = False
        rejected = self._weight_update_non_unit_kv_scales
        try:
            if self._weight_update_derive_pending:
                self.post_load_weights()
        finally:
            self.abort_weight_update()
        if rejected:
            # A subclass loader that hands the stream to ``super()`` screens
            # the same tensors twice; report each once.
            raise ValueError(
                f"{type(self).__name__}: "
                f"{non_unit_kv_scale_message(list(dict.fromkeys(rejected)))}"
            )

    def abort_weight_update(self) -> None:
        """Leave the session without deriving state (the update failed)."""
        self._weight_update_active = False
        self._weight_update_loaded_names = None
        self._weight_update_derive_pending = False
        self._weight_update_non_unit_kv_scales = None
        self._weight_update_required_names = None
        self._weight_update_source_names = None
        self._weight_update_redundant_names = frozenset()
        self._weight_update_load_failed = False
        self._weight_update_load_depth = 0

    def record_loaded_weights(self, names: Iterable[str]) -> None:
        """Remember which parameters this session's ``load_weights`` touched.

        The base class records what ``load_weights`` returns; calling this
        explicitly is harmless.
        """
        if self._weight_update_loaded_names is not None:
            self._weight_update_loaded_names.update(names)

    def post_load_weights(self) -> None:
        """Derive state from the loaded parameters (see the class docstring)."""

    def get_embed_and_head(self) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """The embedding and LM-head weights a draft may share with this target.

        A pipeline stage holds only its own side: the embedding lives on the
        first stage and the head on the last, so the missing side is None
        rather than a dereference of an absent module.
        """
        embed_tokens = self.model.embed_tokens
        embed = embed_tokens.weight if embed_tokens is not None else None
        head = self.lm_head.weight if self.lm_head is not None else None
        return embed, head

    def set_embed_and_head(
        self, embed: torch.Tensor | None, head: torch.Tensor
    ) -> None:
        """Alias the target's embedding and LM-head weights into this draft.

        ``embed=None`` means the target shares no embedding (a pipeline's last
        stage: it lives on the first stage). A generic draft keeps no embedding
        of its own, so it refuses; a pipeline-capable draft overrides this to
        keep the ``embed_tokens`` its checkpoint ships, and the factory checks
        ``get_embed_and_head`` still reports one afterwards.
        """
        if embed is None:
            raise ValueError(
                f"{type(self).__name__} shares the target embedding and cannot "
                "keep its own; it is not a pipeline-capable draft."
            )
        del self.lm_head.weight
        self.model.embed_tokens.alias_weight(embed)
        self.lm_head.weight = head

        if embed.device.type == "npu":
            torch.npu.empty_cache()
            torch.npu.synchronize()
        else:
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
