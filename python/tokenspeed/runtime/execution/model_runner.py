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

from __future__ import annotations

import hashlib
import inspect
import json
from contextlib import nullcontext
from functools import partial
from typing import TYPE_CHECKING

import torch
from tokenspeed_kernel.op_profile import ProfileSession
from tokenspeed_kernel.workspace import register_workspace_region

from tokenspeed.runtime.configs.numerics import require_verified_numerics
from tokenspeed.runtime.distributed.process_group_manager import (
    process_group_manager as pg_manager,
)
from tokenspeed.runtime.execution.model_update import (
    MODEL_UPDATER_REQUIRED,
    ModelUpdateAdapter,
    model_update_adapter_for,
)
from tokenspeed.runtime.execution.multimodal_runtime import MultimodalRuntime
from tokenspeed.runtime.execution.weight_loader import (
    WeightLoader,
    loaded_peer_checkpoint_id,
)
from tokenspeed.runtime.execution.weight_update_group import (
    _assert_not_split,
    _no_default_group_split,
)
from tokenspeed.runtime.layers.linear import (
    prepare_dp_linear_communication,
    release_dp_linear_communication,
)
from tokenspeed.runtime.layers.moe.peer_weights import peer_weights_controller_for
from tokenspeed.runtime.layers.moe.utils import initialize_moe_config
from tokenspeed.runtime.model_loader.weight_utils import (
    non_unit_kv_scale_message,
    record_non_unit_kv_scales,
)
from tokenspeed.runtime.models.base import BaseCausalLM
from tokenspeed.runtime.models.base.weight_update import weight_update_session
from tokenspeed.runtime.moe.expert_location import (
    build_expert_placement,
    get_global_expert_location_metadata,
    set_global_expert_location_metadata,
)
from tokenspeed.runtime.moe.expert_location_updater import (
    ExpertLocationUpdater,
    build_expert_location_updater,
)
from tokenspeed.runtime.multimodal.embedder import warmup_multimodal_encoders
from tokenspeed.runtime.utils import get_colorful_logger
from tokenspeed.runtime.utils.env import global_server_args_dict_update
from tokenspeed.runtime.utils.hf_transformers_utils import resolve_architecture
from tokenspeed.runtime.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

if TYPE_CHECKING:
    from tokenspeed.runtime.configs.model_config import ModelConfig
    from tokenspeed.runtime.distributed.mapping import Group
    from tokenspeed.runtime.execution.context import ForwardContext
    from tokenspeed.runtime.execution.drafter.base import BaseDrafter
    from tokenspeed.runtime.layers.logits_processor import LogitsProcessorOutput
    from tokenspeed.runtime.multimodal.inputs import MultimodalForwardContext
    from tokenspeed.runtime.utils.server_args import ServerArgs

logger = get_colorful_logger(__name__)


def infer_multimodal_encoder_dtype(model: torch.nn.Module) -> str | None:
    """Return the dtype of the loaded multimodal encoder when discoverable."""
    for path in (
        ("visual",),
        ("vision_tower",),
        ("audio_tower",),
        ("model", "visual"),
        ("model", "vision_tower"),
        ("model", "audio_tower"),
    ):
        component = model
        for name in path:
            component = getattr(component, name, None)
            if component is None:
                break
        else:
            dtype = getattr(component, "dtype", None)
            if isinstance(dtype, torch.dtype):
                return str(dtype).removeprefix("torch.")
            if isinstance(component, torch.nn.Module):
                for tensors in (component.parameters(), component.buffers()):
                    for tensor in tensors:
                        if tensor.is_floating_point():
                            return str(tensor.dtype).removeprefix("torch.")
    return None


def validate_output_vocabulary(model: torch.nn.Module, vocab_size: int) -> None:
    """Check the loaded target's logical logits width before allocating samplers."""
    # Models without logits (encoder workers and intermediate PP stages) have
    # no output vocabulary. Inspect the model interface, not padded/sharded weights.
    processor = getattr(model, "logits_processor", None)
    if processor is None:
        return
    actual = processor.config.vocab_size
    if actual != vocab_size:
        raise ValueError(
            f"{type(model).__name__} produces a logical output vocabulary of "
            f"{actual}, but the runtime vocab_size is {vocab_size}. "
            "The model must construct its output head and logits processor "
            "with the checkpoint's output_vocab_size."
        )


class ModelRunner:
    def __init__(
        self,
        # Configuration
        model_config: ModelConfig,
        server_args: ServerArgs,
        gpu_id: int,
        global_rank: int,
        *,
        checkpoint_load_group: tuple[int, ...] | None,
        is_draft_worker: bool = False,
    ):
        """Initialize ModelRunner with injected dependencies.

        Args:
            model_config: The model to build and load.
            server_args: Parsed server arguments.
            gpu_id: Local device index.
            global_rank: This worker's global rank.
            checkpoint_load_group: Global ranks that load this model together,
                used to coordinate checkpoint reads; None means every rank.
                A pipeline stage's draft names its stage, since the other
                stages may not build it (``create_model_runner``).
            is_draft_worker: Whether this is the speculative draft model.
        """
        # Store configuration
        self.model_config = model_config
        self.server_args = server_args
        # A committed WeightStore target uses its version instead of a file identity.
        self.peer_checkpoint_id: str | None = None
        self.device = server_args.device
        self.gpu_id = gpu_id
        self.global_rank = global_rank
        self.mapping = server_args.mapping
        self.is_generation = model_config.is_generation
        self.is_multimodal = model_config.is_multimodal
        self.is_draft_worker = is_draft_worker
        # Resolved against the loaded draft model when wiring the shared head.
        self.drafter_impl: type[BaseDrafter] | None = None
        self.checkpoint_load_group = checkpoint_load_group
        # Captured before startup hooks; later disk reloads replace the snapshot.
        self._disk_reload_shapes: dict[str, tuple[int, ...]] = {}
        self._weight_update_pg: torch.distributed.ProcessGroup | None = None
        self._weight_update_device: torch.device | None = None
        self.dp_linear_max_tokens: int | None = None
        # Model Updater SDK client for the Mooncake weight update; None
        # without --model-update-config and on the draft runner. Holds only
        # the arguments until the first update imports the SDK (on the
        # forward thread).
        self.model_update: ModelUpdateAdapter | None = model_update_adapter_for(
            server_args, global_rank=global_rank, is_draft_worker=is_draft_worker
        )
        # Set by load_model from the model's forward signature.
        self._model_forward_accepts_spec_step_idx: bool = False
        self.mambaish_config = getattr(model_config, "mambaish_config", None)
        self.is_hybrid_gdn = getattr(model_config, "is_hybrid_gdn", False)
        # Target and draft alike: the envelope covers every model that serves.
        require_verified_numerics(
            server_args.numerics,
            model_profile=model_config.model_profile,
            architecture=(
                model_config.model_profile_architecture
                or resolve_architecture(model_config.hf_config)
            ),
            quantization=model_config.quantization,
            vocab_size=model_config.vocab_size,
            hf_config=model_config.hf_config,
        )

        draft_moe_override = (
            self.is_draft_worker
            and server_args.draft_moe_backend is not None
            and server_args.draft_moe_backend != server_args.moe_backend
        )
        if draft_moe_override:
            saved_moe_backend = server_args.moe_backend
            server_args.moe_backend = server_args.draft_moe_backend

        # Auto-detect FP8 KV cache from checkpoint quant config (e.g. NVFP4 models
        # with kv_cache_quant_algo: "FP8" in hf_quant_config.json).
        if server_args.kv_cache_dtype == "auto":
            quant_cfg = model_config._parse_quant_hf_config()
            if quant_cfg is not None:
                kv_algo = quant_cfg.get("kv_cache_quant_algo")
                if isinstance(kv_algo, str) and kv_algo.upper() == "FP8":
                    server_args.kv_cache_dtype = "fp8_e4m3"
                    logger.info(
                        "Auto-detected kv_cache_dtype=fp8_e4m3 from checkpoint "
                        f"quant config (kv_cache_quant_algo={kv_algo!s})",
                    )

        global_server_args_dict_update(server_args)
        initialize_moe_config(server_args)

        self.memory_saver_adapter = TorchMemorySaverAdapter.create(
            enable=server_args.enable_memory_saver, device=self.device
        )
        # Layers and checkpoint loaders capture their model's placement at construction.
        # Restore the target global after building a draft; the two banks have different ids.
        target_placement = get_global_expert_location_metadata()
        with self.memory_saver_adapter.named_region("runtime_states"):
            self.expert_placement = build_expert_placement(
                server_args, model_config, draft=self.is_draft_worker
            )
        self.expert_location_updater: ExpertLocationUpdater | None = None
        set_global_expert_location_metadata(self.expert_placement)
        try:
            self.load_model()
            if (
                server_args.enable_eplb
                and self.expert_placement is not None
                and not (
                    self.is_draft_worker and server_args.eplb_balance_draft is False
                )
            ):
                with self.memory_saver_adapter.named_region("runtime_states"):
                    self.expert_location_updater = build_expert_location_updater(
                        self.model, model_config, server_args
                    )
        finally:
            if self.is_draft_worker:
                set_global_expert_location_metadata(target_placement)
        if draft_moe_override:
            server_args.moe_backend = saved_moe_backend
            global_server_args_dict_update(server_args)
            initialize_moe_config(server_args)

    def load_model(self):
        loaded = WeightLoader.load_model_with_metadata(
            model_config=self.model_config,
            server_args=self.server_args,
            device=self.device,
            gpu_id=self.gpu_id,
            memory_saver_adapter=self.memory_saver_adapter,
            checkpoint_load_group=self.checkpoint_load_group,
            is_draft_worker=self.is_draft_worker,
        )
        self.model = loaded.model
        self._disk_reload_shapes = loaded.checkpoint_shapes
        self.peer_checkpoint_id = loaded.peer_checkpoint_id
        self.agree_peer_checkpoint_id()
        if not self.is_draft_worker:
            validate_output_vocabulary(self.model, self.model_config.vocab_size)
        self._model_forward_accepts_spec_step_idx = self._forward_accepts_kwarg(
            self.model, "spec_step_idx"
        )

    @property
    def forward_accepts_spec_step_idx(self) -> bool:
        """Whether the model's ``forward`` declares ``spec_step_idx``.

        :meth:`forward` passes ``spec_step_idx`` through only when this holds
        (``**kwargs`` alone does not count); a drafter that selects depth by
        step must check it at construction rather than discover at serve time
        that every step ran depth 0.
        """
        return self._model_forward_accepts_spec_step_idx

    @property
    def multimodal_encoder_dtype(self) -> str | None:
        return infer_multimodal_encoder_dtype(self.model)

    def prepare_multimodal_runtime(self) -> None:
        """Prepare loaded multimodal encoders for serving.

        This is an explicit post-load phase because it can execute substantial
        GPU work. Language workers must call it before KV-cache memory
        profiling so retained encoder graph pools and lazy buffers are included
        in the cache budget. Encoder-only EPD workers call the same phase even
        though they do not allocate a KV cache.
        """
        self.encoder_graph_wrappers = MultimodalRuntime.install_encoder_graphs(
            self.model, self.server_args
        )
        if self.encoder_graph_wrappers:
            logger.info(
                "Multimodal encoder CUDA graphs installed for "
                f"{sorted(self.encoder_graph_wrappers)!s}",
            )

        warmup_device = torch.device(self.device)
        if warmup_device.type == "cuda" and warmup_device.index is None:
            warmup_device = torch.device("cuda", self.gpu_id)
        warmup_multimodal_encoders(
            self.model,
            device=warmup_device,
        )

    def prepare_communication_runtime(self, max_num_tokens: int) -> bool:
        """Allocate model communication buffers before cache planning.

        The expert load counters' live-row mask is reserved here too: it is
        sized by the largest MoE input a forward can carry (the MoE TP-EP
        group's all-gather of ``max_num_tokens`` rows per rank), must exist
        before the first forward (captured graphs hold its address) and is
        accounted for by the cache profile like the communication buffers.
        """
        # Model preparation retains workspace before the executor is constructed.
        register_workspace_region(
            partial(self.memory_saver_adapter.named_region, "kernel_state")
        )
        placement = self.expert_placement
        if placement is not None and placement.load_rows is not None:
            with self.memory_saver_adapter.named_region("runtime_states"):
                placement.reserve_load_rows(
                    self.server_args.mapping.moe.tp_ep_size * max_num_tokens
                )
        prepared = self.prepare_dp_linear_communication(max_num_tokens)
        prepare = getattr(self.model, "prepare_communication_runtime", None)
        if prepare is None:
            return prepared
        return bool(prepare(max_num_tokens)) or prepared

    def lamport_two_shot_capacities(self, max_decode_tokens: int) -> dict[Group, int]:
        """The all-reduce groups whose decode reductions the model routes to
        the Lamport two-shot, with the most elements one carries; empty for a
        model that declares none.

        Startup reserves and prepares them (``prepare_lamport_two_shot``),
        where the backend has the two-shot, around the ordinary reductions'
        preparation.

        Args:
            max_decode_tokens: Most token rows of a decode or verify forward.
        """
        capacities = getattr(self.model, "lamport_two_shot_capacities", None)
        if capacities is None:
            return {}
        return capacities(max_decode_tokens)

    def prepare_dp_linear_communication(self, max_num_tokens: int) -> bool:
        """Prepare only the DP Linear workspaces, at their serving capacity."""
        prepared = prepare_dp_linear_communication(
            self.model, max_num_tokens, self.model_config.dtype, backend=None
        )
        if prepared:
            self.dp_linear_max_tokens = max_num_tokens
        return prepared

    def release_dp_linear_communication(self) -> None:
        """Collectively release this model's DP projection communication only.

        Drain forwards and destroy referencing graphs first; keep process groups
        alive until release finishes on every peer. Cache re-capture retains
        these resources, so graph release alone must not call this method.
        """
        release_dp_linear_communication(self.model)

    @staticmethod
    def _forward_accepts_kwarg(model, name: str) -> bool:
        try:
            parameters = inspect.signature(model.forward).parameters
        except (TypeError, ValueError):
            return False

        return name in parameters

    def forward(
        self,
        ctx: ForwardContext,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        captured_hidden_states: torch.Tensor | None = None,
        input_embeds: torch.Tensor | None = None,
        multimodal_context: MultimodalForwardContext | None = None,
        spec_step_idx: int | None = None,
        pp_inbound=None,
        **kwargs,
    ) -> LogitsProcessorOutput:
        if pp_inbound is not None:
            kwargs["pp_inbound"] = pp_inbound
        if not self.is_generation:
            kwargs["get_embedding"] = True
        if captured_hidden_states is not None:
            kwargs["captured_hidden_states"] = captured_hidden_states
        if input_embeds is not None:
            kwargs["input_embeds"] = input_embeds
        if multimodal_context is not None:
            kwargs["multimodal_context"] = multimodal_context
        if spec_step_idx is not None and self.forward_accepts_spec_step_idx:
            kwargs["spec_step_idx"] = spec_step_idx

        profile = ProfileSession.current()
        model_scope = (
            profile.layer(
                self.model,
                name=f"{type(self.model).__name__}.forward",
                display_name="Model",
            )
            if profile is not None and profile.is_bound(self.model)
            else nullcontext()
        )
        with model_scope:
            return self.model.forward(
                ctx,
                input_ids,
                positions,
                **kwargs,
            )

    # ------------------------------------------------------------------ #
    # RL online weight sync: receive NCCL-broadcast weights from a trainer.
    #
    # Mirrors the slime/SGLang sender contract: the trainer occupies ranks
    # ``0..rank_offset-1`` and each inference worker joins at
    # ``rank_offset + global_rank``. The trainer broadcasts each named weight
    # from rank 0 (in ``names`` order); this worker receives in the same order
    # and applies via the model's ``load_weights`` (the same name->param mapping,
    # including fused/stacked params, used by the initial load).
    # ------------------------------------------------------------------ #

    def init_weights_update_group(self, obj) -> tuple[bool, str]:
        """Join the trainer's ``torch.distributed`` NCCL weight-update group.

        The trainer (slime/sglang dialect) creates the peer group with
        ``init_process_group(init_method="tcp://addr:port", rank=0, world_size)``
        and pushes weights via ``dist.broadcast(..., src=0)``. We must rendezvous
        through the *same* torch TCP-store + NCCL-unique-id handshake — a
        ``StatelessProcessGroup``/``PyNcclCommunicator`` keys its store
        differently and never forms a joint communicator with a torch group, so
        the broadcast would deadlock. Build a standalone, non-default group (via
        the same private helper torch's own ``init_process_group`` uses) so it
        never collides with the engine's own world. Because that world group is
        created with a bound device, we also have to guard the new group
        against torch silently splitting it off the engine's own communicator
        instead of rendezvousing with the trainer.
        """
        from packaging.version import parse as _parse_version
        from torch.distributed.distributed_c10d import (
            Backend,
            PrefixStore,
            _new_process_group_helper,
            _world,
            default_pg_timeout,
            rendezvous,
        )

        try:
            rank = int(obj.rank_offset) + self.global_rank
            world_size = int(obj.world_size)
            group_name = str(getattr(obj, "group_name", "weight_update_group"))
            backend = Backend(str(getattr(obj, "backend", "nccl")))
            if backend == Backend.NCCL and pg_manager.single_rank_nccl_buffsize:
                # NCCL fixed this process's staging-buffer size at world init.
                logger.warning(
                    f"Joining NCCL weight-update group {group_name!s} with the "
                    f"one-rank NCCL_BUFFSIZE={pg_manager.single_rank_nccl_buffsize}: "
                    "weight broadcasts stage through these small buffers. Set "
                    "NCCL_BUFFSIZE when launching the server (e.g. 4194304, NCCL's "
                    "default) for full weight-sync bandwidth."
                )
            device = torch.device(f"cuda:{self.gpu_id}")
            torch.cuda.set_device(device)

            timeout = default_pg_timeout
            init_method = f"tcp://{obj.master_address}:{int(obj.master_port)}"
            store, rank, world_size = next(
                rendezvous(init_method, rank, world_size, timeout=timeout)
            )
            store.set_timeout(timeout)
            store = PrefixStore(group_name, store)
            opt = (
                "backend_options"
                if _parse_version(torch.__version__) >= _parse_version("2.6")
                else "pg_options"
            )
            with _no_default_group_split():
                pg, _ = _new_process_group_helper(
                    world_size,
                    rank,
                    [],
                    backend,
                    store,
                    group_name=group_name,
                    **{opt: None},
                    timeout=timeout,
                )
            _world.pg_group_ranks[pg] = {i: i for i in range(world_size)}
            try:
                _assert_not_split(pg, device)
            except RuntimeError:
                torch.distributed.destroy_process_group(pg)
                raise

            self._weight_update_pg = pg
            self._weight_update_device = device
            logger.info(
                f"weight-update group joined: rank={rank:d} world_size={world_size:d} "
                f"device={device!s} group={group_name!s}",
            )
            return True, "weight update group initialized"
        except Exception as e:  # noqa: BLE001 - surface to the control plane
            logger.exception("init_weights_update_group failed")
            return False, str(e)

    def update_weights_from_distributed(self, obj) -> tuple[bool, str]:
        """Receive trainer-broadcast weights over the NCCL group and load them."""
        import torch.distributed as dist

        if self.mapping.moe_weight_sharing_size is not None:
            return (
                False,
                "Peer expert weights are immutable; restart to change the checkpoint",
            )
        pg = self._weight_update_pg
        if pg is None:
            return False, "weight update group not initialized"
        try:
            names = list(obj.names)
            dtype_names = list(obj.dtype_names)
            shapes = [tuple(s) for s in obj.shapes]
            device = self._weight_update_device

            def _recv():
                # NCCL broadcasts are ordered collectives: receive each weight in
                # the trainer's send order (rank 0 is the trainer) and hand it to
                # the model's loader (the same name->param mapping, including
                # fused/stacked params, used by the initial load).
                for name, dtype_name, shape in zip(names, dtype_names, shapes):
                    buf = torch.empty(
                        shape, dtype=getattr(torch, dtype_name), device=device
                    )
                    dist.broadcast(buf, src=0, group=pg)
                    yield name, buf

            # The update loads to completion so the model stays consistent,
            # then fails on a scale. A BaseCausalLM session screens the stream
            # itself and raises at its end; this wrap covers the loaders no
            # session screens (a wrapper's own, around its causal LMs).
            rejected: list[str] = []
            with weight_update_session(
                [self.model], require_complete=False, cpu_group=None
            ):
                self.model.load_weights(record_non_unit_kv_scales(_recv(), rejected))
            torch.cuda.synchronize(device)
            if rejected:
                return False, (
                    f"applied {len(names)} weights, but the update is rejected and "
                    f"its weight version not advanced: {non_unit_kv_scale_message(rejected)}; "
                    "resend the weights without KV-cache scales"
                )
            return True, f"updated {len(names)} weights"
        except Exception as e:  # noqa: BLE001 - surface to the control plane
            logger.exception("update_weights_from_distributed failed")
            return False, str(e)

    def _weight_update_cpu_group(
        self, models: list[torch.nn.Module]
    ) -> torch.distributed.ProcessGroup | None:
        """Match the ranks that enter the Host weight operation together."""
        mapping = self.mapping
        if (
            mapping.has_attn_dp
            and not mapping.requires_forward_coordination
            and self.server_args.kvstore_storage_backend is None
        ):
            # Independent DP replicas reload separately. A mutable peer weight
            # owner retains the world agreement used before its shards refresh.
            if not any(
                (owner := peer_weights_controller_for(model)) is not None
                and owner.owned_updates_enabled
                for model in models
            ):
                return None
        # A pipeline's replica includes all stages. Coupled attention-DP
        # workers (including workers sharing L3) enter the Host gate together.
        ranks = mapping.world_group
        return pg_manager.get_process_group("gloo", ranks) if len(ranks) > 1 else None

    def update_weights_from_mooncake(
        self,
        version: int,
        models: list[torch.nn.Module],
        *,
        require_complete: bool,
        snapshot: dict | None = None,
    ) -> tuple[bool, str]:
        """Read one committed weight-store version into ``models`` in place.

        Runs on the forward thread. The SDK streams partial ``load_weights``
        calls, so the models are bracketed in a weight-update session. Wait for
        the runner's accelerator to complete the update before acknowledging it
        and clear its allocator cache on both success and failure.

        Args:
            version: The committed version to load.
            models: Target first, then the draft when the server's
                ``--model-update-draft-weights`` is ``refresh``.
            require_complete: Validate the entire canonical source inventory;
                required whenever old model weights were discarded.
            snapshot: Optional SDK publication directory for this version.

        Returns:
            ``(ok, message)`` for the control plane.
        """
        if self.model_update is None:
            return False, MODEL_UPDATER_REQUIRED
        device_module = torch.get_device_module(self.device)
        remappable_peer = (
            self.server_args.enable_memory_saver
            and self.server_args.peer_prefix_port is not None
        )
        update_failed = False
        try:
            with weight_update_session(
                models,
                require_complete=require_complete or remappable_peer,
                cpu_group=self._weight_update_cpu_group(models),
            ):
                result = self.model_update.update(models, version, snapshot=snapshot)
                if self.server_args.enable_memory_saver:
                    # Agree queued copy errors before deriving state on any rank.
                    device_module.synchronize(self.gpu_id)
            device_module.synchronize(self.gpu_id)
            return True, f"applied model version {version}: {result}"
        except Exception as e:  # noqa: BLE001 - surface to the control plane
            update_failed = True
            logger.exception("update_weights_from_mooncake failed")
            return False, str(e)
        finally:
            if update_failed and self.server_args.enable_memory_saver:
                # A failed SDK call or post-load hook can leave work in flight.
                try:
                    device_module.synchronize(self.gpu_id)
                except Exception:
                    logger.exception(
                        "Device synchronization after a failed weight update"
                    )
            try:
                device_module.empty_cache()
            except Exception:
                if not update_failed:
                    raise
                logger.exception("Device cache cleanup after a failed weight update")

    def agree_peer_checkpoint_id(self) -> None:
        """Include every worker contributing to this attention-DP rank's forward."""
        local = self.peer_checkpoint_id
        if local is None or not self.mapping.requires_forward_coordination:
            return
        group = pg_manager.get_process_group("gloo", self.mapping.world_group)
        peers = [None] * self.mapping.world_size
        torch.distributed.all_gather_object(peers, local, group=group)
        # Bind the local weights as well as the ordered expert/dense shards.
        payload = json.dumps([local, peers], separators=(",", ":")).encode()
        self.peer_checkpoint_id = "forward-" + hashlib.sha256(payload).hexdigest()

    def check_disk_reloadable(self, model_path: str) -> None:
        from tokenspeed.runtime.model_loader.loader import post_load_transformed_modules

        transformed = post_load_transformed_modules(self.model)
        if transformed:
            more = len(transformed) - 3
            message = (
                "update_weights_from_disk cannot reload this model in place: the "
                "startup loader transformed its weights after loading ("
                + ", ".join(transformed[:3])
                + (f", and {more} more" if more > 0 else "")
                + "), and a checkpoint holds them untransformed. Nothing was "
                f"written; restart the engine with {model_path!r} instead"
            )
            raise ValueError(message)

    def update_weights_from_disk(self, obj) -> tuple[bool, str]:
        """Reload this worker's parameters in place from a checkpoint directory.

        The checkpoint is streamed the way the startup loader streams it
        (``DefaultModelLoader.get_checkpoint_weights``) into the model's own
        ``load_weights``, so fused and stacked parameters map, the checkpoint
        directory is bound and the load group is chosen as on the initial
        load. The reported count comes from the tensors the loader actually
        yielded, not from the request: a checkpoint that yields nothing is a
        failure, not a success that updated nothing.

        Refusals write nothing: a model whose weights the startup loader
        transformed after loading (``post_load_transformed_modules``) cannot
        take checkpoint tensors at all, and a safetensors checkpoint with an
        unreadable shard or a tensor shaped differently from the checkpoint
        the model holds would fail partway through the load. A failure after
        tensors have reached the model says the weights may be partial.
        """
        from tokenspeed.runtime.configs.load_config import LoadConfig, LoadFormat
        from tokenspeed.runtime.model_loader.loader import (
            DefaultModelLoader,
            RunaiModelStreamerLoader,
            get_model_loader,
            validate_futuretensor_environment,
        )
        from tokenspeed.runtime.model_loader.object_store import is_object_store_uri

        model_path = str(obj.model_path)
        load_format = obj.load_format or self.server_args.load_format
        consumed = 0
        row_shard_names: set[str] = set()
        try:
            device_module = torch.get_device_module(self.device)
            remappable_peer = (
                self.server_args.enable_memory_saver
                and self.server_args.peer_prefix_port is not None
            )
            require_complete = remappable_peer or (
                self.server_args.enable_memory_saver
                and self.server_args.weight_memory_policy == "discard"
            )
            ignored_disk_names: frozenset[str] = frozenset()
            shapes = None
            weights = None

            peer_checkpoint_id = None
            loader = None

            cpu_group = self._weight_update_cpu_group([self.model])

            def _prepare_disk_load() -> None:
                """Validate and open this rank's stream before any peer starts loading."""
                nonlocal ignored_disk_names, shapes, weights, model_path, loader
                if require_complete:
                    ignored_disk_names = (
                        self.model.weight_discard_ignored_disk_checkpoint_names()
                    )
                    self.model.allow_redundant_checkpoint_names(ignored_disk_names)
                self.check_disk_reloadable(model_path)
                loader = get_model_loader(
                    LoadConfig(
                        load_format=load_format,
                        download_dir=self.server_args.download_dir,
                        model_loader_extra_config=(
                            self.server_args.model_loader_extra_config
                        ),
                        ext_yaml=self.server_args.ext_yaml,
                        weight_loader_prefetch_checkpoints=(
                            self.server_args.weight_loader_prefetch_checkpoints
                        ),
                        weight_loader_prefetch_num_threads=(
                            self.server_args.weight_loader_prefetch_num_threads
                        ),
                        checkpoint_load_group=self.checkpoint_load_group,
                    )
                )
                if not isinstance(loader, DefaultModelLoader):
                    message = (
                        f"load_format {load_format!r} selects "
                        f"{type(loader).__name__}, which does not read checkpoint "
                        "files; an in-place reload needs a file-backed format"
                    )
                    raise ValueError(message)
                if (
                    isinstance(loader, RunaiModelStreamerLoader)
                    and cpu_group is None
                    and self.mapping.world_size > 1
                ):
                    loader.rank_local_reload = True
                elif loader.load_config.load_format in (
                    LoadFormat.FUTURETENSOR,
                    LoadFormat.MOONCAKE,
                ):
                    validate_futuretensor_environment(
                        loader.load_config.load_format,
                        device=torch.device(self.device),
                        collective=False,
                    )
                    # Keep live FutureTensor/Mooncake disk reloads rank-local so
                    # independent DP replicas never deadlock and a read failure
                    # cannot abort the shared serving NCCL communicator.
                    loader.rank_local_reload = True
                folder, shapes, problem = self._check_disk_reload(
                    loader, model_path, ignored_disk_names
                )
                if problem is not None:
                    raise ValueError(f"{problem}; nothing was written")
                if remappable_peer and not is_object_store_uri(model_path):
                    # Pin Hub loads to their snapshot. Remote shards keep their URI.
                    model_path = folder
                weights = loader.get_checkpoint_weights(
                    model_path,
                    None,
                    self.model,
                    self.model_config.mapping,
                    on_row_write=row_shard_names.add,
                )

            def _counted():
                nonlocal consumed
                assert weights is not None
                for name, tensor in weights:
                    row_shard_names.discard(name)
                    consumed += 1
                    yield name, tensor

            with weight_update_session(
                [self.model],
                require_complete=require_complete,
                cpu_group=cpu_group,
                preflight=_prepare_disk_load,
            ):
                # Same session and KV-cache scale screen as a distributed load.
                rejected: list[str] = []
                try:
                    self.model.load_weights(
                        record_non_unit_kv_scales(
                            _counted(),
                            rejected,
                        )
                    )
                except Exception:
                    # Drain earlier copies without replacing the loader's error.
                    try:
                        device_module.synchronize(self.gpu_id)
                    except Exception:
                        logger.exception(
                            "Device synchronization after a failed disk load"
                        )
                    raise
                finally:
                    if weights is not None:
                        weights.close()
                # Observe asynchronous copy errors before post-load hooks.
                device_module.synchronize(self.gpu_id)
                if remappable_peer:
                    peer_checkpoint_id = loaded_peer_checkpoint_id(
                        loader.checkpoint_sources, self.server_args, load_format
                    )
                if self.mapping.moe_weight_sharing_size is not None and rejected:
                    raise ValueError(non_unit_kv_scale_message(rejected))
            if consumed == 0:
                return False, (
                    f"no checkpoint tensors found at {model_path!r}; "
                    "nothing was updated"
                )
            if rejected:
                return False, (
                    f"{non_unit_kv_scale_message(rejected)}; a weight update keeps "
                    f"the KV-cache scales loaded at startup ({consumed} checkpoint "
                    "tensors had reached the model)"
                )
            device_module.synchronize(self.gpu_id)
        except Exception as e:  # noqa: BLE001 - surface to the control plane
            logger.exception("update_weights_from_disk failed")
            reached = consumed + len(row_shard_names)
            if reached == 0:
                return False, str(e)
            return False, (
                f"{e} (after {reached} checkpoint tensors had reached the "
                "model, so its weights may now mix the old and new "
                "checkpoints: reload a complete checkpoint or restart the "
                "engine)"
            )

        self.model_config.model_path = model_path
        if remappable_peer:
            self.peer_checkpoint_id = peer_checkpoint_id
        self._disk_reload_shapes = shapes or {}
        logger.info(f"weights reloaded from {model_path!s} ({consumed:d} tensors)")
        return True, (
            f"Succeeded to update model weights from {model_path} "
            f"({consumed} checkpoint tensors read)"
        )

    def _check_disk_reload(
        self, loader, model_path: str, ignored_disk_names: frozenset[str]
    ) -> tuple[str, dict[str, tuple[int, ...]] | None, str | None]:
        """Check a safetensors checkpoint's headers before any tensor is loaded.

        Preflight reads headers and checks shard lengths. A shard that will not parse or is
        shorter than its header declares, or a tensor whose shape differs from
        the same name in the checkpoint this model holds, would fail the load
        partway, after the tensors before it were written. Names the two
        checkpoints do not share are left to ``load_weights``, which alone
        knows how it maps them.

        Returns:
            ``(folder, shapes, problem)``: the resolved folder, tensor shapes (None when
            it is not safetensors) and why it must be refused (None if not).
        """
        from tokenspeed.runtime.model_loader.loader import CheckpointFileSelection
        from tokenspeed.runtime.model_loader.weight_utils import (
            safetensors_tensor_shapes,
        )

        fall_back_to_pt = getattr(self.model, "fall_back_to_pt_during_load", False)
        weight_files = (
            self.model.checkpoint_weight_files
            if isinstance(self.model, CheckpointFileSelection)
            else None
        )
        folder, files, use_safetensors = loader._prepare_weights(
            model_path, None, fall_back_to_pt, weight_files
        )
        if not use_safetensors:
            return folder, None, None
        held = self._disk_reload_shapes
        try:
            shapes = safetensors_tensor_shapes(files)
            if isinstance(self.model, BaseCausalLM):
                normalize = self.model.canonical_checkpoint_items
                if normalize is not None:
                    shapes = dict(normalize(shapes.items()))
                    held = dict(normalize(held.items()))
        except ValueError as e:
            return folder, None, str(e)

        # The default loader fills a one-element parameter from any
        # one-element tensor, so those match whatever their shapes.
        mismatched = [
            (name, shape, held[name])
            for name, shape in shapes.items()
            if name in held
            and name not in ignored_disk_names
            and shape != held[name]
            and not (torch.Size(shape).numel() == 1 == torch.Size(held[name]).numel())
        ]
        if mismatched:
            name, shape, expected = mismatched[0]
            more = len(mismatched) - 1
            return (
                folder,
                shapes,
                (
                    f"{model_path}: tensor {name!r} has shape {list(shape)}, but "
                    f"{list(expected)} in the checkpoint the model holds"
                    + (f" ({more} more mismatched)" if more else "")
                ),
            )
        return folder, shapes, None

    def destroy_weights_update_group(self, obj) -> tuple[bool, str]:
        """Tear down the trainer weight-update NCCL group joined in ``init``.

        When a training run ends the trainer drops its end of the group, so the
        worker must release its side too -- free the NCCL communicator and the
        torch ``_world`` bookkeeping ``init_weights_update_group`` registered --
        instead of leaking it until engine shutdown. A fresh run then re-inits a
        clean group. Idempotent: tearing down when no group is live is a success
        so a trainer that always calls destroy (e.g. slime) never errors.
        """
        pg = self._weight_update_pg
        if pg is None:
            return True, "weight update group not initialized"

        import torch.distributed as dist
        from torch.distributed.distributed_c10d import _world

        try:
            dist.destroy_process_group(pg)
            # init() registered this group's rank map via the low-level helper;
            # drop it explicitly in case destroy_process_group left it behind.
            _world.pg_group_ranks.pop(pg, None)
        except Exception as e:  # noqa: BLE001 - surface to the control plane
            logger.exception("destroy_weights_update_group failed")
            return False, str(e)
        self._weight_update_pg = None
        self._weight_update_device = None
        logger.info("weight-update group destroyed")
        return True, "weight update group destroyed"
