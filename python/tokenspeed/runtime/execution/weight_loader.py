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

import hashlib
import json
import secrets
from dataclasses import dataclass
from pathlib import Path

import torch

from tokenspeed.runtime.configs.device_config import DeviceConfig
from tokenspeed.runtime.configs.load_config import LoadConfig, LoadFormat
from tokenspeed.runtime.configs.model_config import ModelConfig
from tokenspeed.runtime.execution.weight_memory import backup_weights
from tokenspeed.runtime.model_loader import get_model_loader
from tokenspeed.runtime.model_loader.loader import (
    CheckpointFileSelection,
    CheckpointShapeProvider,
    DefaultModelLoader,
    DummyModelLoader,
)
from tokenspeed.runtime.model_loader.weight_utils import (
    require_unit_kv_scale_file,
    safetensors_tensor_shapes,
)
from tokenspeed.runtime.utils import (
    get_available_gpu_memory,
    get_colorful_logger,
    set_cuda_arch,
)
from tokenspeed.runtime.utils.hf_transformers_utils import get_tokenizer
from tokenspeed.runtime.utils.server_args import ServerArgs
from tokenspeed.runtime.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

logger = get_colorful_logger(__name__)


@dataclass(frozen=True, kw_only=True)
class LoadedModel:
    """Weights and source metadata from one model initialization."""

    model: torch.nn.Module
    checkpoint_shapes: dict[str, tuple[int, ...]]
    peer_checkpoint_id: str | None


def loaded_peer_checkpoint_id(
    sources: list[str], server_args: ServerArgs, load_format: str
) -> str:
    """Identify the files this load consumed; a dummy load has no shared identity."""
    from tokenspeed.runtime.cache.l3.identity import checkpoint_id

    if not sources:
        return secrets.token_hex(32)
    ids = [
        checkpoint_id(
            path,
            hf_config=None,
            revision="",
            load_format=load_format,
            model_loader_extra_config=server_args.model_loader_extra_config,
            ext_yaml=str(server_args.ext_yaml or ""),
            fresh_fingerprint=True,
        )
        for path in sources
    ]
    return (
        ids[0]
        if len(ids) == 1
        else hashlib.sha256(json.dumps(ids).encode()).hexdigest()
    )


def weights_region(
    memory_saver_adapter: TorchMemorySaverAdapter,
    server_args: ServerArgs,
    *,
    device: str,
    is_draft_worker: bool,
):
    """The memory-saver region a model's weights are allocated in.

    Weights made after loading from other weights (a draft's quantized copy
    of the target's LM head) allocate here as well, so ``weights``
    release/resume covers them like the loaded ones.

    Args:
        memory_saver_adapter: The model runner's memory saver adapter.
        server_args: Server arguments.
        device: Device type ("cuda", "npu", "cpu").
        is_draft_worker: Whether these are draft allocations; frozen drafts
            keep CPU backup even when target weights use discard.
    """
    # Shared target/draft tensors keep their original allocation policy.
    # Frozen draft allocations are backed up even when the target is discarded.
    draft_policy = server_args.model_update_draft_weights
    if device == "npu" and not is_draft_worker and draft_policy is None:
        # An Ascend disk update can replace the target without an SDK.
        # A real draft worker still needs an explicit backup policy.
        draft_policy = "retain"
    return memory_saver_adapter.region(
        tag="weights",
        enable_cpu_backup=backup_weights(
            policy=server_args.weight_memory_policy,
            is_draft=is_draft_worker,
            draft_policy=draft_policy,
        ),
    )


class WeightLoader:
    """Load weights and retain source metadata needed for later disk updates."""

    @staticmethod
    def checkpoint_shapes(
        model_config: ModelConfig, model: torch.nn.Module
    ) -> dict[str, tuple[int, ...]]:
        """Read optional local headers for dummy/config-only startup.

        Dummy/config-only startup does not download weights. If its source
        already contains safetensors, preserve the same reload preflight as a
        normal load, without a second remote checkpoint resolution.
        """
        source = Path(model_config.model_path)
        if not source.is_dir() or not any(source.glob("*.safetensors")):
            return {}
        # Dummy startup can run while its checkpoint is still being written.
        try:
            loader = DefaultModelLoader(LoadConfig(load_format=LoadFormat.SAFETENSORS))
            _, files, _ = loader._prepare_weights(
                str(source),
                revision=model_config.revision,
                fall_back_to_pt=False,
                weight_files=(
                    model.checkpoint_weight_files
                    if isinstance(model, CheckpointFileSelection)
                    else None
                ),
            )
            return safetensors_tensor_shapes(files)
        except (OSError, ValueError, RuntimeError, LookupError, TypeError) as error:
            logger.warning(
                f"Cannot read optional dummy checkpoint metadata from {source}: {error}; "
                "later reloads will validate new shards without a held-source shape comparison"
            )
            return {}

    @staticmethod
    def load_model(
        model_config: ModelConfig,
        server_args: ServerArgs,
        device: str,
        gpu_id: int,
        memory_saver_adapter: TorchMemorySaverAdapter,
        checkpoint_load_group: tuple[int, ...] | None,
        is_draft_worker: bool,
    ) -> torch.nn.Module:
        """Load weights and return the initialized model."""
        return WeightLoader.load_model_with_metadata(
            model_config=model_config,
            server_args=server_args,
            device=device,
            gpu_id=gpu_id,
            memory_saver_adapter=memory_saver_adapter,
            checkpoint_load_group=checkpoint_load_group,
            is_draft_worker=is_draft_worker,
        ).model

    @staticmethod
    def load_model_with_metadata(
        model_config: ModelConfig,
        server_args: ServerArgs,
        device: str,
        gpu_id: int,
        memory_saver_adapter: TorchMemorySaverAdapter,
        checkpoint_load_group: tuple[int, ...] | None,
        is_draft_worker: bool,
    ) -> LoadedModel:
        """Load model from disk.

        Args:
            model_config: Model configuration
            server_args: Server arguments
            device: Device type ("cuda", "npu", "cpu")
            gpu_id: GPU ID
            memory_saver_adapter: Memory saver adapter
            checkpoint_load_group: Global ranks loading this model together,
                used to coordinate checkpoint reads; None means every
                rank. See ``LoadConfig.checkpoint_load_group``.
            is_draft_worker: Whether these are draft allocations; frozen drafts
                keep CPU backup even when target weights use discard.

        Returns:
            The initialized model and its source tensor shapes for disk reloads.
        """
        if (
            server_args.kv_cache_dtype == "fp8_e4m3"
            and server_args.quantization_param_path is not None
        ):
            require_unit_kv_scale_file(server_args.quantization_param_path)

        logger.info(
            "Load weight begin. avail mem="
            f"{get_available_gpu_memory(device, gpu_id):.2f} GB",
        )

        # Reduce thread conflicts during weight loading
        if device != "cpu":
            torch.set_num_threads(1)

        set_cuda_arch()

        # Create load config
        load_config = LoadConfig(
            load_format=server_args.load_format,
            download_dir=server_args.download_dir,
            model_loader_extra_config=server_args.model_loader_extra_config,
            ext_yaml=server_args.ext_yaml,
            weight_loader_prefetch_checkpoints=server_args.weight_loader_prefetch_checkpoints,
            weight_loader_prefetch_num_threads=server_args.weight_loader_prefetch_num_threads,
            checkpoint_load_group=checkpoint_load_group,
        )

        with weights_region(
            memory_saver_adapter,
            server_args,
            device=device,
            is_draft_worker=is_draft_worker,
        ):
            loader = get_model_loader(load_config)
            model = loader.load_model(
                model_config=model_config,
                device_config=DeviceConfig(device),
            )
            initialize_engram = getattr(model, "initialize_engram", None)
            if callable(initialize_engram):
                # Immutable tokenizer/hash tensors belong to the weight lifetime,
                # before cache budgeting or the first warmup/captured forward.
                tokenizer = get_tokenizer(
                    server_args.tokenizer,
                    tokenizer_mode=server_args.tokenizer_mode,
                    trust_remote_code=server_args.trust_remote_code,
                    revision=server_args.revision,
                    architectures=model_config.hf_config.architectures,
                    download_dir=server_args.download_dir,
                    **model_config.tokenizer_kwargs,
                )
                initialize_engram(tokenizer)

        dtype = model_config.dtype

        logger.info(
            f"Load weight end. type={type(model).__name__!s}, dtype={dtype!s}, avail "
            f"mem={get_available_gpu_memory(device, gpu_id):.2f} GB",
        )

        if isinstance(loader, CheckpointShapeProvider):
            shapes = loader.checkpoint_shapes
        elif isinstance(loader, DummyModelLoader):
            shapes = WeightLoader.checkpoint_shapes(model_config, model)
        else:
            # Rank-local state and custom formats need not use checkpoint shapes.
            shapes = {}
        peer_checkpoint_id = None
        if (
            device == "npu"
            and server_args.enable_memory_saver
            and server_args.peer_prefix_port is not None
            and not is_draft_worker
        ):
            peer_checkpoint_id = loaded_peer_checkpoint_id(
                loader.checkpoint_sources, server_args, server_args.load_format
            )
        return LoadedModel(
            model=model,
            checkpoint_shapes=dict(shapes),
            peer_checkpoint_id=peer_checkpoint_id,
        )
