"""Tests for draft-to-target wiring.

Model-to-model wiring (shared embed/head, EAGLE3 capture ids) happens in
``factory.configure_draft_target`` right after both models load, so
shared weights are released before the KV-cache budget is profiled.
Drafter-instance wiring binds execution resources only. Capture is configured
by the loaded model during setup, before cache allocation.
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=5, suite="runtime-1gpu")

import tokenspeed.runtime.execution.factory as factory  # noqa: E402
from tokenspeed.runtime.distributed.mapping import Mapping  # noqa: E402
from tokenspeed.runtime.engine.io_struct import (  # noqa: E402
    UpdateWeightsFromDistributedReqInput,
)
from tokenspeed.runtime.execution.context import ForwardContext  # noqa: E402
from tokenspeed.runtime.execution.device import DeviceHandle  # noqa: E402
from tokenspeed.runtime.execution.drafter import get_drafter_impl  # noqa: E402
from tokenspeed.runtime.execution.drafter.base import BaseDrafter  # noqa: E402
from tokenspeed.runtime.execution.drafter.deepseek_v41_dspark import (  # noqa: E402
    DeepseekV41DSpark,
)
from tokenspeed.runtime.execution.drafter.dflash import DFlash  # noqa: E402
from tokenspeed.runtime.execution.drafter.dspark import DSpark  # noqa: E402
from tokenspeed.runtime.execution.drafter.eagle import Eagle  # noqa: E402
from tokenspeed.runtime.execution.drafter.mtp import Mtp  # noqa: E402
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode  # noqa: E402
from tokenspeed.runtime.execution.model_executor import (  # noqa: E402
    drafter_accept_lengths,
)
from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
from tokenspeed.runtime.models.kimi_k3 import (  # noqa: E402
    KimiK3ForConditionalGeneration,
)
from tokenspeed.runtime.models.kimi_k25 import (  # noqa: E402
    KimiK25ForConditionalGeneration,
)
from tokenspeed.runtime.models.registry import ModelRegistry  # noqa: E402
from tokenspeed.runtime.models.target_capture import (  # noqa: E402
    TargetCaptureConfigurator,
)
from tokenspeed.runtime.utils.server_args import ServerArgs  # noqa: E402


def _server_args(algo: str, capture_ids=None) -> ServerArgs:
    return ServerArgs(
        model="x",
        speculative_algorithm=algo,
        # The field holds the CLI comma-list form; __post_init__ parses it
        # into the id list configure_draft_target reads.
        eagle3_layers_to_capture=(
            ",".join(str(layer_id) for layer_id in capture_ids)
            if capture_ids is not None
            else None
        ),
    )


def _draft_runner(model) -> SimpleNamespace:
    """A draft model runner whose model reads no request-token history."""
    return SimpleNamespace(
        model=model,
        model_config=SimpleNamespace(requires_request_token_history=False),
    )


def _mapping(*, has_pp: bool = False, is_last_pp_rank: bool = True) -> Mapping:
    """The pipeline facts resource binding reads off the target runner."""
    if not has_pp:
        return Mapping(rank=0, world_size=1)
    return Mapping(rank=1 if is_last_pp_rank else 0, world_size=2, pp_size=2)


def _target_runner(model, mapping=None) -> SimpleNamespace:
    return SimpleNamespace(
        model=model, mapping=_mapping() if mapping is None else mapping
    )


def _head_layout(**overrides) -> SimpleNamespace:
    """The LM-head layout the factory compares between a target and the draft
    sharing its head (``_check_shared_head_layout``): the logits processor's
    group, width and attention-DP flag. Default: one replicated head."""
    layout = dict(tp_group=None, tp_size=1, attn_tp_size=1, dp_lm_head_tp=False)
    layout.update(overrides)
    return SimpleNamespace(**layout)


def _unquantized_head() -> SimpleNamespace:
    return SimpleNamespace(quant_method=None)


def test_get_drafter_impl_routing():
    from tokenspeed.runtime.models.deepseek_v41_dspark import (
        DeepseekV41ForCausalLMDSpark,
    )
    from tokenspeed.runtime.models.inkling_nextn import (
        InklingForConditionalGenerationNextN,
    )

    assert get_drafter_impl("EAGLE3", mock.MagicMock()) is Eagle
    assert get_drafter_impl("MTP", mock.MagicMock()) is Eagle
    assert (
        get_drafter_impl(
            "MTP", mock.MagicMock(spec=InklingForConditionalGenerationNextN)
        )
        is Mtp
    )
    assert get_drafter_impl("DFLASH", mock.MagicMock()) is DFlash
    assert get_drafter_impl("DSPARK", mock.MagicMock()) is DSpark
    assert (
        get_drafter_impl("DSPARK", mock.MagicMock(spec=DeepseekV41ForCausalLMDSpark))
        is DeepseekV41DSpark
    )


class _HeadTarget:
    """A target model that shares its embed/head but captures no aux hidden states."""

    def __init__(self):
        self.lm_head = _unquantized_head()
        self.logits_processor = _head_layout()

    def get_embed_and_head(self):
        return "EMBED", "HEAD"


class _Eagle3Target(_HeadTarget):
    """A target model recording the EAGLE3 capture ids it is handed."""

    captured = None

    def set_eagle3_layers_to_capture(self, layer_ids):
        self.captured = layer_ids


def test_wire_eagle3_shares_embed_head_and_installs_capture_ids():
    target_model = _Eagle3Target()
    draft_model = _WeightSharingDraft()
    draft = _draft_runner(draft_model)
    draft.model_config.hf_config = {
        "eagle_config": {"eagle_aux_hidden_state_layer_ids": [1, 2, 3]}
    }

    factory.configure_draft_target(
        _server_args("EAGLE3"), _target_runner(target_model), draft
    )

    assert draft_model.shared == ("EMBED", "HEAD")
    assert target_model.captured == [1, 2, 3]


def test_wire_eagle3_refuses_a_target_that_cannot_capture():
    draft = _draft_runner(_WeightSharingDraft())
    draft.model_config.hf_config = {
        "eagle_config": {"eagle_aux_hidden_state_layer_ids": [1, 2, 3]}
    }

    with pytest.raises(AttributeError, match="set_eagle3_layers_to_capture"):
        factory.configure_draft_target(
            _server_args("EAGLE3"), _target_runner(_HeadTarget()), draft
        )


class _ModuleSharingDraft:
    """A draft taking the target's complete lm_head module (Qwen3.5 NextN).

    Like the in-tree pipeline-capable drafts it keeps its checkpoint embedding
    when the target shares none and reports what it drafts with.
    """

    def __init__(self):
        self.shared = None
        self.legacy = None
        self.embedding = "CHECKPOINT_EMBED"
        self.logits_processor = _head_layout()

    def set_embed_and_head_module(self, embed, lm_head):
        self.shared = (embed, lm_head)
        if embed is not None:
            self.embedding = embed

    def set_embed_and_head(self, embed, head):
        self.legacy = (embed, head)

    def get_embed_and_head(self):
        return self.embedding, "DRAFT_HEAD"


class _WeightSharingDraft:
    """A draft aliasing the target's weights (the K3 / V4 NextN contract)."""

    def __init__(self):
        self.shared = None
        self.embedding = "CHECKPOINT_EMBED"
        self.logits_processor = _head_layout()

    def set_embed_and_head(self, embed, head):
        self.shared = (embed, head)
        if embed is not None:
            self.embedding = embed

    def get_embed_and_head(self):
        return self.embedding, "DRAFT_HEAD"


class _EmbedDroppingDraft:
    """A generic draft that aliases whatever it is handed, None included."""

    def __init__(self):
        self.embedding = "CHECKPOINT_EMBED"
        self.logits_processor = _head_layout()

    def set_embed_and_head(self, embed, head):
        self.embedding = embed

    def get_embed_and_head(self):
        return self.embedding, "DRAFT_HEAD"


class _HeadAliasingDraft(_WeightSharingDraft):
    """A draft that drafts with the head weight it aliased."""

    def get_embed_and_head(self):
        return self.embedding, self.shared[1]


class _Fp8HeadMethod:
    """A quantized LM head's method; wiring never runs it."""

    def apply(self, layer, x, bias=None):
        raise AssertionError("not called while wiring")


def test_wire_mtp_shares_complete_lm_head_for_opted_in_draft():
    lm_head = object()
    target = _target_runner(
        SimpleNamespace(
            lm_head=lm_head,
            get_embed_and_head=lambda: ("EMBED", "HEAD_WEIGHT"),
            logits_processor=_head_layout(),
        )
    )
    draft_model = _ModuleSharingDraft()
    draft = _draft_runner(draft_model)

    with mock.patch.object(factory, "get_drafter_impl", return_value=Mtp):
        factory.configure_draft_target(_server_args("MTP"), target, draft)

    assert draft_model.shared == ("EMBED", lm_head)
    assert draft_model.legacy is None


def test_wire_mtp_module_sharing_requires_target_lm_head():
    target = _target_runner(
        SimpleNamespace(
            get_embed_and_head=lambda: ("EMBED", "HEAD_WEIGHT"),
            logits_processor=_head_layout(),
        )
    )
    draft = _draft_runner(_ModuleSharingDraft())

    with (
        mock.patch.object(factory, "get_drafter_impl", return_value=Mtp),
        pytest.raises(ValueError, match="complete lm_head module"),
    ):
        factory.configure_draft_target(_server_args("MTP"), target, draft)


def test_wire_refuses_a_draft_aliasing_a_quantized_target_head_weight():
    head = SimpleNamespace(weight="FP8_WEIGHT", quant_method=_Fp8HeadMethod())
    target = _target_runner(
        SimpleNamespace(
            lm_head=head,
            get_embed_and_head=lambda: ("EMBED", head.weight),
            logits_processor=_head_layout(),
        )
    )

    with (
        mock.patch.object(factory, "get_drafter_impl", return_value=Eagle),
        pytest.raises(ValueError, match="_Fp8HeadMethod.*complete module"),
    ):
        factory.configure_draft_target(
            _server_args("MTP"), target, _draft_runner(_HeadAliasingDraft())
        )
    # A draft drafting with its own head (an EAGLE3 draft) is not refused.
    with mock.patch.object(factory, "get_drafter_impl", return_value=Eagle):
        factory.configure_draft_target(
            _server_args("MTP"), target, _draft_runner(_WeightSharingDraft())
        )
    module_draft = _ModuleSharingDraft()
    with mock.patch.object(factory, "get_drafter_impl", return_value=Mtp):
        factory.configure_draft_target(
            _server_args("MTP"), target, _draft_runner(module_draft)
        )
    assert module_draft.shared == ("EMBED", head)


def test_wire_off_pipeline_requires_both_target_weights():
    draft = _draft_runner(_WeightSharingDraft())
    for embed, head, message in (
        (None, "HEAD", "embedding weight"),
        ("EMBED", None, "lm_head weight"),
    ):
        target = _target_runner(
            SimpleNamespace(
                get_embed_and_head=lambda e=embed, h=head: (e, h),
                logits_processor=_head_layout(),
            )
        )
        with (
            mock.patch.object(factory, "get_drafter_impl", return_value=Eagle),
            pytest.raises(ValueError, match=message),
        ):
            factory.configure_draft_target(_server_args("MTP"), target, draft)


def test_wire_rejects_a_draft_head_in_another_layout():
    # The target vocab-shards its head over the LM-head TP group under
    # attention DP (--lm-head-tp-size); a draft that built a replicated head
    # would take the shard as the whole vocab, so the factory refuses the
    # share before anything is bound.
    target = _target_runner(
        SimpleNamespace(
            get_embed_and_head=mock.Mock(side_effect=AssertionError("bound")),
            logits_processor=_head_layout(
                tp_group=(0, 1), tp_size=2, attn_tp_size=1, dp_lm_head_tp=True
            ),
        )
    )
    with (
        mock.patch.object(factory, "get_drafter_impl", return_value=Eagle),
        pytest.raises(ValueError, match="--lm-head-tp-size"),
    ):
        factory.configure_draft_target(
            _server_args("MTP"), target, _draft_runner(_WeightSharingDraft())
        )


@pytest.mark.parametrize("drafter_cls", [Eagle, Mtp])
def test_wire_skips_embed_head_sharing_before_the_last_pipeline_stage(drafter_cls):
    # Stages before the last run no drafter (a draft built there only
    # produces context), and the target holds neither side there (embedding
    # on the first stage, head on the last). Nothing is read or bound.
    target_model = SimpleNamespace(
        get_embed_and_head=mock.Mock(side_effect=AssertionError("read a shell"))
    )
    target = _target_runner(target_model, _mapping(has_pp=True, is_last_pp_rank=False))
    for draft_model in (_WeightSharingDraft(), _ModuleSharingDraft()):
        with mock.patch.object(factory, "get_drafter_impl", return_value=drafter_cls):
            factory.configure_draft_target(
                _server_args("MTP"), target, _draft_runner(draft_model)
            )
        assert draft_model.shared is None
    target_model.get_embed_and_head.assert_not_called()


def _last_stage_target(lm_head):
    """The last stage reports the target head but no embedding."""
    return _target_runner(
        SimpleNamespace(
            lm_head=lm_head,
            get_embed_and_head=lambda: (None, "HEAD_WEIGHT"),
            logits_processor=_head_layout(),
        ),
        _mapping(has_pp=True, is_last_pp_rank=True),
    )


def test_wire_last_pipeline_stage_shares_the_head_and_keeps_the_draft_embedding():
    # The last stage owns the target head but not its embedding: the draft is
    # handed embed=None, binds the head, and must still draft with the
    # embedding its checkpoint ships.
    lm_head = _unquantized_head()
    weight_draft, module_draft = _WeightSharingDraft(), _ModuleSharingDraft()
    with mock.patch.object(factory, "get_drafter_impl", return_value=Eagle):
        factory.configure_draft_target(
            _server_args("MTP"),
            _last_stage_target(lm_head),
            _draft_runner(weight_draft),
        )
    with mock.patch.object(factory, "get_drafter_impl", return_value=Mtp):
        factory.configure_draft_target(
            _server_args("MTP"),
            _last_stage_target(lm_head),
            _draft_runner(module_draft),
        )
    assert weight_draft.shared == (None, "HEAD_WEIGHT")
    assert weight_draft.get_embed_and_head()[0] == "CHECKPOINT_EMBED"
    assert module_draft.shared == (None, lm_head)
    assert module_draft.get_embed_and_head()[0] == "CHECKPOINT_EMBED"
    assert module_draft.legacy is None


def test_wire_last_pipeline_stage_rejects_a_draft_that_dropped_its_embedding():
    # A draft that aliases None into its embedding would fail at its first
    # forward; the factory names it at construction instead.
    with (
        mock.patch.object(factory, "get_drafter_impl", return_value=Eagle),
        pytest.raises(ValueError, match="_EmbedDroppingDraft has no embedding"),
    ):
        factory.configure_draft_target(
            _server_args("MTP"),
            _last_stage_target(_unquantized_head()),
            _draft_runner(_EmbedDroppingDraft()),
        )


def test_wire_last_pipeline_stage_rejects_a_draft_that_reports_no_embedding():
    # Without get_embed_and_head nothing proves the draft kept one.
    with (
        mock.patch.object(factory, "get_drafter_impl", return_value=Eagle),
        pytest.raises(ValueError, match="report it from get_embed_and_head"),
    ):
        factory.configure_draft_target(
            _server_args("MTP"),
            _last_stage_target(_unquantized_head()),
            _draft_runner(
                SimpleNamespace(
                    set_embed_and_head=lambda e, h: None,
                    logits_processor=_head_layout(),
                )
            ),
        )


STAGE_GROUP = (4, 5, 6, 7)


class _RecordingRunner:
    """Stands in for ModelRunner: records what the factory asked to build."""

    built: list[tuple[str, tuple[int, ...] | None, bool]] = []

    def __init__(
        self,
        *,
        model_config,
        gpu_id,
        server_args,
        global_rank,
        checkpoint_load_group,
        is_draft_worker=False,
    ):
        del gpu_id, server_args, global_rank
        self.model = model_config
        _RecordingRunner.built.append(
            (model_config, checkpoint_load_group, is_draft_worker)
        )


@pytest.mark.parametrize(
    "spec_algo,has_pp,is_last_pp_rank,builds_draft",
    [
        ("MTP", False, True, True),
        ("MTP", True, True, True),
        # An MTP draft reads only the last stage's hidden states: the stages
        # before it build nothing -- no weights, no memory, no wiring.
        ("MTP", True, False, False),
        # A DSPARK draft produces its context on every stage.
        ("DSPARK", True, False, True),
        ("DSPARK", True, True, True),
    ],
)
def test_create_model_runner_builds_the_draft_where_it_is_used(
    spec_algo, has_pp, is_last_pp_rank, builds_draft
):
    _RecordingRunner.built = []
    configured = []
    mapping = SimpleNamespace(
        has_pp=has_pp,
        is_last_pp_rank=is_last_pp_rank,
        attn=SimpleNamespace(world_group=STAGE_GROUP),
    )
    server_args = SimpleNamespace(speculative_algorithm=spec_algo, mapping=mapping)
    with (
        mock.patch.object(factory, "ModelRunner", _RecordingRunner),
        mock.patch.object(
            factory, "configure_draft_target", lambda *args: configured.append(args)
        ),
    ):
        target, draft = factory.create_model_runner(
            server_args, "target", "draft", gpu_id=0, global_rank=5
        )

    # The target reads the whole checkpoint on every stage: world-wide loads.
    assert _RecordingRunner.built[0] == ("target", None, False)
    assert target.model == "target"
    if not builds_draft:
        assert draft is None
        assert _RecordingRunner.built == [("target", None, False)]
        assert configured == []
        return
    # A pipeline draft loads within its stage: other stages may build none.
    assert _RecordingRunner.built[1] == (
        "draft",
        STAGE_GROUP if has_pp else None,
        True,
    )
    assert draft.model == "draft"
    assert configured == [(server_args, target, draft)]


def test_pipeline_stage_builds_draft_follows_the_drafter_kind():
    before_last = SimpleNamespace(has_pp=True, is_last_pp_rank=False)
    last = SimpleNamespace(has_pp=True, is_last_pp_rank=True)
    single = SimpleNamespace(has_pp=False, is_last_pp_rank=True)
    for spec_algo in ("MTP", "EAGLE3", "DSPARK", "DFLASH", None):
        assert factory.pipeline_stage_builds_draft(spec_algo, last)
        assert factory.pipeline_stage_builds_draft(spec_algo, single)
    # Block drafters produce context from every stage's taps; nothing else
    # has work before the last stage.
    assert factory.pipeline_stage_builds_draft("DSPARK", before_last)
    assert factory.pipeline_stage_builds_draft("DFLASH", before_last)
    assert not factory.pipeline_stage_builds_draft("MTP", before_last)
    assert not factory.pipeline_stage_builds_draft("EAGLE3", before_last)


def test_wire_eagle3_explicit_capture_ids_override_checkpoint():
    target_model = _Eagle3Target()
    draft = _draft_runner(_WeightSharingDraft())
    draft.model_config.hf_config = {
        "eagle_config": {"eagle_aux_hidden_state_layer_ids": [1, 2, 3]}
    }

    factory.configure_draft_target(
        _server_args("EAGLE3", capture_ids=[7, 8]), _target_runner(target_model), draft
    )

    assert target_model.captured == [7, 8]


class _ContextDraft:
    """A draft implementing the DSparkContextModel protocol on one stage."""

    projection_width = 8

    def __init__(self, is_last_pp_rank: bool):
        self.mapping = SimpleNamespace(
            is_first_pp_rank=not is_last_pp_rank, is_last_pp_rank=is_last_pp_rank
        )

    def project_target_tap(self, capture_idx, hidden):
        raise AssertionError("unused")

    def finalize_target_projection(self, projected):
        raise AssertionError("unused")

    def write_context_kv(
        self, ctx_hidden, positions, cache_locs, token_to_kv_pool, *, attn_backend
    ):
        raise AssertionError("unused")


@pytest.mark.parametrize("is_last_pp_rank", [False, True])
def test_pipeline_dspark_draft_gets_a_context_producer_on_every_stage(is_last_pp_rank):
    from tokenspeed.runtime.execution.dspark_context import DSparkContextProducer
    from tokenspeed.runtime.execution.model_executor import (
        select_dspark_context_producer,
    )

    draft_pool = object() if is_last_pp_rank else None
    draft_backend = object() if is_last_pp_rank else None
    producer = select_dspark_context_producer(
        spec_algo="DSPARK",
        pp_size=4,
        draft_model=_ContextDraft(is_last_pp_rank),
        draft_token_to_kv_pool=draft_pool,
        draft_attn_backend=draft_backend,
    )
    assert isinstance(producer, DSparkContextProducer)
    assert producer.token_to_kv_pool is draft_pool
    assert producer.attn_backend is draft_backend
    # The cache is written through the backend's placement; one without the
    # other is a wiring error, not a replicated write.
    with pytest.raises(ValueError, match="go together"):
        DSparkContextProducer(
            _ContextDraft(is_last_pp_rank),
            draft_pool,
            attn_backend=None if is_last_pp_rank else object(),
        )


@pytest.mark.parametrize(
    "draft_model,draft_pool",
    [
        # A stage before the last builds no MTP draft at all.
        (None, None),
        # The last stage drafts from captured hidden states without a producer.
        (torch.nn.Module(), object()),
    ],
)
def test_pipeline_mtp_draft_produces_no_context(draft_model, draft_pool):
    from tokenspeed.runtime.execution.model_executor import (
        select_dspark_context_producer,
    )

    assert (
        select_dspark_context_producer(
            spec_algo="MTP",
            pp_size=2,
            draft_model=draft_model,
            draft_token_to_kv_pool=draft_pool,
            draft_attn_backend=None,
        )
        is None
    )


def test_pipeline_eagle3_is_refused_by_the_executor():
    # EAGLE3's aux taps live on several stages; the executor refuses it even
    # when the ServerArgs gate is bypassed.
    from tokenspeed.runtime.execution.model_executor import (
        select_dspark_context_producer,
    )

    with pytest.raises(ValueError, match="EAGLE3 cannot run on a pipeline"):
        select_dspark_context_producer(
            spec_algo="EAGLE3",
            pp_size=2,
            draft_model=torch.nn.Module(),
            draft_token_to_kv_pool=object(),
            draft_attn_backend=None,
        )


def test_pipeline_block_drafter_without_context_production_is_rejected():
    from tokenspeed.runtime.execution.model_executor import (
        select_dspark_context_producer,
    )

    with pytest.raises(TypeError, match="cannot produce DSpark context"):
        select_dspark_context_producer(
            spec_algo="DSPARK",
            pp_size=2,
            draft_model=torch.nn.Module(),
            draft_token_to_kv_pool=None,
            draft_attn_backend=None,
        )


def test_single_stage_never_builds_a_context_producer():
    from tokenspeed.runtime.execution.model_executor import (
        select_dspark_context_producer,
    )

    assert (
        select_dspark_context_producer(
            spec_algo="DSPARK",
            pp_size=1,
            draft_model=_ContextDraft(is_last_pp_rank=True),
            draft_token_to_kv_pool=object(),
            draft_attn_backend=object(),
        )
        is None
    )
    assert (
        select_dspark_context_producer(
            spec_algo=None,
            pp_size=2,
            draft_model=None,
            draft_token_to_kv_pool=None,
            draft_attn_backend=None,
        )
        is None
    )


@pytest.mark.parametrize(
    "has_pp,is_last_pp_rank,producer,drafter,expected",
    [
        # Stages before the last own no draft fields: nothing to finalize.
        (True, False, None, None, True),
        # The last stage answers for the draft-field writer, like a non-PP engine.
        # Mtp enqueues every depth's KV write inside run(), so it finalizes
        # layerwise like Eagle; the vanilla base drafter does not.
        (True, True, None, Eagle, True),
        (True, True, None, Mtp, True),
        (False, True, None, Eagle, True),
        (False, True, None, Mtp, True),
        (False, True, None, BaseDrafter, False),
        # A configured context producer owns the draft writes.
        (True, True, "producer", DSpark, True),
        # No speculation: unused, and nothing claims support.
        (False, True, None, None, False),
    ],
)
def test_pd_layerwise_finalization_is_decided_per_pipeline_stage(
    has_pp, is_last_pp_rank, producer, drafter, expected
):
    from tokenspeed.runtime.execution.device import (
        _supports_pd_layerwise_finalization,
    )
    from tokenspeed.runtime.execution.dspark_context import DSparkContextProducer
    from tokenspeed.runtime.execution.model_executor import ModelExecutor

    # The real executor property: one predicate names the draft-field writer
    # for the startup flag and for register_draft_final_step_counter alike.
    executor = ModelExecutor.__new__(ModelExecutor)
    executor.dspark_context_producer = (
        DSparkContextProducer.__new__(DSparkContextProducer)
        if producer is not None
        else None
    )
    executor.drafter = drafter.__new__(drafter) if drafter is not None else None
    mapping = SimpleNamespace(has_pp=has_pp, is_last_pp_rank=is_last_pp_rank)
    assert _supports_pd_layerwise_finalization(executor, mapping) is expected
    if has_pp and not is_last_pp_rank:
        return
    # The owning stage's register_draft_final_step_counter agrees with the flag.
    executor.draft_attn_backend = object()
    executor.attn_backend = object()
    executor._draft_final_step_counter = None
    if expected:
        executor.register_draft_final_step_counter("counter")
        assert executor._draft_final_step_counter == "counter"
    else:
        with pytest.raises(RuntimeError, match="cannot finalize layerwise"):
            executor.register_draft_final_step_counter("counter")


def test_draft_field_writer_prefers_the_context_producer():
    from tokenspeed.runtime.execution.dspark_context import DSparkContextProducer
    from tokenspeed.runtime.execution.model_executor import ModelExecutor

    executor = ModelExecutor.__new__(ModelExecutor)
    executor.dspark_context_producer = None
    executor.drafter = None
    assert executor.draft_field_writer is None
    executor.drafter = Eagle.__new__(Eagle)
    assert executor.draft_field_writer is executor.drafter
    executor.dspark_context_producer = DSparkContextProducer.__new__(
        DSparkContextProducer
    )
    assert executor.draft_field_writer is executor.dspark_context_producer


def test_pd_layerwise_finalization_with_embedded_draft_cache_fields(monkeypatch):
    from tokenspeed.runtime.execution.device import (
        _arm_layerwise_streaming,
        _supports_pd_layerwise_finalization,
    )
    from tokenspeed.runtime.execution.drafter.deepseek_v41_dspark import (
        DeepseekV41DSpark,
    )
    from tokenspeed.runtime.execution.model_executor import ModelExecutor
    from tokenspeed.runtime.layers.attention.backends.base import AttentionBackend
    from tokenspeed.runtime.layers.attention.backends.specific.deepseek_v41 import (
        DeepseekV41AttentionBackend,
    )
    from tokenspeed.runtime.pd import utils as pd_utils

    executor = ModelExecutor.__new__(ModelExecutor)
    executor.dspark_context_producer = None
    executor.draft_attn_backend = None
    executor._draft_final_step_counter = None

    backend = DeepseekV41AttentionBackend.__new__(DeepseekV41AttentionBackend)
    backend.step_counter = None
    backend.defer_final_pd_cache_step = False
    executor.attn_backend = backend

    executor.drafter = DeepseekV41DSpark.__new__(DeepseekV41DSpark)
    mapping = SimpleNamespace(has_pp=False, is_last_pp_rank=True)
    assert _supports_pd_layerwise_finalization(executor, mapping) is True

    counter = SimpleNamespace(record_cache=lambda: None)
    registered = []
    monkeypatch.setattr(pd_utils, "StepCounter", lambda device, gpu_id: counter)
    executor.device = "cpu"
    server_args = SimpleNamespace(
        disaggregation_layerwise_interval=1,
        mapping=mapping,
    )
    kv_transfer = SimpleNamespace(
        mode="prefill",
        register_layerwise_step_counter=lambda sc, interval: registered.append(
            (sc, interval)
        ),
    )

    _arm_layerwise_streaming(server_args, executor, kv_transfer, gpu_id=0)
    assert backend.step_counter is counter
    assert backend.defer_final_pd_cache_step is True
    assert executor._draft_final_step_counter is counter
    assert registered == [(counter, 1)]

    # Without a drafter, the last target layer must NOT defer its step.
    backend.defer_final_pd_cache_step = False
    backend.step_counter = None
    executor._draft_final_step_counter = None
    executor.drafter = None
    registered.clear()
    _arm_layerwise_streaming(server_args, executor, kv_transfer, gpu_id=0)
    assert backend.defer_final_pd_cache_step is False
    assert executor._draft_final_step_counter is None
    assert registered == [(counter, 1)]

    # Separate-draft target backends without a draft backend still fail loudly.
    plain_backend = AttentionBackend.__new__(AttentionBackend)
    executor.attn_backend = plain_backend
    executor.drafter = DeepseekV41DSpark.__new__(DeepseekV41DSpark)
    with pytest.raises(RuntimeError, match="requires a draft backend"):
        executor.register_draft_final_step_counter(counter)


def test_wire_dflash_keeps_own_embed_head():
    # A DFlash draft ships its own embed/head: setup configures capture only,
    # so the factory must never read the target's weights for it.
    target = SimpleNamespace(
        get_embed_and_head=mock.Mock(side_effect=AssertionError("read the head")),
    )
    target_config = object()
    draft = _BlockDraft(SimpleNamespace(dflash_config={"target_layer_ids": [2, 7]}))

    factory.configure_draft_target(
        _server_args("DFLASH"),
        SimpleNamespace(
            model=target, model_config=SimpleNamespace(hf_text_config=target_config)
        ),
        _draft_runner(draft),
    )

    assert draft.calls == [(target, target_config)]
    target.get_embed_and_head.assert_not_called()


def test_multi_depth_mtp_refuses_draft_trees():
    with pytest.raises(NotImplementedError, match="cannot draft trees"):
        Mtp.bind_tree(Mtp.__new__(Mtp), object())


def test_eagle_tree_drafting_ranks_full_vocab_logits():
    """A fused distributed argmax would leave each TP rank only its vocab shard."""
    from tokenspeed.runtime.execution.tree_spec import TreeSpecConfig

    drafter = mock.MagicMock(spec=Eagle)
    drafter.draft_reads_token_history = False
    drafter.dp_size = 1
    drafter.device = torch.device("cpu")
    drafter.hot_token_ids = None
    drafter.input_buffers = SimpleNamespace(max_bs=2)
    drafter.token_to_kv_pool = SimpleNamespace(
        layer_num=1, head_num=1, head_dim=8, dtype=torch.bfloat16
    )
    processor = SimpleNamespace(do_argmax=True, config=SimpleNamespace(vocab_size=50))
    drafter.draft_model_runner = SimpleNamespace(
        model=SimpleNamespace(logits_processor=processor)
    )
    drafter.attn_backend = mock.MagicMock()
    tree_spec = SimpleNamespace(config=TreeSpecConfig(topk=2, num_steps=3, num_nodes=6))

    Eagle.bind_tree(drafter, tree_spec)

    assert processor.do_argmax is False
    full = SimpleNamespace(next_token_logits=torch.randn(2, 50, device="cuda"))
    scores, tokens = Eagle._score_candidates(drafter, full)
    assert scores.shape == tokens.shape == (2, 2)
    shard = SimpleNamespace(next_token_logits=torch.zeros(2, 25))
    with pytest.raises(RuntimeError, match="ranks all 50 draft tokens"):
        Eagle._score_candidates(drafter, shard)


@pytest.mark.parametrize("drafter_class", [DFlash, DSpark])
def test_block_drafter_wire_target_only_binds_resources(drafter_class):
    drafter = drafter_class.__new__(drafter_class)
    # A one-rank layout: the draft's first layer reduces nothing, so the
    # drafter's embedding lookup is left as bound.
    drafter.model = SimpleNamespace(mapping=_mapping())
    embedding, head = object(), object()
    # wire_target asks the processor whether the target's head is vocab-sharded
    # over attention-DP ranks (DFlash replicates it for drafting only then);
    # _head_layout's default is the ordinary head, which is left alone.
    processor = _head_layout()
    target = SimpleNamespace(
        get_input_embeddings=lambda: embedding,
        lm_head=head,
        logits_processor=processor,
        set_dflash_layers_to_capture=mock.Mock(
            side_effect=AssertionError("capture changed during binding")
        ),
        set_dflash_aux_hidden_stream=mock.Mock(
            side_effect=AssertionError("stream changed during binding")
        ),
    )
    drafter.wire_target(target)
    assert drafter.embed_tokens is embedding
    assert drafter.lm_head is head
    assert drafter.logits_processor is processor
    target.set_dflash_layers_to_capture.assert_not_called()
    target.set_dflash_aux_hidden_stream.assert_not_called()


def test_block_drafter_binds_local_embedding_on_last_pipeline_stage():
    drafter = DSpark.__new__(DSpark)
    embedding = object()
    drafter.model = SimpleNamespace(embed_tokens=embedding, mapping=_mapping())
    target = SimpleNamespace(
        get_input_embeddings=lambda: None,
        lm_head=object(),
        logits_processor=_head_layout(),
    )
    drafter.wire_target(target)
    assert drafter.embed_tokens is embedding


def test_deepseek_dspark_wire_target_only_binds_resources():
    drafter = DeepseekV41DSpark.__new__(DeepseekV41DSpark)
    drafter.dp_local_graph = False
    draft_head = object()
    drafter.draft_model = SimpleNamespace(lm_head=draft_head)
    target = SimpleNamespace(
        logits_processor=SimpleNamespace(tp_group=(0, 1)),
        set_dspark_layers_to_capture=mock.Mock(
            side_effect=AssertionError("capture changed during binding")
        ),
    )
    drafter.wire_target(target)
    assert drafter.lm_head is draft_head
    assert drafter.tp_group == (0, 1)
    target.set_dspark_layers_to_capture.assert_not_called()


class _WeightUpdatingRunner:
    """Stands in for ModelRunner: only the distributed update path succeeds."""

    def __init__(self) -> None:
        # Without peer expert weights, DeviceHandle admits distributed updates.
        self.model = torch.nn.Module()

    def init_weights_update_group(self, req):
        raise AssertionError("not the request under test")

    def update_weights_from_distributed(self, req):
        return True, "updated"

    def update_weights_from_disk(self, req):
        raise AssertionError("not the request under test")

    def update_weights_from_mooncake(self, version, models):
        raise AssertionError("not the request under test")

    def destroy_weights_update_group(self, req):
        raise AssertionError("not the request under test")


def test_device_weight_update_notifies_drafter_before_returning():
    refreshed = []
    # ModelExecutor genuinely needs GPUs; the doubles carry just what
    # DeviceHandle reads off it.
    executor = SimpleNamespace(
        model_runner=_WeightUpdatingRunner(),
        draft_model_runner=SimpleNamespace(model=torch.nn.Module()),
        drafter=SimpleNamespace(
            on_target_weights_updated=lambda: refreshed.append("refreshed")
        ),
        device="cpu",
        complete_pending_drafting=lambda: None,
    )
    handle = DeviceHandle(executor)
    request = UpdateWeightsFromDistributedReqInput(
        names=[],
        dtype_names=[],
        shapes=[],
        group_name="weight_update_group",
        flush_cache=True,
        weight_version=None,
    )

    assert handle.update_weights(request) == (True, "updated")
    assert refreshed == ["refreshed"]


# --------------------------------------------------------------------------
# prepare_target_forward: what a drafter attaches to the target's context
# --------------------------------------------------------------------------


def _draft_locations() -> SimpleNamespace:
    """Return the draft router; the context KV lands in its own pages."""

    def resolve(out, starts, width):
        # Pages offset by 100: each slot names its position.
        rows = 100 + starts[:, None] + torch.arange(width)
        out[: rows.numel()] = rows.reshape(-1)
        return out

    return SimpleNamespace(
        group_ids=("full_attention",), draft_write_locations_uniform=resolve
    )


def _target_ctx(num_extends: int, num_tokens: int) -> ForwardContext:
    return ForwardContext(
        attn_backend=SimpleNamespace(
            group_ids=("full_attention",),
            decode_window_locations=lambda: torch.arange(100, 100 + 2 * num_tokens),
        ),
        token_to_kv_pool=None,
        bs=2,
        num_extends=num_extends,
        output_layout=ForwardOutputLayout(num_extends, num_extends, 2 - num_extends, 1),
        input_num_tokens=num_tokens,
        forward_mode=ForwardMode.DECODE,
    )


class _TapTarget:
    def __init__(self, stores_taps: bool):
        self._stores_taps = stores_taps

    def stores_capture_taps(self, ctx: ForwardContext) -> bool:
        return self._stores_taps


def _sink_dflash(
    enabled: bool, hidden: int = 3, taps: int = 2, stores_taps: bool = False
) -> DFlash:
    """A DFlash with only the capture-sink state set up."""
    drafter = DFlash.__new__(DFlash)
    drafter.draft_sampler = None
    drafter.target_model = _TapTarget(stores_taps)
    drafter.hidden_size = hidden
    drafter._tap_count = taps
    drafter._tap_rows = (
        torch.full((16, taps * hidden), 7.0, dtype=torch.bfloat16) if enabled else None
    )
    drafter._context_written = True  # stale from a previous round
    drafter._sink_tokens = 0
    drafter.input_buffers = SimpleNamespace(positions_buf=torch.arange(16))
    drafter.attn_backend = _draft_locations()
    drafter.spec_num_tokens = 2
    drafter.context_starts_buf = torch.zeros(2, dtype=torch.int64)
    drafter.context_locs_buf = torch.zeros(4, dtype=torch.int64)
    return drafter


def test_base_prepare_target_forward_attaches_nothing():
    ctx = _target_ctx(num_extends=0, num_tokens=4)
    BaseDrafter.prepare_target_forward(mock.MagicMock(spec=BaseDrafter), ctx)
    assert ctx.target_capture_sink is None


def test_dflash_arms_the_capture_sink_on_the_forward_context():
    drafter = _sink_dflash(enabled=True)
    ctx = _target_ctx(num_extends=0, num_tokens=4)

    drafter.prepare_target_forward(ctx)

    assert ctx.target_capture_sink is drafter
    assert drafter._context_written is False


def test_dflash_leaves_the_taps_to_a_target_that_stores_them():
    drafter = _sink_dflash(enabled=True, stores_taps=True)
    ctx = _target_ctx(num_extends=0, num_tokens=4)

    drafter.prepare_target_forward(ctx)

    assert ctx.target_capture_sink is None
    assert drafter._context_written is False


def test_every_dflash_target_answers_whether_it_stores_the_taps():
    # A block drafter asks each round, so a target it can attach to must answer.
    missing = sorted(
        name
        for name in ModelRegistry.models
        for cls, _ in (ModelRegistry.resolve_model_cls([name]),)
        if hasattr(cls, "set_dflash_layers_to_capture")
        and not hasattr(cls, "stores_capture_taps")
    )
    assert missing == []


@pytest.mark.parametrize(
    "wrapper", [KimiK3ForConditionalGeneration, KimiK25ForConditionalGeneration]
)
@pytest.mark.parametrize("stores_taps", [False, True])
def test_a_multimodal_wrapper_answers_for_its_language_model(wrapper, stores_taps):
    target = wrapper.__new__(wrapper)
    torch.nn.Module.__init__(target)
    target.language_model = _TapTarget(stores_taps)
    drafter = _sink_dflash(enabled=True)
    drafter.target_model = target
    ctx = _target_ctx(num_extends=0, num_tokens=4)

    drafter.prepare_target_forward(ctx)

    assert target.stores_capture_taps(ctx) is stores_taps
    assert (ctx.target_capture_sink is None) is stores_taps


@pytest.mark.parametrize(
    "wrapper", [KimiK3ForConditionalGeneration, KimiK25ForConditionalGeneration]
)
def test_an_encoder_only_wrapper_refuses_to_answer_for_taps(wrapper):
    target = wrapper.__new__(wrapper)
    torch.nn.Module.__init__(target)
    target.language_model = None

    with pytest.raises(AttributeError, match="encoder-only"):
        target.stores_capture_taps(_target_ctx(num_extends=0, num_tokens=4))


@pytest.mark.parametrize(
    "enabled, num_extends, idle",
    [
        (False, 0, False),  # the draft normalizes each tap itself (fc_norm)
        (True, 1, False),  # a mixed round: extend rows in the write vector
        (True, 0, True),  # an idle forward may skip the final-norm tap
    ],
)
def test_dflash_leaves_the_context_to_run_when_it_does_not_arm(
    enabled, num_extends, idle
):
    drafter = _sink_dflash(enabled=enabled)
    ctx = _target_ctx(num_extends=num_extends, num_tokens=0 if idle else 4)
    if idle:
        ctx.forward_mode = ForwardMode.IDLE

    drafter.prepare_target_forward(ctx)

    assert ctx.target_capture_sink is None
    # A stale "already written" from an earlier round never survives into
    # a round that did not arm.
    assert drafter._context_written is False


def test_dflash_rejects_a_capture_of_the_wrong_width():
    drafter = _sink_dflash(enabled=True)
    drafter.prepare_target_forward(_target_ctx(num_extends=0, num_tokens=4))
    with pytest.raises(RuntimeError, match="armed for 4"):
        drafter.on_target_capture(0, torch.zeros(3, 3))


def test_dflash_sink_concatenates_the_taps_and_writes_the_context_once():
    """Each tap lands, rounded, in its columns of the round's tap block; the
    last tap hands the whole block to the one context write."""
    num_tokens, hidden, taps = 4, 3, 2
    drafter = _sink_dflash(enabled=True, hidden=hidden, taps=taps)
    writes = []
    drafter._write_native_cache = lambda rows, positions, locs, decode_only: (
        writes.append((rows.clone(), positions, locs, decode_only))
    )
    ctx = _target_ctx(num_extends=0, num_tokens=num_tokens)
    # Shared cache group: the taps are the target's rows, so the TARGET's
    # router owns the window they are written through -- _target_ctx supplies
    # that backend. FP32 rows a BF16 copy has to round.
    tap_rows = [
        torch.randn(num_tokens, hidden, dtype=torch.float32) for _ in range(taps)
    ]

    drafter.prepare_target_forward(ctx)
    drafter.on_target_capture(0, tap_rows[0])
    assert writes == [] and drafter._context_written is False
    drafter.on_target_capture(1, tap_rows[1])

    assert drafter._context_written is True
    ((rows, positions, locs, decode_only),) = writes
    assert torch.equal(rows, torch.cat(tap_rows, dim=-1).to(torch.bfloat16))
    assert torch.equal(positions, torch.arange(num_tokens))
    assert torch.equal(locs, torch.arange(100, 100 + num_tokens))
    assert decode_only is True
    # Rows past this round's are untouched.
    assert torch.equal(
        drafter._tap_rows[num_tokens:],
        torch.full((16 - num_tokens, taps * hidden), 7.0, dtype=torch.bfloat16),
    )


def test_dflash_run_refuses_a_round_whose_sink_never_completed():
    drafter = _sink_dflash(enabled=True)
    ctx = _target_ctx(num_extends=0, num_tokens=4)
    drafter.prepare_target_forward(ctx)
    drafter.on_target_capture(0, torch.zeros(4, 3))
    with pytest.raises(RuntimeError, match="never handed over its last tap"):
        drafter.run(ctx, None, None, None)


@pytest.mark.parametrize("producer_owned", [False, True])
@pytest.mark.parametrize(
    "num_extends,accept,capturing",
    [(1, 1, False), (0, 2, False), (0, 0, False), (0, 2, True), (0, 0, True)],
)
def test_context_cache_ownership_preserves_prefix_lengths(
    monkeypatch, producer_owned, num_extends, accept, capturing
):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: capturing)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    drafter = DFlash.__new__(DFlash)
    drafter.spec_num_tokens = 4
    drafter.input_buffers = SimpleNamespace(
        input_lengths_buf=torch.tensor([4]),
        req_pool_indices_buf=torch.tensor([0]),
        positions_buf=torch.arange(10, 14),
    )
    drafter.runtime_states = SimpleNamespace(valid_cache_lengths=torch.tensor([10]))
    drafter.draft_seq_lens_buf = torch.zeros(1, dtype=torch.int32)
    drafter.context_starts_buf = torch.zeros(1, dtype=torch.int64)
    drafter.context_locs_buf = torch.zeros(4, dtype=torch.int64)
    drafter._write_native_cache = mock.Mock()
    locations = torch.arange(4, dtype=torch.int64)
    backend = SimpleNamespace(
        draft_write_locations_uniform=lambda out, starts, width: out.copy_(locations),
        extend_span_locations=lambda: locations,
    )
    # The write locations come from the DRAFT's own router: the pages belong
    # to the draft's cache group, which is a group of its own when its
    # attention family declares pages of another shape than the target's.
    # Shared cache group: the taps are addressed by the TARGET's vector.
    shared = SimpleNamespace(group_ids=("full_attention",), **vars(backend))
    drafter.attn_backend = object() if producer_owned else shared
    ctx = SimpleNamespace(
        dspark_context_producer=object() if producer_owned else None,
        bs=1,
        num_extends=num_extends,
        input_num_tokens=4,
        attn_backend=object() if producer_owned else shared,
    )
    hidden = torch.zeros(4, 8)
    logits = object() if producer_owned else SimpleNamespace(hidden_states=hidden)
    drafter._update_native_cache_from_target(ctx, logits, torch.tensor([accept]))
    assert drafter.draft_seq_lens_buf.item() == (14 if num_extends else 10 + accept)
    if producer_owned:
        drafter._write_native_cache.assert_not_called()
    else:
        args, kwargs = drafter._write_native_cache.call_args
        assert drafter._write_native_cache.call_count == 1
        assert args[0] is hidden
        torch.testing.assert_close(args[1], torch.arange(10, 14))
        torch.testing.assert_close(args[2], locations)
        assert kwargs == {"decode_only": num_extends == 0}


@pytest.mark.parametrize(
    "hidden,error",
    [(None, "requires target hidden"), (torch.zeros(3, 8), "token mismatch")],
)
def test_drafter_owned_context_requires_matching_target_hidden(hidden, error):
    drafter = DFlash.__new__(DFlash)
    drafter._update_draft_prefix_lengths = mock.Mock()
    drafter._write_native_cache = mock.Mock()
    # The width mismatch names the expected shape, which separates "taps
    # collected but rows narrowed" from "no taps at all".
    drafter.model = SimpleNamespace(num_context_features=4)
    drafter.hidden_size = 8
    ctx = SimpleNamespace(
        dspark_context_producer=None, input_num_tokens=4, bs=1, num_extends=0
    )
    with pytest.raises(RuntimeError, match=error):
        drafter._update_native_cache_from_target(
            ctx, SimpleNamespace(hidden_states=hidden), torch.tensor([1])
        )
    drafter._update_draft_prefix_lengths.assert_called_once()
    drafter._write_native_cache.assert_not_called()


@pytest.mark.parametrize("has_pp", [False, True])
def test_k3_setup_capture_survives_resource_binding(monkeypatch, has_pp):
    from tokenspeed.runtime.models import kimi_k3_dspark

    draft = kimi_k3_dspark.K3DSparkModel.__new__(kimi_k3_dspark.K3DSparkModel)
    torch.nn.Module.__init__(draft)
    draft.config = SimpleNamespace(aux_hidden_stream="attn_res")
    draft.target_capture_layer_ids = (2, 5)
    draft.hidden_size = 8
    draft.projection_width = 8
    # Only a pipeline splits the taps across stages; off the pipeline the
    # drafter keeps projecting and writing the context itself.
    draft.mapping = _mapping(has_pp=has_pp)
    validation = mock.Mock()
    monkeypatch.setattr(kimi_k3_dspark, "validate_k3_dspark_config", validation)
    target = SimpleNamespace(
        get_input_embeddings=lambda: "embedding",
        lm_head="head",
        logits_processor=_head_layout(),
        set_target_context_capture=mock.Mock(),
        set_dflash_layers_to_capture=mock.Mock(),
        set_dflash_aux_hidden_stream=mock.Mock(),
    )
    target_config = object()
    monkeypatch.setattr(factory, "get_drafter_impl", lambda algo, model: DSpark)
    factory.configure_draft_target(
        _server_args("DSPARK"),
        SimpleNamespace(
            model=target, model_config=SimpleNamespace(hf_text_config=target_config)
        ),
        _draft_runner(draft),
    )
    validation.assert_called_once_with(draft.config, target_config)
    if has_pp:
        target.set_target_context_capture.assert_called_once_with([2, 5], "attn_res", 8)
        target.set_dflash_layers_to_capture.assert_not_called()
    else:
        target.set_dflash_layers_to_capture.assert_called_once_with([2, 5])
        target.set_dflash_aux_hidden_stream.assert_called_once_with("attn_res")
        target.set_target_context_capture.assert_not_called()
    for setter in (
        target.set_target_context_capture,
        target.set_dflash_layers_to_capture,
        target.set_dflash_aux_hidden_stream,
    ):
        setter.side_effect = AssertionError(
            "resource binding must not reconfigure capture"
        )
    drafter = DSpark.__new__(DSpark)
    drafter.model = draft
    drafter.wire_target(target)
    assert drafter.embed_tokens == "embedding"
    assert drafter.lm_head == "head"


@pytest.mark.parametrize("family", ["dflash", "dflash2", "dspark"])
def test_ordinary_block_models_declare_capture_setup(family):
    from tokenspeed.runtime.models.dflash import DFlashDraftModel
    from tokenspeed.runtime.models.dflash2 import DFlash2DraftModel
    from tokenspeed.runtime.models.dspark import DSparkDraftModel
    from tokenspeed.runtime.models.target_capture import TargetCaptureConfigurator

    model_class = {
        "dflash": DFlashDraftModel,
        "dflash2": DFlash2DraftModel,
        "dspark": DSparkDraftModel,
    }[family]
    draft = model_class.__new__(model_class)
    torch.nn.Module.__init__(draft)
    draft.config = SimpleNamespace(dflash_config={"target_layer_ids": [2, 7]})
    # An unquantized draft without --decode-monokernel: DFlash2 also makes
    # its FP8 head copy here when quantized, and packs its head monokernel
    # under the switch, both from the target's real LM head.
    draft.quant_config = None
    draft.monokernel_state = None
    target = SimpleNamespace(set_dflash_layers_to_capture=mock.Mock())
    assert isinstance(draft, TargetCaptureConfigurator)
    draft.configure_target(target, None)
    target.set_dflash_layers_to_capture.assert_called_once_with([2, 7])


def test_deepseek_block_models_configure_capture_through_common_setup(monkeypatch):
    from tokenspeed.runtime.models.deepseek_v41_dspark import (
        DeepseekV41ForCausalLMDSpark,
    )
    from tokenspeed.runtime.models.target_capture import TargetCaptureConfigurator

    model_class = DeepseekV41ForCausalLMDSpark
    draft = model_class.__new__(model_class)
    torch.nn.Module.__init__(draft)
    draft.model = SimpleNamespace(target_layer_ids=(10, 20))
    target = SimpleNamespace(set_dspark_layers_to_capture=mock.Mock())
    assert isinstance(draft, TargetCaptureConfigurator)
    monkeypatch.setattr(
        factory,
        "get_drafter_impl",
        lambda algorithm, model: SimpleNamespace(shares_target_embed_head=False),
    )
    factory.configure_draft_target(
        _server_args("DSPARK"),
        SimpleNamespace(
            model=target, model_config=SimpleNamespace(hf_text_config=object())
        ),
        _draft_runner(draft),
    )
    target.set_dspark_layers_to_capture.assert_called_once_with([10, 20])
    target.set_dspark_layers_to_capture.side_effect = AssertionError(
        "resource binding must not reconfigure capture"
    )
    draft.lm_head = object()
    target.logits_processor = SimpleNamespace(tp_group=(0, 1))
    drafter_class = DeepseekV41DSpark
    drafter = drafter_class.__new__(drafter_class)
    drafter.draft_model = draft
    drafter.wire_target(target)
    assert drafter.target_model is target
    assert drafter.lm_head is draft.lm_head
    assert drafter.tp_group == (0, 1)
    target.set_dspark_layers_to_capture.assert_called_once_with([10, 20])


# ---------------------------------------------------------------------------
# Draft model setup: capture configuration happens once per stage, before
# any drafter exists (folded in from the former test_draft_model_setup.py).
# ---------------------------------------------------------------------------


class _BlockDraft(TargetCaptureConfigurator):
    def __init__(self, config):
        self.config = config
        self.calls = []

    def configure_target(self, target_model, target_config):
        self.calls.append((target_model, target_config))


@pytest.fixture
def dflash_model():
    from tokenspeed.runtime.models.dflash import DFlashDraftModel

    model = DFlashDraftModel.__new__(DFlashDraftModel)
    torch.nn.Module.__init__(model)
    return model


@pytest.mark.parametrize("algorithm", ["DFLASH", "DSPARK"])
@pytest.mark.parametrize("stage", [0, 1, 3])
def test_setup_configures_every_stage_without_creating_a_drafter(
    monkeypatch, algorithm, stage
):
    implementation = mock.Mock(
        shares_target_embed_head=False,
        side_effect=AssertionError("drafter constructed during model setup"),
    )
    monkeypatch.setattr(factory, "get_drafter_impl", lambda algo, model: implementation)
    target = SimpleNamespace(set_dflash_layers_to_capture=mock.Mock())
    draft = _BlockDraft(
        SimpleNamespace(dflash_config={"target_layer_ids": [2, 23, 47]}, pp_rank=stage)
    )
    target_config = object()
    factory.configure_draft_target(
        SimpleNamespace(
            speculative_algorithm=algorithm,
            speculative_draft_lm_head_quantization="none",
        ),
        SimpleNamespace(
            model=target, model_config=SimpleNamespace(hf_text_config=target_config)
        ),
        _draft_runner(draft),
    )
    assert draft.calls == [(target, target_config)]
    implementation.assert_not_called()


def test_method_name_alone_does_not_opt_a_model_into_capture_setup(monkeypatch):
    monkeypatch.setattr(
        factory,
        "get_drafter_impl",
        lambda algo, model: SimpleNamespace(shares_target_embed_head=False),
    )
    draft = SimpleNamespace(configure_target=mock.Mock())
    with pytest.raises(TypeError, match="must implement TargetCaptureConfigurator"):
        factory.configure_draft_target(
            SimpleNamespace(speculative_algorithm="DSPARK"),
            SimpleNamespace(model=object()),
            _draft_runner(draft),
        )
    draft.configure_target.assert_not_called()


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("stream", ["prefix", "attn_res"])
def test_dflash_model_capture_uses_checkpoint_fields(dflash_model, nested, stream):
    values = {"target_layer_ids": [2, 7], "aux_hidden_stream": stream}
    config = (
        SimpleNamespace(dflash_config=values) if nested else SimpleNamespace(**values)
    )
    target = SimpleNamespace(
        set_dflash_layers_to_capture=mock.Mock(),
        set_dflash_aux_hidden_stream=mock.Mock(),
    )
    dflash_model.config = config
    dflash_model.configure_target(target, None)
    target.set_dflash_layers_to_capture.assert_called_once_with([2, 7])
    target.set_dflash_aux_hidden_stream.assert_called_once_with(stream)


def test_nested_capture_config_overrides_top_level_values(dflash_model):
    target = SimpleNamespace(
        set_dflash_layers_to_capture=mock.Mock(),
        set_dflash_aux_hidden_stream=mock.Mock(),
    )
    config = SimpleNamespace(
        target_layer_ids=[1],
        aux_hidden_stream="prefix",
        dflash_config={"target_layer_ids": [2, 7], "aux_hidden_stream": "ATTN_RES"},
    )
    dflash_model.config = config
    dflash_model.configure_target(target, None)
    target.set_dflash_layers_to_capture.assert_called_once_with([2, 7])
    target.set_dflash_aux_hidden_stream.assert_called_once_with("attn_res")


def test_target_without_capture_support_fails_during_model_setup(dflash_model):
    dflash_model.config = SimpleNamespace(target_layer_ids=[1])
    with pytest.raises(ValueError, match="set_dflash_layers_to_capture"):
        dflash_model.configure_target(object(), None)


def test_unsupported_stream_fails_before_installing_capture(dflash_model):
    setter = mock.Mock()
    target = SimpleNamespace(set_dflash_layers_to_capture=setter)
    dflash_model.config = SimpleNamespace(
        target_layer_ids=[1], aux_hidden_stream="attn_res"
    )
    with pytest.raises(ValueError, match="only supply 'prefix'"):
        dflash_model.configure_target(target, None)
    setter.assert_not_called()


def test_the_drafter_continues_each_decode_request_from_at_least_one_token():
    """A stopped decode request (0 accepted) still hands the drafter its last
    position; prefill rows and the reported lengths are left alone."""
    accept_lengths = torch.tensor([0, 3, 0, 2], dtype=torch.int32)

    lengths = drafter_accept_lengths(accept_lengths, slice(1, 4))

    assert lengths.tolist() == [0, 3, 1, 2]
    assert accept_lengths.tolist() == [0, 3, 0, 2]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
