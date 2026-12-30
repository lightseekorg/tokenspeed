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

"""The slot-state image: every per-slot owner exports what it must, exactly.

The tests use CPU tensors. Two guards per owner (``RuntimeStates``, the drafters with
cross-round state, the Inkling ring, the DSA KPool tail, the executor's
aggregate):

* a round trip -- export one slot's rows into a uint8 image, wipe them, import
  into another slot, compare byte for byte;
* the completeness test -- every tensor an owner (or a runtime component it
  holds) allocates with a slot-sized dimension is either reachable from
  ``slot_state_rows`` or named in the exporter's ``token_derived_slot_state``
  / ``constant_slot_state``, which every exporter class must declare. A
  per-slot buffer added to a constructed owner without an exporter fails
  here instead of silently breaking a restored request; an owner class this
  file does not construct is not guarded.

KDA folds its request workspace into the dense checkpoint before retraction.
``test_retraction_image_executor.py`` restores that checkpoint after slot reuse.
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

# CPU-only; scheduled in runtime-1gpu because it imports the full runtime.
register_cuda_ci(est_time=20, suite="runtime-1gpu")

from tokenspeed.runtime.execution.drafter.eagle import Eagle  # noqa: E402
from tokenspeed.runtime.execution.drafter.mtp import Mtp  # noqa: E402
from tokenspeed.runtime.execution.model_executor import ModelExecutor  # noqa: E402
from tokenspeed.runtime.execution.request_slots import RequestSlotLayout  # noqa: E402
from tokenspeed.runtime.execution.runtime_states import RuntimeStates  # noqa: E402
from tokenspeed.runtime.execution.slot_state import (  # noqa: E402
    PREPARED_MARKER_BYTES,
    SLOT_STATE_ALIGNMENT,
    SlotStateExporter,
    SlotStateLayout,
    pack_slot_rows,
    read_prepared_marker,
    slot_state_image_bytes,
    unpack_slot_rows,
)
from tokenspeed.runtime.layers.attention.backends.base import (  # noqa: E402
    AttentionBackend,
)
from tokenspeed.runtime.layers.attention.backends.paged.dsa import (  # noqa: E402
    DSABackend,
)
from tokenspeed.runtime.layers.attention.backends.specific.inkling import (  # noqa: E402
    InklingAttnBackend,
    InklingConvStatePool,
)
from tokenspeed.runtime.layers.attention.kv_cache.hybrid_glm53_flash import (  # noqa: E402
    HybridGlm53FlashTokenToKVPool,
    _KPoolTailWorkspace,
)
from tokenspeed.runtime.sampling.backends.ascend_full import (  # noqa: E402
    AscendFullSamplingBackend,
)
from tokenspeed.runtime.sampling.backends.base import (  # noqa: E402
    SamplingBackend,
    SamplingBackendConfig,
)
from tokenspeed.runtime.sampling.backends.flashinfer import (  # noqa: E402
    FlashInferSamplingBackend,
)
from tokenspeed.runtime.sampling.backends.flashinfer_full import (  # noqa: E402
    FlashInferFullSamplingBackend,
)
from tokenspeed.runtime.sampling.backends.greedy import (  # noqa: E402
    GreedySamplingBackend,
)
from tokenspeed.runtime.sampling.backends.sonic import (  # noqa: E402
    SonicSamplingBackend,
)
from tokenspeed.runtime.sampling.backends.triton import (  # noqa: E402
    TritonSamplingBackend,
)
from tokenspeed.runtime.sampling.backends.triton_full import (  # noqa: E402
    TritonFullSamplingBackend,
)
from tokenspeed.runtime.sampling.sampling_params import SamplingParams  # noqa: E402
from tokenspeed.runtime.sampling.utils import coin_eps  # noqa: E402

SAMPLING_BACKENDS = (
    GreedySamplingBackend,
    AscendFullSamplingBackend,
    FlashInferSamplingBackend,
    FlashInferFullSamplingBackend,
    TritonSamplingBackend,
    TritonFullSamplingBackend,
    SonicSamplingBackend,
)

# The per-slot buffers each sampling backend's rid-flip reset must write.
SCATTERED_SLOT_STATE = {SonicSamplingBackend: ("state.temperature", "state.seeds")}

# Forward buffers are smaller than the resident slot domain. Round trips below
# restore slots above MAX_BS, as a decode server with extra receive slots does.
MAX_BS = 4
MAX_RESIDENT_REQUESTS = 9
MAX_REQ_POOL_SIZE = MAX_RESIDENT_REQUESTS + 1
POOL_ROWS = MAX_REQ_POOL_SIZE + 1
SPEC_TOKENS = 4
VOCAB = 32
HIDDEN = 8


# ----------------------------------------------------------------------
# Builders: real owner classes over fakes for the runners they never touch here.
# ----------------------------------------------------------------------


def _runtime_states(*, draft_probs: bool, trees: bool, history: bool) -> RuntimeStates:
    states = RuntimeStates(
        req_pool_size=MAX_REQ_POOL_SIZE,
        input_vocab_size=VOCAB,
        vocab_size=VOCAB,
        output_length=SPEC_TOKENS,
        device="cpu",
    )
    if draft_probs:
        states.init_draft_probs(spec_num_tokens=SPEC_TOKENS, reject_threshold=2.0)
    if trees:
        states.init_draft_trees(SPEC_TOKENS)
        states.init_draft_tree_q(SPEC_TOKENS, num_slots=2, num_candidates=4)
    if history:
        states.init_ngram_state(3)
        states.init_request_token_history(16)
        states.init_draft_request_token_history(16)
    return states


def _input_buffers() -> SimpleNamespace:
    return SimpleNamespace(
        max_bs=MAX_BS,
        state_write_padding_pool_index=MAX_REQ_POOL_SIZE,
        seq_lens_buf=torch.zeros(MAX_BS, dtype=torch.int32),
        req_pool_indices_buf=torch.zeros(MAX_BS, dtype=torch.int64),
        state_write_req_pool_indices_buf=torch.zeros(MAX_BS, dtype=torch.int64),
        extend_prefix_lens_cpu=torch.zeros(MAX_BS, dtype=torch.int64),
    )


def _mtp(states: RuntimeStates) -> Mtp:
    class _MtpModel:
        num_mtp_layers = 3

    runner = SimpleNamespace(
        device="cpu",
        forward_accepts_spec_step_idx=True,
        model=_MtpModel(),
        model_config=SimpleNamespace(hidden_size=HIDDEN, dtype=torch.bfloat16),
    )
    return Mtp(
        spec_num_tokens=SPEC_TOKENS,
        spec_num_steps=3,
        draft_model_runner=runner,
        runtime_states=states,
        input_buffers=_input_buffers(),
        vocab_size=VOCAB,
    )


def _eagle(states: RuntimeStates) -> Eagle:
    runner = SimpleNamespace(
        device="cpu",
        model=SimpleNamespace(get_hot_token_id=lambda: None),
        mapping=SimpleNamespace(attn=SimpleNamespace(dp_size=1), world_size=1),
        model_config=SimpleNamespace(requires_request_token_history=True),
    )
    return Eagle(
        spec_num_tokens=SPEC_TOKENS,
        spec_num_steps=3,
        draft_model_runner=runner,
        runtime_states=states,
        input_buffers=_input_buffers(),
        vocab_size=VOCAB,
    )


class _Leaf(AttentionBackend):
    """A stateless leaf: the composite default images nothing for it."""

    def __init__(self) -> None:
        self._init_pool_binding()


def _inkling() -> InklingAttnBackend:
    conv_pool = InklingConvStatePool(
        num_layers=2,
        num_slots=POOL_ROWS,
        conv_dim=HIDDEN,
        ring_size=5,
        dtype=torch.bfloat16,
        device="cpu",
    )
    return InklingAttnBackend(_Leaf(), conv_pool)


def _kpool_pool() -> HybridGlm53FlashTokenToKVPool:
    pool = HybridGlm53FlashTokenToKVPool.__new__(HybridGlm53FlashTokenToKVPool)
    pool._kpool_tail_workspace = _KPoolTailWorkspace(
        options=None,
        storage=torch.zeros((2, 2, POOL_ROWS, 3, HIDDEN), dtype=torch.bfloat16),
        row_by_layer={0: 0, 1: 1},
    )
    return pool


def _dsa(pool, *, is_draft: bool) -> DSABackend:
    backend = DSABackend.__new__(DSABackend)
    backend._init_pool_binding()
    backend.cache_pool = pool
    backend.is_draft = is_draft
    backend.kpool_runtime = object()
    backend._dense_backend = _Leaf()
    return backend


def _sampling_backend(cls) -> SamplingBackend:
    return _cpu_sampling_backend(cls, sampling_stream="batch")


def _cpu_sampling_backend(cls, *, sampling_stream: str) -> SamplingBackend:
    """A sampling backend over the test pool geometry, on the CPU."""
    sonic = cls is SonicSamplingBackend
    config = SamplingBackendConfig(
        synthetic_acceptance_length=None,
        sampling_stream=sampling_stream,
        logprob_order="torch",
        max_bs=MAX_BS,
        max_draft_tokens_per_req=SPEC_TOKENS,
        max_req_pool_size=MAX_REQ_POOL_SIZE,
        # sonic's top-k reduction needs at least 512 columns.
        vocab_size=512 if sonic else VOCAB,
        device="cpu",
        enable_packed_verify=False,
    )
    if cls is AscendFullSamplingBackend:
        # The CPU-only state checks never dispatch an NPU sampling kernel.
        with patch(
            "tokenspeed.runtime.sampling.backends.ascend_full.SamplingWorkspace"
        ):
            return cls(config)
    # The Triton backends size a scratch buffer by the SM count.
    with patch.object(
        torch.cuda,
        "get_device_properties",
        return_value=SimpleNamespace(multi_processor_count=4),
    ):
        return cls(config)


def _sampling_params(rid: str, **overrides) -> SamplingParams:
    fields = dict(
        temperature=0.7,
        top_k=5,
        top_p=0.9,
        min_p=0.1,
        frequency_penalty=0.5,
        presence_penalty=0.25,
        repetition_penalty=1.5,
    )
    fields.update(overrides)
    params = SamplingParams(**fields)
    params.resolve_seed(rid)
    params.normalize(None)
    return params


def _randomize(rows: list[torch.Tensor]) -> None:
    for row in rows:
        if row.dtype == torch.bool:
            row.copy_(torch.rand(row.shape) > 0.5)
        elif row.dtype.is_floating_point:
            row.copy_(torch.randn(row.shape).to(row.dtype))
        else:
            row.copy_(torch.randint(1, 100, row.shape).to(row.dtype))


RESTORED = 1


def _round_trip(
    exporter: SlotStateExporter,
    *,
    src_slot: int,
    dst_slot: int,
    rows_rewritten_on_import: frozenset[int] = frozenset(),
) -> None:
    """Export ``src_slot`` as ``RESTORED``'s, wipe it, import into ``dst_slot``;
    both must match except the rows an owner deliberately rewrites on import."""
    torch.manual_seed(0)
    source_rows = exporter.slot_state_rows(src_slot)
    _randomize(source_rows)
    expected = [row.clone() for row in source_rows]
    assert exporter.slot_state_bytes() == slot_state_image_bytes(source_rows)
    assert exporter.slot_state_bytes() % SLOT_STATE_ALIGNMENT == 0
    image = torch.full((exporter.slot_state_bytes(),), 0xEE, dtype=torch.uint8)

    exporter.export_slot_state(src_slot, image, None, admission_id=RESTORED)
    for row in source_rows:
        row.zero_()
    exporter.import_slot_state(dst_slot, image, None, admission_id=RESTORED)

    for index, (restored, original) in enumerate(
        zip(exporter.slot_state_rows(dst_slot), expected)
    ):
        assert restored.shape == original.shape
        if index not in rows_rewritten_on_import:
            assert torch.equal(restored, original)


# ----------------------------------------------------------------------
# The packing helpers
# ----------------------------------------------------------------------


def test_pack_aligns_every_row_and_refuses_a_short_image():
    rows = [
        torch.tensor(7, dtype=torch.int32),
        torch.ones(3, dtype=torch.bool),
        torch.arange(6, dtype=torch.float32).view(2, 3),
    ]
    nbytes = slot_state_image_bytes(rows)
    # 4 B, 3 B and 24 B, each padded to the 16 B alignment.
    assert (
        nbytes == SLOT_STATE_ALIGNMENT + SLOT_STATE_ALIGNMENT + 2 * SLOT_STATE_ALIGNMENT
    )
    image = torch.zeros(nbytes, dtype=torch.uint8)
    pack_slot_rows(rows, image, None)
    out = [torch.zeros_like(row) for row in rows]
    unpack_slot_rows(out, image, None)
    assert all(torch.equal(a, b) for a, b in zip(out, rows))
    with pytest.raises(ValueError, match="cannot hold"):
        pack_slot_rows(rows, image[:-1], None)
    with pytest.raises(ValueError, match="1-D uint8"):
        pack_slot_rows(rows, image.view(torch.int8), None)


def test_pack_copies_a_non_contiguous_slot_slice():
    ring = torch.arange(2 * 4 * 3, dtype=torch.bfloat16).view(2, 4, 3)
    row = ring[:, 2]  # the slot dimension is not the leading one
    assert not row.is_contiguous()
    image = torch.zeros(slot_state_image_bytes([row]), dtype=torch.uint8)
    pack_slot_rows([row], image, None)
    target = torch.zeros(2, 4, 3, dtype=torch.bfloat16)
    unpack_slot_rows([target[:, 1]], image, None)
    assert torch.equal(target[:, 1], ring[:, 2])
    assert target[:, 0].abs().sum() == 0


# ----------------------------------------------------------------------
# Round trips, one owner at a time
# ----------------------------------------------------------------------


@pytest.mark.parametrize("draft_probs", [False, True])
@pytest.mark.parametrize("trees", [False, True])
def test_runtime_states_round_trip(draft_probs, trees):
    states = _runtime_states(draft_probs=draft_probs, trees=trees, history=True)
    _round_trip(states, src_slot=3, dst_slot=7)
    # Token-derived rows stay out of the image and untouched by it.
    assert states.request_token_history_ids.abs().sum() == 0


def test_point_proposals_survive_slot_relocation():
    states = _runtime_states(draft_probs=False, trees=False, history=True)
    states.init_point_proposals(SPEC_TOKENS)
    _assert_slot_state_complete(states, exporter=states, slot_domains={POOL_ROWS})
    window = torch.tensor([[5, 0, 12, VOCAB - 1]], dtype=torch.int32)
    states.publish_draft_window(torch.tensor([3]), window, proposed=True)
    image = torch.empty(states.slot_state_bytes(), dtype=torch.uint8)
    states.export_slot_state(3, image, None, admission_id=RESTORED)
    states.consume_draft_samples(torch.tensor([3]))
    states.import_slot_state(7, image, None, admission_id=RESTORED)

    dst = torch.tensor([7])
    assert states.spec_candidates_ready[7]
    assert torch.equal(states.future_input_map[dst], window)
    assert not states.invalid_draft_rows(dst, window[:, 1:]).any()
    expected = torch.nn.functional.one_hot(window[:, 1:].long(), VOCAB).float()
    assert torch.equal(states.bootstrap_draft_probs(dst), expected)


@pytest.mark.parametrize("candidates_real", [True, False])
def test_runtime_states_image_whether_the_candidates_are_real(candidates_real):
    """A restored request's first decode op carries its token explicitly (no
    forward of its own is in flight), and the prologue verifies an explicit id
    single-token unless the row's candidates are marked real. The bit travels
    with the row as it stood: True after the victim's last drafter forward or
    a landing that shipped candidates, False for a PD decode role's victim
    landed without them -- whose stale candidate columns must not be verified."""
    states = _runtime_states(draft_probs=False, trees=False, history=False)
    width = states.future_input_map.shape[1]
    states.future_input_map[3] = torch.arange(1, width + 1)
    if candidates_real:
        states.mark_spec_candidates_drafted(torch.tensor([3]))
    else:
        states.reset_states(torch.tensor([3]), torch.tensor([40], dtype=torch.int32))
    assert bool(states.spec_candidates_ready[3]) is candidates_real
    states.spec_candidates_ready[7] = not candidates_real  # the new slot's past
    image = torch.empty((states.slot_state_bytes(),), dtype=torch.uint8)
    states.export_slot_state(3, image, None, admission_id=1)
    states.import_slot_state(7, image, None, admission_id=1)
    assert bool(states.spec_candidates_ready[7]) is candidates_real
    assert torch.equal(states.future_input_map[7], states.future_input_map[3])


@pytest.mark.parametrize("retract_before_first_forward", [False, True])
def test_mtp_new_admission_cannot_inherit_a_stash(retract_before_first_forward):
    states = _runtime_states(draft_probs=False, trees=False, history=False)
    drafter = _mtp(states)
    drafter.prepare_request_state([11, 12], [1, 2], num_extends=2)
    for slot in (1, 2):
        ids, hidden = drafter.slot_state_rows(slot)
        ids.fill_(41)
        hidden.fill_(3)
    slot = 1
    if retract_before_first_forward:
        image = torch.empty(drafter.slot_state_bytes(), dtype=torch.uint8)
        drafter.export_slot_state(1, image, None, admission_id=13)
        drafter.import_slot_state(5, image, None, admission_id=13)
        slot = 5
    drafter.prepare_request_state([13, 12], [slot, 2], num_extends=0)
    ids, hidden = drafter.slot_state_rows(slot)
    assert (ids == -1).all() and not hidden.any()
    ids, hidden = drafter.slot_state_rows(2)
    assert (ids == 41).all() and (hidden == 3).all()


def test_mtp_stash_round_trip():
    states = _runtime_states(draft_probs=False, trees=False, history=False)
    drafter = _mtp(states)
    drafter.prepare_request_state([RESTORED], [1], num_extends=1)
    _round_trip(drafter, src_slot=1, dst_slot=5)
    saved = [x.clone() for x in drafter.slot_state_rows(5)]
    drafter.prepare_request_state([RESTORED], [5], num_extends=0)
    for actual, expected in zip(drafter.slot_state_rows(5), saved, strict=True):
        assert torch.equal(actual, expected)


def test_eagle_history_frontier_round_trip():
    states = _runtime_states(draft_probs=False, trees=False, history=True)
    eagle = _eagle(states)
    assert eagle.draft_history_lengths_buf is not None
    _round_trip(eagle, src_slot=2, dst_slot=8)


def test_inkling_ring_round_trip_through_the_wrapper():
    backend = _inkling()
    _round_trip(backend, src_slot=3, dst_slot=9)
    # The wrapper images its own ring; its leaf is a separate (empty) node.
    assert backend.slot_state_exporters() == (backend, backend.child_backends()[0])


def test_dsa_kpool_tail_round_trip_once_per_arena():
    pool = _kpool_pool()
    target = _dsa(pool, is_draft=False)
    draft = _dsa(pool, is_draft=True)
    assert draft.slot_state_bytes() == 0, "the shared tail is imaged by the target"
    _round_trip(target, src_slot=2, dst_slot=5)


@pytest.mark.parametrize("cls", SAMPLING_BACKENDS, ids=lambda cls: cls.__name__)
@pytest.mark.parametrize("dst_slot", [4, 8])
def test_sampling_backend_round_trip_continues_where_the_victim_stopped(cls, dst_slot):
    """A restored request samples as the unretracted run would: its scalars,
    penalty history, bias and coin generator land in the new slot, and the
    next prepare_step sees the same admission -- so nothing is re-initialised."""
    backend = _sampling_backend(cls)
    victim, params = 1, _sampling_params("req-victim")
    params.logit_bias = {"3": 2.0, "7": -1.5}
    src_slot = 4
    # The victim's steps so far: scattered scalars (and a generator) on its
    # first step, then some accumulated history.
    backend.prepare_step([victim], [src_slot], [params], num_tokens_per_req=2)
    rows = backend.slot_state_rows(src_slot)
    for row in rows:
        if row.ndim == 1 and row.dtype == torch.int32:  # the penalty counts
            row[::3] = 2
    expected = [row.clone() for row in rows]
    # The victim's own generator stays where its last step left it: it is
    # the oracle for what an unretracted next step would have drawn.
    generator = (
        backend._cpu_generator_per_slot[src_slot]
        if isinstance(backend, (FlashInferSamplingBackend, AscendFullSamplingBackend))
        else None
    )

    assert backend.slot_state_bytes() % SLOT_STATE_ALIGNMENT == 0
    image = torch.full((backend.slot_state_bytes(),), 0xEE, dtype=torch.uint8)
    backend.export_slot_state(src_slot, image, None, admission_id=victim)
    for row in rows:
        row.zero_()
    backend.import_slot_state(dst_slot, image, None, admission_id=victim)
    assert all(
        torch.equal(a, b) for a, b in zip(backend.slot_state_rows(dst_slot), expected)
    )

    # The restored slot is the victim's: the next step must not reset it.
    with patch.object(
        type(backend), "_reset_slot", side_effect=AssertionError("slot was reset")
    ):
        backend.prepare_step([victim], [dst_slot], [params], num_tokens_per_req=2)
    if cls is GreedySamplingBackend:
        assert backend.slot_state_bytes() == 0
        return
    assert backend._last_admission_per_slot[dst_slot] == victim
    assert all(
        torch.equal(a, b) for a, b in zip(backend.slot_state_rows(dst_slot), expected)
    )
    if generator is not None:
        # The coin stream continues from the victim's last step: the step
        # above refilled the restored slot's coins (n = 2, plus the final
        # coin) from the restored generator, and they are exactly what the
        # unretracted generator draws next.
        assert backend._cpu_generator_per_slot[dst_slot] is not generator
        lo = coin_eps(torch.float32)
        unretracted_coins = torch.empty((1, 2), dtype=torch.float32)
        unretracted_coins[0, :2].uniform_(lo, 1.0, generator=generator)
        unretracted_final = torch.empty((1,), dtype=torch.float32)
        unretracted_final[0].uniform_(lo, 1.0, generator=generator)
        assert torch.equal(backend._coins_buf[0, :2], unretracted_coins[0])
        assert torch.equal(backend._final_coins_buf[0], unretracted_final[0])


@pytest.mark.parametrize("cls", SAMPLING_BACKENDS[1:], ids=lambda cls: cls.__name__)
@pytest.mark.parametrize("previous_occupant", [None, 2])
def test_sampling_backend_images_an_unprepared_slot_as_nobodys(cls, previous_occupant):
    """A PD decode role's request retracted between its landing and its first
    decode never went through prepare_step: the slot is either untouched or
    the previous occupant's (scalars, seed, coin generator). The image says
    so and carries no payload; the restore leaves the new slot unclaimed, and
    the request's first prepare_step resets it from its own SamplingParams,
    exactly as the unretracted first decode would have."""
    backend = _sampling_backend(cls)
    victim, params = 1, _sampling_params("req-victim", temperature=0.3)
    src_slot, dst_slot = 4, 8
    if previous_occupant is not None:
        backend.prepare_step(
            [previous_occupant], [src_slot], [_sampling_params(str(previous_occupant))]
        )
    image = torch.full((backend.slot_state_bytes(),), 0xEE, dtype=torch.uint8)
    backend.export_slot_state(src_slot, image, None, admission_id=victim)
    assert not read_prepared_marker(image)
    assert torch.all(image[PREPARED_MARKER_BYTES:] == 0xEE), "no payload imaged"

    # The new slot held someone else; the restore makes it nobody's.
    backend.prepare_step([3], [dst_slot], [_sampling_params("req-stale")])
    backend.import_slot_state(dst_slot, image, None, admission_id=victim)
    assert backend._last_admission_per_slot[dst_slot] is None
    with patch.object(type(backend), "_reset_slot", wraps=backend._reset_slot) as reset:
        backend.prepare_step([victim], [dst_slot], [params], num_tokens_per_req=2)
    reset.assert_called_once()
    assert reset.call_args.args[:2] == (dst_slot, params)
    assert backend._last_admission_per_slot[dst_slot] == victim
    per_slot = _per_slot_tensors(backend, {POOL_ROWS})
    temperature, seed = (
        per_slot[name]
        for name in SCATTERED_SLOT_STATE.get(cls, ("_temperature_pool", "_seed_pool"))
    )
    # sonic keeps its temperature in bf16.
    assert float(temperature[dst_slot]) == pytest.approx(0.3, abs=2**-8)
    assert int(seed[dst_slot]) == int(params.seed)
    if isinstance(backend, (FlashInferSamplingBackend, AscendFullSamplingBackend)):
        # The coin stream starts from the request's own seed: the step above
        # drew its coins from a generator seeded by the reset.
        expected = torch.Generator(device="cpu")
        expected.manual_seed(int(params.seed))
        lo = coin_eps(torch.float32)
        coins = torch.empty((1, 2), dtype=torch.float32)
        coins[0, :2].uniform_(lo, 1.0, generator=expected)
        assert torch.equal(backend._coins_buf[0, :2], coins[0])


def test_a_leaf_without_slot_state_images_nothing():
    leaf = _Leaf()
    assert leaf.slot_state_bytes() == 0
    leaf.export_slot_state(0, torch.zeros(0, dtype=torch.uint8), None, admission_id=1)
    leaf.import_slot_state(0, torch.zeros(0, dtype=torch.uint8), None, admission_id=1)


def test_model_executor_lists_every_owner_once_and_the_layout_is_fixed():
    states = _runtime_states(draft_probs=True, trees=False, history=False)
    executor = ModelExecutor.__new__(ModelExecutor)
    executor.runtime_states = states
    # A composite tree is flattened: the wrapper and its leaf are separate
    # segments, each imaging its own rows.
    executor.attn_backend = _inkling()
    leaf = executor.attn_backend.child_backends()[0]
    executor.drafter = _mtp(states)
    executor.drafter.prepare_request_state([2], [2], num_extends=1)
    executor.sampling_backend = _sampling_backend(FlashInferFullSamplingBackend)
    # A shared draft tree is listed once; a distinct one adds its own nodes.
    executor.draft_attn_backend = executor.attn_backend
    assert executor.slot_state_exporters() == (
        states,
        executor.attn_backend,
        leaf,
        executor.drafter,
        executor.sampling_backend,
    )
    executor.draft_attn_backend = _inkling()
    exporters = executor.slot_state_exporters()
    assert exporters == (
        states,
        executor.attn_backend,
        leaf,
        executor.draft_attn_backend,
        executor.draft_attn_backend.child_backends()[0],
        executor.drafter,
        executor.sampling_backend,
    )
    # Slot 2 of the sampling backend must have been prepared to be imaged.
    executor.sampling_backend.prepare_step([2], [2], [_sampling_params("r2")])

    # The layout measures every owner once at construction and only slices
    # afterwards: no owner is asked its size again on export or import.
    layout = SlotStateLayout(exporters)
    assert layout.nbytes == sum(owner.slot_state_bytes() for owner in exporters)
    assert [owner for owner, _, _ in layout.segments] == list(exporters)
    assert leaf.slot_state_bytes() == 0
    rows = lambda slot: [  # noqa: E731
        row for owner in exporters for row in owner.slot_state_rows(slot)
    ]
    torch.manual_seed(1)
    _randomize(rows(2))
    expected = [row.clone() for row in rows(2)]
    image = torch.zeros(layout.nbytes, dtype=torch.uint8)
    with patch.object(
        RuntimeStates, "slot_state_bytes", side_effect=AssertionError("re-measured")
    ):
        layout.export(2, image, None, admission_id=2)
        for row in rows(2):
            row.zero_()
        layout.import_(6, image, None, admission_id=2)
    assert all(torch.equal(a, b) for a, b in zip(rows(6), expected))
    with pytest.raises(ValueError, match="need"):
        layout.export(2, image[:-SLOT_STATE_ALIGNMENT], None, admission_id=2)

    class _Unpadded:
        def slot_state_bytes(self):
            return 3

    with pytest.raises(ValueError, match="not padded"):
        SlotStateLayout([_Unpadded()])


# ----------------------------------------------------------------------
# Completeness: a per-slot buffer must be exported or declared token-derived.
# ----------------------------------------------------------------------


def _is_runtime_component(value) -> bool:
    """A helper object of the runtime an owner keeps its tensors in (a conv
    pool, a tail workspace) -- not a tensor, not another exporter, not a test
    fake (``SimpleNamespace``) and not a module."""
    return (
        not isinstance(value, (torch.Tensor, torch.nn.Module, SlotStateExporter))
        and hasattr(value, "__dict__")
        and type(value).__module__.startswith(("tokenspeed.", "tokenspeed_kernel."))
    )


def _tensor_attributes(obj) -> dict[str, torch.Tensor]:
    """Collect ``name -> tensor`` over attributes, dicts, and components."""
    found: dict[str, torch.Tensor] = {}
    for name, value in vars(obj).items():
        if isinstance(value, torch.Tensor):
            found[name] = value
        elif isinstance(value, dict):
            for key, item in value.items():
                if isinstance(item, torch.Tensor):
                    found[f"{name}[{key}]"] = item
        elif _is_runtime_component(value):
            for sub_name, sub_value in vars(value).items():
                if isinstance(sub_value, torch.Tensor):
                    found[f"{name}.{sub_name}"] = sub_value
    return found


def _per_slot_tensors(obj, slot_domains: set[int]) -> dict[str, torch.Tensor]:
    return {
        name: tensor
        for name, tensor in _tensor_attributes(obj).items()
        if any(dim in slot_domains for dim in tensor.shape)
    }


def _storage_ids(rows) -> set[int]:
    return {row.untyped_storage().data_ptr() for row in rows}


def _assert_slot_state_complete(
    owner,
    *,
    exporter,
    slot_domains: set[int],
    workspace_slot_state: tuple[str, ...] = (),
    shared_exporters: tuple[SlotStateExporter, ...] = (),
) -> None:
    """Account for each slot-sized tensor on the owner and its components.

    Workspace fields hold updates that have been folded into checkpoint pages
    before a snapshot. Each such field must be allocated with a slot dimension.
    """
    exported = _storage_ids(exporter.slot_state_rows(0))
    # A borrowed pool is covered only if its owner exports the same storage.
    for shared in shared_exporters:
        exported.update(_storage_ids(shared.slot_state_rows(0)))
    declared = set(type(exporter).token_derived_slot_state) | set(
        type(exporter).constant_slot_state
    )
    per_slot = _per_slot_tensors(owner, slot_domains)
    assert set(workspace_slot_state) <= per_slot.keys()
    declared.update(workspace_slot_state)
    uncovered = sorted(
        name
        for name, tensor in per_slot.items()
        if tensor.untyped_storage().data_ptr() not in exported
        and name not in declared
        and name.split("[", 1)[0] not in declared
    )
    assert not uncovered, (
        f"{type(owner).__name__} keeps per-slot state with no exporter: {uncovered}. "
        "List it in slot_state_rows (restored byte for byte), in "
        "token_derived_slot_state (reseeded from the request's tokens) or in "
        "constant_slot_state (identical for every slot)."
    )


def test_every_owner_a_constructed_executor_lists_is_complete():
    """The owners as the model executor lists them for the blob, each checked
    against its own tensors: a per-slot buffer added to any of them without an
    exporter fails here."""
    states = _runtime_states(draft_probs=True, trees=True, history=True)
    executor = ModelExecutor.__new__(ModelExecutor)
    executor.runtime_states = states
    executor.attn_backend = _inkling()
    executor.draft_attn_backend = _inkling()
    executor.drafter = _eagle(states)
    executor.sampling_backend = _sampling_backend(FlashInferFullSamplingBackend)
    exporters = executor.slot_state_exporters()
    assert len(exporters) == 7
    for owner in exporters:
        assert isinstance(owner, SlotStateExporter)
        _assert_slot_state_complete(owner, exporter=owner, slot_domains={POOL_ROWS})


def test_runtime_states_slot_state_is_complete():
    states = _runtime_states(draft_probs=True, trees=True, history=True)
    _assert_slot_state_complete(states, exporter=states, slot_domains={POOL_ROWS})
    # The declared token-derived rows exist and really are per-slot.
    per_slot = _per_slot_tensors(states, {POOL_ROWS})
    assert set(RuntimeStates.token_derived_slot_state) <= set(per_slot)


def test_drafter_slot_state_is_complete():
    states = _runtime_states(draft_probs=False, trees=False, history=True)
    mtp = _mtp(states)
    _assert_slot_state_complete(mtp, exporter=mtp, slot_domains={POOL_ROWS})
    eagle = _eagle(states)
    _assert_slot_state_complete(eagle, exporter=eagle, slot_domains={POOL_ROWS})


@pytest.mark.parametrize("build", [_mtp, _eagle])
def test_greedy_draft_top_k_is_declared_constant(build, monkeypatch):
    from tokenspeed.runtime.utils.env import global_server_args_dict

    monkeypatch.setitem(global_server_args_dict, "speculative_greedy_drafts", True)
    states = _runtime_states(draft_probs=True, trees=False, history=True)
    backend = _sampling_backend(TritonSamplingBackend)
    drafter = build(states)
    drafter.draft_sampler = backend.create_draft_sampler(
        runtime_states=states,
        input_buffers=drafter.input_buffers,
        spec_num_tokens=SPEC_TOKENS,
        vocab_map=None,
    )
    _assert_slot_state_complete(
        drafter,
        exporter=drafter,
        slot_domains={POOL_ROWS},
        shared_exporters=(states, backend),
    )
    assert (drafter.draft_sampler._draft_top_k == 1).all()


def test_dflash2_sparse_walk_rebuilds_positions_after_slot_relocation(monkeypatch):
    from test.runtime.test_dflash2_speculative_sampling import _dflash2

    from tokenspeed.runtime.execution.input_buffer import InputBuffers
    from tokenspeed.runtime.utils.env import global_server_args_dict

    monkeypatch.setitem(
        global_server_args_dict, "speculative_rejection_sample_method", "standard"
    )
    states = _runtime_states(draft_probs=False, trees=False, history=True)
    backend = _cpu_sampling_backend(
        TritonSamplingBackend, sampling_stream="per-request"
    )
    drafter = _dflash2(states)
    buffers = InputBuffers(MAX_BS, MAX_BS * SPEC_TOKENS, MAX_REQ_POOL_SIZE, "cpu")
    drafter.input_buffers = buffers
    drafter.bind_sampling_backend(backend)
    _assert_slot_state_complete(states, exporter=states, slot_domains={POOL_ROWS})
    _assert_slot_state_complete(
        drafter,
        exporter=drafter,
        slot_domains={POOL_ROWS},
        shared_exporters=(states, backend),
    )
    assert drafter.slot_state_bytes() == 0
    assert (drafter._walk_pools.top_p == 1).all()

    dst = 7
    drafter._walk_positions[dst] = -99
    _round_trip(states, src_slot=3, dst_slot=dst)
    frontier = states.valid_cache_lengths[dst].item()
    buffers.req_pool_indices_buf[0] = dst
    buffers.state_write_req_pool_indices_buf[0] = dst
    accepted = torch.tensor([3], dtype=torch.int32)
    drafter._prepare_proposal_sampling(accepted, num_extends=0)
    assert drafter._walk_positions[dst] == frontier + 3
    buffers.seq_lens_buf[0] = frontier + 12
    drafter._prepare_proposal_sampling(torch.ones_like(accepted), num_extends=1)
    assert drafter._walk_positions[dst] == frontier + 12
    assert states.valid_cache_lengths[dst] == frontier


def test_native_block_drafter_slot_state_is_complete(tmp_path):
    from test.runtime.test_inkling2_drafter import build_native_drafter

    drafter, _, _, _, _ = build_native_drafter(tmp_path, MAX_BS, "cpu", {}, 40)
    _assert_slot_state_complete(drafter, exporter=drafter, slot_domains={POOL_ROWS})
    assert drafter.slot_state_bytes() == 0


def test_backend_slot_state_is_complete():
    inkling = _inkling()
    _assert_slot_state_complete(inkling, exporter=inkling, slot_domains={POOL_ROWS})
    pool = _kpool_pool()
    target = _dsa(pool, is_draft=False)
    _assert_slot_state_complete(pool, exporter=target, slot_domains={POOL_ROWS})


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs KDA GPU registration")
def test_kda_backend_slot_state_is_complete():
    from dataclasses import replace
    from test.runtime.conftest import make_kimi_pool
    from test.runtime.test_kimi_k3_kda import _backend_config

    from tokenspeed.runtime.layers.attention.backends.state.kda import KdaAttnBackend

    config, spec = _backend_config("cpu")
    config = replace(config, max_bs=MAX_BS, max_resident_requests=MAX_RESIDENT_REQUESTS)
    backend = KdaAttnBackend(
        config,
        spec,
        enable_prefill_graph=False,
        kda_backend="auto",
        writes_state_checkpoints_in_forward=False,
    )
    backend.set_kv_pool(make_kimi_pool("cpu", usable_pages=24))
    backend.preallocate_verify_workspace(MAX_BS, config.speculative_num_draft_tokens)
    assert backend.slot_state_rows(MAX_RESIDENT_REQUESTS) == []
    assert backend.slot_state_bytes() == 0
    # The retained records and their accepted counts are execution-slot
    # workspace, folded before a retraction releases the slot: declared as
    # such, never imaged, and one row per execution slot, not per request row.
    retained = (
        "_retained_records",
        "_retained_slot_state",
        "_replay_length",
        "_qkv_ring",
    )
    assert set(retained) <= set(backend.workspace_slot_state)
    execution_rows = RequestSlotLayout(MAX_BS).capacity
    assert execution_rows != POOL_ROWS
    for name in retained:
        assert getattr(backend, name).shape[0] == execution_rows
    # Scan both slot domains, so a retained tensor that loses its workspace
    # declaration is reported as unexported per-slot state.
    _assert_slot_state_complete(
        backend,
        exporter=backend,
        slot_domains={POOL_ROWS, execution_rows},
        workspace_slot_state=backend.workspace_slot_state,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs KDA GPU registration")
def test_kda_recycled_and_restored_slots_start_without_accepted_records():
    """A slot that starts a new owner never replays a previous owner's records.

    Records are keyed by execution slot: request-row events leave them alone,
    and a request's first forward on an execution slot clears its count.
    """
    from dataclasses import replace
    from test.runtime.conftest import make_kimi_pool
    from test.runtime.test_kimi_k3_kda import _backend_config

    from tokenspeed.runtime.layers.attention.backends.state.kda import KdaAttnBackend

    config, spec = _backend_config("cpu")
    config = replace(config, max_bs=MAX_BS, max_resident_requests=MAX_RESIDENT_REQUESTS)
    backend = KdaAttnBackend(
        config,
        spec,
        enable_prefill_graph=False,
        kda_backend="auto",
        writes_state_checkpoints_in_forward=False,
    )
    backend.set_kv_pool(make_kimi_pool("cpu", usable_pages=24))
    backend.preallocate_verify_workspace(MAX_BS, config.speculative_num_draft_tokens)
    # One accepted count and ring state per execution slot, shared by every KDA layer.
    retained_slot_state = backend._retained_slot_state
    counts = backend._replay_length
    assert retained_slot_state.shape == (RequestSlotLayout(MAX_BS).capacity, 2)
    assert counts.shape == (RequestSlotLayout(MAX_BS).capacity, 1)
    retained_slot_state.fill_(5)
    # Request rows 2 and 4 start serving new admissions
    # (RuntimeStates.bind_stop_criteria), and a restore imports no KDA rows.
    backend.reset_request_workspace(torch.tensor([2, 4]), stream=None)
    backend.import_slot_state(
        3, torch.empty(0, dtype=torch.uint8), None, admission_id=9
    )
    assert counts.flatten().tolist() == [5] * counts.shape[0]
    # Their first forwards run on fresh execution slots 1 and 3.
    backend.reset_execution_workspace(torch.tensor([1, 3]), stream=None)
    for slot in range(counts.shape[0]):
        expected = 0 if slot in (1, 3) else 5
        assert retained_slot_state[slot].tolist() == [expected, expected], slot


@pytest.mark.parametrize("cls", SAMPLING_BACKENDS, ids=lambda cls: cls.__name__)
def test_sampling_backend_slot_state_is_complete(cls):
    backend = _sampling_backend(cls)
    _assert_slot_state_complete(backend, exporter=backend, slot_domains={POOL_ROWS})
    # The declared constant pools exist, are per-slot, and really are constant.
    per_slot = _per_slot_tensors(backend, {POOL_ROWS})
    for name in cls.constant_slot_state:
        assert name in per_slot
        assert per_slot[name].abs().sum() == 0
    # Every per-slot thing the rid-flip reset writes is in the image.
    if cls is not GreedySamplingBackend:
        exported = _storage_ids(backend.slot_state_rows(0))
        written = []
        for name, tensor in per_slot.items():
            if name in cls.constant_slot_state:
                continue
            if name in cls.token_derived_slot_state:
                # Derived scratch is neither restored nor changed by admission.
                tensor[2].fill_(197)
                before = tensor.clone()
                backend._reset_slot(2, _sampling_params("r2"))
                assert torch.equal(tensor, before)
                continue
            tensor.fill_(0)
            backend._reset_slot(2, _sampling_params("r2"))
            if tensor[2].abs().sum() != 0:
                written.append(name)
            assert tensor.untyped_storage().data_ptr() in exported, name
        expected = SCATTERED_SLOT_STATE.get(cls, ("_temperature_pool", "_seed_pool"))
        assert set(expected) <= set(written), written


def test_completeness_check_catches_an_unexported_buffer():
    states = _runtime_states(draft_probs=False, trees=False, history=False)
    states.rogue_per_slot = torch.zeros(POOL_ROWS, dtype=torch.int32)
    with pytest.raises(AssertionError, match="rogue_per_slot"):
        _assert_slot_state_complete(states, exporter=states, slot_domains={POOL_ROWS})
    backend = _sampling_backend(TritonFullSamplingBackend)
    backend._rogue_pool = torch.zeros(POOL_ROWS, VOCAB, dtype=torch.int32)
    with pytest.raises(AssertionError, match="_rogue_pool"):
        _assert_slot_state_complete(backend, exporter=backend, slot_domains={POOL_ROWS})


@pytest.mark.parametrize("cls", SAMPLING_BACKENDS[1:], ids=lambda cls: cls.__name__)
def test_sampling_offsets_recompute_after_restore_to_another_slot(cls):
    from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo

    backend = _sampling_backend(cls)
    rid = "offset-restore"
    backend.prepare_step([1], [4], [_sampling_params(rid)], num_tokens_per_req=2)
    frontier = torch.zeros(POOL_ROWS, dtype=torch.int32)
    frontier[4] = 130
    info = SamplingBatchInfo(
        req_pool_indices=torch.tensor([4]),
        valid_cache_lengths=frontier,
        extend_lengths=torch.tensor([895], dtype=torch.int32),
    )
    assert backend._prepare_sampling_offsets(info)[4].item() == 1025
    image = torch.empty(backend.slot_state_bytes(), dtype=torch.uint8)
    backend.export_slot_state(4, image, None, admission_id=1)
    backend._sampling_offsets_pool[8] = -99
    backend.import_slot_state(8, image, None, admission_id=1)
    # RuntimeStates restores the accepted frontier separately. A destination's
    # stale scratch must not affect the position regenerated for the next draw.
    frontier[8] = frontier[4]
    restored = SamplingBatchInfo(
        req_pool_indices=torch.tensor([8]),
        valid_cache_lengths=frontier,
        extend_lengths=torch.tensor([895], dtype=torch.int32),
    )
    assert backend._prepare_sampling_offsets(restored)[8].item() == 1025
    assert frontier[8].item() == 130
    frontier[8] = 1025
    restored.extend_lengths = None
    assert backend._prepare_sampling_offsets(restored)[8].item() == 1026


@pytest.mark.parametrize("cls", SAMPLING_BACKENDS[1:], ids=lambda cls: cls.__name__)
def test_new_admission_replaces_sampling_parameters_and_history(cls):
    backend = _sampling_backend(cls)
    old = _sampling_params("reused", seed=17, logit_bias={"3": 4.0})
    backend.prepare_step([41], [4], [old], num_tokens_per_req=2)
    for row in backend.slot_state_rows(4):
        if row.ndim == 1 and row.dtype == torch.int32:
            row.fill_(7)
    current = _sampling_params(
        "reused",
        seed=123,
        temperature=0.0,
        min_p=0.0,
        frequency_penalty=0.0,
        presence_penalty=0.0,
        repetition_penalty=1.0,
    )
    backend.prepare_step([42], [4], [current], num_tokens_per_req=2)
    fresh = _sampling_backend(cls)
    fresh.prepare_step([42], [4], [current], num_tokens_per_req=2)
    for actual, expected in zip(
        backend.slot_state_rows(4), fresh.slot_state_rows(4), strict=True
    ):
        assert torch.equal(actual, expected)
    if isinstance(backend, (FlashInferSamplingBackend, AscendFullSamplingBackend)):
        assert torch.equal(
            backend._cpu_generator_per_slot[4].get_state(),
            fresh._cpu_generator_per_slot[4].get_state(),
        )


@pytest.mark.parametrize("cls", SAMPLING_BACKENDS[1:], ids=lambda cls: cls.__name__)
@pytest.mark.parametrize("destination", [4, 8])
def test_snapshot_before_new_admissions_first_prepare_omits_previous_payload(
    cls, destination
):
    backend = _sampling_backend(cls)
    backend.prepare_step([41], [4], [_sampling_params("reused", seed=17)])
    image = torch.full((backend.slot_state_bytes(),), 0xEE, dtype=torch.uint8)
    backend.export_slot_state(4, image, None, admission_id=42)
    assert not read_prepared_marker(image)
    assert torch.all(image[PREPARED_MARKER_BYTES:] == 0xEE)
    backend.import_slot_state(destination, image, None, admission_id=42)
    current = _sampling_params("reused", seed=123, temperature=0.3)
    backend.prepare_step([42], [destination], [current])
    fresh = _sampling_backend(cls)
    fresh.prepare_step([42], [destination], [current])
    for actual, expected in zip(
        backend.slot_state_rows(destination),
        fresh.slot_state_rows(destination),
        strict=True,
    ):
        assert torch.equal(actual, expected)
    if isinstance(backend, (FlashInferSamplingBackend, AscendFullSamplingBackend)):
        assert torch.equal(
            backend._cpu_generator_per_slot[destination].get_state(),
            fresh._cpu_generator_per_slot[destination].get_state(),
        )


def _v41_confidence_drafter(monkeypatch):
    from test.runtime.test_deepseek_v41_dspark import _draft_config
    from test.runtime.test_deepseek_v41_model import _loader_model, _mapping, _quant

    from tokenspeed.runtime.execution.drafter.deepseek_v41_dspark import (
        DeepseekV41DSpark,
    )
    from tokenspeed.runtime.models.deepseek_v41_dspark import (
        DeepseekV41ForCausalLMDSpark,
    )
    from tokenspeed.runtime.utils.env import global_server_args_dict

    config = _draft_config()
    _loader_model(monkeypatch, config, 0, "cpu")
    mapping = _mapping(0, 4, 4)
    model = DeepseekV41ForCausalLMDSpark(
        SimpleNamespace(text_config=config), mapping, _quant()
    )
    monkeypatch.setitem(global_server_args_dict, "enable_dsv41_adaptive_dspark", True)
    states = RuntimeStates(
        MAX_REQ_POOL_SIZE, config.vocab_size, config.vocab_size, 6, device="cpu"
    )
    return DeepseekV41DSpark(
        spec_num_tokens=6,
        spec_num_steps=5,
        draft_model_runner=SimpleNamespace(model=model, mapping=mapping, device="cpu"),
        attn_backend=None,
        token_to_kv_pool=None,
        runtime_states=states,
        input_buffers=_input_buffers(),
        vocab_size=config.vocab_size,
    )


def test_v41_confidence_slot_state_is_complete(monkeypatch):
    drafter = _v41_confidence_drafter(monkeypatch)
    _assert_slot_state_complete(drafter, exporter=drafter, slot_domains={POOL_ROWS})


def _dflash2_domino_drafter(monkeypatch):
    """A Domino drafter built by its own constructor over a stand-in for the
    DFlash base it extends."""
    from test.runtime.test_dflash2_domino import _build_draft, _v2_config

    from tokenspeed.runtime.execution.drafter.dflash import DFlash
    from tokenspeed.runtime.execution.drafter.dflash2_domino import DFlash2Domino

    draft = _build_draft(_v2_config())
    draft.mapping = SimpleNamespace(attn=SimpleNamespace(dp_size=1))
    draft.set_block_size = lambda block_size: None

    def base_init(self, *, spec_num_tokens, runtime_states, input_buffers, **_):
        self._adaptive_enabled = False
        self.spec_num_tokens = self.verify_width = spec_num_tokens
        self.draft_query_width = spec_num_tokens
        self.model, self.device = draft, torch.device("cpu")
        self.runtime_states, self.input_buffers = runtime_states, input_buffers

    monkeypatch.setattr(DFlash, "__init__", base_init)
    return DFlash2Domino(
        spec_num_tokens=SPEC_TOKENS,
        spec_num_steps=SPEC_TOKENS - 1,
        runtime_states=_runtime_states(draft_probs=False, trees=False, history=False),
        input_buffers=_input_buffers(),
    )


def test_dflash2_domino_slot_state_is_complete(monkeypatch):
    drafter = _dflash2_domino_drafter(monkeypatch)
    _assert_slot_state_complete(drafter, exporter=drafter, slot_domains={POOL_ROWS})


def _gdn_pending():
    from tokenspeed.runtime.layers.attention.backends.state.gdn_pending import (
        GdnPendingState,
    )

    return GdnPendingState(
        torch.empty(2, MAX_BS * 4, 128 + 2 * 128 + 4, dtype=torch.bfloat16),
        torch.zeros(2, 2, 2),
        request_slot_count=POOL_ROWS,
        verify_width=4,
        geometry=(1, 2, 128, 128),
        state_dtype=torch.bfloat16,
        state_addresses=torch.zeros(2, dtype=torch.uint64),
        state_row_strides=torch.full((2,), 2 * 128 * 128, dtype=torch.int64),
        rows_aligned=True,
        group_indices=torch.zeros(2, dtype=torch.int64),
    )


def test_gdn_pending_metadata_is_complete_and_snapshots_require_materialization():
    owner = _gdn_pending()
    _assert_slot_state_complete(
        owner, exporter=owner, slot_domains={POOL_ROWS, MAX_BS + 2}
    )
    owner.records[3] = torch.tensor([7, -1, 100, -1])
    layout = SlotStateLayout([owner])
    image = torch.empty(layout.nbytes, dtype=torch.uint8)
    layout.export(3, image, None, admission_id=1)
    layout.import_(6, image, None, admission_id=1)
    assert torch.equal(owner.records[3], owner.records[6])
    owner.records[3, 1] = 0
    with pytest.raises(RuntimeError, match="must be materialized"):
        layout.export(3, image, None, admission_id=1)


class _V41SlotOp:
    """Minimal forward-op stand-in exposing scheduler block-table views."""

    def __init__(self, slots, windows, spans) -> None:
        self.request_pool_indices = slots
        self._windows = windows
        self._spans = spans

    def block_table_windows(self):
        return self._windows

    def block_table_spans(self):
        return self._spans


def test_deepseek_v41_slot_tables_slot_state_is_complete_and_invalidates_on_import():
    """Verify V4.1 slot tables pass completeness and invalidate on import."""
    from test.runtime.test_deepseek_v41_cache import R1, R2, _backend

    backend = _backend("cpu", MAX_BS)
    backend.init_incremental_slot_tables(POOL_ROWS)
    discovered = _per_slot_tensors(backend, {POOL_ROWS})
    assert f"_slot_block_tables[{R1}]" in discovered
    assert f"_slot_block_tables[{R2}]" in discovered
    _assert_slot_state_complete(backend, exporter=backend, slot_domains={POOL_ROWS})
    assert backend.slot_state_bytes() == 0

    op1 = _V41SlotOp(
        slots=[3],
        windows={
            R1: (np.array([[10, 11, 12]], dtype=np.int32), 3),
            R2: (np.array([[20, 21]], dtype=np.int32), 2),
        },
        spans={
            R1: np.array([[0, 3]], dtype=np.int32),
            R2: np.array([[0, 2]], dtype=np.int32),
        },
    )
    st1 = backend.prepare_incremental_decode_tables(op1, [77])
    assert st1[R1].slot_table[3, :3].tolist() == [10, 11, 12]
    assert st1[R2].slot_table[3, :2].tolist() == [20, 21]

    # Retraction restore into the same slot with the same admission_id must
    # invalidate cached host mirrors so replaced interior pages re-upload.
    empty_image = torch.empty((0,), dtype=torch.uint8)
    backend.import_slot_state(3, empty_image, None, admission_id=77)
    op2 = _V41SlotOp(
        slots=[3],
        windows={
            R1: (np.array([[10, 99, 12]], dtype=np.int32), 3),
            R2: (np.array([[20, 88]], dtype=np.int32), 2),
        },
        spans={
            R1: np.array([[0, 3]], dtype=np.int32),
            R2: np.array([[0, 2]], dtype=np.int32),
        },
    )
    st2 = backend.prepare_incremental_decode_tables(op2, [77])
    assert st2[R1].slot_table[3, :3].tolist() == [10, 99, 12]
    assert st2[R2].slot_table[3, :2].tolist() == [20, 88]


def test_cache_group_router_slot_tables_slot_state_is_complete_and_invalidates_on_import():
    """Verify CacheGroupRouter slot tables pass completeness and invalidate on import."""
    from tokenspeed.runtime.layers.attention.backends.paged.cache_group_geometry import (
        learn_cache_group_geometry,
    )
    from tokenspeed.runtime.layers.attention.backends.paged.router import (
        CacheGroupRouter,
    )
    from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import (
        CacheGroupSpec,
    )

    class _MinimalLeaf:
        def __init__(self, page_size: int, max_num_pages: int) -> None:
            self.kernel_page_size = page_size
            self.max_num_pages = max_num_pages
            self.decode_seq_lens_floor = 1

        def init_cuda_graph_state(self, max_bs: int) -> None:
            del max_bs

        def decode_buffer_targets(self, bs: int):
            del bs
            return None

    class _MinimalPool:
        def atom_pages_per_block(self, gid: str, page_size: int, *, write_slot_dtype):
            del write_slot_dtype
            return 4 // page_size

    router = CacheGroupRouter(
        lambda gid, gran: _MinimalLeaf(4, 16),
        is_draft=False,
        spec_num_tokens=1,
        device="cpu",
        consumed_group_ids=None,
    )
    geometry = learn_cache_group_geometry(
        (
            CacheGroupSpec(
                group_id="full_attention",
                attn_kind="full_history",
                rows_per_page=4,
                entry_stride_tokens=1,
                sliding_window_tokens=None,
                shard_count=1,
                replayable=False,
            ),
            CacheGroupSpec(
                group_id="sliding_attention",
                attn_kind="sliding_window",
                rows_per_page=4,
                entry_stride_tokens=1,
                sliding_window_tokens=16,
                shard_count=1,
                replayable=True,
            ),
        )
    )
    router.bind(
        geometry,
        {
            "full_attention": _MinimalLeaf(4, 16),
            "sliding_attention": _MinimalLeaf(2, 32),
        },
    )
    router.cache_pool = _MinimalPool()
    router.init_cuda_graph_state(MAX_BS, incremental_slot_count=POOL_ROWS)

    discovered = _per_slot_tensors(router, {POOL_ROWS})
    assert "_slot_block_tables" in discovered
    _assert_slot_state_complete(router, exporter=router, slot_domains={POOL_ROWS})
    assert router.slot_state_bytes() == 0

    op1 = _V41SlotOp(
        slots=[3],
        windows={
            "full_attention": (np.array([[10, 11, 12, 13]], dtype=np.int32), 4),
            "sliding_attention": (np.array([[20, 21, 22]], dtype=np.int32), 3),
        },
        spans={
            "full_attention": np.array([[0, 4]], dtype=np.int32),
            "sliding_attention": np.array([[0, 3]], dtype=np.int32),
        },
    )
    st1 = router.prepare_incremental_decode_tables(op1, [77])
    assert st1["full_attention"].slot_table[3, :4].tolist() == [10, 11, 12, 13]
    assert st1["sliding_attention"].slot_table[3, :3].tolist() == [20, 21, 22]

    # Retraction restore into the same slot with the same admission_id must
    # invalidate cached host mirrors so replaced interior pages re-upload and
    # shrunk tail columns are cleared to zero.
    empty_image = torch.empty((0,), dtype=torch.uint8)
    router.import_slot_state(3, empty_image, None, admission_id=77)
    op2 = _V41SlotOp(
        slots=[3],
        windows={
            "full_attention": (np.array([[10, 99]], dtype=np.int32), 2),
            "sliding_attention": (np.array([[20, 88]], dtype=np.int32), 2),
        },
        spans={
            "full_attention": np.array([[0, 2]], dtype=np.int32),
            "sliding_attention": np.array([[0, 2]], dtype=np.int32),
        },
    )
    st2 = router.prepare_incremental_decode_tables(op2, [77])
    assert st2["full_attention"].slot_table[3, :4].tolist() == [10, 99, 0, 0]
    assert st2["sliding_attention"].slot_table[3, :3].tolist() == [20, 88, 0]


def test_mamba_slot_state_tables_slot_state_is_complete_and_invalidates_on_import():
    """Verify MambaAttnBackend slot state tables pass completeness and invalidate on import."""
    from test.runtime.test_gdn_state_paging import _ContractPool, _mamba_config_pair

    from tokenspeed.runtime.layers.attention.backends.state.mamba import (
        MambaAttnBackend,
    )

    conv = torch.zeros((16, 12, 3), dtype=torch.bfloat16)
    ssm = torch.zeros((16, 2, 4, 4), dtype=torch.float32)
    pool = _ContractPool({0: ("linear_attention", conv, ssm)})
    config, spec = _mamba_config_pair(
        torch, heads=2, head_dim=4, spec_tokens=1, max_bs=MAX_BS, device="cpu"
    )
    backend = MambaAttnBackend(config, spec)
    backend.set_kv_pool(pool)
    backend.init_cuda_graph_state(MAX_BS, incremental_slot_count=POOL_ROWS)

    discovered = _per_slot_tensors(backend, {POOL_ROWS})
    assert "_slot_state_tables" in discovered
    _assert_slot_state_complete(backend, exporter=backend, slot_domains={POOL_ROWS})
    assert backend.slot_state_bytes() == 0

    op1 = _V41SlotOp(
        slots=[3],
        windows={"linear_attention": (np.array([[10, 11]], dtype=np.int32), 2)},
        spans={"linear_attention": np.array([[0, 2]], dtype=np.int32)},
    )
    st1 = backend.prepare_incremental_decode_tables(op1, [77])
    assert st1["linear_attention"].slot_table[3].tolist() == [10, 11]

    # Retraction restore into the same slot with the same admission_id must
    # invalidate cached host mirrors so restored state blocks re-upload.
    empty_image = torch.empty((0,), dtype=torch.uint8)
    backend.import_slot_state(3, empty_image, None, admission_id=77)
    op2 = _V41SlotOp(
        slots=[3],
        windows={"linear_attention": (np.array([[0, 15]], dtype=np.int32), 2)},
        spans={"linear_attention": np.array([[0, 2]], dtype=np.int32)},
    )
    st2 = backend.prepare_incremental_decode_tables(op2, [77])
    assert st2["linear_attention"].slot_table[3].tolist() == [0, 15]


def test_qwen4_exp_ple_slot_state_is_complete_and_invalidates_on_import():
    """Verify Qwen4ExpPLEBackend slot tables pass completeness and invalidate on import."""
    from test.runtime.test_qwen4_exp_ple_backend import _make_backend

    from tokenspeed.runtime.layers.attention.kv_cache.qwen4_exp import (
        QWEN4_EXP_PLE_CACHE_GROUP,
    )

    backend = _make_backend(1, False, "cpu")
    backend.init_cuda_graph_state(MAX_BS, incremental_slot_count=POOL_ROWS)

    discovered = _per_slot_tensors(backend, {POOL_ROWS})
    assert "_slot_state_tables" in discovered
    _assert_slot_state_complete(backend, exporter=backend, slot_domains={POOL_ROWS})
    assert backend.slot_state_bytes() == 0

    op1 = _V41SlotOp(
        slots=[3],
        windows={QWEN4_EXP_PLE_CACHE_GROUP: (np.array([[10, 11]], dtype=np.int32), 2)},
        spans={QWEN4_EXP_PLE_CACHE_GROUP: np.array([[0, 2]], dtype=np.int32)},
    )
    st1 = backend.prepare_incremental_decode_tables(op1, [77])
    assert st1[QWEN4_EXP_PLE_CACHE_GROUP].slot_table[3].tolist() == [10, 11]

    # Retraction restore into the same slot with the same admission_id must
    # invalidate cached host mirrors so restored PLE state blocks re-upload.
    empty_image = torch.empty((0,), dtype=torch.uint8)
    backend.import_slot_state(3, empty_image, None, admission_id=77)
    op2 = _V41SlotOp(
        slots=[3],
        windows={QWEN4_EXP_PLE_CACHE_GROUP: (np.array([[0, 15]], dtype=np.int32), 2)},
        spans={QWEN4_EXP_PLE_CACHE_GROUP: np.array([[0, 2]], dtype=np.int32)},
    )
    st2 = backend.prepare_incremental_decode_tables(op2, [77])
    assert st2[QWEN4_EXP_PLE_CACHE_GROUP].slot_table[3].tolist() == [0, 15]


def test_qsa_indexer_slot_state_is_complete_and_invalidates_on_import():
    """Verify QSAIndexerBackend slot tables pass completeness and invalidate on import."""
    from test.runtime.test_qsa_backend import _qsa_config, _qsa_pool, _root_with_indexer

    from tokenspeed.runtime.layers.attention.kv_cache.qwen4_exp import (
        QWEN4_EXP_QSA_CACHE_GROUP,
        QWEN4_EXP_QSA_RECENT_CACHE_GROUP,
    )

    pool = _qsa_pool(device="cpu", layer_offset=0)
    root, indexer = _root_with_indexer(
        _qsa_config(max_bs=MAX_BS, is_draft=False, device="cpu"), pool
    )
    root.init_cuda_graph_state(MAX_BS, incremental_slot_count=POOL_ROWS)

    discovered = _per_slot_tensors(indexer, {POOL_ROWS})
    assert "_slot_block_tables" in discovered
    for owner in root.slot_state_exporters():
        _assert_slot_state_complete(owner, exporter=owner, slot_domains={POOL_ROWS})
    assert indexer.slot_state_bytes() == 0

    op1 = _V41SlotOp(
        slots=[3],
        windows={
            QWEN4_EXP_QSA_CACHE_GROUP: (np.array([[10, 11, 12]], dtype=np.int32), 3),
            QWEN4_EXP_QSA_RECENT_CACHE_GROUP: (
                np.array([[20, 21, 22]], dtype=np.int32),
                3,
            ),
        },
        spans={
            QWEN4_EXP_QSA_CACHE_GROUP: np.array([[0, 3]], dtype=np.int32),
            QWEN4_EXP_QSA_RECENT_CACHE_GROUP: np.array([[0, 3]], dtype=np.int32),
        },
    )
    st1 = indexer.prepare_incremental_decode_tables(op1, [77])
    assert st1[QWEN4_EXP_QSA_CACHE_GROUP].slot_table[3, :3].tolist() == [10, 11, 12]
    assert st1[QWEN4_EXP_QSA_RECENT_CACHE_GROUP].slot_table[3, :3].tolist() == [
        20,
        21,
        22,
    ]

    # Retraction restore into the same slot with the same admission_id must
    # invalidate mirrors while preserving dirty bounds so shrunk tails clear.
    empty_image = torch.empty((0,), dtype=torch.uint8)
    indexer.import_slot_state(3, empty_image, None, admission_id=77)
    op2 = _V41SlotOp(
        slots=[3],
        windows={
            QWEN4_EXP_QSA_CACHE_GROUP: (np.array([[10, 99]], dtype=np.int32), 2),
            QWEN4_EXP_QSA_RECENT_CACHE_GROUP: (np.array([[0, 88]], dtype=np.int32), 2),
        },
        spans={
            QWEN4_EXP_QSA_CACHE_GROUP: np.array([[0, 2]], dtype=np.int32),
            QWEN4_EXP_QSA_RECENT_CACHE_GROUP: np.array([[1, 2]], dtype=np.int32),
        },
    )
    st2 = indexer.prepare_incremental_decode_tables(op2, [77])
    assert st2[QWEN4_EXP_QSA_CACHE_GROUP].slot_table[3, :3].tolist() == [10, 99, 0]
    assert st2[QWEN4_EXP_QSA_RECENT_CACHE_GROUP].slot_table[3, :3].tolist() == [
        0,
        88,
        0,
    ]
