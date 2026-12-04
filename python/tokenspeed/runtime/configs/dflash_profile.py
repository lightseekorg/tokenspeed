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

"""DFlash checkpoint facts, independent of the draft execution implementation."""

from tokenspeed_kernel.import_ref import ImportRef

from tokenspeed.runtime.configs.model_profile import ModelProfile

configure_mha_attention = ImportRef(
    "tokenspeed.runtime.configs.model_config", "configure_mha_attention"
)
configure_mla_attention = ImportRef(
    "tokenspeed.runtime.configs.model_config", "configure_mla_attention"
)


def _is_dflash_mla_config(hf_config) -> bool:
    """Whether the checkpoint asks for the MLA parameterization.

    Reads both ``dflash_config.attention_mode`` (DFlash2's spelling) and
    ``attention_method``, so a profiled draft configures the attention it would
    have been given without a profile.
    """
    dflash_config = getattr(hf_config, "dflash_config", None)
    if isinstance(dflash_config, dict) and dflash_config.get("attention_mode"):
        return str(dflash_config["attention_mode"]).lower() == "mla"
    method = str(getattr(hf_config, "attention_method", "") or "").lower()
    return method.replace("-", "_").endswith("mla")


def dflash_model_profile(hf_config) -> ModelProfile:
    """The draft's family facts, including its verified numerics.

    ``cache_family`` stays None: a DFlash draft's layout is its attention
    config's, and the same draft serves targets of different families -- an
    ordinary MHA view under an ordinary target, the target's own recipe
    under a custom family. Naming a family here would contradict a custom
    target family and be refused.

    The draft is listed under ``rl-bitwise``: it builds from the host's
    standard layers, owns no MoE, returns hidden states with
    ``next_token_logits=None`` (so the Megatron-order vocabulary fold is not
    on its path), and under attention DP reduces nothing of its own
    (``Mapping.replicated_for_draft``, ``DFlash._replicate_head_over_attention_dp``).
    At attention DP 1 it keeps the target's dense layout, so its MLP
    all-reduces each layer through the envelope's batch-invariant
    collectives, as the target's ``down_proj`` does. Three limits, none a
    property of this class:

    * The teacher-forced trainer-dump comparison (``docs/design/numerics.md``,
      Acceptance) has not been run for a DFlash deployment: this is
      development acceptance, not a trainer-alignment certification.
    * Under ``--speculative-num-steps`` above 1 the verify is multi-token,
      whose cache/scheduling invariance the envelope does not establish.
    * A verify width the batch-invariant attention leaves do not cover cannot
      meet the envelope whatever this listing says; a decode core planned
      without ``batch_invariant`` is outside it.
    """
    return ModelProfile(
        # Mirrors what ModelConfig derives for an unprofiled DFlash draft:
        # MLA when the checkpoint asks for it, else the MHA default.
        configure_attention=(
            configure_mla_attention
            if _is_dflash_mla_config(hf_config)
            else configure_mha_attention
        ),
        cache_family=None,
        linear_attention=None,
        default_attention_backend=None,
        request_token_history=False,
        is_multimodal=False,
        tokenizer_kwargs={},
        attention_instances_per_layer=1,
        numerics_envelopes=frozenset({"auto", "rl-bitwise"}),
        # None: the draft takes the ordinary construction path, which
        # ``configure_attention`` above has already shaped. A factory here
        # would have to rebuild the whole AttnConfig, and registry.py only
        # calls one when it is not None.
        create_attention_config=None,
    )
