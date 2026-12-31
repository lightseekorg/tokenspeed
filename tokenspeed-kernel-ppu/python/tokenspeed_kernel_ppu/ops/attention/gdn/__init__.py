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


def _check_deferred_chain(
    pending,
    platform,
    *,
    num_householder,
    decay_lower_bound,
    disable_state_update,
    intermediate_states_buffer,
    output_state_indices,
    output_state,
    tree_ancestors,
    replay_payload,
):
    # Named overrides bypass the registry's platform and trait checks.
    if (
        not platform.is_ppu
        or pending is None
        or num_householder != 1
        or decay_lower_bound is not None
        or not disable_state_update
        or intermediate_states_buffer is not None
        or output_state_indices is not None
        or output_state is not None
        or tree_ancestors is not None
        or replay_payload is not None
    ):
        raise ValueError("deferred replay requires an output-only PPU chain")


def verify_deferred_chain(
    q,
    k,
    v,
    *,
    current_platform,
    hgcc,
    is_warming_up,
    A_log,
    a,
    dt_bias,
    b,
    initial_state,
    initial_state_indices,
    scale,
    use_qk_l2norm,
    pending_replay=None,
    **controls,
):
    """Validate named overrides before invoking the selected replay implementation."""
    platform = current_platform()
    _check_deferred_chain(pending_replay, platform, **controls)
    if hgcc:
        if not use_qk_l2norm:
            raise ValueError("HGCC deferred replay requires QK normalization")
        from tokenspeed_kernel_ppu.ops.attention.gdn.hgcc_verify import (
            launch_hgcc_verify,
        )

        return launch_hgcc_verify(
            q,
            k,
            v,
            a,
            b,
            A_log,
            dt_bias,
            initial_state,
            initial_state_indices,
            pending_replay,
            scale,
            platform,
        )

    from tokenspeed_kernel_ppu.ops.attention.gdn.deferred_verify import (
        launch_gdn_deferred_verify,
    )

    return launch_gdn_deferred_verify(
        q,
        k,
        v,
        pending=pending_replay,
        sm_count=platform.sm_count,
        warmup=is_warming_up(),
        A_log=A_log,
        a=a,
        dt_bias=dt_bias,
        b=b,
        initial_state=initial_state,
        initial_state_indices=initial_state_indices,
        scale=scale,
        use_qk_l2norm=use_qk_l2norm,
    )
