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

"""Graph-safe causal proposal calibration and exact prefix allocation."""

import torch


def proposal_features(q_max, q_sel, excl_mass, has_q):
    """Peak odds and strictly previous-position surprise; no acceptance draws."""
    mask = has_q[:, None] if has_q.ndim == 1 else has_q
    comp = torch.maximum(excl_mass, (1 - q_max).clamp_min(0)).clamp_min(1e-4)
    feature = torch.where(mask, (q_max.clamp_min(1e-4) / comp).log().clamp(-7, 7), 0.62)
    raw = torch.where(
        mask & (q_sel > 0),
        (q_max / q_sel.clamp_min(1e-12)).clamp_min(1).log().clamp(0, 20),
        0.0,
    )
    surprise = torch.cat((torch.zeros_like(raw[:, :1]), raw[:, :-1]), dim=1)
    return feature, surprise


def observed_labels(has_q, ended, accepted, qlens, width):
    """accepted includes the correction/bonus; shortened boundaries are censored."""
    k = torch.arange(width, device=accepted.device)[None, :]
    valid = has_q[:, None] if has_q.ndim == 1 else has_q
    observed = (
        valid & ~ended[:, None] & (k < accepted[:, None]) & (k < qlens[:, None] - 1)
    )
    return observed, (k < accepted[:, None] - 1).float()


def prefix_lengths(
    pred_a, active, capacity, force_full_width=None, *, protect_first_draft=False
):
    """Exact top-M survival, stable ties by smaller position then request."""
    bs, width = pred_a.shape
    survival = pred_a.clamp(1e-5, 1 - 1e-4).cumprod(1)
    if protect_first_draft:
        # Priority 2..3 for first drafts, preserving the stable order within the tier.
        survival[:, 0].add_(2.0)
    if force_full_width is not None:
        # select_partial checks anchors + forced * width on every rank.
        # Rank reserved proposals above all survival probabilities, then
        # reuse the native stable sort. Inactive padding is still excluded.
        survival = survival.masked_fill(force_full_width[:, None], 4.0)
    values = survival.masked_fill(~active[:, None], -1).T.flatten()
    order = torch.argsort(values, descending=True, stable=True)
    ranks = torch.empty_like(order)
    ranks.scatter_(0, order, torch.arange(order.numel(), device=order.device))
    budget = (capacity - active.sum()).clamp(0, bs * width)
    chosen = (ranks.view(width, bs).T < budget) & active[:, None]
    return active.long() + chosen.sum(1)


def write_prefix_layout(qlens, layout):
    """Publish CSR in place, including zero source indices for graph tail padding."""
    starts = layout.query_start_loc
    starts[0].zero_()
    torch.cumsum(qlens, 0, out=starts[1:])
    rows = torch.arange(layout.query_capacity, device=starts.device)
    owner = torch.searchsorted(starts[1:], rows, right=True).clamp_max(
        qlens.numel() - 1
    )
    layout.live_rows.copy_(rows < starts[-1])
    layout.source_rows.copy_(
        torch.where(
            layout.live_rows, owner * layout.candidate_width + rows - starts[owner], 0
        )
    )
    if layout.scatter_rows is not None:
        columns = torch.arange(layout.candidate_width, device=starts.device)
        inverse = starts[:-1, None] + columns[None, :]
        layout.scatter_rows.copy_(
            inverse.flatten().clamp_max(layout.query_capacity - 1)
        )


class OnlineVerifyCalibration:
    """Windowed Fisher scoring with two shared slopes and per-position intercepts.

    Construct inside the runtime_states memory-saver region. Batch scratch is
    transient; persistent prediction buffers are overwritten before each verify.
    """

    def __init__(self, max_bs, width, device):
        k = width - 1
        self.params = torch.full((k + 2,), -0.2, device=device, dtype=torch.float32)
        self.params[0] = 0.5
        self.params[1] = 0.0
        self.info = torch.zeros((k, 6), dtype=torch.float32, device=device)
        self.grad = torch.zeros((k, 3), dtype=torch.float32, device=device)
        self.counts = torch.zeros(k, dtype=torch.float32, device=device)
        self.surprise_counts = torch.zeros(k, dtype=torch.float32, device=device)
        self.steps_since_refit = torch.zeros((), dtype=torch.int64, device=device)
        self.features = torch.zeros((max_bs, k), dtype=torch.float32, device=device)
        self.surprise = torch.zeros_like(self.features)
        self.pred_a = torch.zeros_like(self.features)
        self.logits = torch.zeros_like(self.features)
        self.has_q = torch.zeros(max_bs, dtype=torch.bool, device=device)
        self.position_has_q = torch.zeros((max_bs, k), dtype=torch.bool, device=device)

    def observation_state(self):
        """Tensors mutated by observe_step, including a possible refit."""
        return (
            self.params,
            self.info,
            self.grad,
            self.counts,
            self.surprise_counts,
            self.steps_since_refit,
        )

    def discard_observations(self):
        """Start a fresh fitting window without replacing captured buffers."""
        self.has_q.zero_()
        self.position_has_q.zero_()
        self.info.zero_()
        self.grad.zero_()
        self.counts.zero_()
        self.surprise_counts.zero_()
        self.steps_since_refit.zero_()

    def predict(self, feature, surprise, has_q):
        bs = feature.shape[0]
        logits = (
            self.params[0] * feature + self.params[1] * surprise + self.params[None, 2:]
        )
        if has_q.ndim == 1:
            pos_valid = has_q[:, None]
            row_has_q = has_q
        else:
            pos_valid = has_q
            # A missing later proposal must not censor earlier observations.
            row_has_q = has_q.all(1)
        # Only positions without a valid proposal law through that step use the
        # conservative 1.0 fallback; earlier valid positions stay strictly causal.
        pred_a = logits.sigmoid().masked_fill(~pos_valid, 1.0)
        self.features[:bs].copy_(feature)
        self.surprise[:bs].copy_(surprise)
        self.logits[:bs].copy_(logits)
        self.pred_a[:bs].copy_(pred_a)
        self.position_has_q[:bs].copy_(
            pos_valid.expand(-1, self.position_has_q.shape[1])
        )
        self.has_q[:bs].copy_(row_has_q)
        return self.pred_a[:bs]

    def feedback_logits(self, bs: int) -> torch.Tensor:
        """Return calibrated logits for rows with a valid proposal law, NaN otherwise."""
        return self.logits[:bs].masked_fill(~self.has_q[:bs, None], float("nan"))

    def observe_step(self, accepted, ended, qlens):
        bs = accepted.numel()
        f, e, p = self.features[:bs], self.surprise[:bs], self.pred_a[:bs]
        observed, label = observed_labels(
            self.position_has_q[:bs], ended, accepted, qlens, f.shape[1]
        )
        obs = observed.float()
        w = obs * p * (1 - p)
        resid = obs * (label - p)
        self.info.add_(
            torch.stack((w * f * f, w * f, w, w * f * e, w * e * e, w * e), dim=-1).sum(
                0
            )
        )
        self.grad.add_(torch.stack((resid * f, resid, resid * e), dim=-1).sum(0))
        self.counts.add_(obs.sum(0))
        self.surprise_counts.add_((observed & (e > 0)).float().sum(0))
        self.steps_since_refit.add_(observed.any().long())
        self.refit()

    def refit(self):
        a0, b, c0, a01, a11, b1 = self.info.unbind(1)
        g0, g1, ge = self.grad.unbind(1)
        c = c0 + 1.0
        m00 = a0.sum() + 1.0 - (b * b / c).sum()
        m01 = (a01 - b * b1 / c).sum()
        m11 = (a11 - b1 * b1 / c).sum() + 1.0
        v0 = g0.sum() - (b * g1 / c).sum()
        v1 = (ge - b1 * g1 / c).sum()
        det = m00 * m11 - m01 * m01
        due = self.steps_since_refit >= 32
        valid = due & (det > 1e-12) & torch.isfinite(det)
        denom = torch.where(valid, det, 1.0)
        n, ne = self.counts.sum(), self.surprise_counts.sum()
        sw = ((m11 * v0 - m01 * v1) / denom * n / (n + 50)).clamp(-0.25, 0.25)
        se = ((m00 * v1 - m01 * v0) / denom * ne / (ne + 50)).clamp(-0.25, 0.25)
        sw = torch.where(self.params[0] + sw >= 0, sw, 0.0)
        sb = ((g1 - b * sw - b1 * se) / c * self.counts / (self.counts + 50)).clamp(
            -0.25, 0.25
        )
        step = torch.cat((sw[None], se[None], sb))
        self.params.add_(torch.where(valid & torch.isfinite(step), step, 0.0))
        # Nonoverlapping 32-step windows bound Fisher magnitudes and forget drift.
        self.info.masked_fill_(due, 0)
        self.grad.masked_fill_(due, 0)
        self.counts.masked_fill_(due, 0)
        self.surprise_counts.masked_fill_(due, 0)
        self.steps_since_refit.masked_fill_(due, 0)
