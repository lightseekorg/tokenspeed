"""Optional adapters to installed TokenSpeed kernels, with no server or weights."""

from tools.adapters import filtered, tensor
from tools.problems import M, entries, width


def _chain(q, x, device, api, cuda):
    import torch

    chain = q["chain"]
    n = 1 + len(chain)

    def row(w):
        return tensor(w, device, "fp32")

    def allocate(shape):
        return torch.full(shape, -1, dtype=torch.int32, device=device)

    targets = torch.stack([row(s["p"]) for s in chain] + [x])[None]
    proposals = torch.tensor(
        [[0] + [s["draft"] for s in chain]], device=device, dtype=torch.int32
    )
    coins = (
        torch.tensor(
            [[s["coin"] for s in chain] + [1]], device=device, dtype=torch.float32
        )
        / M
    )
    final = torch.tensor(q["coins"], device=device, dtype=torch.float32) / M
    ids, indices, length = allocate((n,)), allocate((1, n)), allocate((1,))
    args = ids, indices, length, proposals, coins, final, targets
    if cuda:
        use = q["kind"] == "reject"
        draft = torch.stack([row(s["q"]) for s in chain] + [x])[None] if use else None
        tiled = api._can_use_triton_chain_verify(*args, draft, 1.0, 1.0, use, 1.0, None)
        api.chain_speculative_sampling_target_only(
            *args,
            draft,
            threshold_single=1.0,
            threshold_acc=1.0,
            deterministic=True,
            enable_pdl=False,
            use_draft_prob=use,
            reject_draft_prob_threshold=1.0,
        )
        route = "triton.chain" if tiled else "cuda.chain"
    else:
        ws = api.SamplingWorkspace.create(n, x.numel(), device)
        api.chain_speculative_sampling_target_only(
            *args, ws, threshold_single=1.0, threshold_acc=1.0
        )
        route = "ascend.target"
    count = int(length.item()) + 1
    if not 1 <= count <= n or indices[0, :count].tolist() != list(range(count)):
        raise ValueError("kernel returned invalid chain length or accepted positions")
    return {"ids": ids[:count].tolist(), "mass": [], "route": route}


def _gumbel_counts(q, device, seed):
    import torch
    from tokenspeed_kernel.ops.sampling.triton.gumbel import (
        gumbel_sample_from_pools,
        gumbel_scratch_shape,
    )

    active = list(entries(q["weights"]))
    v = width(q["weights"])
    n = q["param"]
    size = min(n, 4096, max(1, (1 << 22) // v))
    logits = torch.full((size, v), -torch.inf, dtype=torch.float32, device=device)
    indices = torch.tensor([i for i, _ in active], device=device)
    logits[:, indices] = torch.tensor(
        [w for _, w in active], device=device, dtype=torch.float32
    ).log()
    slots = torch.arange(size, dtype=torch.int32, device=device)
    temps = torch.ones(size, device=device)
    seeds = torch.full((size,), seed, dtype=torch.int64, device=device)
    offsets = torch.arange(size, dtype=torch.int64, device=device)
    shape = gumbel_scratch_shape(size, v)
    ids = torch.empty(shape, dtype=torch.int32, device=device)
    scores = torch.empty(shape, dtype=torch.float32, device=device)
    out = torch.empty_like(slots)
    counts = torch.zeros(len(active), device=device, dtype=torch.int64)
    for start in range(0, n, size):
        live = min(n - start, size)
        tokens = gumbel_sample_from_pools(
            logits[:live],
            slots[:live],
            temps,
            seeds,
            offsets,
            ids[:live],
            scores[:live],
            out[:live],
        )
        counts += (tokens[:, None] == indices[None, :]).sum(0)
        offsets.add_(size)
    hist = counts.tolist()
    return {
        "ids": [*hist, n - sum(hist)],
        "mass": [],
        "route": "triton.gumbel_sample_from_pools",
    }


def tokenspeed(q, *, device, dtype, seed):
    """Use an installed TokenSpeed kernel. Unsupported combinations fail explicitly."""
    import torch

    kind = q["kind"]
    platform = torch.device(device).type
    is_cuda = platform == "cuda" and torch.version.hip is None
    if is_cuda:
        from tokenspeed_kernel.ops.sampling import cuda as api
        from tokenspeed_kernel.ops.sampling import triton

        if kind == "counts":
            return _gumbel_counts(q, device, seed)
    elif platform == "npu":
        from tokenspeed_kernel.ops.sampling import ascend as api
    else:
        raise ValueError("this adapter supports NVIDIA CUDA and Ascend")
    if kind in ("gumbel", "counts") or (kind == "reject" and not is_cuda):
        raise ValueError(f"{kind} cannot be injected on this route")
    logits = kind.startswith("logit_")
    op = kind.removeprefix("logit_")
    if not logits and dtype != "fp32":
        raise ValueError("the probability interface requires fp32")
    x = tensor(q["weights"], device, dtype, logits=logits)
    routes = []
    if logits and is_cuda:
        from tokenspeed_kernel.ops.sampling.flashinfer import softmax

        x = softmax(x[None], temperature=1.0, enable_pdl=False)[0]
        routes.append("softmax")
    if op in ("topk", "topp"):
        if not is_cuda and not logits:
            raise ValueError(
                "Ascend Top-K/Top-P consumes logits; set representation=logits"
            )
        k = q["param"] if op == "topk" else (1 << 30 if is_cuda else 0)
        p = q["param"] / M if op == "topp" else 1.0
        ks = torch.tensor([k], dtype=torch.int32, device=device)
        ps = torch.tensor([p], dtype=x.dtype, device=device)
        if float(ps.item()) != p:
            raise ValueError(
                "cutoff is not exactly representable in the device parameter format"
            )
        if is_cuda:
            if not api.fused_topk_topp_available or x.numel() < 1024:
                raise ValueError(
                    "CUDA fused filter requires an enabled route and V >= 1024"
                )
            y = api.fused_topk_topp_renorm(
                x[None], ks, ps, enable_pdl=False, in_place_skip=False
            )
        else:
            y = api.fused_topk_topp_renorm(x[None], ks, ps)
        routes.append(platform + ".fused_topk_topp_renorm")
        return filtered(y[0], "+".join(routes))
    if op == "minp":
        ps = torch.tensor([q["param"] / M], device=device, dtype=torch.float32)
        y = (
            triton.min_p_renorm_prob(x[None], ps, enable_pdl=False)
            if is_cuda
            else api.min_p_renorm_prob(x[None], ps)
        )
        return filtered(
            y[0], ("triton" if is_cuda else "ascend") + ".min_p_renorm_prob"
        )
    if op == "cdf" and not is_cuda:
        if logits:
            raise ValueError("Ascend sample_from_probs consumes probabilities")
        ws = api.SamplingWorkspace.create(1, x.numel(), device)
        coins = torch.tensor(q["coins"], dtype=torch.float32, device=device) / M
        y = api.sample_from_probs(x[None], coins, ws)
        return {"ids": y.tolist(), "mass": [], "route": "ascend.sample_from_probs"}
    answer = _chain(q, x, device, api, is_cuda)
    answer["route"] = "+".join([*routes, answer["route"]])
    return answer
