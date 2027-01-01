"""Read-only single-step probes through TokenSpeed's registered NVIDIA backends."""

import sys
from importlib.metadata import version
from pathlib import Path

from tools.audit import digest


def sample_once(backend, out, info, calls):
    """Record one warmed host dispatch, including shared sampling implementations."""

    def trace(frame, event, arg):
        if event == "call":
            module = frame.f_globals.get("__name__", "")
            if module.startswith(
                (
                    "tokenspeed.runtime.sampling.backends.",
                    "tokenspeed_kernel.ops.sampling.",
                    "flashinfer.sampling",
                )
            ):
                calls.setdefault(module, set()).add(frame.f_code.co_name)

    previous = sys.getprofile()
    sys.setprofile(trace)
    try:
        return backend.sample(out, info)
    finally:
        sys.setprofile(previous)


def measure(plan, seeds, jobs):
    import torch
    from tokenspeed.runtime.layers.logits_processor_output import LogitsProcessorOutput
    from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig
    from tokenspeed.runtime.sampling.registry import resolve_sampling_backend_class
    from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams
    from tokenspeed.runtime.utils.env import global_server_args_dict

    if not torch.cuda.is_available() or torch.version.hip is not None:
        raise RuntimeError("stream probes require an NVIDIA device")
    global_server_args_dict.update(
        numerics="auto", speculative_rejection_sample_method="standard"
    )
    b, v, n = plan["batch"], plan["vocab"], plan["active"]
    slots = list(range(1, b + 1))
    lengths = torch.zeros(b + 2, dtype=torch.int32, device="cuda")
    info = SamplingBatchInfo(
        req_pool_indices=torch.tensor(slots, device="cuda"),
        valid_cache_lengths=lengths,
        vocab_size=v,
        device="cuda",
    )
    logits = torch.full((b, v), -torch.inf, device="cuda", dtype=torch.float32)
    ranks = torch.arange(n, device="cuda")
    logits[:, plan["start"] + ranks * plan["stride"]] = -ranks.float() / (
        1 << plan["bits"]
    )
    for case in jobs:
        cls = resolve_sampling_backend_class(case["backend"])
        backend = cls(
            SamplingBackendConfig(
                synthetic_acceptance_length=None,
                sampling_stream=case["stream"],
                logprob_order="torch",
                enable_packed_verify=False,
                max_bs=b,
                max_draft_tokens_per_req=1,
                max_req_pool_size=b + 1,
                vocab_size=v,
                device="cuda",
                enable_tp_sync=False,
            )
        )
        tokens = []
        calls = {}
        with torch.inference_mode():
            for start in range(0, len(seeds), b):
                params = []
                for seed in seeds[start : start + b]:
                    p = SamplingParams(
                        temperature=1.0,
                        top_k=case["top_k"],
                        top_p=case["top_p"],
                        min_p=case["min_p"],
                        seed=seed,
                    )
                    p.verify(v)
                    p.resolve_seed(str(seed))
                    p.normalize(None)
                    params.append(p)
                draws = []
                for offset in (0, 1, plan["lag"]):
                    lengths.fill_(plan["position"] - 1 + offset)
                    backend.prepare_step(
                        [start + i for i in slots], slots, params, num_tokens_per_req=1
                    )
                    out = LogitsProcessorOutput(next_token_logits=logits.clone())
                    ids, sizes = (
                        sample_once(backend, out, info, calls)
                        if start == 0 and offset == 1
                        else backend.sample(out, info)
                    )
                    if (
                        sizes.numel() != b
                        or ids.numel() != b
                        or not bool(sizes.eq(1).all())
                    ):
                        raise ValueError("expected one emitted token per request")
                    draws.append(ids.reshape(-1).tolist())
                tokens.extend(zip(*draws, strict=True))
        identity = {
            "class": f"{cls.__module__}.{cls.__name__}",
            "card": torch.cuda.get_device_name(),
            "capability": torch.cuda.get_device_capability(),
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "triton": version("tokenspeed-triton"),
            "dispatch": {name: sorted(functions) for name, functions in calls.items()},
            "sources": {
                name: digest(Path(sys.modules[name].__file__)) for name in calls
            },
        }
        if case["backend"].startswith("flashinfer"):
            identity["flashinfer"] = version("flashinfer-python")
        yield case, tokens, identity
