"""Device code only. Running the generated questions needs no Lean or solver."""

import importlib
import platform
from copy import deepcopy

from tools.problems import FILTERS, D, M, entries, fields

# All nonnegative finite binary32 values are integer multiples of this unit.
MASS = 1 << 149


def tensor(runs, device, dtype, *, logits=False):
    import torch

    types = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
    raw = [
        (-(v - 1) / MASS if v else -float("inf")) if logits else v / D for _, v in runs
    ]
    values = torch.tensor(raw, dtype=types[dtype], device="cpu")
    if values.double().tolist() != raw:
        raise ValueError(f"lossy conversion into requested {dtype} input")
    return torch.cat([values[i].expand(n) for i, (n, _) in enumerate(runs)]).to(device)


def filtered(output, route):
    """Record the actual normalized values, including very small nonzero lanes."""
    import torch

    if output.ndim != 1 or output.dtype not in (
        torch.float16,
        torch.float32,
        torch.bfloat16,
    ):
        raise ValueError("expected one floating-point filter output row")
    y = output.float().cpu()
    if not torch.isfinite(y).all() or (y < 0).any():
        raise ValueError("filter returned a nonfinite or negative weight")
    idx = y.nonzero().flatten()
    return {
        "ids": idx.tolist(),
        "mass": [int(x * MASS) for x in y[idx].tolist()],
        "route": route,
    }


def torch_adapter(q, *, device, dtype, seed):
    """A runnable numerical example, deliberately separate from the oracle."""
    import torch

    kind = q["kind"]
    values = q["weights"]
    k = q["param"]
    u = q["coins"]
    route = f"torch.{kind}"

    def answer(ids):
        return {"ids": ids, "mass": [], "route": route}

    if kind in ("gumbel", "counts"):
        active = list(entries(values))
        w = torch.tensor([w for _, w in active], device=device, dtype=torch.float32)
        if kind == "counts":
            # Reproducible independent streams for separately planned rows.
            generator = torch.Generator(device=device).manual_seed(seed)
            samples = torch.multinomial(w, k, replacement=True, generator=generator)
            return answer(torch.bincount(samples, minlength=len(active)).tolist() + [0])
        uniform = torch.tensor(u, dtype=torch.float32, device=device) / M
        scores = w.log() - torch.log(-torch.log(uniform.clamp_min(1e-7)))
        return answer([active[int(scores.argmax())][0]])

    def read(runs):
        return tensor(runs, device, dtype).float()

    if kind.startswith("logit_"):
        kind = kind.removeprefix("logit_")
        x = torch.softmax(tensor(values, device, dtype, logits=True).float(), dim=0)
    else:
        x = read(values)
    if kind in FILTERS:
        if kind == "minp":
            mask = x >= x.max() * (k / M)
        else:
            indices = torch.argsort(x, stable=True, descending=True)
            mask = torch.zeros_like(x, dtype=torch.bool)
            if kind == "topk":
                mask[indices[:k]] = True
            else:
                prefix = x[indices].cumsum(0)
                mask[indices[0]] = True
                mask[indices[1:]] = prefix[:-1] < k / M
        y = x * mask
        return filtered(y / y.sum(), route)

    ids = []
    for step in q["chain"]:
        draft = step["draft"]
        p = read(step["p"])
        proposal = read(step["q"])
        lhs = (step["coin"] / M) * proposal[draft]
        accept = lhs <= p[draft] if kind == "target" else lhs < p[draft]
        if accept:
            ids.append(draft)
        else:
            x = (p - proposal).clamp_min(0)
            break
    c = x.cumsum(0)
    ids.append(int(torch.searchsorted(c, (u[0] / M) * c[-1], right=True)))
    return answer(ids)


class Device:
    """Load a local, explicitly selected adapter and reject malformed receipts."""

    def __init__(self, config):
        import torch

        spec = config["kernel"]
        if spec["device"].split(":")[0] == "npu":
            importlib.import_module("torch_npu")
        self.spec = spec
        self.dtype = config["domain"].get("input", "fp32")
        name = spec["adapter"]
        if name == "torch":
            self.fn = torch_adapter
        else:
            module, sep, entry = name.partition(":")
            if not sep or not entry.isidentifier():
                raise ValueError("adapter must be torch or module:function")
            self.fn = getattr(importlib.import_module(module), entry)
        self.device = torch.device(spec["device"])
        typ = self.device.type
        self.identity = {
            "adapter": name,
            "requested": spec["device"],
            "torch": str(torch.__version__),
            "platform": platform.machine(),
        }
        if typ in ("cuda", "npu"):
            provider = getattr(torch, typ)
            if not provider.is_available():
                raise RuntimeError(f"unavailable device {self.device}")
            if self.device.index is None:
                self.device = torch.device(typ, provider.current_device())
            self.identity["card"] = provider.get_device_name(self.device.index)
            if typ == "cuda":
                self.identity.update(cuda=torch.version.cuda, hip=torch.version.hip)
        self.identity["device"] = str(self.device)

    def measure(self, q, seed):
        import torch

        with torch.inference_mode():
            if self.spec.get("interface") == "sample":
                x = tensor(q["weights"], self.device, self.dtype)
                coins = (
                    torch.tensor(q["coins"], dtype=torch.float32, device=x.device) / M
                )
                y = self.fn(x.unsqueeze(0), coins)
                if (
                    not isinstance(y, torch.Tensor)
                    or y.device != x.device
                    or y.shape != (1,)
                    or y.dtype not in (torch.int32, torch.int64)
                ):
                    raise ValueError(
                        "expected exactly one token on the requested device"
                    )
                out = {
                    "ids": y.cpu().tolist(),
                    "mass": [],
                    "route": self.spec["adapter"],
                }
            else:
                out = self.fn(
                    deepcopy(q), device=str(self.device), dtype=self.dtype, seed=seed
                )
        validate_observation(out)
        return out


def validate_observation(out):
    fields(out, ["ids", "mass", "route"])
    if not isinstance(out["route"], str) or not out["route"].strip():
        raise ValueError("adapter must identify the implementation it ran")
    for field in ("ids", "mass"):
        if not isinstance(out[field], list) or any(
            type(x) is not int for x in out[field]
        ):
            raise ValueError(f"expected an integer vector for {field}")
    if any(x < 0 for x in out["mass"]):
        raise ValueError("negative mass")
