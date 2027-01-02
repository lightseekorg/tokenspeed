"""Declared domains and deterministic, exactly representable test inputs."""

import struct
from decimal import Decimal, localcontext

M = 1 << 24
D = 1 << 40
PPM = 1_000_000
FORMATS = {"fp32": 24, "bf16": 8, "fp16": 11}
FILTERS = {"topk", "topp", "minp"}


def fields(obj, required, optional=()):
    if not isinstance(obj, dict) or not set(required) <= obj.keys() <= set(
        required
    ) | set(optional):
        raise ValueError(f"expected {required}, optional {optional}, received {obj!r}")


def integer(x, low, high):
    if type(x) is not int or not low <= x <= high:
        raise ValueError(f"expected an integer in [{low},{high}], got {x!r}")
    return x


def validate(config):
    fields(config, ["algorithm", "domain", "kernel"], ["budget"])
    a, d, target = (config[k] for k in ("algorithm", "domain", "kernel"))
    b = config.get("budget")
    fields(target, ["adapter", "device"], ["interface"])
    for s in (target["device"], target["adapter"]):
        if not isinstance(s, str) or not s.strip():
            raise ValueError("device and adapter must be nonempty strings")
    if not isinstance(a, dict) or "name" not in a:
        raise ValueError("missing algorithm name")
    kind = a["name"]
    required = {
        "cdf": [],
        "topk": ["k"],
        "topp": [],
        "minp": ["m"],
        "gumbel": [],
        "reject": ["depth"],
        "target": ["depth"],
        "counts": ["samples"],
    }
    optional = {
        "cdf": ["schedule"],
        "topp": ["p", "ties"],
        "minp": ["multiply"],
        "gumbel": ["floor_den"],
    }
    if kind not in required:
        raise ValueError(f"unknown algorithm {kind!r}")
    fields(a, ["name", *required[kind]], optional.get(kind, []))
    if target.get("interface", "measure") != "measure" and (
        target["interface"] != "sample" or kind != "cdf" or target["adapter"] == "torch"
    ):
        raise ValueError("only CDF module adapters can expose sample(probs, coins)")
    noise = kind in {"counts", "gumbel"}
    fields(
        d,
        ["sizes", "weights"] if noise else ["sizes", "bits", "input"],
        ["representation"] if kind in ("cdf", "topk", "topp") else [],
    )
    if d.get("representation", "probs") not in ("logits", "probs"):
        raise ValueError("representation must be logits or probs")
    if d.get("representation") == "logits" and target.get("interface") == "sample":
        raise ValueError("sample(probs,coins) cannot consume logits")
    sizes = d["sizes"]
    if (
        not isinstance(sizes, list)
        or not sizes
        or any(integer(n, 1, 2**31 - 1) != n for n in sizes)
    ):
        raise ValueError("sizes must be nonempty")
    if len(sizes) != len(set(sizes)):
        raise ValueError("duplicate vocabulary sizes")
    if noise:
        if not isinstance(d["weights"], list) or not 1 <= len(d["weights"]) <= min(
            sizes
        ):
            raise ValueError("positive integer weights must fit each vocabulary")
        for w in d["weights"]:
            integer(w, 1, 8)
    else:
        integer(d["bits"], 24, 40)
        if d["input"] not in FORMATS:
            raise ValueError("unsupported input type")
        if target.get("interface") == "sample" and d["input"] != "fp32":
            raise ValueError("sample(probs,coins) requires fp32")
    if kind == "counts":
        integer(a["samples"], 1, 2**31 - 1)
    if b is not None:
        if kind == "counts":
            fields(b, ["tv_ppm", "alpha_ppm"])
            integer(b["alpha_ppm"], 1, PPM - 1)
        else:
            fields(b, ["grid", "tv_ppm"] if kind in FILTERS else ["grid"])
            integer(b["grid"], 0, M)
        if "tv_ppm" in b:
            integer(b["tv_ppm"], 0, PPM)
    if kind == "topk":
        integer(a["k"], 1, min(sizes))
    if kind in ("reject", "target"):
        integer(a["depth"], 1, 2**31 - 1)
    if "p" in a:
        integer(a["p"], 1, M)
    if "m" in a:
        integer(a["m"], 0, M)
    if a.get("ties", "prefix") not in ("prefix", "all"):
        raise ValueError("Top-P ties must be prefix or all")
    if a.get("multiply", "exact") not in ("exact", "fp32"):
        raise ValueError("Min-P multiply must be exact or fp32")
    if "floor_den" in a:
        integer(a["floor_den"], 2, 2**31 - 1)
        if len(d["weights"]) != 2 or d["weights"][1] != 1 or d["weights"][0] < 2:
            raise ValueError("floor search needs a pair with weights r,1 where r>=2")
    if "schedule" in a:
        s = a["schedule"]
        fields(
            s,
            [
                "tile",
                "size",
                "cast",
                "reduce",
                "scan",
                "reduction",
                "prefix",
                "target",
                "fallback",
            ],
        )
        integer(s["size"], 1, max(sizes))
        integer(s["tile"], 1, s["size"])
        if (
            any(s[key] not in FORMATS for key in ("cast", "reduce", "scan"))
            or any(s[key] not in ("tree", "linear") for key in ("reduction", "prefix"))
            or s["target"] not in ("scaled", "unit")
            or s["fallback"] not in ("row_end", "last_positive")
        ):
            raise ValueError("invalid floating-point schedule")


def width(runs):
    return sum(n for n, _ in runs)


def entries(runs):
    pos = 0
    for n, w in runs:
        if w:
            for i in range(pos, pos + n):
                yield i, w
        pos += n


def pack(size, values):
    """Turn sorted or unsorted sparse (index, weight) pairs into runs."""
    out = []
    pos = 0
    for i, w in sorted(values):
        if not w:
            continue
        if not pos <= i < size:
            raise ValueError("duplicate or out-of-range index")
        if pos < i:
            out.append([i - pos, 0])
        if out and out[-1][1] == w:
            out[-1][0] += 1
        else:
            out.append([1, w])
        pos = i + 1
    if pos < size:
        out.append([size - pos, 0])
    return out


def nearest(x, divisor=1):
    """Round x/divisor in units with 24 significant bits, ties to even.

    All callers use exact nonnegative integers. The unit of the filter mass
    is 2^-149, which also gives the binary32 subnormal spacing.
    """
    e = max(0, x.bit_length() - divisor.bit_length())
    e -= x < divisor << e
    step = 1 << max(0, e - 23)
    unit = divisor * step
    q, r = divmod(x, unit)
    return (q + (2 * r > unit or (2 * r == unit and q % 2))) * step


def representable(w, domain):
    digits = FORMATS[domain["input"]]
    shift = max(40 - domain["bits"], w.bit_length() - digits)
    if domain["input"] == "fp16":
        shift = max(shift, 16)
    return w >= 0 and w % (1 << shift) == 0


def legal_row(runs, domain):
    return (
        width(runs) in domain["sizes"]
        and all(n > 0 and representable(w, domain) for n, w in runs)
        and sum(n * w for n, w in runs) == D
    )


def problem(kind, weights, *, coins=(), param=0, chain=()):
    return {
        "kind": kind,
        "weights": weights,
        "param": param,
        "coins": list(coins),
        "chain": list(chain),
    }


def external_problem(config, q):
    """Encode the actual centered logit after the caller's input conversion.

    The preimage remains in the search trace so the mutation sequence can be
    replayed. The oracle works exclusively on the typed logit sent to the target.
    """
    d = config.get("domain", {})
    if d.get("representation") != "logits":
        return q
    peak = max(w for _, w in q["weights"])

    def drop(w):
        if not w:
            return 0
        with localcontext() as ctx:
            ctx.prec = 64
            value = float((Decimal(peak) / w).ln())
        fmt = "e" if d["input"] == "fp16" else "f"
        value = struct.unpack(fmt, struct.pack(fmt, value))[0]
        if d["input"] == "bf16":
            bits = struct.unpack(">I", struct.pack(">f", value))[0]
            value = struct.unpack(
                ">f",
                struct.pack(">I", (bits + 32767 + ((bits >> 16) & 1)) & 0xFFFF0000),
            )[0]
        return 1 + int(value * (1 << 149))

    return {
        **q,
        "kind": "logit_" + q["kind"],
        "weights": [[n, drop(w)] for n, w in q["weights"]],
    }


def measure_input(config, q, ids, mass):
    b = config.get("budget")
    typed = external_problem(config, q)
    # Only the oracle sees the contract choice. An adapter must not receive an
    # expected mask, a solver verdict or the allowed error.
    a = config["algorithm"]
    if a.get("ties") == "all":
        typed = {**typed, "kind": typed["kind"] + "_all"}
    if a.get("multiply") == "fp32":
        typed = {**typed, "kind": "minp_fp32"}
    record = {"problem": typed, "ids": ids, "mass": mass}
    if b is not None:
        record.update(grid=b.get("grid", 0), tv_ppm=b.get("tv_ppm", 0))
    return record


def clamp(k):
    return max(1, min(k, M - 1))


def near(rng, k):
    return clamp(
        k
        + rng.choice(
            [0, 0, -1, 1, -2, 2, 1 << rng.randrange(12), -(1 << rng.randrange(12))]
        )
    )


def random_row(rng, n, d, *, dense_tail):
    """Mix sparse dyadic partitions with exactly normalized equal tails."""
    if dense_tail and n > 2 and rng.randrange(2):
        power = rng.randint(1, min((n - 1).bit_length() - 1, d["bits"] - 1))
        exp = rng.randint(1, min(FORMATS[d["input"]], d["bits"] - power))
        count = 1 << power
        rest = D >> exp
        start = rng.randrange(n - count)
        runs = [
            [start, 0],
            [1, D - rest],
            [count, rest // count],
            [n - 1 - start - count, 0],
        ]
        if rng.randrange(2):
            runs.reverse()
        runs = [v for v in runs if v[0]]
        if legal_row(runs, d):
            return runs
    active = rng.randint(1, min(n, 12))
    xs = [D]
    for _ in range(active - 1):
        i = rng.randrange(len(xs))
        half = xs[i] // 2
        xs[i] = half
        xs.append(half)
    # Transfer a dyadic step between two live bins when the type allows it.
    if active > 1:
        i, j = rng.sample(range(active), 2)
        for _ in range(5):
            step = D >> rng.randint(2, d["bits"])
            if (
                xs[i] > step
                and representable(xs[i] - step, d)
                and representable(xs[j] + step, d)
            ):
                xs[i] -= step
                xs[j] += step
                break
    return pack(n, zip(rng.sample(range(n), active), xs))


def coin(rng, runs):
    cuts = [1, M - 1, rng.randrange(1, M)]
    s = 0
    for n, w in runs:
        if w:
            cuts.extend([(s + w * rng.randint(1, n)) * M // D, s * M // D])
        s += w * n
    return near(rng, rng.choice(cuts))


def fresh(config, rng, n):
    a, d = config["algorithm"], config["domain"]
    kind = a["name"]
    if kind in ("gumbel", "counts"):
        ws = d["weights"]
        idx = sorted(rng.sample(range(n), len(ws)))
        runs = pack(n, zip(idx, ws))
        if kind == "counts":
            return problem(kind, runs, param=a["samples"])
        coins = [rng.choice([1, M - 1, rng.randrange(1, M)]) for _ in ws]
        return problem(kind, runs, coins=coins)
    x = random_row(rng, n, d, dense_tail=kind == "cdf")
    if kind == "cdf":
        return problem(kind, x, coins=[coin(rng, x)])
    if kind == "topk":
        return problem(kind, x, param=a["k"])
    if kind == "topp":
        w = sorted((w for _, w in entries(x)), reverse=True)
        cut = sum(w[: rng.randint(1, len(w))]) * M // D
        return problem(kind, x, param=a["p"] if "p" in a else near(rng, cut))
    if kind == "minp":
        return problem(kind, x, param=a["m"])
    chain = []
    for _ in range(a["depth"]):
        p = random_row(rng, n, d, dense_tail=False)
        q = random_row(rng, n, d, dense_tail=False)
        draft, w = rng.choice(list(entries(q)))
        if kind == "target":
            draft = rng.choice(list(entries(p)))[0] if rng.randrange(2) else draft
            q = pack(n, [(draft, D)])
            w = D
        if rng.randrange(2):
            # Drive both branches, including nontrivial acceptance ratios.
            p = pack(n, [(draft, D)]) if rng.randrange(2) else q
        edge = dict(entries(p)).get(draft, 0) * M // w
        chain.append({"p": p, "q": q, "draft": draft, "coin": near(rng, edge)})
    return problem(kind, x, coins=[coin(rng, x)], chain=chain)


def from_solver(config, solution):
    """Lift a certified logical row without copying its predicted outcome."""
    a, d = config["algorithm"], config["domain"]
    kind = a["name"]
    if kind == "cdf":
        values = [w << (40 - solution["bits"]) for w in solution["weights"]]
    elif kind in ("gumbel", "reject"):
        values = d["weights"] if kind == "gumbel" else [1, 1]
    else:
        values = [w << (15 if kind == "topp" else 16) for w in solution["values"]]
    k = solution["k"]
    for n in d["sizes"]:
        if len(values) > n:
            continue
        spans = sorted({1, max(1, n // len(values))})
        layouts = [list(range(0, len(values) * s, s)) for s in spans]
        if n != len(values):
            layouts.append(list(range(n - len(values), n)))
        if kind == "cdf":
            t = a["schedule"]["tile"]
            count = (len(values) + t - 1) // t
            if n // count >= t:
                layouts.append(
                    [i // t * (n // count) + i % t for i in range(len(values))]
                )
        for ids in layouts:
            x = pack(n, zip(ids, values))
            if kind == "gumbel":
                yield problem(kind, x, coins=[k, *solution["values"]])
            elif kind == "reject":
                p, q = ([v << 16, D - (v << 16)] for v in solution["values"])
                target, proposal = pack(n, zip(ids, p)), pack(n, zip(ids, q))
                if not legal_row(target, d) or not legal_row(proposal, d):
                    continue
                step = {"p": target, "q": proposal, "draft": ids[0], "coin": k}
                accepted = {"p": proposal, "q": proposal, "draft": ids[0], "coin": 1}
                yield problem(
                    kind,
                    target,
                    coins=[M // 2],
                    chain=[step] + [accepted] * (a["depth"] - 1),
                )
            elif legal_row(x, d):
                yield (
                    problem(kind, x, coins=[k])
                    if kind == "cdf"
                    else problem(kind, x, param=k)
                )
