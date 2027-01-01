"""Bounded, deterministic explanations of recorded observations.

Every model is conditional. A matching replay establishes compatibility with
the specified arithmetic only. It cannot establish which instructions ran.
"""

import json
import tempfile
from decimal import Decimal, localcontext
from pathlib import Path

from tools.adapters import MASS
from tools.problems import D, M, entries, nearest, pack, width


def _prefix(values, order):
    if order == "tree":
        sums = list(values)
        half = 1
        while half < len(sums):
            for a in range(half, len(sums), 2 * half):
                for i in range(a, min(a + half, len(sums))):
                    sums[i] = nearest(sums[a - 1] + sums[i])
            half *= 2
        return sums
    sums = []
    s = 0
    for w in values:
        s += w
        if order == "linear":
            s = nearest(s)
        sums.append(nearest(s))
    return sums


def _schedule(config, q):
    a = config["algorithm"].get("schedule")
    if not a or a["size"] != width(q["weights"]):
        return None
    from tools.audit import lean

    d = config["domain"]
    plan = {**a, "bits": d["bits"], "input": d["input"]}
    weights = [w >> (40 - d["bits"]) for n, w in q["weights"] for _ in range(n)]
    row = {"weights": weights, "k": q["coins"][0]}
    with tempfile.TemporaryDirectory() as tmp:
        p, r = Path(tmp) / "plan.json", Path(tmp) / "row.jsonl"
        p.write_text(json.dumps(plan))
        r.write_text(json.dumps(row) + "\n")
        return json.loads(lean("simulate", p, r).stdout)


def _cdf(record, config, scale=D):
    q = record["problem"]
    runs = q["weights"]
    token = record["ids"][0]
    k = q["coins"][0]
    trace = _schedule(config, q) if scale == D else None
    if trace and trace["observed"] == token:
        return {
            "status": "DECLARED_FALLBACK" if trace["fallback"] else "DECLARED_MATCH",
            "trace": trace,
        }
    # The normalized row and every subset sum are representable on this
    # lattice. Any binary32 addition tree and scaling the coin by 1 are exact.
    if scale == D and all(w % (D // M) == 0 for _, w in runs):
        return {"status": "EXACT_SUMS", "trace": trace}
    if width(runs) > 262144:
        return {"status": "INCONCLUSIVE", "trace": trace}
    values = [w for n, w in runs for _ in range(n)]
    predictions = {}
    for order in ("linear", "tree", "wide"):
        sums = _prefix(values, order)
        for target in ("unit", "scaled"):
            u = k * scale if target == "unit" else nearest(k * sums[-1])
            predictions[f"{order}/{target}"] = next(
                (i for i, s in enumerate(sums) if values[i] and s * M > u), None
            )
    return {
        "status": "FP32_COMPATIBLE"
        if token in predictions.values()
        else "NOT_REPRODUCED",
        "trace": trace,
        "predictions": predictions,
    }


def _filter(record, scale=D):
    q = record["problem"]
    ranked = sorted(entries(q["weights"]), key=lambda x: (-x[1], x[0]))
    k = q["param"]
    models = []
    for order in ("linear", "tree", "wide"):
        prefix = _prefix([w for _, w in ranked], order)
        kept = {}
        group = 0
        for j, (i, w) in enumerate(ranked):
            if not j or ranked[j - 1][1] != w:
                group = j
            start = group if q["kind"] == "topp_all" else j
            if q["kind"] == "topk":
                keep = j < k
            elif q["kind"].startswith("topp"):
                keep = k == M or not start or prefix[start - 1] * M < k * scale
            else:
                keep = w * M >= nearest(k * ranked[0][1])
            if keep:
                kept[i] = w
        if sorted(kept) != record["ids"]:
            continue
        if not record["mass"]:
            models.append(f"{order}/mask")
            continue
        # Test both summation layouts. Explicit division rounds the
        # normalized output once. Multiplication by a rounded reciprocal
        # rounds twice and can change the last bit.
        for layout, keys in (("rank", kept), ("id", sorted(kept))):
            den = _prefix([kept[i] for i in keys], order)[-1]
            for op in ("divide", "reciprocal"):
                if op == "divide":
                    predicted = [nearest(kept[i] * MASS, den) for i in sorted(kept)]
                else:
                    inv = nearest(MASS * scale, den)
                    predicted = [nearest(kept[i] * inv, scale) for i in sorted(kept)]
                if predicted == record["mass"]:
                    models.append(f"{order}/{layout}/{op}")
    return {
        "status": "FP32_COMPATIBLE" if models else "NOT_REPRODUCED",
        "models": models,
    }


def _logits(record):
    """Compare against one final FP32 rounding of high-precision softmax."""
    q = record["problem"]
    with localcontext() as ctx:
        ctx.prec = 90
        weights = [
            (n, (Decimal(1 - w) / MASS).exp() if w else Decimal(0))
            for n, w in q["weights"]
        ]
        total = sum(n * w for n, w in weights)
        rounded = [
            [n, nearest(*(w * MASS / total).as_integer_ratio())] for n, w in weights
        ]
    q = {**q, "kind": q["kind"].removeprefix("logit_"), "weights": rounded}
    rec = {**record, "problem": q}
    result = _cdf(rec, {}, MASS) if q["kind"] == "cdf" else _filter(rec, MASS)
    if result["status"] == "FP32_COMPATIBLE":
        result["status"] = "SOFTMAX_COMPATIBLE"
    return {**result, "softmax_fp32": rounded}


def _race(record, floor):
    q = record["problem"]
    active = list(entries(q["weights"]))
    with localcontext() as ctx:
        ctx.prec = 80
        scores = []
        clamped = []
        for (_, w), coin in zip(active, q["coins"], strict=True):
            u = Decimal(coin) / M
            logw = Decimal(w).ln()
            scores.append(logw - (-u.ln()).ln())
            if floor:
                v = max(u, Decimal(1) / floor)
                clamped.append(logw - (-v.ln()).ln())
        if clamped and scores != clamped:
            i = max(range(len(active)), key=clamped.__getitem__)
            if active[i][0] == record["ids"][0]:
                return {"status": "CLAMP_COMPATIBLE", "floor_den": floor}
    return {"status": "INCONCLUSIVE"}


def _chain(record):
    q = record["problem"]
    idx = len(record["ids"]) - 1
    prefix = []
    law = q["weights"]
    for step in q["chain"]:
        p, draft = dict(entries(step["p"])), dict(entries(step["q"]))
        token = step["draft"]
        lhs = nearest(step["coin"] * draft[token])
        rhs = p.get(token, 0) * M
        accept = lhs <= rhs if q["kind"] == "target" else lhs < rhs
        if not accept:
            law = pack(
                width(law),
                [(i, nearest(max(0, w - draft.get(i, 0)))) for i, w in p.items()],
            )
            break
        prefix.append(token)
    if prefix != record["ids"][:idx]:
        return {"status": "NOT_REPRODUCED", "fp32_prefix": prefix}
    k = q["coins"][0]
    values = [w for n, w in law for _ in range(n)]
    models = []
    for order in ("linear", "tree", "wide"):
        sums = _prefix(values, order)
        u = nearest(k * sums[-1])
        if (
            next((i for i, s in enumerate(sums) if values[i] and s * M > u), None)
            == record["ids"][-1]
        ):
            models.append(order)
    return {
        "status": "FP32_COMPATIBLE" if models else "NOT_REPRODUCED",
        "fp32_prefix": prefix,
        "models": models,
    }


def explain(config, record, grade):
    """Keep hard failures independent of any plausible trigger."""
    q = record["problem"]
    kind = q["kind"]
    if grade["status"] == "EXACT":
        return {"status": "EXACT"}
    if grade["status"] not in ("DEVIATION", "MEASURED"):
        return {"status": "STRUCTURAL"}
    if kind == "counts":
        return {"status": "FREQUENCY_ONLY"}
    if kind.startswith("logit_"):
        return _logits(record)
    if kind == "cdf":
        return _cdf(record, config)
    if kind == "gumbel":
        return _race(record, config["algorithm"].get("floor_den"))
    if kind in ("reject", "target"):
        if width(q["weights"]) > 262144:
            return {"status": "INCONCLUSIVE"}
        return _chain(record)
    return _filter(record)
