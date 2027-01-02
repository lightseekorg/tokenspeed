"""Feedback-directed generation and reduction, including on hosts without Lean.

Python scores choose the next probe only. Final verdicts are computed by Lean
from the recorded answers. Neither model outcomes nor failure IDs are inputs.
"""

import itertools
import json
import random
from copy import deepcopy

from tools.adapters import MASS, validate_observation
from tools.problems import (
    FILTERS,
    FORMATS,
    PPM,
    D,
    M,
    coin,
    entries,
    external_problem,
    fresh,
    legal_row,
    near,
    nearest,
    pack,
    problem,
    width,
)


def size(q):
    return width(q["weights"])


def cost(q):
    runs = [q["weights"]] + [s[key] for s in q["chain"] for key in ("p", "q")]
    return (
        size(q),
        sum(n for row in runs for n, w in row if w),
        sum(w.bit_count() for row in runs for _, w in row),
        sum(v.bit_count() for v in q["coins"])
        + sum(s["coin"].bit_count() for s in q["chain"]),
    )


def point_error(runs, token, k):
    total = sum(n * w for n, w in runs)
    left = 0
    for n, w in runs:
        if token < n:
            if not w:
                return M + 1
            start = left + token * w
            return max(
                0,
                (start * M + total - 1) // total - k,
                k + 1 - ((start + w) * M + total - 1) // total,
            )
        left += n * w
        token -= n
    return M + 1


def filter_score(q, answer, algorithm=None):
    w = dict(entries(q["weights"]))
    ids = answer["ids"]
    if any(i not in w for i in ids):
        return 3, M
    if not ids or sorted(set(ids)) != ids:
        return 4, M
    ranked = sorted(w, key=lambda i: (-w[i], i))
    kept = set()
    before = 0
    group = 0
    cutoff = q["param"] * w[ranked[0]]
    if algorithm and algorithm.get("multiply") == "fp32":
        cutoff = nearest(cutoff)
    for j, i in enumerate(ranked):
        if not j or w[i] != w[ranked[j - 1]]:
            group = before
        left = group if algorithm and algorithm.get("ties") == "all" else before
        keep = {
            "topk": j < q["param"],
            "topp": left * M < q["param"] * D,
            "minp": w[i] * M >= cutoff,
        }[q["kind"]]
        if keep:
            kept.add(i)
        before += w[i]
    mass = answer["mass"]
    if mass:
        if len(ids) != len(mass) or min(mass) == 0:
            return 4, M
        reference = sum(w[i] for i in kept)
        total = sum(mass)
        estimate = dict(zip(ids, mass))
        l1 = sum(
            abs(estimate.get(i, 0) * reference - (w[i] if i in kept else 0) * total)
            for i in w
        )
        if algorithm:
            # Retain sub-ppm differences for the search. The final report
            # uses the outward-rounded values computed by Lean.
            return 2 if kept != set(ids) else 1 if l1 or total != MASS else 0, max(
                l1 * MASS // (2 * total * reference), abs(total - MASS)
            )
        error = max(
            l1 * PPM // (2 * total * reference), abs(total - MASS) * PPM // MASS
        )
    else:
        error = sum(w[i] for i in kept.symmetric_difference(ids)) * PPM // D
    return (2 if kept != set(ids) else 1 if error else 0), error


def feedback(q, answer, algorithm=None):
    """Prioritize illegal choices, then decision changes, then displacement."""
    kind = q["kind"]
    ids = answer["ids"]
    if kind == "counts":
        return 0, 0
    if not ids or any(i < 0 or i >= size(q) for i in ids):
        return 4, M
    if kind in FILTERS:
        return filter_score(q, answer, algorithm)
    if len(ids) > 1 + len(q["chain"]):
        return 4, M
    row = q["weights"]
    if kind == "gumbel":
        active = dict(entries(row))
        if ids[0] not in active:
            return 3, M

        def winner(offset):
            best = None
            for (i, w), k in zip(active.items(), q["coins"], strict=True):
                k = min(M - 1, k + offset) if i == ids[0] else max(1, k - offset)
                if best is None or k ** best[2] * M**w > best[1] ** w * M ** best[2]:
                    best = (i, k, w)
            return best[0]

        if winner(0) == ids[0]:
            return 0, 0
        if algorithm is None:
            return 2, 1
        lo, hi = 0, M
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if winner(mid) == ids[0]:
                hi = mid
            else:
                lo = mid
        return (2 if hi < M else 4), hi
    err = 0
    for j, s in enumerate(q["chain"]):
        i = s["draft"]
        p, draft = dict(entries(s["p"])), dict(entries(s["q"]))
        cut = (p.get(i, 0) * M + draft[i] - 1) // draft[i]
        if kind == "target":
            cut = p.get(i, 0) * M // D + 1
        if j == len(ids) - 1:
            if cut >= M:
                return 4, M
            err = max(err, cut - s["coin"])
            row = pack(
                size(q), [(t, max(0, w - draft.get(t, 0))) for t, w in p.items()]
            )
            break
        if ids[j] != i:
            return 4, M
        if not p.get(i):
            return 3, M
        if cut <= 1:
            return 4, M
        err = max(err, s["coin"] + 1 - cut)
    err = max(err, point_error(row, ids[-1], q["coins"][0]))
    return (3 if err > M else 2 if err else 0), err


def mutate(config, rng, parent):
    q = deepcopy(parent)
    domain = config["domain"]
    kind = q["kind"]
    op = rng.randrange(5)
    if kind in ("reject", "target") and op < 3:
        s = rng.choice(q["chain"])
        if op == 0:
            s["coin"] = near(rng, s["coin"])
        elif op == 1:
            s["p"] = fresh(config, rng, size(q))["weights"]
        else:
            rng.shuffle(q["chain"])
        return q
    if kind == "topp" and "p" not in config["algorithm"] and op < 2:
        q["param"] = near(rng, q["param"])
    elif q["coins"] and op < 2:
        i = rng.randrange(len(q["coins"]))
        q["coins"][i] = near(rng, q["coins"][i])
    elif kind == "cdf" and op == 2:
        q["coins"] = [coin(rng, q["weights"])]
    elif kind == "gumbel":
        ws = domain["weights"]
        q["weights"] = pack(
            size(q), zip(sorted(rng.sample(range(size(q)), len(ws))), ws)
        )
    elif op == 3:
        q["weights"].reverse()
    else:
        runs = q["weights"]
        active = sum(n for n, w in runs if w)
        if active > 64:
            # Translate a long run without materializing the vocabulary.
            live = [r for r in runs if r[1]]
            start = rng.randint(0, size(q) - active)
            q["weights"] = [
                v for v in [[start, 0], *live, [size(q) - active - start, 0]] if v[0]
            ]
        else:
            ws = list(entries(runs))
            if active > 1 and rng.randrange(2):
                a, b = rng.sample(range(active), 2)
                step = D >> rng.randint(1, domain["bits"])
                i, x = ws[a]
                j, y = ws[b]
                if x >= step:
                    ws[a] = (i, x - step)
                    ws[b] = (j, y + step)
            else:
                ws = zip(rng.sample(range(size(q)), active), [w for _, w in ws])
            new = pack(size(q), ws)
            if legal_row(new, domain):
                q["weights"] = new
    return q


def simpler(config, q):
    """Propose only changes that preserve the declared input domain."""
    d = config["domain"]
    runs = q["weights"]
    live = sum(n for n, w in runs if w)
    if not q["chain"] and live <= 64:
        items = list(entries(runs))
        for n in sorted(d["sizes"]):
            if live <= n < size(q):
                if items[-1][0] < n:
                    yield {**q, "weights": pack(n, items)}
                yield {**q, "weights": pack(n, enumerate(w for _, w in items))}
    if q["kind"] != "gumbel":
        for t, (count, w) in enumerate(runs):
            if count > 1 and w and count % 2 == 0:
                half = count // 2
                new = runs[:t] + [[half, 2 * w], [half, 0]] + runs[t + 1 :]
                if legal_row(new, d):
                    yield {**q, "weights": new}
        if live <= 64:
            items = list(entries(runs))
            for i, (a, x) in enumerate(items):
                for b, y in items[i + 1 :]:
                    merged = dict(items)
                    del merged[b]
                    merged[a] = x + y
                    new = pack(size(q), merged.items())
                    if legal_row(new, d):
                        yield {**q, "weights": new}
        if q["chain"]:
            for i, s in enumerate(q["chain"]):
                for key in ("p", "q"):
                    replacement = pack(size(q), [(s["draft"], D)])
                    child = deepcopy(q)
                    child["chain"][i][key] = replacement
                    yield child
    for i, k in enumerate(q["coins"]):
        for j in range(k.bit_length()):
            candidate = k & ~(1 << j)
            if candidate:
                child = deepcopy(q)
                child["coins"][i] = candidate
                yield child


def explore(config, seeds, options, measure):
    """Replayable policy. The callback is the only source of device answers."""
    rng = random.Random(options["seed"])
    sizes = config["domain"]["sizes"]
    counts = config["algorithm"]["name"] == "counts"
    exploring = config.get("budget") is None
    seen = set()
    elite = []
    records = []

    def new_case(n):
        # Explore independent high-entropy partitions even when a model
        # supplied an initial row.
        if (
            (options["blind"] or exploring)
            and config["algorithm"]["name"] == "cdf"
            and rng.randrange(2)
        ):
            d = config["domain"]
            live = rng.randint(1, min(n, 24))
            bits = min(d["bits"], FORMATS[d["input"]] + 1)
            for _ in range(8):
                boundaries = [
                    0,
                    *sorted(rng.sample(range(1, 1 << bits), live - 1)),
                    1 << bits,
                ]
                values = [
                    (b - a) << (40 - bits) for a, b in itertools.pairwise(boundaries)
                ]
                runs = pack(n, zip(rng.sample(range(n), live), values))
                if legal_row(runs, d):
                    return problem("cdf", runs, coins=[coin(rng, runs)])
        return fresh(config, rng, n)

    def key(q):
        return json.dumps(q, sort_keys=True, separators=(",", ":"))

    def submit(q, phase, parent):
        i = len(records)
        reply = measure(external_problem(config, q), i, phase, parent)
        validate_observation(reply)
        score = feedback(q, reply, config["algorithm"] if exploring else None)
        records.append(
            {
                "problem": q,
                "phase": phase,
                "parent": parent,
                "answer": reply,
                "score": list(score),
            }
        )
        return score, i

    def probe(q, phase, parent=None):
        ident = key(q)
        if ident in seen and not counts:
            return False
        seen.add(ident)
        elite.append(submit(q, phase, parent))
        elite.sort(reverse=True)
        if exploring:
            # Leave room for supported numerical deviations even when
            # many mutants already violate the support contract.
            hard = [item for item in elite if item[0][0] > 2]
            numeric = [item for item in elite if item[0][0] <= 2]
            elite[:] = hard[:4] + numeric
        del elite[12:]
        return True

    for q in seeds:
        probe(q, "solver")
    for n in sizes:
        probe(new_case(n), "initial")
    for _ in range(options["steps"]):
        for _ in range(16):
            if not counts and rng.randrange(3):
                _, parent = rng.choice(elite)
                q = mutate(config, rng, records[parent]["problem"])
                if probe(q, "mutate", parent):
                    break
            elif probe(new_case(rng.choice(sizes)), "fresh"):
                break
    if counts:
        return records

    score, root = elite[0]
    if not score[0] or not options["shrink"]:
        return records
    # The original failing row remains in the trace. Accept a reduction only
    # when both the category and the dispatched route stay the same.
    current = root
    remaining = options["shrink"]
    attempted = set()
    while remaining:
        row = records[current]["problem"]
        for trial in simpler(config, row):
            ident = key(trial)
            if cost(trial) >= cost(row) or ident in attempted:
                continue
            attempted.add(ident)
            trial_score, i = submit(trial, "shrink", current)
            remaining -= 1
            if (
                records[i]["answer"]["route"] == records[root]["answer"]["route"]
                and trial_score[0] == score[0]
                and (score[0] > 2 or trial_score[1] >= score[1])
            ):
                current = i
                break
            if not remaining:
                break
        else:
            break
    submit(records[current]["problem"], "repeat", current)
    return records
