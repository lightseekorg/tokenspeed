"""Produce human-readable evidence from Lean's judgments and device receipts."""

from collections import Counter

from tools.adapters import MASS
from tools.distribution import assess_counts
from tools.problems import FILTERS, PPM, entries, measure_input, width
from tools.rounding import explain
from tools.search import cost

PASS = {"EXACT", "WITHIN", "MEASURED", "DEVIATION"}

DIAGNOSIS = {
    "EXACT": "Matches the reference",
    "EXACT_SUMS": "Every subset sum and unit scaling of this row is exact in FP32, so addition rounding alone cannot explain it",
    "DECLARED_MATCH": "The declared operation order and precision reproduce the measured output",
    "DECLARED_FALLBACK": "The declared model takes its fallback after rounding; check the fallback semantics",
    "FP32_COMPATIBLE": "At least one tested FP32 operation order reproduces it",
    "SOFTMAX_COMPATIBLE": "Rounding a high-precision softmax to FP32 reproduces it",
    "CLAMP_COMPATIBLE": "Clamping the random number from below reproduces it; a truncation policy is involved",
    "NOT_REPRODUCED": "No tried floating-point model reproduces it; the cause is undetermined",
    "INCONCLUSIVE": "Not enough information to attribute a cause",
    "FREQUENCY_ONLY": "Frequencies only estimate the distribution and cannot by themselves be attributed to rounding",
    "STRUCTURAL": "Violates a structural contract, which no error budget excuses",
}


def extrema(job_id, config, rows, grades, unstable, proofs):
    """Keep the actual maximizing input for each independently measured quantity."""
    kind = config["algorithm"]["name"]
    best = dict.fromkeys(("grid", "tv_ppm", "mass_ppm"))
    excluded = set(unstable) | {rows[i]["parent"] for i in unstable}
    for i, (r, g) in enumerate(zip(rows, grades, strict=True)):
        if g["status"] not in PASS or i in excluded:
            continue
        metrics = {}
        if kind != "counts":
            metrics["grid"] = g["gap"]
        if kind in FILTERS or kind == "counts":
            metrics["tv_ppm"] = g["tv_ppm"]
        if r["answer"]["mass"]:
            error = abs(sum(r["answer"]["mass"]) - MASS)
            metrics["mass_ppm"] = (error * PPM + MASS - 1) // MASS
        for key, value in metrics.items():
            if best[key] is None or value > best[key]["value"]:
                best[key] = {"index": i, "value": value}
    for i in sorted({m["index"] for m in best.values() if m}):
        row, grade = rows[i], grades[i]
        ans = row["answer"]
        record = measure_input(config, row["problem"], ans["ids"], ans["mass"])
        diagnosis = explain(config, record, grade)
        proof = None
        if grade["status"] != "EXACT":
            name = f"observation-{job_id}-{i}"
            proofs.append((name, record))
            proof = f"{name}/Witness.lean"
        for m in best.values():
            if m and m["index"] == i:
                m.update(
                    phase=row["phase"],
                    route=ans["route"],
                    expected=grade["expected"],
                    observed=ans["ids"],
                    case=row.get("label"),
                    proof=proof,
                    rounding=diagnosis,
                    status=grade["status"],
                )
    return best


def summarize(jobs, grades, ideal):
    findings = False
    incomplete = False
    proofs = []
    reports = []
    pos = 0
    comparisons = sum(
        len(rows)
        for job, _, rows in jobs
        if job["config"]["algorithm"]["name"] == "counts"
    )
    for j, (job, device, rows) in enumerate(jobs):
        config = job["config"]
        budget = config.get("budget")
        kind = config["algorithm"]["name"]
        local = grades[pos : pos + len(rows)]
        alt = [ideal[i] for i in range(pos, pos + len(rows)) if i in ideal]
        pos += len(rows)
        if not rows:
            raise ValueError("empty measurement group")
        categories = Counter()
        primary = Counter()
        samples = []
        failures = {}
        unstable = []
        for i, (r, g) in enumerate(zip(rows, local, strict=True)):
            status = g["status"]
            ans = r["answer"]
            if status == "MEASURED":
                active = [w for _, w in entries(r["problem"]["weights"])]
                stats = assess_counts(
                    [*active, 0],
                    ans["ids"],
                    comparisons=comparisons,
                    **(
                        budget
                        if budget is not None
                        else {"tv_ppm": None, "alpha_ppm": 10000}
                    ),
                )
                if not 0 <= g["tv_ppm"] - stats["tv_ppm"] <= 1:
                    raise ValueError("statistical TV mismatch")
                samples.append({"index": i, **stats})
                status = "STAT_" + stats["status"]
                if stats["status"] == "OVER":
                    findings = True
                if stats["status"] == "INCONCLUSIVE":
                    incomplete = True
            elif status == "UNRESOLVED":
                incomplete = True
            elif status not in PASS:
                findings = True
                failures.setdefault(status, []).append(i)
            categories[status] += 1
            if r["phase"] not in ("shrink", "repeat"):
                primary[status] += 1
            if r["phase"] == "repeat" and rows[r["parent"]]["answer"] != ans:
                unstable.append(i)
                incomplete = True
        if job["solver"]["status"] == "UNKNOWN" or job["solver"].get("admitted") == 0:
            incomplete = True
        witnesses = []
        for status, indices in failures.items():
            # A shrinking proposal counts as a reduction only if it is
            # confirmed in the same route and class as its original input.
            first = indices[0]
            chosen = max(indices, key=lambda i: (local[i]["gap"], local[i]["tv_ppm"]))
            reduced = False
            if (
                rows[-1]["phase"] == "repeat"
                and not unstable
                and local[-1]["status"] == status
            ):
                candidate = rows[-1]["parent"]
                parent = candidate
                while rows[parent]["phase"] == "shrink":
                    parent = rows[parent]["parent"]
                if (
                    candidate != parent
                    and local[parent]["status"] == status
                    and rows[candidate]["answer"]["route"]
                    == rows[parent]["answer"]["route"]
                    and cost(rows[candidate]["problem"]) < cost(rows[parent]["problem"])
                ):
                    chosen = candidate
                    reduced = True
            r = rows[chosen]
            ans = r["answer"]
            name = f"evidence-{j}-{status.lower()}"
            record = measure_input(config, r["problem"], ans["ids"], ans["mass"])
            proofs.append((name, record))
            witnesses.append(
                {
                    "index": chosen,
                    "first": first,
                    "reduced": reduced,
                    "cost": cost(r["problem"]),
                    "route": ans["route"],
                    "observed": ans["ids"],
                    "proof": f"{name}/Witness.lean",
                    **local[chosen],
                }
            )
        reports.append(
            {
                "kind": kind,
                "contract": config["algorithm"],
                "ideal": dict(Counter(g["status"] for g in alt)),
                "ideal_tv_ppm": max((g["tv_ppm"] for g in alt), default=None),
                "input": config.get("domain", {}).get(
                    "representation",
                    "logits"
                    if kind == "logit_cdf"
                    else "integer ratios"
                    if kind in ("counts", "gumbel")
                    else "probs",
                ),
                "device": device,
                "solver": job["solver"],
                "budget": budget,
                "routes": dict(Counter(r["answer"]["route"] for r in rows)),
                "phase": dict(Counter(r["phase"] for r in rows)),
                "masks_only": sum(not r["answer"]["mass"] for r in rows)
                if kind in FILTERS
                else 0,
                "sizes": sorted({width(r["problem"]["weights"]) for r in rows}),
                "results": dict(categories),
                "primary": dict(primary),
                "measurements": len(rows),
                "max_grid": max(
                    (
                        g["gap"]
                        for g in local
                        if g["status"] in ("EXACT", "WITHIN", "OVER")
                    ),
                    default=None,
                ),
                "max_tv_ppm": max(g["tv_ppm"] for g in local)
                if kind in FILTERS or kind == "counts"
                else None,
                "witnesses": witnesses,
                "frequencies": samples,
                "unstable": unstable,
            }
        )
        if budget is None:
            worst = extrema(j, config, rows, local, unstable, proofs)
            reports[-1].update(
                mode="explore",
                worst=worst,
                max_grid=worst["grid"]["value"] if worst["grid"] else None,
                max_tv_ppm=worst["tv_ppm"]["value"] if worst["tv_ppm"] else None,
            )
            for x in witnesses:
                x["rounding"] = {"status": "STRUCTURAL"}
    if pos != len(grades):
        raise ValueError("extra judgments")
    code = 2 if findings else 3 if incomplete else 0
    return {"exit": code, "incomplete": incomplete, "groups": reports}, proofs


def markdown(report):
    title = {
        0: "Tested inputs are within budget",
        2: "Contract violation or statistical overrun found",
        3: "Results remain unresolved",
    }
    if any(g["budget"] is None for g in report["groups"]):
        title[0] = "Observations complete; items without a budget get no numerical acceptance"
    lines = [
        "# Sampling verification report",
        "",
        f"**{title[report['exit']]}**",
        "",
        "Primary tests cover the original inputs and adaptive mutations. The review column counts reductions and repeated runs. "
        "One defect can produce several observations, so hit rates do not extrapolate to production traffic.",
        "Model certificates describe the declared algorithm. Device certificates take the recorded inputs and outputs as "
        "premises. Neither proves the binary correct, nor covers untested inputs.",
        "",
    ]
    for j, g in enumerate(report["groups"]):
        metrics = []
        if g["max_grid"] is not None:
            metrics.append(f"maximum displacement {g['max_grid']} grid steps")
        if g["max_tv_ppm"] is not None:
            metrics.append(f"maximum TV {g['max_tv_ppm']} ppm")
        budget = ", ".join(f"{k} = {v}" for k, v in sorted((g["budget"] or {}).items()))
        policy = (
            f"Budget: {budget}."
            if budget
            else "No budget; the maxima below cover only the observed valid samples."
        )
        lines.extend(
            [
                f"## {j} · {g['kind']} · {g['device']['device']}",
                "",
                f"Adapter {g['device']['adapter']}, solver status {g['solver']['status']}, {g['measurements']} observations recorded.",
                f"Input {g['input']}, vocabulary sizes {', '.join(map(str, g['sizes']))}. {policy}",
                "Worst case: " + "; ".join(metrics) + "." if metrics else "",
                "",
                "| Result | Primary | Review |",
                "|---|---:|---:|",
            ]
        )
        for s, n in sorted(g["results"].items()):
            m = g["primary"].get(s, 0)
            lines.append(f"| {s} | {m} | {n - m} |")
        lines += ["", "Execution routes: " + ", ".join(g["routes"]) + ".", ""]
        if g["budget"] is None:
            lines += [
                "Hard violations and unresolved samples are listed separately. The rounding analysis compares only the "
                "specified computation models and cannot prove that the device uses the same operation order.",
                "",
            ]
            if g["input"] == "logits":
                lines.append("The real-valued reference uses interval arithmetic; deviations are the proven lower bounds.")
            for key, label, unit in (
                ("grid", "Decision displacement", "grid steps"),
                ("tv_ppm", "TV", "ppm"),
                ("mass_ppm", "Normalization deviation", "ppm"),
            ):
                w = g["worst"][key]
                if w:
                    link = f" [Lean observation certificate]({w['proof']})." if w["proof"] else ""
                    lines.append(
                        f"- {label}: maximum observed {w['value']} {unit}, index {w['index']}. {DIAGNOSIS[w['rounding']['status']]}.{link}"
                    )
            if g["frequencies"]:
                lines.append("Frequency intervals use a 99% joint confidence level.")
            lines.append("")
        if g["ideal"]:
            actual, alt = (
                ("keeping every tie at the threshold", "the shortest prefix")
                if g["kind"] == "topp"
                else ("FP32 multiplication", "exact multiplication")
            )
            comparison = (
                f"{g['ideal'].get('OVER', 0)} of them exceed the budget, and " if budget else ""
            )
            lines.append(
                f"The judgment uses {actual}. The same outputs recomputed with {alt} give {sum(g['ideal'].values())} items, reviews included; "
                f"{comparison}the maximum TV is {g['ideal_tv_ppm']} ppm. This comparison does not count toward the contract's failures."
            )
        if g["solver"].get("admitted") == 0:
            lines.append("The model solution lies outside the physical input domain, so this round used black-box generation only.")
        if g["masks_only"]:
            lines.append(
                f"{g['masks_only']} items returned only a mask; their TV renormalizes the original weights over the kept set."
            )
        if g["unstable"]:
            lines.append("Repeated runs on a fixed input disagree; check the random source and the actual dispatch.")
        for x in g["witnesses"]:
            label = "Reduced" if x["reduced"] else "Observed"
            lines.extend(
                [
                    (
                        f"- [Lean certificate for {x['status']}]({x['proof']}). {label} index {x['index']}, "
                        f"expected {x['expected']}, observed {x['observed']}."
                        + (f" Displacement {x['gap']} grid steps." if x["status"] == "OVER" else "")
                        + (
                            f" TV {x['tv_ppm']} ppm."
                            if g["kind"] in FILTERS and x["status"] == "OVER"
                            else ""
                        )
                    )
                ]
            )
        if g["frequencies"]:
            lines.extend(
                [
                    "Frequency tests assume independent, identically distributed draws and correct jointly for the pre-planned "
                    "comparisons. Intervals are in ppm.",
                    "",
                    "| Index | Draws | Empirical TV | TV confidence interval | Verdict |",
                    "|---|---:|---:|---|---|",
                ]
            )
            for s in g["frequencies"]:
                lines.append(
                    f"| {s['index']} | {s['samples']} | {s['tv_ppm']} | [{s['lower_ppm']}, {s['upper_ppm']}] | {s['status']} |"
                )
        lines.append("")
    return "\n".join(lines) + "\n"
