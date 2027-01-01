"""Conservative frequency checks for a declared finite outcome space."""

from math import isqrt


def assess_counts(
    weights: list[int],
    counts: list[int],
    *,
    tv_ppm: int | None,
    alpha_ppm: int,
    comparisons: int,
) -> dict:
    """Bound TV from normalized weights for iid draws on the supplied bins.

    ``comparisons`` is the number of planned distributions sharing the family
    significance ``alpha_ppm / 1_000_000``. Simultaneous two-sided Hoeffding
    intervals cover every live bin and one aggregate zero-weight category.
    Bounds describe sampling uncertainty only, conditional on iid draws and
    this exhaustive outcome space; they do not establish sampler semantics.
    ``unsupported`` counts samples in zero-weight bins. Bounds round outward.
    """
    scale = 1_000_000
    if (
        not isinstance(weights, list)
        or not isinstance(counts, list)
        or not weights
        or len(weights) != len(counts)
    ):
        raise ValueError("weights and counts must be nonempty lists of equal length")
    if any(type(x) is not int or x < 0 for x in weights + counts):
        raise ValueError("weights and counts must contain nonnegative Python ints")
    if tv_ppm is not None and (type(tv_ppm) is not int or not 0 <= tv_ppm <= scale):
        raise ValueError("tv_ppm must be an integer between 0 and 1000000")
    if type(alpha_ppm) is not int or not 0 < alpha_ppm < scale:
        raise ValueError("alpha_ppm must be an integer between 0 and 1000000 exclusive")
    if type(comparisons) is not int or comparisons < 1:
        raise ValueError("comparisons must be a positive Python int")
    total_weight = sum(weights)
    samples = sum(counts)
    if total_weight == 0 or samples == 0:
        raise ValueError("weights and counts must each have positive sums")

    unsupported = sum(c for w, c in zip(weights, counts) if w == 0)
    live_bins = sum(w > 0 for w in weights)
    categories = live_bins + (live_bins < len(weights))
    tv_numerator = sum(
        abs(c * total_weight - w * samples) for w, c in zip(weights, counts)
    )
    tv_denominator = 2 * samples * total_weight

    error_ppm = 0
    if categories > 1:
        # ln(x) <= ceil(log2(x)); the rational log2 ceiling needs no floats.
        log_numerator = 2 * categories * comparisons * scale
        log_bound = ((log_numerator - 1) // alpha_ppm).bit_length()
        square_numerator = log_bound * scale * scale
        square_denominator = 2 * samples
        coordinate_ppm = isqrt(square_numerator // square_denominator)
        if coordinate_ppm * coordinate_ppm * square_denominator < square_numerator:
            coordinate_ppm += 1
        # Triangle inequality: |TV(p, q) - TV(empirical, q)| <= TV(p, empirical).
        error_ppm = min(scale, (categories * coordinate_ppm + 1) // 2)

    empirical_scaled = tv_numerator * scale
    lower_ppm = max(0, empirical_scaled // tv_denominator - error_ppm)
    upper_ppm = min(
        scale, (empirical_scaled + tv_denominator - 1) // tv_denominator + error_ppm
    )
    if unsupported:
        status = "NO_SUPPORT"
    elif tv_ppm is None:
        status = "MEASURED"
    elif lower_ppm > tv_ppm:
        status = "OVER"
    elif upper_ppm <= tv_ppm:
        status = "WITHIN"
    else:
        status = "INCONCLUSIVE"
    return {
        "status": status,
        "samples": samples,
        "tv_ppm": empirical_scaled // tv_denominator,
        "lower_ppm": lower_ppm,
        "upper_ppm": upper_ppm,
        "unsupported": unsupported,
        "alpha_ppm": alpha_ppm,
    }
