"""Validation-gated learning-rate control for recovery from damaged weights."""

import math


MAX_SCALE = 2.0
MAX_TUNE_SFT_SCALE = 1.25
MIN_SCALE = 0.125
COOLDOWN_CUTOFF = 0.5
PROBE_STEPS_MAX = 4
PROBE_LARGE_WIDTH = 512
PROBE_REAL_LRS = (1e-5, 3e-5, 8e-5)


def scale_cap(*, tune, pref, probed_up=False):
    """Bound LR growth by route stability; never double-amplify a probed-up recovery LR."""
    if tune and not pref:
        return 1.0 if probed_up else MAX_TUNE_SFT_SCALE
    return MAX_SCALE


def recovery_lr(base_lr, selected_lr, rate_scale, progress, warmup_factor):
    """Decay any probed-up recovery boost exponentially into the proven base_lr cosine schedule."""
    cosine = 0.25 + 0.75 * (1.0 + math.cos(math.pi * progress)) / 2.0
    boost = (
        (selected_lr / base_lr) ** math.exp(-6.0 * progress)
        if selected_lr > base_lr > 0.0
        else 1.0
    )
    return base_lr * rate_scale * warmup_factor * cosine * boost


def lr_probe_candidates(base_lr, width):
    """Return 3 ascending in-process LR probe candidates for full-weight SFT recovery.

    Real 1.5B-8B models (width >= 512) hit the 1e-5 width floor, so probe {1e-5, 3e-5, 8e-5}
    directly to recover PR #1505's 1.2x-2.0x calibrated weight damage. Tiny toy models keep
    proportional candidates bounded below divergence.
    """
    if width >= PROBE_LARGE_WIDTH:
        if math.isclose(base_lr, 1e-5, rel_tol=1e-9):
            ordered = PROBE_REAL_LRS
        else:
            ordered = (
                base_lr,
                max(3e-5, round(3.0 * base_lr, 12)),
                max(8e-5, round(8.0 * base_lr, 12)),
            )
    else:
        ordered = (base_lr, min(0.03, 1.5 * base_lr), min(0.04, 2.5 * base_lr))
    dedup = []
    for rate in ordered:
        if rate > 0.0 and all(not math.isclose(rate, seen, rel_tol=1e-9) for seen in dedup):
            dedup.append(rate)
    return tuple(dedup)


def increased_scale(scale, previous, current, *, cap=MAX_SCALE, progress=0.0):
    """Grow only after a material raw-training improvement before cosine cooldown.

    Soup gains do not call this function: they are not evidence that the raw
    optimizer direction supports a larger step. The first finite score establishes
    the incumbent and therefore leaves the scale unchanged. Growth freezes during
    the second half of training so cosine annealing cools down cleanly and never
    exceeds the active post-rollback ceiling.
    """
    if not math.isfinite(previous) or not math.isfinite(current):
        return scale
    if progress > COOLDOWN_CUTOFF or scale >= cap:
        return scale
    gain = previous - current
    if gain <= max(1e-4, 1e-3 * abs(previous)):
        return scale
    return min(cap, 1.25 * scale)


def decreased_scale(scale):
    """Back off after restoring the incumbent and discarding stale optimizer state."""
    return 0.5 * scale
