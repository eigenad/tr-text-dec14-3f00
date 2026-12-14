"""Learning-rate priors, probe grids and the warmup-stable-decay recovery schedule.

Priors follow the width scaling of Adam on hidden matrices (update size per
coordinate is LR-bounded, so the per-layer function change grows with width):
full fine-tuning at 4e-5 for width 2048 and 32 examples per step, LoRA at 2e-4
for width 4096 (the alpha/r = 2 adapter product is less width sensitive), both
with square-root batch scaling. Preference training uses the much smaller
DPO regime. The probe brackets each prior by 4x on both sides: the high end
reaches the 1e-4 - 3e-4 recovery rates a PR #1505 damaged checkpoint needs.

A probe ranks rates over a short horizon, which favours larger steps. The
selected rate therefore opens the run and decays exponentially (the v8.2
recovery shape, (selected/base)^exp(-6 p)) into a horizon-corrected base rate
that carries the stable phase and the final decay.
"""

import math

FULL_ANCHOR = (4e-5, 2048)
LORA_ANCHOR = (2e-4, 4096)
DPO_FULL_ANCHOR = (5e-6, 2048)
DPO_LORA_ANCHOR = (5e-5, 4096)
REFERENCE_BATCH = 32
HORIZON_EXPONENT = 0.15
RECOVERY_DECAY = 6.0
FINAL_FRACTION = 0.02


def prior_lr(mode, width, batch_examples, preference=False):
    if preference:
        lr, w0 = DPO_LORA_ANCHOR if mode == "lora" else DPO_FULL_ANCHOR
    else:
        lr, w0 = LORA_ANCHOR if mode == "lora" else FULL_ANCHOR
    width_factor = (w0 / width) ** (0.5 if mode == "lora" else 1.0)
    value = lr * width_factor * math.sqrt(max(1, batch_examples) / REFERENCE_BATCH)
    low, high = (3e-5, 1e-3) if mode == "lora" else (4e-6, 2e-4)
    if preference:
        low, high = low / 10, high / 4
    return min(high, max(low, value))


def probe_grid(prior, count):
    """Log-spaced candidates centred on the prior, spanning 1/4x .. 4x."""
    if count <= 1:
        return [prior]
    exponents = [-2 + 4 * k / (count - 1) for k in range(count)]
    return [prior * 2.0**e for e in exponents]


def refine(rates, scores):
    """Parabolic refinement in log-rate around the best finite probe score."""
    finite = [(r, s) for r, s in zip(rates, scores) if s is not None and math.isfinite(s)]
    if not finite:
        return None
    finite.sort()
    best = min(range(len(finite)), key=lambda k: finite[k][1])
    if best in (0, len(finite) - 1) or len(finite) < 3:
        return finite[best][0]
    (r0, s0), (r1, s1), (r2, s2) = finite[best - 1 : best + 2]
    x0, x1, x2 = (math.log(r) for r in (r0, r1, r2))
    denom = (x0 - x1) * (x0 - x2) * (x1 - x2)
    a = (x2 * (s1 - s0) + x1 * (s0 - s2) + x0 * (s2 - s1)) / denom
    b = (x2 * x2 * (s0 - s1) + x1 * x1 * (s2 - s0) + x0 * x0 * (s1 - s2)) / denom
    if a <= 0:
        return r1
    x = min(max(-b / (2 * a), x0), x2)
    return math.exp(x)


def horizon_base(selected, probe_steps, run_steps):
    """Short probes favour large steps; shrink toward the long-run optimum."""
    if run_steps <= probe_steps or probe_steps <= 0:
        return selected
    factor = (probe_steps / run_steps) ** HORIZON_EXPONENT
    return selected * max(0.35, min(1.0, factor))


class Schedule:
    """Linear warmup, exponential recovery boost, flat base rate, 1-sqrt decay."""

    def __init__(self, base, selected, total, warmup, decay_fraction=0.2):
        self.base = base
        self.selected = max(selected, base)
        self.total = max(1, int(total))
        self.warmup = max(1, int(warmup))
        self.decay_start = max(self.warmup, int(self.total * (1 - decay_fraction)))
        self.floor = FINAL_FRACTION

    def anneal_now(self, step, length):
        """Start the final decay at ``step`` and finish ``length`` steps later."""
        self.decay_start = min(self.decay_start, max(self.warmup, step))
        self.total = min(self.total, self.decay_start + max(1, int(length)))

    def boost(self, step):
        if self.selected <= self.base:
            return 1.0
        progress = min(1.0, step / self.total)
        return (self.selected / self.base) ** math.exp(-RECOVERY_DECAY * progress)

    def __call__(self, step):
        warm = min(1.0, step / self.warmup)
        if step <= self.decay_start:
            shape = 1.0
        else:
            x = min(1.0, (step - self.decay_start) / max(1, self.total - self.decay_start))
            shape = self.floor + (1 - self.floor) * (1 - math.sqrt(x))
        return self.base * self.boost(step) * warm * shape

    def finished(self, step):
        return step >= self.total


def target_epochs(train_examples):
    """Upper bound on passes before held-out loss usually turns (dev decides earlier)."""
    if train_examples < 4_000:
        return 4.0
    if train_examples < 20_000:
        return 3.0
    if train_examples < 60_000:
        return 2.5
    if train_examples < 120_000:
        return 2.0
    return 1.5


def batch_examples(train_examples, preference=False):
    """Examples per optimizer step: ~sqrt(N)/3 rounded to a power of two."""
    raw = math.sqrt(max(1, train_examples)) / 3.0
    size = 2 ** round(math.log2(max(1.0, raw)))
    low, high = (8, 64) if preference else (16, 128)
    return int(min(high, max(low, size)))
