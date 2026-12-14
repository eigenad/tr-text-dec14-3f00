"""Score-function and preference objectives for terminal, prompt-level rewards."""

import math

import torch
from torch.nn import functional as F

from .model import reference_logits
from .objectives import sequence_logps


class RolloutGroup(list):
    def __init__(self, replay, fresh, pool, prompt, step):
        super().__init__([*replay, *fresh])
        self.replayed = len(replay)
        self.prompt = prompt
        self.contrast_weight = 1 / math.sqrt(step)
        # The complete supplied pool is available even if the round-robin
        # policy batch contains only ties. A singleton may use a fresh rival.
        candidates = pool if len(pool) > 1 else pool + fresh
        self.preference = None
        if pool and len(candidates) > 1:
            high = max(candidates, key=lambda item: item[1])
            low = min(candidates, key=lambda item: item[1])
            if high[1] > low[1] and high[0] != low[0]:
                self.preference = high, low


def supported_replay(replay, fresh, eos, limit):
    # Rewards for a complete transcript must match the generation stopping
    # rule. A truncated prefix of a longer transcript has a different reward.
    horizons = {len(ids) for ids, _, _ in fresh if eos is None or ids[-1] != eos}
    horizon = next(iter(horizons)) if len(horizons) == 1 else limit
    checked = []
    for ids, reward, density in replay:
        terminal = len(ids) == horizon or (eos is not None and ids[-1] == eos)
        if not terminal or len(ids) > horizon or eos in ids[:-1]:
            density = None
        checked.append((ids, reward, density))
    return checked


def advantages(group, replayed):
    # Unknown behavior density supplies an ordering, never a policy sample.
    eligible = [i >= replayed or old is not None for i, (_, _, old) in enumerate(group)]
    count = sum(eligible)
    total = math.fsum(r for (_, r, _), use in zip(group, eligible) if use)
    return [
        (r - (total - r) / (count - 1) if count > 1 else r) if use else None
        for (_, r, _), use in zip(group, eligible)
    ]


def clipped_gradient(current, behavior, advantage, divisor):
    # Terminal rewards depend on the whole completion, including EOS. Clip
    # the detached trajectory likelihood ratio once. This bounds variance at
    # the cost of bias for high ratios and preserves vanishing low weights.
    log_ratio = (current.detach().double() - behavior.detach().double()).sum()
    weight = log_ratio.clamp(max=math.log(2.0)).exp().to(current.dtype)
    return -weight * advantage * current.sum() / divisor


def contrast_loss(live, base, rewards):
    # Bradley-Terry likelihood for the ordering, with the reference policy
    # as prior odds. The pair is chosen before evaluating current logits.
    relative = live - base.detach()
    gap = rewards[0] - rewards[1]
    return (gap / (1.0 + gap)) * F.softplus(relative[1] - relative[0])


def completion_totals(model, prefix, group, reference=False):
    """Teacher-force complete paths with causal right padding after the final label."""
    length = prefix.size(1)
    width = length + max(len(answer) for answer, _, _ in group)
    packed = prefix.new_zeros(len(group), width)
    packed[:, :length] = prefix
    for i, (answer, _, _) in enumerate(group):
        packed[i, length : length + len(answer)] = packed.new_tensor(answer)
    logits = (
        reference_logits(model, packed)
        if reference
        else model(input_ids=packed, use_cache=False).logits
    )
    totals = []
    for i, (answer, _, _) in enumerate(group):
        end = length + len(answer)
        labels = packed[i, :end].clone()
        labels[:length] = -100
        totals.append(sequence_logps(logits[i : i + 1, :end], labels).double().sum())
    return torch.stack(totals)


def panel_gain(log_ratio, incumbent, rewards):
    """Paired ordinary IS with a leave-one-out control variate per prompt."""
    weights = log_ratio.exp()
    centered = (rewards - rewards.mean(1, keepdim=True)) * (
        rewards.size(1) / (rewards.size(1) - 1)
    )
    ess = weights.sum(1).square() / weights.square().sum(1)
    gains = ((weights - incumbent) * centered).mean(1)
    return weights, gains, ess


def replicated_reward_gain(weights, incumbent, rewards, kl_change):
    """Require independent four-draw streams to agree when fresh rewards tie."""
    for w, old, values in zip(
        weights.chunk(2, 1), incumbent.chunk(2, 1), rewards.chunk(2, 1)
    ):
        for ratios in (w, old):
            ess = ratios.sum(1).square() / ratios.square().sum(1)
            if not torch.isfinite(ess).all() or ess.min() < values.size(1) / 2:
                return False
        centered = (values - values.mean(1, keepdim=True)) * (
            values.size(1) / (values.size(1) - 1)
        )
        gain = ((w - old) * centered).mean(1)
        for metric in (gain, gain - 0.5 * kl_change):
            if not torch.isfinite(
                metric
            ).all() or metric.mean() <= metric.std() / math.sqrt(len(metric)):
                return False
    return True


class PromptPrices:
    def __init__(self, target):
        self.target = target
        self.multipliers = {}

    def price(self, prompt):
        return 0.5 + self.multipliers.get(prompt, 0.0)

    def update(self, prompt, kl):
        if math.isfinite(kl):
            residual = kl / self.target - 1
            self.multipliers[prompt] = min(
                16.0, max(0.0, self.price(prompt) - 0.5 + 0.5 * residual)
            )
