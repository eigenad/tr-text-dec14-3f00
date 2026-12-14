"""Whole-response supervised and within-question offline objectives."""

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from .affine_contract import MAX_NEW, answer_suffix, grade, loop_positions


@dataclass(frozen=True)
class Trace:
    ids: tuple
    reward: float
    repeats: tuple = ()


@dataclass
class Examples:
    positive: list
    wrong: list
    loops: list
    weight: float
    references: list
    rounds: dict = field(default_factory=dict)
    reference_rounds: dict = field(default_factory=dict)


def prompt_tokens(tok, question):
    messages = []
    if question.system:
        messages.append({"role": "system", "content": question.system})
    messages.append({"role": "user", "content": question.prompt})
    if getattr(tok, "chat_template", None):
        rendered = tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=True
        )
        return list(tok.encode(rendered, add_special_tokens=False))
    text = (question.system + "\n\n" if question.system else "") + question.prompt
    return list(tok.encode(text, add_special_tokens=True))


def examples(q, tok, capacity, specs, *, prefilled_think=False):
    """Drop over-context positives whole. Keep a negative only through its kill token."""
    pos, wrong, loops = {}, {}, {}
    total = passed = 0
    pending = []
    verified_refs = {}
    rounds = defaultdict(list)
    reference_rounds = defaultdict(list)
    for supplied, rows in ((True, q.rollouts), (False, q.references)):
        for row in rows:
            if not isinstance(row, dict) or not isinstance(row.get("output"), str):
                continue
            text = row["output"]
            batch = row.get("round")
            reward = row.get("reward") if supplied else 1.0
            if not isinstance(reward, (float, int)) or not math.isfinite(reward):
                continue
            total += int(supplied)
            # At most one token beyond the acceptance boundary is needed.
            completion = text
            if prefilled_think and text.lstrip().startswith("<think>"):
                completion = text.lstrip()[len("<think>") :].lstrip("\n")
            ids = list(
                tok(
                    completion,
                    add_special_tokens=False,
                    truncation=True,
                    max_length=min(capacity, MAX_NEW) + 1,
                )["input_ids"]
            )
            kill, repeats = loop_positions(ids)
            if kill is not None and kill < min(capacity, MAX_NEW):
                path = tuple(ids[: kill + 1])
                loops[path] = Trace(path, 0.0, tuple(repeats))
                if supplied:
                    rounds[batch].append(loops[path])
                continue
            if not ids or len(ids) > min(capacity, MAX_NEW):
                continue
            if tok.eos_token_id is not None and ids[-1] != tok.eos_token_id:
                ids.append(tok.eos_token_id)
            if len(ids) > min(capacity, MAX_NEW):
                continue
            path = tuple(ids)
            if reward == 0:
                wrong[path] = Trace(path, 0.0)
                if supplied:
                    rounds[batch].append(wrong[path])
            elif reward > 0:
                pending.append((path, text, supplied, batch))
    if pending:
        verified = grade(q, [(p, text) for p, text, _, _ in pending], specs)
        for (path, text, supplied, batch), score in zip(pending, verified):
            if supplied:
                rounds[batch].append(Trace(path, score))
            if score > 0 and "</think>" in text and answer_suffix(text).strip():
                pos[path] = Trace(path, score)
                passed += int(supplied)
                if not supplied:
                    verified_refs[path] = pos[path]
                    reference_rounds[batch].append(pos[path])
    for path in pos:
        wrong.pop(path, None)
    pos_sorted = sorted(pos.values(), key=lambda t: (-t.reward, len(t.ids)))
    ref_sorted = sorted(verified_refs.values(), key=lambda t: (-t.reward, len(t.ids)))
    return Examples(
        pos_sorted,
        list(wrong.values()),
        list(loops.values()),
        1 / math.sqrt(max(0.1, passed / total if total else 1.0)),
        ref_sorted,
        dict(rounds),
        dict(reference_rounds),
    )


def rft_loss(logps, importance, length_scale):
    """Concise-weighted RFT NLL: prioritizes shorter verified traces for PR #1490's 3.5h eval cap."""
    scale = max(1.0, float(length_scale))
    conciseness = 1.0 / (1.0 + (len(logps) / scale) ** 1.25)
    return -logps.mean() * importance * conciseness


def contrastive(win, lose, ref_win, ref_lose, repeats, reward_gap=1.0):
    """Anchored length-normalized preference + fixed-denominator group advantage."""
    advantage = max(0.0, reward_gap) / 2
    margin = (win - ref_win).mean() - (lose - ref_lose).mean()
    objective = F.softplus(0.25 - 2 * margin) - 0.25 * win.mean()
    # Logged behavior densities are absent. This is an offline surrogate, anchored
    # at the frozen policy; use a fixed token divisor for both group members.
    ratio_w = (win.detach() - ref_win).clamp(-1, 0.5).exp()
    ratio_l = (lose.detach() - ref_lose).clamp(-1, 0.5).exp()
    objective -= (
        0.25
        * advantage
        * ((ratio_w * win).sum() - (ratio_l * lose).sum())
        / max(len(win), len(lose))
    )
    if repeats:
        lp = lose[list(repeats)].float().clamp(max=-1e-7)
        objective -= 0.5 * torch.log(-torch.expm1(lp)).mean()
    return objective


def score_term(logps, reward, group_mean, count):
    """One leave-one-out group contribution to negative expected reward."""
    return -(reward - group_mean) * logps.sum() / (count - 1)


CONCISE_BONUS = 0.15
LONG_TRACE_PENALTY_START = 8192


def concise_utility(trace, shortest):
    """Reward verified traces with explicit conciseness preference against PR #1490 eval timeout."""
    if trace.reward <= 0:
        return float(trace.reward)
    rel_penalty = CONCISE_BONUS * (1.0 - shortest / max(shortest, len(trace.ids)))
    overlong = max(0.0, (len(trace.ids) - LONG_TRACE_PENALTY_START) / LONG_TRACE_PENALTY_START)
    return float(trace.reward) * max(0.5, 1.0 - rel_penalty - min(0.25, 0.05 * overlong))


def round_objective(task, prefix, group, rng, path_fn):
    """CISPO with an empirical round policy and a frozen-base Dirichlet prior.

    Counts are conditional on the complete prefix. Only the sampled path needs
    counts. No trajectory probability is asserted for the unknown behavior model.
    """
    lengths = [len(t.ids) for t in group if t.reward > 0]
    if not lengths:
        return None
    shortest = min(lengths)
    utility = [concise_utility(t, shortest) for t in group]
    center = sum(utility) / len(group)
    if min(utility) == max(utility):
        return None
    j = rng.randrange(len(group))
    chosen = group[j]
    live, base, anchor = path_fn(task, prefix, chosen.ids)
    # The longest common prefix gives the sample count at every prefix in O(total tokens).
    stops = Counter()
    for trace in group:
        n = 0
        for a, b in zip(chosen.ids, trace.ids):
            if a != b:
                break
            n += 1
        stops[n] += 1
    count = len(group)
    after, before = [], []
    for t in range(len(live)):
        before.append(count)
        count -= stops[t]
        after.append(count)
    behavior = (base.exp() + live.new_tensor(after)) / (1 + live.new_tensor(before))
    ratio = (live.detach().exp() / behavior).clamp(0.5, 2.0)
    loss = (
        -(utility[j] - center) * (ratio * live).sum() / max(len(t.ids) for t in group)
    )
    return loss, anchor


def loop_entry_loss(task, prefix, pool, step, path_fn):
    """Penalize entering a documented loop where it diverges from every verified trace."""
    if not pool or not pool.positive or not pool.loops:
        return None
    trace = pool.loops[step % len(pool.loops)].ids
    common = 0
    for positive in pool.positive:
        length = 0
        for a, b in zip(positive.ids, trace):
            if a != b:
                break
            length += 1
        common = max(common, length)
    if common == len(trace):
        return None
    logp, _ = path_fn(task, prefix, trace[: common + 1])
    return -torch.log(-torch.expm1(logp[-1].clamp(max=-1e-7)))
