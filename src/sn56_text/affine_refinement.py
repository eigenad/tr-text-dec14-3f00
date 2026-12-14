"""Credit assignment at verified decisions and full-distribution online regularization."""

import math

import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers import TopKLogitsWarper, TopPLogitsWarper

from .affine_offline import score_term


def decision_loss(task, prefix, pool, step, path_fn):
    """Supervise the fork with each failed trace; suppress recurrence inside known loops."""
    if not pool or not pool.positive:
        return None
    # Prefer a verified teacher when available. Among equally rewarded paths,
    # short successful traces give an uncensored target for answer closure.
    teacher = max(
        pool.positive, key=lambda t: (t.reward, t in pool.references, -len(t.ids))
    )
    live, _ = path_fn(task, prefix, teacher.ids)
    forks = set()
    for trace in (*pool.wrong, *pool.loops):
        for pos, (good, bad) in enumerate(zip(teacher.ids, trace.ids)):
            if good != bad:
                forks.add(pos)
                break
    loss = -teacher.reward * live.mean()
    if forks:
        loss = loss - teacher.reward * live[sorted(forks)].mean()
    if pool.loops:
        trace = pool.loops[step % len(pool.loops)]
        if trace.repeats:
            bad, _ = path_fn(task, prefix, trace.ids)
            lp = bad[list(trace.repeats)].clamp(max=-1e-7)
            loss = loss - torch.log(-torch.expm1(lp)).mean()
    return loss


def conditional_kl(logits, old):
    """Sum of forward KL over generated positions, including EOS if sampled."""
    live = logits.float().log_softmax(-1)
    anchor = old.to(device=live.device, dtype=torch.float32).log_softmax(-1)
    return (live.exp() * (live - anchor)).sum()


def trajectory_terms(logits, targets, anchor):
    # Checkpoint vocab-wide temporaries. The one frozen trajectory stays on host.
    logps, divergence = [], logits.new_zeros((), dtype=torch.float32)
    for start in range(0, len(targets), 32):
        end = start + 32
        chunk = logits[start:end]
        old = anchor[start:end]
        divergence = divergence + checkpoint(
            conditional_kl, chunk, old, use_reentrant=False
        )
        filtered = TopKLogitsWarper(20)(None, chunk.float())
        filtered = TopPLogitsWarper(0.95)(None, filtered)
        logps.append(filtered.log_softmax(-1).gather(1, targets[start:end, None])[:, 0])
    return torch.cat(logps), divergence / len(targets)


def _hidden_and_head(model, ids, start):
    if dist.is_initialized():
        return None, None
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    backbone = getattr(base, "model", None) or getattr(base, "transformer", None)
    if (
        backbone is not None
        and head is not None
        and getattr(getattr(base, "config", None), "final_logit_softcapping", None)
        is None
    ):
        return backbone(input_ids=ids, use_cache=False).last_hidden_state[0, start:], head
    return None, None


def _trajectory_terms_hidden(hidden, head, targets, anchor_hidden):
    logps, divergence = [], hidden.new_zeros((), dtype=torch.float32)

    def _kl_chunk(h, old_h):
        with torch.no_grad():
            old_logits = head(old_h.to(device=h.device))
        return conditional_kl(head(h), old_logits)

    def _logp_chunk(h, y):
        filtered = TopKLogitsWarper(20)(None, head(h).float())
        filtered = TopPLogitsWarper(0.95)(None, filtered)
        return filtered.log_softmax(-1).gather(1, y[:, None])[:, 0]

    for start in range(0, len(targets), 32):
        end = start + 32
        h_chunk = hidden[start:end]
        a_chunk = anchor_hidden[start:end]
        y_chunk = targets[start:end]
        divergence = divergence + checkpoint(
            _kl_chunk, h_chunk, a_chunk, use_reentrant=False
        )
        logps.append(checkpoint(_logp_chunk, h_chunk, y_chunk, use_reentrant=False))
    return torch.cat(logps), divergence / len(targets)


def online_backward(
    task, prefix, paths, utilities, params, frozen, use_anchor, price, outside_support
):
    total = 0.0
    mean = sum(utilities) / len(utilities)
    for tokens, reward in zip(paths, utilities, strict=True):
        ids = torch.tensor([list(prefix) + list(tokens)], device=task.device)
        start = len(prefix) - 1
        targets = ids[0, len(prefix) :]

        def response_logits():
            return task.model(input_ids=ids[:, :-1], use_cache=False).logits[0, start:]

        with use_anchor(params, frozen), torch.no_grad():
            anchor_h, head = _hidden_and_head(task.model, ids[:, :-1], start)
            if anchor_h is not None:
                anchor_h = anchor_h.detach().to("cpu", copy=True)
            else:
                anchor = response_logits().detach().to("cpu", copy=True)
        was_training = task.model.training
        dropouts = []
        task.model.train()
        for mod in task.model.modules():
            if isinstance(mod, torch.nn.Dropout) and mod.training:
                mod.eval()
                dropouts.append(mod)
        try:
            if anchor_h is not None:
                live_h, _ = _hidden_and_head(task.model, ids[:, :-1], start)
                logps, kl = _trajectory_terms_hidden(live_h, head, targets, anchor_h)
            else:
                logits = response_logits()
                logps, kl = trajectory_terms(logits, targets, anchor)
        finally:
            for mod in dropouts:
                mod.train()
            task.model.train(was_training)
        supported = torch.isfinite(logps).all().int()
        if dist.is_initialized():
            dist.all_reduce(supported, op=dist.ReduceOp.MIN)
        if not supported.item():
            raise outside_support
        # RLOO sums trajectory score functions. A constant scale preserves the
        # sequence objective for short, long and terminated responses alike.
        pg = score_term(logps, reward, mean, len(paths))
        (pg / 4 + price * kl / len(paths)).backward()
        total += kl.detach().item() / len(paths)
    return total


def update_price(price, divergence, target=0.04):
    # Projected dual ascent in log price.
    error = max(-0.2, min(0.2, divergence - target))
    return min(3.0, max(0.02, price * math.exp(error)))
