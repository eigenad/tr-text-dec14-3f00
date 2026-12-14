"""Budgeted offline-to-online Affine trainer. Only a measured candidate is published."""

import math
import os
import random
import time
from collections import OrderedDict
from contextlib import contextmanager, nullcontext

import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers import (
    GenerationConfig,
    StoppingCriteria,
    StoppingCriteriaList,
    TopKLogitsWarper,
    TopPLogitsWarper,
)

from .affine_contract import (
    MAX_NEW,
    SAMPLES,
    LoopCounter,
    detect_loop_48x10,
    comparison,
    grade,
    grade_panel,
    panel_fingerprint,
    probe_rewards,
    question,
    sample_seed,
)
from .affine_offline import (
    contrastive,
    examples,
    loop_entry_loss,
    prompt_tokens,
    rft_loss,
    round_objective,
)
from .affine_refinement import decision_loss, online_backward, update_price
from .checkpoints import Snapshots, export
from .data import destination
from .model import local
from .reinforcement import online_split


AFFINE_OFFLINE_MAX_LEN = 16384
AFFINE_ONLINE_MAX_LEN = 4096
AFFINE_EVAL_MAX_LEN = 8192


class OutsideSupport(Exception):
    pass


class BudgetExpired(Exception):
    pass


def before(deadline, device):
    ready = time.monotonic() < deadline
    if dist.is_initialized():
        flag = torch.tensor(int(ready), device=device)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN)
        ready = bool(flag.item())
    return ready


class Terminal(StoppingCriteria):
    def __init__(self, width, deadline):
        self.width = width
        self.deadline = deadline
        self.expired = False
        self.counters = []
        self.ends = []

    def __call__(self, ids, scores, **kwargs):
        if not self.counters:
            self.counters = [LoopCounter() for _ in ids]
            self.ends = [None for _ in ids]
        self.expired |= time.monotonic() >= self.deadline
        for i, token in enumerate(ids[:, -1].tolist()):
            if self.ends[i] is None and self.counters[i].push(token) == 10:
                self.ends[i] = ids.shape[1] - self.width
        return ids.new_tensor(
            [self.expired or n is not None for n in self.ends], dtype=torch.bool
        )


@torch.no_grad()
def draw(
    task,
    prefix,
    q,
    row_index,
    deadline,
    limit=MAX_NEW,
    *,
    key=None,
    raw=False,
    batch_lanes=False,
):
    model, tok = task.model, task.tok
    length = min(limit, MAX_NEW, model.config.max_position_embeddings - len(prefix))
    if limit == MAX_NEW and length < MAX_NEW:
        raise ValueError("original context cannot hold prompt plus the evaluation cap")
    if length < 1:
        raise ValueError("question has no generation context")
    ids = torch.tensor([prefix], device=task.device)
    key = task.args.task_id if key is None else key
    eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    eos = tok.eos_token_id if eos is None else eos
    ends = {
        v
        for v in [*(eos if isinstance(eos, list) else [eos]), tok.eos_token_id]
        if v is not None
    }
    pad = tok.pad_token_id
    if pad is None:
        pad = next((x for x in ends if x is not None), 0)

    def make_cfg(num_return):
        return GenerationConfig(
            do_sample=True,
            temperature=1.0,
            top_p=0.95,
            top_k=20,
            num_return_sequences=num_return,
            max_new_tokens=length,
            use_cache=True,
            eos_token_id=sorted(ends) or None,
            pad_token_id=pad,
        )

    model.eval()
    with torch.random.fork_rng(
        devices=[task.device] if task.device.type == "cuda" else []
    ):
        sequences = []
        if dist.is_initialized():
            model.unshard()
        try:
            batched_ok = False
            if batch_lanes and SAMPLES > 1:
                stop = Terminal(len(prefix), deadline)
                torch.manual_seed(sample_seed(key, row_index, 0))
                try:
                    generated = model.generate(
                        input_ids=ids,
                        attention_mask=torch.ones_like(ids),
                        generation_config=make_cfg(SAMPLES),
                        stopping_criteria=StoppingCriteriaList([stop]),
                        synced_gpus=dist.is_initialized(),
                    )
                    if not before(deadline, task.device):
                        raise BudgetExpired
                    if generated.shape[0] == SAMPLES:
                        for lane in range(SAMPLES):
                            seq = generated[lane, len(prefix) :].tolist()
                            cut = stop.ends[lane] if lane < len(stop.ends) else None
                            sequences.append(seq[:cut] if cut else seq)
                        batched_ok = True
                except torch.cuda.OutOfMemoryError:
                    if task.device.type == "cuda":
                        torch.cuda.empty_cache()
                    sequences = []
            if not batched_ok:
                cfg = make_cfg(1)
                for lane in range(SAMPLES):
                    stop = Terminal(len(prefix), deadline)
                    torch.manual_seed(sample_seed(key, row_index, lane))
                    generated = model.generate(
                        input_ids=ids,
                        attention_mask=torch.ones_like(ids),
                        generation_config=cfg,
                        stopping_criteria=StoppingCriteriaList([stop]),
                        synced_gpus=dist.is_initialized(),
                    )
                    if not before(deadline, task.device):
                        raise BudgetExpired
                    seq = generated[0, len(prefix) :].tolist()
                    sequences.append(
                        seq[: stop.ends[0]] if stop.ends and stop.ends[0] else seq
                    )
        finally:
            if dist.is_initialized():
                model.reshard()
    if not before(deadline, task.device):
        raise BudgetExpired
    group = []
    for seq in sequences:
        for j, token in enumerate(seq):
            if token in ends:
                seq = seq[: j + 1]
                break
        group.append(seq)
    # Some thinking-model tokenizers register </think> as a special token.
    # Remove structural EOS/padding only, retaining reasoning boundaries for grading.
    visible = [seq[:-1] if seq and seq[-1] in ends else seq for seq in group]
    strings = tok.batch_decode(visible, skip_special_tokens=False)
    if raw:
        return list(zip(group, strings))
    rewards = grade(
        q, list(zip(group, strings)), task.args.dataset_type.get("reward_functions")
    )
    return group, rewards


@contextmanager
def _grad_checkpoint_mode(model, enabled):
    """Enable gradient checkpointing (requires training=True) while keeping Dropout deterministic."""
    if not enabled:
        yield
        return
    was_training = model.training
    dropouts = []
    model.train()
    for mod in model.modules():
        if isinstance(mod, torch.nn.Dropout) and mod.training:
            mod.eval()
            dropouts.append(mod)
    try:
        yield
    finally:
        for mod in dropouts:
            mod.train()
        model.train(was_training)


def _response_hidden_and_head(model, ids, start):
    """Run backbone only so full (L, vocab) logits are never materialized on large-vocab models."""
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
        hidden = backbone(input_ids=ids, use_cache=False).last_hidden_state[0, start:]
        return hidden, head
    return None, None


def path_statistics(
    task, prefix, response, *, reference=False, sampling=False, frozen=False
):
    """Observed log likelihoods and sparse, full-vocabulary anchor distributions."""
    ids = torch.tensor([list(prefix) + list(response)], device=task.device)
    targets = ids[0, len(prefix) :]
    grad_enabled = not (reference or frozen)
    context = task.model.disable_adapter() if reference else nullcontext()
    stride = max(1, math.ceil(len(response) / 8))

    def _chunk_from_logits(logits, y):
        logits = logits.float()
        if sampling:
            truncated = TopKLogitsWarper(20)(None, logits)
            truncated = TopPLogitsWarper(0.95)(None, truncated)
            return truncated.log_softmax(-1).gather(1, y[:, None])[:, 0]
        return -F.cross_entropy(logits, y, reduction="none")

    with (
        context,
        _grad_checkpoint_mode(task.model, grad_enabled),
        torch.set_grad_enabled(grad_enabled),
    ):
        hidden, head = _response_hidden_and_head(
            task.model, ids[:, :-1], len(prefix) - 1
        )
        pieces = []
        if hidden is not None:

            def _chunk_from_hidden(h, y):
                return _chunk_from_logits(head(h), y)

            for h_chunk, y in zip(hidden.split(64), targets.split(64)):
                if grad_enabled and h_chunk.requires_grad:
                    picked = checkpoint(
                        _chunk_from_hidden, h_chunk, y, use_reentrant=False
                    )
                else:
                    picked = _chunk_from_hidden(h_chunk, y)
                if sampling:
                    supported = torch.isfinite(picked).all().int()
                    if dist.is_initialized():
                        dist.all_reduce(supported, op=dist.ReduceOp.MIN)
                    if not bool(supported.item()):
                        raise OutsideSupport
                pieces.append(picked)
            anchor = head(hidden[::stride]).float().log_softmax(-1)
        else:
            z = task.model(input_ids=ids[:, :-1], use_cache=False).logits[
                0, len(prefix) - 1 :
            ]
            for logits, y in zip(z.split(64), targets.split(64)):
                if grad_enabled and logits.requires_grad:
                    picked = checkpoint(
                        _chunk_from_logits, logits, y, use_reentrant=False
                    )
                else:
                    picked = _chunk_from_logits(logits, y)
                if sampling:
                    supported = torch.isfinite(picked).all().int()
                    if dist.is_initialized():
                        dist.all_reduce(supported, op=dist.ReduceOp.MIN)
                    if not bool(supported.item()):
                        raise OutsideSupport
                pieces.append(picked)
            anchor = z[::stride].float().log_softmax(-1)
        return torch.cat(pieces), anchor


def path(task, prefix, trace, sampling=False):
    base, ref = path_statistics(task, prefix, trace, reference=True)
    live, current = path_statistics(task, prefix, trace, sampling=sampling)
    kl = F.kl_div(current, ref, log_target=True, reduction="batchmean")
    return live, base, kl


@contextmanager
def use_anchor(params, frozen):
    # FSDP2 parameters are sharded. Swap local values only between completed
    # updates and restore them before building the live autograd graph.
    with torch.no_grad():
        originals = [local(p).detach().clone() for p in params]
        try:
            for p, value in zip(params, frozen):
                local(p).copy_(value)
            yield
        finally:
            for p, value in zip(params, originals):
                local(p).copy_(value)


def adapter_rate(model):
    """Scale a coordinate update to the hidden-width norm and LoRA multiplier."""
    width = model.get_input_embeddings().weight.shape[-1]
    adapter = model.peft_config["default"]
    return min(0.001, 5e-5 * math.sqrt(4096 / width) * adapter.r / adapter.lora_alpha)


def train_affine(
    task, train_rows, dev, calib, folder, *, phases=("rft", "contrastive", "on_policy")
):
    args, model, tok = task.args, task.model, task.tok
    spec = args.dataset_type
    start = time.monotonic()
    end = min(
        float(os.getenv("SN56_END", "inf")),
        start + min(2.5, args.hours_to_complete) * 3600,
    )
    span = end - start

    def publish(step, phase, **stats):
        export(
            model,
            tok,
            destination(args),
            dict(
                run=os.getenv("SN56_RUN", args.task_id),
                task="GrpoTask",
                steps=step,
                stage=phase,
                **stats,
            ),
            args.model,
        )

    publish(0, "initial")
    if span <= 0:
        return
    train, held = online_split(
        train_rows, dev, calib, spec.get("field_prompt") or "prompt"
    )
    # Distinct questions, deterministic order, common draws at every look.
    held = [question(row, spec) for row in held]
    context = model.config.max_position_embeddings
    panel = [(q, prompt_tokens(tok, q)) for q in held]
    panel = [(q, p) for q, p in panel if 0 < len(p) < context]
    if not train or not panel:
        return
    snapshots = Snapshots(model, folder)
    params = [p for p in model.parameters() if p.requires_grad]
    base_rate = adapter_rate(model)
    optimizer = torch.optim.AdamW(params, lr=base_rate, weight_decay=0, foreach=False)
    running_kl = 0.0
    limit = min(context, int(os.getenv("SN56_AFFINE_MAX_LEN", str(AFFINE_OFFLINE_MAX_LEN))))
    eval_limit = min(
        MAX_NEW, int(os.getenv("SN56_AFFINE_EVAL_LIMIT", str(AFFINE_EVAL_MAX_LEN)))
    )
    updates = int(os.environ.get("SN56_MAX_STEPS", max(12, 2 * len(train))))
    rng = random.Random(1490)
    order = list(range(len(train)))
    rng.shuffle(order)
    cache = OrderedDict()

    def build_pool(q, prefix):
        prefilled = (
            tok.batch_decode([prefix], skip_special_tokens=False)[0]
            .rstrip()
            .endswith("<think>")
        )
        return (
            examples(
                q,
                tok,
                limit - len(prefix),
                spec.get("reward_functions"),
                prefilled_think=prefilled,
            )
            if len(prefix) < limit
            else None
        )

    def offline(index):
        if index not in cache:
            q = question(train[index], spec)
            prefix = prompt_tokens(tok, q)
            cache[index] = prefix, build_pool(q, prefix)
            if len(cache) > 32:
                cache.popitem(last=False)
        return cache[index]

    held_offline = []
    for q, prefix in panel:
        pool = build_pool(q, prefix)
        if pool and pool.positive:
            held_offline.append((prefix, pool.positive[0].ids))

    @torch.no_grad()
    def offline_panel_loss():
        if not held_offline:
            return math.inf
        model.eval()
        losses = []
        for prefix, trace_ids in held_offline:
            logps, _ = path_statistics(task, prefix, trace_ids, frozen=True)
            val = float(-logps.mean().item())
            if not math.isfinite(val):
                return math.inf
            losses.append(val)
        return sum(losses) / len(losses) if losses else math.inf

    def measure(deadline):
        examples = []
        for i, (q, prefix) in enumerate(panel):
            examples.append(
                (
                    q,
                    draw(
                        task,
                        prefix,
                        q,
                        i,
                        deadline,
                        eval_limit,
                        raw=True,
                        batch_lanes=True,
                    ),
                )
            )
        return panel_metrics(examples)

    def panel_metrics(groups):
        values = [
            sum(scores) / SAMPLES
            for scores in grade_panel(groups, spec.get("reward_functions"))
        ]
        kills = sum(
            detect_loop_48x10(tokens) for _, lanes in groups for tokens, _ in lanes
        )
        return values, kills

    # The baseline's completed rows define one immutable panel and request order.
    probe_rewards([q for q, _ in panel], spec.get("reward_functions"))
    base_offline_loss = offline_panel_loss()
    best_offline_loss = base_offline_loss
    draws = []
    try:
        for i, (q, prefix) in enumerate(panel):
            draws.append(
                (
                    q,
                    draw(
                        task,
                        prefix,
                        q,
                        i,
                        start + 0.18 * span,
                        eval_limit,
                        raw=True,
                        batch_lanes=True,
                    ),
                )
            )
    except BudgetExpired:
        pass
    panel = panel[: len(draws)]
    has_online_panel = bool(panel)
    if not has_online_panel and not held_offline:
        return
    if has_online_panel:
        baseline, incumbent_kills = panel_metrics(draws)
        fingerprint = panel_fingerprint([q for q, _ in panel], tok, spec)
    else:
        baseline, incumbent_kills = [], 0
        fingerprint = panel_fingerprint(held, tok, spec)
    incumbent = baseline
    has_online_publish = False
    snapshots.spill("best")
    steps = 0
    model.eval()
    price = 0.1
    visit = {}
    for phase, finish, quota in (
        ("rft", 0.39, 0.30),
        ("contrastive", 0.66, 0.45),
        ("on_policy", 0.94, 0.25),
    ):
        if phase not in phases:
            continue
        if phase == "on_policy":
            snapshots.restore("best")
            frozen = [local(p).detach().clone() for p in params]
            optimizer = torch.optim.AdamW(
                params, lr=base_rate, weight_decay=0, foreach=False
            )
            price, running_kl = 0.1, 0.0
        boundary = start + finish * span
        train_end = boundary - 0.08 * span
        has_mid = False
        entered = steps
        attempts = max(len(order), math.ceil(updates * quota))
        quota_steps = max(1, math.ceil(updates * quota))
        for i in range(attempts):
            if steps - entered >= quota_steps or not before(train_end, task.device):
                break
            index = order[i % len(order)]
            optimizer.zero_grad(set_to_none=True)
            if phase == "on_policy":
                q = question(train[index], spec)
                prefix = prompt_tokens(tok, q)
                if len(prefix) >= limit:
                    continue
                try:
                    paths, rewards = draw(
                        task,
                        prefix,
                        q,
                        33001 + i,
                        train_end,
                        min(AFFINE_ONLINE_MAX_LEN, limit - len(prefix)),
                        key=f"{args.task_id}:train",
                        batch_lanes=True,
                    )
                except BudgetExpired:
                    break
                utilities = [
                    reward - float(detect_loop_48x10(tokens))
                    for reward, tokens in zip(rewards, paths, strict=True)
                ]
                try:
                    kl_value = online_backward(
                        task,
                        prefix,
                        paths,
                        utilities,
                        params,
                        frozen,
                        use_anchor,
                        price,
                        OutsideSupport,
                    )
                except OutsideSupport:
                    optimizer.zero_grad(set_to_none=True)
                    continue
            else:
                prefix, pool = offline(index)
                if not pool or not pool.positive:
                    continue
                seen = visit.get((phase, index), 0)
                visit[(phase, index)] = seen + 1
                winner = pool.positive[seen % len(pool.positive)]
                if phase == "rft":
                    warm = [winner]
                    if pool.references:
                        cohorts = list(pool.reference_rounds.values())
                        cohort = cohorts[seen % len(cohorts)]
                        reference = cohort[(seen // len(cohorts)) % len(cohort)]
                        if reference.ids != winner.ids:
                            warm.append(reference)
                    kl_value = 0.0
                    for trace in warm:
                        live, _, anchor = path(task, prefix, trace.ids)
                        (
                            (rft_loss(live, pool.weight, limit / 8) + price * anchor)
                            / len(warm)
                        ).backward()
                        kl_value += anchor.detach().item() / len(warm)
                else:
                    buckets = [group for group in (pool.wrong, pool.loops) if group]
                    rounds = list(pool.rounds.values())
                    batch = rounds[seen % len(rounds)] if rounds else []
                    relative = (
                        round_objective(task, prefix, batch, rng, path)
                        if batch
                        else None
                    )
                    if not buckets and relative is None:
                        continue
                    if relative is not None:
                        objective, anchor = relative
                        (objective + 0.05 * anchor).backward()
                    kl_value = 0.0
                    for bucket in buckets:
                        loser = bucket[seen % len(bucket)]
                        live, ref, anchor = path(task, prefix, winner.ids)
                        bad, base_bad, other = path(task, prefix, loser.ids)
                        term = contrastive(
                            live, bad, ref, base_bad, loser.repeats, winner.reward
                        )
                        kl = (anchor + other) / 2
                        ((term + price * kl) / len(buckets)).backward()
                        kl_value += kl.detach().item() / len(buckets)
            if phase != "rft":
                _, pool = offline(index)
                penalty = loop_entry_loss(task, prefix, pool, i, path_statistics)
                if penalty is not None:
                    penalty.backward()
                supervision = decision_loss(task, prefix, pool, i, path_statistics)
                if supervision is not None:
                    supervision.backward()
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
            if hasattr(norm, "full_tensor"):
                norm = norm.full_tensor()
            if not bool(torch.isfinite(norm).all()):
                continue
            # Curvature scales locally with the square of the parameter displacement.
            # Dampen the next displacement when the measured conditional KL rises.
            running_kl = 0.8 * running_kl + 0.2 * max(0.0, kl_value)
            optimizer.param_groups[0]["lr"] = base_rate * min(
                1.0, math.sqrt(0.04 / max(running_kl, 1e-8))
            )
            optimizer.step()
            price = update_price(price, kl_value)
            steps += 1
            if phase == "on_policy" and steps - entered == math.ceil(quota_steps / 2):
                snapshots.spill("mid")
                has_mid = True
        if steps == entered:
            continue
        snapshots.spill("new")
        # The incumbent before this phase defines the endpoints of all blends.
        # Full, mid and barycentric candidates share prompts, lanes and seeds.
        weights = [(0.0, 0.0, 1.0)]
        if phase == "on_policy" and has_mid:
            weights.extend([(0.0, 1.0, 0.0), (0.0, 0.5, 0.5), (0.25, 0.25, 0.5)])
        if incumbent is not baseline:
            weights.append((0.5, 0.0, 0.5))
        if phase == "on_policy" and incumbent is not baseline:
            weights.extend([(0.75, 0.0, 0.25), (0.25, 0.0, 0.75)])
        loop_limit = incumbent_kills
        chosen = False
        online_evaluated = 0
        try:
            if has_online_panel and before(boundary, task.device):
                for base, mid, final in weights:
                    if mid:
                        snapshots.mix((("best", base), ("mid", mid), ("new", final)))
                    elif final != 1.0:
                        snapshots.blend(final)
                    values, kills = measure(boundary)
                    online_evaluated += 1
                    gain, lb, clears = comparison(values, baseline)
                    if (
                        clears
                        and kills <= loop_limit
                        and (sum(values), -kills) > (sum(incumbent), -incumbent_kills)
                    ):
                        publish(
                            steps,
                            phase,
                            base_gain=gain,
                            paired_lb99=lb,
                            prompt_means=values,
                            base_prompt_means=baseline,
                            holdout_loop_kills=kills,
                            phase_start_loop_kills=loop_limit,
                            soup_fraction=final,
                            soup_weights=[base, mid, final],
                            eval_set_fingerprint=fingerprint,
                        )
                        snapshots.spill("selected")
                        chosen = True
                        has_online_publish = True
                        incumbent, incumbent_kills = values, kills
        except BudgetExpired:
            pass
        finally:
            # Never silently fall back to untrained stage="initial" when online eval
            # hit wall-clock budget before scoring any candidate and offline NLL improved.
            if not chosen and online_evaluated == 0 and not has_online_publish and held_offline:
                snapshots.restore("new")
                cur_offline = offline_panel_loss()
                if math.isfinite(cur_offline) and cur_offline < best_offline_loss * (1.0 - 1e-3):
                    publish(
                        steps,
                        f"{phase}_offline_fallback",
                        offline_dev_loss=cur_offline,
                        base_offline_dev_loss=base_offline_loss,
                        eval_set_fingerprint=fingerprint,
                    )
                    snapshots.spill("selected")
                    chosen = True
                    best_offline_loss = cur_offline
            if chosen:
                snapshots.restore("selected")
                snapshots.spill("best")
            snapshots.restore("new")
