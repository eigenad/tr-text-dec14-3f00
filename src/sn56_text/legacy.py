"""text_v8.2 supervised/preference engine, kept verbatim as the certified fallback.

GRPO dispatch lives in ``worker``; this module trains InstructText, Chat and DPO
tasks exactly as the live-H100-certified v8.2 build did.
"""

import json
import math
import os
import random
import time
from contextlib import nullcontext
from itertools import cycle, islice

import torch
import torch.distributed as dist
from safetensors.torch import load_file, save_file
from torch.distributed.tensor import DTensor

from . import data
from .checkpoints import Snapshots, export, primary
from .model import Hybrid, local, mean_across_ranks, reference_logits
from .objectives import (
    preference_loss,
    sequence_logps,
)
from .recovery import (
    MIN_SCALE,
    PROBE_STEPS_MAX,
    decreased_scale,
    increased_scale,
    lr_probe_candidates,
    recovery_lr,
    scale_cap,
)
from .temperature import foldable_head, inverse_temperature


class Task:
    def __init__(self, args, model, tokenizer, device):
        self.args, self.model, self.tok, self.device = args, model, tokenizer, device
        self.kind = args.task_type
        self.kl = (
            float(os.getenv("KL_COEF") or 0) if os.getenv("USE_KL") == "1" else 0.0
        )
        self.cache = {}
        self.limit = getattr(model.config, "max_position_embeddings", 8192)
        if self.kind != "DpoTask":
            self.limit = min(self.limit, 4096)

    def prepare(self, rows):
        spec = self.args.dataset_type
        if self.kind == "GrpoTask":
            # Identical prompts with different rollouts must share a partition.
            prompt_key = spec.get("field_prompt") or "prompt"
            if spec.get("field_sft") or spec.get("field_rollouts"):
                rows = [
                    dict(row, **{prompt_key: row["prompt"]})
                    if prompt_key not in row
                    else row
                    for row in rows
                ]
            grouped = {}
            for row in rows:
                grouped.setdefault(row[prompt_key], []).append(row)
            splits = data.partitions(list(grouped))
            return tuple(
                [row for key in keys for row in grouped[key]] for keys in splits
            )
        prepared, overlong = [], []
        for row in rows:
            if self.kind == "DpoTask":
                item = data.preference(row, spec, self.tok, self.limit)
                examples = item
            else:
                render = data.instruct if self.kind == "InstructTextTask" else data.chat
                item = render(row, spec, self.tok)
                examples = [item]
            if not all(ex and any(y != -100 for y in ex[1][1:]) for ex in examples):
                continue
            if all(len(ex[0]) <= self.limit for ex in examples):
                prepared.append(item)
            elif self.kind != "DpoTask":
                ids, labels = item[0][: self.limit], item[1][: self.limit]
                if any(y != -100 for y in labels[1:]):
                    overlong.append((ids, labels))
        # Whole examples are preferred; clipped ones only rescue a set of long transcripts.
        if len(prepared) < 3:
            prepared += overlong
        strata = None
        if self.kind == "DpoTask" or (self.kind == "InstructTextTask" and not self.kl):

            def strata(item):
                chosen = item[0] if self.kind == "DpoTask" else item
                answer = tuple(t for t in chosen[1] if t != -100)
                return answer if len(answer) <= 16 else None

        return data.partitions(prepared, strata)

    def tensors(self, example):
        ids, labels = example
        return torch.tensor([ids], device=self.device), torch.tensor(
            labels, device=self.device
        )

    def logps(self, example):
        ids, labels = self.tensors(example)
        logits = self.model(input_ids=ids, use_cache=False).logits
        return sequence_logps(logits, labels)

    @torch.no_grad()
    def cache_preferences(self, items):
        self.model.eval()
        guard = (
            self.model.disable_adapter()
            if hasattr(self.model, "peft_config")
            else nullcontext()
        )
        with guard:
            self._fill_cache(items)

    def _fill_cache(self, items):
        for pair in items:
            if id(pair) in self.cache:
                continue
            self.cache[id(pair)] = tuple(float(self.logps(ex).sum()) for ex in pair)

    def supervised(self, item, train, mean_tokens=1.0, components=None):
        if self.kind == "DpoTask":
            chosen, rejected = (self.logps(ex) for ex in item)
            ref = self.cache[id(item)]
            if components is not None:
                components.append(
                    (float(chosen.sum()) - ref[0], float(rejected.sum()) - ref[1])
                )
            return preference_loss(chosen, rejected, ref, regularize=train)
        ids, labels = self.tensors(item)
        base = reference_logits(self.model, ids) if self.kl else None
        z = self.model(input_ids=ids, use_cache=False).logits
        nll = -sequence_logps(z, labels)
        loss = nll.mean()
        if components is not None:
            components.append((float(nll[0]), float(nll[1:].sum())))
        if self.kl:
            mask = labels != -100
            loss += (
                self.kl
                * mask.sum()
                / mean_tokens
                * reverse_kl(z[:, mask], base[:, mask])
            )
        return loss

    def batch_loss(self, items):
        # Each row contributes equal mass. Right padding is downstream of
        # all scored positions, and never appears in the shifted labels.
        pairs = self.kind == "DpoTask"
        examples = [ex for pair in items for ex in pair] if pairs else items
        width = max(len(ex[0]) for ex in examples)
        ids = torch.zeros((len(examples), width), dtype=torch.long, device=self.device)
        for i, (tokens, _) in enumerate(examples):
            ids[i, : len(tokens)] = ids.new_tensor(tokens)
        logits = self.model(input_ids=ids, use_cache=False).logits
        lps = [
            sequence_logps(logits[i : i + 1, : len(y)], ids.new_tensor(y))
            for i, (_, y) in enumerate(examples)
        ]
        if pairs:
            losses = [
                preference_loss(lps[2 * i], lps[2 * i + 1], self.cache[id(pair)], True)
                for i, pair in enumerate(items)
            ]
        else:
            losses = [-lp.mean() for lp in lps]
        return torch.stack(losses).mean()

    @torch.no_grad()
    def measure(self, dev, diagnostics=None):
        self.model.eval()
        dev = dev[:32]
        mean_tokens = (
            supervised_count(dev) if self.kl and self.kind != "DpoTask" else 1.0
        )
        components = [] if diagnostics is not None else None
        values = [
            float(self.supervised(item, False, mean_tokens, components)) for item in dev
        ]
        if components:
            names = (
                ("dev_chosen_logratio", "dev_rejected_logratio")
                if self.kind == "DpoTask"
                else ("dev_first_target_nll", "dev_remaining_nll_sum")
            )
            for name, series in zip(names, zip(*components)):
                diagnostics[name] = sum(series) / len(series)
        return mean_across_ranks(sum(values) / len(values), self.device)

    @torch.no_grad()
    def calibrate(self, calib, folder):
        if self.kind not in {"InstructTextTask", "ChatTask"} or self.kl:
            return 1.0
        weight = foldable_head(self.model)
        if weight is None:
            return 1.0
        paths = []
        for number, item in enumerate(calib[:32]):
            ids, y = self.tensors(item)
            z = self.model(input_ids=ids, use_cache=False).logits[0, :-1]
            indices = (y[1:] != -100).nonzero().flatten()
            # Deterministic token subsample with equal total mass per example.
            indices = indices[:: max(1, math.ceil(len(indices) / 64))]
            path = folder / f"cal-{number}.safetensors"
            save_file(
                {"scores": z[indices].cpu().contiguous(), "ids": y[1:][indices].cpu()},
                path,
            )
            paths.append(path)

        def samples():
            for path in paths:
                batch = load_file(path)
                yield (
                    batch["scores"],
                    batch["ids"],
                    1 / (len(paths) * len(batch["ids"])),
                )

        scale = inverse_temperature(samples)
        local(weight).mul_(scale)
        return scale


def reclaim_unused_calibration(task, model, train_rows, calib):
    """Keep the dev split independent, but do not strand rows no calibration can use."""
    if task.kind == "DpoTask" or task.kl or foldable_head(model) is None:
        return [*train_rows, *calib], []
    return train_rows, calib


def supervised_count(items):
    return sum(sum(label != -100 for label in labels) for _, labels in items) / len(
        items
    )


def reverse_kl(policy, reference):
    p = policy.float().log_softmax(-1)
    return (p.exp() * (p - reference.float().log_softmax(-1))).sum(-1).mean()


def shuffled_epochs(rows):
    rng = random.Random(421)
    while True:
        epoch = list(rows)
        rng.shuffle(epoch)
        yield from epoch


def _tune_backward(task, rows, batch_size, world, pref, mean_tokens):
    width = (
        max(len(ex[0]) for pair in rows for ex in pair)
        if pref
        else max(len(ex[0]) for ex in rows)
    )
    if world > 1 or (pref and width > 256):
        for row in rows:
            (task.supervised(row, True, mean_tokens) / batch_size).backward()
    else:
        chunk = max(1, 512 // (width * (2 if pref else 1)))
        for at in range(0, batch_size, chunk):
            group = rows[at : at + chunk]
            (task.batch_loss(group) * len(group) / batch_size).backward()


def probe_learning_rate(
    task,
    model,
    snapshots,
    train_rows,
    dev,
    base_lr,
    width,
    batch_size,
    world,
    rank,
    mean_tokens,
    remaining,
    limit,
):
    """3-point 4-step in-process LR range probe on dev for full-weight SFT recovery (PR #1505).

    All candidates run identical micro-batches from the exact restored initial weights and
    are ranked on independent dev loss. Restores initial weights before returning.
    """
    candidates = lr_probe_candidates(base_lr, width)
    if (
        len(candidates) <= 1
        or os.getenv("SN56_LR_PROBE") == "0"
        or not dev
        or len(train_rows) < batch_size * world
        or remaining() < min(60.0, task.args.hours_to_complete * 600)
    ):
        return base_lr, {}
    probe_steps = min(PROBE_STEPS_MAX, max(2, limit // 8))
    probe_stream = shuffled_epochs(train_rows)
    batches = [list(islice(probe_stream, batch_size * world)) for _ in range(probe_steps)]
    trainable = [p for p in model.parameters() if p.requires_grad]
    snapshots.spill("probe_init")
    init_dev = task.measure(dev)
    best_lr = base_lr
    best_score = init_dev
    scores = {}
    try:
        for idx, cand_lr in enumerate(candidates):
            if idx > 0:
                if remaining() < min(60.0, task.args.hours_to_complete * 600):
                    break
                snapshots.restore("probe_init")
            opt = torch.optim.AdamW(trainable, lr=cand_lr, weight_decay=0.01, foreach=False)
            ok = True
            for global_batch in batches:
                opt.zero_grad(set_to_none=True)
                model.train()
                rows = global_batch[rank * batch_size : (rank + 1) * batch_size]
                _tune_backward(task, rows, batch_size, world, False, mean_tokens)
                grad = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                norm = float(grad.full_tensor() if isinstance(grad, DTensor) else grad)
                if not math.isfinite(norm):
                    ok = False
                    break
                if norm > 0.0:
                    opt.step()
            score = task.measure(dev) if ok else math.inf
            scores[f"{cand_lr:.2e}"] = score if math.isfinite(score) else None
            if math.isfinite(score) and score < best_score:
                best_score = score
                best_lr = cand_lr
            # If base_lr already cuts dev loss by >=45% in 4 steps, it is not stalled;
            # skip aggressive step-ups to avoid overshooting pretrained representations.
            if (
                idx == 0
                and math.isfinite(score)
                and math.isfinite(init_dev)
                and init_dev > 0.0
                and score <= 0.55 * init_dev
            ):
                break
    finally:
        snapshots.restore("probe_init")
    report = {
        "stage": "lr_probe",
        "base_lr": base_lr,
        "selected_lr": best_lr,
        "probe_steps": probe_steps,
        "init_dev": init_dev if math.isfinite(init_dev) else None,
        "best_dev": best_score if math.isfinite(best_score) else None,
        "scores": scores,
    }
    if primary():
        print(json.dumps(report), flush=True)
    return best_lr, report


def train_v82(args, model, tokenizer, device, folder):
    task = Task(args, model, tokenizer, device)
    train_rows, dev, calib = task.prepare(
        data.rows(data.dataset_file(args.task_id, args.dataset))
    )
    train_rows, calib = reclaim_unused_calibration(task, model, train_rows, calib)
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    pref = task.kind == "DpoTask"
    tune = pref or (task.kind == "InstructTextTask" and not task.kl)
    batch_size = min(len(train_rows), 8 if pref else 4) if tune else 1
    stream = shuffled_epochs(train_rows) if tune else cycle(train_rows)
    global_batch = list(islice(stream, batch_size * world))
    fill_after_save = pref and hasattr(model, "peft_config")
    if pref:
        pending = global_batch if fill_after_save else train_rows
        task.cache_preferences(pending + dev)
    mean_tokens = supervised_count(train_rows) if task.kl and not pref else 1.0
    snapshots = Snapshots(model, folder)
    deadline = float(
        os.getenv("SN56_END", time.monotonic() + 3600 * args.hours_to_complete)
    )
    run_id = os.getenv("SN56_RUN", args.task_id)
    epoch_steps = max(1, math.ceil(len(train_rows) / (world * batch_size)))
    planned = (4 if tune else 2) * epoch_steps
    if pref:
        planned = max(planned, min(80, 12 * epoch_steps))
    limit = int(os.getenv("SN56_MAX_STEPS", str(planned)))
    interval = max(2, math.ceil(limit / (8 if tune else 4)))
    if tune:
        interval = min(interval, max(2, math.ceil(epoch_steps / 2)))

    def remaining():
        left = deadline - time.monotonic()
        if dist.is_initialized():
            value = torch.tensor(left, device=device)
            dist.all_reduce(value, op=dist.ReduceOp.MIN)
            left = value.item()
        return left

    probe_info = {}
    base_lr = 0.0
    if tune:
        width = model.get_input_embeddings().weight.shape[-1]
        base_lr = max(1e-5, 0.01 * min(1.0, (16 / width) ** 1.5))
        lr = base_lr
        if not pref:
            lr, probe_info = probe_learning_rate(
                task,
                model,
                snapshots,
                train_rows,
                dev,
                base_lr,
                width,
                batch_size,
                world,
                rank,
                mean_tokens,
                remaining,
                limit,
            )
        opt = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=lr,
            weight_decay=0.01,
            foreach=False,
        )
    else:
        lr = 2e-5 if hasattr(model, "peft_config") else 4e-5
        base_lr = lr
        opt = Hybrid(model, lr)
    rate_scale = 1.0
    probed_up = bool(probe_info) and lr > base_lr * (1.0 + 1e-6)
    rate_ceiling = scale_cap(tune=tune, pref=pref, probed_up=probed_up)
    best = math.inf
    saved = 0
    unstable = 0
    metrics = {}
    if probe_info:
        metrics["probe_lr"] = probe_info["selected_lr"]

    def publish(i, **extra):
        nonlocal saved
        metrics.update(extra, run=run_id, steps=i, task=task.kind)
        export(model, tokenizer, data.destination(args), metrics, args.model)
        saved += 1

    for i in range(1, limit + 1):
        if i > 1 and remaining() < min(120.0, args.hours_to_complete * 180):
            break
        if fill_after_save and i > 1:
            task.cache_preferences(train_rows)
            fill_after_save = False
        opt.zero_grad()
        if not tune:
            opt.set_scale(rate_scale)
        model.train()
        if i > 1:
            global_batch = list(islice(stream, batch_size * world))
        rows = global_batch[rank * batch_size : (rank + 1) * batch_size]
        if tune:
            warmup = max(1, math.ceil(limit * 0.08))
            progress = max(0, i - warmup) / max(1, limit - warmup)
            opt.param_groups[0]["lr"] = recovery_lr(
                base_lr, lr, rate_scale, progress, min(1, i / warmup)
            )
            # Long inputs still fit the existing bs=1 path. Distributed
            # workers issue equal numbers of forwards/backwards.
            _tune_backward(task, rows, batch_size, world, pref, mean_tokens)
        else:
            task.supervised(rows[0], True, mean_tokens).backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        norm = float(grad.full_tensor() if isinstance(grad, DTensor) else grad)
        unstable = 0 if math.isfinite(norm) else unstable + 1
        if unstable > 8:
            break
        if norm > 0.0 and not unstable:
            opt.step()
        elif saved:
            continue
        if not saved or i % interval == 0 or i == limit:
            if not saved:
                publish(i, stage="early", max_dev_prompt_kl=0.0)
            event = {}
            raw_score = task.measure(dev, event if tune else None)
            score = raw_score
            alpha = 1.0
            mixed_candidates = not tune and best < math.inf
            if mixed_candidates:
                snapshots.spill("new")
                for proportion in (0.25, 0.5, 0.75):
                    snapshots.blend(proportion)
                    mixed = task.measure(dev)
                    if mixed < score:
                        score, alpha = mixed, proportion
                snapshots.blend(alpha)
            selected = math.isfinite(score) and score < best
            if selected:
                rate_scale = increased_scale(
                    rate_scale,
                    best,
                    raw_score,
                    cap=rate_ceiling,
                    progress=i / max(1, limit),
                )
                best = score
                snapshots.spill("best")
                publish(
                    i,
                    stage="dev",
                    dev_loss=best,
                    max_dev_prompt_kl=0.0,
                    soup_alpha=alpha,
                    lr_scale=rate_scale,
                )
            if primary():
                event = {
                    "step": i,
                    "score": score,
                    "selected": selected,
                    "lr_scale": rate_scale,
                    **event,
                }
                event.update(lr=opt.param_groups[0]["lr"] if tune else opt.lr)
                if tune:
                    event["grad_norm"] = norm
                print(
                    json.dumps(event),
                    flush=True,
                )
            if not selected and best < math.inf:
                snapshots.restore("best")
                # A validation rebound invalidates both the attempted direction
                # and optimizer moments measured at the rejected parameters.
                if tune:
                    opt.state.clear()
                else:
                    opt.reset()
                rate_scale = decreased_scale(rate_scale)
                rate_ceiling = min(rate_ceiling, rate_scale)
                if rate_scale < MIN_SCALE:
                    break
    if best < math.inf and remaining() > 2:
        snapshots.blend(0.0)
        model.eval()
        scale = task.calibrate(calib, folder)
        if scale != 1.0:
            score = task.measure(dev)
            if score < best:
                publish(
                    metrics["steps"],
                    stage="calibrated",
                    dev_loss=score,
                    inverse_temperature=scale,
                )
    if not saved:
        raise RuntimeError("training produced no eligible checkpoint")

