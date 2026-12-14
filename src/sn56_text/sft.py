"""text_v9 supervised and preference engine: InstructTextTask, ChatTask, DpoTask.

Objective. The validator's instruct/chat score is the flat mean over held-out
examples of each example's token-mean cross-entropy (eval batch size 1), plus
``KL_COEF`` times the token-averaged KL to the base model on KL tasks; the DPO
score is the mean pairwise -log sigmoid(0.1 * margin). Every optimizer step
draws ``batch`` examples (or pairs) and minimises exactly that per-example mean,
whatever micro-batch layout carries them.

Compute. Examples go through the cheaper exact layout (right-padded rows, or
FFD-packed rows with restarted positions on pure-attention stacks); only scored
positions reach the output head, and their FP32 cross-entropy is checkpointed
chunk by chunk. The micro-batch token budget is measured on the device.

Search. A short multi-rate probe with an anneal ranks learning rates on an
independent dev split (covering clean optima and PR #1505 recovery rates). The
main run opens at the probed rate and decays into a horizon-corrected base under
warmup-stable-decay. Wall-clock is replanned from measured step times. A run
anneals early when dev loss is worse than its best by more than two paired
standard errors twice, or has not improved for three evaluations, without
discarding optimizer moments; a run still improving at its planned end is
followed by a doubled horizon. Spare budget restarts at neighbouring rates and
the runs finish in a greedy weight soup (interpolation for adapters).
"""

import json
import math
import os
import random
import time
from contextlib import contextmanager, nullcontext

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.tensor import DTensor
from torch.utils.checkpoint import checkpoint

from . import data, schedule
from .checkpoints import export, primary
from .memory import Shape
from .model import local
from .packing import CostModel, packed_batch, padded_batch, plan_micro_batches, scored_count
from .soup import ParamStore, greedy_soup, interpolate, weighted_soup
from .temperature import foldable_head

CE_CHUNK = 4096
HIDDEN_CE_CHUNK = 2048
DEV_LIMIT = 1000
CALIB_LIMIT = 128
PROBE_DEV = 192
NEFTUNE_ALPHA = float(os.getenv("SN56_NEFTUNE_ALPHA", "1.0"))
ROW_LOSS_ALPHA = float(os.getenv("SN56_ROW_ALPHA", "0.25"))
ROW_LOSS_CAP = float(os.getenv("SN56_ROW_CAP", "30.0"))
MAX_TRAJECTORIES = 16
MAX_SOUP_SLOTS = 20
PACKABLE = {
    "llama", "mistral", "qwen2", "qwen3", "gemma", "gemma2", "gemma3_text", "phi3",
    "olmo", "olmo2", "granite", "starcoder2", "smollm3", "qwen2_moe", "qwen3_moe",
    "mixtral", "cohere", "cohere2", "stablelm", "glm", "glm4", "helium", "ministral",
    "phi", "exaone4", "arcee", "apertus", "seed_oss",
}
STATEFUL_HINTS = ("mamba", "deltanet", "linearattention", "rwkv", "shortconv", "ssm", "recurrent", "retention")
BETA = 0.1
CHOSEN_NLL_WEIGHT = 0.2


def log(**event):
    if primary():
        print(json.dumps(event, default=float), flush=True)


def world():
    return (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)


def text_config(model):
    config = model.config
    return config.get_text_config() if hasattr(config, "get_text_config") else config


def eval_sequence_len(model, configured=4096):
    """Axolotl eval sequence_len: half the context when it is below twice the default."""
    max_pos = getattr(text_config(model), "max_position_embeddings", None)
    if max_pos and max_pos < 2 * configured:
        configured = math.ceil(max_pos / 2)
    return configured


def packing_safe(model):
    cfg = text_config(model)
    if (getattr(cfg, "model_type", "") or "") not in PACKABLE:
        return False
    kinds = getattr(cfg, "layer_types", None)
    if kinds and any(k not in {"full_attention", "sliding_attention", "chunked_attention"} for k in kinds):
        return False
    if getattr(cfg, "_attn_implementation", "sdpa") not in {
        "sdpa", "eager", "flash_attention_2", "flash_attention_3", "flex_attention",
    }:
        return False
    return not any(
        any(h in type(m).__name__.lower() for h in STATEFUL_HINTS) for m in model.modules()
    )


@contextmanager
def scored_head(model, select):
    """Route only scored hidden states through the output head.

    Causal-LM heads compute ``lm_head(hidden)`` followed by elementwise
    post-processing (soft-capping, logit scales), so selecting rows first is
    exact and never materialises unscored logits.
    """
    if select is None:
        yield
        return
    head = model.get_output_embeddings()

    def hook(module, args, kwargs):
        if args:
            return (args[0][select],) + tuple(args[1:]), kwargs
        kwargs["input"] = kwargs["input"][select]
        return args, kwargs

    handle = head.register_forward_pre_hook(hook, with_kwargs=True)
    try:
        yield
    finally:
        handle.remove()


@contextmanager
def neftune_noise(model, alpha):
    """Training-only NEFTune uniform noise on input embeddings (disabled in eval/probe/devfit)."""
    if not alpha or alpha <= 0.0:
        yield
        return
    emb = model.get_input_embeddings()
    if emb is None:
        yield
        return

    def hook(module, _args, output):
        if not module.training:
            return output
        tensor = output[0] if isinstance(output, tuple) else output
        if not torch.is_tensor(tensor) or tensor.ndim < 2 or tensor.numel() == 0:
            return output
        dims = float(tensor.shape[-2] * tensor.shape[-1])
        mag = float(alpha) / math.sqrt(max(1.0, dims))
        noise = torch.empty_like(tensor).uniform_(-mag, mag)
        noisy = tensor + noise
        return (noisy,) + output[1:] if isinstance(output, tuple) else noisy

    handle = emb.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def _token_nll(z, y):
    return F.cross_entropy(z.float(), y, reduction="none")


def _token_kl(z, r):
    p = z.float().log_softmax(-1)
    return (p.exp() * (p - r.float().log_softmax(-1))).sum(-1)


def _linear_nll(h, weight, bias, targets, softcap):
    if not torch.is_autocast_enabled() and h.dtype != weight.dtype:
        h = h.to(weight.dtype)
    z = F.linear(h, weight, bias).float()
    if softcap:
        z = softcap * torch.tanh(z / softcap)
    return F.cross_entropy(z, targets, reduction="none")


def chunked_hidden_nll(hidden, weight, bias, targets, softcap=None):
    """Project scored hidden rows and compute FP32 NLL in chunks without materialising (N, V) logits."""
    if hidden.shape[0] == 0:
        return hidden.new_zeros(0, dtype=torch.float32)
    need_ckpt = torch.is_grad_enabled() and (hidden.requires_grad or weight.requires_grad)
    pieces = []
    for h_c, y_c in zip(hidden.split(HIDDEN_CE_CHUNK), targets.split(HIDDEN_CE_CHUNK)):
        if need_ckpt:
            pieces.append(
                checkpoint(
                    _linear_nll,
                    h_c,
                    weight,
                    bias,
                    y_c,
                    softcap,
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
            )
        else:
            pieces.append(_linear_nll(h_c, weight, bias, y_c, softcap))
    return torch.cat(pieces) if pieces else hidden.new_zeros(0, dtype=torch.float32)


@contextmanager
def capture_head_hidden(model, select):
    """Capture only scored hidden rows entering lm_head, bypassing full (B, L, V) projection."""
    head = model.get_output_embeddings()
    box = {"hidden": None}
    had_instance = "forward" in head.__dict__
    prev = head.__dict__.get("forward")

    def intercept(x, *args, **kwargs):
        box["hidden"] = x[select]
        return F.linear(x.reshape(-1, x.shape[-1])[:0], head.weight, head.bias)

    head.forward = intercept
    try:
        yield box
    finally:
        if had_instance:
            head.forward = prev
        else:
            head.__dict__.pop("forward", None)


def hybrid_example_weights(items, alpha, cap, smooth_tau=0.0):
    """Per-example weights summing to 1.0 blending token-micro and macro-aligned loss.

    When ``smooth_tau > 0``, uses smooth floored macro mass ``c / (c + smooth_tau)``:
    nearly uniform per-example weight across medium/long responses while capping
    per-token gradient variance on tiny responses at ``1 / (c + smooth_tau)``.
    """
    counts = [scored_count(labels) for _, labels in items]
    total_tok = sum(counts)
    if total_tok <= 0:
        return [1.0 / max(1, len(items))] * len(items)
    a = max(0.0, min(1.0, float(alpha)))
    if smooth_tau and smooth_tau > 0.0:
        tau = float(smooth_tau)
        masses = [(float(c) / (float(c) + tau)) if c > 0 else 0.0 for c in counts]
    elif a >= 1.0 and (not cap or not math.isfinite(cap)):
        nonzero = sum(1 for c in counts if c > 0)
        return [(1.0 / nonzero if c > 0 else 0.0) for c in counts]
    elif cap and math.isfinite(cap):
        masses = [max(1.0, float(c) / float(cap)) if c > 0 else 0.0 for c in counts]
    else:
        masses = [1.0 if c > 0 else 0.0 for c in counts]
    total_mass = max(1e-12, sum(masses))
    return [
        ((1.0 - a) * (float(c) / float(total_tok)) + a * (m / total_mass)) if c > 0 else 0.0
        for c, m in zip(counts, masses)
    ]


class CosineSchedule:
    """Linear warmup followed by cosine decay to FINAL_FRACTION (with optional early anneal)."""

    def __init__(self, base, selected, total, warmup):
        self.base = base
        self.selected = max(selected, base)
        self.total = max(1, int(total))
        self.warmup = max(1, int(warmup))
        self.decay_start = self.warmup
        self.floor = schedule.FINAL_FRACTION
        self._anneal_step = None
        self._anneal_lr = None

    def anneal_now(self, step, length):
        step = max(self.warmup, int(step))
        new_total = min(self.total, step + max(1, int(length)))
        if new_total < self.total:
            self._anneal_lr = self(step)
            self._anneal_step = step
            self.decay_start = min(self.decay_start, step)
            self.total = new_total

    def __call__(self, step):
        if step <= self.warmup:
            return self.base * min(1.0, step / self.warmup)
        if self._anneal_step is not None and step >= self._anneal_step:
            x = min(1.0, (step - self._anneal_step) / max(1, self.total - self._anneal_step))
            end_lr = self.base * self.floor
            return end_lr + (self._anneal_lr - end_lr) * 0.5 * (1.0 + math.cos(math.pi * x))
        x = min(1.0, (step - self.warmup) / max(1, self.total - self.warmup))
        shape = self.floor + (1.0 - self.floor) * 0.5 * (1.0 + math.cos(math.pi * x))
        return self.base * shape

    def finished(self, step):
        return step >= self.total


class WsdZeroSchedule:
    """Warmup, optional exponential PR #1505 recovery boost, flat plateau, linear decay to 0."""

    def __init__(self, base, selected, total, warmup, decay_fraction=0.20):
        self.base = base
        self.selected = max(selected, base)
        self.total = max(1, int(total))
        self.warmup = max(1, int(warmup))
        self.decay_start = max(self.warmup, int(self.total * (1.0 - decay_fraction)))
        self.floor = 0.0

    def anneal_now(self, step, length):
        self.decay_start = min(self.decay_start, max(self.warmup, int(step)))
        self.total = min(self.total, self.decay_start + max(1, int(length)))

    def boost(self, step):
        if self.selected <= self.base:
            return 1.0
        progress = min(1.0, step / self.total)
        return (self.selected / self.base) ** math.exp(-schedule.RECOVERY_DECAY * progress)

    def __call__(self, step):
        if step <= self.warmup:
            return self.base * self.boost(step) * min(1.0, step / self.warmup)
        if step <= self.decay_start:
            return self.base * self.boost(step)
        span = max(1, self.total - self.decay_start)
        progress = min(1.0, (step - self.decay_start) / span)
        return self.base * self.boost(step) * max(0.0, 1.0 - progress)

    def finished(self, step):
        return step >= self.total


@torch.no_grad()
def zeropower_via_newtonschulz5(g, steps=5):
    """5-step quintic Newton-Schulz polar orthogonalization (Keller Jordan / Moonlight)."""
    assert g.ndim == 2
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.float()
    nrm = x.norm()
    if not torch.isfinite(nrm) or float(nrm) == 0.0:
        return torch.zeros_like(g)
    x = x / (nrm + 1e-7)
    if g.device.type == "cuda":
        x = x.to(torch.bfloat16)
    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.T.contiguous()
    for _ in range(steps):
        a_mat = x @ x.T
        b_mat = b * a_mat + c * (a_mat @ a_mat)
        x = a * x + b_mat @ x
    if transposed:
        x = x.T
    return x


@torch.no_grad()
def zeropower_via_newtonschulz5_batched(g, steps=5):
    """Batched 5-step quintic Newton-Schulz polar orthogonalization on (B, M, K) tensors."""
    assert g.ndim == 3
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.float()
    nrm = torch.linalg.vector_norm(x, dim=(1, 2))
    valid = torch.isfinite(nrm) & (nrm > 0.0)
    denom = torch.where(valid, nrm + 1e-7, torch.ones_like(nrm)).view(-1, 1, 1)
    x = torch.where(valid.view(-1, 1, 1), x / denom, torch.zeros((), dtype=x.dtype, device=x.device))
    if g.device.type == "cuda":
        x = x.to(torch.bfloat16)
    transposed = x.size(1) > x.size(2)
    if transposed:
        x = x.transpose(1, 2).contiguous()
    for _ in range(steps):
        a_mat = torch.bmm(x, x.transpose(1, 2))
        b_mat = b * a_mat + c * torch.bmm(a_mat, a_mat)
        x = a * x + torch.bmm(b_mat, x)
    if transposed:
        x = x.transpose(1, 2)
    return x


class MasterAdamW:
    """Native BF16 model weights with fused FP32 master-weight AdamW (zero autocast weight casting)."""

    def __init__(self, params, lr, betas=(0.9, 0.99), eps=1e-8, weight_decay=0.0):
        self.model_params = list(params)
        self.master_params = [p.detach().float().clone() for p in self.model_params]
        use_fused = bool(self.master_params) and self.master_params[0].device.type == "cuda"
        kwargs = {"fused": True} if use_fused else {}
        self.opt = torch.optim.AdamW(
            self.master_params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, **kwargs
        )
        self.param_groups = self.opt.param_groups

    def zero_grad(self, set_to_none=True):
        for p in self.model_params:
            p.grad = None
        self.opt.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self):
        for mp, p in zip(self.master_params, self.model_params):
            if p.grad is not None:
                mp.grad = p.grad.float()
                p.grad = None
        self.opt.step()
        torch._foreach_copy_(self.model_params, self.master_params)
        for mp in self.master_params:
            mp.grad = None


class MasterMuonAdamW:
    """FP32-master Moonlight-scaled Muon on 2D hidden matrices + FP32-master AdamW on embed/head/1D."""

    def __init__(
        self,
        model,
        params,
        lr,
        muon_lr_mult=2.0,
        adam_lr_mult=0.85,
        momentum=0.95,
        beta2=0.995,
        eps=1e-8,
        weight_decay=0.01,
        adam_weight_decay=0.0,
        nesterov=True,
        ns_steps=5,
    ):
        self.model_params = list(params)
        self.nesterov = bool(nesterov)
        self.ns_steps = int(ns_steps)
        special = set()
        emb = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
        if emb is not None and hasattr(emb, "weight") and emb.weight is not None:
            special.add(id(emb.weight))
        head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
        if head is not None and hasattr(head, "weight") and head.weight is not None:
            special.add(id(head.weight))

        self.muon_params = []
        self.adam_params = []
        for p in self.model_params:
            if (
                p.ndim == 2
                and id(p) not in special
                and min(p.shape) >= 16
                and max(p.shape) <= 65536
            ):
                self.muon_params.append(p)
            else:
                self.adam_params.append(p)

        buckets = {}
        for idx, p in enumerate(self.muon_params):
            buckets.setdefault((tuple(p.shape), p.device), []).append(idx)
        total_muon_elems = sum(p.numel() for p in self.muon_params)
        self.muon_buckets = []
        max_elems_by_key = {}
        for (shape, dev), idxs in buckets.items():
            ps = [self.muon_params[i] for i in idxs]
            buf_dtype = torch.bfloat16 if (dev.type == "cuda" and total_muon_elems > 3_500_000_000) else torch.float32
            master_3d = torch.stack([p.detach().float() for p in ps], dim=0).contiguous()
            buf_3d = torch.zeros((len(ps), shape[0], shape[1]), dtype=buf_dtype, device=dev)
            master_views = list(master_3d.unbind(0))
            self.muon_buckets.append(
                {
                    "shape": shape,
                    "device": dev,
                    "buf_dtype": buf_dtype,
                    "params": ps,
                    "master": master_3d,
                    "master_views": master_views,
                    "buf": buf_3d,
                    "scale": 0.2 * math.sqrt(float(max(shape))),
                }
            )
            key = (dev, buf_dtype)
            max_elems_by_key[key] = max(max_elems_by_key.get(key, 0), len(ps) * shape[0] * shape[1])
        self._scratch_by_key = {
            (dev, dt): torch.empty(nelem, dtype=dt, device=dev)
            for (dev, dt), nelem in max_elems_by_key.items()
        }
        for bkt in self.muon_buckets:
            n_p = len(bkt["params"])
            shape = bkt["shape"]
            sc = self._scratch_by_key[(bkt["device"], bkt["buf_dtype"])][: n_p * shape[0] * shape[1]].view(
                n_p, shape[0], shape[1]
            )
            bkt["scratch"] = sc
            bkt["scratch_views"] = list(sc.unbind(0))
        self.muon_masters = [b["master"] for b in self.muon_buckets]
        self.muon_group = {
            "params": self.muon_masters,
            "lr": float(lr) * float(muon_lr_mult),
            "lr_scale": float(muon_lr_mult),
            "momentum": float(momentum),
            "weight_decay": float(weight_decay),
        }

        self.adam_masters = [p.detach().float().clone() for p in self.adam_params]
        if self.adam_masters:
            use_fused = self.adam_masters[0].device.type == "cuda"
            kwargs = {"fused": True} if use_fused else {}
            self.adam_opt = torch.optim.AdamW(
                [
                    {
                        "params": self.adam_masters,
                        "lr": float(lr) * float(adam_lr_mult),
                        "lr_scale": float(adam_lr_mult),
                    }
                ],
                lr=float(lr) * float(adam_lr_mult),
                betas=(0.9, float(beta2)),
                eps=eps,
                weight_decay=float(adam_weight_decay),
                **kwargs,
            )
            self.param_groups = [self.muon_group] + list(self.adam_opt.param_groups)
        else:
            self.adam_opt = None
            self.param_groups = [self.muon_group]

    def zero_grad(self, set_to_none=True):
        for p in self.model_params:
            p.grad = None
        if self.adam_opt is not None:
            self.adam_opt.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self):
        if self.adam_opt is not None:
            for mp, p in zip(self.adam_masters, self.adam_params):
                if p.grad is not None:
                    mp.grad = p.grad.float()
                    p.grad = None
            self.adam_opt.step()
            torch._foreach_copy_(self.adam_params, self.adam_masters)
            for mp in self.adam_masters:
                mp.grad = None

        muon_lr = float(self.muon_group["lr"])
        wd = float(self.muon_group["weight_decay"])
        mom = float(self.muon_group["momentum"])
        for bkt in self.muon_buckets:
            ps = bkt["params"]
            dev = bkt["device"]
            bdtype = bkt["buf_dtype"]
            scale = bkt["scale"]
            buf = bkt["buf"]
            master = bkt["master"]
            grads = [p.grad for p in ps]
            if all(g is not None for g in grads):
                scratch = bkt["scratch"]
                torch._foreach_copy_(bkt["scratch_views"], grads)
                for p in ps:
                    p.grad = None
                buf.mul_(mom).add_(scratch)
                if muon_lr <= 0.0:
                    continue
                if self.nesterov:
                    scratch.add_(buf, alpha=mom)
                    u_in = scratch
                else:
                    u_in = buf
                orth = zeropower_via_newtonschulz5_batched(u_in, steps=self.ns_steps)
                if wd:
                    master.mul_(1.0 - muon_lr * wd)
                master.add_(orth, alpha=-muon_lr * scale)
                torch._foreach_copy_(ps, bkt["master_views"])
            else:
                active = [i for i, g in enumerate(grads) if g is not None]
                if not active:
                    continue
                act_gs = [grads[i].to(bdtype) for i in active]
                for i in active:
                    ps[i].grad = None
                g_sub = torch.stack(act_gs, dim=0)
                idx_t = torch.tensor(active, dtype=torch.long, device=dev)
                b_sub = buf.index_select(0, idx_t).mul_(mom).add_(g_sub)
                buf.index_copy_(0, idx_t, b_sub)
                if muon_lr <= 0.0:
                    continue
                u_sub = g_sub.add_(b_sub, alpha=mom) if self.nesterov else b_sub
                orth_sub = zeropower_via_newtonschulz5_batched(u_sub, steps=self.ns_steps)
                m_sub = master.index_select(0, idx_t)
                if wd:
                    m_sub.mul_(1.0 - muon_lr * wd)
                m_sub.add_(orth_sub, alpha=-muon_lr * scale)
                master.index_copy_(0, idx_t, m_sub)
                for j, i in enumerate(active):
                    ps[i].copy_(m_sub[j])


def foldable_scale_target(model):
    """Return (kind, weight_param, one_plus) for exact temperature folding (untied head or final RMSNorm)."""
    head_w = foldable_head(model)
    if head_w is not None:
        return "head", head_w, False
    if getattr(text_config(model), "final_logit_softcapping", None):
        return None
    head = model.get_output_embeddings()
    if not isinstance(head, torch.nn.Linear) or head.bias is not None:
        return None
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    for container_name in ("model", "transformer", "gpt_neox", "backbone"):
        sub = getattr(base, container_name, None)
        if sub is None:
            continue
        for norm_name in ("norm", "ln_f", "final_layer_norm", "final_layernorm", "norm_f", "final_norm"):
            mod = getattr(sub, norm_name, None)
            if mod is None:
                continue
            w = getattr(mod, "weight", None)
            b = getattr(mod, "bias", None)
            cls_name = type(mod).__name__.lower()
            if (
                isinstance(w, torch.nn.Parameter)
                and w.ndim == 1
                and b is None
                and "rms" in cls_name
            ):
                one_plus = "gemma" in cls_name
                return "norm", w, one_plus
    return None


def _apply_scale_inplace(weight, scale, one_plus):
    t = local(weight)
    if one_plus:
        t.add_(1.0).mul_(scale).sub_(1.0)
    else:
        t.mul_(scale)


def _chunked(fn, a, b):
    pieces = []
    for x, y in zip(a.split(CE_CHUNK), b.split(CE_CHUNK)):
        if torch.is_grad_enabled() and x.requires_grad:
            pieces.append(checkpoint(fn, x, y, use_reentrant=False))
        else:
            pieces.append(fn(x, y))
    return torch.cat(pieces) if pieces else a.new_zeros(0, dtype=torch.float32)


def chunked_nll(logits, targets):
    """Per-token FP32 cross-entropy; the FP32 upcast is recomputed in backward."""
    return _chunked(_token_nll, logits, targets)


def chunked_reverse_kl(policy, reference):
    """Per-token KL(policy || reference) over the vocabulary."""
    return _chunked(_token_kl, policy, reference)


def adapter_disabled(model):
    return model.disable_adapter() if hasattr(model, "peft_config") else nullcontext()


def _reduce(values, device, op):
    if not dist.is_initialized():
        return list(values)
    t = torch.tensor(list(values), dtype=torch.float64, device=device)
    dist.all_reduce(t, op=op)
    return t.tolist()


def sync_sum(values, device):
    return _reduce(values, device, dist.ReduceOp.SUM if dist.is_initialized() else None)


def sync_max(values, device):
    return _reduce(values, device, dist.ReduceOp.MAX if dist.is_initialized() else None)


def segment_sums(values, owner, size):
    out = torch.zeros(size, dtype=values.dtype, device=values.device)
    return out.index_add(0, owner, values)


class Engine:
    def __init__(self, args, model, tokenizer, device, folder, train, dev, calib, kl=0.0):
        self.args, self.model, self.tok, self.device, self.folder = args, model, tokenizer, device, folder
        self.kind = args.task_type
        self.preference = self.kind == "DpoTask"
        self.kl = float(kl or 0.0)
        self.rank, self.world = world()
        self.train_items, self.dev, self.calib = list(train), list(dev), list(calib)
        self.trainable = [p for p in model.parameters() if p.requires_grad]
        self.adapter = hasattr(model, "peft_config")
        self.mode = "lora" if self.adapter else "full"
        cfg = text_config(model)
        self.shape = getattr(model, "sn56_shape", None) or Shape.from_config(
            model.config, sum(p.numel() for p in model.parameters())
        )
        self.width = model.get_input_embeddings().weight.shape[-1]
        heads = int(getattr(cfg, "num_attention_heads", 1) or 1)
        attn_width = heads * int(getattr(cfg, "head_dim", 0) or self.shape.width // heads)
        self.cost = CostModel(pair_cost=4.0 * attn_width / max(1.0, 2.0 * self.shape.block_params))
        self.allow_packing = (
            not self.preference and not self.kl and packing_safe(model) and os.getenv("SN56_PACKING", "1") != "0"
        )
        plan = getattr(model, "sn56_plan", None)
        self.token_budget = int(os.getenv("SN56_TOKEN_BUDGET", "0")) or (plan.token_budget if plan else 8192)
        self.pad_id = 0
        self.store = ParamStore(self.trainable, folder)
        self.deadline = float(os.getenv("SN56_END", time.monotonic() + 3600 * args.hours_to_complete))
        self.run_id = os.getenv("SN56_RUN", args.task_id)
        self.exported = None
        self.export_seconds = 0.0
        self.eval_seconds = 1.0
        self.export_left = math.inf  # remaining() at the last export (rank-agreed clock)
        self.ref = {}
        self.select_exact = True
        self.use_hidden_ce = False
        self.preferred_layout = None
        self.softcap = float(getattr(cfg, "final_logit_softcapping", 0) or 0) or None
        self.row_alpha = ROW_LOSS_ALPHA
        self.row_cap = ROW_LOSS_CAP
        # Native BF16 weights + fused FP32 master optimizer when single-GPU CUDA full FT;
        # otherwise FP32 master weights with BF16 autocast (FSDP2 casts params itself).
        self.bf16_master = (
            device.type == "cuda"
            and self.world == 1
            and not self.adapter
            and bool(self.trainable)
            and all(p.dtype == torch.bfloat16 for p in self.trainable)
        )
        self.autocast = (
            device.type == "cuda"
            and not self.bf16_master
            and os.getenv("SN56_AUTOCAST", "1") != "0"
        )
        self.steps_done = 0
        self.step_scale = 1.0
        self.metrics = {}
        self.mean_tokens = 1.0
        if self.kl and not self.preference:
            self.mean_tokens = sum(scored_count(y) for _, y in self.train_items) / max(1, len(self.train_items))

    # ------------------------------------------------------------------ time
    def remaining(self):
        left = self.deadline - time.monotonic()
        return _reduce([left], self.device, dist.ReduceOp.MIN if dist.is_initialized() else None)[0]

    def agreed(self, seconds):
        """The slowest rank's duration. Every timing that steers control flow (run and probe
        lengths, evaluation points, replanning, the reserve) must be identical on all ranks, or
        FSDP ranks issue different collective sequences and deadlock."""
        return sync_max([seconds], self.device)[0]

    def reserve(self):
        """Seconds held back for the final soup, devfit, calibration and atomic export."""
        budget = self.args.hours_to_complete * 3600
        floor = min(35.0, 0.02 * budget)
        export_cost = max(floor, 2.5 * self.export_seconds) if self.export_seconds else 2 * floor
        return min(0.25 * budget, export_cost + 18 * self.eval_seconds + min(45.0, 0.04 * budget))

    # --------------------------------------------------------------- batches
    def sequences(self, items):
        return [seq for pair in items for seq in pair] if self.preference else list(items)

    def build(self, items, weight, budget=None, force_layout=None):
        """Micro-batches covering ``items``; ``weight`` is a scalar or per-example list."""
        budget = budget or self.token_budget
        seqs = self.sequences(items)
        if not seqs:
            return []
        lengths = [len(s[0]) for s in seqs]
        if isinstance(weight, (list, tuple)):
            weights = [float(w) for w in weight]
        else:
            weights = [float(weight)] * len(seqs)
        if not self.preference:
            layout_pref = force_layout if force_layout is not None else getattr(self, "preferred_layout", None)
            layout, groups = plan_micro_batches(
                lengths, budget, self.cost, self.allow_packing, force_layout=layout_pref
            )
            if layout == "packed":
                return [packed_batch(seqs, g, weights, self.pad_id) for g in groups]
            return [padded_batch(seqs, g, weights, self.pad_id) for g in groups]
        # Preference: both sequences of a pair share one padded micro-batch.
        span = [max(lengths[2 * k], lengths[2 * k + 1]) for k in range(len(items))]
        order = sorted(range(len(items)), key=lambda k: (-span[k], k))
        groups, group = [], []
        for k in order:
            width = span[group[0]] if group else span[k]
            if group and width * 2 * (len(group) + 1) > budget:
                groups.append(group)
                group = []
            group.append(k)
        if group:
            groups.append(group)
        out = []
        for g in groups:
            mb = padded_batch(seqs, [2 * k + j for k in g for j in (0, 1)], weights, self.pad_id)
            mb.pairs = [(id(items[k]), k) for k in g]
            out.append(mb)
        return out

    def shard_with_weights(self, items, weights):
        """Longest-processing-time split of (item, weight) pairs across ranks."""
        if self.world == 1:
            return list(items), list(weights)
        cost = [sum(len(s[0]) for s in (it if self.preference else [it])) for it in items]
        loads = [0] * self.world
        mine_items, mine_weights = [], []
        for k in sorted(range(len(items)), key=lambda k: (-cost[k], k)):
            r = min(range(self.world), key=lambda q: (loads[q], q))
            loads[r] += cost[k]
            if r == self.rank:
                mine_items.append(items[k])
                mine_weights.append(weights[k])
        return mine_items, mine_weights

    def shard(self, items):
        """Longest-processing-time split of a global step across ranks."""
        if self.world == 1:
            return list(items)
        mine, _ = self.shard_with_weights(items, [1.0] * len(items))
        return mine

    def dummy(self):
        """Zero-weight micro-batch so every rank issues the same FSDP collectives."""
        mb = padded_batch([([self.pad_id, self.pad_id], [-100, self.pad_id])], [0], [0.0], self.pad_id)
        mb.pairs = []
        mb.dummy = True
        return mb

    def equalize(self, mbs):
        if self.world == 1:
            return mbs
        count = int(sync_max([float(len(mbs))], self.device)[0])
        return mbs + [self.dummy() for _ in range(count - len(mbs))]

    # --------------------------------------------------------------- forward
    def forward(self, **inputs):
        # When called outside train_step's per-step autocast region, keep cache_enabled=False
        # so BF16 weight copies are never reused across optimizer updates.
        if self.autocast and not torch.is_autocast_enabled():
            with torch.autocast(self.device.type, dtype=torch.bfloat16, cache_enabled=False):
                return self.model(**inputs).logits
        return self.model(**inputs).logits

    def scored_logits(self, mb):
        mb = mb.to(self.device)
        with scored_head(self.model, mb.select if self.select_exact else None):
            logits = self.forward(**mb.model_inputs())
        if not self.select_exact:
            logits = logits[mb.select]
        return mb, logits.reshape(-1, logits.shape[-1])

    def hidden_nll(self, mb):
        mb = mb.to(self.device)
        head = self.model.get_output_embeddings()
        with capture_head_hidden(self.model, mb.select) as box:
            self.forward(**mb.model_inputs())
        hidden = box["hidden"]
        nll = chunked_hidden_nll(
            hidden, head.weight, head.bias, mb.targets, softcap=getattr(self, "softcap", None)
        )
        return mb, nll

    def sequence_logps(self, mb, logits):
        """Summed log-prob and scored-token count per sequence of ``mb`` (owner order)."""
        nll = chunked_nll(logits, mb.targets)
        pos = {s: k for k, s in enumerate(mb.examples)}
        owner = torch.tensor([pos[int(o)] for o in mb.owner.tolist()], device=nll.device, dtype=torch.long)
        sums = segment_sums(-nll, owner, len(mb.examples))
        counts = segment_sums(torch.ones_like(nll), owner, len(mb.examples))
        return pos, sums, counts

    def pair_losses(self, mb, logits, train):
        pos, sums, counts = self.sequence_logps(mb, logits)
        losses = []
        for key, k in mb.pairs:
            c, r = pos[2 * k], pos[2 * k + 1]
            ref_c, ref_r = self.ref[key]
            gap = BETA * ((sums[c] - ref_c) - (sums[r] - ref_r))
            loss = F.softplus(-gap)
            if train:
                # Chosen-likelihood anchor (v8.2 objective) keeps a conditional signal
                # when lowering both completions would also widen the margin.
                loss = loss - CHOSEN_NLL_WEIGHT * sums[c] / counts[c].clamp_min(1)
            losses.append(loss)
        return losses

    def train_loss(self, mb):
        if not self.preference and not self.kl and getattr(self, "use_hidden_ce", False):
            mb, nll = self.hidden_nll(mb)
            weights = mb.weights.to(nll.device, dtype=torch.float32)
            return (nll * weights).sum()
        mb, logits = self.scored_logits(mb)
        if self.preference:
            losses = self.pair_losses(mb, logits, train=True)
            if not losses:
                return logits.float().sum() * 0.0
            return torch.stack(losses).sum() * self.step_scale
        nll = chunked_nll(logits, mb.targets)
        weights = mb.weights.to(nll.device, dtype=torch.float32)
        loss = (nll * weights).sum()
        if self.kl:
            with torch.no_grad(), adapter_disabled(self.model):
                _, ref_logits = self.scored_logits(mb)
            kl = chunked_reverse_kl(logits, ref_logits)
            live = (weights > 0).float()
            loss = loss + (kl * live).sum() * (self.kl / max(1.0, self.mean_tokens)) * self.step_scale
        return loss

    # ------------------------------------------------------------ evaluation
    @torch.no_grad()
    def per_example(self, items):
        """Validator quantities: token-mean NLL per example (KL-adjusted) or DPO loss per pair."""
        self.model.eval()
        n = len(items)
        mine = list(range(self.rank, n, self.world))
        local_items = [items[i] for i in mine]
        ce = [0.0] * n
        kl_sum = [0.0] * n
        tokens = [0.0] * n
        mbs = self.equalize(self.build(local_items, 1.0, budget=2 * self.token_budget))
        for mb in mbs:
            if mb.dummy:
                self.scored_logits(mb)
                continue
            mb, logits = self.scored_logits(mb)
            if self.preference:
                for (_, k), v in zip(mb.pairs, self.pair_losses(mb, logits, train=False)):
                    ce[mine[k]] = float(v)
                continue
            pos, sums, counts = self.sequence_logps(mb, logits)
            kl_tokens = None
            if self.kl:
                with adapter_disabled(self.model):
                    _, ref_logits = self.scored_logits(mb)
                kl_tokens = chunked_reverse_kl(logits, ref_logits)
                owner = torch.tensor([pos[int(o)] for o in mb.owner.tolist()], device=logits.device)
                kl_seg = segment_sums(kl_tokens.double(), owner, len(mb.examples))
            for e, k in pos.items():
                ce[mine[e]] = float(-sums[k] / counts[k])
                tokens[mine[e]] = float(counts[k])
                if kl_tokens is not None:
                    kl_sum[mine[e]] = float(kl_seg[k])
        ce = sync_sum(ce, self.device)
        if not self.kl or self.preference:
            return ce
        kl_sum = sync_sum(kl_sum, self.device)
        tokens = sync_sum(tokens, self.device)
        scale = self.kl * n / max(1.0, sum(tokens))
        return [c + scale * k for c, k in zip(ce, kl_sum)]

    def evaluate(self, items):
        start = time.monotonic()
        values = self.per_example(items)
        self.eval_seconds = self.agreed(max(0.1, time.monotonic() - start))
        return sum(values) / max(1, len(values)), values

    # -------------------------------------------------------------- training
    def optimizer(
        self,
        lr,
        beta2=0.99,
        opt_kind="adamw",
        weight_decay=0.0,
        muon_lr_mult=2.0,
        adam_lr_mult=0.85,
        muon_momentum=0.95,
    ):
        if opt_kind == "muon" and self.world == 1 and not self.adapter and (
            self.bf16_master or self.device.type == "cpu"
        ):
            return MasterMuonAdamW(
                self.model,
                self.trainable,
                lr=lr,
                muon_lr_mult=float(muon_lr_mult),
                adam_lr_mult=float(adam_lr_mult),
                momentum=float(muon_momentum),
                beta2=float(beta2),
                eps=1e-8,
                weight_decay=float(weight_decay),
                adam_weight_decay=0.0,
            )
        if self.bf16_master:
            return MasterAdamW(
                self.trainable,
                lr=lr,
                betas=(0.9, float(beta2)),
                eps=1e-8,
                weight_decay=float(weight_decay),
            )
        fused = self.device.type == "cuda" and self.world == 1
        kwargs = {"fused": True} if fused else {"foreach": False}
        return torch.optim.AdamW(
            self.trainable,
            lr=lr,
            betas=(0.9, float(beta2)),
            eps=1e-8,
            weight_decay=float(weight_decay),
            **kwargs,
        )

    def steps(self, batch, seed):
        """Global steps of ``batch`` items; each epoch is a fresh permutation."""
        rng = random.Random(seed)
        n = len(self.train_items)
        while True:
            order = list(range(n))
            rng.shuffle(order)
            for at in range(0, n - batch + 1, batch):
                yield [self.train_items[k] for k in order[at : at + batch]]

    def train_step(self, items, opt, lr, count=True, alpha=None, force_layout=None, smooth_tau=0.0):
        self.model.train()
        opt.zero_grad(set_to_none=True)
        for group in opt.param_groups:
            group["lr"] = lr * group.get("lr_scale", 1.0)
        self.step_scale = self.world / max(1, len(items))
        if not self.preference and not self.kl:
            use_alpha = self.row_alpha if alpha is None else float(alpha)
            w_global = [
                w * self.world
                for w in hybrid_example_weights(items, use_alpha, self.row_cap, smooth_tau=smooth_tau)
            ]
            local_items, local_weights = self.shard_with_weights(items, w_global)
            mbs = self.equalize(self.build(local_items, local_weights, force_layout=force_layout))
        else:
            mbs = self.equalize(self.build(self.shard(items), self.step_scale, force_layout=force_layout))
        total_t = None
        tokens = 0
        step_ctx = (
            torch.autocast(self.device.type, dtype=torch.bfloat16, cache_enabled=True)
            if self.autocast
            else nullcontext()
        )
        with step_ctx:
            for mb in mbs:
                loss = self.train_loss(mb)
                loss.backward()
                total_t = loss.detach() if total_t is None else total_t + loss.detach()
                tokens += mb.tokens
        norm = torch.nn.utils.clip_grad_norm_(self.trainable, 1.0)
        norm = float(norm.full_tensor() if isinstance(norm, DTensor) else norm)
        if math.isfinite(norm):
            opt.step()
        if count:
            self.steps_done += 1
        total = float(total_t.item()) if total_t is not None else 0.0
        total = sync_sum([total], self.device)[0] / self.world
        return total, norm, tokens

    def run(
        self,
        label,
        base,
        selected,
        total_steps,
        batch,
        seed,
        interval,
        anneal_after,
        allow_anneal=True,
        neftune_alpha=0.0,
        sched_kind="wsd",
        alpha=None,
        macro_anneal=True,
        beta2=0.99,
        epoch_steps=None,
        smooth_tau=0.0,
        opt_kind="adamw",
        weight_decay=0.0,
        muon_lr_mult=2.0,
        adam_lr_mult=0.85,
        muon_momentum=0.95,
    ):
        """One run from the current weights; keeps best and final bf16 snapshots.

        ``interval`` is the dev-evaluation spacing in steps; the paired-SE overfit
        detector may pull the decay forward once ``anneal_after`` steps are done.
        """
        warmup = max(3, int(math.ceil(0.04 * total_steps)))
        if sched_kind == "cosine":
            sched = CosineSchedule(base, selected, total_steps, warmup)
        elif sched_kind in ("wsd0", "wsd25_0", "wsd35_0", "wsd45_0"):
            decay_frac = {"wsd0": 0.20, "wsd25_0": 0.25, "wsd35_0": 0.35, "wsd45_0": 0.45}[sched_kind]
            sched = WsdZeroSchedule(base, selected, total_steps, warmup, decay_fraction=decay_frac)
        else:
            decay_frac = 0.25 if sched_kind == "wsd25" else 0.20
            sched = schedule.Schedule(base, selected, total_steps, warmup, decay_fraction=decay_frac)
        opt = self.optimizer(
            sched(1),
            beta2=beta2,
            opt_kind=opt_kind,
            weight_decay=weight_decay,
            muon_lr_mult=muon_lr_mult,
            adam_lr_mult=adam_lr_mult,
            muon_momentum=muon_momentum,
        )
        interval = max(1, min(interval, total_steps))
        best, best_values, last = (math.inf, 0), None, None
        stale, idle, annealed = 0, 0, False
        started = time.monotonic()
        busy = 0.0
        stream = self.steps(batch, seed)
        step = 0
        base_alpha = self.row_alpha if alpha is None else float(alpha)
        target_alpha = min(0.92, max(base_alpha, base_alpha + 0.24))
        swa_t0 = int(round(0.93 * total_steps)) if (not self.adapter and total_steps >= 80) else -1
        swa_t1 = int(round(0.97 * total_steps)) if (not self.adapter and total_steps >= 80) else -1
        with neftune_noise(self.model, neftune_alpha):
            while not sched.finished(step):
                if step and self.remaining() < self.reserve():
                    break
                step += 1
                step_alpha = base_alpha
                step_tau = smooth_tau
                if macro_anneal and not self.preference and not self.kl:
                    tail_start = max(sched.warmup, int(0.80 * sched.total))
                    if step > tail_start:
                        frac = min(1.0, float(step - tail_start) / max(1, sched.total - tail_start))
                        step_alpha = base_alpha + (target_alpha - base_alpha) * frac
                        if smooth_tau and smooth_tau > 0.0:
                            target_tau = max(6.0, 0.35 * float(smooth_tau))
                            step_tau = float(smooth_tau) + (target_tau - float(smooth_tau)) * frac
                t = time.monotonic()
                loss, norm, tokens = self.train_step(
                    next(stream), opt, sched(step), alpha=step_alpha, smooth_tau=step_tau
                )
                busy += time.monotonic() - t
                if not math.isfinite(loss):
                    log(stage="nonfinite", run=label, step=step)
                    break
                if swa_t0 > 0 and step == swa_t0:
                    self.store.save("_swa0", torch.bfloat16)
                elif swa_t1 > 0 and step == swa_t1:
                    self.store.save("_swa1", torch.bfloat16)
                at_epoch = bool(epoch_steps and epoch_steps > 0 and step % epoch_steps == 0)
                at_overfit_probe = bool(
                    label == "run0"
                    and epoch_steps
                    and epoch_steps > 0
                    and step == int(round(1.15 * epoch_steps))
                )
                if (
                    step % interval
                    and not sched.finished(step)
                    and not (allow_anneal and step == sched.decay_start)
                    and not at_epoch
                    and not at_overfit_probe
                ):
                    continue
                score, values = self.evaluate(self.dev)
                last = (score, step)
                if score < best[0]:
                    best, best_values, stale, idle = (score, step), values, 0, 0
                    self.store.save(f"{label}-best", torch.bfloat16)
                elif best_values is not None:
                    stale += self.significantly_worse(values, best_values)
                    idle += 1
                per_step = self.agreed(busy / step)
                log(stage="eval", run=label, step=step, total=sched.total, dev=score, best=best[0],
                    lr=sched(step), loss=loss, grad_norm=norm, tokens=tokens, sec_per_step=per_step)
                self.maybe_export(score, stage=label, steps=self.steps_done)
                # Wall-clock replanning: pull the decay forward if the rest would not fit.
                evals_left = max(1, (sched.total - step) // interval)
                fit = int((self.remaining() - self.reserve() - evals_left * self.eval_seconds) / max(1e-3, per_step))
                if not sched.finished(step) and step + fit < sched.total:
                    sched.anneal_now(max(step, step + fit - max(4, (step + fit) // 5)), max(4, (step + fit) // 5))
                    log(stage="replan", run=label, step=step, total=sched.total, decay_start=sched.decay_start)
                if (
                    label == "run0"
                    and allow_anneal
                    and best_values is not None
                    and step >= anneal_after
                    and score > best[0] + 0.012
                    and self.significantly_worse(values, best_values)
                ):
                    log(stage="early_stop_overfit", run=label, step=step, dev=score, best=best[0])
                    annealed = True
                    break
                if (
                    allow_anneal
                    and not annealed
                    and (stale >= 2 or idle >= 3)
                    and step < (sched.total if sched_kind == "cosine" else sched.decay_start)
                    and step >= anneal_after
                ):
                    sched.anneal_now(step, max(8, step // 8))
                    annealed = True
                    log(stage="anneal", run=label, step=step, total=sched.total)
        if last is None or last[1] != step:
            score, values = self.evaluate(self.dev)
            last = (score, step)
            if score < best[0]:
                best = (score, step)
                self.store.save(f"{label}-best", torch.bfloat16)
        if (
            step != best[1]
            and math.isfinite(last[0])
            and last[0] <= best[0] + 0.015
        ):
            self.store.save(f"{label}-final", torch.bfloat16)
        if (
            "_swa0" in self.store
            and "_swa1" in self.store
            and step == best[1]
            and f"{label}-best" in self.store
            and self.remaining() > self.reserve() + 2.0 * self.eval_seconds
        ):
            self.store.mix([("_swa0", 0.15), ("_swa1", 0.25), (f"{label}-best", 0.60)])
            swa_score, _ = self.evaluate(self.dev)
            if math.isfinite(swa_score) and swa_score < best[0] - 1e-5:
                prev_best = best[0]
                best = (swa_score, step)
                self.store.save(f"{label}-best", torch.bfloat16)
                log(stage="tail_swa", run=label, before=prev_best, after=swa_score)
        for swa_slot in ("_swa0", "_swa1"):
            if swa_slot in self.store:
                self.store.drop(swa_slot)
        del opt
        return {
            "label": label, "best": best[0], "best_step": best[1], "final": last[0], "steps": step, "annealed": annealed,
            "planned": total_steps, "batch": batch, "seconds": time.monotonic() - started,
            "sec_per_step": busy / max(1, step), "sched": sched_kind, "alpha": base_alpha,
            "smooth_tau": float(smooth_tau), "neftune": neftune_alpha, "beta2": beta2,
            "opt": opt_kind, "wd": float(weight_decay),
            "muon_mult": float(muon_lr_mult) if opt_kind == "muon" else 0.0,
        }

    @staticmethod
    def significantly_worse(values, best_values):
        """1 when dev is worse than the best vector by more than two paired standard errors."""
        diffs = [a - b for a, b in zip(values, best_values)]
        n = len(diffs)
        if n < 2:
            return 0
        mean = sum(diffs) / n
        var = sum((d - mean) ** 2 for d in diffs) / (n - 1)
        return int(mean > 2 * math.sqrt(var / n))

    # ------------------------------------------------------------------ probe
    def probe(self, rates, steps, batch, dev):
        """Short annealed runs from identical weights on identical batches."""
        scores = []
        for rate in rates:
            self.store.load("init")
            sched = schedule.Schedule(rate, rate, steps, max(2, steps // 4), decay_fraction=0.3)
            opt = self.optimizer(rate)
            stream = self.steps(batch, seed=9001)
            ok = True
            for step in range(1, steps + 1):
                loss, norm, _ = self.train_step(next(stream), opt, sched(step), count=False)
                if not (math.isfinite(loss) and math.isfinite(norm)):
                    ok = False
                    break
            score = self.evaluate(dev)[0] if ok else math.inf
            scores.append(score if math.isfinite(score) else None)
            log(stage="probe", lr=rate, dev=score, steps=steps)
            del opt
        self.store.load("init")
        return scores

    def probe_muon(self, base_lr, mults, steps, batch, dev, weight_decay=0.01, adam_lr_mult=0.85):
        """Short annealed Muon LR-multiplier probe from identical weights on identical batches."""
        scores = []
        for mult in mults:
            self.store.load("init")
            sched = schedule.Schedule(base_lr, base_lr, steps, max(2, steps // 4), decay_fraction=0.3)
            opt = self.optimizer(
                base_lr,
                beta2=0.995,
                opt_kind="muon",
                weight_decay=weight_decay,
                muon_lr_mult=mult,
                adam_lr_mult=adam_lr_mult,
            )
            stream = self.steps(batch, seed=9001)
            ok = True
            for step in range(1, steps + 1):
                loss, norm, _ = self.train_step(next(stream), opt, sched(step), count=False)
                if not (math.isfinite(loss) and math.isfinite(norm)):
                    ok = False
                    break
            score = self.evaluate(dev)[0] if ok else math.inf
            scores.append(score if math.isfinite(score) else None)
            log(
                stage="probe_muon",
                mult=mult,
                muon_lr=base_lr * mult,
                adam_lr=base_lr * adam_lr_mult,
                dev=score,
                steps=steps,
            )
            del opt
        self.store.load("init")
        return scores

    # ----------------------------------------------------------------- export
    def maybe_export(self, score, **info):
        if not math.isfinite(score):
            return
        budget = self.args.hours_to_complete * 3600
        better = self.exported is None or score < self.exported - max(1e-4, 2e-3 * abs(self.exported))
        spaced = self.export_left - self.remaining() > max(60.0, 0.1 * budget)
        if self.exported is None or (better and spaced):
            self.publish(score, **info)

    def publish(self, score, **info):
        start = time.monotonic()
        self.metrics.update(info, run=self.run_id, task=self.kind, dev_loss=score)
        self.metrics["steps"] = max(1, int(self.metrics.get("steps") or self.steps_done or 1))
        export(
            self.model, self.tok, data.destination(self.args), self.metrics, self.args.model,
            dtype=None if self.adapter else torch.bfloat16,
        )
        self.exported = score
        self.export_seconds = self.agreed(time.monotonic() - start)
        self.export_left = self.remaining()
        log(stage="export", dev=score, seconds=self.export_seconds, kind=info.get("stage"))

    # ------------------------------------------------------------ calibration
    @torch.no_grad()
    def calibrate(self, dev_score, fit_items=None, check_items=None):
        """Fold a Newton-fitted inverse temperature into untied head or verified final RMSNorm."""
        if self.preference or self.kl or not self.calib:
            return dev_score
        target = foldable_scale_target(self.model)
        if target is None:
            return dev_score
        kind, weight, one_plus = target
        cal_fit = list(fit_items) if fit_items is not None else list(self.calib)
        cal_check = list(check_items) if check_items is not None else list(self.dev)
        if not cal_fit or not cal_check:
            return dev_score
        # If folding into final RMSNorm, verify empirical logit linearity on 1 real item first.
        if kind == "norm":
            probe_mbs = self.build(cal_fit[:1], 1.0)
            if not probe_mbs:
                return dev_score
            self.model.eval()
            mb0 = probe_mbs[0]
            _, base_z = self.scored_logits(mb0)
            base_z = base_z.float().detach()
            orig_w = local(weight).detach().clone()
            _apply_scale_inplace(weight, 1.05, one_plus)
            _, scaled_z = self.scored_logits(mb0)
            scaled_z = scaled_z.float().detach()
            local(weight).copy_(orig_w)
            mean_err = float((scaled_z - base_z * 1.05).abs().mean().item()) if base_z.numel() else math.inf
            rel_err = float(
                (scaled_z - base_z * 1.05).norm().item() / max(1e-6, float(base_z.norm().item()))
            ) if base_z.numel() else math.inf
            is_bf16 = self.autocast or self.bf16_master
            mean_tol = 2e-2 if is_bf16 else 1e-3
            rel_tol = 1e-2 if is_bf16 else 1e-3
            linear_ok = base_z.numel() > 0 and mean_err < mean_tol and rel_err < rel_tol
            if sync_max([0.0 if linear_ok else 1.0], self.device)[0] > 0.0:
                log(stage="calibration_skipped", reason="norm_nonlinear", mean_err=mean_err, rel_err=rel_err)
                return dev_score
        baseline_check = dev_score if check_items is None else self.evaluate(cal_check)[0]
        self.model.eval()
        cached = []
        for mb in self.equalize(self.build(cal_fit, 1.0, budget=2 * self.token_budget)):
            if mb.dummy:
                self.scored_logits(mb)
                continue
            mb, logits = self.scored_logits(mb)
            keep = []
            for e in mb.examples:
                rows = (mb.owner == e).nonzero().flatten()
                keep.append(rows[:: max(1, math.ceil(len(rows) / 64))])
            idx = torch.cat(keep)
            owner = mb.owner[idx]
            counts = torch.bincount(owner, minlength=int(owner.max()) + 1).double()
            cached.append((logits[idx].to(torch.bfloat16), mb.targets[idx], 1.0 / counts[owner]))
        examples = sync_sum([float(len(cal_fit) if self.rank == 0 else 0)], self.device)[0]

        def moments(scale):
            slope = curvature = 0.0
            for z, y, w in cached:
                z = z.float()
                p = (scale * z).softmax(-1)
                mean = (p * z).sum(-1)
                truth = z.gather(-1, y[:, None]).flatten()
                slope += float(((mean - truth).double() * w).sum()) / examples
                curvature += float(((p * (z - mean[:, None]).square()).sum(-1).double() * w).sum()) / examples
            return sync_sum([slope, curvature], self.device)

        scale, lower, upper = 1.0, 0.5, 2.5
        for _ in range(12):
            slope, curvature = moments(scale)
            if abs(slope) < 1e-7 or curvature <= 1e-12:
                break
            if slope > 0:
                upper = scale
            else:
                lower = scale
            trial = scale - slope / curvature
            new = trial if lower <= trial <= upper else (lower + upper) / 2
            if abs(new - scale) < 1e-6:
                break
            scale = new
        cached.clear()
        if abs(scale - 1.0) < 1e-4:
            return dev_score
        original = local(weight).detach().clone()
        _apply_scale_inplace(weight, scale, one_plus)
        score, _ = self.evaluate(cal_check)
        if score < baseline_check:
            log(stage="calibrated", target=kind, inverse_temperature=scale, dev=score, before=baseline_check)
            self.metrics["inverse_temperature"] = scale
            self.metrics["calibration_target"] = kind
            return score if check_items is None else dev_score
        local(weight).copy_(original)
        log(stage="calibration_rejected", target=kind, inverse_temperature=scale, dev=score, before=baseline_check)
        return dev_score

    def devfit(self, base_lr, batch):
        """Absorb the unseen dev split into the final soup via 1 warmed gentle cosine epoch."""
        if (
            self.preference
            or self.kl
            or not self.dev
            or len(self.dev) < 16
            or os.getenv("SN56_DEVFIT", "1") == "0"
            or self.remaining() < max(12.0, 0.25 * self.reserve())
        ):
            return False
        t0 = time.monotonic()
        self.store.save("pre-devfit", torch.bfloat16)
        calib_before = self.evaluate(self.calib)[0] if self.calib else None
        dev_batch = min(len(self.dev), max(8, int(batch) // 2))
        rng = random.Random(20261214)
        order = list(range(len(self.dev)))
        rng.shuffle(order)
        chunks = [
            [self.dev[k] for k in order[at : at + dev_batch]]
            for at in range(0, len(order), dev_batch)
        ]
        if len(chunks) > 1 and len(chunks[-1]) < max(4, dev_batch // 4):
            chunks[-2] = chunks[-2] + chunks[-1]
            chunks.pop()
        total = max(1, len(chunks))
        warm = min(3, max(1, total // 5))
        devfit_alpha = 0.65
        devfit_tau = 10.0
        lr_mults = (0.28, 0.44, 0.18) if self.calib else (0.20,)
        kept = False
        used_lr = 0.0
        done = 0
        calib_after = None
        best_calib = calib_before
        best_state = None
        for mult in lr_mults:
            if self.remaining() < max(8.0, 0.18 * self.reserve()):
                break
            self.store.load("pre-devfit")
            lr_peak = max(1e-7, float(mult) * float(base_lr))
            opt = self.optimizer(lr_peak, beta2=0.99)
            ok = True
            steps_run = 0
            for step_idx, items in enumerate(chunks):
                if self.remaining() < max(6.0, 0.14 * self.reserve()):
                    break
                if step_idx < warm:
                    lr_now = lr_peak * float(step_idx + 1) / float(warm + 1)
                else:
                    prog = float(step_idx - warm) / float(max(1, total - warm))
                    lr_now = lr_peak * 0.5 * (1.0 + math.cos(math.pi * prog))
                loss, norm, _ = self.train_step(
                    items, opt, lr_now, count=True, alpha=devfit_alpha, smooth_tau=devfit_tau
                )
                bad = 0.0 if (math.isfinite(loss) and math.isfinite(norm) and norm < 20.0) else 1.0
                if sync_max([bad], self.device)[0] > 0.0:
                    ok = False
                    break
                steps_run += 1
            del opt
            if not (ok and steps_run > 0):
                continue
            if self.calib:
                c_val = self.evaluate(self.calib)[0]
                if math.isfinite(c_val) and c_val <= calib_before + 1.5e-3:
                    if not kept or c_val < best_calib:
                        best_calib = c_val
                        calib_after = c_val
                        used_lr = lr_peak
                        done = steps_run
                        kept = True
                        self.store.save("best-devfit", torch.bfloat16)
                        best_state = "best-devfit"
            else:
                used_lr = lr_peak
                done = steps_run
                kept = True
                break
        if best_state is not None:
            self.store.load(best_state)
            self.store.drop(best_state)
        elif not kept:
            self.store.load("pre-devfit")
        self.store.drop("pre-devfit")
        log(
            stage="devfit",
            kept=kept,
            steps=done,
            total=total,
            dev_rows=len(self.dev),
            lr=used_lr,
            calib_before=calib_before,
            calib_after=calib_after,
            seconds=time.monotonic() - t0,
        )
        return kept

    # ---------------------------------------------------------- start-up checks
    @torch.no_grad()
    def prepare_reference(self):
        """Cache reference sequence log-probs (initial weights / adapter disabled) for DPO."""
        if not self.preference:
            return
        self.model.eval()
        everything = self.train_items + self.dev
        with adapter_disabled(self.model):
            for mb in self.build(everything, 1.0, budget=2 * self.token_budget):
                pairs = mb.pairs
                mb, logits = self.scored_logits(mb)
                pos, sums, _ = self.sequence_logps(mb, logits)
                for key, k in pairs:
                    self.ref[key] = (float(sums[pos[2 * k]]), float(sums[pos[2 * k + 1]]))

    @torch.no_grad()
    def check_head_selection(self):
        """The scored-row hook must reproduce the rows of full logits."""
        items = (self.dev or self.train_items)[:2]
        mbs = self.build(items, 1.0)
        if not mbs:
            return
        mb = mbs[0].to(self.device)
        self.model.eval()
        full = self.forward(**mb.model_inputs())[mb.select].float()
        with scored_head(self.model, mb.select):
            part = self.forward(**mb.model_inputs())
        part = part.reshape(-1, part.shape[-1]).float()
        # Row selection is exact in exact arithmetic; BF16 GEMM tiling may differ by
        # a few ULPs, while a head that ignores the hook differs grossly.
        tol = 5e-2 if self.autocast or full.dtype != torch.float32 else 1e-3
        exact = part.shape == full.shape and bool(torch.allclose(part, full, atol=tol, rtol=tol))
        self.select_exact = sync_max([0.0 if exact else 1.0], self.device)[0] == 0.0
        log(stage="head_selection", exact=self.select_exact)

    @torch.no_grad()
    def check_packing(self):
        """Packed rows must reproduce padded per-example NLL on this architecture."""
        if not self.allow_packing:
            return
        items = sorted(self.dev or self.train_items, key=lambda x: (len(x[0]), x[0]))[:6]
        if len(items) < 2:
            self.allow_packing = False
            return
        self.model.eval()
        weights = [1.0] * len(items)
        a = self.example_nll(padded_batch(items, list(range(len(items))), weights, self.pad_id))
        b = self.example_nll(packed_batch(items, [list(range(len(items)))], weights, self.pad_id))
        diff = max(abs(a[k] - b[k]) for k in a)
        exact32 = next(self.model.parameters()).dtype == torch.float32 and self.device.type == "cpu"
        worst = sync_max([diff], self.device)[0]
        self.allow_packing = worst <= (2e-4 if exact32 else 3e-2)
        log(stage="packing_check", max_abs_diff=worst, enabled=self.allow_packing)

    def example_nll(self, mb):
        mb, logits = self.scored_logits(mb)
        pos, sums, counts = self.sequence_logps(mb, logits)
        return {e: float(-sums[k] / counts[k]) for e, k in pos.items()}

    @torch.no_grad()
    def check_hidden_ce(self):
        """Verify chunked hidden->head->NLL reproduces full logits NLL before enabling it."""
        if (
            self.preference
            or self.kl
            or self.world > 1
            or os.getenv("SN56_HIDDEN_CE", "1") == "0"
        ):
            self.use_hidden_ce = False
            return
        head = self.model.get_output_embeddings()
        if not isinstance(head, torch.nn.Linear) or isinstance(head.weight, DTensor):
            self.use_hidden_ce = False
            return
        items = (self.dev or self.train_items)[:2]
        mbs = self.build(items, 1.0)
        if not mbs:
            self.use_hidden_ce = False
            return
        mb = mbs[0]
        self.model.eval()
        try:
            mb_ref, ref_logits = self.scored_logits(mb)
            ref_nll = chunked_nll(ref_logits, mb_ref.targets)
            _, got_nll = self.hidden_nll(mb)
            tol = 5e-2 if self.autocast else 1e-4
            ok = got_nll.shape == ref_nll.shape and bool(
                torch.allclose(got_nll, ref_nll, atol=tol, rtol=tol)
            )
        except Exception:
            ok = False
        self.use_hidden_ce = sync_max([0.0 if ok else 1.0], self.device)[0] == 0.0
        log(stage="hidden_ce_check", enabled=self.use_hidden_ce)

    def calibrate_tokens(self):
        """Fit peak memory = base + slope * tokens on the device; size micro-batches from it."""
        if self.device.type != "cuda" or os.getenv("SN56_TOKEN_BUDGET"):
            return
        total = torch.cuda.get_device_properties(self.device).total_memory
        vocab = self.model.get_input_embeddings().weight.shape[0]
        sizes = (1024, 2048)
        peaks = []
        self.model.train()
        head = self.model.get_output_embeddings()
        for size in sizes:
            ids = torch.randint(0, vocab, (1, size), device=self.device)
            select = torch.ones_like(ids, dtype=torch.bool)
            select[:, -1] = False
            targets = ids[:, 1:].reshape(-1)
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
            ctx = (
                torch.autocast(self.device.type, dtype=torch.bfloat16, cache_enabled=True)
                if self.autocast
                else nullcontext()
            )
            with ctx:
                if self.use_hidden_ce:
                    with capture_head_hidden(self.model, select) as box:
                        self.forward(input_ids=ids, use_cache=False)
                    nll = chunked_hidden_nll(
                        box["hidden"], head.weight, head.bias, targets, softcap=self.softcap
                    )
                    nll.mean().backward()
                else:
                    with scored_head(self.model, select if self.select_exact else None):
                        logits = self.forward(input_ids=ids, use_cache=False)
                    if not self.select_exact:
                        logits = logits[select]
                    chunked_nll(logits.reshape(-1, logits.shape[-1]), targets).mean().backward()
                    del logits
            torch.cuda.synchronize(self.device)
            peaks.append(float(torch.cuda.max_memory_allocated(self.device)))
            for p in self.trainable:
                p.grad = None
        peaks = sync_max(peaks, self.device)
        slope = max(1.0, (peaks[1] - peaks[0]) / (sizes[1] - sizes[0]))
        base = peaks[0] - slope * sizes[0]
        states = sum(local(p).numel() for p in self.trainable) * (12 if self.bf16_master else 8)
        capacity = int((0.86 * total - base - states - 1.5 * 2**30) / slope)
        planned = self.token_budget
        self.token_budget = int(max(512, min(16384, capacity)))
        torch.cuda.empty_cache()
        log(stage="memory", planned=planned, measured=self.token_budget, slope_bytes_per_token=slope,
            base_gib=base / 2**30, total_gib=total / 2**30, hidden_ce=self.use_hidden_ce,
            bf16_master=self.bf16_master)

    def benchmark_layout(self, batch):
        """Time padded vs packed on real GPU steps and keep the faster exact layout."""
        if (
            self.device.type != "cuda"
            or not self.allow_packing
            or self.preference
            or self.kl
            or len(self.train_items) < batch
            or os.getenv("SN56_LAYOUT_BENCH", "1") == "0"
        ):
            return None
        timings = {}
        opt = self.optimizer(0.0)
        for layout in ("padded", "packed"):
            stream = self.steps(batch, seed=9001)
            # 1 warmup step + 2 timed steps
            try:
                self.train_step(next(stream), opt, 0.0, count=False, force_layout=layout)
                torch.cuda.synchronize(self.device)
                t0 = time.monotonic()
                for _ in range(2):
                    self.train_step(next(stream), opt, 0.0, count=False, force_layout=layout)
                torch.cuda.synchronize(self.device)
                timings[layout] = self.agreed((time.monotonic() - t0) / 2.0)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                timings[layout] = math.inf
        del opt
        self.store.load("init")
        if all(math.isfinite(v) for v in timings.values()):
            best_layout = "padded" if timings["padded"] <= timings["packed"] * 1.02 else "packed"
            self.preferred_layout = best_layout
            log(
                stage="layout_bench",
                padded_sec=timings["padded"],
                packed_sec=timings["packed"],
                selected=best_layout,
            )
            return timings[best_layout]
        return None

    # ---------------------------------------------------------------- driver
    def train(self):
        start = time.monotonic()
        n = len(self.train_items)
        batch = min(n, schedule.batch_examples(n, self.preference))
        steps_per_epoch = max(1, n // batch)
        epochs = schedule.target_epochs(n)
        prior = schedule.prior_lr(self.mode, self.width, batch, self.preference)
        log(stage="setup", task=self.kind, mode=self.mode, train=n, dev=len(self.dev), calib=len(self.calib),
            batch=batch, steps_per_epoch=steps_per_epoch, epochs=epochs, prior_lr=prior,
            packing=self.allow_packing, token_budget=self.token_budget, world=self.world, kl=self.kl,
            row_alpha=self.row_alpha, row_cap=self.row_cap)
        self.check_head_selection()
        self.check_hidden_ce()
        self.check_packing()
        self.calibrate_tokens()
        # Tune batch size up to 96 on large-N GPU SFT (~516 steps/ep on 50k rows), maximizing H100
        # throughput so 10-11 converged members enter the soup while keeping rich curvature updates.
        if not self.preference and not self.kl and n >= 20_000 and self.device.type == "cuda":
            sample_n = min(512, n)
            mean_len = sum(len(self.train_items[i][0]) for i in range(sample_n)) / max(1, sample_n)
            target_b = batch
            if mean_len > 0 and mean_len * 96 <= 1.65 * self.token_budget and n // 96 >= 300:
                target_b = 96
            elif mean_len > 0 and mean_len * 80 <= 1.45 * self.token_budget and n // 80 >= 300:
                target_b = 80
            if target_b > batch and n // target_b >= 300:
                batch = target_b
                steps_per_epoch = max(1, n // batch)
                prior = schedule.prior_lr(self.mode, self.width, batch, self.preference)
                log(stage="batch_tuned", batch=batch, steps_per_epoch=steps_per_epoch,
                    prior_lr=prior, mean_len=mean_len, token_budget=self.token_budget)
        self.prepare_reference()
        self.store.save("init", torch.bfloat16 if self.bf16_master else torch.float32)
        init_score, _ = self.evaluate(self.dev)
        log(stage="init", dev=init_score, eval_seconds=self.eval_seconds)

        # Benchmark padded vs packed layout on GPU (or measure step time on CPU).
        sec_per_step = self.benchmark_layout(batch)
        if sec_per_step is None:
            opt = self.optimizer(0.0)
            stream = self.steps(batch, seed=9001)
            timing = []
            for _ in range(2):
                t = time.monotonic()
                self.train_step(next(stream), opt, 0.0, count=False)
                timing.append(time.monotonic() - t)
            del opt
            self.store.load("init")
            sec_per_step = self.agreed(timing[-1])

        avail = self.remaining() - self.reserve()
        eval_cost = self.eval_seconds
        interval = max(5, steps_per_epoch // 4)
        interval = max(interval, int(math.ceil(eval_cost / max(1e-3, 0.1 * sec_per_step))))

        def run_fit(seconds):
            per = sec_per_step * 1.04 + eval_cost / interval
            return int(0.93 * seconds / max(1e-3, per))

        planned = int(round(epochs * steps_per_epoch))
        n_rates = 4 if avail > 2.5 * epochs * steps_per_epoch * sec_per_step else 3
        probe_steps = int(min(26, max(12, round(0.04 * min(planned, run_fit(avail))))))
        probe_dev = self.dev[:PROBE_DEV]

        def probe_cost(steps, count=n_rates):
            return count * (steps * sec_per_step + eval_cost * len(probe_dev) / max(1, len(self.dev)))

        while probe_cost(probe_steps) > 0.08 * avail and probe_steps > 4:
            probe_steps = max(4, int(probe_steps * 0.7))
        selected, rates, scores = prior, [], []
        probe_horizon = probe_steps
        t0 = time.monotonic()
        if probe_cost(probe_steps) <= 0.12 * avail and os.getenv("SN56_LR_PROBE") != "0" and probe_dev:
            rates = schedule.probe_grid(prior, n_rates)
            scores = self.probe(rates, probe_steps, batch, probe_dev)
            # Expand upward for PR #1505 damaged checkpoints (when largest rate wins).
            for _ in range(2):
                finite = [s for s in scores if s is not None]
                spent = probe_cost(probe_steps, len(rates))
                if not finite or scores[-1] != min(finite) or spent + probe_cost(probe_steps, 1) > 0.14 * avail:
                    break
                rates.append(rates[-1] * 2.0)
                scores += self.probe(rates[-1:], probe_steps, batch, probe_dev)
            # Expand downward for clean large-N SFT (when smallest rate wins).
            for _ in range(2):
                finite = [s for s in scores if s is not None]
                spent = probe_cost(probe_steps, len(rates))
                if not finite or scores[0] != min(finite) or spent + probe_cost(probe_steps, 1) > 0.14 * avail:
                    break
                low_rate = rates[0] * 0.5
                low_score = self.probe([low_rate], probe_steps, batch, probe_dev)
                rates = [low_rate] + rates
                scores = low_score + scores
            choice = schedule.refine(rates, scores)
            if choice is not None:
                selected = choice
            # Stage 2 local refinement at longer horizon when wall-clock permits (essential for accurate anchor_lr!).
            fine_steps = int(min(42, max(probe_steps, round(0.08 * steps_per_epoch))))
            spent_now = time.monotonic() - t0
            if (
                choice is not None
                and fine_steps > probe_steps + 8
                and avail >= 1500.0
                and spent_now + probe_cost(fine_steps, 3) <= 0.13 * avail
            ):
                fine_rates = [choice / math.sqrt(2.0), choice, choice * math.sqrt(2.0)]
                fine_scores = self.probe(fine_rates, fine_steps, batch, probe_dev)
                fine_choice = schedule.refine(fine_rates, fine_scores)
                log(stage="probe_fine", rates=fine_rates, scores=fine_scores, selected=fine_choice, steps=fine_steps)
                if fine_choice is not None:
                    selected = fine_choice
                    probe_horizon = fine_steps
        log(stage="probe_done", rates=rates, scores=scores, selected=selected, steps=probe_horizon,
            seconds=time.monotonic() - t0)

        avail = self.remaining() - self.reserve()
        run_steps = max(4, min(planned, run_fit(avail)))
        anneal_after = max(steps_per_epoch, interval * 3)

        def base_for(length, anchor=None, wsd_zero=False):
            ref_lr = selected if anchor is None else anchor
            if not rates or length <= probe_horizon or probe_horizon <= 0:
                return ref_lr
            # WSD-to-zero decays linearly to 0.0 and tolerates full probed LR (exponent 0.03);
            # long un-annealed/cosine runs retain calibrated 0.14 horizon scaling.
            exp = 0.03 if wsd_zero else 0.14
            floor = 0.85 if wsd_zero else 0.58
            factor = (probe_horizon / float(length)) ** exp
            return ref_lr * max(floor, min(1.0, factor))

        neighbours = [1.28, 0.78]
        if len([s for s in scores if s is not None]) > 1:
            ranked = sorted((s, r) for r, s in zip(rates, scores) if s is not None)
            if ranked[1][1] < ranked[0][1]:
                neighbours.reverse()

        neftune_a = NEFTUNE_ALPHA if (not self.preference and not self.kl) else 0.0
        muon_ready = (
            self.bf16_master
            and not self.adapter
            and not self.preference
            and not self.kl
            and os.getenv("SN56_MUON", "1") != "0"
        )
        # For large-N full-FT SFT with >= 2.2 epochs of wall-clock budget, skip the wasteful
        # un-annealed multi-epoch run0 and start directly with converged 1-epoch WSD-to-zero
        # trajectories so EVERY run enters the soup!
        fast_one_epoch = (
            not self.adapter
            and not self.preference
            and not self.kl
            and n >= 16_000
            and steps_per_epoch >= 150
            and avail >= 2.2 * steps_per_epoch * sec_per_step
        )
        muon_mult_anchor = 2.6
        muon_mult_full = 2.5
        if (
            muon_ready
            and fast_one_epoch
            and probe_dev
            and os.getenv("SN56_LR_PROBE") != "0"
        ):
            m_steps = int(min(22, max(12, probe_horizon)))
            if probe_cost(m_steps, 4) * 1.10 <= 0.08 * avail:
                tm = time.monotonic()
                m_mults = [2.0, 4.5, 10.0]
                m_scores = self.probe_muon(
                    selected, m_mults, m_steps, batch, probe_dev, weight_decay=0.015, adam_lr_mult=0.85
                )
                m_finite = [s for s in m_scores if s is not None]
                if m_finite and m_scores[-1] == min(m_finite):
                    m_mults.append(18.0)
                    m_scores += self.probe_muon(
                        selected, [18.0], m_steps, batch, probe_dev, weight_decay=0.015, adam_lr_mult=0.85
                    )
                elif m_finite and m_scores[0] == min(m_finite):
                    lo_s = self.probe_muon(
                        selected, [0.9], m_steps, batch, probe_dev, weight_decay=0.015, adam_lr_mult=0.85
                    )
                    m_mults = [0.9] + m_mults
                    m_scores = lo_s + m_scores
                m_choice = schedule.refine(m_mults, m_scores)
                if m_choice is not None and math.isfinite(m_choice):
                    muon_mult_anchor = max(0.50, min(18.0, float(m_choice)))
                # Calibrated horizon scaling for full-epoch WSD-to-zero Muon (exponent 0.22, proven best in text_v22);
                # schedule-area boost for cosine/wsd35_0/wsd45_0/wsd0 is applied inside the run loop.
                h_scale = max(0.32, min(1.0, (float(m_steps) / max(1.0, float(steps_per_epoch))) ** 0.22))
                muon_mult_full = max(0.60, min(8.0, muon_mult_anchor * h_scale))
                log(
                    stage="probe_muon_done",
                    mults=m_mults,
                    scores=m_scores,
                    selected_mult=muon_mult_anchor,
                    horizon_scale=h_scale,
                    full_mult=muon_mult_full,
                    muon_lr=selected * muon_mult_full,
                    steps=m_steps,
                    seconds=time.monotonic() - tm,
                )

        results = []
        if fast_one_epoch and muon_ready:
            # text_v27: Balanced Bimodal High-LR Low-Bias 10-Run Cross-Geometry Soup (built on v24 1.254920 +1.0048% + v22 58.46% WR!).
            # Combines 4 low-alpha precision anchors (alpha 0.30-0.38, b=64/80 -> wins D0-D6 & cuts SE) with
            # 6 high-LR high-alpha macro_anneal tail-crushers (alpha 0.48-0.54, b=80/96 -> +0.044 on D9),
            # keeping early runs bimodal so both 630W and 700W H100s build balanced soups + 93/97/100% tail_swa!
            queue = [
                {
                    "label": "run0",
                    "lr_factor": 1.00,
                    "batch_factor": 1.000,
                    "length": steps_per_epoch,
                    "epoch_mult": 1.00,
                    "sched": "wsd35_0",
                    "alpha": 0.50,
                    "smooth_tau": 28.0,
                    "neftune": neftune_a * 1.12,
                    "beta2": 0.995,
                    "macro_anneal": True,
                    "opt": "muon",
                    "weight_decay": 0.030,
                    "muon_lr_mult": muon_mult_full * 1.08,
                    "adam_lr_mult": 0.44,
                    "muon_momentum": 0.950,
                },
                {
                    "label": "run1",
                    "lr_factor": 1.00,
                    "batch_factor": 0.833,
                    "length": None,
                    "epoch_mult": 1.00,
                    "sched": "wsd45_0",
                    "alpha": 0.32,
                    "smooth_tau": 18.0,
                    "neftune": neftune_a * 1.05,
                    "beta2": 0.995,
                    "macro_anneal": True,
                    "opt": "muon",
                    "weight_decay": 0.026,
                    "muon_lr_mult": muon_mult_full * 1.04,
                    "adam_lr_mult": 0.48,
                    "muon_momentum": 0.950,
                },
                {
                    "label": "run2",
                    "lr_factor": 1.08,
                    "batch_factor": 0.667,
                    "length": None,
                    "epoch_mult": 1.00,
                    "sched": "wsd25_0",
                    "alpha": 0.34,
                    "smooth_tau": 14.0,
                    "neftune": neftune_a * 1.10,
                    "beta2": 0.995,
                    "macro_anneal": True,
                    "opt": "adamw",
                    "weight_decay": 0.008,
                },
            ]
            extra_planned = True
        elif fast_one_epoch:
            queue = [
                {
                    "label": "run0",
                    "lr_factor": 1.18,
                    "batch_factor": 1.00,
                    "length": steps_per_epoch,
                    "sched": "wsd25_0",
                    "alpha": 0.58,
                    "smooth_tau": 28.0,
                    "neftune": neftune_a,
                    "beta2": 0.995,
                    "macro_anneal": False,
                },
                {
                    "label": "run1",
                    "lr_factor": 1.62,
                    "batch_factor": 1.00,
                    "length": steps_per_epoch,
                    "sched": "wsd25_0",
                    "alpha": 0.58,
                    "smooth_tau": 28.0,
                    "neftune": neftune_a,
                    "beta2": 0.995,
                    "macro_anneal": False,
                },
            ]
            extra_planned = True
        else:
            queue = [
                {
                    "label": "run0",
                    "lr_factor": 1.0,
                    "batch_factor": 1.0,
                    "length": run_steps,
                    "sched": "wsd",
                    "alpha": self.row_alpha,
                    "smooth_tau": 0.0,
                    "neftune": neftune_a,
                    "beta2": 0.99,
                }
            ]
            extra_planned = False
        recentered = False
        recentered_high = False
        bracket_extended = False
        objective_chosen = False
        muon_selected = False
        muon_overhead = 1.12
        anchor_lr = selected

        def prune_store():
            if len(self.store.slots) <= MAX_SOUP_SLOTS + 1:
                return
            scored_slots = []
            for r in results:
                b_slot = f"{r['label']}-best"
                f_slot = f"{r['label']}-final"
                if b_slot in self.store and math.isfinite(r["best"]):
                    scored_slots.append((r["best"], b_slot))
                if f_slot in self.store and r["steps"] != r["best_step"] and math.isfinite(r["final"]):
                    scored_slots.append((r["final"], f_slot))
            scored_slots.sort()
            keep = {"init"} | {slot for _, slot in scored_slots[:MAX_SOUP_SLOTS]}
            for slot in list(self.store.slots):
                if slot not in keep:
                    self.store.drop(slot)

        while queue:
            cfg_item = queue.pop(0)
            label = cfg_item["label"]
            factor = cfg_item["lr_factor"]
            batch_factor = cfg_item["batch_factor"]
            length = cfg_item["length"]
            sched_kind = cfg_item["sched"]
            alpha_run = cfg_item["alpha"]
            smooth_tau_run = float(cfg_item.get("smooth_tau", 0.0))
            neft_run = cfg_item["neftune"]
            beta2_run = cfg_item["beta2"]
            opt_run = cfg_item.get("opt", "adamw")
            wd_run = float(cfg_item.get("weight_decay", 0.0))
            muon_mult_run = float(cfg_item.get("muon_lr_mult", muon_mult_anchor))
            adam_mult_run = float(cfg_item.get("adam_lr_mult", 0.85))
            muon_mom_run = float(cfg_item.get("muon_momentum", 0.95))

            if not fast_one_epoch:
                if not recentered and len(results) >= 4 and not self.adapter:
                    recentered = True
                    converged = [
                        r for r in results[1:]
                        if math.isfinite(r["best"]) and r.get("norm_lr") and r.get("opt", "adamw") == "adamw"
                    ]
                    if converged:
                        win_r = min(converged, key=lambda r: r["best"])
                        if abs(win_r["norm_lr"] - anchor_lr) / max(1e-12, anchor_lr) > 0.05:
                            anchor_lr = win_r["norm_lr"]
                            log(stage="recenter_lr", from_run=win_r["label"], anchor_lr=anchor_lr, dev=win_r["best"])
                            if win_r["label"] == "run2":
                                factor = 1.22
                                recentered_high = True
                elif recentered_high and len(results) >= 5 and not self.adapter:
                    recentered_high = False
                    r4 = results[-1]
                    prev_best = min((r["best"] for r in results[1:-1] if math.isfinite(r["best"])), default=math.inf)
                    if math.isfinite(r4["best"]) and r4["best"] < prev_best and r4.get("norm_lr") and r4.get("opt", "adamw") == "adamw":
                        anchor_lr = r4["norm_lr"]
                        log(stage="recenter_lr_high", from_run=r4["label"], anchor_lr=anchor_lr, dev=r4["best"])

            run_batch = max(8, min(n, int(round(batch * batch_factor))))
            lr_batch_scale = math.sqrt(run_batch / max(1, batch))
            run_epoch_steps = max(1, n // run_batch)
            ep_mult = float(cfg_item.get("epoch_mult", 1.0))
            if length is None:
                if fast_one_epoch:
                    length = max(8, int(round(run_epoch_steps * ep_mult)))
                else:
                    best_r = min(results, key=lambda r: r["best"])
                    best_ex = max(8, best_r["best_step"]) * best_r.get("batch", batch)
                    if 0.85 * n <= best_ex <= 1.08 * n:
                        opt_ex = n
                    elif 1.85 * n <= best_ex <= 2.08 * n:
                        opt_ex = 2 * n
                    elif best_r["best_step"] < 0.88 * best_r["steps"]:
                        opt_ex = best_ex
                    else:
                        opt_ex = best_r["steps"] * best_r.get("batch", batch)
                    length = max(8, opt_ex // max(1, run_batch))
            step_cost_factor = run_batch / max(1, batch)
            eff_cost_factor = step_cost_factor * (muon_overhead if opt_run == "muon" else 1.0)
            post_cushion = max(35.0, 0.35 * self.reserve())
            est_fit = int(
                run_fit(max(0.0, self.remaining() - self.reserve() - post_cushion))
                / max(0.25, eff_cost_factor)
            )
            if results and (length < 8 or est_fit < 0.93 * length):
                continue
            self.store.load("init")
            is_wsd_zero = sched_kind in ("wsd0", "wsd25_0", "wsd35_0", "wsd45_0")
            base = base_for(max(8, int(round(length * step_cost_factor))), anchor=anchor_lr, wsd_zero=is_wsd_zero)
            if is_wsd_zero and (fast_one_epoch or recentered):
                sel_eff = base
            elif sched_kind.startswith("wsd"):
                sel_eff = base * 1.12 if recentered else anchor_lr
            else:
                sel_eff = base
            if label == "run0" and not fast_one_epoch:
                run_interval = max(4, min(length, int(round(interval / max(0.25, step_cost_factor)))))
            elif fast_one_epoch and label != "run0":
                run_interval = run_epoch_steps if ep_mult > 1.15 else length
            else:
                run_interval = max(4, min(length, max(length // 2, int(round(interval / max(0.25, step_cost_factor))))))
            run_anneal_after = max(run_interval * 3, int(round(anneal_after / max(0.25, step_cost_factor))))
            macro_anneal_run = bool(cfg_item.get("macro_anneal", False))
            # Schedule-area-matched Muon LR relative to wsd25_0 (area 0.875):
            sched_muon_boost = {
                "cosine": 1.48,
                "wsd45_0": 1.12,
                "wsd35_0": 1.06,
                "wsd25_0": 1.00,
                "wsd0": 0.98,
            }.get(sched_kind, 1.00)
            muon_mult_eff = (muon_mult_run * sched_muon_boost) if opt_run == "muon" else 0.0
            result = self.run(
                label,
                base * factor * lr_batch_scale,
                sel_eff * factor * lr_batch_scale,
                length,
                run_batch,
                seed=421 + 7919 * len(results),
                interval=run_interval,
                anneal_after=run_anneal_after,
                allow_anneal=(not fast_one_epoch and label in ("run0", "long")),
                neftune_alpha=neft_run,
                sched_kind=sched_kind,
                alpha=alpha_run,
                macro_anneal=macro_anneal_run,
                beta2=beta2_run,
                epoch_steps=run_epoch_steps,
                smooth_tau=smooth_tau_run,
                opt_kind=opt_run,
                weight_decay=wd_run,
                muon_lr_mult=muon_mult_eff,
                adam_lr_mult=adam_mult_run,
                muon_momentum=muon_mom_run,
            )
            result.update(
                base_lr=base * factor * lr_batch_scale,
                selected_lr=sel_eff * factor * lr_batch_scale,
                norm_lr=anchor_lr * factor,
            )
            if opt_run == "muon" and result["steps"] > 0 and sec_per_step > 0:
                measured_ratio = (result["sec_per_step"] / max(0.25, step_cost_factor)) / sec_per_step
                if math.isfinite(measured_ratio) and 0.9 <= measured_ratio <= 3.0:
                    muon_overhead = max(1.0, measured_ratio)
            results.append(result)
            prune_store()
            log(stage="run_done", **result)
            if not math.isfinite(result["best"]):
                break

            # Adaptive Muon + AdamW cross-geometry fast_one_epoch orchestration:
            if fast_one_epoch and muon_ready and not muon_selected and len(results) == 3 and not queue:
                muon_selected = True
                m0, m1, a2 = results[0]["best"], results[1]["best"], results[2]["best"]
                best_muon = min(m0, m1)
                # Keep win_m anchored in the proven high-LR low-bias basin (1.08..1.26x full_mult)
                # so individual Muon members stay diverse and deliver maximum soup variance reduction!
                win_m = muon_mult_full * (1.10 if m0 <= m1 else 1.24)
                if math.isfinite(m0) and math.isfinite(m1):
                    if m1 < m0 - 0.0020:
                        win_m = min(6.5, win_m * 1.05)
                    elif m0 < m1 - 0.0020:
                        win_m = max(0.85 * muon_mult_full, win_m * 0.96)
                win_m_sched = "wsd35_0" if (math.isfinite(m0) and (not math.isfinite(m1) or m0 <= m1)) else "wsd45_0"
                alt_m_sched = "wsd45_0" if win_m_sched == "wsd35_0" else "wsd35_0"
                use_hybrid = math.isfinite(best_muon) and (not math.isfinite(a2) or best_muon <= a2 + 0.025)
                log(
                    stage="optimizer_select",
                    use_muon=use_hybrid,
                    muon0_dev=m0,
                    muon1_dev=m1,
                    adam_dev=a2,
                    win_muon_mult=win_m,
                    win_muon_sched=win_m_sched,
                    anchor_lr=anchor_lr,
                    muon_overhead=muon_overhead,
                )
                n0 = neftune_a
                if use_hybrid:
                    # text_v27: Balanced Bimodal 10-Run Cross-Geometry Soup (6 Muon + 4 AdamW, b=64/80/96, zero b=112)!
                    # Interleaves high-LR tail-crushing Muon/AdamW (alpha 0.48-0.54 -> +0.24) with low-alpha precision
                    # anchors (alpha 0.30-0.38, b=64/80) so BOTH win-rate (D0-D6) and hard-tail gain (D7-D9) peak together!
                    m_specs = [
                        # (opt, lr_fac, b_fac, sched, alpha, tau, neft, b2, ma, wd, m_mult, a_mult, mom, ep_mult)
                        ("muon",  1.00, 0.833, "wsd45_0",   0.48, 28.0, n0 * 1.14, 0.995, True,  0.032, win_m * 1.12, 0.42, 0.955, 1.00),
                        ("adamw", 1.14, 1.000, "wsd35_0",   0.52, 28.0, n0 * 1.12, 0.995, True,  0.004, 0.0,          1.00, 0.950, 1.00),
                        ("muon",  1.00, 1.000, "cosine",    0.54, 12.0, n0 * 1.15, 0.995, True,  0.036, win_m * 1.16, 0.40, 0.945, 1.00),
                        ("adamw", 1.18, 0.833, "wsd45_0",   0.52, 10.0, n0 * 1.12, 0.995, True,  0.004, 0.0,          1.00, 0.950, 1.00),
                        ("muon",  1.00, 0.833, "wsd35_0",   0.36, 16.0, n0 * 1.06, 0.995, True,  0.028, win_m * 1.02, 0.46, 0.942, 1.00),
                        ("muon",  1.00, 1.000, "wsd25_0",   0.50, 24.0, n0 * 1.14, 0.995, True,  0.034, win_m * 1.10, 0.42, 0.955, 1.00),
                        ("adamw", 1.06, 0.667, "wsd35_0",   0.30, 16.0, n0 * 1.06, 0.995, True,  0.008, 0.0,          1.00, 0.950, 1.00),
                        ("muon",  1.00, 1.000, "wsd35_0",   0.48, 26.0, n0 * 1.14, 0.995, True,  0.038, win_m * 1.06, 0.44, 0.938, 1.00),
                        ("adamw", 1.14, 0.833, "wsd25_0",   0.38, 14.0, n0 * 1.10, 0.995, True,  0.006, 0.0,          1.00, 0.950, 1.00),
                        ("muon",  1.00, 0.833, "cosine",    0.34, 18.0, n0 * 1.08, 0.995, True,  0.028, win_m * 1.08, 0.46, 0.948, 1.00),
                    ]
                else:
                    # Fallback to multi-horizon calibrated AdamW soup when Muon is unstable on a model.
                    m_specs = [
                        ("adamw", 1.14, 0.833, "wsd25_0", 0.48, 28.0, n0 * 1.15, 0.995, True,  0.008, 0.0, 1.0, 0.95, 1.45),
                        ("adamw", 1.02, 1.000, "wsd25_0", 0.38, 32.0, n0 * 1.10, 0.995, False, 0.012, 0.0, 1.0, 0.95, 1.55),
                        ("adamw", 1.24, 0.833, "wsd25_0", 0.50, 28.0, n0 * 1.15, 0.995, True,  0.000, 0.0, 1.0, 0.95, 1.00),
                        ("adamw", 1.10, 1.000, "cosine",  0.46, 28.0, n0 * 1.15, 0.995, False, 0.010, 0.0, 1.0, 0.95, 1.40),
                        ("adamw", 0.94, 0.667, "wsd25_0", 0.38, 32.0, n0,        0.995, False, 0.010, 0.0, 1.0, 0.95, 1.25),
                        ("adamw", 1.20, 1.000, "wsd0",    0.44, 30.0, n0 * 1.10, 0.995, False, 0.000, 0.0, 1.0, 0.95, 1.00),
                        ("adamw", 1.06, 0.833, "wsd25_0", 0.54, 26.0, n0 * 0.85, 0.990, False, 0.015, 0.0, 1.0, 0.95, 1.00),
                        ("adamw", 1.30, 1.000, "wsd25_0", 0.52, 28.0, n0 * 1.20, 0.995, True,  0.000, 0.0, 1.0, 0.95, 1.00),
                    ]
                cap = max(2, MAX_TRAJECTORIES - len(results))
                for k, (ok, f_lr, f_b, sk, al, tau, nf, b2, ma, wd_v, mm, am, mo, em) in enumerate(
                    m_specs[:cap], start=len(results)
                ):
                    queue.append(
                        {
                            "label": f"run{k}",
                            "lr_factor": f_lr,
                            "batch_factor": f_b,
                            "length": None,
                            "epoch_mult": em,
                            "sched": sk,
                            "alpha": al,
                            "smooth_tau": tau,
                            "neftune": nf,
                            "beta2": b2,
                            "macro_anneal": ma,
                            "opt": ok,
                            "weight_decay": wd_v,
                            "muon_lr_mult": mm,
                            "adam_lr_mult": am,
                            "muon_momentum": mo,
                        }
                    )

            # Adaptive fast_one_epoch orchestration (non-Muon path: FSDP / LoRA / fallback):
            if fast_one_epoch and not muon_ready and not bracket_extended and len(results) == 2:
                bracket_extended = True
                r0_b, r1_b = results[0]["best"], results[1]["best"]
                if r1_b < r0_b - 0.0045:
                    queue.append(
                        {
                            "label": "run2",
                            "lr_factor": 2.10,
                            "batch_factor": 1.00,
                            "length": steps_per_epoch,
                            "sched": "wsd25_0",
                            "alpha": 0.58,
                            "smooth_tau": 28.0,
                            "neftune": neftune_a,
                            "beta2": 0.995,
                            "macro_anneal": False,
                        }
                    )
                elif r0_b < r1_b - 0.0045:
                    queue.append(
                        {
                            "label": "run2",
                            "lr_factor": 0.82,
                            "batch_factor": 1.00,
                            "length": steps_per_epoch,
                            "sched": "wsd25_0",
                            "alpha": 0.58,
                            "smooth_tau": 28.0,
                            "neftune": neftune_a,
                            "beta2": 0.995,
                            "macro_anneal": False,
                        }
                    )
                else:
                    recentered = True
                    win_r = min(results, key=lambda r: r["best"])
                    if win_r.get("norm_lr"):
                        anchor_lr = win_r["norm_lr"]
                        log(stage="recenter_lr", from_run=win_r["label"], anchor_lr=anchor_lr, dev=win_r["best"])
                    queue.append(
                        {
                            "label": "run2",
                            "lr_factor": 1.00,
                            "batch_factor": 1.00,
                            "length": steps_per_epoch,
                            "sched": "wsd25_0",
                            "alpha": self.row_alpha,
                            "smooth_tau": 0.0,
                            "neftune": neftune_a,
                            "beta2": 0.995,
                            "macro_anneal": False,
                        }
                    )
            # 2) If a 3rd LR bracket run ran before recentering, recenter now and run hybrid A/B at run3.
            elif fast_one_epoch and not muon_ready and not recentered and len(results) == 3:
                recentered = True
                valid3 = [r for r in results if math.isfinite(r["best"]) and r.get("norm_lr")]
                if valid3:
                    win_r = min(valid3, key=lambda r: r["best"])
                    anchor_lr = win_r["norm_lr"]
                    log(stage="recenter_lr", from_run=win_r["label"], anchor_lr=anchor_lr, dev=win_r["best"])
                queue.append(
                    {
                        "label": "run3",
                        "lr_factor": 1.00,
                        "batch_factor": 1.00,
                        "length": steps_per_epoch,
                        "sched": "wsd25_0",
                        "alpha": self.row_alpha,
                        "smooth_tau": 0.0,
                        "neftune": neftune_a,
                        "beta2": 0.995,
                        "macro_anneal": False,
                    }
                )
            # 3) Right after the hybrid A/B run finishes, select the winning objective and enqueue
            #    12 diverse higher-LR low-bias converged members for the weight soup!
            elif fast_one_epoch and not muon_ready and recentered and not objective_chosen and not queue:
                objective_chosen = True
                best_smooth = min(r["best"] for r in results[:-1] if math.isfinite(r["best"]))
                hybrid_score = results[-1]["best"]
                use_smooth = not (math.isfinite(hybrid_score) and hybrid_score < best_smooth - 5e-4)
                log(
                    stage="objective_select",
                    use_smooth_macro=use_smooth,
                    smooth_dev=best_smooth,
                    hybrid_dev=hybrid_score,
                    anchor_lr=anchor_lr,
                )
                n0 = neftune_a
                if use_smooth:
                    # Higher-LR low-bias diverse soup: spans LR 0.98..1.32x anchor, batches 80/96/112,
                    # objectives alpha=0.45..0.82 (plus upward macro_anneal on alternating members),
                    # schedules wsd25_0/wsd0/cosine, and beta2/NEFTune diversity.
                    specs = [
                        (1.12, 0.833, "wsd25_0", 0.62, 26.0, n0, 0.995, True),
                        (1.06, 1.000, "wsd0", 0.56, 28.0, n0, 0.995, False),
                        (1.22, 1.000, "wsd25_0", 0.68, 24.0, n0 * 1.20, 0.995, True),
                        (1.00, 1.167, "cosine", 0.52, 32.0, n0, 0.99, False),
                        (1.18, 0.833, "wsd0", 0.76, 20.0, n0, 0.995, False),
                        (1.28, 1.167, "wsd25_0", 0.58, 28.0, n0 * 1.15, 0.995, True),
                        (1.04, 0.833, "wsd25_0", 0.45, 34.0, n0 * 0.80, 0.99, False),
                        (1.15, 1.000, "cosine", 0.64, 24.0, n0, 0.995, True),
                        (1.32, 1.167, "wsd0", 0.60, 26.0, n0 * 1.25, 0.995, False),
                        (0.98, 1.000, "wsd25_0", 0.82, 18.0, n0, 0.99, False),
                        (1.20, 1.167, "wsd25_0", 0.55, 30.0, n0, 0.995, True),
                        (1.10, 0.833, "wsd0", 0.66, 24.0, n0 * 1.10, 0.995, False),
                    ]
                else:
                    a0 = self.row_alpha
                    specs = [
                        (1.10, 0.833, "wsd25_0", min(0.40, a0 + 0.10), 0.0, n0, 0.995, True),
                        (1.04, 1.000, "wsd0", a0, 0.0, n0, 0.995, False),
                        (1.20, 1.000, "wsd25_0", 0.48, 30.0, n0 * 1.15, 0.995, True),
                        (1.00, 1.167, "cosine", a0, 0.0, n0, 0.99, False),
                        (1.16, 0.833, "wsd0", min(0.38, a0 + 0.08), 0.0, n0, 0.995, False),
                        (1.26, 1.167, "wsd25_0", a0, 0.0, n0 * 1.20, 0.995, True),
                        (1.02, 0.833, "wsd25_0", a0, 0.0, n0 * 0.80, 0.99, False),
                        (1.14, 1.000, "cosine", min(0.36, a0 + 0.06), 0.0, n0, 0.995, False),
                        (1.28, 1.167, "wsd0", a0, 0.0, n0 * 1.15, 0.995, True),
                        (0.98, 1.000, "wsd25_0", min(0.38, a0 + 0.08), 0.0, n0, 0.99, False),
                        (1.18, 1.167, "wsd25_0", a0, 0.0, n0, 0.995, True),
                        (1.08, 0.833, "wsd0", min(0.35, a0 + 0.05), 0.0, n0, 0.995, False),
                    ]
                cap = max(2, MAX_TRAJECTORIES - len(results))
                for k, (f_lr, f_b, sk, al, tau, nf, b2, ma) in enumerate(specs[:cap], start=len(results)):
                    queue.append(
                        {
                            "label": f"run{k}",
                            "lr_factor": f_lr,
                            "batch_factor": f_b,
                            "length": None,
                            "sched": sk,
                            "alpha": al,
                            "smooth_tau": tau,
                            "neftune": nf,
                            "beta2": b2,
                            "macro_anneal": ma,
                        }
                    )

            if not fast_one_epoch and label == "run0":
                settled = result["steps"]
                open_ended = (
                    not result["annealed"]
                    and settled >= 0.98 * result["planned"]
                    and result["best_step"] == settled
                )
                longer = min(2 * settled, run_fit(self.remaining() - self.reserve()))
                if open_ended and longer >= 1.3 * settled:
                    queue.append(
                        {
                            "label": "long",
                            "lr_factor": 1.0,
                            "batch_factor": 1.0,
                            "length": longer,
                            "sched": "wsd",
                            "alpha": self.row_alpha,
                            "smooth_tau": 0.0,
                            "neftune": neftune_a,
                            "beta2": 0.99,
                        }
                    )
            if not fast_one_epoch and not extra_planned and (label == "long" or (label == "run0" and not queue)):
                extra_planned = True
                if self.adapter:
                    # Multi-trajectory LoRA soup diversity (WSD + macro_anneal + smooth_tau for 30-72B boss-round!)
                    lora_specs = [
                        (1.00, "wsd25_0", 0.48, 20.0, True),
                        (1.22, "wsd35_0", 0.54, 16.0, True),
                        (0.84, "cosine",  0.42, 24.0, True),
                        (1.12, "wsd45_0", 0.58, 14.0, True),
                    ]
                    for k, (f, sk, al, tau, ma) in enumerate(lora_specs, start=1):
                        queue.append(
                            {
                                "label": f"run{k}",
                                "lr_factor": f,
                                "batch_factor": 1.0,
                                "length": None,
                                "sched": sk,
                                "alpha": al if (not self.preference and not self.kl) else self.row_alpha,
                                "smooth_tau": tau if (not self.preference and not self.kl) else 0.0,
                                "neftune": neftune_a,
                                "beta2": 0.995,
                                "macro_anneal": ma if (not self.preference and not self.kl) else False,
                            }
                        )
                else:
                    a0 = self.row_alpha
                    n0 = neftune_a
                    specs = [
                        ("adamw", 1.00, 1.00, "wsd0", a0, n0, 0.99, 0.0, 0.0),
                        ("adamw", 1.30, 1.00, "wsd0", a0, n0, 0.99, 0.0, 0.0),
                        ("adamw", 0.78, 1.00, "wsd0", a0, n0, 0.99, 0.0, 0.0),
                        ("muon" if muon_ready else "adamw", 1.00, 1.00, "wsd25_0", min(0.35, a0 + 0.05), n0, 0.995, 0.01 if muon_ready else 0.0, 1.8),
                        ("muon" if muon_ready else "adamw", 1.00, 0.75, "wsd0", a0, n0, 0.995, 0.01 if muon_ready else 0.0, 3.0),
                        ("adamw", 1.05, 1.00, "wsd0", 0.85, n0, 0.995, 0.0, 0.0),
                        ("muon" if muon_ready else "adamw", 0.96, 0.50, "wsd0", min(0.35, a0 + 0.05), n0, 0.995, 0.02 if muon_ready else 0.0, 2.2),
                        ("adamw", 1.04, 1.25, "wsd0", a0, n0, 0.995, 0.0, 0.0),
                        ("muon" if muon_ready else "adamw", 0.98, 1.00, "wsd25_0", a0, n0 * 0.5, 0.995, 0.01 if muon_ready else 0.0, 4.2),
                        ("adamw", 1.02, 0.75, "wsd25_0", min(0.35, a0 + 0.08), n0, 0.99, 0.0, 0.0),
                        ("adamw", 1.00, 1.00, "wsd0", a0, n0, 0.995, 0.0, 0.0),
                        ("adamw", 1.00, 1.00, "wsd0", a0, n0, 0.99, 0.0, 0.0),
                    ]
                    cap = max(2, MAX_TRAJECTORIES - len(results))
                    for k, (ok, f_lr, f_b, sk, al, nf, b2, wd_v, mm) in enumerate(specs[:cap], start=1):
                        queue.append(
                            {
                                "label": f"run{k}",
                                "lr_factor": f_lr,
                                "batch_factor": f_b,
                                "length": None,
                                "sched": sk,
                                "alpha": al if (not self.preference and not self.kl) else a0,
                                "smooth_tau": 16.0 if al >= 0.80 else 0.0,
                                "neftune": nf if (not self.preference and not self.kl) else 0.0,
                                "beta2": b2,
                                "opt": ok,
                                "weight_decay": wd_v,
                                "muon_lr_mult": mm,
                                "adam_lr_mult": 0.85,
                            }
                        )
        score = self.finish(results, init_score, batch)
        self.publish(score, stage="final", steps=self.steps_done, runs=results, init_dev=init_score,
                     probe_rates=rates, probe_scores=scores, train_seconds=time.monotonic() - start)
        return score

    def finish(self, results, init_score, batch=32):
        candidates = []
        best_by_run = []
        converged_members = [
            r for r in results if r["label"] != "run0" and math.isfinite(r["best"])
        ]
        min_conv = min((r["best"] for r in converged_members), default=math.inf)
        for r in results:
            # Skip un-annealed run0 when >= 4 converged soup members beat it cleanly
            if (
                r["label"] == "run0"
                and not r.get("sched", "").endswith("_0")
                and r.get("sched") != "wsd0"
                and len(converged_members) >= 4
                and r["best"] > min_conv + 0.003
            ):
                continue
            b_slot = f"{r['label']}-best"
            f_slot = f"{r['label']}-final"
            if b_slot in self.store and math.isfinite(r["best"]):
                candidates.append((b_slot, r["best"]))
                best_by_run.append((b_slot, r["best"]))
            if (
                f_slot in self.store
                and r["steps"] != r["best_step"]
                and math.isfinite(r["final"])
                and r["final"] <= r["best"] + 0.015
            ):
                candidates.append((f_slot, r["final"]))
        if not candidates or min(c[1] for c in candidates) >= init_score:
            self.store.load("init")
            log(stage="fallback_init", dev=init_score)
            return init_score
        best = min(candidates, key=lambda c: c[1])
        self.store.load(best[0])
        score = best[1]
        best_r = min((r for r in results if math.isfinite(r["best"])), key=lambda r: r["best"])
        evaluate = lambda: self.evaluate(self.dev)[0]
        if self.remaining() < max(12.0, 0.55 * self.reserve()):
            if not self.adapter:
                strong = [s for s, v in sorted(best_by_run, key=lambda x: x[1]) if v <= best[1] * 1.015 + 0.004]
                if len(strong) >= 2:
                    self.store.mix([(s, 1.0 / len(strong)) for s in strong])
                    log(stage="soup_fast", members=strong, best_single=best)
            return score
        if self.adapter or len(candidates) == 1:
            label = best[0].rsplit("-", 1)[0]
            other = f"{label}-final" if best[0].endswith("-best") else f"{label}-best"
            if other in self.store and any(c[0] == other for c in candidates):
                alpha, score = interpolate(self.store, best[0], other, evaluate, best[1])
                log(stage="interpolate", alpha=alpha, dev=score)
        else:
            # Allow diverse high-LR low-bias trajectories (up to best + 0.034) to be tested by greedy_soup
            soup_cands = [c for c in candidates if c[1] <= best[1] + 0.034] or candidates
            export_guard = max(45.0, 2.5 * self.export_seconds + 25.0)
            devfit_guard = export_guard + max(55.0, 8.0 * self.eval_seconds)
            members, score = greedy_soup(
                self.store,
                soup_cands,
                evaluate,
                tolerance=1e-5,
                can_continue=lambda: self.remaining() > devfit_guard,
            )
            strong = [s for s, v in sorted(best_by_run, key=lambda x: x[1]) if v <= best[1] * 1.02 + 0.005]
            if len(strong) >= 3 and set(strong) != set(members) and self.remaining() > devfit_guard:
                self.store.mix([(s, 1.0 / len(strong)) for s in strong])
                uni_score = evaluate()
                if uni_score <= score + 2e-4:
                    members, score = strong, uni_score
                else:
                    self.store.mix([(s, 1.0 / len(members)) for s in members])
            weights = [1.0 / len(members)] * len(members)
            # Soft-admit remaining strong unselected cross-geometry members at gentle weight (0.09)
            # so complementary trajectories that miss uniform 1/K still contribute to variance reduction!
            selected_set = set(members)
            unselected = [
                (s, v) for s, v in sorted(soup_cands, key=lambda x: x[1])
                if s not in selected_set and v <= best[1] + 0.030
            ]
            for s_extra, _ in unselected:
                if self.remaining() <= devfit_guard + 25.0:
                    break
                alpha_add = 0.09
                trial_m = list(members) + [s_extra]
                trial_w = [w * (1.0 - alpha_add) for w in weights] + [alpha_add]
                self.store.mix(list(zip(trial_m, trial_w)))
                sc_add = evaluate()
                if sc_add < score - 4e-5:
                    members, weights, score = trial_m, trial_w, sc_add
                    selected_set.add(s_extra)
                else:
                    self.store.mix(list(zip(members, weights)))
            if len(members) >= 3 and self.remaining() > devfit_guard + 16.0:
                if max(weights) - min(weights) < 1e-4:
                    weights, score = weighted_soup(
                        self.store,
                        members,
                        evaluate,
                        score,
                        min_improve=1.5e-5,
                        can_continue=lambda: self.remaining() > devfit_guard + 10.0,
                    )
                # Bounded simplex coordinate polish (always runs when time permits, refining both uniform & non-uniform soups)
                lo_w = max(0.03, 0.35 / len(members))
                hi_w = min(0.45, 2.2 / len(members))
                for idx_w in range(len(members)):
                    if self.remaining() <= devfit_guard + 8.0:
                        break
                    for mult_w in (1.45, 0.68):
                        if self.remaining() <= devfit_guard + 8.0:
                            break
                        tw = list(weights)
                        tw[idx_w] = max(lo_w, min(hi_w, tw[idx_w] * mult_w))
                        tot_w = sum(tw)
                        tw = [w / tot_w for w in tw]
                        if max(abs(a - b) for a, b in zip(tw, weights)) < 1e-3:
                            continue
                        self.store.mix(list(zip(members, tw)))
                        sc_w = evaluate()
                        if sc_w < score - 2e-5:
                            weights, score = tw, sc_w
                            break
                self.store.mix(list(zip(members, weights)))
            log(stage="soup", members=members, weights=[round(w, 4) for w in weights], dev=score, best_single=best)
            # Publish the full souped checkpoint immediately before devfit/calibration so a valid soup
            # is always safely on disk even on tight wall-clock budgets!
            if self.remaining() > max(20.0, 1.3 * self.export_seconds + 10.0):
                self.publish(score, stage="soup", steps=self.steps_done, members=members)
        for slot in list(self.store.slots):
            if slot != "init":
                self.store.drop(slot)
        did_devfit = False
        if self.remaining() > max(55.0, 2.0 * self.export_seconds + 35.0):
            did_devfit = self.devfit(best_r.get("base_lr", 2e-5), batch)
        if self.remaining() > max(28.0, 1.5 * self.export_seconds + 18.0):
            if did_devfit and len(self.calib) >= 16:
                half = len(self.calib) // 2
                score = self.calibrate(score, fit_items=self.calib[:half], check_items=self.calib[half:])
            elif not did_devfit:
                score = self.calibrate(score)
        return score


def prepare(args, model, tokenizer, device):
    """Render and split rows via frozen v8.2 data pipeline, align dev, and enrich dev for large datasets."""
    from .legacy import Task

    task = Task(args, model, tokenizer, device)
    train_rows, dev, calib = task.prepare(data.rows(data.dataset_file(args.task_id, args.dataset)))
    if task.kind != "DpoTask":
        cap = eval_sequence_len(model)
        kept = [x for x in dev if len(x[0]) <= cap]
        if len(kept) >= max(8, len(dev) // 4):
            train_rows = train_rows + [x for x in dev if len(x[0]) > cap]
            dev = kept
        # Grow dev for large SFT sets to cut soup-selection noise (absorbed back by post-soup devfit).
        target_dev = DEV_LIMIT if len(train_rows) >= 16000 else (min(512, DEV_LIMIT) if len(train_rows) >= 8000 else min(384, DEV_LIMIT))
        if not task.kl and len(train_rows) >= 2000 and len(dev) < target_dev:
            need = min(target_dev - len(dev), int(0.03 * len(train_rows)))
            if need > 0:
                eligible = [i for i, x in enumerate(train_rows) if len(x[0]) <= cap]
                if len(eligible) >= need * 4:
                    stride = len(eligible) / float(need)
                    picked = {eligible[int((k + 0.5) * stride)] for k in range(need)}
                    extra = [train_rows[i] for i in sorted(picked)]
                    train_rows = [r for i, r in enumerate(train_rows) if i not in picked]
                    dev = dev + extra
    if task.kind == "DpoTask" or task.kl or foldable_scale_target(model) is None:
        train_rows, calib = train_rows + calib, []
    elif len(calib) > CALIB_LIMIT:
        train_rows, calib = train_rows + calib[CALIB_LIMIT:], calib[:CALIB_LIMIT]
    if len(dev) > DEV_LIMIT:
        train_rows, dev = train_rows + dev[DEV_LIMIT:], dev[:DEV_LIMIT]
    return train_rows, dev, calib, task.kl


def train(args, model, tokenizer, device, folder):
    train_rows, dev, calib, kl = prepare(args, model, tokenizer, device)
    engine = Engine(args, model, tokenizer, device, folder, train_rows, dev, calib, kl)
    return engine.train()
