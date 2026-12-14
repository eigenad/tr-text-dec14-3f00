"""Host-memory parameter snapshots and greedy checkpoint soups.

Snapshots hold the local shard of every trainable tensor on the host (FP32 for
the exact restart point, bf16 for soup candidates: the validator evaluates bf16
weights, so rounding a candidate to bf16 loses nothing it would have kept).
When host memory is short a snapshot spills to safetensors files instead.

Full fine-tunes from one initialisation stay in a single low-loss basin, so
uniform averages of their weights ("model soups") usually lower held-out loss
below the best member. Greedy soup adds candidates in order of their own dev
loss and keeps each only if the average improves. LoRA factors do not average
linearly (mean(B) mean(A) != mean(BA)), so adapter runs only interpolate within
one trajectory.
"""

import gc
import os
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from .model import local


def _read_int(path):
    try:
        raw = Path(path).read_text().strip()
        return None if raw == "max" else int(raw)
    except Exception:
        return None


def _cgroup_available_bytes():
    """Return available bytes under container cgroup v2 or v1 memory limit, or None if unbounded."""
    # cgroup v2
    limit = _read_int("/sys/fs/cgroup/memory.max")
    cur = _read_int("/sys/fs/cgroup/memory.current")
    if limit is not None and cur is not None and 0 < limit < (1 << 60):
        reclaim = 0
        try:
            for ln in Path("/sys/fs/cgroup/memory.stat").read_text().splitlines():
                k, _, v = ln.partition(" ")
                if k == "inactive_file":
                    reclaim = int(v)
                    break
        except Exception:
            pass
        return max(0, limit - max(0, cur - reclaim))
    # cgroup v1
    limit = _read_int("/sys/fs/cgroup/memory/memory.limit_in_bytes")
    cur = _read_int("/sys/fs/cgroup/memory/memory.usage_in_bytes")
    if limit is not None and cur is not None and 0 < limit < (1 << 60):
        reclaim = 0
        try:
            for ln in Path("/sys/fs/cgroup/memory/memory.stat").read_text().splitlines():
                k, _, v = ln.partition(" ")
                if k == "total_inactive_file":
                    reclaim = int(v)
                    break
        except Exception:
            pass
        return max(0, limit - max(0, cur - reclaim))
    return None


def _available_host_bytes():
    try:
        import psutil

        avail = int(psutil.virtual_memory().available)
    except Exception:
        avail = 0
    cg = _cgroup_available_bytes()
    if cg is not None:
        return min(avail, cg) if avail > 0 else cg
    return avail


class ParamStore:
    def __init__(self, params, folder, reserve_fraction=0.35):
        self.params = list(params)
        self.folder = folder
        self.reserve_fraction = reserve_fraction
        self.slots = {}

    def nbytes(self, dtype):
        size = torch.tensor([], dtype=dtype).element_size()
        return sum(local(p).numel() for p in self.params) * size

    def _fits(self, dtype):
        need = self.nbytes(dtype)
        avail = _available_host_bytes()
        if not (need < avail * (1 - self.reserve_fraction)):
            return False
        # For real checkpoints (>= 64 MiB), enforce >= 10 GiB absolute headroom
        # below effective host/cgroup memory so PyTorch/OS never hit SIGKILL OOM.
        if need >= 64 * 1024 * 1024 and avail - need < max(10 * 1024**3, 3 * need):
            return False
        return True

    @torch.no_grad()
    def save(self, slot, dtype=torch.float32):
        self.drop(slot)
        if self._fits(dtype):
            self.slots[slot] = [
                local(p).detach().to("cpu", dtype=dtype, copy=True) for p in self.params
            ]
            return
        path = self.folder / f"store-{slot}"
        path.mkdir(parents=True, exist_ok=True)
        for i, p in enumerate(self.params):
            save_file({"p": local(p).detach().to("cpu", dtype=dtype).contiguous()}, path / f"{i}.safetensors")
        self.slots[slot] = path

    def tensors(self, slot):
        value = self.slots[slot]
        if isinstance(value, list):
            yield from value
            return
        for i in range(len(self.params)):
            yield load_file(value / f"{i}.safetensors")["p"]

    @torch.no_grad()
    def load(self, slot):
        for p, value in zip(self.params, self.tensors(slot)):
            local(p).copy_(value)

    @torch.no_grad()
    def mix(self, weighted):
        """Load sum_k w_k * slot_k (weights need not be normalised)."""
        streams = [(self.tensors(slot), w) for slot, w in weighted if w]
        for p in self.params:
            total = None
            for stream, w in streams:
                # copy=True: an FP32 host snapshot must never be scaled in place.
                value = next(stream).to(local(p).device, dtype=torch.float32, copy=True)
                total = value.mul_(w) if total is None else total.add_(value, alpha=w)
            local(p).copy_(total)

    def drop(self, slot):
        value = self.slots.pop(slot, None)
        if value is None:
            return
        if isinstance(value, list):
            large = bool(value) and sum(t.nbytes for t in value) >= 64 * 1024 * 1024
            value.clear()
            if large:
                gc.collect()
            return
        for f in value.glob("*.safetensors"):
            os.unlink(f)
        try:
            os.rmdir(value)
        except OSError:
            pass

    def __contains__(self, slot):
        return slot in self.slots


def greedy_soup(store, candidates, evaluate, tolerance=0.0, can_continue=None):
    """candidates: list of (slot, dev_loss). Returns (members, loss)."""
    ranked = sorted((c for c in candidates if c[1] is not None), key=lambda c: c[1])
    if not ranked:
        return [], None
    members = [ranked[0][0]]
    best = ranked[0][1]
    for slot, _ in ranked[1:]:
        if can_continue is not None and not can_continue():
            break
        trial = members + [slot]
        store.mix([(s, 1.0 / len(trial)) for s in trial])
        score = evaluate()
        if score < best - tolerance:
            members, best = trial, score
    store.mix([(s, 1.0 / len(members)) for s in members])
    return members, best


def interpolate(store, first, second, evaluate, base_score, points=(0.25, 0.5, 0.75)):
    """Line search on (1 - a) * first + a * second; returns (alpha, loss)."""
    best = (0.0, base_score)
    for alpha in points:
        store.mix([(first, 1 - alpha), (second, alpha)])
        score = evaluate()
        if score < best[1]:
            best = (alpha, score)
    store.mix([(first, 1 - best[0]), (second, best[0])])
    return best


def weighted_soup(store, members, evaluate, base_score, min_improve=1e-4, can_continue=None):
    """Bounded coordinate search on simplex weights around uniform 1/K.

    Each member stays inside [0.35/K, 2.2/K] to prevent dev overfitting; keeps
    non-uniform weights only if dev improves by more than ``min_improve``.
    """
    k = len(members)
    if k < 3:
        return [1.0 / max(1, k)] * k, base_score
    weights = [1.0 / k] * k
    best = base_score
    lo, hi = 0.35 / k, min(0.60, 2.2 / k)
    for idx in range(k):
        if can_continue is not None and not can_continue():
            break
        for mult in (1.45, 0.65):
            if can_continue is not None and not can_continue():
                break
            trial = list(weights)
            trial[idx] = max(lo, min(hi, trial[idx] * mult))
            total = sum(trial)
            trial = [w / total for w in trial]
            if max(abs(a - b) for a, b in zip(trial, weights)) < 1e-3:
                continue
            store.mix(list(zip(members, trial)))
            score = evaluate()
            if score < best - 5e-5:
                weights, best = trial, score
                break
    if best < base_score - min_improve:
        store.mix(list(zip(members, weights)))
        return weights, best
    uniform = [1.0 / k] * k
    store.mix(list(zip(members, uniform)))
    return uniform, base_score
