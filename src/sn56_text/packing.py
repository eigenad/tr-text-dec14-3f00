"""Exact micro-batch layouts for equal-per-example causal LM losses.

The validator scores every held-out example on its own (batch size 1) and
averages the token-mean cross-entropy of each example. Two layouts reproduce
those per-example quantities exactly while filling the accelerator:

* ``padded``: rows are whole examples, right-padded to the longest row. Under a
  causal model every pad token sits downstream of every scored position, so no
  mask is needed and SDPA keeps its fused causal kernel. Exact for any causal
  architecture, recurrent and linear-attention mixers included.
* ``packed``: examples are first-fit-decreasing packed into bins. Position ids
  restart at zero for every example; attention is block-diagonal causal, either
  inferred by transformers from the position resets (FlashAttention varlen,
  SDPA, eager and flex all honour it) or supplied as an explicit 4D mask. Only
  valid for pure softmax-attention stacks: a recurrent state would carry across
  example boundaries.

Each scored position ``t`` of an example predicts its label ``t + 1``; the
per-token weight is ``example_weight / n_scored(example)``, so the weighted sum
over a step equals the mean over examples of their token-mean NLL.
"""

from dataclasses import dataclass, field

import torch

IGNORE = -100


def scored_count(labels):
    return sum(1 for y in labels[1:] if y != IGNORE)


def ffd_bins(lengths, capacity):
    """First-fit decreasing: list of bins, each a list of indices into ``lengths``."""
    order = sorted(range(len(lengths)), key=lambda i: (-lengths[i], i))
    bins, room = [], []
    for i in order:
        size = lengths[i]
        if size > capacity:
            raise ValueError(f"item of length {size} exceeds bin capacity {capacity}")
        for b, free in enumerate(room):
            if size <= free:
                bins[b].append(i)
                room[b] -= size
                break
        else:
            bins.append([i])
            room.append(capacity - size)
    return bins


@dataclass
class MicroBatch:
    input_ids: torch.Tensor
    select: torch.Tensor  # bool (rows, width): positions whose next-token logits are scored
    targets: torch.Tensor  # (n_scored,) next-token ids, row-major order of ``select``
    weights: torch.Tensor  # (n_scored,) float64 per-token weights
    owner: torch.Tensor  # (n_scored,) local example index of each scored token
    position_ids: torch.Tensor | None = None
    attention_mask: torch.Tensor | None = None
    examples: list = field(default_factory=list)  # local indices covered, in owner order
    layout: str = "padded"
    pairs: list = field(default_factory=list)  # preference: (key, local pair index) per pair
    dummy: bool = False  # zero-weight filler that only keeps FSDP collectives aligned

    @property
    def tokens(self):
        return int(self.input_ids.numel())

    def to(self, device):
        moved = {
            name: getattr(self, name).to(device, non_blocking=True)
            for name in ("input_ids", "select", "targets", "weights", "owner")
        }
        for name in ("position_ids", "attention_mask"):
            value = getattr(self, name)
            moved[name] = None if value is None else value.to(device, non_blocking=True)
        return MicroBatch(**moved, examples=self.examples, layout=self.layout, pairs=self.pairs, dummy=self.dummy)

    def model_inputs(self):
        kwargs = {"input_ids": self.input_ids, "use_cache": False}
        if self.position_ids is not None:
            kwargs["position_ids"] = self.position_ids
        if self.attention_mask is not None:
            kwargs["attention_mask"] = self.attention_mask
        return kwargs


def _scored_tensors(labels, weight):
    """Return (positions, targets, token_weights) for all scored positions of one example."""
    if len(labels) < 2:
        return None
    shifted = torch.as_tensor(labels[1:], dtype=torch.long)
    mask = shifted != IGNORE
    count = int(mask.sum().item())
    if count == 0:
        return None
    pos = mask.nonzero(as_tuple=False).flatten()
    tgt = shifted[pos]
    w = torch.full((count,), float(weight) / float(count), dtype=torch.float64)
    return pos, tgt, w


def padded_batch(examples, indices, weights, pad_id=0):
    """Right-padded rows, one example per row, longest first."""
    order = sorted(indices, key=lambda i: (-len(examples[i][0]), i))
    width = len(examples[order[0]][0])
    ids = torch.full((len(order), width), pad_id, dtype=torch.long)
    select = torch.zeros((len(order), width), dtype=torch.bool)
    tgt_parts, own_parts, w_parts = [], [], []
    for row, i in enumerate(order):
        tokens, labels = examples[i]
        ids[row, : len(tokens)] = torch.as_tensor(tokens, dtype=torch.long)
        scored = _scored_tensors(labels, weights[i])
        if scored is not None:
            pos, tgt, w = scored
            select[row, pos] = True
            tgt_parts.append(tgt)
            own_parts.append(torch.full((len(tgt),), i, dtype=torch.long))
            w_parts.append(w)
    return _finish_tensors(ids, select, tgt_parts, own_parts, w_parts, order, "padded")


def packed_batch(examples, bins, weights, pad_id=0, explicit_mask=False, additive_dtype=None):
    """One row per bin; position ids restart at each example boundary.

    ``explicit_mask`` attaches a 4D block-diagonal causal mask instead of letting
    transformers infer it from the position resets. SDPA and flex accept the
    boolean form; eager attention adds the mask to its scores, so pass
    ``additive_dtype`` (0 where visible, the dtype minimum elsewhere) for it.
    """
    width = max(sum(len(examples[i][0]) for i in b) for b in bins)
    ids = torch.full((len(bins), width), pad_id, dtype=torch.long)
    pos = torch.zeros((len(bins), width), dtype=torch.long)
    seg = torch.full((len(bins), width), -1, dtype=torch.long)
    select = torch.zeros((len(bins), width), dtype=torch.bool)
    tgt_parts, own_parts, w_parts, covered = [], [], [], []
    for row, members in enumerate(bins):
        at = 0
        for k, i in enumerate(members):
            tokens, labels = examples[i]
            n = len(tokens)
            ids[row, at : at + n] = torch.as_tensor(tokens, dtype=torch.long)
            pos[row, at : at + n] = torch.arange(n)
            seg[row, at : at + n] = k
            scored = _scored_tensors(labels, weights[i])
            if scored is not None:
                spos, tgt, w = scored
                select[row, spos + at] = True
                tgt_parts.append(tgt)
                own_parts.append(torch.full((len(tgt),), i, dtype=torch.long))
                w_parts.append(w)
            covered.append(i)
            at += n
        if at < width:
            # Trailing pad is its own segment starting at position 0: it is never
            # attended to by real tokens (causal) and never scored.
            pos[row, at:] = torch.arange(width - at)
            seg[row, at:] = len(members)
    mask = block_causal_mask(seg) if explicit_mask else None
    if mask is not None and additive_dtype is not None:
        mask = torch.zeros(mask.shape, dtype=additive_dtype).masked_fill(~mask, torch.finfo(additive_dtype).min)
    batch = _finish_tensors(ids, select, tgt_parts, own_parts, w_parts, covered, "packed")
    batch.position_ids = pos
    batch.attention_mask = mask
    return batch


def block_causal_mask(segments):
    """Boolean (rows, 1, width, width) mask: causal within a segment, nothing across."""
    width = segments.shape[-1]
    causal = torch.ones((width, width), dtype=torch.bool).tril()
    same = segments[:, :, None] == segments[:, None, :]
    return (same & causal)[:, None]


def _finish_tensors(ids, select, tgt_parts, own_parts, w_parts, covered, layout):
    return MicroBatch(
        input_ids=ids,
        select=select,
        targets=torch.cat(tgt_parts) if tgt_parts else torch.empty(0, dtype=torch.long),
        weights=torch.cat(w_parts) if w_parts else torch.empty(0, dtype=torch.float64),
        owner=torch.cat(own_parts) if own_parts else torch.empty(0, dtype=torch.long),
        examples=list(covered),
        layout=layout,
    )


@dataclass(frozen=True)
class CostModel:
    """Relative cost of a layout: tokens through the dense stack plus attention pairs.

    ``pair_cost`` is the attention cost of one (query, key) pair relative to one
    token through the projections: 4 * n_layers * attn_width / (2 * dense_params).
    A dense boolean mask forces the memory-efficient kernel over every pair of a
    packed row (``masked_penalty``); the padded layout keeps the causal fused
    kernel, which visits about half the square.
    """

    pair_cost: float
    masked_penalty: float = 2.0

    def padded(self, widths):
        return sum(w + self.pair_cost * w * w / 2 for w in widths)

    def packed(self, width, rows):
        return rows * (width + self.pair_cost * self.masked_penalty * width * width)


def plan_micro_batches(lengths, token_budget, cost, allow_packing, force_layout=None):
    """Split one optimizer step's examples into micro-batches under ``token_budget``.

    Returns (layout, groups): for ``padded`` each group is a list of example
    indices; for ``packed`` each group is a list of bins. The cheaper exact
    layout under ``cost`` wins unless ``force_layout`` selects one explicitly.
    """
    order = sorted(range(len(lengths)), key=lambda i: (-lengths[i], i))
    padded_groups, group, widest = [], [], 0
    for i in order:
        width = max(widest, lengths[i])
        if group and width * (len(group) + 1) > token_budget:
            padded_groups.append(group)
            group, width = [], lengths[i]
        group.append(i)
        widest = width
    if group:
        padded_groups.append(group)
    if force_layout == "padded":
        return "padded", padded_groups
    padded_cost = sum(
        cost.padded([max(lengths[i] for i in g)] * len(g)) for g in padded_groups
    )
    best = ("padded", padded_groups, padded_cost)
    if allow_packing and len(lengths) > 1:
        longest = lengths[order[0]]
        # Prefer compact bin widths (<= 1024/2048 when possible) so SDPA block masks stay small.
        candidates = []
        for cap in (longest, min(token_budget, 1024), min(token_budget, 2048), longest * 2, min(token_budget, 4096), longest * 4):
            if longest <= cap <= token_budget and cap not in candidates:
                candidates.append(cap)
        packed_best = None
        for capacity in candidates:
            bins = ffd_bins(lengths, capacity)
            rows = max(1, token_budget // capacity)
            groups = [bins[k : k + rows] for k in range(0, len(bins), rows)]
            total = sum(
                cost.packed(max(sum(lengths[i] for i in b) for b in g), len(g))
                for g in groups
            )
            if packed_best is None or total < packed_best[2]:
                packed_best = ("packed", groups, total)
        if packed_best is not None:
            if force_layout == "packed" or packed_best[2] < best[2] * 0.97:
                best = packed_best
    return best[0], best[1]
