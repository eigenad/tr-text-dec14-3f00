"""Closed-form accelerator memory plan for supervised and preference training.

Full fine-tuning keeps FP32 master weights, FP32 gradients and both AdamW
moments: 16 bytes per parameter, sharded by FSDP across ``gpus``. Bf16 compute
copies of the weights are transient: one block at a time under activation
checkpointing (plus FSDP's prefetched all-gather), the whole model when every
activation is kept. A LoRA plan holds the frozen base in bf16 (2 bytes per
parameter, sharded) and FP32 adapter state.

Activations per token are linear in sequence length because SDPA/FlashAttention
never materialise the score matrix. With checkpointing each block keeps only
its FP32 residual input, and one block is live during recomputation. The
supervised positions' bf16 logits are kept for the head's backward; their FP32
cross-entropy is recomputed chunk by chunk.
"""

import math
from dataclasses import dataclass

GiB = 1024**3
FULL_BYTES_PER_PARAM = 16
LORA_BASE_BYTES_PER_PARAM = 2
CONTEXT_RESERVE = 3.0 * GiB  # CUDA context, NCCL buffers, allocator fragmentation
USABLE_FRACTION = 0.92
MIN_FULL_TOKENS = 4096
# Multi-GPU runs have no single-process legacy fallback, so sharded full
# fine-tuning must leave real headroom: static state within this share of the
# usable memory and a micro-batch of at least MULTI_GPU_MIN_TOKENS.
MULTI_GPU_STATIC_SHARE = 0.75
MULTI_GPU_MIN_TOKENS = 8192


@dataclass(frozen=True)
class Shape:
    params: int
    layers: int
    width: int
    ffn: int
    vocab: int
    kv_width: int | None = None

    @classmethod
    def from_config(cls, config, params):
        text = config.get_text_config() if hasattr(config, "get_text_config") else config
        width = int(getattr(text, "hidden_size", 0) or getattr(text, "n_embd", 0) or 1)
        layers = int(getattr(text, "num_hidden_layers", 0) or getattr(text, "n_layer", 0) or 1)
        ffn = int(
            getattr(text, "intermediate_size", 0)
            or getattr(text, "n_inner", 0)
            or 4 * width
        )
        heads = int(getattr(text, "num_attention_heads", 0) or 1)
        kv = int(getattr(text, "num_key_value_heads", 0) or heads)
        head_dim = int(getattr(text, "head_dim", 0) or width // max(1, heads))
        return cls(
            params=int(params),
            layers=layers,
            width=width,
            ffn=ffn,
            vocab=int(getattr(text, "vocab_size", 0) or 32000),
            kv_width=kv * head_dim,
        )

    @property
    def block_params(self):
        return max(1, (self.params - 2 * self.vocab * self.width) // max(1, self.layers))

    def activation_bytes_per_token(self, checkpointed):
        """Bytes of autograd state per token (bf16 compute, FP32 residual stream)."""
        kv = self.kv_width or self.width
        block = 28 * self.width + 4 * kv + 8 * self.ffn
        if checkpointed:
            return self.layers * 4 * self.width + block
        return self.layers * block


@dataclass(frozen=True)
class Plan:
    mode: str  # "full" or "lora"
    checkpointing: bool
    static_bytes: float
    token_budget: int
    reason: str


def static_bytes(shape, gpus, mode, checkpointed, trainable=0):
    gpus = max(1, gpus)
    if mode == "full":
        sharded = shape.params * FULL_BYTES_PER_PARAM / gpus
        if gpus > 1:
            # Two all-gathered bf16 blocks (current + prefetch) plus unsharded grads,
            # and the root unit's embedding and head held unsharded with their grads.
            working = 2 * 2 * shape.block_params * 2 + 2 * shape.vocab * shape.width * 2 * 2
        elif checkpointed:
            working = 2 * 2 * shape.block_params
        else:
            working = 2 * shape.params
        return sharded + working
    base = shape.params * LORA_BASE_BYTES_PER_PARAM / gpus
    working = 2 * 2 * shape.block_params if gpus > 1 else 0
    return base + working + trainable * FULL_BYTES_PER_PARAM


def head_bytes_per_token(shape, scored_fraction=1.0):
    # bf16 logits kept for backward + one FP32 chunk of 4096 rows recomputed at a time.
    return scored_fraction * shape.vocab * 2


def token_capacity(shape, gpus, vram, mode, checkpointed, trainable=0):
    usable = vram * USABLE_FRACTION - CONTEXT_RESERVE
    free = usable - static_bytes(shape, gpus, mode, checkpointed, trainable)
    free -= 4096 * shape.vocab * 4  # live FP32 cross-entropy chunk
    per_token = shape.activation_bytes_per_token(checkpointed) + head_bytes_per_token(shape)
    return int(max(0, free) // per_token)


def lora_trainable(shape, rank):
    kv = shape.kv_width or shape.width
    per_layer = rank * (
        (shape.width + shape.width)  # q
        + 2 * (shape.width + kv)  # k, v
        + (shape.width + shape.width)  # o
        + 3 * (shape.width + shape.ffn)  # gate, up, down
    )
    return shape.layers * per_layer


def lora_rank(params):
    return 64 if params >= 30e9 else 128


def plan(shape, gpus, vram, *, force_adapter=False, max_tokens=16384):
    """Choose full fine-tuning whenever it fits with a useful micro-batch."""
    if not force_adapter:
        usable = vram * USABLE_FRACTION - CONTEXT_RESERVE
        for checkpointed in (False, True):
            capacity = token_capacity(shape, gpus, vram, "full", checkpointed)
            needed = 8192 if not checkpointed else MIN_FULL_TOKENS
            if gpus > 1:
                needed = max(needed, MULTI_GPU_MIN_TOKENS)
                if static_bytes(shape, gpus, "full", checkpointed) > MULTI_GPU_STATIC_SHARE * usable:
                    continue
            if capacity >= needed:
                return Plan(
                    "full",
                    checkpointed,
                    static_bytes(shape, gpus, "full", checkpointed),
                    int(min(max_tokens, capacity)),
                    f"full fits {capacity} tokens/micro-batch",
                )
    rank = lora_rank(shape.params)
    trainable = lora_trainable(shape, rank)
    capacity = token_capacity(shape, gpus, vram, "lora", True, trainable)
    return Plan(
        "lora",
        True,
        static_bytes(shape, gpus, "lora", True, trainable),
        int(max(512, min(max_tokens, capacity))),
        "adapter forced" if force_adapter else f"full FT needs more than {vram * USABLE_FRACTION / GiB:.0f} GiB/GPU",
    )


def describe(shape, gpus, vram):
    p = plan(shape, gpus, vram)
    return {
        "params_b": round(shape.params / 1e9, 3),
        "gpus": gpus,
        "mode": p.mode,
        "checkpointing": p.checkpointing,
        "static_gib": round(p.static_bytes / GiB, 2),
        "token_budget": p.token_budget,
        "reason": p.reason,
    }


def ceil_to(value, multiple):
    return int(math.ceil(value / multiple) * multiple)
