"""Wire format, terminal rewards and paired question-level selection for Affine."""

import hashlib
import json
import math
import re
from collections import Counter, deque
from dataclasses import dataclass

import numpy as np

from .rewards import evaluate_groups

SAMPLES = 4
MAX_NEW = 32768


def affine_task(spec, rows=(), model_name=""):
    return bool(spec.get("field_rollouts") or spec.get("field_sft"))


def sample_seed(key, row, lane):
    return int(hashlib.sha256(f"{key}:{row}:{lane}".encode()).hexdigest()[:12], 16)


@dataclass(frozen=True)
class Question:
    prompt: str
    system: str
    extra: object
    rollouts: list
    references: list
    has_extra: bool = False
    raw_extra: str | None = None
    source_extra: object = None


def question(row, spec):
    def column(name, fallback):
        key = spec.get(name)
        return row[key if key in row else fallback]

    prompt = column("field_prompt", "prompt")
    if not isinstance(prompt, str):
        raise ValueError("expected a text prompt")
    extra = column("extra_column", "extra_data") if spec.get("extra_column") else None
    source_extra = extra
    raw = (
        extra
        if isinstance(extra, str) or extra is None
        else json.dumps(extra, sort_keys=True, ensure_ascii=False)
    )
    if isinstance(extra, str):
        try:
            extra = json.loads(extra)
        except json.JSONDecodeError:
            pass

    def traces(name):
        values = row.get(spec.get(name), [])
        if not isinstance(values, list):
            raise ValueError(f"{name} must name a list")
        return values

    return Question(
        prompt,
        spec.get("system_prompt"),
        extra,
        traces("field_rollouts"),
        traces("field_sft"),
        bool(spec.get("extra_column")),
        raw,
        source_extra,
    )


class LoopCounter:
    """Stream overlapping token windows and identify repeat-closing positions."""

    def __init__(self):
        self.tail = deque(maxlen=48)
        self.counts = Counter()

    def push(self, token):
        self.tail.append(int(token))
        if len(self.tail) < 48:
            return 0
        key = tuple(self.tail)
        self.counts[key] += 1
        return self.counts[key]


def loop_positions(tokens):
    counter = LoopCounter()
    repeats = []
    for i, token in enumerate(tokens):
        count = counter.push(token)
        if count > 1:
            repeats.append(i)
        if count == 10:
            return i, repeats
    return None, []


def detect_loop_48x10(tokens):
    return loop_positions(tokens)[0] is not None


def answer_suffix(text):
    return text.rsplit("</think>", 1)[-1]


def last_box(text):
    text = answer_suffix(text)
    marker = r"\boxed{"
    end = len(text)
    while (start := text.rfind(marker, 0, end)) >= 0:
        depth, i = 1, start + len(marker)
        while i < len(text):
            char = text[i]
            if char == "\\":
                i += 2
                continue
            depth += (char == "{") - (char == "}")
            if not depth:
                return text[start + len(marker) : i]
            i += 1
        end = start
    return None


def math_score(text, target):
    from math_verify import parse, verify

    body = last_box(text)
    if body is None or target is None:
        return 0.0
    try:
        gold = parse(r"\boxed{" + str(target) + "}")
        return float(bool(gold and verify(gold, parse(r"\boxed{" + body + "}"))))
    except Exception:
        return 0.0


def probe_rewards(questions, specs):
    panel = questions[:10]
    if not panel:
        raise ValueError("empty scoring panel")
    weights = [float(s["reward_weight"]) for s in specs or ()]
    if sum(weights) <= 0 or any(w < 0 or not math.isfinite(w) for w in weights):
        raise ValueError("absolute scoring requires valid task reward weights")
    first = panel[0]
    evaluate_groups(
        specs,
        [([q.prompt], q.source_extra, q.has_extra) for q in panel],
        strict=True,
        absolute="probe",
    )
    evaluate_groups(
        specs,
        [([first.prompt, ""], first.extra, first.has_extra)],
        strict=True,
        absolute=True,
    )
    failing = set()
    for spec in specs:
        if re.search(r"^def math_boxed_answer_reward\(", spec["reward_func"], re.M):
            packet = []
            for q in panel:
                gold = q.extra.get("answer") if isinstance(q.extra, dict) else None
                packet.append((["\\boxed{" + str(gold) + "}"], q.extra, q.has_extra))
            # Probe each math callback independently, including a zero-weight callback.
            scores = evaluate_groups(
                [dict(spec, reward_weight=1.0)], packet, strict=True, absolute="raw"
            )
            failing.update(i for i, row in enumerate(scores) if row[0] != 1.0)
    if len(failing) > len(panel) / 2:
        raise ValueError("math callback failed the gold-answer self-test")


def grade_panel(groups, specs):
    weights = [float(s["reward_weight"]) for s in specs or ()]
    total = sum(weights)
    if total <= 0 or any(w < 0 or not math.isfinite(w) for w in weights):
        raise ValueError("absolute scoring requires valid task reward weights")
    result = []
    for i in range(0, len(groups), 8):
        packet = []
        flags = []
        for q, outputs in groups[i : i + 8]:
            stopped = [detect_loop_48x10(ids) for ids, _ in outputs]
            flags.append(stopped)
            answers = [
                "" if kill else answer_suffix(text)
                for kill, (_, text) in zip(stopped, outputs)
            ]
            packet.append((answers, q.extra, q.has_extra))
        scores = evaluate_groups(specs, packet, strict=True, absolute=True)
        result.extend(
            [
                [
                    0.0 if killed else value
                    for killed, value in zip(row_flags, row, strict=True)
                ]
                for row_flags, row in zip(flags, scores, strict=True)
            ]
        )
    return result


def grade(q, outputs, specs):
    return grade_panel([(q, outputs)], specs)[0]


def bootstrap_lb99(candidate, incumbent, *, seed=20260808, resamples=10000):
    a, b = (np.asarray(x, dtype=np.float64) for x in (candidate, incumbent))
    if a.ndim != 1 or not len(a) or a.shape != b.shape or not np.isfinite([a, b]).all():
        raise ValueError("paired finite question means required")
    delta = a - b
    rng = np.random.default_rng(seed)
    size = max(1, 1000000 // len(a))
    draws = []
    for i in range(0, resamples, size):
        ix = rng.integers(len(a), size=(min(size, resamples - i), len(a)))
        draws.append(delta[ix].mean(axis=1))
    return float(np.quantile(np.concatenate(draws), 1.0 - 0.99))


def comparison(candidate, incumbent):
    a, b = (1.0 - np.asarray(v, dtype=np.float64) for v in (candidate, incumbent))
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("aligned question means required")
    both = np.isfinite(a) & np.isfinite(b)
    if not both.any():
        return 0.0, 0.0, False
    gap = b[both] - a[both]
    mean = float(gap.mean())
    lower = bootstrap_lb99(gap, np.zeros_like(gap))
    return mean, lower, mean >= 0.01 * (1 - 1e-9) and lower > 0


def panel_fingerprint(questions, tok, spec):
    template = getattr(tok, "chat_template", None)
    if template and not isinstance(template, str):
        template = json.dumps(template, sort_keys=True, ensure_ascii=False)
    digest = lambda value: hashlib.sha256(value.encode()).hexdigest()
    settings = dict(
        samples_per_prompt=4,
        temperature=1.0,
        top_p=0.95,
        top_k=20,
        max_new_tokens=32768,
        enable_thinking=True,
        skip_special_tokens=False,
        seed_rule="int(sha256(f'{seed_key}:{row_index}:{sample_index}').hexdigest()[:12], 16)",
        loop_stop={"ngram_tokens": 48, "repeats": 10},
    )
    parts = []
    for fn in spec.get("reward_functions") or ():
        parts.extend(
            [
                "reward_function=" + digest(fn["reward_func"]),
                "weight=" + repr(float(fn["reward_weight"])),
            ]
        )
    parts.extend(
        [
            "generation=" + json.dumps(settings, sort_keys=True, separators=(",", ":")),
            "system_prompt=" + (spec.get("system_prompt") or ""),
            "chat_template=" + (digest(template) if template else "none"),
        ]
    )
    for q in questions:
        parts.extend([q.prompt, q.raw_extra or ""])
    return hashlib.sha256(b"".join(p.encode() + bytes(1) for p in parts)).hexdigest()[
        :32
    ]
