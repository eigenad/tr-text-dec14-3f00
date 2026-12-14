"""Paired clean/damaged-start CPU proxy using the actual v7 and v8 trainers."""

import hashlib
import json
import os
import statistics
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from transformers import AutoModelForCausalLM

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT.parent / "text_v4_audit"))
import miniature as fixture

m = fixture
m.ARM.update(v7=ROOT.parent / "text_v7", v8=ROOT)
SEEDS = (307, 311, 313, 317, 331, 337, 347, 349)
KINDS = {"instruct": "InstructTextTask", "chat": "ChatTask", "dpo": "DpoTask"}
SCALES = (0.05, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)


def rows(seed):
    result = []
    for i in range(64):
        yes = (i + seed) % 2
        prompt = f"ask id{i} " + ("blue " if yes else "red ")
        chosen, rejected = ("yes", "no") if yes else ("no", "yes")
        result.append(
            {
                "instruct": dict(instruction=prompt, output=chosen),
                "chat": dict(
                    conversations=[
                        dict(role="user", content=prompt),
                        dict(role="assistant", content=chosen),
                    ]
                ),
                "dpo": dict(prompt=prompt, chosen=chosen, rejected=rejected),
            }
        )
    return result


def encode(impl, data, task, case, row):
    if case == "dpo":
        return data.preference(row, {}, task.tok, task.limit)
    return (data.chat if case == "chat" else data.instruct)(row, {}, task.tok)


def initial_loss(base, tok, case, seed):
    impl = m.module("v7", "worker")
    data = m.module("v7", "data")
    args = SimpleNamespace(task_type=KINDS[case], dataset_type={})
    model = AutoModelForCausalLM.from_pretrained(base).eval()
    task = impl.Task(args, model, tok, torch.device("cpu"))
    examples = [encode(impl, data, task, case, row[case]) for row in rows(seed)[:8]]
    with torch.no_grad():
        return statistics.mean(float(task.supervised(x, False)) for x in examples)


def damage(source, destination, scale, seed):
    destination.mkdir(parents=True, exist_ok=True)
    model = AutoModelForCausalLM.from_pretrained(source)
    generator = torch.Generator().manual_seed(seed + 9001)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            old_norm = parameter.norm()
            noise = torch.randn(parameter.shape, generator=generator)
            parameter.add_(noise, alpha=scale * parameter.std().clamp_min(1e-8))
            if parameter.ndim == 2:
                parameter.mul_(old_norm / parameter.norm().clamp_min(1e-12))
    model.save_pretrained(destination)


def calibrated_base(clean, damaged, tok, seed):
    clean_loss = initial_loss(clean, tok, "instruct", seed)
    target = max(1.6 * clean_loss, clean_loss + 0.3)
    measured = {}

    def measure(scale):
        if scale not in measured:
            damage(clean, damaged, scale, seed)
            measured[scale] = initial_loss(damaged, tok, "instruct", seed)
        return measured[scale]

    for scale in SCALES:
        measure(scale)
    ordered = sorted(measured)
    bracket = next(
        (
            (low, high)
            for low, high in zip(ordered, ordered[1:])
            if (measured[low] - target) * (measured[high] - target) <= 0
        ),
        None,
    )
    if bracket:
        low, high = bracket
        for _ in range(6):
            middle = (low + high) / 2
            loss = measure(middle)
            if (measured[low] - target) * (loss - target) <= 0:
                high = middle
            else:
                low = middle
    distance, scale, loss = min(
        (abs(loss - target), scale, loss) for scale, loss in measured.items()
    )
    tolerance = 0.15 * (target - clean_loss)
    assert distance <= tolerance, (seed, clean_loss, target, scale, loss, tolerance)
    damage(clean, damaged, scale, seed)
    assert abs(initial_loss(damaged, tok, "instruct", seed) - loss) < 1e-6
    return dict(
        clean_initial_loss=clean_loss,
        damaged_initial_loss=loss,
        target_initial_loss=target,
        initial_ratio=loss / clean_loss,
        initial_delta=loss - clean_loss,
        noise_scale=scale,
        target_distance=distance,
        target_tolerance=tolerance,
    )


def train_and_score(arm, case, seed, base, tok, folder):
    impl = m.module(arm, "worker")
    data = m.module(arm, "data")
    source = rows(seed)
    path = folder / "train.json"
    path.write_text(json.dumps([row[case] for row in source[:40]]))
    args = SimpleNamespace(
        task_id="mini",
        model=str(base),
        task_type=KINDS[case],
        expected_repo_name="out",
        dataset=str(path),
        dataset_type={},
        hours_to_complete=1,
    )
    os.environ.update(SN56_OUTPUT_ROOT=str(folder), SN56_MAX_STEPS="20", USE_KL="0")
    torch.manual_seed(seed)
    model = m.module(arm, "model").load_model(base, args.task_type, 0, m.DEVICE)
    task = impl.Task(args, model, tok, m.DEVICE)
    splits = task.prepare([row[case] for row in source[:40]])
    test = [encode(impl, data, task, case, row[case]) for row in source[40:]]
    keys = [{json.dumps(x) for x in group} for group in [*splits, test]]
    assert all(not (a & b) for i, a in enumerate(keys) for b in keys[i + 1 :])
    assert sum(map(len, keys)) == 64
    if case == "dpo":
        task.cache_preferences(test)
    impl.train(args, model, tok, m.DEVICE, folder)
    out = folder / "mini/out"
    task.model = AutoModelForCausalLM.from_pretrained(out).eval()
    with torch.no_grad():
        losses = [float(task.supervised(row, False)) for row in test]
    info = json.loads((out / "training_result.json").read_text())
    return dict(
        losses=losses,
        loss=statistics.mean(losses),
        steps=info["steps"],
        lr_scale=info.get("lr_scale", 1.0),
        weights_sha256=hashlib.sha256(
            next(out.glob("*.safetensors")).read_bytes()
        ).hexdigest(),
    )


def summarize(records):
    output = {}
    for condition in sorted({r["condition"] for r in records}):
        subset = [r for r in records if r["condition"] == condition]
        deltas = np.array([r["v7"]["loss"] - r["v8"]["loss"] for r in subset])
        rng = np.random.default_rng(20261207)
        boots = rng.choice(deltas, size=(10000, len(deltas)), replace=True).mean(1)
        per_example = []
        for r in subset:
            per_example.extend(np.array(r["v7"]["losses"]) - np.array(r["v8"]["losses"]))
        output[condition] = {
            "seeds": [r["seed"] for r in subset],
            "v7_mean_loss": statistics.mean(r["v7"]["loss"] for r in subset),
            "v8_mean_loss": statistics.mean(r["v8"]["loss"] for r in subset),
            "paired_v7_minus_v8": float(deltas.mean()),
            "paired_seed_se": float(deltas.std(ddof=1) / np.sqrt(len(deltas))),
            "paired_seed_99pct_lcb": float(np.quantile(boots, 0.01)),
            "paired_example_v7_minus_v8": float(np.mean(per_example)),
            "v8_seed_wins": int((deltas > 0).sum()),
            "n_seeds": len(deltas),
            "v7_mean_steps": statistics.mean(r["v7"]["steps"] for r in subset),
            "v8_mean_steps": statistics.mean(r["v8"]["steps"] for r in subset),
            "v8_mean_export_lr_scale": statistics.mean(
                r["v8"]["lr_scale"] for r in subset
            ),
        }
    return output


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    records = []
    for seed in SEEDS:
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            random, pretrain = work / "random", work / "pretrain"
            pretrain.mkdir()
            tok = m.tiny(random, seed)
            with (pretrain / "setup.log").open("w") as log, redirect_stdout(log):
                m.supervised("v7", "instruct", seed, random, tok, pretrain)
            clean, damaged = pretrain / "mini/out", work / "damaged"
            calibration = calibrated_base(clean, damaged, tok, seed)
            for condition, case, base in [
                ("damaged-instruct", "instruct", damaged),
                ("damaged-dpo", "dpo", damaged),
                ("damaged-chat", "chat", damaged),
                ("clean-instruct", "instruct", clean),
            ]:
                arms = {}
                for arm in ("v7", "v8"):
                    folder = work / f"{condition}-{arm}"
                    folder.mkdir()
                    with (folder / "training.log").open("w") as log, redirect_stdout(log):
                        arms[arm] = train_and_score(
                            arm, case, seed, base, tok, folder
                        )
                record = dict(seed=seed, condition=condition, **calibration, **arms)
                records.append(record)
                print(json.dumps(record), flush=True)
    report = dict(
        protocol=dict(
            train_rows=40,
            test_rows=24,
            pretrain_steps=20,
            recovery_steps=20,
            target="max(1.6 * pretrained_loss, pretrained_loss + 0.3 nats), within 15% of the increase",
            paired_examples_per_condition=len(SEEDS) * 24,
            bootstrap_resamples=10000,
        ),
        summary=summarize(records),
        records=records,
    )
    destination = HERE.parents[1] / "text_v8_audit/receipts/cpu_proxy.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
