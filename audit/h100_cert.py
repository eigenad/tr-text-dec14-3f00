"""Dry-run six routes or run the staged certification sequentially on one H100."""

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace as NS

from sn56_text.affine_contract import affine_task, comparison, question

HERE = Path(__file__).resolve().parent
KING = HERE.parents[1]
MODEL = "gradients-io-tournaments/affine-challenge-starting-point"
SPEC = dict(
    field_prompt="prompt",
    field_rollouts="rollouts",
    field_sft="sft",
    extra_column="extra_data",
    system_prompt="Show your reasoning.",
)
ROOT = Path("/fixtures/affine")
OUT = Path("/results")


def command(spec):
    return [
        sys.executable, "-m", "sn56_text",
        "--task-id", "affine", "--task-type", "GrpoTask",
        "--model", str(ROOT / "base"), "--dataset", str(ROOT / "train.json"),
        "--expected-repo-name", "candidate", "--file-format", "json",
        "--dataset-type", json.dumps(spec), "--hours-to-complete", "2.5",
    ]


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def plan():
    from sn56_text.data import arguments

    folder = KING / "text_v4_audit/duel"
    sys.path.insert(0, str(folder))
    spec = importlib.util.spec_from_file_location("legacy_gate", folder / "paired.py")
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    cases = legacy.plan()
    for name, item in cases.items():
        tier = item["tier"]
        manifest = json.loads((folder / f"{tier}.json").read_text())[name]
        parsed = arguments(
            legacy.training_command(name, item, Path("/fixtures") / tier, manifest)[3:]
        )
        assert parsed.task_type == item["kind"] and not affine_task(parsed.dataset_type)
    args = arguments(command(SPEC)[3:])
    assert args.task_type == "GrpoTask" and affine_task(args.dataset_type)
    assert args.hours_to_complete == 2.5
    assert comparison([0.25] * 500, [0.0] * 500)[2]
    assert not comparison([0.0] * 500, [0.0] * 500)[2]
    assert len(cases) == 5
    print(json.dumps(dict(
        status="PASS", mode="dry-run", gpu_jobs_started=0,
        legacy_routes=list(cases), legacy_image_timeout_s=14400,
        affine=dict(
            model=MODEL, gpus=1, sku="H100", trainer_timeout_s=9000,
            image_timeout_s=23400, prompts=500, samples_per_prompt=4,
            rollout_limit=32768, margin=0.01, confidence=0.99,
            evaluation="boss then candidate, sequential on the same GPU",
        ),
    ), indent=2))


def manifest():
    info = json.loads((ROOT / "manifest.json").read_text())
    assert info["model_id"] == MODEL and affine_task(info["dataset_type"])
    names = {"train.json", "test.json"}
    for tree in ("base", "boss"):
        files = {p.relative_to(ROOT).as_posix() for p in (ROOT / tree).rglob("*") if p.is_file()}
        assert files, tree
        names |= files
    assert set(info["sha256"]) == names
    for name in sorted(names):
        path = ROOT / name
        assert path.resolve().is_relative_to(ROOT) and sha(path) == info["sha256"][name], name
    key = info["dataset_type"].get("field_prompt") or "prompt"
    get = lambda name: [x[key] for x in json.loads((ROOT / name).read_text())]
    train, test = get("train.json"), get("test.json")
    assert len(test) == len(set(test)) == 500 and set(train).isdisjoint(test)
    return info


def score(version, spec):
    import torch
    from peft import PeftModel
    from sn56_text.affine_offline import prompt_tokens
    from sn56_text.affine_train import draw
    from transformers import AutoModelForCausalLM, AutoTokenizer

    folder = ROOT / "boss" if version == "boss" else OUT / "weights/affine/candidate"
    adapter = (folder / "adapter_config.json").exists()
    model = AutoModelForCausalLM.from_pretrained(
        ROOT / "base" if adapter else folder,
        dtype=torch.bfloat16, local_files_only=True,
    ).cuda()
    if adapter:
        model = PeftModel.from_pretrained(model, folder)
    tok = AutoTokenizer.from_pretrained(ROOT / "base", local_files_only=True)
    task = NS(args=NS(dataset_type=spec, task_id="affine"), model=model, tok=tok, device=torch.device("cuda:0"))
    rows = json.loads((ROOT / "test.json").read_text())
    values = []
    deadline = time.monotonic() + 14400
    for i, row in enumerate(rows):
        q = question(row, spec)
        _, rewards = draw(task, prompt_tokens(tok, q), q, i, deadline)
        values.append(rewards)
    (OUT / f"affine-{version}.json").write_text(json.dumps(values))
    del model
    torch.cuda.empty_cache()


def duel():
    import torch
    from sn56_text.checkpoints import validate

    assert torch.cuda.device_count() == 1 and "H100" in torch.cuda.get_device_name(0)
    spec = manifest()["dataset_type"]
    subprocess.run(command(spec), check=True, timeout=9000)
    target = OUT / "weights/affine/candidate"
    info = json.loads((target / "training_result.json").read_text())
    assert validate(target, info["run"]) and info["steps"] > 0
    for arm in ("boss", "candidate"):
        score(arm, spec)

    def means(arm):
        rows = json.loads((OUT / f"affine-{arm}.json").read_text())
        assert len(rows) == 500 and all(len(v) == 4 for v in rows)
        return [sum(v) / 4 for v in rows]

    gap, lb, passed = comparison(means("candidate"), means("boss"))
    (OUT / "affine-verdict.json").write_text(json.dumps(dict(gain=gap, lb99=lb, passed=passed)))
    return 0 if passed else 3


if __name__ == "__main__":
    if sys.argv[1:] == ["plan"]:
        plan()
    elif sys.argv[1:] == ["affine"]:
        sys.exit(duel())
    else:
        sys.exit(2)
