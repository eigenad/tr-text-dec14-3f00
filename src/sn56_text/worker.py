"""Training worker.

GrpoTask (Affine R3 and generic GRPO) runs exactly the live-H100-certified
v8.2 path. InstructTextTask, ChatTask and DpoTask run the v9 engine
(``sft``). If the v9 engine raises before it has published a valid
checkpoint on a single-process job, the certified v8.2 engine retrains from a
fresh load inside the same deadline.
"""

import gc
import json
import os
import tempfile
import traceback
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist
from transformers import AutoTokenizer

from . import data, reinforcement, sft
from .checkpoints import validate
from .legacy import (  # noqa: F401  (v8.2 API kept importable for audits and tests)
    Task,
    probe_learning_rate,
    reclaim_unused_calibration,
    train_v82,
)
from .model import load_model, load_model_v82

SFT_TASKS = {"InstructTextTask", "ChatTask", "DpoTask"}


def train(args, model, tokenizer, device, folder):
    if args.task_type == "GrpoTask":
        task = Task(args, model, tokenizer, device)
        train_rows, dev, calib = task.prepare(
            data.rows(data.dataset_file(args.task_id, args.dataset))
        )
        from .affine_contract import affine_task

        if affine_task(args.dataset_type, train_rows, args.model):
            from .affine_train import train_affine

            train_affine(task, train_rows, dev, calib, folder)
            return
        reinforcement.train_policy(task, train_rows, dev, calib)
        return
    if os.getenv("SN56_ENGINE") == "v82":
        train_v82(args, model, tokenizer, device, folder)
        return
    sft.train(args, model, tokenizer, device, folder)


def fallback_allowed(args):
    return (
        args.task_type in SFT_TASKS
        and not dist.is_initialized()
        and os.getenv("SN56_ENGINE") not in {"v9-only", "v82"}
        and not validate(data.destination(args), os.getenv("SN56_RUN", args.task_id))
    )


def main():
    args = data.arguments()
    if args.task_type not in {"InstructTextTask", "ChatTask", "DpoTask", "GrpoTask"}:
        raise ValueError("unsupported task type")
    cuda = torch.cuda.is_available()
    device = (
        torch.device("cuda", int(os.getenv("LOCAL_RANK", "0")))
        if cuda
        else torch.device("cpu")
    )
    if cuda:
        torch.cuda.set_device(device)
        if args.task_type in SFT_TASKS:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        dist.init_process_group("nccl", device_id=device)
    try:
        torch.manual_seed(20261204)
        path = data.model_dir(args.model)
        tok = AutoTokenizer.from_pretrained(
            data.model_dir(os.getenv("CONTINUOUS_SFT_TOKENIZER_REPO") or args.model),
            local_files_only=True,
        )
        kl = float(os.getenv("KL_COEF") or 0) if os.getenv("USE_KL") == "1" else 0.0
        legacy = os.getenv("SN56_ENGINE") == "v82"
        model = (load_model_v82 if legacy else load_model)(path, args.task_type, kl, device)
        torch.manual_seed(421 + (dist.get_rank() if dist.is_initialized() else 0))
        amp = (
            torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False)
            if cuda
            else nullcontext()
        )
        with tempfile.TemporaryDirectory() as tmp, amp:
            try:
                train(args, model, tok, device, Path(tmp))
            except Exception:
                if not fallback_allowed(args):
                    raise
                traceback.print_exc()
                print(json.dumps({"stage": "fallback", "engine": "v8.2"}), flush=True)
                del model
                gc.collect()
                if cuda:
                    torch.cuda.empty_cache()
                torch.manual_seed(421)
                model = load_model_v82(path, args.task_type, kl, device)
                train_v82(args, model, tok, device, Path(tmp))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
