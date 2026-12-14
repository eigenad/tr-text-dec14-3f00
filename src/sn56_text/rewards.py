"""Execute task-supplied reward definitions in a short-lived child process."""

import hashlib
import inspect
import json
import math
import numbers
import os
import subprocess
import sys
import tempfile
from pathlib import Path

PERMANENT = {
    "ImportError",
    "ModuleNotFoundError",
    "SyntaxError",
    "StopIteration",
    "TimeoutError",
}
disabled = {}  # definition digest -> reason
reported = set()


class UnavailableReward(ValueError):
    """A task callback cannot import its dependency in the trainer image."""


def first_function(source, entrypoint=None):
    namespace = {"__name__": "task_reward"}
    exec(compile(source, "<task reward>", "exec"), namespace)  # noqa: S102 - task callback in child
    if entrypoint is not None:
        return namespace[entrypoint]
    callables = [obj for obj in namespace.values() if callable(obj)]
    functions = [
        fn
        for fn in callables
        if inspect.isfunction(fn) and fn.__module__ == "task_reward"
    ]
    if not functions:
        if len(callables) == 1:
            return callables[0]
        raise ValueError("task reward needs a callable entrypoint")
    # Task sources may import callables or declare helpers before the reward.
    return next(
        (fn for fn in functions if "completions" in inspect.signature(fn).parameters),
        functions[0],
    )


def digest(spec):
    return hashlib.sha256(
        json.dumps([spec["reward_func"], spec.get("entrypoint")]).encode()
    ).hexdigest()


def evaluate(specs, answers, extra, prompt=None, strict=False):
    return evaluate_groups(specs, [(answers, extra, prompt)], strict)[0]


def evaluate_groups(specs, groups, strict=False, *, absolute=False):
    """Share process startup while preserving the callback's per-prompt group."""
    if not specs:
        raise ValueError("online GRPO requires reward functions")
    live = [s for s in specs if absolute or digest(s) not in disabled]
    failed = [
        (digest(s), disabled[digest(s)])
        for s in specs
        if not absolute and digest(s) in disabled
    ]
    total = [[0.0] * len(answers) for answers, _, _ in groups]
    if live:
        with tempfile.TemporaryDirectory() as tmp:
            try:
                run = subprocess.run(
                    [sys.executable, "-I", "-B", str(Path(__file__).resolve())],
                    cwd=tmp,
                    env={
                        "PATH": os.defpath,
                        "TMPDIR": tmp,
                        "CUDA_VISIBLE_DEVICES": "",
                        "OMP_NUM_THREADS": "2",
                        "MKL_NUM_THREADS": "2",
                        "OPENBLAS_NUM_THREADS": "1",
                        "PYTHONDONTWRITEBYTECODE": "1",
                        "HF_HUB_OFFLINE": "1",
                    },
                    check=False,
                    input=json.dumps([live, groups, absolute], default=str),
                    text=True,
                    capture_output=True,
                    timeout=600 if absolute else 60,
                )
                reply = json.loads(run.stdout) if run.returncode == 0 else None
            except (subprocess.TimeoutExpired, ValueError):
                reply = None
        if reply is None:
            failed += [(digest(s), "WorkerError") for s in live]
        else:
            values = reply["total"]
            if len(values) != len(groups) or any(
                len(scores) != len(answers) or not all(map(math.isfinite, scores))
                for scores, (answers, _, _) in zip(values, groups)
            ):
                raise ValueError("invalid task rewards")
            total = values
            for index, kind in reply["failed"]:
                failed.append((digest(live[index]), kind))
                if kind in PERMANENT:
                    disabled[digest(live[index])] = kind
    for key, kind in failed:
        if kind in PERMANENT and key not in reported:
            reported.add(key)
            print(
                json.dumps({"reward_disabled": key[:12], "reason": kind}),
                file=sys.stderr,
                flush=True,
            )
    if failed and strict:
        kinds = {kind for _, kind in failed}
        exc = (
            UnavailableReward
            if kinds <= {"ImportError", "ModuleNotFoundError"}
            else ValueError
        )
        raise exc(f"task reward failed: {sorted(kinds)}")
    return total


def score(fn, answers, extra, prompt):
    options = {}
    if prompt is not None:
        options["prompts"] = [prompt] * len(answers)
    if extra is not None:
        options["extra_data"] = [extra] * len(answers)
    signature = inspect.signature(fn)
    if not any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in signature.parameters.values()
    ):
        options = {k: v for k, v in options.items() if k in signature.parameters}
    completions = signature.parameters.get("completions")
    if completions is not None and completions.kind == inspect.Parameter.KEYWORD_ONLY:
        values = fn(completions=answers, **options)
    else:
        values = fn(answers, **options)
    values = [float(v) for v in values]
    if len(values) != len(answers) or not all(map(math.isfinite, values)):
        raise ValueError("one finite reward per answer required")
    return values


def alarm(signum, frame):
    raise TimeoutError


if __name__ == "__main__":
    import resource
    import signal
    from contextlib import redirect_stdout

    signal.signal(signal.SIGALRM, alarm)
    specs, groups, absolute = json.load(sys.stdin)
    resource.setrlimit(resource.RLIMIT_CPU, (600, 600) if absolute else (45, 45))
    if absolute:
        sizes = [len(row) for row, _, _ in groups]
        texts = [text for row, _, _ in groups for text in row]
        extras = [extra for row, extra, _ in groups for _ in row]
        totals = [0.0] * len(texts)
        scale = sum(float(s["reward_weight"]) for s in specs)
        with redirect_stdout(sys.stderr):
            for spec in specs:
                namespace = {}
                exec(spec["reward_func"], namespace)
                fn = next(obj for obj in namespace.values() if callable(obj))
                if absolute == "probe":
                    valid = [
                        (row[0], extra) for row, extra, _ in groups if extra is not None
                    ]
                    if "extra_data" in inspect.signature(fn).parameters:
                        if not valid:
                            continue
                        inputs, extras_to_test = zip(*valid)
                        values = fn(list(inputs), extra_data=list(extras_to_test))
                    else:
                        inputs = texts
                        values = fn(inputs)
                    if (
                        not isinstance(values, list)
                        or len(values) != len(inputs)
                        or not all(isinstance(x, numbers.Number) for x in values)
                    ):
                        raise ValueError("reward failed the task self-test")
                    continue
                kwargs = {}
                if "extra_data" in inspect.signature(fn).parameters and any(
                    group[2] or group[1] is not None for group in groups
                ):
                    kwargs["extra_data"] = extras
                scores = fn(texts, **kwargs)
                if (
                    not isinstance(scores, list)
                    or len(scores) != len(texts)
                    or not all(
                        isinstance(x, numbers.Real) and math.isfinite(x) for x in scores
                    )
                ):
                    raise ValueError("invalid absolute reward callback result")
                if absolute == "raw":
                    totals = [float(x) for x in scores]
                    continue
                w = float(spec["reward_weight"]) / scale
                totals = [
                    old + w * min(1.0, max(0.0, x)) for old, x in zip(totals, scores)
                ]
        offset, rows = 0, []
        for n in sizes:
            rows.append(totals[offset : offset + n])
            offset += n
        print(json.dumps({"total": rows, "failed": []}, allow_nan=False))
        sys.exit(0)
    totals = [[0.0] * len(answers) for answers, _, _ in groups]
    failures = []
    with redirect_stdout(sys.stderr):
        for index, spec in enumerate(specs):
            for total, (answers, extra, prompt) in zip(totals, groups):
                signal.alarm(10)
                try:
                    values = score(
                        first_function(spec["reward_func"], spec.get("entrypoint")),
                        answers,
                        extra,
                        prompt,
                    )
                except Exception as exc:  # noqa: BLE001 - isolate each task callback
                    failures.append([index, type(exc).__name__])
                    if type(exc).__name__ in PERMANENT:
                        break
                    continue
                finally:
                    signal.alarm(0)
                weight = float(spec["reward_weight"])
                total[:] = [t + v * weight for t, v in zip(total, values)]
    print(json.dumps({"total": totals, "failed": failures}, allow_nan=False))
