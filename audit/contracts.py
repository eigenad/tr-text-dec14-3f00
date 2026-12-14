"""Execute the v6/v7 GRPO contract assertions against v8."""

import sys
from unittest.mock import patch

import pytest
from pathlib import Path

CAND = Path(__file__).resolve().parents[1]
KING = CAND.parent
sys.path[:0] = [str(KING / "text_v7_audit"), str(KING / "text_v6_audit")]
import benchmark
import panel

# panel was imported with v7 modules; replace every exported contract handle.
panel.b.legacy.ARM["v8"] = CAND
trainer, contract, obj = [
    panel.b.legacy.module("v8", name)
    for name in ("affine_train", "affine_contract", "affine_refinement")
]
panel.trainer, panel.contract, panel.obj = trainer, contract, obj
b = panel.b
original_load = b.legacy.module


def load(arm, name):
    return original_load("v8" if arm in {"v6", "v7"} else arm, name)


if __name__ == "__main__":
    with (
        patch.object(benchmark, "trainer", trainer),
        patch.object(benchmark, "contract", contract),
        patch.object(b.legacy, "module", load),
    ):
        sys.exit(
            pytest.main(
                [
                    "-q",
                    "--noconftest",
                    "-p",
                    "no:cacheprovider",
                    "-c",
                    "/dev/null",
                    str(b.HERE / "test_v6.py"),
                    str(KING / "text_v7_audit/test_refinement.py"),
                    str(b.HERE / "upstream/tests/validator/evaluation/test_grpo_loops.py"),
                    str(b.HERE / "upstream/tests/validator/evaluation/test_grpo_vllm.py"),
                ]
            )
        )
