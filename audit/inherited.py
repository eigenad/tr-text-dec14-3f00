"""Run the immutable 52-test inherited suite against the v8 candidate."""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CAND = HERE.parent
KING = CAND.parent
GIT = KING.parents[1] / ".coord/recon/top40/sn56-god"
PIN = "32f23a9c9493dab017558538486b2e0b5a5849ae"


def main():
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        suite, upstream = work / "tests", work / "upstream"
        suite.mkdir()
        upstream.mkdir()
        with subprocess.Popen(
            ["git", "-C", GIT, "archive", PIN, "validator", "core"],
            stdout=subprocess.PIPE,
        ) as archive:
            subprocess.run(
                ["tar", "xf", "-", "-C", upstream], stdin=archive.stdout, check=True
            )
            assert archive.wait() == 0
        (work / "text_v3").symlink_to(CAND)
        (work / "src").symlink_to(CAND / "src")
        old = KING.parent / "text_v2/tests"
        for f in [
            KING / "tests/test_text.py",
            KING / "text_v4_audit/test_replay.py",
            *(
                old / n
                for n in [
                    "conftest.py",
                    "test_parity.py",
                    "test_online_panel.py",
                    "test_gpu_tuning.py",
                    "test_entrypoint.py",
                ]
            ),
        ]:
            shutil.copyfile(f, suite / f.name)
        os.environ.update(SN56_VALIDATOR=str(upstream), PYTHONPATH=str(CAND / "src"))
        tests = [
            "test_text.py",
            "test_parity.py",
            "test_replay.py",
            "test_online_panel.py::test_online_panel_skips_infeasible_and_zero_then_promotes_trained_gain",
            "test_gpu_tuning.py::test_sigterm_during_first_kl_overshoot",
            "test_entrypoint.py::test_grpo_survives_unrunnable_reward",
        ]
        return subprocess.call(
            [
                sys.executable,
                "-B",
                "-m",
                "pytest",
                "-q",
                "-p",
                "no:cacheprovider",
                *tests,
            ],
            cwd=suite,
        )


if __name__ == "__main__":
    sys.exit(main())
