"""Run pinned R1/T0/T1 dedup, anti-obfuscation and registration admission checks."""

import ast
import hashlib
import itertools
import json
import os
import re
import subprocess
import sys
import tempfile
from enum import Enum
from pathlib import Path
from types import ModuleType

from pydantic import BaseModel

HERE = Path(__file__).resolve().parent
CAND = HERE.parent
KING = CAND.parent
OUT = KING / "text_v8_2_audit/receipts"
GOD = KING.parents[1] / ".coord/recon/top40/sn56-god"
PIN = "32f23a9c9493dab017558538486b2e0b5a5849ae"


def git(repo, *args):
    return subprocess.check_output(["git", "-C", repo, *args])


def blob(path):
    return git(GOD, "show", PIN + ":" + path)


def functions(path, names, namespace):
    tree = ast.parse(blob(path))
    selected = [x for x in tree.body if getattr(x, "name", None) in names]
    assert {x.name for x in selected} == set(names)
    exec(compile(ast.Module(selected, []), path, "exec"), namespace)


def archive(repo, sha, dest):
    dest.mkdir()
    with subprocess.Popen(["git", "-C", repo, "archive", sha], stdout=subprocess.PIPE) as proc:
        subprocess.run(["tar", "-xf", "-", "-C", dest], stdin=proc.stdout, check=True)
        assert proc.wait() == 0


def registration(head):
    with tempfile.TemporaryDirectory() as temp:
        dest = Path(temp)
        for name in (
            "core/build_context.py",
            "core/constants/docker.py",
            "core/constants/quant.py",
            "core/logging.py",
            "validator/tournament/registration_lint.py",
        ):
            (dest / name).parent.mkdir(exist_ok=True, parents=True)
            (dest / name).write_bytes(blob(name))
        rules = ModuleType("validator.tournament.constants")
        fields = {
            "QUANT_REGISTRATION_LINT_ENFORCE",
            "QUANT_TRUSTED_BASE_IMAGE_PREFIXES",
            "QUANT_TRUSTED_FETCH_URL_PREFIXES",
        }
        for node in ast.parse(blob("validator/tournament/constants.py")).body:
            if (
                isinstance(node, ast.Assign)
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id in fields
            ):
                setattr(rules, node.targets[0].id, ast.literal_eval(node.value))
        assert all(hasattr(rules, field) for field in fields)
        sys.modules[rules.__name__] = rules
        sys.path.insert(0, str(dest))
        from validator.tournament.registration_lint import check_registration_lint

        result = check_registration_lint(CAND)
        assert result.passed and not result.violations and not result.large_files, result
        evidence = dict(
            upstream=PIN, passed=result.passed, candidate=head,
            **result.model_dump(mode="json"),
        )
        (OUT / "registration.json").write_text(json.dumps(evidence, indent=2) + "\n")
        return evidence


def main():
    os.environ.update(
        GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1",
        GIT_ALLOW_PROTOCOL="file", GIT_OPTIONAL_LOCKS="0",
    )
    OUT.mkdir(parents=True, exist_ok=True)
    assert not git(CAND, "status", "--porcelain", "--ignored")
    previous = json.loads((KING / "text_v8_audit/receipts/originality.json").read_text())
    refs = [
        (KING.parents[1] / "ref/sn56-text-boss-20261123", "afd79799d5094a1cfe502c28f161d64d43700535"),
        (next((KING.parent / ".boss_nov30_ref").glob("god-text-*-position-1")), "1df2e8368b0e5a4773ea188559e0e6b2bed339c7"),
        (KING.parent / "deploy_dec7/repos/text_v2", "2a4351b46f61df101ae6141c68074a1ddf13f36a"),
        (KING / "text_v4", "d7f378cf9cb077d0370f66f4117d1e86bb2ade8b"),
        (KING / "text_v5", "ba06d6452679aed0ea6648ed8e0064e47038af3c"),
        (KING / "text_v6", "13869748f92a913cff604cbac9bb26f050038fb0"),
        (KING / "text_v7", "6874266198a0c3def100eeb4b337348997d27abf"),
        (KING / "text_v8", "51565ab342925b029893855b7f928aebf933cfbc"),
    ]
    head = git(CAND, "rev-parse", "HEAD").decode().strip()
    cfg = json.loads(blob("validator/tournament/repo_diff_report_config.json"))
    namespace = {
        "Path": Path, "hashlib": hashlib, "itertools": itertools,
        "Enum": Enum, "BaseModel": BaseModel,
        **{k.upper(): set(v) for k, v in cfg.items() if k.startswith("excluded_")},
    }
    functions("validator/tournament/repo_diff_report.py", ["_safe_rel", "_is_text", "_collect_files"], namespace)
    functions("validator/tournament/models.py", ["PreparedRepo", "PairVerdict", "DupRelationship", "DedupTier"], namespace)
    functions(
        "validator/infrastructure/repo_dedup.py",
        ["_normalized_digest", "_normalize_text", "_read_text", "_hash_dup_pairs"],
        namespace,
    )
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        fps = {}
        for repo, sha in [*refs, (CAND, head)]:
            tree = work / sha
            archive(repo, sha, tree)
            digest, _ = namespace["_normalized_digest"](tree)
            if sha != head:
                expected = (
                    previous["digest"] if sha == previous["commit"]
                    else previous["pairs"][sha]["digest"]
                )
                assert expected == digest
            fps[sha] = namespace["PreparedRepo"](
                hotkey=sha, repo_url=str(repo), head_commit=sha,
                normalized_digest=digest, clone_ok=True,
            )
        compare = namespace["_hash_dup_pairs"]
        repeat = compare({"a": fps[head], "b": fps[head].model_copy(update={"hotkey": "repeat"})})
        twins = compare({"a": fps[refs[0][1]], "b": fps[refs[1][1]]})
        assert [p.tier.value for p in repeat + twins] == ["T0", "T1"]
        results = {}
        for _, sha in refs:
            matches = compare({"a": fps[sha], "b": fps[head]})
            results[sha] = dict(
                R1=len(matches), T0=sum(p.tier.value == "T0" for p in matches),
                T1=sum(p.tier.value == "T1" for p in matches),
                digest=fps[sha].normalized_digest,
            )
            assert not matches
        tool = work / "anti_obfuscation"
        tool.write_bytes(blob("validator/tournament/obfuscation_detection/anti_obfuscation"))
        tool.chmod(0o755)
        url = "https://github.com/sn56-local/text-v8-2"
        env = dict(
            os.environ, GIT_CONFIG_COUNT="1",
            GIT_CONFIG_KEY_0=f"url.{CAND.as_uri()}.insteadOf",
            GIT_CONFIG_VALUE_0=url,
        )
        anti = subprocess.check_output(
            [tool, "--repo", url, "--commit", head], env=env, cwd=work,
            stderr=subprocess.STDOUT, text=True, timeout=90,
        )
        (OUT / "anti.txt").write_text(anti)
        for pattern in (r"^Obfuscation Level: CLEAR$", r"^Total Score: 0$", r"^Files Analyzed: [1-9]\d*$"):
            assert re.search(pattern, anti, re.M), anti
        report = dict(
            upstream=PIN, commit=head,
            tree=git(CAND, "rev-parse", "HEAD^{tree}").decode().strip(),
            parent=git(CAND, "rev-parse", "HEAD^").decode().strip(),
            pairs=results,
            T2=dict(status="unexecuted", reason="External Claude functional review is outside the zero-API offline gate."),
            digest=fps[head].normalized_digest,
            positive_controls=["T0", "T1"], anti="CLEAR score 0",
            binary_sha256=hashlib.sha256(tool.read_bytes()).hexdigest(),
            archive_sha256=hashlib.sha256(git(CAND, "archive", head)).hexdigest(),
        )
        (OUT / "originality.json").write_text(json.dumps(report, indent=2) + "\n")
    lint = registration(head)
    print(json.dumps(dict(originality=report, registration=lint)))


if __name__ == "__main__":
    main()
