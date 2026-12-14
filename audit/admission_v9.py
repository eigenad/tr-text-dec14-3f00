"""text_v9 admission: upstream T0/T1 dedup, anti-obfuscation binary and registration lint.

Everything runs offline against the local G.O.D clone (``SN56_GOD_REF``, default
/root/claude_work/god_ref) at ``SN56_GOD_COMMIT`` (default: origin/main). The
dedup helpers are executed verbatim from upstream source; the anti-obfuscation
binary is the upstream artefact; the registration lint is upstream code with
``core.logging`` stubbed (it only needs ``get_logger``).

Dedup references are this repository's own earlier tournament submissions
(text_v2 .. text_v8.2), archived from its history. Positive controls: the
candidate against itself (T0) and against a comment/whitespace-perturbed copy
(T1). Receipts go to ``SN56_AUDIT_OUT`` (default ../text_v9_audit/receipts).
"""

import ast
import hashlib
import itertools
import json
import logging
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
GOD = Path(os.environ.get("SN56_GOD_REF", "/root/claude_work/god_ref"))
OUT = Path(os.environ.get("SN56_AUDIT_OUT", CAND.parent / "text_v9_audit" / "receipts"))
REFS = {
    "2a4351b46f61df101ae6141c68074a1ddf13f36a": "text_v2",
    "d7f378cf9cb077d0370f66f4117d1e86bb2ade8b": "text_v4",
    "ba06d6452679aed0ea6648ed8e0064e47038af3c": "text_v5",
    "13869748f92a913cff604cbac9bb26f050038fb0": "text_v6",
    "6874266198a0c3def100eeb4b337348997d27abf": "text_v7",
    "51565ab342925b029893855b7f928aebf933cfbc": "text_v8.1",
    "44534923cfe0eac6e6384c258289572719151007": "text_v8.2",
}


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args])


def upstream_commit():
    """Pinned commit, else the clone's freshest main (origin/main, then main)."""
    if os.environ.get("SN56_GOD_COMMIT"):
        return os.environ["SN56_GOD_COMMIT"]
    for ref in ("origin/main", "main"):
        try:
            return git(GOD, "rev-parse", "--verify", ref + "^{commit}").decode().strip()
        except subprocess.CalledProcessError:
            continue
    raise RuntimeError("no main ref in the G.O.D clone")


def blob(pin, path):
    return git(GOD, "show", pin + ":" + path)


def functions(pin, path, names, namespace):
    tree = ast.parse(blob(pin, path))
    selected = [x for x in tree.body if getattr(x, "name", None) in names]
    assert {x.name for x in selected} == set(names), path
    exec(compile(ast.Module(selected, []), path, "exec"), namespace)


def archive(repo, sha, dest):
    dest.mkdir()
    with subprocess.Popen(["git", "-C", str(repo), "archive", sha], stdout=subprocess.PIPE) as proc:
        subprocess.run(["tar", "-xf", "-", "-C", str(dest)], stdin=proc.stdout, check=True)
        assert proc.wait() == 0


def registration(pin, head):
    with tempfile.TemporaryDirectory() as temp:
        dest = Path(temp)
        for name in (
            "core/build_context.py",
            "core/constants/docker.py",
            "core/constants/quant.py",
            "validator/tournament/registration_lint.py",
        ):
            (dest / name).parent.mkdir(exist_ok=True, parents=True)
            (dest / name).write_bytes(blob(pin, name))
        for pkg in ("core", "core/constants", "validator", "validator/tournament"):
            (dest / pkg / "__init__.py").write_text("")
        (dest / "core/logging.py").write_text(
            "import logging\n\ndef get_logger(name=None):\n    return logging.getLogger(name)\n"
        )
        rules = ModuleType("validator.tournament.constants")
        fields = {
            "QUANT_REGISTRATION_LINT_ENFORCE",
            "QUANT_TRUSTED_BASE_IMAGE_PREFIXES",
            "QUANT_TRUSTED_FETCH_URL_PREFIXES",
        }
        for node in ast.parse(blob(pin, "validator/tournament/constants.py")).body:
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in fields:
                setattr(rules, node.targets[0].id, ast.literal_eval(node.value))
        assert all(hasattr(rules, f) for f in fields)
        sys.modules[rules.__name__] = rules
        sys.path.insert(0, str(dest))
        logging.disable(logging.CRITICAL)
        from validator.tournament.registration_lint import check_registration_lint

        result = check_registration_lint(CAND)
        assert result.passed and not result.violations and not result.large_files, result
        evidence = dict(upstream=pin, passed=result.passed, candidate=head, **result.model_dump(mode="json"))
        (OUT / "registration.json").write_text(json.dumps(evidence, indent=2) + "\n")
        return evidence


def hygiene():
    dirty = git(CAND, "status", "--porcelain", "--ignored").decode()
    bytecode = [str(p) for p in CAND.rglob("*") if ".git" not in p.parts and (p.name == "__pycache__" or p.suffix == ".pyc")]
    dockerfile = CAND / "ops/docker/standalone-text-trainer.dockerfile"
    assert not dirty, dirty
    assert not bytecode, bytecode
    assert dockerfile.is_file()
    return dict(dirty=len(dirty.splitlines()), bytecode=len(bytecode), dockerfile=str(dockerfile.relative_to(CAND)))


def main():
    os.environ.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1", GIT_ALLOW_PROTOCOL="file",
                      GIT_OPTIONAL_LOCKS="0")
    OUT.mkdir(parents=True, exist_ok=True)
    clean = hygiene()
    pin = upstream_commit()
    head = git(CAND, "rev-parse", "HEAD").decode().strip()
    cfg = json.loads(blob(pin, "validator/tournament/repo_diff_report_config.json"))
    namespace = {
        "Path": Path, "hashlib": hashlib, "itertools": itertools, "Enum": Enum, "BaseModel": BaseModel,
        **{k.upper(): set(v) for k, v in cfg.items() if k.startswith("excluded_")},
    }
    functions(pin, "validator/tournament/repo_diff_report.py", ["_safe_rel", "_is_text", "_collect_files"], namespace)
    functions(pin, "validator/tournament/models.py", ["PreparedRepo", "PairVerdict", "DupRelationship", "DedupTier"],
              namespace)
    functions(pin, "validator/infrastructure/repo_dedup.py",
              ["_normalized_digest", "_normalize_text", "_read_text", "_hash_dup_pairs"], namespace)
    prepared = namespace["PreparedRepo"]
    compare = namespace["_hash_dup_pairs"]
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        fps = {}
        for sha in [*REFS, head]:
            tree = work / sha
            archive(CAND, sha, tree)
            digest, size = namespace["_normalized_digest"](tree)
            fps[sha] = prepared(hotkey=sha, repo_url=str(CAND), head_commit=sha, normalized_digest=digest, clone_ok=True)
        # Positive controls: T0 (same commit) and T1 (comment/whitespace-only rewrite).
        twin = work / "twin"
        archive(CAND, head, twin)
        target = twin / "src/sn56_text/sft.py"
        target.write_text("# cosmetic\n\n" + target.read_text().replace("\n", "\n  \n", 3))
        twin_digest, _ = namespace["_normalized_digest"](twin)
        repeat = compare({"a": fps[head], "b": fps[head].model_copy(update={"hotkey": "repeat"})})
        twins = compare({"a": fps[head], "b": prepared(hotkey="twin", repo_url="twin", head_commit="0" * 40,
                                                         normalized_digest=twin_digest, clone_ok=True)})
        assert [p.tier.value for p in repeat + twins] == ["T0", "T1"], (repeat, twins)
        results = {}
        for sha, label in REFS.items():
            matches = compare({"a": fps[sha], "b": fps[head]})
            results[label] = dict(commit=sha, R1=len(matches), T0=sum(p.tier.value == "T0" for p in matches),
                                  T1=sum(p.tier.value == "T1" for p in matches), digest=fps[sha].normalized_digest)
            assert not matches, label
        tool = work / "anti_obfuscation"
        tool.write_bytes(blob(pin, "validator/tournament/obfuscation_detection/anti_obfuscation"))
        tool.chmod(0o755)
        url = "https://github.com/sn56-local/text-v9"
        env = dict(os.environ, GIT_CONFIG_COUNT="1", GIT_CONFIG_KEY_0=f"url.{CAND.as_uri()}.insteadOf",
                   GIT_CONFIG_VALUE_0=url)
        anti = subprocess.check_output([str(tool), "--repo", url, "--commit", head], env=env, cwd=work,
                                       stderr=subprocess.STDOUT, text=True, timeout=120)
        (OUT / "anti.txt").write_text(anti)
        for pattern in (r"^Obfuscation Level: CLEAR$", r"^Total Score: 0$", r"^Files Analyzed: [1-9]\d*$"):
            assert re.search(pattern, anti, re.M), anti
        totals = {k: sum(r[k] for r in results.values()) for k in ("R1", "T0", "T1")}
        report = dict(
            upstream=pin, commit=head, tree=git(CAND, "rev-parse", "HEAD^{tree}").decode().strip(),
            hygiene=clean, pairs=results, totals=totals, positive_controls=["T0", "T1"],
            T2=dict(status="unexecuted", reason="External Claude functional review is outside the offline gate."),
            digest=fps[head].normalized_digest, anti="CLEAR score 0",
            binary_sha256=hashlib.sha256(tool.read_bytes()).hexdigest(),
            archive_sha256=hashlib.sha256(git(CAND, "archive", head)).hexdigest(),
        )
        (OUT / "originality.json").write_text(json.dumps(report, indent=2) + "\n")
    lint = registration(pin, head)
    print(json.dumps(dict(originality=report, registration=dict(passed=lint["passed"]))))
    print(f"ADMISSION PASS: R1/T0/T1 = {totals['R1']}/{totals['T0']}/{totals['T1']}, anti CLEAR score 0, "
          f"lint passed, dirty={clean['dirty']}, bytecode={clean['bytecode']}")


if __name__ == "__main__":
    main()
