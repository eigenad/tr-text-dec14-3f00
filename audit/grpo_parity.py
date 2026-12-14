"""Byte-compare v7/v8 legacy GRPO exports on eight paired seeds."""

import hashlib
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
CAND = HERE.parent
KING = CAND.parent
sys.path.insert(0, str(KING / "text_v4_audit"))
import miniature as m


def export(version, case, seed):
    observed = []
    original = m.BinaryPolicy

    def record(features):
        model = original(features)
        observed.append(model)
        return model

    with patch.object(m, "BinaryPolicy", record):
        result = m.policy_arm(version, case == "supplied", seed)
    (model,) = observed
    weights = model.lora_B.weight.detach().contiguous().numpy().tobytes()
    return dict(result, weights_sha256=hashlib.sha256(weights).hexdigest())


def main():
    m.ARM.update(v7=KING / "text_v7", v8=CAND)
    os.environ.update(SN56_RUN="parity")
    m.torch.set_num_threads(2)
    records = []
    for seed in m.SEEDS:
        for case in ("supplied", "online"):
            result = {version: export(version, case, seed) for version in ("v7", "v8")}
            assert result["v7"] == result["v8"], (seed, case, result)
            records.append(dict(seed=seed, case=case, **result))
            print("matched", seed, case, flush=True)
    destination = KING / "text_v8_2_audit/receipts/grpo_parity.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    main()
