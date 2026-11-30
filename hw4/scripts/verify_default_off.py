"""Prove that the two new model keys (share_mlp, share_rank) change nothing when off.

    python hw4/scripts/verify_default_off.py

hw4/reference/pre_edit_reference.json and pre_edit_logits.npz were produced by the UNMODIFIED library (before gpt.py and config.py were
edited) for five model configurations, on the platform and torch version recorded in the file's _meta. This script rebuilds the same models
with the current library and ALWAYS requires identical parameter names, shapes and count. Logits must be bit-identical when the platform and
torch version match the reference; on another platform (for example a Linux GPU pod: different BLAS and random-number paths) they are compared
with allclose(atol 1e-5) and the output says that bit-identity was not checked there. Exit code 1 on any difference.
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import torch

HW4 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HW4.parent / "nanolm_course"))
from nanolm.config import ModelConfig  # noqa: E402
from nanolm.models import build_model  # noqa: E402


def main() -> int:
    ref = json.loads((HW4 / "reference/pre_edit_reference.json").read_text())
    old = np.load(HW4 / "reference/pre_edit_logits.npz")
    meta = ref.get("_meta", {})
    same_platform = meta.get("torch") == torch.__version__ and meta.get("platform") == platform.platform()
    print(f"reference platform: {meta.get('platform')} torch {meta.get('torch')} | here: {platform.platform()} torch {torch.__version__} "
          f"-> logits compared {'bit-exactly' if same_platform else 'with allclose(atol=1e-5); bit-identity NOT checked on this platform'}")
    ok = True
    for name, r in ref.items():
        if name.startswith("_"):
            continue
        torch.manual_seed(1337)
        m = build_model(ModelConfig(**r["cfg"])).eval()
        with torch.no_grad():
            for p in m.parameters():
                p.add_(0.05 * torch.randn_like(p))
            torch.manual_seed(7)
            y = m(torch.randint(0, 97, (2, 24)))
        sd = m.state_dict()
        structure = (list(sd.keys()) == r["param_names"] and [list(v.shape) for v in sd.values()] == r["param_shapes"]
                     and sum(p.numel() for p in m.parameters()) == r["n_params"])
        if same_platform:
            logits = hashlib.sha256(y.numpy().tobytes()).hexdigest() == r["logits_sha256"] and np.array_equal(y.numpy(), old[name])
        else:
            logits = bool(np.allclose(y.numpy(), old[name], atol=1e-5))
        same = structure and logits
        ok &= same
        print(f"{name:14s} structure identical: {structure} | logits {'bit-identical' if same_platform else 'close (atol 1e-5)'}: {logits}")
    print("DEFAULT-OFF KEYS CHANGE NOTHING" if ok else "DIFFERENCE FOUND")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
