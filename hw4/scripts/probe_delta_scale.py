"""Measure whether Muon makes the share_rank delta dominate the shared weight it is added to.

    python hw4/scripts/probe_delta_scale.py --run <run dir of a short share_mlp + share_rank training run with a saved checkpoint>

For every MLP of the model it prints ||delta||_F / ||W||_F, where delta = (1/r) A B (the low-rank update, as the model applies it) and W is the shared fc or proj weight, plus the
RMS of A and B. If the delta is much larger than W (ratio above 1), the "share2_r4 versus share2" contrast measures an optimizer artefact (Muon moves
a tall rank-4 factor about 8 to 10 times more per element than a full weight) and not the idea of a low-rank correction. Run this on the pod on a short
(250 step) probe BEFORE phase 1; the decision rule is fixed in PLAN.txt.
Prints one JSON line at the end: {"max_ratio": ..., "ok": bool} with the threshold from --max-ratio.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from hw4_common import setup_nanolm  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--max-ratio", type=float, default=1.0)
    args = ap.parse_args(argv)
    args.run = str(Path(args.run).resolve())          # before setup_nanolm() changes the working directory
    setup_nanolm()
    ck = torch.load(Path(args.run) / "model.pt", map_location="cpu", weights_only=False)
    sd, cfg = ck["model"], ck["config"]["model"]
    if not (cfg.get("share_mlp", 0) > 1 and cfg.get("share_rank", 0) > 0):
        print("this run has no share_mlp/share_rank delta")
        return 2
    L, g = cfg["n_layers"], cfg["share_mlp"]
    rows, worst = [], 0.0
    for i in range(L):
        lead = (i // g) * g
        for kind in ("fc", "proj"):
            W = sd[f"blocks.{lead}.mlp.{kind}.weight"].float()
            A, B = sd[f"blocks.{i}.mlp.{kind}_a"].float(), sd[f"blocks.{i}.mlp.{kind}_b"].float()
            AB = (A.T @ B) if (A.shape[0] == cfg["share_rank"] and A.shape[1] == W.shape[0]) else (A @ B)
            ratio = float((AB / cfg["share_rank"]).norm() / W.norm())
            worst = max(worst, ratio)
            rows.append({"layer": i, "tensor": kind, "ratio_delta_to_W": round(ratio, 4), "rms_A": round(float(A.pow(2).mean().sqrt()), 4),
                         "rms_B": round(float(B.pow(2).mean().sqrt()), 4), "rms_W": round(float(W.pow(2).mean().sqrt()), 4)})
    for r in rows:
        print(r)
    out = {"max_ratio": worst, "threshold": args.max_ratio, "ok": worst <= args.max_ratio, "steps_of_the_probe": ck["config"]["train"]["max_steps"]}
    print(json.dumps(out))
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
