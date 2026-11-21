"""HW3 tasks 3 and 4: per-example records for the held-out sets, from the saved LoRA adapters.

    python hw3/scripts/per_example.py --run DIR_OF_ONE_FINETUNE_RUN --out DIR [--device cuda]

nanolm.finetune returns only totals (one held-out NLL per run; one reward accuracy and margin per run). That leaves
no standard error for a change in NLL and no way to compare two betas on the same pairs. This script reloads the base
model and the saved adapter of one finished run, rebuilds the held-out examples with the library's own data code and the
run's saved config, and writes one record per example. The library is not edited.

SFT run  -> per example: response tokens, summed response log-probability under the base model (adapter disabled) and under
            the tuned model. The paired change in per-example mean NLL has a standard error clustered by example.
DPO run  -> per pair: summed log-probability of the chosen and the rejected answer under the policy and under the reference
            (adapter disabled). For any beta the reward margin is beta x ((policy_w - ref_w) - (policy_l - ref_l)), so one
            record serves every beta.

Self-check: the totals recomputed here must reproduce the run's metrics.json (after_val_response_nll for SFT;
after_val_reward_acc and margin for DPO, which the library averages per batch, so the check allows for that: it compares
the batch-mean version of our numbers). A mismatch above 1e-3 (relative) exits with code 2; for DPO accuracy the tolerance is one pair (1/n).
The driver retries a failed job once, which only repeats the same deterministic result.
Run it on the same device and dtype as the run; the dtype is read from the run's config.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).parent))
from hw3_common import setup_nanolm, write_json  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="the run/ directory of one finetune job (has config.yaml, metrics.json, adapter/)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default=None, help="default: the device in the run's config")
    ap.add_argument("--tol", type=float, default=1e-3)
    args = ap.parse_args(argv)
    setup_nanolm()
    import torch
    from peft import PeftModel
    from nanolm import finetune as ft
    from nanolm.config import FTRunConfig, from_dict
    from nanolm.device import get_device

    run = Path(args.run)
    raw = yaml.safe_load((run / "config.yaml").read_text())
    cfg = from_dict(FTRunConfig, raw)
    metrics = json.loads((run / "metrics.json").read_text())
    device = args.device or cfg.device
    dinfo = get_device(device, cfg.precision)
    ft.seed_everything(cfg.seed)
    cfg.model.lora = False                       # load_model must not wrap the model: we attach the saved adapter ourselves
    cfg.train.method = "eval_bpb"                # skips gradient checkpointing and LoRA wrapping inside load_model
    base, tok = ft.load_model(cfg, dinfo)
    cfg.train.method = raw["train"]["method"]
    model = PeftModel.from_pretrained(base, str(run / "adapter")).eval()
    train, val = ft.load_examples(cfg, tok)      # same data code, same Random(0) selection as the run
    method = cfg.train.method
    if len(val) != metrics["n_val_examples"]:
        print(f"[per_example] FAIL held-out size {len(val)} != run's {metrics['n_val_examples']}")
        return 2
    rows = []
    bs = max(1, cfg.train.batch_size)
    with torch.no_grad():
        if method == "sft":
            for i in range(0, len(val), bs):
                batch = ft.collate(val[i: i + bs], tok.pad_token_id, dinfo.device)
                lp_t, n = ft.token_logprobs(model, *batch)
                with model.disable_adapter():
                    lp_b, _ = ft.token_logprobs(model, *batch)
                for j in range(lp_t.numel()):
                    rows.append({"idx": i + j, "tokens": int(n[j].item()), "lp_base": float(lp_b[j]), "lp_tuned": float(lp_t[j])})
            tot_tok = sum(r["tokens"] for r in rows)
            nll_t = -sum(r["lp_tuned"] for r in rows) / tot_tok
            nll_b = -sum(r["lp_base"] for r in rows) / tot_tok
            checks = {"after_val_response_nll": (nll_t, metrics["after_val_response_nll"]),
                      "before_val_response_nll": (nll_b, metrics["before_val_response_nll"])}
            per_ex = [(-(r["lp_tuned"] - r["lp_base"]) / r["tokens"]) for r in rows]      # change in per-example mean NLL (negative = better)
            mean = sum(per_ex) / len(per_ex)
            se = math.sqrt(sum((x - mean) ** 2 for x in per_ex) / (len(per_ex) - 1) / len(per_ex))
            summ = {"kind": "sft", "n": len(rows), "token_weighted_nll_base": nll_b, "token_weighted_nll_tuned": nll_t,
                    "mean_per_example_nll_change": mean, "se_per_example_nll_change": se,
                    "fraction_of_examples_improved": sum(1 for x in per_ex if x < 0) / len(per_ex)}
        else:
            for i in range(0, len(val), bs):
                chunk = val[i: i + bs]
                w = ft.collate([e["chosen"] for e in chunk], tok.pad_token_id, dinfo.device)
                l = ft.collate([e["rejected"] for e in chunk], tok.pad_token_id, dinfo.device)
                pw, nw = ft.token_logprobs(model, *w)
                pl, nl = ft.token_logprobs(model, *l)
                with model.disable_adapter():
                    rw, _ = ft.token_logprobs(model, *w)
                    rl, _ = ft.token_logprobs(model, *l)
                for j in range(pw.numel()):
                    rows.append({"idx": i + j, "policy_w": float(pw[j]), "policy_l": float(pl[j]), "ref_w": float(rw[j]), "ref_l": float(rl[j]),
                                 "tokens_w": int(nw[j].item()), "tokens_l": int(nl[j].item())})
            beta = cfg.train.dpo_beta
            # the library averages accuracy and margin per batch, then averages the batches: reproduce exactly that for the self-check
            acc_b, mar_b = [], []
            for i in range(0, len(rows), bs):
                part = rows[i: i + bs]
                m = [beta * ((r["policy_w"] - r["ref_w"]) - (r["policy_l"] - r["ref_l"])) for r in part]
                acc_b.append(sum(0.5 if abs(x) < 1e-3 else float(x > 0) for x in m) / len(m))
                mar_b.append(sum(m) / len(m))
            checks = {"after_val_reward_acc": (sum(acc_b) / len(acc_b), metrics["after_val_reward_acc"]),
                      "after_val_reward_margin": (sum(mar_b) / len(mar_b), metrics["after_val_reward_margin"])}
            m_all = [beta * ((r["policy_w"] - r["ref_w"]) - (r["policy_l"] - r["ref_l"])) for r in rows]
            acc_pair = [0.5 if abs(x) < 1e-3 else float(x > 0) for x in m_all]
            summ = {"kind": "dpo", "n": len(rows), "beta": beta, "per_pair_reward_accuracy": sum(acc_pair) / len(acc_pair),
                    "per_pair_margin_mean": sum(m_all) / len(m_all),
                    "per_pair_margin_over_beta_mean": sum(m_all) / len(m_all) / beta,
                    "batch_mean_accuracy_as_reported_by_library": metrics["after_val_reward_acc"],
                    "policy_prefers_chosen": sum(1 for r in rows if r["policy_w"] / r["tokens_w"] > r["policy_l"] / r["tokens_l"]) / len(rows)}
    def tol_of(name: str, b: float) -> float:
        # accuracy is a mean of per-pair 0, 0.5 or 1: one pair flipping by numerical noise at the boundary moves it by 1/n
        return (1.0 / max(1, len(rows)) + 1e-9) if name.endswith("reward_acc") else args.tol * max(1.0, abs(b))
    bad = {k: (a, b) for k, (a, b) in checks.items() if abs(a - b) > tol_of(k, b)}
    summ.update({"run": str(run), "device": device, "dtype": cfg.model.dtype,
                 "selfcheck": {k: {"ours": a, "metrics_json": b} for k, (a, b) in checks.items()}, "selfcheck_ok": not bad})
    write_json(Path(args.out) / "per_example.json", {"summary": summ, "rows": rows})
    print(f"[per_example] {run.parent.name}: n={summ['n']} selfcheck_ok={summ['selfcheck_ok']} "
          + ", ".join(f"{k}={a:.5f} (metrics {b:.5f})" for k, (a, b) in checks.items()))
    return 0 if not bad else 2


if __name__ == "__main__":
    sys.exit(main())
