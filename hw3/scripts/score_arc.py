"""HW3 task 2: our multiple-choice scorer on ARC-Easy, character and token normalization from ONE pass.

    python hw3/scripts/score_arc.py --model Qwen/Qwen2.5-0.5B --limit 300 --device cuda --dtype fp32 --out DIR

nanolm.benchmarks.mc_accuracy returns only totals and divides by the choice length in characters. It is library
code and is not edited. This script re-runs the same loop (same prompt format, same tokenization of context+choice,
same scoring of the choice tokens) with the library's own `arc_items`, stores each item's per-choice log-likelihood,
character count and token count, and derives:
  acc          argmax of the summed log-likelihood
  acc_norm_chr argmax of loglik / characters of the choice without its leading space   (lm_eval and mc_accuracy rule)
  acc_norm_tok argmax of loglik / number of choice tokens                              (the rule the assignment asks about)
so the number of flipped answers is exact: both rules read the same scores.
A self-check recomputes the library mc_accuracy totals on a small prefix and requires them to match this script's
acc and acc_norm_chr, so a drift between the two implementations is caught.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from hw3_common import setup_nanolm, write_json  # noqa: E402


def score_items(model, tok, items, device) -> list[dict]:
    import torch
    rows = []
    model.eval()
    for idx, it in enumerate(items):
        ch_rows = []
        for ch in it["choices"]:
            full = tok(it["context"] + ch, add_special_tokens=False)["input_ids"]
            n_ctx = len(tok(it["context"], add_special_tokens=False)["input_ids"])
            ids = torch.tensor([full], device=device)
            with torch.no_grad():
                logp = model(ids).logits.float().log_softmax(-1)[0, n_ctx - 1:-1]
            s = logp.gather(-1, ids[0, n_ctx:, None]).sum().item()
            n_tok = int(len(full) - n_ctx)
            if n_tok < 1:                       # context and choice merged into one token: the choice has no scored token
                raise ValueError(f"item {idx}: choice {ch!r} adds no tokens after the context; the scorer would divide by zero")
            ch_rows.append({"loglik": s, "chars": len(ch.lstrip(" ")), "tokens": n_tok})
        rows.append({"idx": idx, "label": it["label"], "choices": ch_rows, "text": [c.strip() for c in it["choices"]]})
    return rows


def decide(rows: list[dict]) -> dict:
    out = {"pred_acc": [], "pred_chr": [], "pred_tok": []}
    for r in rows:
        ll = [c["loglik"] for c in r["choices"]]
        out["pred_acc"].append(max(range(len(ll)), key=ll.__getitem__))
        out["pred_chr"].append(max(range(len(ll)), key=lambda i: ll[i] / r["choices"][i]["chars"]))
        out["pred_tok"].append(max(range(len(ll)), key=lambda i: ll[i] / r["choices"][i]["tokens"]))
    return out


def summarize(rows: list[dict]) -> dict:
    d = decide(rows)
    n = len(rows)
    lab = [r["label"] for r in rows]
    hit = lambda p: [int(a == b) for a, b in zip(p, lab)]  # noqa: E731
    h_acc, h_chr, h_tok = hit(d["pred_acc"]), hit(d["pred_chr"]), hit(d["pred_tok"])
    flips = [i for i in range(n) if d["pred_chr"][i] != d["pred_tok"][i]]
    gained = [i for i in flips if h_tok[i] == 1 and h_chr[i] == 0]
    lost = [i for i in flips if h_tok[i] == 0 and h_chr[i] == 1]
    ex = []
    for i in flips[:8]:
        r = rows[i]
        ex.append({"idx": i, "label": r["label"], "pred_chr": d["pred_chr"][i], "pred_tok": d["pred_tok"][i],
                   "chars": [c["chars"] for c in r["choices"]], "tokens": [c["tokens"] for c in r["choices"]],
                   "loglik": [round(c["loglik"], 3) for c in r["choices"]], "choices": r["text"]})
    # items where the strictly longest choice by characters is not the strictly longest by tokens (ties are skipped,
    # because character ties are common and would otherwise depend on the order of the choices)
    def strict_argmax(v):
        m = max(v)
        return v.index(m) if v.count(m) == 1 else None
    chars_tokens_disagree = 0
    for r in rows:
        a = strict_argmax([c["chars"] for c in r["choices"]])
        b = strict_argmax([c["tokens"] for c in r["choices"]])
        if a is not None and b is not None and a != b:
            chars_tokens_disagree += 1
    return {"n": n, "acc": sum(h_acc) / n, "acc_norm_chr": sum(h_chr) / n, "acc_norm_tok": sum(h_tok) / n,
            "flips_chr_vs_tok": len(flips), "flip_gained_correct": len(gained), "flip_lost_correct": len(lost),
            "net_change_acc_tok_minus_chr": (len(gained) - len(lost)) / n,
            "items_where_longest_by_chars_differs_from_longest_by_tokens": chars_tokens_disagree,
            "flip_examples": ex}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="fp32", choices=["fp32", "bf16"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--selfcheck", type=int, default=300, help="items re-scored with nanolm mc_accuracy (all 300 by default)")
    args = ap.parse_args(argv)
    setup_nanolm()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from nanolm.benchmarks import arc_items, mc_accuracy
    tok = AutoTokenizer.from_pretrained(args.model)
    dt = {"fp32": torch.float32, "bf16": torch.bfloat16}[args.dtype]
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dt).to(args.device)
    items = arc_items()[: args.limit]
    t0 = time.time()
    rows = score_items(model, tok, items, args.device)
    summ = summarize(rows)
    k = min(args.selfcheck, len(items))
    lib = mc_accuracy(model, tok, items[:k], args.device)
    mine = summarize(rows[:k])
    summ["selfcheck"] = {"n": k, "library_acc": lib["acc"], "library_acc_norm": lib["acc_norm"],
                         "ours_acc": mine["acc"], "ours_acc_norm_chr": mine["acc_norm_chr"],
                         "match": abs(lib["acc"] - mine["acc"]) < 1e-9 and abs(lib["acc_norm"] - mine["acc_norm_chr"]) < 1e-9}
    summ.update({"model": args.model, "device": args.device, "dtype": args.dtype, "seconds": round(time.time() - t0, 1),
                 "first_n_items_of": "allenai/ai2_arc ARC-Easy test"})
    out = Path(args.out)
    write_json(out / "score_arc.json", summ)
    write_json(out / "score_arc_items.json", rows)
    print(f"[score_arc] {args.model} n={summ['n']} acc {summ['acc']:.4f} chr {summ['acc_norm_chr']:.4f} "
          f"tok {summ['acc_norm_tok']:.4f} | flips {summ['flips_chr_vs_tok']} "
          f"(+{summ['flip_gained_correct']}/-{summ['flip_lost_correct']}) | selfcheck match={summ['selfcheck']['match']}")
    return 0 if summ["selfcheck"]["match"] else 2


if __name__ == "__main__":
    sys.exit(main())
