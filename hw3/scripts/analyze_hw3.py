"""Tables and figures for HW3 from finished jobs. Every number is read from a run directory.

    python hw3/scripts/analyze_hw3.py [--smoke]

Writes to hw3/results and hw3/figures (smoke: outputs/hw3_smoke/{results,figures}). CSV and LaTeX fragments.

Statistics conventions (fixed before the runs, see PLAN.txt):
  * accuracy standard error is sqrt(p(1-p)/n) with n the number of items lm_eval actually scored;
  * chance level is the mean of 1/K over the scored items (K = number of choices of each item, read from the
    per-item records); GSM8K is generative with chance taken as 0;
  * z = (p - chance)/SE is reported for the near-chance question;
  * alignment tax, paired on the same items (adapter minus base): mean difference, SE of the paired difference and an
    exact McNemar p value. The rule applied is: a change 'exceeds 2 SE' if |mean difference| > 2 x paired SE (this is not a finding of no effect when it does not). Ranks 4 and 64 have one
    seed, so no seed check is possible there; rank 16 has two seeds and the table has a sign-agreement column;
  * SFT held-out NLL and DPO accuracy with 2 seeds: the seed sd has 1 degree of freedom, so the seed RANGE is the floor.
    An SFT NLL change is "resolved" only if both seeds improve and the mean change exceeds 2 x the seed range;
  * about 15 comparisons (plus 5 replicate rows) are made without multiplicity correction; the table caption states how many
    would exceed 2 SE by chance. The pre-registered rule in PLAN.txt is the same as the one applied here.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from hw3_common import (HW3, item_vector, load_spec, mean_se, mmlu_item_vector, n_samples, out_root, paired_diff,  # noqa: E402
                        read_json, read_results, read_samples, setup_nanolm)

TASKS = [("arc_easy", "acc_norm"), ("arc_challenge", "acc_norm"), ("hellaswag", "acc_norm"), ("mmlu", "acc"), ("gsm8k", "exact_match")]
TASK_LABEL = {"arc_easy": "ARC-E", "arc_challenge": "ARC-C", "hellaswag": "HellaSwag", "mmlu": "MMLU", "gsm8k": "GSM8K"}
NSHOT = {"arc_easy": 0, "arc_challenge": 0, "hellaswag": 0, "mmlu": 0, "gsm8k": 5}


def esc(s) -> str:
    return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def write_tex(path: Path, header, body, fmt, cap, label):
    size = r"\footnotesize" if len(header) >= 8 else r"\small"      # wide tables: keep within the text width
    L = [r"\begin{table}[t]", r"\centering", size, r"\resizebox{\linewidth}{!}{%", rf"\begin{{tabular}}{{{fmt}}}", r"\toprule",
         " & ".join(esc(h) for h in header) + r" \\", r"\midrule"] + [" & ".join(str(c) for c in r) + r" \\" for r in body] + \
        [r"\bottomrule", r"\end{tabular}}", rf"\caption{{{cap}}}", rf"\label{{{label}}}", r"\end{table}"]
    path.write_text("\n".join(L) + "\n")


def save_fig(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"), dpi=150, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")


# ------------------------------------------------------------------------------ task 1
def chance_of(job_dir: Path, task: str) -> float:
    """Mean of 1/K over the scored items, K from the per-item records (number of answer choices)."""
    if task == "gsm8k":
        return 0.0
    ks = []
    files = sorted(job_dir.rglob(f"samples_{task}_*.jsonl")) if task != "mmlu" else sorted(job_dir.rglob("samples_mmlu_*.jsonl"))
    for f in files:
        with f.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    ks.append(len(r["arguments"]) if isinstance(r.get("arguments"), (list, dict)) else 4)
    return float(np.mean([1.0 / k for k in ks])) if ks else float("nan")


def task_stats(job_dir: Path, task: str, metric: str):
    if task == "mmlu":
        vec = mmlu_item_vector(job_dir, "acc")
    elif task == "gsm8k":
        vec = item_vector(read_samples(job_dir, "gsm8k"), "exact_match", "flexible-extract")
    else:
        vec = item_vector(read_samples(job_dir, task), metric)
    return vec


def task1(spec, root, res: Path, figs: Path, info: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows, bpb_rows = [], []
    for mk, m in spec["models"].items():
        b = read_json(root / "bpb" / mk / "run" / "metrics.json")
        if b:
            bpb_rows.append({"model": mk, "hf": m["hf"], "params": b["params"], "val_bpb": b["val_bpb"],
                             "val_loss_per_token": b["val_loss_per_token"], "bytes_per_token": b["bytes_per_token"],
                             "eval_docs": b["eval_docs"], "dtype": b["dtype"]})
        for gname, g in spec["bench"]["groups"].items():
            d = root / "bench" / mk / gname
            if not (d / "DONE").exists():
                continue
            for task in g["tasks"]:
                metric = dict(TASKS)[task]
                vec = task_stats(d, task, metric)
                if not vec:
                    continue
                p, se, n = mean_se(vec)
                ch = chance_of(d, task)
                res_json = read_results(d)
                reported = n_samples(res_json, task) if res_json else None
                key = {"gsm8k": "exact_match,flexible-extract"}.get(task, f"{metric},none")
                lm_p = (res_json or {}).get("results", {}).get(task, {}).get(key)
                if lm_p is not None and abs(lm_p - p) > 1e-6:
                    raise AssertionError(f"{mk}/{task}: accuracy from per-item samples {p:.6f} != lm_eval's own {lm_p:.6f} "
                                         f"(filter or metric key drift)")
                rows.append({"model": mk, "task": task, "metric": metric + ("(flexible)" if task == "gsm8k" else ""),
                             "n_shot": NSHOT[task], "n": n, "n_reported_by_lm_eval": reported, "acc": p, "se": se, "chance": ch,
                             "z_vs_chance_null_se": (p - ch) / math.sqrt(ch * (1 - ch) / n) if 0 < ch < 1 else float("nan"),
                             "ci95_low": p - 1.96 * se, "ci95_high": p + 1.96 * se,
                             "interval_excludes_chance": bool(not (p - 1.96 * se <= ch <= p + 1.96 * se)),
                             "direction": "above" if p > ch else ("below" if p < ch else "at")})
    strict = []
    for mk in spec["models"]:
        d = root / "bench" / mk / "math"
        if (d / "DONE").exists():
            v = item_vector(read_samples(d, "gsm8k"), "exact_match", "strict-match")
            if v:
                p_, se_, n_ = mean_se(v)
                strict.append({"model": mk, "task": "gsm8k", "filter": "strict-match", "n": n_, "acc": p_, "se": se_})
    pd.DataFrame(strict).to_csv(res / "t1_gsm8k_strict.csv", index=False)
    # per-document bpb: bootstrap over documents for each model, and paired differences between model pairs
    docs = {}
    for mk in spec["models"]:
        j = read_json(root / "bpb_docs" / mk / "bpb_docs.json")
        if j:
            docs[mk] = j["rows"]
    pair_rows = []
    rng = np.random.default_rng(0)
    names = list(docs)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            ra, rb = docs[a], docs[b]
            if len(ra) != len(rb):
                continue
            na, ba = np.array([r["nats"] for r in ra]), np.array([r["bytes"] for r in ra])
            nb = np.array([r["nats"] for r in rb])
            idx = rng.integers(0, len(ra), size=(2000, len(ra)))
            diff = (nb[idx].sum(1) - na[idx].sum(1)) / math.log(2) / ba[idx].sum(1)         # bpb(b) - bpb(a), same documents, bytes from the text
            pair_rows.append({"a": a, "b": b, "docs": len(ra), "bpb_b_minus_a": float((nb.sum() - na.sum()) / math.log(2) / ba.sum()),
                              "ci95_low": float(np.percentile(diff, 2.5)), "ci95_high": float(np.percentile(diff, 97.5)),
                              "ci_excludes_zero": bool(np.percentile(diff, 2.5) > 0 or np.percentile(diff, 97.5) < 0)})
    pd.DataFrame(pair_rows).to_csv(res / "t1_bpb_pairs.csv", index=False)
    df, bdf = pd.DataFrame(rows), pd.DataFrame(bpb_rows)
    df.to_csv(res / "t1_benchmarks.csv", index=False)
    bdf.to_csv(res / "t1_bpb.csv", index=False)
    if df.empty:
        return
    extra = []
    for gname, g in spec["bench"].get("extra_groups", {}).items():
        for mk in g["models"]:
            d = root / "bench" / mk / gname
            if (d / "DONE").exists():
                for task in g["tasks"]:
                    metric = dict(TASKS)[task]
                    vx = task_stats(d, task, metric)
                    p, se, n = mean_se(vx)
                    d0 = root / "bench" / mk / next((gn for gn, gg in spec["bench"]["groups"].items() if task in gg["tasks"]), "")
                    v0 = task_stats(d0, task, metric) if (d0 / "DONE").exists() else {}
                    shared = {k: v0[k] for k in vx if k in v0}               # the 0-shot items that the few-shot run also scored
                    pd_ = paired_diff(shared, {k: vx[k] for k in shared}) if len(shared) > 1 else {"n": 0}
                    extra.append({"model": mk, "task": task, "extra": gname, "n_shot": g["num_fewshot"], "n": n, "acc": p, "se": se,
                                  "n_shared_items": len(shared), "acc_0shot_same_items": sum(shared.values()) / len(shared) if shared else float("nan"),
                                  "fewshot_minus_0shot": pd_.get("mean_diff"), "paired_se": pd_.get("se_diff"), "mcnemar_p_exact": pd_.get("mcnemar_p_exact")})
    pd.DataFrame(extra).to_csv(res / "t1_shot_control.csv", index=False)

    models = list(dict.fromkeys(df.model))
    tasks = [t for t, _ in TASKS if t in set(df.task)]
    fig, axes = plt.subplots(1, len(tasks), figsize=(3.0 * len(tasks), 3.6), sharey=False)
    axes = np.atleast_1d(axes)
    for ax, t in zip(axes, tasks):
        sub = df[df.task == t].set_index("model").reindex(models).dropna(subset=["acc"])
        ax.bar(range(len(sub)), sub.acc, yerr=sub.se, capsize=3, color="#4C78A8")
        ax.axhline(float(sub.chance.iloc[0]), color="crimson", ls="--", lw=1, label=f"chance {float(sub.chance.iloc[0]):.3f}")
        ax.set_xticks(range(len(sub)))
        ax.set_xticklabels(sub.index, rotation=35, ha="right", fontsize=7)
        ax.set_title(f"{TASK_LABEL[t]} ({NSHOT[t]}-shot)", fontsize=9)
        ax.set_ylabel("accuracy" if ax is axes[0] else "")
        ax.legend(fontsize=7)
        ax.grid(axis="y", alpha=.3)
    fig.tight_layout()
    save_fig(fig, figs / "t1_benchmarks")
    plt.close(fig)

    body = []
    for mk in models:
        cells = [esc(mk)]
        r = bdf[bdf.model == mk]
        cells.append(f"{float(r.val_bpb.iloc[0]):.3f}" if len(r) else "")
        for t in tasks:
            s = df[(df.model == mk) & (df.task == t)]
            cells.append(f"{100 * float(s.acc.iloc[0]):.1f} $\\pm$ {100 * float(s.se.iloc[0]):.1f}" if len(s) else "")
        body.append(cells)
    chance_row = ["chance", ""] + [f"{100 * float(df[df.task == t].chance.iloc[0]):.1f}" for t in tasks]
    n_row = ["n (items)", ""] + [str(int(df[df.task == t].n.iloc[0])) for t in tasks]
    write_tex(res / "t1_table.tex", ["model", "FineWeb bpb"] + [TASK_LABEL[t] for t in tasks], body + [chance_row, n_row],
              "l" + "r" * (len(tasks) + 1),
              "Accuracy in percent $\\pm$ standard error $\\sqrt{p(1-p)/n}$, chance levels (mean of $1/K$ over the scored items) and the number of "
              "scored items n (the n shown is the first model's row; t1\\_benchmarks.csv has each). Metrics: ARC and HellaSwag acc\\_norm, MMLU acc, "
              "GSM8K exact match with the flexible-extract filter; shots 0, 0, 0, 0 and 5. Items: the first 1000 of each ARC and HellaSwag split "
              "(not a random sample), the first 300 per MMLU subject, the first 500 of GSM8K. The bpb column is FineWeb bits per byte on "
              "200 documents scored in non-overlapping 1024-token windows, with no standard error in this column (t1\\_bpb\\_pairs.csv has a paired bootstrap interval over documents); the context in bytes differs between tokenizers.", "tab:t1")


# ------------------------------------------------------------------------------ task 2
def task2(spec, root, res: Path, info: dict):
    rows = []
    for mk in spec["crosscheck"]["models"]:
        sa = read_json(root / "crosscheck" / mk / "ours" / "score_arc.json")
        lm = read_results(root / "crosscheck" / mk / "lm_eval")
        if not sa or not lm:
            continue
        r = lm["results"]["arc_easy"]
        samples = read_samples(root / "crosscheck" / mk / "lm_eval", "arc_easy")
        lm_acc = item_vector(samples, "acc")
        lm_norm = item_vector(samples, "acc_norm")
        items = read_json(root / "crosscheck" / mk / "ours" / "score_arc_items.json")
        ours_hit, ours_norm_hit = {}, {}
        d = None
        from score_arc import decide
        d = decide(items)
        for r_, pa, pc in zip(items, d["pred_acc"], d["pred_chr"]):
            ours_hit[r_["idx"]] = float(pa == r_["label"])
            ours_norm_hit[r_["idx"]] = float(pc == r_["label"])
        mism_acc = sum(1 for i in ours_hit if i in lm_acc and ours_hit[i] != lm_acc[i])
        mism_norm = sum(1 for i in ours_norm_hit if i in lm_norm and ours_norm_hit[i] != lm_norm[i])
        rows.append({"model": mk, "n": sa["n"], "lm_eval_acc": r["acc,none"], "ours_acc": sa["acc"],
                     "lm_eval_acc_norm": r["acc_norm,none"], "ours_acc_norm_chr": sa["acc_norm_chr"], "ours_acc_norm_tok": sa["acc_norm_tok"],
                     "items_where_acc_disagrees": mism_acc, "items_where_acc_norm_disagrees": mism_norm,
                     "flips_chr_vs_tok": sa["flips_chr_vs_tok"], "flip_gained_correct": sa["flip_gained_correct"],
                     "flip_lost_correct": sa["flip_lost_correct"], "net_change_acc_tok_minus_chr": sa["net_change_acc_tok_minus_chr"],
                     "longest_by_chars_differs_from_longest_by_tokens": sa["items_where_longest_by_chars_differs_from_longest_by_tokens"],
                     "selfcheck_match": sa["selfcheck"]["match"]})
        info.setdefault("flip_examples", {})[mk] = sa["flip_examples"]
    df = pd.DataFrame(rows)
    df.to_csv(res / "t2_crosscheck.csv", index=False)
    if len(df):
        body = [[esc(r.model), f"{r.n}", f"{r.lm_eval_acc:.4f}", f"{r.ours_acc:.4f}", f"{r.lm_eval_acc_norm:.4f}", f"{r.ours_acc_norm_chr:.4f}",
                 f"{r.items_where_acc_norm_disagrees}", f"{r.ours_acc_norm_tok:.4f}", f"{r.flips_chr_vs_tok}"] for r in df.itertuples()]
        write_tex(res / "t2_table.tex", ["model", "n", "lm_eval acc", "ours acc", "lm_eval norm", "ours norm (chars)", "items differing",
                                         "ours norm (tokens)", "answers flipped"], body, "lrrrrrrrr",
                  "Our scorer against lm\\_eval on the first n ARC-Easy test items, and the effect of normalizing by tokens instead of characters.",
                  "tab:t2")


# ------------------------------------------------------------------------------ task 3
def wilson(k: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def probe_row(name: str, p: dict) -> dict:
    n = p["n_prompts"]
    row = {"model": name, "n_prompts": n, "mean_new_tokens": p["mean_new_tokens"], "max_new_tokens": p["max_new_tokens"]}
    for k in ("eos_rate", "truncated_fraction", "repeated_line_rate"):
        lo, hi = wilson(p[k] * n, n)
        row.update({k: p[k], f"{k}_ci95_low": lo, f"{k}_ci95_high": hi})
    row["note"] = ("length is censored at max_new_tokens (a lower bound when truncated_fraction is high); a repeated line is any duplicated "
                   "non-empty line, including list markers and braces, so it is not by itself degeneration")
    return row


def read_perex(root: Path, key: str):
    """A per-example file counts only if its job finished (DONE) and its totals reproduced the run's metrics.json."""
    d = root / "perex" / key
    j = read_json(d / "per_example.json")
    if not j or not (d / "DONE").exists() or not j["summary"].get("selfcheck_ok"):
        return None
    return j


def seed_floor(vals: list[float]) -> float:
    return float(max(vals) - min(vals)) if len(vals) > 1 else float("nan")


def task3(spec, root, res: Path, figs: Path, info: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = spec["sft"]
    rows = []
    for r in s["ranks"]:
        for sd in s["seeds"]:
            m = read_json(root / "sft" / f"r{r}_s{sd}" / "run" / "metrics.json")
            if m:
                rows.append({"rank": r, "seed": sd, "trainable_params": m["trainable_params"], "n_val": m["n_val_examples"],
                             "nll_before": m["before_val_response_nll"], "nll_after": m["after_val_response_nll"],
                             "delta_nll": m["after_val_response_nll"] - m["before_val_response_nll"], "train_time_sec": m["train_time_sec"]})
    df = pd.DataFrame(rows)
    df.to_csv(res / "t3_sft.csv", index=False)
    if len(df):
        agg = df.groupby("rank").agg(n=("seed", "size"), nll_before=("nll_before", "mean"), nll_after=("nll_after", "mean"),
                                     delta=("delta_nll", "mean"), floor=("delta_nll", seed_floor), params=("trainable_params", "first")).reset_index()
        agg["change_exceeds_2x_seed_range"] = [bool((df[df["rank"] == r_].delta_nll < 0).all() and abs(d) > 2 * f) if f == f else False
                                   for r_, d, f in zip(agg["rank"], agg.delta, agg.floor)]
        agg.to_csv(res / "t3_sft_summary.csv", index=False)
        write_tex(res / "t3_sft_table.tex", ["LoRA rank (alpha = 2 r)", "trainable params", "NLL before", "NLL after", "change", "seed range", "change > 2 x range"],
                  [[int(getattr(r_, "rank")), f"{int(r_.params):,}".replace(",", "{,}"), f"{r_.nll_before:.4f}", f"{r_.nll_after:.4f}", f"{r_.delta:+.4f}",
                    f"{r_.floor:.4f}", "yes" if r_.change_exceeds_2x_seed_range else "no"] for r_ in agg.itertuples()], "rrrrrrr",
                  "Held-out answer NLL (token-weighted over the held-out examples) before and after SFT, mean of 2 seeds per setting. The last column is the "
                  "pre-registered check that the change exceeds twice the range of the two seeds; the range of two draws is itself noisy, so this is a screening "
                  "rule, not a significance test, and it ignores the sampling of the held-out examples. The setting varies rank and the matching alpha = 2 r "
                  "together under one learning rate, and with 2 seeds the table supports ``SFT lowered held-out NLL'', not an ordering of ranks.",
                  "tab:t3_sft")
        fig, ax = plt.subplots(figsize=(4.5, 3.4))
        for sd, g in df.groupby("seed"):
            ax.plot(g["rank"], g.nll_after, marker="o", label=f"seed {sd}")
        ax.axhline(float(df.nll_before.mean()), color="grey", ls="--", label="before SFT")
        ax.set(xscale="log", xlabel="LoRA rank (alpha = 2 r)", ylabel="held-out answer NLL")
        ax.set_xticks(s["ranks"])
        ax.set_xticklabels(s["ranks"])
        ax.grid(alpha=.3)
        ax.legend(fontsize=7)
        save_fig(fig, figs / "t3_sft_nll")
        plt.close(fig)
    # per-example records: change in per-example mean NLL with a clustered SE, and rank-to-rank paired comparisons
    pe_rows, pe_pairs, per_ex, tok_vecs = [], [], {}, {}
    for r in s["ranks"]:
        for sd in s["seeds"]:
            j = read_perex(root, f"sft_r{r}_s{sd}")
            if not j:
                continue
            rows_ = j["rows"]
            per_ex[(r, sd)] = np.array([-(x["lp_tuned"] - x["lp_base"]) / x["tokens"] for x in rows_])   # change in per-example mean NLL
            tok_vecs[(r, sd)] = [x["tokens"] for x in rows_]
            sm = j["summary"]
            pe_rows.append({"rank": r, "seed": sd, "n": sm["n"], "token_weighted_nll_base": sm["token_weighted_nll_base"],
                            "token_weighted_nll_tuned": sm["token_weighted_nll_tuned"],
                            "mean_per_example_change": sm["mean_per_example_nll_change"], "se": sm["se_per_example_nll_change"],
                            "ci95_low": sm["mean_per_example_nll_change"] - 1.96 * sm["se_per_example_nll_change"],
                            "ci95_high": sm["mean_per_example_nll_change"] + 1.96 * sm["se_per_example_nll_change"],
                            "fraction_examples_improved": sm["fraction_of_examples_improved"]})
    pd.DataFrame(pe_rows).to_csv(res / "t3_sft_per_example.csv", index=False)
    keys = sorted(per_ex)
    if len({tuple(v) for v in tok_vecs.values()}) > 1:       # example i must be the same held-out example in every run
        raise AssertionError("SFT per-example records do not describe the same held-out examples (token counts differ between runs)")
    seed_gap = {}                                              # same rank, different seeds: the spread that example-sampling SE does not cover
    for r in s["ranks"]:
        ks_ = [k for k in keys if k[0] == r]
        if len(ks_) == 2:
            seed_gap[r] = float(abs(per_ex[ks_[1]].mean() - per_ex[ks_[0]].mean()))
    for sd in s["seeds"]:                                      # rank comparisons only within one seed: rank and seed are not confounded
        for i, ra in enumerate(s["ranks"]):
            for rb in s["ranks"][i + 1:]:
                if (ra, sd) not in per_ex or (rb, sd) not in per_ex:
                    continue
                d = per_ex[(rb, sd)] - per_ex[(ra, sd)]          # NLL(rank rb) - NLL(rank ra) on the same examples: negative means rb is better
                se = float(d.std(ddof=1) / math.sqrt(len(d)))
                other = [x for x in s["seeds"] if x != sd and (ra, x) in per_ex and (rb, x) in per_ex]
                d2 = float((per_ex[(rb, other[0])] - per_ex[(ra, other[0])]).mean()) if other else None
                gap = max([seed_gap.get(ra, 0.0), seed_gap.get(rb, 0.0)]) if seed_gap else None
                pe_pairs.append({"seed": sd, "rank_a": ra, "rank_b": rb, "n": len(d), "mean_nll_b_minus_a_neg_means_b_better": float(d.mean()),
                                 "paired_se": se, "beyond_2se": bool(abs(d.mean()) > 2 * se),
                                 "other_seed_diff": d2, "same_sign_in_other_seed": (None if d2 is None else bool(np.sign(d2) == np.sign(d.mean()))),
                                 "same_rank_seed_gap": gap, "exceeds_seed_gap": (None if gap is None else bool(abs(d.mean()) > gap))})
    pd.DataFrame(pe_pairs).to_csv(res / "t3_sft_rank_pairs.csv", index=False)
    if pe_rows:
        pdf = pd.DataFrame(pe_rows)
        write_tex(res / "t3_sft_per_example_table.tex", ["rank", "seed", "n", "mean change in per-example NLL", "95% CI", "examples improved"],
                  [[int(getattr(r_, "rank")), int(r_.seed), int(r_.n), f"{r_.mean_per_example_change:+.4f}",
                    f"[{r_.ci95_low:+.4f}, {r_.ci95_high:+.4f}]", f"{100 * r_.fraction_examples_improved:.0f}\\%"] for r_ in pdf.itertuples()],
                  "rrrrrr", "Change in held-out NLL from SFT (tuned minus base; negative is better), as the unweighted mean over examples of each "
                  "example's mean per-token NLL, with a standard error clustered by example. This differs from the token-weighted headline NLL in "
                  "the SFT table because short answers count as much as long ones here. The SE covers only the choice of held-out examples; seed-to-seed "
                  "variation is visible in the two seed rows. A rank comparison (t3\\_sft\\_rank\\_pairs.csv, same examples, same seed) supports an "
                  "ordering only if both seeds agree in sign, the gap exceeds its paired SE, and it exceeds the same-rank seed gap.", "tab:t3_sft_pe")
    # alignment tax: adapter minus base, paired
    tax = []
    for sd, ranks in s["tax"].items():
        for r in ranks:
            for gname, g in spec["bench"]["groups"].items():
                d = root / "tax" / f"r{r}_s{sd}" / gname
                base = root / "bench" / s["base_key"] / gname
                if not (d / "DONE").exists() or not (base / "DONE").exists():
                    continue
                for task in g["tasks"]:
                    metric = dict(TASKS)[task]
                    a, b = task_stats(base, task, metric), task_stats(d, task, metric)
                    pd_ = paired_diff(a, b)
                    if pd_.get("n", 0) < 2:
                        continue
                    tax.append({"rank": r, "seed": int(sd), "task": task, **pd_, "exceeds_2se": bool(abs(pd_["mean_diff"]) > 2 * pd_["se_diff"])})
    tdf = pd.DataFrame(tax)
    if len(tdf):
        def agree(g):
            if g.seed.nunique() < 2:
                return None                                  # one seed only: no seed check possible
            return bool((g.mean_diff > 0).all() or (g.mean_diff < 0).all())
        ag = {k: agree(g) for k, g in tdf.groupby(["rank", "task"])}
        tdf["seeds_agree_in_sign"] = [ag[(r_, t_)] for r_, t_ in zip(tdf["rank"], tdf.task)]
    tdf.to_csv(res / "t3_alignment_tax.csv", index=False)
    if len(tdf):
        pseed = int(s["seeds"][0])                                   # the seed that has a tax pass at every rank
        piv = tdf[tdf.seed == pseed].copy()
        def cell(r_):
            lo, hi = 100 * (r_.mean_diff - 1.96 * r_.se_diff), 100 * (r_.mean_diff + 1.96 * r_.se_diff)
            p_ = "" if r_.mcnemar_p_exact != r_.mcnemar_p_exact else f"{r_.mcnemar_p_exact:.3f}"
            rep = ""
            other = tdf[(tdf["rank"] == getattr(r_, "rank")) & (tdf.task == r_.task) & (tdf.seed != pseed)]
            if len(other):                                           # replicate seed exists (rank 16 only): same sign and beyond 2 SE in both?
                o = other.iloc[0]
                rep = "yes" if (np.sign(o.mean_diff) == np.sign(r_.mean_diff) and r_.exceeds_2se and o.exceeds_2se) else "no"
            return [int(getattr(r_, "rank")), TASK_LABEL[r_.task], f"{100 * r_.mean_diff:+.2f}", f"[{lo:+.2f}, {hi:+.2f}]", p_,
                    f"{int(r_.only_a_right)}/{int(r_.only_b_right)}", "yes" if r_.exceeds_2se else "no", rep]
        body = [cell(r_) for r_ in piv.itertuples()]
        n_cmp = len(piv)
        write_tex(res / "t3_tax_table.tex", ["rank", "task", "change (points)", "95% CI", "McNemar p", "base-only/SFT-only right",
                                              "beyond 2 SE", "replicated (seed 2)"], body, "rllrrrrr",
                  "Accuracy change from SFT on the same items (SFT minus base, seed %d). ``Beyond 2 SE'' means the change exceeds twice its paired "
                  "standard error; ``no'' means not distinguishable from zero, not that there is no effect, and a change smaller than the CI width "
                  "cannot be excluded. With %d comparisons in this table and no true effect, about %.1f would exceed 2 SE by chance. The replicate "
                  "column is filled only where a second seed was run (rank 16)." % (pseed, n_cmp, n_cmp * 0.0455), "tab:t3_tax")
        fig, ax = plt.subplots(figsize=(5.2, 3.4))
        for task, g in piv.groupby("task"):
            g = g.sort_values("rank")
            ax.errorbar(g["rank"], 100 * g.mean_diff, yerr=200 * g.se_diff, marker="o", capsize=3, label=TASK_LABEL[task])
        ax.axhline(0, color="k", lw=.6)
        ax.set(xscale="log", xlabel="LoRA rank", ylabel="SFT minus base accuracy (points, bars = 2 paired SE)")
        ax.set_xticks(s["ranks"])
        ax.set_xticklabels(s["ranks"])
        ax.grid(alpha=.3)
        ax.legend(fontsize=7)
        save_fig(fig, figs / "t3_alignment_tax")
        plt.close(fig)
    # qualitative counts
    prow = []
    base = read_json(root / "probe" / "base_sft" / "probe_summary.json")
    if base:
        prow.append(probe_row("base", base))
    for r in s["ranks"]:
        for sd in s["seeds"]:
            p = read_json(root / "probe" / f"sft_r{r}_s{sd}" / "probe_summary.json")
            if p:
                prow.append(probe_row(f"sft_r{r}_s{sd}", p))
    pd.DataFrame(prow).to_csv(res / "t3_probe_counts.csv", index=False)


# ------------------------------------------------------------------------------ task 4
def task4(spec, root, res: Path, figs: Path, info: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = spec["dpo"]
    rows, curves = [], []
    for b in d["betas"]:
        for sd in d["seeds"]:
            run = root / "dpo" / f"b{b}_s{sd}" / "run"
            m = read_json(run / "metrics.json")
            if not m:
                continue
            rows.append({"beta": b, "seed": sd, "n_val": m["n_val_examples"],
                         "acc_after": m["after_val_reward_acc"], "margin_after": m["after_val_reward_margin"],
                         "margin_over_beta_after": m["after_val_reward_margin"] / b,
                         "prefers_chosen_before": m["before_val_policy_prefers_chosen"], "prefers_chosen_after": m["after_val_policy_prefers_chosen"],
                         "acc_before_by_construction": m["before_val_reward_acc"]})
            ev = run / "eval_log.jsonl"
            if ev.exists():
                c = pd.read_json(ev, lines=True)
                c["beta"], c["seed"] = b, sd
                curves.append(c)
    df = pd.DataFrame(rows)
    df.to_csv(res / "t4_dpo.csv", index=False)
    if df.empty:
        return
    agg = df.groupby("beta").agg(n=("seed", "size"), n_val=("n_val", "first"), acc=("acc_after", "mean"), acc_floor=("acc_after", seed_floor),
                                 margin=("margin_after", "mean"), margin_over_beta=("margin_over_beta_after", "mean"),
                                 pref_before=("prefers_chosen_before", "mean"), pref_after=("prefers_chosen_after", "mean")).reset_index()
    agg["acc_se_heldout"] = [math.sqrt(a * (1 - a) / n) for a, n in zip(agg.acc, agg.n_val)]
    agg.to_csv(res / "t4_dpo_summary.csv", index=False)
    write_tex(res / "t4_table.tex", ["beta", "reward acc", "binomial SE", "seed range", "margin", "margin / beta", "policy prefers chosen (before to after)"],
              [[f"{r_.beta}", f"{r_.acc:.3f}", f"{r_.acc_se_heldout:.3f}", f"{r_.acc_floor:.3f}", f"{r_.margin:.3f}", f"{r_.margin_over_beta:.3f}",
                f"{r_.pref_before:.3f} to {r_.pref_after:.3f}"] for r_ in agg.itertuples()], "rrrrrrr",
              "DPO on held-out UltraFeedback test pairs after training (mean of seeds). Reward accuracy before training is 0.5 by construction. "
              "Ties (|margin| < 1e-3 in beta-scaled units) count half, so the tie width in log-ratio units is 0.001/beta and differs across beta. "
              "The raw margin column is beta times a log-ratio difference and is NOT comparable across beta; use margin/beta. All betas are scored on the "
              "same pairs, so they are not independent; with 2 seeds only differences well above the binomial SE are interpretable.",
              "tab:t4")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    if curves:
        cdf = pd.concat(curves)
        for b, g in cdf.groupby("beta"):
            m = g.groupby("step")[["val_reward_acc", "val_reward_margin"]].mean()
            m["val_reward_margin"] = m["val_reward_margin"] / b      # log-ratio difference in nats: comparable across beta
            m.loc[0] = [0.5, 0.0]        # step 0: policy equals reference, so accuracy 0.5 (ties) and margin 0 by construction
            m = m.sort_index()
            axes[0].plot(m.index, m.val_reward_acc, marker="o", ms=3, label=f"beta {b}")
            axes[1].plot(m.index, m.val_reward_margin, marker="o", ms=3, label=f"beta {b}")
    axes[0].set(xlabel="training step (step 0 is the by-construction origin)", ylabel="held-out reward accuracy")
    axes[1].set(xlabel="training step", ylabel="held-out margin / beta (log-ratio difference, nats)")
    for a in axes:
        a.grid(alpha=.3)
        a.legend(fontsize=7)
    fig.tight_layout()
    save_fig(fig, figs / "t4_dpo_curves")
    plt.close(fig)
    # per-pair records: accuracy per pair (comparable across beta except for the tie band), and paired beta comparisons
    pp, pair_vecs, tok_ids = [], {}, {}
    for b in d["betas"]:
        for sd in d["seeds"]:
            j = read_perex(root, f"dpo_b{b}_s{sd}")
            if not j:
                continue
            rows_ = j["rows"]
            lr = np.array([(x["policy_w"] - x["ref_w"]) - (x["policy_l"] - x["ref_l"]) for x in rows_])   # log-ratio difference in nats, beta independent
            pair_vecs[(b, sd)] = lr
            tok_ids[(b, sd)] = [(x["tokens_w"], x["tokens_l"]) for x in rows_]
            sm = j["summary"]
            acc = np.where(np.abs(b * lr) < 1e-3, 0.5, (lr > 0).astype(float))
            pp.append({"beta": b, "seed": sd, "n": len(lr), "accuracy_per_pair": float(acc.mean()),
                       "accuracy_se_binomial": float(math.sqrt(acc.mean() * (1 - acc.mean()) / len(lr))),
                       "mean_log_ratio_difference_nats": float(lr.mean()), "se_log_ratio_difference": float(lr.std(ddof=1) / math.sqrt(len(lr))),
                       "policy_prefers_chosen": sm["policy_prefers_chosen"]})
    pd.DataFrame(pp).to_csv(res / "t4_dpo_per_pair.csv", index=False)
    if len({tuple(v) for v in tok_ids.values()}) > 1:
        raise AssertionError("DPO per-pair records do not describe the same held-out pairs (token counts differ between runs)")
    accs = {k: np.where(np.abs(k[0] * v) < 1e-3, 0.5, (v > 0).astype(float)) for k, v in pair_vecs.items()}
    seed_gap = {}                                              # same beta, different seeds
    for b in d["betas"]:
        ks_ = [k for k in accs if k[0] == b]
        if len(ks_) == 2:
            seed_gap[b] = float(abs(accs[ks_[1]].mean() - accs[ks_[0]].mean()))
    bp = []
    for sd in d["seeds"]:                                      # betas compared within one seed: same pairs, same initialisation
        for i, ba in enumerate(d["betas"]):
            for bb in d["betas"][i + 1:]:
                if (ba, sd) not in accs or (bb, sd) not in accs:
                    continue
                dd = accs[(bb, sd)] - accs[(ba, sd)]
                se = float(dd.std(ddof=1) / math.sqrt(len(dd)))
                lrd = pair_vecs[(bb, sd)] - pair_vecs[(ba, sd)]
                other = [x for x in d["seeds"] if x != sd and (ba, x) in accs and (bb, x) in accs]
                d2 = float((accs[(bb, other[0])] - accs[(ba, other[0])]).mean()) if other else None
                gap = max(seed_gap.get(ba, 0.0), seed_gap.get(bb, 0.0)) if seed_gap else None
                bp.append({"seed": sd, "beta_a": ba, "beta_b": bb, "n": len(dd), "accuracy_b_minus_a": float(dd.mean()), "paired_se": se,
                           "beyond_2se": bool(abs(dd.mean()) > 2 * se),
                           "other_seed_diff": d2, "same_sign_in_other_seed": (None if d2 is None else bool(np.sign(d2) == np.sign(dd.mean()))),
                           "same_beta_seed_gap": gap, "exceeds_seed_gap": (None if gap is None else bool(abs(dd.mean()) > gap)),
                           "mean_log_ratio_diff_b_minus_a": float(lrd.mean()), "log_ratio_diff_paired_se": float(lrd.std(ddof=1) / math.sqrt(len(lrd)))})
    pd.DataFrame(bp).to_csv(res / "t4_dpo_beta_pairs.csv", index=False)
    prow = []
    base = read_json(root / "probe" / "base_dpo" / "probe_summary.json")
    if base:
        prow.append(probe_row("instruct_base", base))
    for b in d["betas"]:
        for sd in d["seeds"]:
            p = read_json(root / "probe" / f"dpo_b{b}_s{sd}" / "probe_summary.json")
            if p:
                prow.append(probe_row(f"dpo_b{b}_s{sd}", p))
    pd.DataFrame(prow).to_csv(res / "t4_probe_counts.csv", index=False)


def save_raw_and_samples(spec, root: Path, res: Path):
    """Copy the small evidence files next to the tables (the output tree is gitignored and a pod can disappear) and write
    one side-by-side file per tuned model: the same prompt, base answer and tuned answer."""
    import shutil
    raw = res / "raw"
    for stage in ("sft", "dpo"):
        for d in sorted((root / stage).glob("*/run")) if (root / stage).exists() else []:
            dst = raw / stage / d.parent.name
            dst.mkdir(parents=True, exist_ok=True)
            for f in ("metrics.json", "config.yaml", "eval_log.jsonl", "train_log.jsonl", "meta.json"):
                if (d / f).exists():
                    shutil.copy2(d / f, dst / f)
    for d in sorted((root / "probe").glob("*")) if (root / "probe").exists() else []:
        dst = raw / "probe" / d.name
        dst.mkdir(parents=True, exist_ok=True)
        for f in ("probe_summary.json", "probe_answers.json"):
            if (d / f).exists():
                shutil.copy2(d / f, dst / f)
    for d in sorted((root / "bpb_docs").glob("*")) if (root / "bpb_docs").exists() else []:
        if (d / "bpb_docs.json").exists():
            (raw / "bpb_docs").mkdir(parents=True, exist_ok=True)
            shutil.copy2(d / "bpb_docs.json", raw / "bpb_docs" / f"{d.name}.json")
    for d in sorted((root / "perex").glob("*")) if (root / "perex").exists() else []:
        if (d / "per_example.json").exists() and (d / "DONE").exists() and read_json(d / "per_example.json")["summary"].get("selfcheck_ok"):
            (raw / "perex").mkdir(parents=True, exist_ok=True)
            shutil.copy2(d / "per_example.json", raw / "perex" / f"{d.name}.json")
    for f in ("env.json",):
        if (root / f).exists():
            shutil.copy2(root / f, raw / f)
    pairs = [("base_sft", f"sft_r{r}_s{sd}") for r in spec["sft"]["ranks"] for sd in spec["sft"]["seeds"]] + \
            [("base_dpo", f"dpo_b{b}_s{sd}") for b in spec["dpo"]["betas"] for sd in spec["dpo"]["seeds"]]
    for base, tuned in pairs:
        a = read_json(root / "probe" / base / "probe_answers.json")
        b = read_json(root / "probe" / tuned / "probe_answers.json")
        if not a or not b:
            continue
        out = [f"# {base} (before) against {tuned} (after): the same {len(a)} prompts, greedy decoding\n"]
        for ra, rb in zip(a, b):
            assert ra["prompt"] == rb["prompt"], "prompt order differs between the runs"
            out.append(f"## {ra['prompt']}\n\n### before ({ra['new_tokens']} tokens, stopped={ra['ended_with_eos']})\n{ra['answer']}\n\n"
                       f"### after ({rb['new_tokens']} tokens, stopped={rb['ended_with_eos']})\n{rb['answer']}\n")
        (raw / "probe").mkdir(parents=True, exist_ok=True)
        (raw / "probe" / f"side_by_side_{tuned}.txt").write_text("\n".join(out))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args(argv)
    setup_nanolm()
    spec = load_spec(args.smoke)
    root = out_root(args.smoke)
    base = root if args.smoke else HW3
    res, figs = base / "results", base / "figures"
    res.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)
    info: dict = {"environment": read_json(root / "env.json")}
    for fn, args_ in ((task1, (spec, root, res, figs, info)), (task2, (spec, root, res, info)),
                      (task3, (spec, root, res, figs, info)), (task4, (spec, root, res, figs, info)),
                      (save_raw_and_samples, (spec, root, res))):
        try:
            fn(*args_)
        except Exception as e:                       # keep going: one broken stage must not hide the others
            info.setdefault("errors", []).append(f"{fn.__name__}: {type(e).__name__}: {e}")
            print(f"[analyze] {fn.__name__} FAILED: {type(e).__name__}: {e}")
    (res / "hw3_summary.json").write_text(json.dumps(info, indent=1, default=str))
    print(f"[analyze] wrote {res} and {figs}" + (f" with {len(info.get('errors', []))} errors" if info.get("errors") else ""))
    return 1 if info.get("errors") else 0


if __name__ == "__main__":
    sys.exit(main())
