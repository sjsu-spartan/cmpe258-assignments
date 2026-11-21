"""Tables and figures for HW2 from finished nanolm runs. Every number is read from a run directory.

    python hw2/scripts/analyze_hw2.py [--sweeps ...] [--smoke]

Writes to hw2/results/ (CSV + LaTeX table fragments + copies of the small per-run files) and
hw2/figures/ (PNG + PDF). Smoke mode writes under outputs/hw2_smoke/ instead.

Decision rule, fixed before the runs (see PLAN.txt): a difference is "resolved" only if the per-seed
deltas have the same sign and |mean delta| > 2 x the pooled seed sd. The pooled sd is the root of the
mean within-configuration variance over all Task 2 configurations that have >= 2 seeds. With 2 seeds
a paired t-test has 1 degree of freedom, so no p-values are reported as evidence.

FLOPs: bench = 6 N_nonemb D + 12 L dim T D (nanolm/bench.py convention);
       full  = bench + 6 dim V D (adds the output-head matmul, which is not in N_nonemb).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from hw2_common import HW2, SMOKE_DIR, SWEEPS, data_meta, load_sweep, setup_nanolm

CHAIN = [("A_textbook", "B_rmsnorm_rope", "RMSNorm+RoPE+no bias"),
         ("B_rmsnorm_rope", "C_wsd", "WSD schedule (AdamW lr 1e-3)"),
         ("C_wsd", "G1_wsd_lr3e-3", "AdamW lr 1e-3 -> 3e-3 (control)"),
         ("G1_wsd_lr3e-3", "D_muon", "Muon (matched Adam lr 3e-3)"),
         ("C_wsd", "D_muon", "Muon vs C (lr and optimizer together)"),
         ("D_muon", "E_swiglu", "SwiGLU"),
         ("A_textbook", "D_muon", "total A to D")]


def esc(s: str) -> str:
    return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def seed_table(runs: list[dict], metric: str = "val_bpb") -> dict[str, dict[int, float]]:
    out: dict[str, dict[int, float]] = {}
    for r in runs:
        out.setdefault(r["run"], {})[r["seed"]] = float(r["metrics"][metric])
    return out


def mean_sd(vals) -> tuple[float, float]:
    v = np.array(list(vals), dtype=float)
    return float(v.mean()), (float(v.std(ddof=1)) if len(v) > 1 else float("nan"))


def pooled_sd(table: dict[str, dict[int, float]]) -> float:
    var = [np.var(list(s.values()), ddof=1) for s in table.values() if len(s) >= 2]
    return float(math.sqrt(np.mean(var))) if var else float("nan")


def paired(table, a: str, b: str, psd: float) -> dict | None:
    if a not in table or b not in table:
        return None
    seeds = sorted(set(table[a]) & set(table[b]))
    if not seeds:
        return None
    d = np.array([table[b][s] - table[a][s] for s in seeds])
    same_sign = bool(np.all(d > 0) or np.all(d < 0))
    resolved = bool(len(d) >= 2 and same_sign and abs(d.mean()) > 2 * psd) if not math.isnan(psd) else False
    return {"a": a, "b": b, "n": len(d), "per_seed": {int(s): float(x) for s, x in zip(seeds, d)},
            "mean": float(d.mean()), "sd": float(d.std(ddof=1)) if len(d) > 1 else float("nan"),
            "same_sign": same_sign, "resolved": resolved}


def save_fig(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"), dpi=150, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")


def write_tex(path: Path, df: pd.DataFrame, caption: str, label: str, col_fmt: str | None = None):
    cols = list(df.columns)
    col_fmt = col_fmt or "l" + "r" * (len(cols) - 1)
    lines = [r"\begin{table}[t]", r"\centering", r"\small", rf"\begin{{tabular}}{{{col_fmt}}}", r"\toprule",
             " & ".join(esc(c) for c in cols) + r" \\", r"\midrule"]
    for _, row in df.iterrows():
        lines.append(" & ".join(esc(x) for x in row.values) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\end{table}"]
    path.write_text("\n".join(lines) + "\n")


# ============================================================================== Task 1
def task1(runs, res: Path, figs: Path, info: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = []
    for name in dict.fromkeys(r["run"] for r in runs):
        rs = [r for r in runs if r["run"] == name]
        fin = [r["metrics"]["val_bpb"] for r in rs]
        best, best_step = [], []
        for r in rs:
            ev = r["eval"]
            i = int(ev["bpb"].idxmin())
            best.append(float(ev["bpb"][i]))
            best_step.append(int(ev["step"][i]))
        dm = data_meta(rs[0])
        passes = [r["metrics"]["tokens_seen"] / dm["n_train_tokens"] for r in rs] if dm else [float("nan")]
        m0 = rs[0]["metrics"]
        rows.append({"run": name, "tokenizer": m0["tokenizer"], "vocab": dm["vocab_size"] if dm else "",
                     "params_M": m0["params"] / 1e6, "n_seeds": len(rs),
                     "bytes_per_token": m0["val_bytes_per_token"], "passes": float(np.mean(passes)),
                     "final_bpb": mean_sd(fin)[0], "final_bpb_sd": mean_sd(fin)[1],
                     "best_bpb": mean_sd(best)[0], "best_step": "/".join(map(str, best_step)),
                     "final_minus_best": mean_sd(fin)[0] - mean_sd(best)[0],
                     "val_loss_nats_per_token": float(np.mean([r["metrics"]["val_loss"] for r in rs])),
                     "val_ppl": float(np.mean([r["metrics"]["val_ppl"] for r in rs])),
                     "steps": m0["steps"]})
    df = pd.DataFrame(rows)
    df.to_csv(res / "t1_tokenizers.csv", index=False)
    fmt = df.copy()
    for c in ("params_M", "bytes_per_token", "passes", "val_ppl"):
        fmt[c] = fmt[c].map(lambda v: f"{v:.2f}")
    fmt["final bpb"] = [f"{a:.4f}" + (f" $\\pm$ {s:.4f}" if not math.isnan(s) else "") for a, s in zip(df.final_bpb, df.final_bpb_sd)]
    fmt["best bpb (step)"] = [f"{b:.4f} ({s})" for b, s in zip(df.best_bpb, df.best_step)]
    fmt["loss/token"] = df.val_loss_nats_per_token.map(lambda v: f"{v:.3f}")
    tok_tbl = fmt[["run", "vocab", "bytes_per_token", "passes", "final bpb", "best bpb (step)", "loss/token", "val_ppl"]]
    tok_tbl.columns = ["run", "vocab", "bytes/tok", "passes", "final bpb", "best bpb (step)", "loss/token", "ppl"]
    # math mode survives esc() only in the pm column, so write this one table without escaping it
    lines = [r"\begin{table}[t]", r"\centering", r"\small", r"\begin{tabular}{lrrrllrr}", r"\toprule",
             " & ".join(tok_tbl.columns) + r" \\", r"\midrule"]
    for _, row in tok_tbl.iterrows():
        lines.append(" & ".join(str(esc(x)) if "pm" not in str(x) else str(x).replace("_", r"\_") for x in row.values) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Tokenizer study on Tiny Shakespeare. Mean over the listed seeds. ``Best'' is the minimum over the periodic "
              r"evaluations of the same validation split that ``final'' uses, so it is an optimistic estimate.}",
              r"\label{tab:t1_tokenizers}", r"\end{table}"]
    (res / "t1_tokenizers.tex").write_text("\n".join(lines) + "\n")

    # fixes for the overfitting tokenizer
    base = [r for r in runs if r["run"] == "sp_bpe_2048"]
    fixes = []
    if base:
        b_final = {r["seed"]: r["metrics"]["val_bpb"] for r in base}
        b_at500 = {r["seed"]: float(r["eval"].loc[r["eval"]["step"] == 500, "bpb"].iloc[0])
                   for r in base if (r["eval"]["step"] == 500).any()}
        for fx in ("fixA_stop500", "fixB_drop03"):
            fr = {r["seed"]: r["metrics"]["val_bpb"] for r in runs if r["run"] == fx}
            if not fr:
                continue
            seeds = sorted(set(fr) & set(b_final))
            fixes.append({"fix": fx, "vs": "baseline final (step 2000)", "n": len(seeds),
                          "mean_delta_bpb": float(np.mean([fr[s] - b_final[s] for s in seeds])),
                          "per_seed": {s: fr[s] - b_final[s] for s in seeds}})
            if fx == "fixA_stop500" and b_at500:
                seeds = sorted(set(fr) & set(b_at500))
                fixes.append({"fix": fx, "vs": "baseline eval at step 500 (unannealed)", "n": len(seeds),
                              "mean_delta_bpb": float(np.mean([fr[s] - b_at500[s] for s in seeds])),
                              "per_seed": {s: fr[s] - b_at500[s] for s in seeds}})
    info["t1_fixes"] = fixes
    pd.DataFrame([{k: (json.dumps(v) if isinstance(v, dict) else v) for k, v in f.items()} for f in fixes]).to_csv(
        res / "t1_fixes.csv", index=False)

    # figures: curves of the five tokenizers, and the overfitting tokenizer with its fixes
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name in [n for n in df.run if not n.startswith("fix")]:
        cs = pd.concat([r["eval"].assign(seed=r["seed"]) for r in runs if r["run"] == name])
        m = cs.groupby("step")["bpb"].mean()
        axes[0].plot(m.index, m.values, marker="o", ms=3, label=name)
    axes[0].set(xlabel="training step (8192 tokens/step)", ylabel="validation bits per byte",
                title="Tokenizers, same model and budget")
    axes[0].grid(alpha=.3)
    axes[0].legend(fontsize=8)
    for name in ("sp_bpe_2048", "fixA_stop500", "fixB_drop03"):
        rs = [r for r in runs if r["run"] == name]
        if not rs:
            continue
        cs = pd.concat([r["eval"] for r in rs])
        m = cs.groupby("step")["bpb"].agg(["mean", "std"])
        axes[1].plot(m.index, m["mean"], marker="o", ms=3, label=name)
        if m["std"].notna().any():
            axes[1].fill_between(m.index, m["mean"] - m["std"], m["mean"] + m["std"], alpha=.15)
    axes[1].set(xlabel="training step", ylabel="validation bits per byte", title="BPE-2048: overfitting and two fixes")
    axes[1].grid(alpha=.3)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    save_fig(fig, figs / "t1_tokenizer_curves")
    plt.close(fig)


# ============================================================================== Task 2
def task2(runs, res: Path, figs: Path, info: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    table = seed_table(runs)
    psd = pooled_sd(table)
    info["t2_pooled_sd"] = psd
    order = [n for n in ("A_textbook", "B_rmsnorm_rope", "C_wsd", "G1_wsd_lr3e-3", "D_muon", "E_swiglu") if n in table]
    rows = []
    for n in order:
        mean, sd = mean_sd(table[n].values())
        r0 = next(r for r in runs if r["run"] == n)
        rows.append({"run": n, "params_M": r0["metrics"]["params"] / 1e6, "n_seeds": len(table[n]),
                     "val_bpb_mean": mean, "val_bpb_sd": sd,
                     "per_seed": json.dumps({int(s): round(v, 4) for s, v in sorted(table[n].items())}),
                     "train_min": float(np.mean([r["metrics"]["train_time_sec"] for r in runs if r["run"] == n])) / 60})
    pd.DataFrame(rows).to_csv(res / "t2_recipe.csv", index=False)
    pairs = [p for p in (paired(table, a, b, psd) for a, b, _ in CHAIN) if p]
    labels = {(a, b): lab for a, b, lab in CHAIN}
    prow = [{"change": labels[(p["a"], p["b"])], "from": p["a"], "to": p["b"], "n": p["n"],
             "mean_delta_bpb": p["mean"], "per_seed": json.dumps({k: round(v, 4) for k, v in p["per_seed"].items()}),
             "same_sign": p["same_sign"], "resolved": p["resolved"], "threshold_2x_pooled_sd": 2 * psd} for p in pairs]
    pd.DataFrame(prow).to_csv(res / "t2_paired.csv", index=False)
    info["t2_paired"] = pairs

    tbl = pd.DataFrame({"run": [r["run"] for r in rows],
                        "params (M)": [f"{r['params_M']:.2f}" for r in rows],
                        "seeds": [r["n_seeds"] for r in rows],
                        "val bpb (mean, sd)": [f"{r['val_bpb_mean']:.4f}, {r['val_bpb_sd']:.4f}" for r in rows]})
    write_tex(res / "t2_recipe.tex", tbl, r"Training recipe on FineWeb (sp1024), 16.4M tokens, final validation bpb on 2.1M tokens.",
              "tab:t2_recipe", "lrrl")
    ptbl = pd.DataFrame({"change": [p["change"] for p in prow],
                         "mean delta bpb": [f"{p['mean_delta_bpb']:+.4f}" for p in prow],
                         "per-seed deltas": [", ".join(f"{v:+.4f}" for v in p["per_seed"].values()) for p in pairs],
                         "resolved": ["yes" if p["resolved"] else "no" for p in pairs]})
    write_tex(res / "t2_paired.tex", ptbl,
              rf"Paired differences (to minus from), same seeds. Resolved means equal signs and $|\Delta| > 2 s_{{pool}}$, "
              rf"with $s_{{pool}} = {psd:.4f}$ bpb.", "tab:t2_paired", "lrlr")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for n in order:
        cs = pd.concat([r["eval"] for r in runs if r["run"] == n])
        m = cs.groupby("train_tokens")["bpb"].agg(["mean", "std"])
        axes[0].plot(m.index / 1e6, m["mean"], marker="o", ms=3, label=n)
        if m["std"].notna().any():
            axes[0].fill_between(m.index / 1e6, m["mean"] - m["std"], m["mean"] + m["std"], alpha=.12)
    axes[0].set(xlabel="training tokens (M)", ylabel="validation bits per byte (first 262k tokens)",
                title="Recipe ablation: periodic evaluation")
    axes[0].grid(alpha=.3)
    axes[0].legend(fontsize=7)
    means = [r["val_bpb_mean"] for r in rows]
    sds = [0 if math.isnan(r["val_bpb_sd"]) else r["val_bpb_sd"] for r in rows]
    axes[1].bar(range(len(rows)), means, yerr=sds, capsize=3, color="#4C78A8")
    for i, n in enumerate(order):
        axes[1].scatter([i] * len(table[n]), list(table[n].values()), color="k", s=12, zorder=3)
    axes[1].set_xticks(range(len(rows)))
    axes[1].set_xticklabels([r["run"] for r in rows], rotation=35, ha="right", fontsize=8)
    lo, hi = min(means), max(means)
    axes[1].set_ylim(lo - 0.15 * (hi - lo) - 0.01, hi + 0.15 * (hi - lo) + 0.01)
    axes[1].set(ylabel="final validation bits per byte (2.1M tokens)", title="Final, mean of seeds (points = seeds)")
    axes[1].grid(axis="y", alpha=.3)
    fig.tight_layout()
    save_fig(fig, figs / "t2_recipe")
    plt.close(fig)


# ============================================================================== Task 3
def flops(m: dict, cfg: dict, V: int) -> tuple[float, float]:
    D = m["tokens_seen"]
    L, dim, T = cfg["model"]["n_layers"], cfg["model"]["dim"], cfg["train"]["seq_len"]
    bench = 6 * m["params_non_embedding"] * D + 12 * L * dim * T * D
    return bench, bench + 6 * dim * V * D


def task3(runs, t2_runs, res: Path, figs: Path, info: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pool = list(runs) + [dict(r, run="s256x4") for r in t2_runs if r["run"] == "E_swiglu"]
    rows = []
    for name in dict.fromkeys(r["run"] for r in pool):
        rs = [r for r in pool if r["run"] == name]
        m0, c0 = rs[0]["metrics"], rs[0]["config"]
        assert rs[0]["metrics"]["tokenizer"].endswith("fineweb_1024_bpe.model") or "1024" in rs[0]["metrics"]["tokenizer"], \
            f"Task 3 FLOPs assume the sp1024 vocabulary, got {rs[0]['metrics']['tokenizer']}"
        V = 1024
        fb = [flops(r["metrics"], r["config"], V) for r in rs]
        vals = [r["metrics"]["val_bpb"] for r in rs]
        rows.append({"run": name, "dim": c0["model"]["dim"], "layers": c0["model"]["n_layers"],
                     "steps": m0["steps"], "tokens": m0["tokens_seen"], "n_seeds": len(rs),
                     "params_nonemb": m0["params_non_embedding"], "params_total": m0["params"],
                     "tokens_per_param": m0["tokens_seen"] / m0["params_non_embedding"],
                     "flops_bench": fb[0][0], "flops_full": fb[0][1],
                     "val_bpb_mean": mean_sd(vals)[0], "val_bpb_sd": mean_sd(vals)[1],
                     "per_seed": json.dumps({int(r["seed"]): round(r["metrics"]["val_bpb"], 4) for r in rs})})
    df = pd.DataFrame(rows)
    df.to_csv(res / "t3_scaling.csv", index=False)
    base_steps = int(df.loc[df.run == "s192x4", "steps"].iloc[0]) if (df.run == "s192x4").any() else int(df.steps.min())
    size = df[df.run.isin(["s064x2", "s128x3", "s192x4", "s256x4", "s384x6"]) & (df.steps == base_steps)].sort_values("params_nonemb")
    info["t3_size_points"] = len(size)
    psd = info.get("t2_pooled_sd", float("nan"))

    if len(size) >= 2:
        slopes = []
        for (_, a), (_, b) in zip(size.iterrows(), list(size.iterrows())[1:]):
            slopes.append({"from": a.run, "to": b.run,
                           "d_bpb_per_decade_params": (b.val_bpb_mean - a.val_bpb_mean) / math.log10(b.params_nonemb / a.params_nonemb),
                           "d_bpb_per_decade_flops": (b.val_bpb_mean - a.val_bpb_mean) / math.log10(b.flops_full / a.flops_full),
                           "delta_bpb": b.val_bpb_mean - a.val_bpb_mean})
        pd.DataFrame(slopes).to_csv(res / "t3_slopes.csv", index=False)
        info["t3_slopes"] = slopes

    tbl = pd.DataFrame({"run": df.run, "dim x layers": [f"{d}x{l}" for d, l in zip(df.dim, df.layers)],
                        "N non-emb (M)": df.params_nonemb.map(lambda v: f"{v / 1e6:.2f}"),
                        "tokens/param": df.tokens_per_param.map(lambda v: f"{v:.1f}"),
                        "PFLOP (full)": df.flops_full.map(lambda v: f"{v / 1e15:.3f}"),
                        "seeds": df.n_seeds,
                        "val bpb (mean, sd)": [f"{a:.4f}, {b:.4f}" if not math.isnan(b) else f"{a:.4f}" for a, b in zip(df.val_bpb_mean, df.val_bpb_sd)]})
    write_tex(res / "t3_scaling.tex", tbl, "Scaling at 16.4M training tokens (and the iso-FLOP pair at width 192).", "tab:t3_scaling", "llrrrrl")

    iso = {}
    for n in ("iso_192x8_1000", "iso_192x4_2000"):
        if n in set(df.run):
            iso[n] = df[df.run == n].iloc[0]
    if len(iso) == 2 and "s192x4" in set(df.run):
        tabs = seed_table(pool)
        p_model = paired(tabs, "s192x4", "iso_192x8_1000", psd)
        p_tok = paired(tabs, "s192x4", "iso_192x4_2000", psd)
        p_vs = paired(tabs, "iso_192x4_2000", "iso_192x8_1000", psd)
        info["t3_iso"] = {"flops_ratio_model_vs_tokens": float(iso["iso_192x8_1000"].flops_full / iso["iso_192x4_2000"].flops_full),
                          "model_arm_delta": p_model, "token_arm_delta": p_tok, "model_minus_token": p_vs}

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, col, xl in ((axes[0], "params_nonemb", "non-embedding parameters"), (axes[1], "flops_full", "training FLOPs (incl. output head)")):
        ax.errorbar(size[col], size.val_bpb_mean, yerr=size.val_bpb_sd.fillna(0), marker="o", capsize=3, label=f"size sweep, {int(size.tokens.iloc[0]) / 1e6:.1f}M tokens")
        for _, r in size.iterrows():
            ax.annotate(f"{r.dim}x{r.layers}", (r[col], r.val_bpb_mean), textcoords="offset points", xytext=(4, 5), fontsize=7)
        for n, mk in (("iso_192x8_1000", "s"), ("iso_192x4_2000", "^")):
            if n in iso:
                r = iso[n]
                ax.errorbar([r[col]], [r.val_bpb_mean], yerr=[0 if math.isnan(r.val_bpb_sd) else r.val_bpb_sd], marker=mk,
                            capsize=3, linestyle="none", label=n)
        ax.set_xscale("log")
        ax.set(xlabel=xl, ylabel="final validation bits per byte")
        ax.grid(alpha=.3, which="both")
        ax.legend(fontsize=7)
    fig.tight_layout()
    save_fig(fig, figs / "t3_scaling")
    plt.close(fig)


# ============================================================================== main
def copy_artifacts(runs, dst: Path):
    for r in runs:
        d = dst / r["sweep"] / r["dir"].name
        d.mkdir(parents=True, exist_ok=True)
        for f in ("metrics.json", "config.yaml", "meta.json", "eval_log.jsonl", "train_log.jsonl", "stdout.log"):
            if (r["dir"] / f).exists():
                shutil.copy2(r["dir"] / f, d / f)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweeps", nargs="*", default=SWEEPS)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args(argv)
    setup_nanolm()
    base = SMOKE_DIR if args.smoke else HW2
    res, figs = base / "results", base / "figures"
    res.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)
    info: dict = {}
    data = {n: load_sweep(n, args.smoke) for n in args.sweeps}
    for n, rs in data.items():
        print(f"[analyze] {n}: {len(rs)} finished runs")
        copy_artifacts(rs, res / "runs")
    if data.get("hw2_t2_recipe"):
        task2(data["hw2_t2_recipe"], res, figs, info)
    if data.get("hw2_t1_tokenizers"):
        task1(data["hw2_t1_tokenizers"], res, figs, info)
    if data.get("hw2_t3_scaling"):
        task3(data["hw2_t3_scaling"], data.get("hw2_t2_recipe", []), res, figs, info)
    if data.get("hw2_t0_replication"):
        m = data["hw2_t0_replication"][0]["metrics"]
        info["replication"] = {"val_bpb": m["val_bpb"], "reference": 1.879, "abs_delta": abs(m["val_bpb"] - 1.879)}
    runs_all = [r for rs in data.values() for r in rs]
    if runs_all:
        r0 = runs_all[0]
        git_meta = r0["meta"].get("git") or {}
        if not git_meta.get("commit") and os.environ.get("HW2_GIT_COMMIT"):
            git_meta = {"commit": os.environ["HW2_GIT_COMMIT"], "source": "HW2_GIT_COMMIT"}
        info["environment"] = {"device": r0["metrics"]["device"], "precision": r0["config"].get("precision"),
                               "host": r0["meta"].get("host"), "torch": r0["meta"].get("torch"),
                               "python": r0["meta"].get("python"), "platform": r0["meta"].get("platform"),
                               "git": git_meta,
                               "total_train_hours": sum(r["metrics"]["train_time_sec"] for r in runs_all) / 3600,
                               "n_runs": len(runs_all)}
    (res / "summary.json").write_text(json.dumps(info, indent=1, default=str))
    print(f"[analyze] wrote {res} and {figs}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
