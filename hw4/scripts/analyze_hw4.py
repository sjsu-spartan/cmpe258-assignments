"""Tables, figures and the leaderboard row for HW4. Every number is read from a run directory.

    python hw4/scripts/analyze_hw4.py [--smoke]

Writes CSV and LaTeX fragments to hw4/results and PNG/PDF to hw4/figures (smoke: nanolm_course/outputs/hw4_smoke/{results,figures}),
and hw4/configs/final_stack.yaml (a config that reproduces the stack; smoke writes it under the smoke tree).
All verdicts come from hw4_stats.py (the pre-registered rules). This script does not choose the stack: it reads selection.json.
Headline number: sliding-window bpb (the decision metric); the non-overlapping bpb is always shown next to it.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).parent))
import hw4_stats as S  # noqa: E402
from hw4_common import (HW4, arm_overrides, load_spec, out_root, paired_init, read_json, run_metrics, setup_nanolm)  # noqa: E402


def esc(s) -> str:
    return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("#", r"\#")


def write_tex(path: Path, header, body, fmt, cap, label):
    L = [r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\resizebox{\linewidth}{!}{%", rf"\begin{{tabular}}{{{fmt}}}", r"\toprule",
         " & ".join(esc(h) for h in header) + r" \\", r"\midrule"] + [" & ".join(str(c) for c in r) + r" \\" for r in body] + \
        [r"\bottomrule", r"\end{tabular}}", rf"\caption{{{cap}}}", rf"\label{{{label}}}", r"\end{table}"]
    path.write_text("\n".join(L) + "\n")


def save_fig(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"), dpi=150, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")


def nested(dotted: dict) -> dict:
    out: dict = {}
    for k, v in dotted.items():
        d = out
        parts = k.split(".")
        for p in parts[:-1]:
            d = d.setdefault(p, {})
        d[parts[-1]] = v
    return out


def get(root: Path, phase: str, tag: str, seeds, key: str):
    vals = {}
    for s in seeds:
        m = run_metrics(root / phase / f"{tag}_s{s}")
        if m is not None and key in m:
            vals[s] = float(m[key])
    return vals


def ms(vals: dict) -> str:
    v = list(vals.values())
    return f"{mean(v):.4f} $\\pm$ {stdev(v):.4f}" if len(v) > 1 else f"{mean(v):.4f}"


def phase1(spec, root, sel, res: Path, figs: Path, info: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    seeds, dm, om = spec["phase1_seeds"], spec["decision_metric"], spec["other_metric"]
    rows, body = [], []
    base_vals = get(root, "p1", spec["baseline"], seeds, dm)
    for arm, a in spec["arms"].items():
        v, o = get(root, "p1", arm, seeds, dm), get(root, "p1", arm, seeds, om)
        m0 = run_metrics(root / "p1" / f"{arm}_s{seeds[0]}")
        r = sel["arms"].get(arm, {})
        row = {"arm": arm, "role": a["role"], "paired": a.get("paired"), "params_M": m0["params"] / 1e6,
               "artifact_MB": mean(get(root, "p1", arm, seeds, "artifact_bytes").values()) / 1e6,
               "sliding_bpb_mean": mean(v.values()), "sliding_bpb_sd": stdev(v.values()) if len(v) > 1 else float("nan"),
               "val_bpb_mean": mean(o.values()), "val_bpb_sd": stdev(o.values()) if len(o) > 1 else float("nan"),
               "per_seed_sliding": json.dumps({str(k): round(x, 4) for k, x in v.items()}),
               "delta_sliding": r.get("mean_delta", 0.0), "delta_val_bpb": r.get("other_metric_mean_delta", 0.0),
               "verdict": r.get("verdict", "reference"), "fits_budget": r.get("fits_budget", True),
               "metrics_agree_in_sign": r.get("metrics_agree_in_sign", True),
               "verdict_without_largest_variance_arm": r.get("verdict_without_largest_variance_arm")}
        rows.append(row)
        body.append([esc(arm), a["role"], "paired" if a.get("paired") else ("reference" if arm == spec["baseline"] else "unpaired"),
                     f"{row['params_M']:.2f}", f"{row['artifact_MB']:.2f}", ms(v), ms(o),
                     "" if arm == spec["baseline"] else f"{row['delta_sliding']:+.4f}", row["verdict"],
                     "" if arm == spec["baseline"] else ("yes" if row["metrics_agree_in_sign"] else "NO")])
    df = pd.DataFrame(rows)
    df.to_csv(res / "p1_ablation.csv", index=False)
    write_tex(res / "p1_ablation.tex", ["arm", "role", "design", "params (M)", "artifact (MB)", "sliding bpb", "non-overlap bpb", "delta (sliding)",
                                        "verdict", "metrics agree"], body, "lllrrllrll",
              f"Phase 1, each arm alone, seeds {', '.join(map(str, seeds))}, int6+lzma artifact. Delta is arm minus baseline in bpb on the sliding-window "
              f"decision metric (negative is better). Verdicts follow the pre-registered rule: all seeds agree and |delta| exceeds 2 x the pooled sd "
              f"({sel['pooled_sd']:.4f} over the baseline and the technique arms, threshold {sel['threshold']:.4f}; the all-arm pool would be {sel['pooled_sd_all_arms']:.4f}); otherwise ``not resolved''. Unpaired arms need every treated run below every "
              f"baseline run. ``metrics agree'' says whether the non-overlapping metric moves the same way. The pooled sd without the noisiest arm "
              f"({sel.get('largest_variance_arm')}) is {sel.get('pooled_sd_without_largest', float('nan')):.4f}.", "tab:p1")
    info["p1"] = {"pooled_sd": sel["pooled_sd"], "threshold": sel["threshold"], "rule_members": sel["rule_members"], "members_used": sel["stack_members"],
                  "overridden": sel.get("overridden")}
    # figure: per-seed points and arm means
    fig, ax = plt.subplots(figsize=(8, 3.8))
    names = list(spec["arms"])
    for i, n in enumerate(names):
        v = get(root, "p1", n, seeds, dm)
        ax.scatter([i] * len(v), list(v.values()), s=14, color="k", zorder=3)
        ax.plot([i - 0.25, i + 0.25], [mean(v.values())] * 2, color="#4C78A8", lw=2)
    b = mean(base_vals.values())
    ax.axhline(b, color="grey", ls="--", lw=1, label="baseline mean")
    ax.axhspan(b - sel["threshold"], b + sel["threshold"], color="grey", alpha=.15, label=f"2 x pooled sd ({sel['threshold']:.4f})")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=35, ha="right", fontsize=8)
    ax.set(ylabel="sliding-window bpb, first 2.1M validation tokens")
    ax.grid(axis="y", alpha=.3)
    ax.legend(fontsize=8)
    save_fig(fig, figs / "p1_ablation")
    plt.close(fig)


def phase2(spec, root, sel, res: Path, figs: Path, info: dict, out_cfg: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    members, seeds, dm, om = sel["stack_members"], spec["phase2_seeds"], spec["decision_metric"], spec["other_metric"]
    base_over = spec["arms"][spec["baseline"]]["overrides"]
    if not members:
        base_cfg = {"defaults": ["../../nanolm_course/nanolm/configs/laptop/L5_golf_mini.yaml"], "name": "final_model_baseline", **nested({**spec["common"]})}
        base_cfg["train"] = {**base_cfg.get("train", {}), "save_checkpoint": True}
        out_cfg.parent.mkdir(parents=True, exist_ok=True)
        out_cfg.write_text("# No technique was selected: the final model is the baseline. Run:  python -m nanolm.train -c <this file> seed=<seed>\n"
                           + yaml.safe_dump(base_cfg, sort_keys=False))
        b = get(root, "p2", "baseline", seeds, dm)
        info["p2"] = {"note": "the rule selected no technique, so there is no stack: the final model is the baseline (a measured negative result)",
                      "baseline_mean": mean(b.values()) if b else None}
        return
    stack_over = arm_overrides(spec, members)
    if not any((root / "p2").glob("*/DONE")):
        raise RuntimeError("a stack was selected but there are no phase 2 results: phase 2 did not run")
    vals = {t: get(root, "p2", t, seeds, dm) for t in ["baseline", "stack"] + ([f"loo_{m}" for m in members] if len(members) >= 2 else [])}
    other = {t: get(root, "p2", t, seeds, om) for t in vals}
    pooled2 = S.pooled_sd({t: list(v.values()) for t, v in vals.items()})
    flag_stack = bool(paired_init(spec, base_over, stack_over))
    v_stack = S.verdict(vals["baseline"], vals["stack"], flag_stack, pooled2)
    rows = [{"config": t, "sliding_mean": mean(v.values()), "sliding_sd": stdev(v.values()) if len(v) > 1 else float("nan"),
             "val_bpb_mean": mean(other[t].values()), "per_seed": json.dumps({str(k): round(x, 4) for k, x in v.items()})} for t, v in vals.items()]
    pd.DataFrame(rows).to_csv(res / "p2_configs.csv", index=False)
    # leave-one-out: positive delta means the member helps inside the stack
    loo_rows, body = [], []
    solo = sel["solo_deltas_phase1"]
    for m in members if len(members) >= 2 else []:
        over_loo = arm_overrides(spec, [x for x in members if x != m])
        flag = bool(paired_init(spec, over_loo, stack_over))
        d = S.verdict(vals["stack"], vals[f"loo_{m}"], flag, pooled2)             # (stack minus m) minus stack
        label = {"hurts": "member helps inside the stack", "helps": "member HURTS inside the stack", "not resolved": "not resolved"}[d["verdict"]]
        loo_rows.append({"member": m, "solo_delta_phase1": solo[m], "loo_loss": d["mean_delta"], "paired": flag, "verdict_of_loss": label,
                         "per_seed": json.dumps({str(k): round(x, 5) for k, x in (d["per_seed_delta"] or {}).items()}),
                         "same_sign_as_solo": (d["mean_delta"] > 0) == (solo[m] < 0)})
        body.append([esc(m), f"{solo[m]:+.4f}", f"{d['mean_delta']:+.4f}", "paired" if flag else "unpaired", label,
                     "yes" if loo_rows[-1]["same_sign_as_solo"] else "NO"])
    pd.DataFrame(loo_rows).to_csv(res / "p2_leave_one_out.csv", index=False)
    if body:
        write_tex(res / "p2_leave_one_out.tex", ["member", "solo delta (phase 1)", "loss when removed", "design", "reading", "same sign as solo"], body, "lrrlll",
                  "Leave-one-out on fresh seeds. The loss is bpb(stack minus the member) minus bpb(stack): positive means the member helps inside the stack. "
                  "It is compared with the member's solo delta (negative is better) from phase 1. With 3 seeds only a loss of about 0.004 bpb or more can be read.", "tab:loo")
    measured = v_stack["mean_delta"]
    add = S.additivity(solo, measured, sel["pooled_sd"], pooled2) if solo else None
    info["p2"] = {"members": members, "pooled_sd_phase2": pooled2, "stack_vs_fresh_baseline": v_stack, "stack_paired": flag_stack,
                  "stack_mean": mean(vals["stack"].values()), "baseline_mean": mean(vals["baseline"].values()), "additivity": add,
                  "overridden": sel.get("overridden")}
    body = [["fresh baseline", ms(vals["baseline"]), ms(other["baseline"]), ""],
            [f"stack ({', '.join(members)})", ms(vals["stack"]), ms(other["stack"]), f"{measured:+.4f} ({v_stack['verdict']})"]]
    write_tex(res / "p2_stack.tex", ["config", "sliding bpb", "non-overlap bpb", "delta vs fresh baseline"], [[esc(x) if i == 0 else x for i, x in enumerate(r)] for r in body],
              "lrrl", "Phase 2 on fresh seeds " + ", ".join(map(str, seeds)) + (f". Additivity: predicted {add['predicted']:+.4f} from the members' solo deltas, measured "
              f"{add['measured']:+.4f}, combined SE {add['combined_se']:.4f}: " + ("consistent with additive" if add["consistent_with_additive"] else "NOT consistent with additive") + ". The check is weak with 3 seeds, and the solo deltas were "
              "selected for being good, which biases the prediction toward a larger gain." if add else "."), "tab:stack")
    # figure: solo vs loo
    if loo_rows:
        fig, ax = plt.subplots(figsize=(4.8, 3.8))
        xs = [-r["solo_delta_phase1"] for r in loo_rows]
        ys = [r["loo_loss"] for r in loo_rows]
        ax.scatter(xs, ys, color="#4C78A8", zorder=3)
        for r, x, y in zip(loo_rows, xs, ys):
            ax.annotate(r["member"], (x, y), textcoords="offset points", xytext=(4, 4), fontsize=8)
        lim = max([abs(v) for v in xs + ys] + [0.005]) * 1.2
        ax.plot([0, lim], [0, lim], color="grey", ls="--", lw=1, label="inside the stack = alone")
        ax.axhline(0, color="k", lw=.5)
        ax.axvline(0, color="k", lw=.5)
        ax.set(xlabel="gain alone, phase 1 (bpb, positive = helps)", ylabel="loss when removed from the stack, phase 2 (bpb)")
        ax.grid(alpha=.3)
        ax.legend(fontsize=8)
        save_fig(fig, figs / "p2_solo_vs_loo")
        plt.close(fig)
    # the config that reproduces the stack
    cfg = {"defaults": ["../../nanolm_course/nanolm/configs/laptop/L5_golf_mini.yaml"], "name": "final_stack_" + "_".join(members)}
    cfg = {**cfg, **nested({**spec["common"], **stack_over})}
    cfg["train"] = {**cfg.get("train", {}), "save_checkpoint": True}
    out_cfg.parent.mkdir(parents=True, exist_ok=True)
    out_cfg.write_text("# Reproduces the HW4 final stack (members chosen by hw4/scripts/select_stack.py from phase 1). Run:\n"
                       "#   python -m nanolm.train -c <this file> seed=<seed>\n" + yaml.safe_dump(cfg, sort_keys=False))
    info["p2"]["config_file"] = str(out_cfg)


def bytes_table(spec, root, sel, res: Path, figs: Path, info: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    seeds = spec["phase2_seeds"]
    rows = []
    for tag in (("stack", "baseline") if sel["stack_members"] else ("baseline",)):
        cjs = [read_json(root / "p2" / f"{tag}_s{s}" / "run" / "compress.json") for s in seeds]
        ms_ = [run_metrics(root / "p2" / f"{tag}_s{s}") for s in seeds]
        if any(c is None or m is None for c, m in zip(cjs, ms_)):
            continue
        code = ms_[0]["code_bytes"]
        s0 = mean(next(x["bpb"] for x in c["stride"] if x["stride"] == 0) for c in cjs)
        slide = [x for x in cjs[0]["stride"] if x["stride"] != 0]
        for bits in spec["compress"]["bits"]:
            for comp in spec["compress"]["compressors"]:
                q = [next(x for x in c["quant"] if x["bits"] == bits and x["compressor"] == comp) for c in cjs]
                model_bytes = mean(x["bytes"] for x in q)
                rows.append({"config": tag, "bits": bits, "compressor": comp, "model_MB": model_bytes / 1e6, "code_bytes": code,
                             "artifact_MB": (model_bytes + code) / 1e6, "fits_budget": (model_bytes + code) <= spec["budget"]["artifact_mb"] * 1e6,
                             "bits_per_param": mean(x["bits_per_param"] for x in q), "roundtrip_bpb_nonoverlap": mean(x["bpb"] for x in q),
                             "gap_bpb_nonoverlap": mean(x["gap"] for x in q), "float_bpb_nonoverlap": s0})
    df = pd.DataFrame(rows)
    df.to_csv(res / "bytes_table.csv", index=False)
    if df.empty:
        return
    final = "stack" if sel["stack_members"] else "baseline"
    sub = df[df.config == final]
    body = [[int(r.bits), r.compressor, f"{r.model_MB:.3f}", f"{r.artifact_MB:.3f}", "yes" if r.fits_budget else "no", f"{r.bits_per_param:.2f}",
             f"{r.roundtrip_bpb_nonoverlap:.4f}", f"{r.gap_bpb_nonoverlap:+.4f}"] for r in sub.itertuples()]
    write_tex(res / "bytes_table.tex", ["bits", "compressor", "model (MB)", "model + code (MB)", "fits 6.5 MB", "bits/param", "round-trip bpb", "gap vs float"], body,
              "rlrrlrrr", f"Final model ({final}), quantization bits by compressor (mean of the phase 2 seeds). Round-trip bpb is non-overlapping windows; the gap is against the same "
              "weights in float. Artifact adds the code bytes counted by nanolm (models/gpt.py and quant.py).", "tab:bytes")
    fig, ax = plt.subplots(figsize=(5, 3.6))
    for comp, g in sub.groupby("compressor"):
        ax.plot(g.artifact_MB, g.gap_bpb_nonoverlap, marker="o", label=comp)
        for r in g.itertuples():
            ax.annotate(f"int{r.bits}", (r.artifact_MB, r.gap_bpb_nonoverlap), textcoords="offset points", xytext=(4, 4), fontsize=8)
    ax.axvline(spec["budget"]["artifact_mb"], color="crimson", ls="--", lw=1, label="6.5 MB")
    ax.set(xlabel="artifact size (MB)", ylabel="quantization cost (bpb)")
    ax.grid(alpha=.3)
    ax.legend(fontsize=8)
    save_fig(fig, figs / "bytes")
    plt.close(fig)


def leaderboard(spec, root, sel, res: Path, info: dict, cfg_path: Path):
    seeds = spec["phase2_seeds"]
    final = "stack" if sel["stack_members"] else "baseline"          # no member selected: the final model is the baseline
    q = get(root, "p2", final, seeds, "quant_val_bpb")
    ns = get(root, "p2", final, seeds, "val_bpb")
    fl = get(root, "p2", final, seeds, "sliding_bpb")
    art = get(root, "p2", final, seeds, "artifact_bytes")
    if len(q) < 2:
        return
    row = {"bpb_int6_roundtrip_sliding_mean": mean(q.values()), "bpb_int6_roundtrip_sliding_std": stdev(q.values()), "bpb_float_sliding_mean": mean(fl.values()), "bpb_float_nonoverlap_mean": mean(ns.values()), "final_model": final,
           "artifact_MB_mean": mean(art.values()) / 1e6, "artifact_MB_max": max(art.values()) / 1e6, "fits_budget": max(art.values()) <= spec["budget"]["artifact_mb"] * 1e6,
           "seeds": seeds, "n_seeds": len(q), "config_file": str(cfg_path.relative_to(HW4.parent)) if str(cfg_path).startswith(str(HW4.parent)) else str(cfg_path),
           "stack": sel["stack_members"] or "none (baseline)", "stack_is_override": bool(sel.get("overridden")),
           "metric_definition": "bpb after the int6+lzma round trip, sliding window stride 128, first 2,097,152 validation tokens, mean and sample std over the phase 2 seeds. "
                        "The stack was SELECTED on the float sliding bpb (bpb_float_sliding_mean); the difference between the two is the quantization cost."}
    pd.DataFrame([row]).to_csv(res / "leaderboard_row.csv", index=False)
    info["leaderboard"] = row


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args(argv)
    setup_nanolm()
    spec = load_spec(args.smoke)
    root = out_root(args.smoke)
    base = root if args.smoke else HW4
    res, figs = base / "results", base / "figures"
    res.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)
    sel = read_json(root / "select" / "selection.json")
    if sel is None:
        print("[analyze] no selection.json: phase 1 is not finished")
        return 1
    info: dict = {"environment": read_json(root / "env.json"), "smoke": args.smoke}
    cfg_path = (root / "final_stack.yaml") if args.smoke else (HW4 / "configs" / "final_stack.yaml")
    for name, fn, a in (("phase1", phase1, (spec, root, sel, res, figs, info)), ("phase2", phase2, (spec, root, sel, res, figs, info, cfg_path)),
                        ("bytes", bytes_table, (spec, root, sel, res, figs, info)), ("leaderboard", leaderboard, (spec, root, sel, res, info, cfg_path))):
        try:
            fn(*a)
        except Exception as e:                       # one broken part must not hide the others
            info.setdefault("errors", []).append(f"{name}: {type(e).__name__}: {e}")
            print(f"[analyze] {name} FAILED: {type(e).__name__}: {e}")
    (res / "hw4_summary.json").write_text(json.dumps(info, indent=1, default=str))
    print(f"[analyze] wrote {res} and {figs}" + (f" with {len(info.get('errors', []))} errors" if info.get("errors") else ""))
    return 1 if info.get("errors") else 0


if __name__ == "__main__":
    sys.exit(main())
