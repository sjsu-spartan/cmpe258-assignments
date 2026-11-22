#!/usr/bin/env python3
"""Build LaTeX table fragments and number macros for HW2_Report.tex.

Reads only committed files under ../runs_cuda_fp32/results and ../runs_cuda_bf16/results
(CSV and summary.json). Writes only into ./tables/. Run from hw2/report/:

    python3 make_tables.py

Every number in the report text is a macro defined in tables/numbers.tex, so no result is typed by hand.
Consistency checks (pooled sd, thresholds, slopes, shared point) are asserted and printed.
"""
import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "tables"
OUT.mkdir(exist_ok=True)
SETS = {"F": HERE.parent / "runs_cuda_fp32" / "results", "B": HERE.parent / "runs_cuda_bf16" / "results"}
LABEL = {"F": "fp32", "B": "bf16"}
LN2 = math.log(2)

MACROS: dict[str, str] = {}
CHECKS: list[str] = []


def rd(p: Path, name: str) -> list[dict]:
    with open(p / name, newline="") as f:
        return list(csv.DictReader(f))


def fl(x: str) -> float:
    return float(x)


def num(x: float, p: int) -> str:
    return f"{x:.{p}f}"


def snum(x: float, p: int) -> str:
    """Signed number in math mode so the minus sign is a real minus."""
    return f"${x:+.{p}f}$"


def nm_tex(r: str) -> str:
    return T3_NAME[r].replace("x", TIMES)


def tt(s: str) -> str:
    return r"\cfg{" + s.replace("_", r"\_") + "}"


def macro(name: str, value: str) -> None:
    assert name.isalpha(), name
    assert name not in MACROS, name
    MACROS[name] = value


def check(msg: str, ok: bool) -> None:
    CHECKS.append(("OK   " if ok else "FAIL ") + msg)
    assert ok, msg


def seeds_str(d: dict, p: int, signed: bool = False) -> str:
    f = (lambda v: snum(v, p)) if signed else (lambda v: num(v, p))
    return f"{f(d['1337'])} / {f(d['42'])}"


# ---------------------------------------------------------------------------------------------
# load
# ---------------------------------------------------------------------------------------------
D: dict[str, dict] = {}
for k, p in SETS.items():
    d = {}
    d["t1"] = {r["run"]: r for r in rd(p, "t1_tokenizers.csv")}
    d["fix"] = rd(p, "t1_fixes.csv")
    d["t2"] = {r["run"]: r for r in rd(p, "t2_recipe.csv")}
    d["pair"] = rd(p, "t2_paired.csv")
    d["t3"] = {r["run"]: r for r in rd(p, "t3_scaling.csv")}
    d["slopes"] = rd(p, "t3_slopes.csv")
    d["sum"] = json.load(open(p / "summary.json"))
    D[k] = d

T1_ORDER = ["char", "word_2048", "word_8192", "sp_bpe_512", "sp_bpe_2048", "fixA_stop500", "fixB_drop03"]
T1_TAG = {"char": "Char", "word_2048": "WordS", "word_8192": "WordL", "sp_bpe_512": "SpS", "sp_bpe_2048": "SpL",
          "fixA_stop500": "FixA", "fixB_drop03": "FixB"}
T2_ORDER = ["A_textbook", "B_rmsnorm_rope", "C_wsd", "G1_wsd_lr3e-3", "D_muon", "E_swiglu"]
T2_TAG = {"A_textbook": "A", "B_rmsnorm_rope": "B", "C_wsd": "C", "G1_wsd_lr3e-3": "G", "D_muon": "D", "E_swiglu": "E"}
PAIR_TAG = {("A_textbook", "B_rmsnorm_rope"): "AB", ("B_rmsnorm_rope", "C_wsd"): "BC", ("C_wsd", "G1_wsd_lr3e-3"): "CG",
            ("G1_wsd_lr3e-3", "D_muon"): "GD", ("C_wsd", "D_muon"): "CD", ("D_muon", "E_swiglu"): "DE",
            ("A_textbook", "D_muon"): "AD"}
PAIR_NAME = {"AB": r"RMSNorm+RoPE+no bias (A$\to$B)", "BC": r"WSD schedule (B$\to$C)", "CG": r"lr $10^{-3}\to3\times10^{-3}$ (C$\to$G1)",
             "GD": r"Muon, matched Adam lr (G1$\to$D)", "CD": r"lr and Muon together (C$\to$D)", "DE": r"SwiGLU (D$\to$E)",
             "AD": r"total (A$\to$D)"}
SIZE_ORDER = ["s064x2", "s128x3", "s192x4", "s256x4", "s384x6"]
SIZE_TAG = dict(zip(SIZE_ORDER, ["SA", "SB", "SC", "SD", "SE"]))
SEG_TAG = ["SegA", "SegB", "SegC", "SegD"]
TIMES = r"$\times$"
T3_NAME = {"s064x2": "64x2", "s128x3": "128x3", "s192x4": "192x4", "s256x4": "256x4", "s384x6": "384x6",
           "iso_192x8_1000": "192x8, 1000 steps", "iso_192x4_2000": "192x4, 2000 steps"}

# ---------------------------------------------------------------------------------------------
# pooled sd, thresholds
# ---------------------------------------------------------------------------------------------
POOL: dict[str, float] = {}
for k in "FB":
    t2 = D[k]["t2"]
    sds = {r: fl(t2[r]["val_bpb_sd"]) for r in T2_ORDER}
    pooled = math.sqrt(sum(v * v for v in sds.values()) / len(sds))
    check(f"{LABEL[k]} pooled sd recomputed from t2_recipe.csv sds matches summary.json ({pooled:.7f} vs {D[k]['sum']['t2_pooled_sd']:.7f})",
          abs(pooled - D[k]["sum"]["t2_pooled_sd"]) < 1e-9)
    thr = {fl(r["threshold_2x_pooled_sd"]) for r in D[k]["pair"]}
    check(f"{LABEL[k]} threshold column equals 2 x pooled sd", len(thr) == 1 and abs(thr.pop() - 2 * pooled) < 1e-9)
    POOL[k] = pooled
    var = {r: v * v for r, v in sds.items()}
    macro(f"n{k}Pool", num(pooled, 5))
    macro(f"n{k}Thr", num(2 * pooled, 5))
    macro(f"n{k}GShare", num(100 * var["G1_wsd_lr3e-3"] / sum(var.values()), 0))
    ng = math.sqrt(sum(v for r, v in var.items() if r != "G1_wsd_lr3e-3") / 5)
    macro(f"n{k}PoolNoG", num(ng, 5))
    macro(f"n{k}ThrNoG", num(2 * ng, 5))
    for r in T2_ORDER:
        macro(f"n{k}{T2_TAG[r]}Mean", num(fl(t2[r]["val_bpb_mean"]), 4))
        macro(f"n{k}{T2_TAG[r]}Sd", num(sds[r], 4))
        macro(f"n{k}{T2_TAG[r]}Params", num(fl(t2[r]["params_M"]), 3))
    # hours, replication
    s = D[k]["sum"]
    macro(f"n{k}Hours", num(s["environment"]["total_train_hours"], 2))
    macro(f"n{k}Rep", num(s["replication"]["val_bpb"], 4))
    macro(f"n{k}RepD", num(s["replication"]["abs_delta"], 4))
    check(f"{LABEL[k]} replication within 0.02 of 1.879", s["replication"]["abs_delta"] < 0.02 and s["replication"]["reference"] == 1.879)
    macro(f"n{k}NRuns", str(s["environment"]["n_runs"]))

# ---------------------------------------------------------------------------------------------
# Task 1 macros and tables
# ---------------------------------------------------------------------------------------------
for k in "FB":
    t1 = D[k]["t1"]
    for r in T1_ORDER:
        row, tg = t1[r], T1_TAG[r]
        macro(f"n{k}{tg}Final", num(fl(row["final_bpb"]), 4))
        macro(f"n{k}{tg}Sd", num(fl(row["final_bpb_sd"]), 4))
        macro(f"n{k}{tg}Best", num(fl(row["best_bpb"]), 4))
        macro(f"n{k}{tg}Gap", num(fl(row["final_minus_best"]), 3))
        macro(f"n{k}{tg}Pass", num(fl(row["passes"]), 1))
        macro(f"n{k}{tg}Loss", num(fl(row["val_loss_nats_per_token"]), 3))
        macro(f"n{k}{tg}Ppl", num(fl(row["val_ppl"]), 2))
        macro(f"n{k}{tg}Step", row["best_step"].replace("/", r"\,/\,"))
        macro(f"n{k}{tg}Bpt", num(fl(row["bytes_per_token"]), 3))
        # bpb = loss / ln2 / bytes_per_token
        rec = fl(row["val_loss_nats_per_token"]) / LN2 / fl(row["bytes_per_token"])
        check(f"{LABEL[k]} {r}: bpb from loss/ln2/bytes_per_token = {rec:.4f} vs file {fl(row['final_bpb']):.4f}",
              abs(rec - fl(row["final_bpb"])) < 5e-5)
        check(f"{LABEL[k]} {r}: ppl = exp(loss)", abs(math.exp(fl(row["val_loss_nats_per_token"])) - fl(row["val_ppl"])) < 0.02 * fl(row["val_ppl"]))
    c, w, sp = t1["char"], t1["word_2048"], t1["sp_bpe_2048"]
    macro(f"n{k}LossRatioWC", num(fl(w["val_loss_nats_per_token"]) / fl(c["val_loss_nats_per_token"]), 2))
    macro(f"n{k}PplRatioWC", num(fl(w["val_ppl"]) / fl(c["val_ppl"]), 2))
    macro(f"n{k}BpbRatioWC", num(fl(w["final_bpb"]) / fl(c["final_bpb"]), 3))
    macro(f"n{k}BpbGapWC", num(fl(c["final_bpb"]) - fl(w["final_bpb"]), 4))
    macro(f"n{k}LossRatioSC", num(fl(sp["val_loss_nats_per_token"]) / fl(c["val_loss_nats_per_token"]), 2))
    macro(f"n{k}BpbRatioSC", num(fl(sp["final_bpb"]) / fl(c["final_bpb"]), 3))
    macro(f"n{k}BitsTokW", num(fl(w["val_loss_nats_per_token"]) / LN2, 3))
    # fixes
    fx = {(r["fix"], r["vs"]): r for r in D[k]["fix"]}
    fa = fx[("fixA_stop500", "baseline final (step 2000)")]
    fa5 = fx[("fixA_stop500", "baseline eval at step 500 (unannealed)")]
    fb = fx[("fixB_drop03", "baseline final (step 2000)")]
    for nm, rr in (("DxAFinal", fa), ("DxAFive", fa5), ("DxBFinal", fb)):
        macro(f"n{k}{nm}", snum(fl(rr["mean_delta_bpb"]), 4))
        ps = json.loads(rr["per_seed"])
        macro(f"n{k}{nm}Seeds", seeds_str(ps, 4, True))
    base5 = fl(t1["fixA_stop500"]["final_bpb"]) - fl(fa5["mean_delta_bpb"])
    stop_eff = base5 - fl(t1["sp_bpe_2048"]["final_bpb"])
    macro(f"n{k}BaseFive", num(base5, 4))
    macro(f"n{k}StopEff", snum(stop_eff, 4))
    check(f"{LABEL[k]} baseline step-500 eval from fixes ({base5:.4f}) equals sp_bpe_2048 best_bpb ({fl(t1['sp_bpe_2048']['best_bpb']):.4f})",
          abs(base5 - fl(t1["sp_bpe_2048"]["best_bpb"])) < 1e-6)
    check(f"{LABEL[k]} fixA total = stop effect + annealing effect",
          abs(fl(fa["mean_delta_bpb"]) - (stop_eff + fl(fa5["mean_delta_bpb"]))) < 1e-9)
    macro(f"n{k}FixBvsA", snum(fl(t1["fixB_drop03"]["final_bpb"]) - fl(t1["fixA_stop500"]["final_bpb"]), 4))
    macro(f"n{k}FixBvsChar", snum(fl(t1["fixB_drop03"]["final_bpb"]) - fl(t1["char"]["final_bpb"]), 4))
    macro(f"n{k}FixBvsWord", snum(fl(t1["fixB_drop03"]["final_bpb"]) - fl(t1["word_2048"]["final_bpb"]), 4))


def t1_table(k: str, ppl: bool = False) -> str:
    t1 = D[k]["t1"]
    cols = "lrrrrrlrr" + ("rr" if ppl else "r")
    hdr = (r"Run & Vocab & Params (M) & B/tok & Passes & Final bpb ($\pm$sd) & Best bpb & Best step & Final$-$best & Loss/tok")
    if ppl:
        hdr += r" & PPL"
    L = [rf"\begin{{tabular}}{{{cols}}}", r"\toprule", hdr + r" \\", r"\midrule"]
    for r in T1_ORDER:
        if r == "fixA_stop500":
            L.append(r"\midrule")
        x = t1[r]
        line = (f"{tt(r)} & {x['vocab']} & {fl(x['params_M']):.2f} & {fl(x['bytes_per_token']):.3f} & {fl(x['passes']):.2f} & "
                f"{fl(x['final_bpb']):.4f} $\\pm$ {fl(x['final_bpb_sd']):.4f} & {fl(x['best_bpb']):.4f} & {x['best_step']} & "
                f"{fl(x['final_minus_best']):.4f} & {fl(x['val_loss_nats_per_token']):.3f}")
        if ppl:
            line += f" & {fl(x['val_ppl']):.2f}"
        L.append(line + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L) + "\n"


(OUT / "t1_main.tex").write_text(t1_table("F", ppl=True))
(OUT / "t1_bf16.tex").write_text(t1_table("B", ppl=True))

def t1_prec_table() -> str:
    L = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
         r"Run & fp32 final & bf16 final & $|$diff$|$ & fp32 final$-$best & bf16 final$-$best & bf16 best step \\", r"\midrule"]
    for r in T1_ORDER:
        if r == "fixA_stop500":
            L.append(r"\midrule")
        a, b = D["F"]["t1"][r], D["B"]["t1"][r]
        L.append(f"{tt(r)} & {fl(a['final_bpb']):.4f} & {fl(b['final_bpb']):.4f} & {abs(fl(a['final_bpb']) - fl(b['final_bpb'])):.4f} & "
                 f"{fl(a['final_minus_best']):.4f} & {fl(b['final_minus_best']):.4f} & {b['best_step']} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L) + "\n"


(OUT / "t1_prec.tex").write_text(t1_prec_table())


def t1_fix_table() -> str:
    L = [r"\begin{tabular}{llrlrl}", r"\toprule",
         r"Fix & Compared with & fp32 mean $\Delta$ & fp32 seed 1337 / 42 & bf16 mean $\Delta$ & bf16 seed 1337 / 42 \\", r"\midrule"]
    fx = {k: {(r["fix"], r["vs"]): r for r in D[k]["fix"]} for k in "FB"}
    for (f_, v_), lab in ((("fixA_stop500", "baseline final (step 2000)"), "baseline final (step 2000)"),
                          (("fixA_stop500", "baseline eval at step 500 (unannealed)"), "baseline eval at step 500 (unannealed)"),
                          (("fixB_drop03", "baseline final (step 2000)"), "baseline final (step 2000)")):
        a, b = fx["F"][(f_, v_)], fx["B"][(f_, v_)]
        pa, pb = json.loads(a["per_seed"]), json.loads(b["per_seed"])
        L.append(f"{tt(f_)} & {lab} & {snum(fl(a['mean_delta_bpb']), 4)} & {seeds_str(pa, 4, True)} & "
                 f"{snum(fl(b['mean_delta_bpb']), 4)} & {seeds_str(pb, 4, True)} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L) + "\n"


(OUT / "t1_fixes.tex").write_text(t1_fix_table())

# ---------------------------------------------------------------------------------------------
# Task 2
# ---------------------------------------------------------------------------------------------
def pair_rows(k: str) -> dict[str, dict]:
    out = {}
    for r in D[k]["pair"]:
        tg = PAIR_TAG[(r["from"], r["to"])]
        out[tg] = r
    return out


PAIRS = {k: pair_rows(k) for k in "FB"}
for k in "FB":
    for tg, r in PAIRS[k].items():
        ps = json.loads(r["per_seed"])
        macro(f"n{k}P{tg}", snum(fl(r["mean_delta_bpb"]), 4))
        macro(f"n{k}P{tg}Seeds", seeds_str(ps, 4, True))
        macro(f"n{k}P{tg}SeedA", snum(ps["1337"], 4))
        macro(f"n{k}P{tg}SeedB", snum(ps["42"], 4))
        macro(f"n{k}P{tg}Abs", num(abs(fl(r["mean_delta_bpb"])), 4))
        macro(f"n{k}P{tg}Res", "resolved" if r["resolved"] == "True" else "not resolved")
        # recheck the rule mechanically
        v = list(ps.values())
        same = all(x < 0 for x in v) or all(x > 0 for x in v)
        res = same and abs(fl(r["mean_delta_bpb"])) > 2 * POOL[k]
        check(f"{LABEL[k]} {tg}: rule applied by hand gives {'resolved' if res else 'not resolved'}, file says resolved={r['resolved']}",
              res == (r["resolved"] == "True"))
        # mean of per-seed deltas (rounded to 4 dp in CSV) vs mean_delta
        diff = abs(sum(v) / len(v) - fl(r["mean_delta_bpb"]))
        check(f"{LABEL[k]} {tg}: mean of rounded per-seed deltas within 1e-4 of mean_delta ({diff:.2e})", diff < 1e-4)
    # rounding diff for the appendix
macro("nPairShare", num(100 * abs(fl(PAIRS["F"]["AB"]["mean_delta_bpb"])) / abs(fl(PAIRS["F"]["AD"]["mean_delta_bpb"])), 0))
macro("nBPairShare", num(100 * abs(fl(PAIRS["B"]["AB"]["mean_delta_bpb"])) / abs(fl(PAIRS["B"]["AD"]["mean_delta_bpb"])), 0))
for k in "FB":
    ad = abs(fl(PAIRS[k]["AD"]["mean_delta_bpb"]))
    macro(f"n{k}ShareCD", num(100 * abs(fl(PAIRS[k]["CD"]["mean_delta_bpb"])) / ad, 0))
    macro(f"n{k}ShareBC", num(100 * abs(fl(PAIRS[k]["BC"]["mean_delta_bpb"])) / ad, 0))
    macro(f"n{k}ShareAB", num(100 * abs(fl(PAIRS[k]["AB"]["mean_delta_bpb"])) / ad, 0))
    macro(f"n{k}ShareGDAD", num(100 * abs(fl(PAIRS[k]["GD"]["mean_delta_bpb"])) / ad, 0))
    macro(f"n{k}FixBvsBest", snum(fl(D[k]["t1"]["fixB_drop03"]["final_bpb"]) - fl(D[k]["t1"]["sp_bpe_2048"]["best_bpb"]), 4))
    cd = abs(fl(PAIRS[k]["CD"]["mean_delta_bpb"]))
    macro(f"n{k}ShareCG", num(100 * abs(fl(PAIRS[k]["CG"]["mean_delta_bpb"])) / cd, 0))
    macro(f"n{k}ShareGD", num(100 * abs(fl(PAIRS[k]["GD"]["mean_delta_bpb"])) / cd, 0))
    macro(f"n{k}DEmultiple", num(abs(fl(PAIRS[k]["DE"]["mean_delta_bpb"])) / (2 * POOL[k]), 2))
    macro(f"n{k}DEmultipleNoG", num(abs(fl(PAIRS[k]["DE"]["mean_delta_bpb"])) / (2 * float(MACROS[f"n{k}PoolNoG"])), 2))

# shared-point check: s256x4 equals E_swiglu
for k in "FB":
    check(f"{LABEL[k]} s256x4 val_bpb_mean equals E_swiglu mean",
          abs(fl(D[k]["t3"]["s256x4"]["val_bpb_mean"]) - fl(D[k]["t2"]["E_swiglu"]["val_bpb_mean"])) < 1e-12)


def t2_recipe_table(primary: str, other: str | None) -> str:
    cols = "lrrr" + ("rr" if other else "")
    hdr = rf"Row & Params (M) & {LABEL[primary]} bpb ($\pm$sd) & seed 1337 / 42"
    if other:
        hdr += rf" & {LABEL[other]} bpb ($\pm$sd) & seed 1337 / 42"
    L = [rf"\begin{{tabular}}{{{cols}}}", r"\toprule", hdr + r" \\", r"\midrule"]
    for r in T2_ORDER:
        x = D[primary]["t2"][r]
        ps = json.loads(x["per_seed"])
        line = f"{tt(r)} & {fl(x['params_M']):.3f} & {fl(x['val_bpb_mean']):.4f} $\\pm$ {fl(x['val_bpb_sd']):.4f} & {seeds_str(ps, 4)}"
        if other:
            y = D[other]["t2"][r]
            qs = json.loads(y["per_seed"])
            line += f" & {fl(y['val_bpb_mean']):.4f} $\\pm$ {fl(y['val_bpb_sd']):.4f} & {seeds_str(qs, 4)}"
        L.append(line + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L) + "\n"


(OUT / "t2_recipe.tex").write_text(t2_recipe_table("F", "B"))
(OUT / "t2_recipe_bf16.tex").write_text(t2_recipe_table("B", None))


def t2_paired_table(primary: str, other: str | None) -> str:
    cols = "lrrl" + ("rl" if other else "")
    hdr = rf"Change & {LABEL[primary]} mean $\Delta$ & seed 1337 / 42 & Status"
    if other:
        hdr += rf" & {LABEL[other]} mean $\Delta$ & Status"
    L = [rf"\begin{{tabular}}{{{cols}}}", r"\toprule", hdr + r" \\", r"\midrule"]
    for tg in ["AB", "BC", "CG", "GD", "CD", "DE", "AD"]:
        r = PAIRS[primary][tg]
        ps = json.loads(r["per_seed"])
        st = "resolved" if r["resolved"] == "True" else r"\textbf{not resolved}"
        line = f"{PAIR_NAME[tg]} & {snum(fl(r['mean_delta_bpb']), 4)} & {seeds_str(ps, 4, True)} & {st}"
        if other:
            q = PAIRS[other][tg]
            st2 = "resolved" if q["resolved"] == "True" else r"\textbf{not resolved}"
            line += f" & {snum(fl(q['mean_delta_bpb']), 4)} & {st2}"
        L.append(line + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L) + "\n"


(OUT / "t2_paired.tex").write_text(t2_paired_table("F", "B"))
(OUT / "t2_paired_bf16.tex").write_text(t2_paired_table("B", None))

# ---------------------------------------------------------------------------------------------
# Task 3: sizes, slopes, iso pair
# ---------------------------------------------------------------------------------------------
for k in "FB":
    t3 = D[k]["t3"]
    for r, x in t3.items():
        pass
    for r in SIZE_ORDER:
        macro(f"n{k}{SIZE_TAG[r]}Mean", num(fl(t3[r]["val_bpb_mean"]), 4))
        macro(f"n{k}{SIZE_TAG[r]}Sd", num(fl(t3[r]["val_bpb_sd"]), 4))
    macro(f"n{k}IsoMMean", num(fl(t3["iso_192x8_1000"]["val_bpb_mean"]), 4))
    macro(f"n{k}IsoTMean", num(fl(t3["iso_192x4_2000"]["val_bpb_mean"]), 4))

    # slopes, recomputed from t3_scaling.csv and checked against t3_slopes.csv
    sizes = [t3[r] for r in SIZE_ORDER]
    check(f"{LABEL[k]} size order by non-embedding params", all(fl(a["params_nonemb"]) < fl(b["params_nonemb"]) for a, b in zip(sizes, sizes[1:])))
    segs = []
    for i, (a, b) in enumerate(zip(sizes, sizes[1:])):
        d = fl(b["val_bpb_mean"]) - fl(a["val_bpb_mean"])
        wp = math.log10(fl(b["params_nonemb"]) / fl(a["params_nonemb"]))
        wf = math.log10(fl(b["flops_full"]) / fl(a["flops_full"]))
        srow = D[k]["slopes"][i]
        check(f"{LABEL[k]} slope seg {i}: recomputed params/FLOPs slopes match t3_slopes.csv",
              abs(d / wp - fl(srow["d_bpb_per_decade_params"])) < 1e-9 and abs(d / wf - fl(srow["d_bpb_per_decade_flops"])) < 1e-9
              and srow["from"] == a["run"] and srow["to"] == b["run"])
        segs.append({"d": d, "wp": wp, "wf": wf, "sp": d / wp, "sf": d / wf})
    sig = POOL[k]

    def band(w1: float, w2: float) -> float:
        var = (sig ** 2 / 2) * (1 / w2 ** 2 + (1 / w1 + 1 / w2) ** 2 + 1 / w1 ** 2)
        return 2 * math.sqrt(var)

    for i, sg in enumerate(segs):
        tg = SEG_TAG[i]
        macro(f"n{k}{tg}Slope", snum(sg["sp"], 3))
        macro(f"n{k}{tg}FSlope", snum(sg["sf"], 3))
        macro(f"n{k}{tg}Delta", snum(sg["d"], 4))
        sg["chg_p"] = sg["chg_f"] = sg["band_p"] = sg["band_f"] = None
        if i > 0:
            pv = segs[i - 1]
            sg["chg_p"] = sg["sp"] - pv["sp"]
            sg["chg_f"] = sg["sf"] - pv["sf"]
            sg["band_p"] = band(pv["wp"], sg["wp"])
            sg["band_f"] = band(pv["wf"], sg["wf"])
            macro(f"n{k}{tg}ChgP", snum(sg["chg_p"], 3))
            macro(f"n{k}{tg}BandP", num(sg["band_p"], 3))
            macro(f"n{k}{tg}ChgF", snum(sg["chg_f"], 3))
            macro(f"n{k}{tg}BandF", num(sg["band_f"], 3))
            macro(f"n{k}{tg}FlagP", "yes" if abs(sg["chg_p"]) > sg["band_p"] else "no")
            macro(f"n{k}{tg}FlagF", "yes" if abs(sg["chg_f"]) > sg["band_f"] else "no")
    # overall: first slope vs last slope
    wfirst, wlast = segs[0], segs[-1]
    macro(f"n{k}SlopeRatio", num(abs(segs[-1]["sp"]) / abs(segs[0]["sp"]), 2))
    macro(f"n{k}SlopeRatioF", num(abs(segs[-1]["sf"]) / abs(segs[0]["sf"]), 2))
    D[k]["segs"] = segs

    # iso pair
    iso = D[k]["sum"]["t3_iso"]
    for nm, key in (("Model", "model_arm_delta"), ("Tok", "token_arm_delta"), ("Gap", "model_minus_token")):
        macro(f"n{k}Iso{nm}", snum(iso[key]["mean"], 4))
        macro(f"n{k}Iso{nm}SeedA", snum(iso[key]["per_seed"]["1337"], 4))
        macro(f"n{k}Iso{nm}SeedB", snum(iso[key]["per_seed"]["42"], 4))
        macro(f"n{k}Iso{nm}Res", "resolved" if iso[key]["resolved"] else "not resolved")
        thr = 2 * POOL[k]
        v = list(iso[key]["per_seed"].values())
        same = all(x < 0 for x in v) or all(x > 0 for x in v)
        check(f"{LABEL[k]} iso {key}: rule by hand = {iso[key]['resolved']}", (same and abs(iso[key]["mean"]) > thr) == iso[key]["resolved"])
    m, tkn = t3["iso_192x8_1000"], t3["iso_192x4_2000"]
    fr_full = fl(m["flops_full"]) / fl(tkn["flops_full"])
    fr_bench = fl(m["flops_bench"]) / fl(tkn["flops_bench"])
    check(f"{LABEL[k]} summary flops ratio equals flops_full ratio from CSV ({fr_full:.6f})",
          abs(fr_full - iso["flops_ratio_model_vs_tokens"]) < 1e-9)
    macro(f"n{k}IsoFlopsFull", num(fr_full, 4))
    macro(f"n{k}IsoFlopsBench", num(fr_bench, 5))
    macro(f"n{k}IsoExtraFull", num(100 * (1 / fr_full - 1), 1))
    macro(f"n{k}IsoExtraBench", num(100 * (1 / fr_bench - 1), 3))
    macro(f"n{k}IsoPFModel", num(fl(m["flops_full"]) / 1e15, 3))
    macro(f"n{k}IsoPFTok", num(fl(tkn["flops_full"]) / 1e15, 3))
    macro(f"n{k}IsoTPPModel", num(fl(m["tokens_per_param"]), 1))
    macro(f"n{k}IsoTPPTok", num(fl(tkn["tokens_per_param"]), 1))
    # rough size of the FLOP mismatch in bpb, using the 192x4 -> 256x4 slope per decade of FLOPs
    slack = abs(segs[2]["sf"]) * math.log10(fl(tkn["flops_full"]) / fl(m["flops_full"]))
    macro(f"n{k}IsoSlack", num(slack, 4))
    macro(f"n{k}IsoVsSD", snum(fl(m["val_bpb_mean"]) - fl(t3["s256x4"]["val_bpb_mean"]), 4))


def t3_scaling_table(primary: str, other: str | None) -> str:
    cols = "llrrrr" + ("r" if other else "")
    hdr = rf"Run & Width$\times$layers & $N_\mathrm{{nonemb}}$ (M) & Tokens/param & PFLOP (full) & {LABEL[primary]} bpb ($\pm$sd)"
    if other:
        hdr += rf" & {LABEL[other]} bpb"
    L = [rf"\begin{{tabular}}{{{cols}}}", r"\toprule", hdr + r" \\", r"\midrule"]
    for r in SIZE_ORDER + ["iso_192x8_1000", "iso_192x4_2000"]:
        if r == "iso_192x8_1000":
            L.append(r"\midrule")
        x = D[primary]["t3"][r]
        line = (f"{tt(r)} & {nm_tex(r)} & {fl(x['params_nonemb']) / 1e6:.2f} & {fl(x['tokens_per_param']):.1f} & "
                f"{fl(x['flops_full']) / 1e15:.3f} & {fl(x['val_bpb_mean']):.4f} $\\pm$ {fl(x['val_bpb_sd']):.4f}")
        if other:
            line += f" & {fl(D[other]['t3'][r]['val_bpb_mean']):.4f}"
        L.append(line + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L) + "\n"


(OUT / "t3_scaling.tex").write_text(t3_scaling_table("F", "B"))
(OUT / "t3_scaling_bf16.tex").write_text(t3_scaling_table("B", None))


def t3_slopes_table(k: str) -> str:
    L = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
         r"Segment & $\Delta$bpb & Slope/decade params & Slope/decade FLOPs & Change in param slope & 2$\times$ band & Change above band? \\", r"\midrule"]
    for i, sg in enumerate(D[k]["segs"]):
        a, b = SIZE_ORDER[i], SIZE_ORDER[i + 1]
        seg = f"{nm_tex(a)} to {nm_tex(b)}"
        if sg["chg_p"] is None:
            tail = "n/a & n/a & n/a"
        else:
            tail = f"{snum(sg['chg_p'], 3)} & {sg['band_p']:.3f} & {'yes' if abs(sg['chg_p']) > sg['band_p'] else 'no'}"
        L.append(f"{seg} & {snum(sg['d'], 4)} & {snum(sg['sp'], 3)} & {snum(sg['sf'], 3)} & {tail} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L) + "\n"


for k in "FB":
    (OUT / f"t3_slopes_{LABEL[k]}.tex").write_text(t3_slopes_table(k))


def t3_iso_table() -> str:
    L = [r"\begin{tabular}{lrrrr}", r"\toprule",
         r"Comparison (later minus earlier) & fp32 mean $\Delta$ & fp32 seed 1337 / 42 & bf16 mean $\Delta$ & bf16 status \\", r"\midrule"]
    rows = [("2$\\times$ model: \\cfg{iso\\_192x8\\_1000} $-$ \\cfg{s192x4}", "Model"),
            ("2$\\times$ tokens: \\cfg{iso\\_192x4\\_2000} $-$ \\cfg{s192x4}", "Tok"),
            ("model arm $-$ token arm", "Gap")]
    key = {"Model": "model_arm_delta", "Tok": "token_arm_delta", "Gap": "model_minus_token"}
    for lab, nm in rows:
        f_, b_ = D["F"]["sum"]["t3_iso"][key[nm]], D["B"]["sum"]["t3_iso"][key[nm]]
        L.append(f"{lab} & {snum(f_['mean'], 4)} & {seeds_str(f_['per_seed'], 4, True)} & {snum(b_['mean'], 4)} & "
                 f"{'resolved' if b_['resolved'] else 'not resolved'} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L) + "\n"


(OUT / "t3_iso.tex").write_text(t3_iso_table())

# ---------------------------------------------------------------------------------------------
# environment table (appendix) and wall-clock
# ---------------------------------------------------------------------------------------------
def env_table() -> str:
    e = {k: D[k]["sum"]["environment"] for k in "FB"}
    rows = [("device string", lambda x: tt(x["device"].replace(" ", "~")).replace("~", " ")),
            ("precision", lambda x: tt(x["precision"])),
            ("host (container id)", lambda x: tt(x["host"])),
            ("torch", lambda x: tt(x["torch"])),
            ("python", lambda x: tt(x["python"])),
            ("platform", lambda x: tt(x["platform"])),
            ("git commit field", lambda x: tt(x["git"]["commit"][:7]) + r" (\cfg{" + x["git"]["source"].replace("_", r"\_") + "})"),
            ("total train hours", lambda x: f"{x['total_train_hours']:.4f}"),
            ("runs", lambda x: str(x["n_runs"]))]
    L = [r"\begin{tabular}{lll}", r"\toprule", r"Key in \cfg{environment} & fp32 set & bf16 set \\", r"\midrule"]
    for name, fn in rows:
        L.append(f"{name} & {fn(e['F'])} & {fn(e['B'])} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L) + "\n"


(OUT / "env.tex").write_text(env_table())
for k in "FB":
    e = D[k]["sum"]["environment"]
    macro(f"n{k}Torch", e["torch"])
    macro(f"n{k}Py", e["python"])
    macro(f"n{k}Commit", e["git"]["commit"][:7])

# ---------------------------------------------------------------------------------------------
# cross-precision observations
# ---------------------------------------------------------------------------------------------
same_rows = []
for r in T2_ORDER:
    a, b = json.loads(D["F"]["t2"][r]["per_seed"]), json.loads(D["B"]["t2"][r]["per_seed"])
    if a == b:
        same_rows.append(T2_TAG[r])
macro("nSameRows", ", ".join(same_rows))
check("rows with identical per-seed values (4 dp) across precision sets are A and C", same_rows == ["A", "C"])
macro("nCharGapPrec", num(fl(D["F"]["t1"]["char"]["final_bpb"]) - fl(D["B"]["t1"]["char"]["final_bpb"]), 4))
maxdiff = max(abs(fl(D["F"]["t2"][r]["val_bpb_mean"]) - fl(D["B"]["t2"][r]["val_bpb_mean"])) for r in T2_ORDER)
macro("nMaxRowGapPrec", num(maxdiff, 4))
macro("nRepGapPrec", num(abs(D["F"]["sum"]["replication"]["val_bpb"] - D["B"]["sum"]["replication"]["val_bpb"]), 4))
# flags identical across sets
flags_same = all(PAIRS["F"][t]["resolved"] == PAIRS["B"][t]["resolved"] for t in PAIRS["F"]) and all(
    D["F"]["sum"]["t3_iso"][x]["resolved"] == D["B"]["sum"]["t3_iso"][x]["resolved"] for x in ("model_arm_delta", "token_arm_delta", "model_minus_token"))
check("resolved flags identical across precision sets (Task 2 pairs and iso arms)", flags_same)

gaps = {r: abs(fl(D["F"]["t1"][r]["final_bpb"]) - fl(D["B"]["t1"][r]["final_bpb"])) for r in T1_ORDER}
for r, g in gaps.items():
    macro(f"nPrecGap{T1_TAG[r]}", num(g, 4))
macro("nPrecGapMaxTask", num(max(gaps.values()), 4))
macro("nPrecGapMinTask", num(min(gaps.values()), 4))
# rounding comparison for the appendix: mean delta recomputed from rounded per-seed values
mx = 0.0
for k in "FB":
    for tg, r in PAIRS[k].items():
        v = list(json.loads(r["per_seed"]).values())
        mx = max(mx, abs(sum(v) / len(v) - fl(r["mean_delta_bpb"])))
macro("nRoundMaxPlain", f"{mx:.1e}")

# ---------------------------------------------------------------------------------------------
# write macros
# ---------------------------------------------------------------------------------------------
with open(OUT / "numbers.tex", "w") as f:
    f.write("% Generated by make_tables.py from committed CSV and summary.json files. Do not edit.\n")
    for n, v in sorted(MACROS.items()):
        f.write(f"\\newcommand{{\\{n}}}{{{v}\\xspace}}\n")

print("\n".join(CHECKS))
print(f"{len(MACROS)} macros, {len(list(OUT.glob('*.tex')))} fragments written to {OUT}")
