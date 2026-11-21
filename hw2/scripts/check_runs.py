"""Verify finished HW2 runs against what the sweep files intended.

For every finished run of a sweep it checks:
  * metrics.json exists and val_bpb is finite;
  * steps == train.max_steps and train.max_time_sec == 0 (no wall-clock cut shortened the run);
  * the config.yaml that nanolm wrote equals the config the sweep file resolves to (no stale
    results from an edited sweep reusing an old run directory);
  * device and precision are what was requested (cpu / fp32);
  * the periodic and final evals look sane (last periodic bpb within 0.5 of the final bpb);
  * tokens_seen matches steps x batch x seq_len x accum.
It also checks that runs sharing a comparison differ only in the intended keys:
  * Task 2 rows A..E differ pairwise only in the keys listed in CHAIN_ALLOWED.
  * Task 3 s256x4 stand-in (E_swiglu) matches the size sweep in every key but model.dim/n_layers/n_heads.

    python hw2/scripts/check_runs.py [--sweeps hw2_t2_recipe ...] [--smoke] [--strict]
Exit code 1 if any check fails.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from hw2_common import (PRECISION_STR, SWEEPS, config_diff, load_sweep, resolved_config, runtime_overrides,
                        setup_nanolm, sweep_name)

# Keys that may differ between consecutive rows of the Task 2 chain.
CHAIN_ALLOWED = {
    ("A_textbook", "B_rmsnorm_rope"): {"model.norm", "model.pos", "model.bias"},
    ("B_rmsnorm_rope", "C_wsd"): {"train.schedule", "train.min_lr_frac"},   # warmdown_frac=0.3 is pinned in all rows, inert under cosine
    ("C_wsd", "G1_wsd_lr3e-3"): {"train.lr", "train.embed_lr"},
    ("G1_wsd_lr3e-3", "D_muon"): {"train.optimizer"},   # matrix_lr=0.02 is pinned in all rows, inert under adamw
    ("D_muon", "E_swiglu"): {"model.mlp"},
}
SIZE_KEYS = {"model.dim", "model.n_layers", "model.n_heads"}


def check_run(r: dict, smoke: bool, device: str, precision: str, extra: list[str], fails: list, warns: list) -> None:
    m, cfg, tag = r["metrics"], r["config"], f"{r['sweep']}/{r['run']}_s{r['seed']}"
    if not math.isfinite(m.get("val_bpb", float("nan"))):
        fails.append(f"{tag}: val_bpb not finite")
    tc = cfg["train"]
    if m["steps"] != tc["max_steps"]:
        fails.append(f"{tag}: ran {m['steps']} steps, config says {tc['max_steps']}")
    if tc["max_time_sec"] != 0:
        fails.append(f"{tag}: max_time_sec={tc['max_time_sec']} (a wall-clock cap can cut the run)")
    expect_tokens = tc["max_steps"] * tc["batch_size"] * tc["seq_len"] * tc["grad_accum"]
    if m["tokens_seen"] != expect_tokens:
        fails.append(f"{tag}: tokens_seen {m['tokens_seen']} != {expect_tokens}")
    expect_prec = PRECISION_STR[precision]
    if cfg["precision"] != precision or f"precision={expect_prec}" not in str(m.get("device", "")):
        fails.append(f"{tag}: device/precision {m.get('device')} (config precision {cfg['precision']}, expected {precision})")
    if not str(m.get("device", "")).startswith(device):
        fails.append(f"{tag}: device {m.get('device')} (expected {device} for every run)")
    if cfg["device"] != device:
        fails.append(f"{tag}: config device is {cfg['device']!r}, expected {device!r}")
    ev = r["eval"]
    if len(ev) and abs(float(ev["bpb"].iloc[-1]) - m["val_bpb"]) > 0.5:
        warns.append(f"{tag}: last periodic bpb {float(ev['bpb'].iloc[-1]):.3f} vs final {m['val_bpb']:.3f}")
    if r["meta"].get("git", {}).get("dirty"):
        warns.append(f"{tag}: nanolm git dirty flag set (meta.json); record the commit in the report")
    try:
        want = resolved_config(r["sweep"], r["run"], r["seed"], smoke, extra=extra)
        diff = config_diff(want, cfg)
        if diff:
            fails.append(f"{tag}: config.yaml differs from the sweep file: {diff}")
    except KeyError as e:
        fails.append(f"{tag}: {e}")


def check_chain(runs: list[dict], fails: list) -> None:
    by = {}
    for r in runs:
        by.setdefault(r["run"], r)
    for (a, b), allowed in CHAIN_ALLOWED.items():
        if a in by and b in by:
            diff = set(config_diff(by[a]["config"], by[b]["config"]))
            if diff != allowed:
                fails.append(f"chain {a} -> {b}: differing keys {sorted(diff)} != intended {sorted(allowed)}")


def check_t1_fixes(runs: list[dict], fails: list) -> None:
    by = {}
    for r in runs:
        by.setdefault(r["run"], r)
    for fx, allowed in (("fixA_stop500", {"train.max_steps", "train.warmup_steps"}), ("fixB_drop03", {"model.dropout"})):
        if fx in by and "sp_bpe_2048" in by:
            diff = set(config_diff(by["sp_bpe_2048"]["config"], by[fx]["config"]))
            if diff != allowed:
                fails.append(f"sp_bpe_2048 -> {fx}: differing keys {sorted(diff)} != {sorted(allowed)}")


def check_complete(name: str, runs: list[dict], smoke: bool, extra: list[str], fails: list) -> None:
    from hw2_common import plan_jobs
    info, jobs = plan_jobs(name, smoke, extra=extra)
    have = {(r["run"], r["seed"]) for r in runs}
    for j in jobs:
        if (j["name"], j["seed"]) not in have:
            fails.append(f"{name}: planned run {j['name']} seed {j['seed']} has no metrics.json")


def check_scaling_vs_t2(smoke: bool, fails: list) -> None:
    t2 = {r["run"]: r for r in load_sweep("hw2_t2_recipe", smoke)}
    t3 = {r["run"]: r for r in load_sweep("hw2_t3_scaling", smoke)}
    if "E_swiglu" in t2 and "s192x4" in t3:
        diff = set(config_diff(t2["E_swiglu"]["config"], t3["s192x4"]["config"]))
        if diff != {"model.dim"}:
            fails.append(f"E_swiglu vs s192x4 should differ only in model.dim, got {sorted(diff)}")
    for need in ("iso_192x4_2000", "iso_192x8_1000"):
        if need in t3 and "s192x4" in t3:
            diff = set(config_diff(t3["s192x4"]["config"], t3[need]["config"]))
            allowed = {"iso_192x4_2000": {"train.max_steps"}, "iso_192x8_1000": {"model.n_layers"}}[need]
            if diff != allowed:
                fails.append(f"s192x4 vs {need}: differing keys {sorted(diff)} != {sorted(allowed)}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweeps", nargs="*", default=SWEEPS)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    ap.add_argument("--precision", default="fp32", choices=["fp32", "bf16", "fp16"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--strict", action="store_true", help="treat warnings as failures")
    args = ap.parse_args(argv)
    extra = runtime_overrides(args.device, args.precision)
    setup_nanolm()
    fails, warns, n = [], [], 0
    for name in args.sweeps:
        runs = load_sweep(name, args.smoke)
        n += len(runs)
        for r in runs:
            check_run(r, args.smoke, args.device, args.precision, extra, fails, warns)
        if name == "hw2_t2_recipe":
            check_chain(runs, fails)
        if name == "hw2_t1_tokenizers":
            check_t1_fixes(runs, fails)
        check_complete(name, runs, args.smoke, extra, fails)
    if "hw2_t2_recipe" in args.sweeps and "hw2_t3_scaling" in args.sweeps:
        check_scaling_vs_t2(args.smoke, fails)
    for name in args.sweeps:                         # replication criterion
        if name == "hw2_t0_replication":
            for r in load_sweep(name, args.smoke):
                from hw2_common import REPLICATION_REF_BPB, REPLICATION_TOL
                d = r["metrics"]["val_bpb"] - REPLICATION_REF_BPB
                msg = f"replication {r['run']}: val_bpb {r['metrics']['val_bpb']:.4f}, |delta| vs {REPLICATION_REF_BPB} = {abs(d):.4f}"
                (warns if args.smoke else fails if abs(d) >= REPLICATION_TOL else []).append(
                    msg + (" (smoke, not meaningful)" if args.smoke else " FAILS the pre-set tolerance"))
                if abs(d) < REPLICATION_TOL and not args.smoke:
                    print("OK  " + msg)
    print(f"checked {n} finished runs: {len(fails)} failures, {len(warns)} warnings")
    for w in warns:
        print("WARN", w)
    for f in fails:
        print("FAIL", f)
    return 1 if fails or (args.strict and warns) else 0


if __name__ == "__main__":
    sys.exit(main())
