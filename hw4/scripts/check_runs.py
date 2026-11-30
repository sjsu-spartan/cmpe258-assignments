"""Verify finished HW4 jobs against the spec. Exit 1 on any failure.

    python hw4/scripts/check_runs.py [--smoke] [--device cuda] [--only p1 select p2 compress]

Each check exists because the failure would produce a plausible but wrong number:
  * every planned job has a DONE marker and is not stale (a prerequisite was re-run after it);
  * env.json: one device and GPU for the whole tree; the spec and the library files have the hashes of the first run;
  * every run: steps == spec steps, no wall-clock cap, tokens <= 41M, device and precision as asked, finite bpb, int6 artifact present;
  * every run's config.yaml equals what the spec resolves to, and an arm differs from the baseline ONLY in its own keys
    (the stack differs from the baseline in the union of its members' keys; leave-one-out in that union minus one member's);
  * code_bytes identical in all runs (one library state), and artifact = model bytes + code bytes;
  * the validation shard is not in the training pattern, and the sampler is sequential (the data stream is shared by all seeds);
  * phase 1 and phase 2 seeds are disjoint, and phase 2 baselines exist for every phase 2 seed;
  * the paired designs really share their initialisation with the baseline (the unpaired ones are not treated as paired);
  * the stack recorded in selection.json is what the rule picks from the phase 1 numbers, or is marked as an override; only technique arms can be members;
  * phase 1 and phase 2 each ran exactly the spec's seeds; every run scored the spec's number of validation tokens;
  * compress jobs read the checkpoint of the right run, and cover the bits and compressors of the spec.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).parent))
import hw4_stats as S  # noqa: E402
from hw4_common import (arm_overrides, config_diff, flatten, library_hashes, load_spec, out_root, paired_init, read_json,  # noqa: E402
                        resolved_config, run_metrics, setup_nanolm, spec_hash)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--device", default=None)
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args(argv)
    setup_nanolm()
    import run_hw4
    spec = load_spec(args.smoke)
    root = out_root(args.smoke)
    env = read_json(root / "env.json")
    fails, warns = [], []
    if env is None:
        print("FAIL no env.json: nothing has been run in", root)
        return 1
    device = args.device or env["device"]
    sel = read_json(root / "select" / "selection.json")
    override = sel["override_requested"] if sel and sel.get("override_requested") else (spec.get("smoke_stack") if args.smoke else None)
    jobs = run_hw4.plan(spec, root, device, args.smoke, args.only, override)
    for j in jobs:
        if not j.done:
            fails.append(f"{j.id}: not finished, or stale (a prerequisite was re-run after it)")
    done = [j for j in jobs if j.done]

    # ---- the spec must score compress and the runs on the same validation text
    if spec["compress"]["eval_tokens"] != spec["common"]["eval.final_eval_tokens"]:
        fails.append(f"spec: compress.eval_tokens {spec['compress']['eval_tokens']} != eval.final_eval_tokens {spec['common']['eval.final_eval_tokens']}; "
                     f"the compress cross-check would compare different text")
    if spec["compress"]["strides"][0] != 0 or spec["common"]["eval.sliding_stride"] not in spec["compress"]["strides"]:
        fails.append("spec: compress.strides must start with 0 and contain eval.sliding_stride")

    # ---- environment
    if env.get("device") != device:
        fails.append(f"env.json device {env.get('device')} != {device}")
    if env.get("spec_sha256") != spec_hash():
        fails.append("the spec file changed since the first run (hash differs from env.json)")
    now = library_hashes()
    for f, h in env.get("library_sha256", {}).items():
        if now.get(f) != h:
            fails.append(f"library file {f} changed since the first run")

    # ---- training runs
    base_over = spec["arms"][spec["baseline"]]["overrides"]
    code_bytes_seen, seeds1, seeds2 = set(), set(), set()
    metrics_by = {}
    for j in done:
        if j.stage not in ("p1", "p2"):
            continue
        m = run_metrics(j.out)
        cpath = j.out / "run" / "config.yaml"
        if m is None or not cpath.exists():
            fails.append(f"{j.id}: missing metrics.json or config.yaml")
            continue
        cfg = yaml.safe_load(cpath.read_text())
        metrics_by[j.id] = m
        (seeds1 if j.stage == "p1" else seeds2).add(m["seed"])
        if m["seed"] != j.meta["seed"] or cfg["seed"] != j.meta["seed"]:
            fails.append(f"{j.id}: ran with seed {m['seed']} (config {cfg['seed']}), the job name says {j.meta['seed']}")
        if not (m["val_tokens"] == m["sliding_tokens"] == spec["common"]["eval.final_eval_tokens"]) and not args.smoke:
            fails.append(f"{j.id}: scored val {m['val_tokens']:,} / sliding {m['sliding_tokens']:,} tokens, spec says {spec['common']['eval.final_eval_tokens']:,}")
        tc = cfg["train"]
        if m["steps"] != spec["common"]["train.max_steps"] or tc["max_steps"] != m["steps"]:
            fails.append(f"{j.id}: ran {m['steps']} steps, spec says {spec['common']['train.max_steps']}")
        if tc["max_time_sec"] != 0:
            fails.append(f"{j.id}: wall-clock cap {tc['max_time_sec']} s set: a slow run would be cut short")
        if m["tokens_seen"] > spec["budget"]["tokens_max"]:
            fails.append(f"{j.id}: {m['tokens_seen']:,} tokens exceed the {spec['budget']['tokens_max']:,} budget")
        if not str(m["device"]).startswith(device.split(":")[0]) or cfg["device"] != device:
            fails.append(f"{j.id}: device {m['device']} / config {cfg['device']} != {device}")
        if cfg["precision"] != "fp32":
            fails.append(f"{j.id}: precision {cfg['precision']} != fp32")
        for k in ("val_bpb", "sliding_bpb", "quant_val_bpb"):
            if not math.isfinite(m.get(k, float("nan"))):
                fails.append(f"{j.id}: {k} missing or not finite")
        if m.get("quant_bits") != spec["common"]["export.quant_bits"]:
            fails.append(f"{j.id}: exported at {m.get('quant_bits')} bits, spec says {spec['common']['export.quant_bits']}")
        if m.get("artifact_bytes") != m.get("model_bytes", 0) + m.get("code_bytes", 0):
            fails.append(f"{j.id}: artifact_bytes != model_bytes + code_bytes")
        code_bytes_seen.add(m.get("code_bytes"))
        if cfg["data"]["sampler"] != "sequential":
            fails.append(f"{j.id}: sampler {cfg['data']['sampler']} (the shared-data-stream statement in the plan needs sequential)")
        if "val" in cfg["data"]["train_pattern"]:
            fails.append(f"{j.id}: validation shard matches the training pattern {cfg['data']['train_pattern']}")
        # config equals what the spec resolves to
        arm = j.meta["arm"]
        if j.stage == "p1":
            want_over = spec["arms"][arm]["overrides"]
        elif arm == "baseline":
            want_over = base_over
        elif arm == "stack":
            want_over = arm_overrides(spec, sel["stack_members"]) if sel else {}
            if sel and not sel["stack_members"]:
                fails.append(f"{j.id}: a stack run exists but the selection has no members")
        else:
            lo = arm[len("loo_"):]
            want_over = arm_overrides(spec, [x for x in sel["stack_members"] if x != lo]) if sel else {}
        extra = {"train.save_checkpoint": True} if j.meta.get("checkpoint") else {}
        want = resolved_config(spec, want_over, extra)
        d = config_diff(want, cfg)
        if d:
            fails.append(f"{j.id}: config.yaml differs from the spec: {d}")
        # an arm differs from the baseline only in its own keys
        diff_base = set(config_diff(resolved_config(spec, base_over, {"train.save_checkpoint": cfg["train"]["save_checkpoint"]}), cfg))
        own = {k.replace("model.", "model.") for k in want_over}
        own = {k for k in own}
        if not diff_base <= own:
            fails.append(f"{j.id}: differs from the baseline in keys outside its own overrides: {sorted(diff_base - own)}")
        if j.stage == "p2" and j.meta.get("checkpoint") and not (j.out / "run" / "model.pt").exists():
            fails.append(f"{j.id}: no model.pt checkpoint (nanolm.compress needs it)")
    if len(code_bytes_seen) > 1:
        fails.append(f"code_bytes differ across runs {sorted(code_bytes_seen)}: the library changed during the study")
    if seeds1 and seeds1 != set(spec["phase1_seeds"]):
        fails.append(f"phase 1 ran seeds {sorted(seeds1)}, spec says {sorted(spec['phase1_seeds'])}")
    if seeds2 and seeds2 != set(spec["phase2_seeds"]):
        fails.append(f"phase 2 ran seeds {sorted(seeds2)}, spec says {sorted(spec['phase2_seeds'])}")
    if seeds1 & seeds2:
        fails.append(f"phase 1 and phase 2 share seeds {sorted(seeds1 & seeds2)}")

    # ---- the stack
    if any(j.stage == "select" and j.done for j in jobs):
        if sel is None:
            fails.append("select job done but selection.json missing")
        else:
            try:
                dm, om = spec["decision_metric"], spec["other_metric"]
                from select_stack import collect
                metric, other, art = collect(root, spec, dm), collect(root, spec, om), collect(root, spec, "artifact_bytes")
                flags = {a: bool(paired_init(spec, base_over, spec["arms"][a]["overrides"])) for a in spec["arms"] if a != spec["baseline"]}
                again = S.select_stack(spec, metric, other, art, flags, spec["budget"]["artifact_mb"] * 1e6)
                if again["members"] != sel["rule_members"]:
                    fails.append(f"selection.json rule members {sel['rule_members']} != the rule applied to the phase 1 results {again['members']}")
                if sel["stack_members"] != sel["rule_members"] and not sel.get("overridden"):
                    fails.append("stack members differ from the rule but the selection is not marked as an override")
                bad_roles = [m for m in sel["stack_members"] if spec["arms"].get(m, {}).get("role") != "technique"]
                if bad_roles:
                    fails.append(f"stack members {bad_roles} are not technique arms")
                if not sel["stack_members"]:
                    warns.append("the rule selected NO technique: the final model is the fresh baseline (a measured negative result); the report must say so")
                elif len(sel["stack_members"]) == 1:
                    warns.append("the stack has ONE member: there is no leave-one-out and no additivity statement; the report must say so")
                if sel.get("overridden"):
                    warns.append(f"the stack {sel['stack_members']} is a student OVERRIDE of the rule's {sel['rule_members']}; the report must say so")
            except SystemExit as e:
                fails.append(f"cannot re-derive the selection: {e}")
            for a, spec_a in spec["arms"].items():
                if a != spec["baseline"] and sel["arms"].get(a, {}).get("paired") != bool(spec_a.get("paired")):
                    fails.append(f"arm {a}: spec paired={spec_a.get('paired')} but the selection used paired={sel['arms'].get(a, {}).get('paired')}")

    # ---- compress
    for j in done:
        if j.stage != "compress":
            continue
        cj = read_json(root / "p2" / j.key / "run" / "compress.json")          # nanolm.compress writes it next to the checkpoint
        if cj is None:
            fails.append(f"{j.id}: no compress.json next to the checkpoint")
            continue
        got = {(q["bits"], q["compressor"]) for q in cj["quant"]}
        want = {(b, c_) for b in spec["compress"]["bits"] for c_ in spec["compress"]["compressors"]}
        if got != want:
            fails.append(f"{j.id}: compress covers {sorted(got)}, spec asks for {sorted(want)}")
        if {x["stride"] for x in cj["stride"]} != set(spec["compress"]["strides"]):
            fails.append(f"{j.id}: compress strides {[x['stride'] for x in cj['stride']]} != spec {spec['compress']['strides']}")
        tm = run_metrics(root / "p2" / j.key)
        if tm is not None:
            s0 = [x["bpb"] for x in cj["stride"] if x["stride"] == 0]
            if s0 and abs(s0[0] - tm["val_bpb"]) > 1e-3:
                fails.append(f"{j.id}: compress stride-0 bpb {s0[0]:.5f} != the run's val_bpb {tm['val_bpb']:.5f}: it did not load the same weights")

    print(f"checked {len(done)}/{len(jobs)} finished jobs on device={device}"
          f"{' gpu=' + str(env.get('gpu')) if env.get('gpu') else ''}: {len(fails)} failures, {len(warns)} warnings")
    for w in warns:
        print("WARN", w)
    for f in fails:
        print("FAIL", f)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
