"""Verify finished HW3 jobs against what the spec intended. Exit 1 on any failure.

    python hw3/scripts/check_runs.py [--smoke]

Checks (each one exists because the failure would otherwise produce a plausible-looking wrong number):
  * every planned job has a DONE marker and the expected output files (nothing silently missing);
  * env.json: one device, one dtype, one GPU for the whole output tree;
  * fine-tuning jobs (bpb, sft, dpo): metrics.json has the weight dtype and device the run was asked for,
    config.yaml matches the spec (model, lora rank and alpha = 2 x rank, steps, n_val, no time cap, dpo beta),
    trained steps == planned steps, and the loss is finite;
  * the SFT held-out set is identical across ranks and seeds (n_val equal) and the DPO one across betas and seeds;
  * lm_eval jobs: the results file records the dtype in model_args, n-samples effective > 0, per-item samples exist,
    GSM8K ran only on models the spec allows, and (adapter jobs) the adapter directory exists and was loaded;
  * adapter effect: the tax jobs' per-item results must differ from the base on at least one item, otherwise the
    adapter was probably not applied (a silent failure mode of lm_eval's peft argument);
  * crosscheck: the two scorers use the same items (same count) and the self-check against nanolm's mc_accuracy matched;
  * the benchmark seed, limit and shot count recorded in each lm_eval result match the spec;
  * a tax job loaded exactly its own SFT adapter (path, rank and alpha read from adapter_config.json);
  * models the spec excludes from a task group have no output for it;
  * probe jobs recorded the expected adapter (or none) and the spec's prompt count and token cap.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).parent))
from hw3_common import (COURSE, dtype_name, item_vector, load_spec, mmlu_item_vector, out_root, read_json,  # noqa: E402
                        read_results, read_samples, setup_nanolm)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--only", nargs="*", default=None, help="check only these stages (a partial run)")
    args = ap.parse_args(argv)
    setup_nanolm()
    import run_hw3
    spec = load_spec(args.smoke)
    root = out_root(args.smoke)
    env = read_json(root / "env.json")
    fails, warns = [], []
    if env is None:
        print("FAIL no env.json: nothing has been run in", root)
        return 1
    device, dtype = env["device"], env["dtype"]
    jobs = run_hw3.plan(spec, root, device, dtype, args.smoke, args.only)
    for j in jobs:
        if not j.done:
            fails.append(f"{j.id}: not finished, or stale (a prerequisite was re-run after it)")
    done = [j for j in jobs if j.done]

    def cfg_of(j):
        p = j.out / "run" / "config.yaml"
        return yaml.safe_load(p.read_text()) if p.exists() else None

    sft_n_val, dpo_n_val = set(), set()
    for j in done:
        if j.stage == "bpb" and j.key.endswith("/docs"):          # per-document bpb job: must match the library total
            b = read_json(j.out / "bpb_docs.json")
            if b is None:
                fails.append(f"{j.id}: no bpb_docs.json")
                continue
            sm = b["summary"]
            if not sm.get("matches_library", False):
                fails.append(f"{j.id}: per-document total {sm['total_bpb']:.6f} differs from the library's val_bpb "
                             f"{sm.get('library_val_bpb')} (relative {sm.get('relative_difference')})")
            if sm["dtype"] != dtype or sm["device"] != device or sm["docs"] != spec["bpb"]["docs"] and not args.smoke:
                fails.append(f"{j.id}: device/dtype/docs {sm['device']}/{sm['dtype']}/{sm['docs']} != {device}/{dtype}/{spec['bpb']['docs']}")
            continue
        if j.stage in ("bpb", "sft", "dpo"):
            m = read_json(j.out / "run" / "metrics.json")
            c = cfg_of(j)
            if m is None or c is None:
                fails.append(f"{j.id}: missing metrics.json or config.yaml")
                continue
            want = {"bf16": "bfloat16", "fp32": "float32", "fp16": "float16"}[dtype]
            if m.get("dtype") != want:
                fails.append(f"{j.id}: weights were {m.get('dtype')}, run asked for {want}")
            if not str(m.get("device", "")).startswith(device):
                fails.append(f"{j.id}: device {m.get('device')} but the run asked for {device}")
            if c["device"] != device or c["model"]["dtype"] != dtype:
                fails.append(f"{j.id}: config device/dtype {c['device']}/{c['model']['dtype']} != {device}/{dtype}")
            if j.stage == "bpb":
                import math
                if not math.isfinite(m.get("val_bpb", float("nan"))):
                    fails.append(f"{j.id}: val_bpb not finite")
                if m.get("eval_docs") != spec["bpb"]["docs"] and not args.smoke:
                    fails.append(f"{j.id}: scored {m.get('eval_docs')} docs, spec says {spec['bpb']['docs']}")
                continue
            sp = spec[j.stage]
            if c["train"]["max_time_sec"] != 0:
                fails.append(f"{j.id}: max_time_sec={c['train']['max_time_sec']} (a wall-clock cap can cut the run)")
            if m["steps"] != sp["steps"]:
                fails.append(f"{j.id}: ran {m['steps']} steps, spec says {sp['steps']}")
            if c["model"]["name"] != sp["model"]:
                fails.append(f"{j.id}: model {c['model']['name']} != spec {sp['model']}")
            if j.stage == "sft":
                r = int(j.key.split("_")[0][1:])
                if c["model"]["lora_r"] != r or c["model"]["lora_alpha"] != sp["alpha_per_rank"] * r:
                    fails.append(f"{j.id}: lora r/alpha {c['model']['lora_r']}/{c['model']['lora_alpha']} != {r}/{sp['alpha_per_rank'] * r}")
                sft_n_val.add(m["n_val_examples"])
            else:
                b = float(j.key.split("_")[0][1:])
                if abs(c["train"]["dpo_beta"] - b) > 1e-12:
                    fails.append(f"{j.id}: dpo_beta {c['train']['dpo_beta']} != {b}")
                dpo_n_val.add(m["n_val_examples"])
            if not (j.out / "run" / "adapter" / "adapter_config.json").exists():
                fails.append(f"{j.id}: no saved adapter")
            for k in ("after_val_response_nll", "after_val_reward_acc"):
                if k in m and m[k] != m[k]:
                    fails.append(f"{j.id}: {k} is NaN")
            if m["n_val_examples"] != sp["n_val"]:
                warns.append(f"{j.id}: {m['n_val_examples']} held-out examples instead of the requested {sp['n_val']} (data filter)")
        elif j.stage in ("bench", "tax") or (j.stage == "crosscheck" and j.key.endswith("lm_eval")):
            res = read_results(j.out)
            if res is None:
                fails.append(f"{j.id}: no lm_eval results file")
                continue
            margs = res.get("config", {}).get("model_args", {})
            if isinstance(margs, str):                              # older lm_eval versions store the CLI string
                margs = dict(kv.split("=", 1) for kv in margs.split(",") if "=" in kv)
            if str(margs.get("dtype")) != dtype_name(dtype):
                fails.append(f"{j.id}: lm_eval model_args dtype is {margs.get('dtype')!r}, run asked for {dtype_name(dtype)!r}")
            if res.get("config", {}).get("device") not in (None, device) and not str(res["config"]["device"]).startswith(device):
                fails.append(f"{j.id}: lm_eval device {res['config']['device']!r} != {device!r}")
            if j.stage == "tax":
                adapter = Path(str(margs.get("peft", "")))
                rk, sd = j.key.split("/")[0].split("_")            # "r16_s1337"
                rank = int(rk[1:])
                expected = root / "sft" / f"{rk}_{sd}" / "run" / "adapter"
                if not margs.get("peft"):
                    fails.append(f"{j.id}: tax job has no peft entry in model_args (adapter not requested)")
                elif adapter.resolve() != expected.resolve():
                    fails.append(f"{j.id}: lm_eval loaded adapter {adapter}, expected {expected}")
                elif not (adapter / "adapter_config.json").exists():
                    fails.append(f"{j.id}: adapter {adapter} has no adapter_config.json")
                else:
                    ac = json.loads((adapter / "adapter_config.json").read_text())
                    if ac.get("r") != rank or ac.get("lora_alpha") != spec["sft"]["alpha_per_rank"] * rank:
                        fails.append(f"{j.id}: adapter_config r/alpha {ac.get('r')}/{ac.get('lora_alpha')} != {rank}/{spec['sft']['alpha_per_rank'] * rank}")
            # benchmark seed, limits and shot count must equal the spec (a quiet edit of a limit changes n)
            rc_ = res.get("config", {})
            grp = j.key.split("/")[-1]
            g = spec["bench"]["groups"].get(grp) or spec["bench"].get("extra_groups", {}).get(grp)
            if j.stage in ("bench", "tax") and g:
                if rc_.get("random_seed") != spec["bench"]["seed"]:
                    fails.append(f"{j.id}: lm_eval seed {rc_.get('random_seed')} != spec {spec['bench']['seed']}")
                if rc_.get("limit") is not None and int(rc_["limit"]) != g["limit"]:
                    fails.append(f"{j.id}: lm_eval limit {rc_.get('limit')} != spec {g['limit']}")
                for t in g["tasks"]:
                    ns = res.get("n-shot", {}).get(t)
                    if ns is not None and int(ns) != g["num_fewshot"]:
                        fails.append(f"{j.id}: {t} ran {ns}-shot, spec says {g['num_fewshot']}")
            elif margs.get("peft"):
                fails.append(f"{j.id}: a base-model job unexpectedly loaded an adapter: {margs.get('peft')}")
            if not any(j.out.rglob("samples_*.jsonl")):
                fails.append(f"{j.id}: no per-item samples (--log_samples missing); paired statistics impossible")
            for task, ns in res.get("n-samples", {}).items():
                if ns["effective"] <= 0:
                    fails.append(f"{j.id}: {task} has no scored items")

        elif j.stage == "crosscheck":
            sa = read_json(j.out / "score_arc.json")
            if sa is None:
                fails.append(f"{j.id}: no score_arc.json")
                continue
            if not sa["selfcheck"]["match"]:
                fails.append(f"{j.id}: our scorer disagrees with nanolm mc_accuracy on the self-check items")
            if sa["n"] != spec["crosscheck"]["limit"]:
                fails.append(f"{j.id}: scored {sa['n']} items, spec says {spec['crosscheck']['limit']}")
            if sa["dtype"] != dtype or sa["device"] != device:
                fails.append(f"{j.id}: device/dtype {sa['device']}/{sa['dtype']} != {device}/{dtype}")
        elif j.stage == "perex":
            pe = read_json(j.out / "per_example.json")
            if pe is None:
                fails.append(f"{j.id}: no per_example.json")
            else:
                sm = pe["summary"]
                if not sm["selfcheck_ok"]:
                    fails.append(f"{j.id}: per-example totals do not reproduce the run's metrics.json: {sm['selfcheck']}")
                want_n = spec["sft"]["n_val"] if j.key.startswith("sft") else spec["dpo"]["n_val"]
                if sm["n"] != want_n and not args.smoke:
                    warns.append(f"{j.id}: {sm['n']} per-example records instead of the requested {want_n}")
                if sm["dtype"] != dtype:
                    fails.append(f"{j.id}: dtype {sm['dtype']} != {dtype}")
        elif j.stage == "probe":
            s = read_json(j.out / "probe_summary.json")
            if s is None:
                fails.append(f"{j.id}: no probe_summary.json")
            elif s["dtype"] != dtype or s["device"] != device:
                fails.append(f"{j.id}: device/dtype {s['device']}/{s['dtype']} != {device}/{dtype}")
            else:
                want = j.cmd[j.cmd.index("--adapter") + 1] if "--adapter" in j.cmd else None
                if s.get("adapter") != want:
                    fails.append(f"{j.id}: probe adapter is {s.get('adapter')!r}, expected {want!r}")
                p = spec["probe"]
                if s["n_prompts"] != p["n_prompts"] or s["max_new_tokens"] != p["max_new_tokens"]:
                    fails.append(f"{j.id}: probe used {s['n_prompts']} prompts and {s['max_new_tokens']} new tokens, spec says "
                                 f"{p['n_prompts']} and {p['max_new_tokens']}")
    for mk, m in spec["models"].items():                       # models the spec excludes from a group must have no output for it
        for gname in (m.get("skip_groups") or []):
            if (root / "bench" / mk / gname).exists():
                fails.append(f"bench/{mk}/{gname}: output exists for a group the spec excludes for this model")
    if len(sft_n_val) > 1:
        fails.append(f"SFT held-out size differs across runs: {sorted(sft_n_val)}")
    if len(dpo_n_val) > 1:
        fails.append(f"DPO held-out size differs across runs: {sorted(dpo_n_val)}")

    # the adapter must change at least one item against the base, per tax job and task group
    for j in done:
        if j.stage != "tax":
            continue
        gname = j.key.split("/")[1]
        base = root / "bench" / spec["sft"]["base_key"] / gname
        if not (base / "DONE").exists():
            continue
        for task in spec["bench"]["groups"][gname]["tasks"]:
            if task == "mmlu":
                a, b = mmlu_item_vector(base), mmlu_item_vector(j.out)
            else:
                metric = "exact_match" if task == "gsm8k" else "acc"
                fl = "flexible-extract" if task == "gsm8k" else None
                a = item_vector(read_samples(base, task), metric, fl)
                b = item_vector(read_samples(j.out, task), metric, fl)
            shared = set(a) & set(b)
            if not shared:
                fails.append(f"{j.id}/{task}: no shared items with the base run (different limit or seed?)")
            elif len(shared) != len(a) or len(shared) != len(b):
                fails.append(f"{j.id}/{task}: item sets differ from the base ({len(a)} vs {len(b)} vs shared {len(shared)})")
            elif all(a[i] == b[i] for i in shared) and not args.smoke:
                fails.append(f"{j.id}/{task}: adapter run identical to the base on all {len(shared)} items, so the adapter was most likely not applied")

    # crosscheck: lm_eval and our scorer must score the same number of items
    for mk in spec["crosscheck"]["models"]:
        r = read_results(root / "crosscheck" / mk / "lm_eval")
        sa = read_json(root / "crosscheck" / mk / "ours" / "score_arc.json")
        if r and sa and r["n-samples"]["arc_easy"]["effective"] != sa["n"]:
            fails.append(f"crosscheck/{mk}: lm_eval scored {r['n-samples']['arc_easy']['effective']} items, ours {sa['n']}")

    print(f"checked {len(done)}/{len(jobs)} finished jobs on device={device} dtype={dtype}"
          f"{' gpu=' + str(env.get('gpu')) if env.get('gpu') else ''}: {len(fails)} failures, {len(warns)} warnings")
    for w in warns:
        print("WARN", w)
    for f in fails:
        print("FAIL", f)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
