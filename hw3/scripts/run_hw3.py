"""One-command driver for HW3 tasks 1 to 5. Resumable, one job at a time, every job a separate process.

    python hw3/scripts/run_hw3.py --smoke                       # tiny random models, a few minutes, CPU
    python hw3/scripts/run_hw3.py --device cuda --dtype fp32 --dry-run
    python hw3/scripts/run_hw3.py --device cuda --dtype fp32    # the real run (on the RunPod pod)
    python hw3/scripts/run_hw3.py --device cuda --dtype fp32 --only bpb bench crosscheck

Stages and jobs (a job is skipped when its DONE marker exists; a failed job is retried once):
  arch       task 5, reads three config.json files (no weights)
  bpb        task 1a, nanolm.finetune eval_bpb per model
  bench      task 1b, lm_eval per (model, task group) with --log_samples; plus the 5-shot MMLU control
  crosscheck task 2, score_arc.py (our scorer, char and token normalization) and an lm_eval run of the same 300 items
  sft        task 3, nanolm.finetune per (rank, seed); lora_alpha = 2 x rank
  tax        task 3, lm_eval of base+adapter on the task-1 benchmarks (paired against the base run), per spec tax map
  dpo        task 4, nanolm.finetune per (beta, seed)
  perex      per-example SFT NLL and per-pair DPO log-probs from the saved adapters (paired standard errors)
  probe      qualitative counts: greedy answers to 24 fixed prompts for the base, SFT and DPO models

The device and weight dtype come from --device and --dtype. They are written to env.json on the first run and a
resume with different values is refused, so a comparison never mixes devices or dtypes.
Every job's output directory is wiped before the job starts, because lm_eval-style results files would otherwise be
mistaken for finished work. Library code under nanolm_course/nanolm is never edited.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from hw3_common import (COURSE, HW3, dtype_name, find_results, load_spec, out_root, read_json, setup_nanolm,  # noqa: E402
                        write_json, ft_dtype)

STAGES = ["arch", "bpb", "bench", "crosscheck", "sft", "tax", "dpo", "perex", "probe"]
PY = sys.executable


def lm_eval_cmd(hf: str, dtype: str, device: str, tasks: list[str], fewshot: int, limit: int, bs: int,
                outdir: Path, seed: int, peft: str = "", log_samples: bool = True) -> list[str]:
    margs = f"pretrained={hf},dtype={dtype_name(dtype)}" + (f",peft={peft}" if peft else "")
    cmd = [PY, "-m", "lm_eval", "--model", "hf", "--model_args", margs, "--tasks", ",".join(tasks),
           "--batch_size", str(bs), "--output_path", str(outdir), "--seed", str(seed), "--device", device,
           "--num_fewshot", str(fewshot)]
    if limit:
        cmd += ["--limit", str(limit)]
    if log_samples:
        cmd += ["--log_samples"]
    return cmd


def ft_cmd(config: str, overrides: list[str]) -> list[str]:
    return [PY, "-m", "nanolm.finetune", "-c", f"nanolm/configs/{config}", *overrides]


class Job:
    """`needs` holds the output directories of prerequisite jobs. They are checked on disk (DONE marker), so
    `--only tax` works after an earlier full run. A dependent's DONE stores the stamp of every prerequisite it was
    built from; if a prerequisite was re-run since, the dependent counts as not done (stale) and is re-run."""

    def __init__(self, stage: str, key: str, cmd: list[str], out: Path, needs: list[Path] | None = None,
                 env: dict | None = None):
        self.stage, self.key, self.cmd, self.out = stage, key, cmd, out
        self.needs, self.env = needs or [], env or {}
        self.id = f"{stage}/{key}"

    root: Path | None = None      # set by plan(); stamp keys are relative to it, so copying the output tree keeps them valid

    def stamps(self, root: Path | None = None) -> dict:
        base = root or self.root
        key = (lambda n: str(n.relative_to(base))) if base else str
        return {key(n): ((n / "DONE").read_text() if (n / "DONE").exists() else None) for n in self.needs}

    @property
    def missing_needs(self) -> list[str]:
        return [str(n) for n in self.needs if not (n / "DONE").exists()]

    @property
    def done(self) -> bool:
        f = self.out / "DONE"
        if not f.exists():
            return False
        if not self.needs:
            return True
        try:
            saved = json.loads(f.read_text()).get("needs")
        except Exception:
            return False
        return saved == self.stamps()


def plan(spec: dict, root: Path, device: str, dtype: str, smoke: bool, only: list[str] | None) -> list[Job]:
    jobs: list[Job] = []
    want = lambda s: (not only) or s in only  # noqa: E731
    models = spec["models"]
    seed = spec["bench"]["seed"]
    assert models[spec["sft"]["base_key"]]["hf"] == spec["sft"]["model"], "tax pairing: sft.model must be the base_key model"

    if want("arch") and spec.get("arch", {}).get("run") and not smoke:
        jobs.append(Job("arch", "arch", [PY, str(HW3 / "scripts/arch_report.py"), "--verify"], root / "arch"))

    # ---- task 1a: bpb
    if want("bpb"):
        for mk, m in models.items():
            out = root / "bpb" / mk
            ov = [f"model.name={m['hf']}", f"model.dtype={ft_dtype(dtype)}", f"device={device}", f"name=bpb_{mk}",
                  f"run_dir={out / 'run'}", f"data.eval_docs={spec['bpb']['docs']}", f"train.ctx_len={spec['bpb']['ctx_len']}"]
            jobs.append(Job("bpb", mk, ft_cmd("part2/P1_eval_bpb.yaml", ov), out))
            # per-document nats and bytes (library returns totals only), cross-checked against the library run above
            docs_out = root / "bpb_docs" / mk
            jobs.append(Job("bpb", f"{mk}/docs",
                            [PY, str(HW3 / "scripts/bpb_docs.py"), "--model", m["hf"], "--out", str(docs_out), "--device", device,
                             "--dtype", dtype, "--docs", str(spec["bpb"]["docs"]), "--ctx-len", str(spec["bpb"]["ctx_len"]),
                             "--compare", str(out / "run" / "metrics.json")], docs_out, needs=[out]))

    # ---- task 1b: benchmarks (per-item samples kept for paired comparisons)
    bench_jobs: dict[tuple[str, str], Job] = {}
    if want("bench") or want("tax"):
        for mk, m in models.items():
            for gname, g in spec["bench"]["groups"].items():
                if gname in (m.get("skip_groups") or []):
                    continue
                out = root / "bench" / mk / gname
                cmd = lm_eval_cmd(m["hf"], dtype, device, g["tasks"], g["num_fewshot"], g["limit"], g["batch_size"],
                                  out / "lm", seed)
                bench_jobs[(mk, gname)] = Job("bench", f"{mk}/{gname}", cmd, out)
        for gname, g in spec["bench"].get("extra_groups", {}).items():
            for mk in g["models"]:
                out = root / "bench" / mk / gname
                cmd = lm_eval_cmd(models[mk]["hf"], dtype, device, g["tasks"], g["num_fewshot"], g["limit"],
                                  g["batch_size"], out / "lm", seed)
                bench_jobs[(mk, gname)] = Job("bench", f"{mk}/{gname}", cmd, out)
        if want("bench"):
            jobs += list(bench_jobs.values())

    # ---- task 2: crosscheck
    if want("crosscheck"):
        cc = spec["crosscheck"]
        for mk in cc["models"]:
            out = root / "crosscheck" / mk
            hf = models[mk]["hf"]
            jobs.append(Job("crosscheck", f"{mk}/ours",
                            [PY, str(HW3 / "scripts/score_arc.py"), "--model", hf, "--limit", str(cc["limit"]),
                             "--device", device, "--dtype", dtype, "--out", str(out / "ours")], out / "ours"))
            # batch size 1 so padding and length sorting cannot change near-ties; same first-N items
            jobs.append(Job("crosscheck", f"{mk}/lm_eval",
                            lm_eval_cmd(hf, dtype, device, ["arc_easy"], 0, cc["limit"], 1, out / "lm_eval" / "lm", seed),
                            out / "lm_eval"))

    # ---- task 3: SFT rank sweep
    sft_jobs: dict[tuple[int, int], Job] = {}
    s = spec["sft"]
    if want("sft") or want("tax") or want("probe") or want("perex"):
        for r in s["ranks"]:
            for sd in s["seeds"]:
                out = root / "sft" / f"r{r}_s{sd}"
                ov = [f"model.name={s['model']}", f"model.lora_r={r}", f"model.lora_alpha={s['alpha_per_rank'] * r}",
                      f"model.dtype={ft_dtype(dtype)}", f"device={device}", f"seed={sd}", f"name=sft_r{r}_s{sd}",
                      f"run_dir={out / 'run'}", f"train.steps={s['steps']}", "train.max_time_sec=0",
                      f"train.batch_size={s['batch_size']}", f"train.grad_accum={s['grad_accum']}",
                      f"train.eval_every={max(1, s['steps'] // 5)}", f"data.n_train={s['n_train']}",
                      f"data.n_val={s['n_val']}", f"data.max_len={s['max_len']}"]
                sft_jobs[(r, sd)] = Job("sft", f"r{r}_s{sd}", ft_cmd(s["config"], ov), out)
        if want("sft"):
            jobs += list(sft_jobs.values())

    # ---- task 3: alignment tax (adapter on the same benchmarks as the base)
    if want("tax"):
        for sd, ranks in s["tax"].items():
            for r in ranks:
                sj = sft_jobs[(r, int(sd))]
                for gname in spec["bench"]["groups"]:
                    if gname in (models[s["base_key"]].get("skip_groups") or []):
                        continue
                    g = spec["bench"]["groups"][gname]
                    out = root / "tax" / f"r{r}_s{sd}" / gname
                    cmd = lm_eval_cmd(s["model"], dtype, device, g["tasks"], g["num_fewshot"], g["limit"],
                                      g["batch_size"], out / "lm", seed, peft=str(sj.out / "run" / "adapter"))
                    needs = [sj.out, bench_jobs[(s["base_key"], gname)].out]
                    jobs.append(Job("tax", f"r{r}_s{sd}/{gname}", cmd, out, needs=needs))

    # ---- task 4: DPO beta sweep
    dpo_jobs: dict[tuple[float, int], Job] = {}
    d = spec["dpo"]
    if want("dpo") or want("probe") or want("perex"):
        for b in d["betas"]:
            for sd in d["seeds"]:
                out = root / "dpo" / f"b{b}_s{sd}"
                ov = [f"model.name={d['model']}", f"model.lora_r={d['lora_r']}", f"model.lora_alpha={d['lora_alpha']}",
                      f"model.dtype={ft_dtype(dtype)}", f"device={device}", f"seed={sd}", f"name=dpo_b{b}_s{sd}",
                      f"run_dir={out / 'run'}", f"train.steps={d['steps']}", "train.max_time_sec=0",
                      f"train.dpo_beta={b}", f"train.batch_size={d['batch_size']}", f"train.grad_accum={d['grad_accum']}",
                      f"train.eval_every={max(1, d['steps'] // 4)}", f"data.n_train={d['n_train']}",
                      f"data.n_val={d['n_val']}", f"data.max_len={d['max_len']}"]
                if smoke:                                   # tiny model has no instruct tuning; any score gap is fine
                    ov += ["data.min_score_gap=0.0"]
                dpo_jobs[(b, sd)] = Job("dpo", f"b{b}_s{sd}", ft_cmd(d["config"], ov), out)
        if want("dpo"):
            jobs += list(dpo_jobs.values())

    # ---- per-example records from the saved adapters. A job exits 2 if its totals do not reproduce the run's metrics.json; the driver
    # then lists it as failed, check_runs fails and the analysis is skipped for every task. `--only perex` re-runs just this stage. (SFT NLL per example, DPO log-probs per pair)
    if want("perex"):
        for (r, sd), sj in sft_jobs.items():
            out = root / "perex" / f"sft_r{r}_s{sd}"
            jobs.append(Job("perex", f"sft_r{r}_s{sd}", [PY, str(HW3 / "scripts/per_example.py"), "--run", str(sj.out / "run"),
                                                          "--out", str(out), "--device", device], out, needs=[sj.out]))
        for (b, sd), dj in dpo_jobs.items():
            out = root / "perex" / f"dpo_b{b}_s{sd}"
            jobs.append(Job("perex", f"dpo_b{b}_s{sd}", [PY, str(HW3 / "scripts/per_example.py"), "--run", str(dj.out / "run"),
                                                          "--out", str(out), "--device", device], out, needs=[dj.out]))

    # ---- qualitative probes
    if want("probe"):
        p = spec["probe"]
        common = ["--device", device, "--dtype", dtype, "--n-prompts", str(p["n_prompts"]), "--max-new", str(p["max_new_tokens"])]
        out = root / "probe" / "base_sft"
        jobs.append(Job("probe", "base_sft", [PY, str(HW3 / "scripts/probe_samples.py"), "--model", s["model"], "--out", str(out), *common], out))
        for r in s["ranks"]:
            for sd in s["seeds"]:
                sj = sft_jobs[(r, sd)]
                out = root / "probe" / f"sft_r{r}_s{sd}"
                jobs.append(Job("probe", f"sft_r{r}_s{sd}", [PY, str(HW3 / "scripts/probe_samples.py"), "--model", s["model"], "--adapter",
                                                           str(sj.out / "run" / "adapter"), "--out", str(out), *common], out, needs=[sj.out]))
        out = root / "probe" / "base_dpo"
        jobs.append(Job("probe", "base_dpo", [PY, str(HW3 / "scripts/probe_samples.py"), "--model", d["model"], "--out", str(out), *common], out))
        for b in d["betas"]:
            for sd in d["seeds"]:
                dj = dpo_jobs[(b, sd)]
                out = root / "probe" / f"dpo_b{b}_s{sd}"
                jobs.append(Job("probe", f"dpo_b{b}_s{sd}", [PY, str(HW3 / "scripts/probe_samples.py"), "--model", d["model"], "--adapter",
                                                           str(dj.out / "run" / "adapter"), "--out", str(out), *common], out, needs=[dj.out]))

    order = {s_: i for i, s_ in enumerate(STAGES)}
    jobs.sort(key=lambda j: order[j.stage])
    for j in jobs:
        j.root = root
    return jobs


def acquire_lock(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        try:
            pid = int(path.read_text().split()[0])
            os.kill(pid, 0)
            raise SystemExit(f"another run_hw3.py is running (pid {pid}); stop it or remove {path}")
        except (ProcessLookupError, ValueError, IndexError):
            pass
        except PermissionError:
            raise SystemExit(f"{path} belongs to a live process of another user")
    path.write_text(f"{os.getpid()} {time.ctime()}\n")


def run_job(job: Job, root: Path, state: dict, retries: int) -> bool:
    for attempt in range(retries + 1):
        if job.out.exists():
            shutil.rmtree(job.out)                       # a stale result must never be mistaken for a finished job
        job.out.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, TOKENIZERS_PARALLELISM="false", HF_DEACTIVATE_ASYNC_LOAD="1", **job.env)
        env["PYTHONPATH"] = os.pathsep.join([str(COURSE), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
        t0 = time.time()
        stamps = job.stamps(root)                         # taken before the job starts: the prerequisites it is built from
        with open(job.out / "stdout.log", "w") as log:
            proc = subprocess.Popen(job.cmd, cwd=COURSE, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            state["child"], state["job"] = proc.pid, job.id
            write_json(root / "driver_state.json", state)
            try:
                rc = proc.wait()
            except BaseException:                         # SIGTERM or Ctrl-C: never leave the job running as an orphan
                for sig in (signal.SIGTERM, signal.SIGKILL):
                    try:
                        os.killpg(proc.pid, sig)          # the job has its own session, so its helpers die with it
                    except ProcessLookupError:
                        break
                    try:
                        proc.wait(30)
                        break
                    except subprocess.TimeoutExpired:
                        continue
                raise
            finally:
                state["child"], state["job"] = None, None
                write_json(root / "driver_state.json", state)
        if rc == 0:
            (job.out / "DONE").write_text(json.dumps({"seconds": round(time.time() - t0), "needs": stamps,
                                                      "finished": time.time()}) if job.needs else f"{time.time() - t0:.0f}s {time.time():.3f}\n")
            print(f"[run] done  {job.id} ({(time.time() - t0) / 60:.1f} min)", flush=True)
            return True
        tail = (job.out / "stdout.log").read_text(errors="replace").splitlines()[-3:]
        print(f"[run] FAIL  {job.id} rc={rc} attempt {attempt + 1}: {' | '.join(tail)[:300]}", flush=True)
    return False


def preflight(spec: dict, device: str, smoke: bool) -> list[str]:
    """Things that would otherwise fail an hour into the run. Returns a list of problems."""
    bad = []
    if not smoke:
        shard = COURSE / "data/golf/fineweb10B_sp1024"
        if not list(shard.glob("*_val_*.bin")):
            bad.append(f"FineWeb validation shard missing in {shard}: run `python -m nanolm.prepare --golf-shards 1 --dest data/golf` in nanolm_course")
        if not (COURSE / "data/golf/tokenizers/fineweb_1024_bpe.model").exists():
            bad.append("FineWeb sp1024 tokenizer model missing (same fix)")
    for mod in ("sentencepiece", "peft", "lm_eval", "transformers", "datasets", "scipy", "pandas", "matplotlib"):
        try:
            __import__(mod)
        except ImportError:
            bad.append(f"python package {mod} is not installed")
    free_gb = shutil.disk_usage(COURSE).free / 1e9
    if free_gb < 10:
        bad.append(f"only {free_gb:.1f} GB free disk (model downloads and adapters need about 10 GB)")
    if device.startswith("cuda"):
        import torch
        if not torch.cuda.is_available():
            bad.append("--device cuda but torch.cuda.is_available() is False")
        else:
            gb = torch.cuda.get_device_properties(0).total_memory / 1e9
            if gb < 24:
                bad.append(f"GPU has {gb:.0f} GB; the spec's lm_eval batch sizes were chosen for 40 GB or more (estimate): lower "
                           f"bench.groups.*.batch_size in specs/hw3.yaml, which does not change what is scored")
    if not smoke:
        import urllib.request
        try:
            urllib.request.urlopen("https://huggingface.co", timeout=15)
        except Exception as e:
            bad.append(f"cannot reach huggingface.co: {type(e).__name__}")
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="tiny random models and tiny settings (CPU)")
    ap.add_argument("--device", default=None, help="cuda | mps | cpu (default: cpu with --smoke, required otherwise)")
    ap.add_argument("--dtype", default=None, choices=["fp32", "bf16"], help="weight dtype for every job")
    ap.add_argument("--only", nargs="*", choices=STAGES, default=None)
    ap.add_argument("--retries", type=int, default=1)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--skip-analysis", action="store_true")
    args = ap.parse_args(argv)
    if args.smoke:
        args.device, args.dtype = args.device or "cpu", args.dtype or "fp32"
    if not args.device or not args.dtype:
        raise SystemExit("--device and --dtype are required for a real run (no silent defaults: they decide what you compare)")

    setup_nanolm()
    spec = load_spec(args.smoke)
    root = out_root(args.smoke)
    jobs = plan(spec, root, args.device, args.dtype, args.smoke, args.only)
    byid = {j.id: j for j in jobs}
    problems = preflight(spec, args.device, args.smoke)
    for pr in problems:
        print(f"[preflight] {pr}")
    if problems and not args.dry_run:
        raise SystemExit("preflight failed; fix the items above (nothing was started)")
    todo = [j for j in jobs if not j.done]
    print(f"[plan] {len(jobs)} jobs, {len(jobs) - len(todo)} done, {len(todo)} to run | device={args.device} dtype={args.dtype}"
          f"{' | SMOKE' if args.smoke else ''}")
    for j in todo:
        print(f"   {j.id}")
    if args.dry_run:
        return 0

    env_path = root / "env.json"
    env = read_json(env_path)
    here = {"device": args.device, "dtype": args.dtype, "smoke": args.smoke}
    if env and any(env.get(k) != v for k, v in here.items()):
        raise SystemExit(f"{env_path} says {{{', '.join(f'{k}={env.get(k)}' for k in here)}}} but this run asks for {here}. "
                         f"Mixing devices or dtypes breaks the comparisons: use the original flags or start a new output dir.")
    prev = read_json(root / "driver_state.json") or {}
    if prev.get("child"):
        try:
            os.kill(int(prev["child"]), 0)
            raise SystemExit(f"job {prev.get('job')} (pid {prev['child']}) from an earlier driver is still running. Wait for it to "
                             f"finish or kill it, then relaunch. Starting now would delete its output directory and run a duplicate.")
        except ProcessLookupError:
            pass
    acquire_lock(root / "driver.lock")
    state = {"pid": os.getpid(), "child": None}
    try:
        import torch
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        info = {**here, "gpu": gpu, "tf32_note": ("nanolm.finetune and bpb_docs.py enable TF32 matmul on CUDA (nanolm/device.py:56); lm_eval, score_arc and "
                                                   "probe_samples run strict fp32. Weight dtype is fp32 in all jobs."), "torch": torch.__version__, "python": platform.python_version(),
                "platform": platform.platform(), "started": env.get("started") if env else time.ctime()}
        import transformers, peft, lm_eval  # noqa: E401
        info.update({"transformers": transformers.__version__, "peft": peft.__version__, "lm_eval": lm_eval.__version__})
        if env and env.get("gpu") != gpu:
            raise SystemExit(f"GPU changed from {env.get('gpu')} to {gpu}; use the original machine or a new output dir")
        for k in ("torch", "transformers", "peft", "lm_eval"):
            if env and env.get(k) != info[k]:
                raise SystemExit(f"{k} changed from {env.get(k)} to {info[k]} since the first run; finished jobs would not be comparable")
        write_json(env_path, info)
        signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
        failed: list[str] = []
        t0 = time.time()
        for j in todo:
            bad = j.missing_needs
            if bad:
                print(f"[run] SKIP  {j.id}: prerequisite not finished: {bad}", flush=True)
                failed.append(j.id)
                continue
            print(f"[run] start {j.id} | {(time.time() - t0) / 60:.1f} min elapsed", flush=True)
            if not run_job(j, root, state, args.retries):
                failed.append(j.id)
    except KeyboardInterrupt:
        print("\n[run] interrupted; run the same command again to resume")
        return 130
    finally:
        (root / "driver.lock").unlink(missing_ok=True)

    print(f"[run] finished: {len(failed)} failed or skipped: {failed}")
    rc = 1 if failed else 0
    if not args.skip_analysis:
        flag = ["--smoke"] if args.smoke else []
        only = ["--only", *args.only] if args.only else []
        rc_check = subprocess.call([PY, str(HW3 / "scripts/check_runs.py"), *flag, *only], cwd=COURSE)
        rc |= rc_check
        if rc_check == 0 or args.smoke:
            subprocess.call([PY, str(HW3 / "scripts/analyze_hw3.py"), *flag], cwd=COURSE)
        else:
            print("[run] check_runs.py reported failures: analysis NOT run, so hw3/results keeps the last verified tables. "
                  "Fix the failures (or re-run the failed jobs) and run the same command again.")
    return rc


if __name__ == "__main__":
    sys.exit(main())
