"""One-command driver for HW4 (Parameter Golf at the L5 scale). Resumable, one training job at a time, each job its own process.

    python hw4/scripts/run_hw4.py --smoke                 # tiny model on the real shards, CPU, a few minutes: tests the pipeline
    python hw4/scripts/run_hw4.py --device cuda --dry-run # preflight and the phase 1 job list
    python hw4/scripts/run_hw4.py --device cuda           # the real run (on the pod)

Stages, in this order:
  p1       phase 1: baseline and every arm alone, seeds 1337 42 7 (seed-major order, so an interrupted run leaves equal seeds for all arms)
  select   hw4_stats.select_stack applied to the phase 1 results (no judgement; --override-stack records a student override)
  p2       phase 2 on FRESH seeds 11 23 99: baseline, the stack, and the stack minus each member (leave-one-out)
  compress python -m nanolm.compress on the phase 2 baseline and stack checkpoints (bits x compressor table, sliding-window strides)
Then check_runs.py runs, and analyze_hw4.py only if the checks pass. Phase 2 is planned after `select` finishes, so a real run is one command.

The device comes from --device. env.json records device, GPU, torch version, the spec hash and the SHA-256 of the library files; a resume
that differs in any of them is refused (finished runs would no longer be comparable). Library code is not edited by this driver.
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
from hw4_common import (COURSE, HW4, arm_overrides, base_config_path, library_hash_note, library_hashes, load_spec, out_root,  # noqa: E402
                        override_args, paired_init, read_json, resolved_config, setup_nanolm, spec_hash, stack_sig_dir, write_json)

PY = sys.executable
STAGES = ["p1", "select", "p2", "compress"]


class Job:
    """`needs` are output directories of prerequisite jobs. A dependent's DONE stores their stamps (relative to the output root); if a
    prerequisite was re-run the dependent is stale and is re-run."""

    root: Path | None = None

    def __init__(self, stage, key, cmd, out, needs=None, meta=None):
        self.stage, self.key, self.cmd, self.out = stage, key, cmd, out
        self.needs, self.meta = needs or [], meta or {}
        self.id = f"{stage}/{key}"

    def stamps(self, root=None) -> dict:
        base = root or self.root
        k = (lambda n: str(n.relative_to(base))) if base else str
        return {k(n): ((n / "DONE").read_text() if (n / "DONE").exists() else None) for n in self.needs}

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
            return json.loads(f.read_text()).get("needs") == self.stamps()
        except Exception:
            return False


def train_cmd(spec, over: dict, seed: int, name: str, run_dir: Path, device: str, extra: dict | None = None) -> tuple[list[str], dict]:
    allo = {**spec["common"], **over, **(extra or {})}
    args = override_args(allo) + [f"device={device}", f"name={name}", f"seed={seed}", f"run_dir={run_dir}"]
    return [PY, "-m", "nanolm.train", "--config", base_config_path(spec), *args], allo


def read_selection(root: Path):
    return read_json(root / "select" / "selection.json")


def plan(spec: dict, root: Path, device: str, smoke: bool, only: list[str] | None = None, override_stack: list[str] | None = None) -> list[Job]:
    want = lambda s: (not only) or s in only  # noqa: E731
    jobs: list[Job] = []
    p1 = {}
    for seed in spec["phase1_seeds"]:                                   # seed-major
        for arm, a in spec["arms"].items():
            out = root / "p1" / f"{arm}_s{seed}"
            cmd, allo = train_cmd(spec, a["overrides"], seed, f"p1_{arm}_s{seed}", out / "run", device)
            j = Job("p1", f"{arm}_s{seed}", cmd, out, meta={"phase": 1, "arm": arm, "seed": seed, "allo": allo})
            p1[(arm, seed)] = j
    if want("p1"):
        jobs += list(p1.values())

    sel_out = root / "select"
    sel_cmd = [PY, str(HW4 / "scripts/select_stack.py"), "--root", str(root), "--device", device]
    if smoke:
        sel_cmd += ["--smoke"]
    if override_stack:
        sel_cmd += ["--override", *override_stack]
    sel = Job("select", "select", sel_cmd, sel_out, needs=[j.out for j in p1.values()], meta={"override": override_stack or []})
    sel.root = root                                                     # stamp keys are relative to the root: set it BEFORE sel.done is read
    if want("select"):
        jobs.append(sel)

    members = None
    if sel.done:
        s = read_selection(root)
        members = s["stack_members"] if s else None
    p2: dict = {}
    if members is not None:
        sig = stack_sig_dir(root)
        for seed in spec["phase2_seeds"]:
            # A fresh baseline always runs. With 0 members the final model IS the baseline (a measured negative result) and the bytes table and
            # leaderboard row are built from it; with 1 member there is a stack but no leave-one-out (stack minus the member is the baseline).
            variants = [("baseline", {}, True, [])]
            if members:
                variants.append(("stack", arm_overrides(spec, members), True, [sig]))
            if len(members) >= 2:
                variants += [(f"loo_{m}", arm_overrides(spec, [x for x in members if x != m]), False, [sig]) for m in members]
            for tag, over, ckpt, needs in variants:
                out = root / "p2" / f"{tag}_s{seed}"
                extra = {"train.save_checkpoint": True} if ckpt else {}
                cmd, allo = train_cmd(spec, over, seed, f"p2_{tag}_s{seed}", out / "run", device, extra)
                p2[(tag, seed)] = Job("p2", f"{tag}_s{seed}", cmd, out, needs=needs,
                                      meta={"phase": 2, "arm": tag, "seed": seed, "allo": allo, "checkpoint": ckpt})
    if want("p2"):
        jobs += list(p2.values())
    if want("compress"):
        c = spec["compress"]
        for (tag, seed), tj in p2.items():
            if tj.meta["checkpoint"]:
                out = root / "compress" / f"{tag}_s{seed}"
                cmd = [PY, "-m", "nanolm.compress", str(tj.out / "run"), "--bits", *map(str, c["bits"]), "--compressors", *c["compressors"],
                       "--strides", *map(str, c["strides"]), "--eval-tokens", str(c["eval_tokens"]), "--device", device]
                jobs.append(Job("compress", f"{tag}_s{seed}", cmd, out, needs=[tj.out], meta={"train": tj.id}))
    order = {s: i for i, s in enumerate(STAGES)}
    jobs.sort(key=lambda j: order[j.stage])
    for j in jobs:
        j.root = root
    sel.root = root
    return jobs


def validate_configs(spec: dict, jobs: list[Job]) -> None:
    """Resolve every training config before anything runs: a typo in a key is an error here, not an hour into the run."""
    setup_nanolm()
    from nanolm.config import load_config
    for j in jobs:
        if "allo" in j.meta:
            load_config(base_config_path(spec), override_args(j.meta["allo"]))


def acquire_lock(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        try:
            pid = int(path.read_text().split()[0])
            os.kill(pid, 0)
            raise SystemExit(f"another run_hw4.py is running (pid {pid}); stop it or remove {path}")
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
        env = dict(os.environ, TOKENIZERS_PARALLELISM="false")
        env["PYTHONPATH"] = os.pathsep.join([str(COURSE), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
        t0 = time.time()
        stamps = job.stamps(root)
        with open(job.out / "stdout.log", "w") as log:
            proc = subprocess.Popen(job.cmd, cwd=COURSE, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            state["child"], state["job"] = proc.pid, job.id
            write_json(root / "driver_state.json", state)
            try:
                rc = proc.wait()
            except BaseException:                         # SIGTERM or Ctrl-C: never leave the job running as an orphan
                for sig in (signal.SIGTERM, signal.SIGKILL):
                    try:
                        os.killpg(proc.pid, sig)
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
            (job.out / "DONE").write_text(json.dumps({"seconds": round(time.time() - t0), "needs": stamps, "finished": time.time()})
                                          if job.needs else f"{time.time() - t0:.0f}s {time.time():.3f}\n")
            print(f"[run] done  {job.id} ({(time.time() - t0) / 60:.1f} min)", flush=True)
            return True
        tail = (job.out / "stdout.log").read_text(errors="replace").splitlines()[-3:]
        print(f"[run] FAIL  {job.id} rc={rc} attempt {attempt + 1}: {' | '.join(tail)[:300]}", flush=True)
    return False


def preflight(spec: dict, device: str, smoke: bool) -> list[str]:
    bad = []
    shard = COURSE / "data/golf/fineweb10B_sp1024"
    if not list(shard.glob("*_train_*.bin")) or not list(shard.glob("*_val_*.bin")):
        bad.append(f"FineWeb shards missing in {shard}: run `python -m nanolm.prepare --golf-shards 1 --dest data/golf` inside nanolm_course")
    if not (COURSE / "data/golf/tokenizers/fineweb_1024_bpe.model").exists():
        bad.append("FineWeb sp1024 tokenizer model missing (same fix)")
    for mod in ("sentencepiece", "scipy", "pandas", "matplotlib", "yaml", "pytest", "huggingface_hub", "lzma", "zlib"):
        try:
            __import__(mod)
        except ImportError:
            bad.append(f"python package {mod} is not installed")
    tr = sum(f.stat().st_size for f in shard.glob("*_train_*.bin"))
    va = sum(f.stat().st_size for f in shard.glob("*_val_*.bin"))
    if tr < 2 * spec["budget"]["tokens_max"] or va < 2 * spec["common"]["eval.final_eval_tokens"]:
        bad.append(f"shards look truncated: train {tr / 1e6:.0f} MB (need >= {2 * spec['budget']['tokens_max'] / 1e6:.0f} MB, 2 bytes per token), "
                   f"validation {va / 1e6:.0f} MB (need >= {2 * spec['common']['eval.final_eval_tokens'] / 1e6:.1f} MB): re-run nanolm.prepare")
    free = shutil.disk_usage(COURSE).free / 1e9
    if free < 5:
        bad.append(f"only {free:.1f} GB free disk (phase 2 keeps 6 checkpoints of about 30 MB, plus logs)")
    if spec["compress"]["eval_tokens"] != spec["common"]["eval.final_eval_tokens"]:
        bad.append("spec: compress.eval_tokens must equal eval.final_eval_tokens, otherwise compress and the runs score different text")
    if set(spec["phase1_seeds"]) & set(spec["phase2_seeds"]):
        bad.append("phase 1 and phase 2 seeds overlap: the stack would be evaluated on the seeds that selected it")
    if device.startswith("cuda"):
        import torch
        if not torch.cuda.is_available():
            bad.append("--device cuda but torch.cuda.is_available() is False")
        elif torch.cuda.get_device_properties(0).total_memory / 1e9 < 6:
            bad.append("GPU has under 6 GB; L5 needs about 2.5 to 3 GB of tensors by the tutorial, more with the allocator cache (estimate)")
    # the paired-by-seed designs must really start from identical weights, the unpaired ones must not be treated as paired
    expected = {n: a.get("paired") for n, a in spec["arms"].items() if n != spec["baseline"]}
    for n, want in expected.items():
        got = paired_init(spec, spec["arms"][spec["baseline"]]["overrides"], spec["arms"][n]["overrides"])
        if want is not None and bool(want) != bool(got):
            bad.append(f"arm {n}: spec says paired={want} but the initialisation check says {got}")
    try:
        import torch
        from nanolm.config import ModelConfig
        from nanolm.models import build_model
        from nanolm.quant import export_artifact
        tiny = build_model(ModelConfig(arch="gpt", vocab_size=64, dim=32, n_layers=2, n_heads=2, max_seq_len=16))
        for comp in spec["compress"]["compressors"]:
            export_artifact(tiny, spec["common"]["export.quant_bits"], comp)
    except Exception as e:
        bad.append(f"the export path fails on a tiny model ({type(e).__name__}: {e}); every run would fail after training")
    # the library: unit tests (includes the causality test of every golf key and of share_mlp) and the default-off proof
    r = subprocess.run([PY, "-m", "pytest", "nanolm/tests", "-q", "-x"], cwd=COURSE, capture_output=True, text=True)
    last = (r.stdout.strip().splitlines() or [r.stderr[-200:]])[-1]
    print(f"[preflight] nanolm tests: {last}")
    if r.returncode != 0:
        bad.append("nanolm unit tests failed")
    r = subprocess.run([PY, str(HW4 / "scripts/verify_default_off.py")], cwd=COURSE, capture_output=True, text=True)
    print(f"[preflight] default-off proof: {(r.stdout.strip().splitlines() or ['?'])[-1]}")
    if r.returncode != 0:
        bad.append("share_mlp/share_rank are not neutral when off: verify_default_off.py failed")
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="tiny model, 6 steps per run, real shards, CPU")
    ap.add_argument("--device", default=None, help="cuda | cpu | mps (default cpu with --smoke, required otherwise)")
    ap.add_argument("--only", nargs="*", choices=STAGES, default=None)
    ap.add_argument("--override-stack", nargs="+", default=None, help="use these technique arms as the stack instead of the rule (recorded as an override)")
    ap.add_argument("--retries", type=int, default=0, help="retries per failed job (default 0: a deterministic failure, for example out of memory, would cost twice; rerun the command to retry)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--skip-analysis", action="store_true")
    args = ap.parse_args(argv)
    if args.smoke:
        args.device = args.device or "cpu"
    if not args.device:
        raise SystemExit("--device is required for a real run (no silent default: it decides what you compare)")

    setup_nanolm()
    spec = load_spec(args.smoke)
    root = out_root(args.smoke)
    override = args.override_stack if args.override_stack else (spec.get("smoke_stack") if args.smoke else None)
    jobs = plan(spec, root, args.device, args.smoke, args.only, override)
    validate_configs(spec, jobs)
    problems = preflight(spec, args.device, args.smoke)
    for p in problems:
        print(f"[preflight] {p}")
    if problems and not args.dry_run:
        raise SystemExit("preflight failed; nothing was started")
    prev_sel = read_selection(root)
    if prev_sel is not None and not args.smoke and (prev_sel.get("override_requested") or None) != (override or None):
        raise SystemExit(f"selection.json was made with --override-stack {prev_sel.get('override_requested')} but this run passes {override}. "
                         f"Use the same flag, or delete {root / 'select'} and {root / 'stack_sig'}: the selection is then redone, and the stack and leave-one-out runs are re-run only if the member list changes.")
    todo = [j for j in jobs if not j.done]
    print(f"[plan] {len(jobs)} jobs known now, {len(jobs) - len(todo)} done, {len(todo)} to run | device={args.device}{' | SMOKE' if args.smoke else ''}")
    n1 = sum(1 for j in jobs if j.stage == "p1")
    print(f"[plan] phase 1: {n1} runs; phase 2 (baseline + stack + one leave-one-out per member, 3 fresh seeds each) is planned after `select`: "
          f"between {3} (no member: baseline only) and {3 + 3 + 3 * 6} runs (6 members), plus up to 6 compress jobs")
    for j in todo[:12]:
        print(f"   {j.id}")
    if len(todo) > 12:
        print(f"   ... {len(todo) - 12} more")
    if args.dry_run:
        return 0

    env_path = root / "env.json"
    env = read_json(env_path)
    now_hashes, now_spec = library_hashes(), spec_hash()
    if env:
        for k, v in (("device", args.device), ("smoke", args.smoke), ("spec_sha256", now_spec), ("library_sha256", now_hashes)):
            if env.get(k) != v:
                changed = [f for f in now_hashes if env.get("library_sha256", {}).get(f) != now_hashes[f]] if k == "library_sha256" else ""
                raise SystemExit(f"{env_path}: {k} differs from the first run ({changed or 'see env.json'}). Finished runs would no longer be comparable. "
                                 f"Use the original files and flags, or delete {root} to start over.")
    acquire_lock(root / "driver.lock")
    prev = read_json(root / "driver_state.json") or {}
    state = {"pid": os.getpid(), "child": None, "job": None}
    try:
        if prev.get("child"):
            try:
                os.kill(int(prev["child"]), 0)
                raise SystemExit(f"job {prev.get('job')} (pid {prev['child']}) from an earlier driver is still running; wait for it or kill it, then relaunch. "
                                 f"After a machine reboot the pid may belong to another process: delete {root / 'driver_state.json'} and {root / 'driver.lock'}.")
            except ProcessLookupError:
                pass
            except PermissionError:
                raise SystemExit(f"pid {prev['child']} from {root / 'driver_state.json'} exists and belongs to another user (the machine was probably rebooted): "
                                 f"delete {root / 'driver_state.json'} and {root / 'driver.lock'}, then relaunch")
        import torch
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        if env and env.get("gpu") != gpu:
            raise SystemExit(f"GPU changed from {env.get('gpu')} to {gpu}; use the original machine or delete {root}")
        info = {"device": args.device, "smoke": args.smoke, "gpu": gpu, "torch": torch.__version__, "python": platform.python_version(),
                "platform": platform.platform(), "spec_sha256": now_spec, "library_sha256": now_hashes, "library_note": library_hash_note(),
                "started": env.get("started") if env else time.ctime()}
        if env and env.get("torch") != torch.__version__:
            raise SystemExit(f"torch changed from {env.get('torch')} to {torch.__version__}")
        write_json(env_path, info)
        for sg in (signal.SIGTERM, signal.SIGHUP):                  # a dropped SSH session sends SIGHUP: stop the child instead of orphaning it
            signal.signal(sg, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
        failed, t0 = [], time.time()
        # Phase 2 jobs exist only after `select` has finished, so the plan is rebuilt after that job (at most a few rounds).
        for _round in range(6):
            jobs = plan(spec, root, args.device, args.smoke, args.only, override)
            todo = [j for j in jobs if not j.done]
            if not todo:
                break
            validate_configs(spec, todo)
            replan, select_failed = False, False
            for j in todo:
                bad = j.missing_needs
                if bad:
                    print(f"[run] SKIP  {j.id}: prerequisite not finished: {[Path(b).name for b in bad]}", flush=True)
                    failed.append(j.id)
                    continue
                print(f"[run] start {j.id} | {(time.time() - t0) / 60:.1f} min elapsed", flush=True)
                ok = run_job(j, root, state, args.retries)
                if not ok:
                    failed.append(j.id)
                if j.stage == "select":
                    replan, select_failed = ok, not ok
                    break
                if ok and j.stage == "p2":
                    replan = True                                    # compress jobs depend on p2 stamps: look again after the p2 jobs
            if select_failed:
                break
            if not replan:
                break
            if not any(not j.done for j in plan(spec, root, args.device, args.smoke, args.only, override)):
                break
    except KeyboardInterrupt:
        print("\n[run] interrupted; run the same command again to resume")
        return 130
    finally:
        (root / "driver.lock").unlink(missing_ok=True)

    sel = read_selection(root)
    if sel is not None and not sel["stack_members"]:
        print("[run] the selection rule picked NO technique: there is no stack, so phase 2 was not run (a measured negative result)")
    elif sel is not None and not any((root / "p2").glob("*/DONE")) and (not args.only or "p2" in args.only):
        print("[run] FAIL: a stack was selected but no phase 2 run exists. This is a driver bug, not a result.")
        failed.append("p2/none-planned")
    print(f"[run] finished: {len(failed)} failed or skipped: {failed}")
    rc = 1 if failed else 0
    if not args.skip_analysis:
        flag = ["--smoke"] if args.smoke else []
        rc_check = subprocess.call([PY, str(HW4 / "scripts/check_runs.py"), *flag, "--device", args.device], cwd=COURSE)
        rc |= rc_check
        if rc_check == 0 or args.smoke:
            subprocess.call([PY, str(HW4 / "scripts/analyze_hw4.py"), *flag], cwd=COURSE)
        else:
            print("[run] check_runs.py reported failures: analysis NOT run, so hw4/results keeps the last verified tables")
    return rc


if __name__ == "__main__":
    sys.exit(main())
