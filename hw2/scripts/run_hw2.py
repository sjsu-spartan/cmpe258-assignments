"""One-command driver for all HW2 experiments (CPU, resumable, with checks and analysis).

    python hw2/scripts/run_hw2.py --smoke            # 4-step version of everything, ~5 min, to test the pipeline
    python hw2/scripts/run_hw2.py                    # the real runs (about 5-6 h on an M2 Pro, CPU)
    python hw2/scripts/run_hw2.py --dry-run          # print the queue and estimated time, run nothing
    python hw2/scripts/run_hw2.py --only hw2_t2_recipe --workers 1

Stages: preflight -> warm tokenizer caches (serial, avoids a SentencePiece cache race between
workers) -> run the queue with N workers -> check_runs -> analyze_hw2.
Re-running the same command resumes: runs with a metrics.json are skipped. Ctrl-C stops the workers
cleanly. A lock file prevents two drivers from running at once.

Queue order (long jobs first so the tail is not a single worker): replication check, the 384x6 runs,
Task 2, the rest of Task 3, Task 1.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from hw2_common import (COURSE, HW2, SWEEPS, plan_jobs, runtime_overrides, setup_nanolm, sweep_name)

# CPU seconds per run, from nanolm.bench on this machine (2 workers x 4 threads); only for the ETA.
EST_MIN = {"hw2_t0_replication": 16, "hw2_t1_tokenizers": 9, "hw2_t2_recipe": 17, "hw2_t3_scaling": 12}
EST_RUN_MIN = {"s384x6": 55, "iso_192x4_2000": 22, "iso_192x8_1000": 22, "s064x2": 4, "s128x3": 8, "s192x4": 14}
LOCK = COURSE / "outputs" / "hw2.lock"


def queue_order(name: str, run: str) -> int:
    if name == "hw2_t0_replication":
        return 0
    if name == "hw2_t3_scaling" and run == "s384x6":
        return 1
    return {"hw2_t2_recipe": 2, "hw2_t3_scaling": 3, "hw2_t1_tokenizers": 4}[name]


def est_minutes(job: dict, sweep: str) -> float:
    return EST_RUN_MIN.get(job["name"], EST_MIN[sweep])


def preflight(smoke: bool) -> None:
    import torch
    print(f"[preflight] python {sys.version.split()[0]}, torch {torch.__version__}, "
          f"mps={torch.backends.mps.is_available()}, cuda={torch.cuda.is_available()}")
    shard = COURSE / "data/golf/fineweb10B_sp1024"
    if not list(shard.glob("*_train_*.bin")) or not list(shard.glob("*_val_*.bin")):
        print("[preflight] FineWeb shards missing, downloading (309 MB)")
        subprocess.check_call([sys.executable, "-m", "nanolm.prepare", "--golf-shards", "1", "--dest", "data/golf"],
                              cwd=COURSE, env=os.environ)
    free_gb = shutil.disk_usage(COURSE).free / 1e9
    print(f"[preflight] free disk {free_gb:.1f} GB")
    if free_gb < 3:
        raise SystemExit("less than 3 GB free disk; stop")
    r = subprocess.run([sys.executable, "-m", "pytest", "nanolm/tests", "-q", "-x"], cwd=COURSE,
                       env=os.environ, capture_output=True, text=True)
    print("[preflight] nanolm tests:", r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-200:])
    if r.returncode != 0:
        raise SystemExit("nanolm unit tests failed; fix before running experiments")


def warm_caches(sweeps: list[str], smoke: bool, extra: list[str] | None = None) -> None:
    """Tokenize every text corpus once, serially, so parallel workers only read the cache."""
    from nanolm.config import load_config
    from nanolm.data import prepare_dataset
    seen = set()
    for name in sweeps:
        info, jobs = plan_jobs(name, smoke, extra=extra)
        for j in jobs:
            cfg = load_config(j["config"], j["args"])
            if cfg.data.source == "shards":
                continue
            key = cfg.data.tokenizer
            if key in seen:
                continue
            seen.add(key)
            t0 = time.time()
            meta = prepare_dataset(cfg.data)
            print(f"[warm] {key}: vocab {meta['vocab_size']}, {meta['n_train_tokens']:,} train tokens "
                  f"({time.time() - t0:.0f}s)")


def acquire_lock() -> None:
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    if LOCK.exists():
        try:
            pid = int(LOCK.read_text().split()[0])
            os.kill(pid, 0)
            raise SystemExit(f"another run_hw2.py is running (pid {pid}); stop it first or remove {LOCK}")
        except (ProcessLookupError, ValueError, IndexError):
            pass                                        # stale or corrupt lock from a killed driver
        except PermissionError:
            raise SystemExit(f"{LOCK} belongs to a live process of another user")
    # children of a killed driver keep running; never start a second process on the same run dir.
    # The driver writes `child=<pid>` into each run's CLAIM file, so check those pids directly.
    live = []
    for claim_file in (COURSE / "outputs").glob("**/CLAIM"):
        m = re.search(r"child=(\d+)", claim_file.read_text())
        if not m:
            continue
        try:
            os.kill(int(m.group(1)), 0)
            live.append((int(m.group(1)), str(claim_file.parent.name)))
        except ProcessLookupError:
            pass
        except PermissionError:
            live.append((int(m.group(1)), str(claim_file.parent.name)))
    if live:
        raise SystemExit(f"runs from an earlier driver are still alive {live}; wait for them to finish or kill "
                         f"them, then relaunch")
    LOCK.write_text(f"{os.getpid()} {time.ctime()}\n")


def run_queue(jobs: list[dict], gpu_slots: list[str | None], threads: int, retries: int) -> list[dict]:
    from nanolm.sweep import claim, launch
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    queue = list(jobs)
    running: dict[int, tuple] = {}
    failed, attempts = [], {}
    t0 = time.time()
    done_n = 0
    try:
        while queue or running:
            for slot, gpu_id in enumerate(gpu_slots):
                while slot not in running and queue:
                    job = queue.pop(0)
                    if (job["run_dir"] / "metrics.json").exists():
                        continue
                    (job["run_dir"] / "CLAIM").unlink(missing_ok=True)   # we hold the lock: stale claims are ours
                    claim(job)
                    proc = launch(job, gpu_id)
                    (job["run_dir"] / "CLAIM").write_text(f"driver={os.getpid()} child={proc.pid}\n")
                    running[slot] = (job, proc, time.time())
                    dev_tag = f"gpu {gpu_id}" if gpu_id is not None else f"worker {slot}"
                    print(f"[run] start {job['sweep']}/{job['name']} s{job['seed']} ({dev_tag}) "
                          f"| queue {len(queue)} left | {(time.time() - t0) / 60:.1f} min elapsed", flush=True)
            time.sleep(3)
            for slot, (job, proc, ts) in list(running.items()):
                if proc.poll() is None:
                    continue
                del running[slot]
                mp = job["run_dir"] / "metrics.json"
                if proc.returncode == 0 and mp.exists():
                    m = json.loads(mp.read_text())
                    done_n += 1
                    (job["run_dir"] / "CLAIM").unlink(missing_ok=True)
                    print(f"[run] done  {job['sweep']}/{job['name']} s{job['seed']} | val_bpb {m['val_bpb']:.4f} | "
                          f"{(time.time() - ts) / 60:.1f} min", flush=True)
                else:
                    key = (job["sweep"], job["name"], job["seed"])
                    attempts[key] = attempts.get(key, 0) + 1
                    (job["run_dir"] / "CLAIM").unlink(missing_ok=True)
                    log_path = job["run_dir"] / "stdout.log"
                    tail = log_path.read_text(errors="replace").splitlines()[-3:] if log_path.exists() else ["no stdout.log"]
                    print(f"[run] FAIL  {key} rc={proc.returncode} attempt {attempts[key]}: {' | '.join(tail)}", flush=True)
                    if attempts[key] <= retries:
                        queue.insert(0, job)
                    else:
                        failed.append(job)
    except KeyboardInterrupt:
        for job, proc, _ in running.values():
            proc.terminate()
            (job["run_dir"] / "CLAIM").unlink(missing_ok=True)
        print("\n[run] interrupted; run the same command again to resume")
        raise SystemExit(130)
    print(f"[run] queue finished: {done_n} completed this session, {len(failed)} failed")
    return failed


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="4-step version, separate output names")
    ap.add_argument("--only", nargs="*", default=None, choices=SWEEPS)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"],
                    help="target device applied uniformly to all sweeps (default: cpu)")
    ap.add_argument("--precision", default="fp32", choices=["fp32", "bf16", "fp16"],
                    help="target precision applied uniformly to all sweeps (default: fp32)")
    ap.add_argument("--gpus", default="",
                    help="comma-separated CUDA GPU IDs, e.g. 0 or 0,1 (overrides --workers)")
    ap.add_argument("--workers", type=int, default=None,
                    help="parallel workers (default: 1 on cuda/mps, 2 on cpu)")
    ap.add_argument("--threads", type=int, default=4, help="OMP threads per worker")
    ap.add_argument("--retries", type=int, default=1)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--skip-preflight", action="store_true")
    args = ap.parse_args(argv)

    if args.gpus:
        gpu_slots: list[str | None] = [g.strip() for g in args.gpus.split(",") if g.strip()]
    else:
        n_workers = args.workers if args.workers is not None else (1 if args.device in ("cuda", "mps") else 2)
        gpu_slots = [None] * n_workers
    extra = runtime_overrides(args.device, args.precision)

    setup_nanolm()
    sweeps = args.only or SWEEPS
    jobs = []
    for name in sweeps:
        info, js = plan_jobs(name, args.smoke, extra=extra)
        for j in js:
            j["sweep"] = sweep_name(name, args.smoke)
            j["base_sweep"] = name
            jobs.append(j)
    todo = [j for j in jobs if not (j["run_dir"] / "metrics.json").exists()]
    todo.sort(key=lambda j: queue_order(j["base_sweep"], j["name"]))
    est = sum(est_minutes(j, j["base_sweep"]) for j in todo) / max(len(gpu_slots), 1) if not args.smoke else 5
    eta_note = f"~{est / 60:.1f} h (CPU rough)" if args.device == "cpu" else "GPU (faster than CPU estimate)"
    print(f"[plan] {len(jobs)} runs, {len(jobs) - len(todo)} already done, {len(todo)} to run | "
          f"device={args.device} precision={args.precision} | {len(gpu_slots)} worker(s) x {args.threads} threads | "
          f"estimate {eta_note}")
    if args.dry_run:
        for j in todo:
            print(f"   {j['sweep']}/{j['name']} s{j['seed']}  ~{est_minutes(j, j['base_sweep'])} min (cpu ref)")
        return 0

    acquire_lock()
    try:
        if not args.skip_preflight:
            preflight(args.smoke)
        warm_caches(sweeps, args.smoke, extra=extra)
        failed = run_queue(todo, gpu_slots, args.threads, args.retries) if todo else []
    finally:
        LOCK.unlink(missing_ok=True)

    env = dict(os.environ)
    flag = ["--smoke"] if args.smoke else []
    sw = ["--sweeps", *sweeps]
    dev_flags = ["--device", args.device, "--precision", args.precision]
    rc = subprocess.call([sys.executable, str(HW2 / "scripts/check_runs.py"), *sw, *dev_flags, *flag], env=env, cwd=COURSE)
    if rc != 0:
        print("[check] FAILED: results are not trustworthy until the failures above are resolved")
    subprocess.call([sys.executable, str(HW2 / "scripts/analyze_hw2.py"), *sw, *flag], env=env, cwd=COURSE)
    return 1 if (failed or rc) else 0


if __name__ == "__main__":
    sys.exit(main())
