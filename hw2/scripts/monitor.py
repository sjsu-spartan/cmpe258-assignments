"""Progress monitor for the HW2 sweeps. Read-only: it only looks at files under outputs/.

    python hw2/scripts/monitor.py            # one snapshot
    python hw2/scripts/monitor.py --watch    # refresh every 30 s (Ctrl-C to stop)

For each sweep: finished / running / failed / pending runs, the step and loss of each running run,
a recent-throughput figure from its train_log, and an ETA for the whole queue from the mean
duration of finished runs of the same kind.
"""
from __future__ import annotations

import argparse
import json
import re
import os
import time
from pathlib import Path

from hw2_common import SWEEP_ROOT, SWEEPS, plan_jobs, setup_nanolm, sweep_name

STEP_RE = re.compile(r"^step\s+(\d+) \| loss ([\d.]+)")


def child_alive(rd: Path) -> bool:
    m = re.search(r"child=(\d+)", (rd / "CLAIM").read_text())
    if m:
        try:
            os.kill(int(m.group(1)), 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
    logs = [rd / n for n in ("stdout.log", "train_log.jsonl", "eval_log.jsonl") if (rd / n).exists()]
    return bool(logs) and time.time() - max(f.stat().st_mtime for f in logs) < 1800


def tail_progress(run_dir: Path):
    log = run_dir / "stdout.log"
    if not log.exists():
        return None
    step = loss = None
    for line in log.read_text(errors="replace").splitlines()[-200:]:
        m = STEP_RE.match(line)
        if m:
            step, loss = int(m.group(1)), float(m.group(2))
    return step, loss


def snapshot(smoke: bool = False) -> str:
    setup_nanolm()
    lines, total_eta = [], 0.0
    for name in SWEEPS:
        try:
            info, jobs = plan_jobs(name, smoke)
        except Exception as e:                       # sweep not planned yet or config error
            lines.append(f"{sweep_name(name, smoke)}: cannot plan ({e})")
            continue
        done, running, failed, pending, durs = [], [], [], [], []
        for j in jobs:
            rd = j["run_dir"]
            if (rd / "metrics.json").exists():
                m = json.loads((rd / "metrics.json").read_text())
                done.append(j)
                durs.append(m["train_time_sec"] + m.get("eval_time_sec", 0))
            elif (rd / "CLAIM").exists():
                (running if child_alive(rd) else failed).append(j)
            elif (rd / "stdout.log").exists():
                failed.append(j)
            else:
                pending.append(j)
        mean = sum(durs) / len(durs) if durs else None
        eta = (mean * (len(pending) + 0.5 * len(running)) / 60) if mean else None
        total_eta += eta or 0
        lines.append(f"{sweep_name(name, smoke)}: {len(done)}/{len(jobs)} done | {len(running)} running | "
                     f"{len(failed)} failed/stalled | {len(pending)} pending"
                     + (f" | mean run {mean / 60:.1f} min, ETA ~{eta:.0f} min" if eta is not None else ""))
        for j in running:
            p = tail_progress(j["run_dir"])
            ms = j["run_dir"] / "config.yaml"
            lines.append(f"    running {j['name']} s{j['seed']}: " + (f"step {p[0]} loss {p[1]:.3f}" if p and p[0] else "starting"))
        for j in failed:
            lines.append(f"    FAILED/STALLED {j['name']} s{j['seed']} -> {j['run_dir'] / 'stdout.log'}")
    lines.append(f"total ETA (serial, sweeps with timing data): ~{total_eta:.0f} min")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--interval", type=int, default=30)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args(argv)
    if not args.watch:
        print(snapshot(args.smoke))
        return
    try:
        while True:
            print("\033[2J\033[H" + time.strftime("%H:%M:%S") + "\n" + snapshot(args.smoke), flush=True)
            time.sleep(args.interval)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
