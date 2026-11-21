"""Progress monitor for the HW3 driver. Read-only: it only looks at files under the output tree.

    python hw3/scripts/monitor.py            # one snapshot
    python hw3/scripts/monitor.py --watch    # refresh every 30 s
    python hw3/scripts/monitor.py --smoke

Per stage: jobs done / running / failed / pending. For the running job it shows the last progress line of its log.
The driver writes the id of the job it is running and its child pid to driver_state.json and clears both when the job
ends. A job is "running" only if it is that job and the pid is alive; "stale" if it has a DONE marker that no longer
matches its prerequisites; "failed" if it has a stdout.log, no DONE, and is not the running job.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from hw3_common import load_spec, out_root, read_json, setup_nanolm  # noqa: E402

PROGRESS = re.compile(r"(step\s+\d+ \||eval step|\[eval\]|Running loglikelihood|Running generate_until|\d+%\|)")


def alive(pid) -> bool:
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def last_progress(log: Path) -> str:
    if not log.exists():
        return "starting"
    lines = log.read_bytes()[-6000:].decode(errors="replace").replace("\r", "\n").splitlines()
    hits = [l.strip() for l in lines if PROGRESS.search(l)]
    return (hits[-1] if hits else (lines[-1].strip() if lines else "starting"))[:150]


def snapshot(smoke: bool) -> str:
    setup_nanolm()
    import run_hw3
    root = out_root(smoke)
    env = read_json(root / "env.json")
    if env is None:
        return f"no env.json under {root}: the driver has not started"
    spec = load_spec(smoke)
    jobs = run_hw3.plan(spec, root, env["device"], env["dtype"], smoke, None)
    state = read_json(root / "driver_state.json") or {}
    child, driver_up = state.get("child"), alive(state.get("pid"))
    lines = [f"device={env['device']} dtype={env['dtype']} gpu={env.get('gpu')} | driver {'running' if driver_up else 'NOT running'}"]
    stages: dict[str, dict[str, list]] = {}
    current = state.get("job") if (driver_up and alive(child)) else None     # the one job the driver is running right now
    for j in jobs:
        st = stages.setdefault(j.stage, {"done": [], "running": [], "stale": [], "failed": [], "pending": []})
        if j.done:
            st["done"].append(j)
        elif (j.out / "DONE").exists():
            st["stale"].append(j)                       # finished, but a prerequisite was re-run afterwards
        elif j.id == current:
            st["running"].append(j)
        elif (j.out / "stdout.log").exists():
            st["failed"].append(j)                      # started before, no DONE, and not the job running now
        else:
            st["pending"].append(j)
    for name, st in stages.items():
        lines.append(f"{name:11s} {len(st['done'])}/{sum(len(v) for v in st.values())} done | {len(st['running'])} running | "
                     f"{len(st['stale'])} stale | {len(st['failed'])} failed | {len(st['pending'])} pending")
        for j in st["running"]:
            lines.append(f"    running {j.key}: {last_progress(j.out / 'stdout.log')}")
        for j in st["stale"]:
            lines.append(f"    STALE {j.key}: a prerequisite was re-run; the driver will redo it")
        for j in st["failed"]:
            lines.append(f"    FAILED {j.key}: see {j.out / 'stdout.log'}")
    return "\n".join(lines)


def main(argv=None) -> None:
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
