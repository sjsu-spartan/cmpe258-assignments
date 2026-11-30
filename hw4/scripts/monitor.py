"""Read-only progress view for the HW4 driver.

    python hw4/scripts/monitor.py [--watch] [--smoke]

A job is "running" only if it is the job the driver recorded in driver_state.json and that pid is alive; "stale" if it has a DONE marker that no
longer matches its prerequisites; "failed" if it has a stdout.log, no DONE and is not the running job. Training jobs show the last step line.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from hw4_common import load_spec, out_root, read_json, setup_nanolm  # noqa: E402

PROGRESS = re.compile(r"(step\s+\d+ \||eval step|\[final\]|\[export\]|stride|int\d)")


def alive(pid) -> bool:
    try:
        os.kill(int(pid), 0)
        return True
    except (ProcessLookupError, TypeError, ValueError):
        return False
    except PermissionError:
        return True


def last_progress(log: Path) -> str:
    if not log.exists():
        return "starting"
    lines = log.read_bytes()[-5000:].decode(errors="replace").replace("\r", "\n").splitlines()
    hits = [l.strip() for l in lines if PROGRESS.search(l)]
    return (hits[-1] if hits else (lines[-1].strip() if lines else "starting"))[:140]


def snapshot(smoke: bool) -> str:
    setup_nanolm()
    import run_hw4
    root = out_root(smoke)
    env = read_json(root / "env.json")
    if env is None:
        return f"no env.json under {root}: the driver has not started"
    spec = load_spec(smoke)
    sel = read_json(root / "select" / "selection.json")
    jobs = run_hw4.plan(spec, root, env["device"], smoke, None, (sel or {}).get("override_requested") or (spec.get("smoke_stack") if smoke else None))
    state = read_json(root / "driver_state.json") or {}
    current = state.get("job") if (alive(state.get("pid")) and alive(state.get("child"))) else None
    lines = [f"device={env['device']} gpu={env.get('gpu')} | driver {'running' if alive(state.get('pid')) else 'NOT running'}"
             + (f" | stack: {sel['stack_members']}{' (override)' if sel.get('overridden') else ''}" if sel else " | stack: not selected yet")]
    stages: dict = {}
    for j in jobs:
        st = stages.setdefault(j.stage, {"done": [], "running": [], "stale": [], "failed": [], "pending": []})
        if j.done:
            st["done"].append(j)
        elif (j.out / "DONE").exists():
            st["stale"].append(j)
        elif j.id == current:
            st["running"].append(j)
        elif (j.out / "stdout.log").exists():
            st["failed"].append(j)
        else:
            st["pending"].append(j)
    for name, st in stages.items():
        lines.append(f"{name:9s} {len(st['done'])}/{sum(len(v) for v in st.values())} done | {len(st['running'])} running | "
                     f"{len(st['stale'])} stale | {len(st['failed'])} failed | {len(st['pending'])} pending")
        for j in st["running"]:
            lines.append(f"    running {j.key}: {last_progress(j.out / 'stdout.log')}")
        for j in st["stale"]:
            lines.append(f"    STALE {j.key}")
        for j in st["failed"]:
            lines.append(f"    FAILED {j.key}: see {j.out / 'stdout.log'}")
    if sel is None:
        lines.append("phase 2 jobs appear after the select stage (they depend on the chosen stack)")
    return "\n".join(lines)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--interval", type=int, default=30)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    if not a.watch:
        print(snapshot(a.smoke))
        return
    try:
        while True:
            print("\033[2J\033[H" + time.strftime("%H:%M:%S") + "\n" + snapshot(a.smoke), flush=True)
            time.sleep(a.interval)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
