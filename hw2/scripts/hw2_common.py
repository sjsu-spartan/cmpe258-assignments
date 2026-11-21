"""Shared helpers for the HW2 automation (paths, sweep specs, smoke mode, run loading).

Nothing here edits nanolm. Sweeps are plain nanolm sweep files in hw2/sweeps/; smoke mode writes
renamed, shrunken copies of them so smoke runs can never be mistaken for real results.
"""
from __future__ import annotations

import copy
import json
import os
import sys
from pathlib import Path

import yaml

HW2 = Path(__file__).resolve().parents[1]
COURSE = HW2.parent / "nanolm_course"
SWEEP_DIR = HW2 / "sweeps"
SWEEP_ROOT = COURSE / "outputs" / "nanolm" / "sweeps"
SMOKE_DIR = COURSE / "outputs" / "hw2_smoke"
SWEEPS = ["hw2_t0_replication", "hw2_t1_tokenizers", "hw2_t2_recipe", "hw2_t3_scaling"]

# One sanity reference from the tutorial (laptop/L4q_gpt_fineweb_quick), see hw2_t0_replication.yaml.
REPLICATION_REF_BPB = 1.879
REPLICATION_TOL = 0.02

# Map config precision names to the string emitted by nanolm.device.DeviceInfo.__str__
PRECISION_STR = {"fp32": "fp32", "bf16": "bfloat16", "fp16": "float16"}

SMOKE_COMMON = {
    "train.max_steps": 4, "train.eval_every": 2, "train.eval_tokens": 16384, "train.warmup_steps": 2,
    "train.log_every": 1, "eval.final_eval_tokens": 16384,
}


def runtime_overrides(device: str | None = None, precision: str | None = None) -> list[str]:
    """Build nanolm CLI overrides for device/precision without editing the sweep YAMLs."""
    extra = []
    if device:
        extra.append(f"device={device}")
    if precision:
        extra.append(f"precision={precision}")
    return extra


def setup_nanolm() -> None:
    """Make `import nanolm` work and run from the directory the configs expect (relative data/, outputs/)."""
    if str(COURSE) not in sys.path:
        sys.path.insert(0, str(COURSE))
    os.chdir(COURSE)
    os.environ["PYTHONPATH"] = os.pathsep.join([str(COURSE), os.environ.get("PYTHONPATH", "")]).rstrip(os.pathsep)


def spec_path(name: str, smoke: bool = False) -> Path:
    src = SWEEP_DIR / f"{name}.yaml"
    if not smoke:
        return src
    SMOKE_DIR.mkdir(parents=True, exist_ok=True)
    spec = yaml.safe_load(src.read_text())
    spec["name"] = "smoke_" + spec["name"]
    spec["base"] = str((src.parent / spec["base"]).resolve())
    spec["common"] = {**(spec.get("common") or {}), **SMOKE_COMMON}
    for r in spec["runs"]:
        ov = r.get("overrides") or {}
        if "train.max_steps" in ov:                          # keep the 2x-steps / short-run rows distinct
            ov["train.max_steps"] = max(2, int(ov["train.max_steps"]) // 250)
        if "train.warmup_steps" in ov:                       # keep scaled warmup < max_steps and distinct from SMOKE_COMMON
            ms = int(ov.get("train.max_steps", SMOKE_COMMON["train.max_steps"]))
            ov["train.warmup_steps"] = max(1, min(int(ov["train.warmup_steps"]) // 250, ms - 1))
        if ov:
            r["overrides"] = ov
    dst = SMOKE_DIR / f"{spec['name']}.yaml"
    dst.write_text(yaml.safe_dump(spec, sort_keys=False))
    return dst


def sweep_name(name: str, smoke: bool) -> str:
    return ("smoke_" + name) if smoke else name


def plan_jobs(name: str, smoke: bool = False, only=None, seeds=None, extra=None):
    """Resolve a sweep exactly like `python -m nanolm.sweep` does (validates every config)."""
    setup_nanolm()
    from nanolm.sweep import plan
    return plan(str(spec_path(name, smoke)), only, extra, seeds)


def flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        else:
            out[key] = v
    return out


def config_diff(a: dict, b: dict, ignore=("run_dir", "name", "seed", "tags")) -> dict:
    fa, fb = flatten(a), flatten(b)
    return {k: (fa.get(k), fb.get(k)) for k in sorted(set(fa) | set(fb))
            if k not in ignore and fa.get(k) != fb.get(k)}


def resolved_config(name: str, run: str, seed: int, smoke: bool = False, extra=None) -> dict:
    """The config nanolm would resolve for (sweep, run, seed), as a dict."""
    setup_nanolm()
    from nanolm.config import load_config, to_dict
    info, jobs = plan_jobs(name, smoke, extra=extra)
    for j in jobs:
        if j["name"] == run and j["seed"] == seed:
            return to_dict(load_config(j["config"], j["args"]))
    raise KeyError(f"{name}/{run} seed {seed} not in sweep")


def load_run(run_dir: Path) -> dict | None:
    mf = run_dir / "metrics.json"
    if not mf.exists():
        return None
    import pandas as pd
    r = {"metrics": json.loads(mf.read_text()), "dir": run_dir}
    r["config"] = yaml.safe_load((run_dir / "config.yaml").read_text())
    mj = run_dir / "meta.json"
    r["meta"] = json.loads(mj.read_text()) if mj.exists() else {}
    for key, fn in (("eval", "eval_log.jsonl"), ("train", "train_log.jsonl")):
        f = run_dir / fn
        r[key] = pd.read_json(f, lines=True) if f.exists() and f.stat().st_size else pd.DataFrame()
    return r


def load_sweep(name: str, smoke: bool = False) -> list[dict]:
    root = SWEEP_ROOT / sweep_name(name, smoke)
    runs = []
    if not root.exists():
        return runs
    for d in sorted(root.iterdir()):
        if d.is_dir() and "_s" in d.name:
            r = load_run(d)
            if r:
                r["run"], r["seed"], r["sweep"] = r["metrics"]["name"], r["metrics"]["seed"], name
                runs.append(r)
    return runs


def data_meta(run: dict) -> dict | None:
    """The tokenized-cache meta.json a run used (n_train_tokens, n_val_tokens, bytes per token...).
    Only for text sources; FineWeb shards are read from the shard files themselves."""
    tag = run["metrics"].get("dataset")
    cache = COURSE / run["config"]["data"]["cache_dir"] / str(tag) / "meta.json"
    return json.loads(cache.read_text()) if cache.exists() else None
