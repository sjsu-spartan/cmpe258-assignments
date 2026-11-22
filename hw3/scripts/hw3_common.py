"""Shared helpers for the HW3 automation: paths, spec loading, run-state, lm_eval result and per-item readers.

The library (nanolm_course/nanolm) is never edited. Every wrapper imports from it and adds behaviour outside it.
"""
from __future__ import annotations

import copy
import json
import math
import os
import re
import sys
from pathlib import Path

import yaml

HW3 = Path(__file__).resolve().parents[1]
ASSIGN = HW3.parent
COURSE = ASSIGN / "nanolm_course"
SPEC = HW3 / "specs" / "hw3.yaml"
OUT_REAL = COURSE / "outputs" / "hw3_runs"
OUT_SMOKE = COURSE / "outputs" / "hw3_smoke"
TINY = COURSE / "outputs" / "hw3" / "tiny"


def setup_nanolm() -> None:
    """Make `import nanolm` work and run from the directory the configs expect (relative data/, outputs/)."""
    if str(COURSE) not in sys.path:
        sys.path.insert(0, str(COURSE))
    os.chdir(COURSE)
    os.environ["PYTHONPATH"] = os.pathsep.join([str(COURSE), os.environ.get("PYTHONPATH", "")]).rstrip(os.pathsep)


def deep_merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in b.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def load_spec(smoke: bool = False) -> dict:
    raw = yaml.safe_load(SPEC.read_text())
    smoke_over = raw.pop("smoke", {})
    if smoke:
        raw = deep_merge(raw, smoke_over)
        txt = yaml.safe_dump(raw).replace("${TINY}", str(TINY))
        raw = yaml.safe_load(txt)
    return raw


def out_root(smoke: bool) -> Path:
    return OUT_SMOKE if smoke else OUT_REAL


def dtype_name(dtype: str) -> str:
    return {"fp32": "float32", "bf16": "bfloat16", "fp16": "float16"}[dtype]


def ft_dtype(dtype: str) -> str:
    """finetune.py spelling of the weight dtype."""
    return {"fp32": "fp32", "bf16": "bf16", "fp16": "fp16"}[dtype]


# ------------------------------------------------------------------ lm_eval results and per-item samples
def find_results(job_dir: Path) -> Path | None:
    files = sorted(job_dir.rglob("results_*.json"))
    return files[-1] if files else None


def read_results(job_dir: Path) -> dict | None:
    f = find_results(job_dir)
    return json.loads(f.read_text()) if f else None


def read_samples(job_dir: Path, task: str) -> list[dict]:
    """Per-item records of one task (the newest samples file). Items are keyed by doc_id."""
    files = sorted(job_dir.rglob(f"samples_{task}_*.jsonl"))
    if not files:
        return []
    with files[-1].open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def item_vector(samples: list[dict], metric: str, filter_name: str | None = None) -> dict[int, float]:
    """doc_id -> 0/1 for one metric. For gsm8k two filters exist (flexible-extract, strict-match)."""
    out = {}
    for r in samples:
        if filter_name and r.get("filter") != filter_name:
            continue
        if metric in r:
            out[int(r["doc_id"])] = float(r[metric])
    return out


def mean_se(vec: dict[int, float]) -> tuple[float, float, int]:
    n = len(vec)
    p = sum(vec.values()) / n if n else float("nan")
    return p, (math.sqrt(p * (1 - p) / n) if n else float("nan")), n


def paired_diff(a: dict[int, float], b: dict[int, float]) -> dict:
    """Paired difference b minus a on the shared doc_ids: mean, SE of the paired difference, and McNemar counts."""
    ids = sorted(set(a) & set(b))
    d = [b[i] - a[i] for i in ids]
    n = len(d)
    if n < 2:
        return {"n": n}
    mean = sum(d) / n
    var = sum((x - mean) ** 2 for x in d) / (n - 1)
    b01 = sum(1 for i in ids if a[i] == 0 and b[i] == 1)      # wrong in a, right in b
    b10 = sum(1 for i in ids if a[i] == 1 and b[i] == 0)      # right in a, wrong in b
    p_mcnemar = float("nan")
    if b01 + b10 > 0:
        try:
            from scipy.stats import binomtest
            p_mcnemar = float(binomtest(min(b01, b10), b01 + b10, 0.5).pvalue)
        except Exception:
            pass
    return {"n": n, "mean_diff": mean, "se_diff": math.sqrt(var / n), "only_b_right": b01, "only_a_right": b10,
            "mcnemar_p_exact": p_mcnemar}


def mmlu_item_vector(job_dir: Path, metric: str = "acc") -> dict[str, float]:
    """MMLU spans 57 subtasks whose doc_ids restart at 0, so the key is (subtask, doc_id)."""
    out = {}
    for f in sorted(job_dir.rglob("samples_mmlu_*.jsonl")):
        m = re.match(r"samples_(mmlu_[a-z0-9_]+?)_\d{4}-", f.name)
        sub = m.group(1) if m else f.name
        with f.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    if metric in r:
                        out[f"{sub}:{r['doc_id']}"] = float(r[metric])
    return out


def n_samples(res: dict, task: str) -> int | None:
    ns = res.get("n-samples", {})
    if task in ns:
        return int(ns[task]["effective"])
    subs = [v["effective"] for k, v in ns.items() if k.startswith(task + "_")]
    return int(sum(subs)) if subs else None


# ------------------------------------------------------------------ run-state files
def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str))
    tmp.replace(path)


def read_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None
