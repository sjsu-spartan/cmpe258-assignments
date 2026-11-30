"""Shared helpers for the HW4 automation: paths, spec loading, config resolution, library hashes, pairing check, readers.

The library under nanolm_course/nanolm is used as is. The only edit made for HW4 is the default-off keys share_mlp and share_rank.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import sys
from pathlib import Path

import yaml

HW4 = Path(__file__).resolve().parents[1]
ASSIGN = HW4.parent
COURSE = ASSIGN / "nanolm_course"
SPEC = HW4 / "specs" / "hw4.yaml"
OUT_REAL = COURSE / "outputs" / "hw4_runs"
OUT_SMOKE = COURSE / "outputs" / "hw4_smoke"
LIB_FILES = ["nanolm/models/gpt.py", "nanolm/quant.py", "nanolm/config.py", "nanolm/optim.py", "nanolm/train.py",
             "nanolm/data.py", "nanolm/evaluate.py", "nanolm/device.py", "nanolm/compress.py"]


def setup_nanolm() -> None:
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
        raw["smoke_stack"] = smoke_over.pop("smoke_stack", [])
        raw = deep_merge(raw, smoke_over)
    return raw


def out_root(smoke: bool) -> Path:
    return OUT_SMOKE if smoke else OUT_REAL


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def library_hashes() -> dict:
    return {f: sha256_file(COURSE / f) for f in LIB_FILES}


def library_hash_note() -> str:
    return ("SHA-256 of the library files at the first run. The only HW4 edit is the default-off keys share_mlp and share_rank "
            "(config.py, models/gpt.py, tests); hw4/scripts/verify_default_off.py shows they change nothing when off.")


def spec_hash() -> str:
    return sha256_file(SPEC)


def base_config_path(spec: dict) -> str:
    return str((SPEC.parent / spec["base"]).resolve())


def override_args(over: dict) -> list[str]:
    return [f"{k}={json.dumps(v)}" for k, v in over.items()]


def arm_overrides(spec: dict, arm_names: list[str]) -> dict:
    """Union of the overrides of several arms, refusing a key set twice with different values."""
    out: dict = {}
    for n in arm_names:
        for k, v in spec["arms"][n]["overrides"].items():
            if k in out and out[k] != v:
                raise ValueError(f"arms {arm_names} set {k} to different values ({out[k]} and {v})")
            out[k] = v
    return out


def resolved_config(spec: dict, over: dict, extra: dict | None = None) -> dict:
    """The config nanolm would resolve for common + over + extra, as a plain dict."""
    setup_nanolm()
    from nanolm.config import load_config, to_dict
    args = override_args({**spec["common"], **over, **(extra or {})})
    return to_dict(load_config(base_config_path(spec), args))


def flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flatten(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def config_diff(a: dict, b: dict, ignore=("run_dir", "name", "seed", "tags", "device")) -> dict:
    fa, fb = flatten(a), flatten(b)
    return {k: (fa.get(k), fb.get(k)) for k in sorted(set(fa) | set(fb)) if k not in ignore and fa.get(k) != fb.get(k)}


_PAIR_CACHE: dict = {}


def paired_init(spec: dict, over_a: dict, over_b: dict, seed: int = 1337) -> bool:
    """True if two arms start from the same initialisation for the same seed: every tensor that exists in both has identical
    values, and one parameter set contains the other. Only then can runs be paired by seed."""
    key = (json.dumps(over_a, sort_keys=True), json.dumps(over_b, sort_keys=True), seed, spec["common"].get("model.dim"))
    if key in _PAIR_CACHE:
        return _PAIR_CACHE[key]
    setup_nanolm()
    import torch
    from nanolm.models import build_model

    def sd(over):
        cfg = resolved_config(spec, over)
        from nanolm.config import from_dict, RunConfig
        c = from_dict(RunConfig, cfg)
        c.model.vocab_size = 1024
        torch.manual_seed(seed)
        return build_model(c.model).state_dict()

    a, b = sd(over_a), sd(over_b)
    names_a, names_b = set(a), set(b)
    if not (names_a <= names_b or names_b <= names_a):
        res = False
    else:
        res = all(a[k].shape == b[k].shape and torch.equal(a[k], b[k]) for k in names_a & names_b)
    _PAIR_CACHE[key] = res
    return res


def stack_sig_dir(root: Path) -> Path:
    """Phase 2 jobs depend on THIS directory's DONE text (the stack members), not on the select job's own stamp, so re-running `select`
    with an unchanged stack does not make 15 to 21 finished phase 2 runs stale."""
    return root / "stack_sig"


def write_stack_sig(root: Path, members: list[str]) -> None:
    d = stack_sig_dir(root)
    d.mkdir(parents=True, exist_ok=True)
    text = json.dumps(sorted(members)) + "\n"
    f = d / "DONE"
    if not f.exists() or f.read_text() != text:                 # rewrite only on a real change: the text is the stamp
        f.write_text(text)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str))
    tmp.replace(path)


def read_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def run_metrics(out: Path):
    """metrics.json of one training job (the job directory holds run/ and stdout.log)."""
    return read_json(out / "run" / "metrics.json")
