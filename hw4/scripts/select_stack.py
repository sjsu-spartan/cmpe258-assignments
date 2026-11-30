"""Stack selection for HW4: apply the pre-registered rule (hw4_stats.select_stack) to the finished phase 1 runs.

    python hw4/scripts/select_stack.py --root nanolm_course/outputs/hw4_runs [--override leaky vres]

Writes <root>/select/selection.json: every arm's verdict on the decision metric and on the other metric, whether its artifact fits, the
pooled sd (and the same without the largest-variance arm), the rule's members, and the members actually used. An override (a student
decision that deviates from the rule) is recorded as such in the file and is shown in the analysis. No other script chooses the stack.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import hw4_stats as S  # noqa: E402
from hw4_common import load_spec, paired_init, read_json, run_metrics, setup_nanolm, write_json, write_stack_sig  # noqa: E402


def collect(root: Path, spec: dict, key: str, phase: str = "p1", seeds=None) -> dict:
    out: dict = {}
    for arm in spec["arms"]:
        for seed in (seeds or spec["phase1_seeds"]):
            m = run_metrics(root / phase / f"{arm}_s{seed}")
            if m is None:
                raise SystemExit(f"missing phase 1 result for {arm} seed {seed}")
            v = float(m[key])
            if v != v or v in (float("inf"), float("-inf")):
                raise SystemExit(f"{arm} seed {seed}: {key} is not finite ({v}); fix or re-run that job before selecting")
            out.setdefault(arm, {})[seed] = v
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--override", nargs="*", default=None)
    args = ap.parse_args(argv)
    setup_nanolm()
    spec = load_spec(args.smoke)
    root = Path(args.root)
    dm, om = spec["decision_metric"], spec["other_metric"]
    metric, other = collect(root, spec, dm), collect(root, spec, om)
    artifact = collect(root, spec, "artifact_bytes")
    base_over = spec["arms"][spec["baseline"]]["overrides"]
    flags = {a: bool(paired_init(spec, base_over, spec["arms"][a]["overrides"])) for a in spec["arms"] if a != spec["baseline"]}
    budget = spec["budget"]["artifact_mb"] * 1e6
    sel = S.select_stack(spec, metric, other, artifact, flags, budget)
    rule_members = list(sel["members"])
    members = list(args.override) if args.override else rule_members
    for m in members:
        if m not in spec["arms"] or spec["arms"][m]["role"] != "technique":
            raise SystemExit(f"override member {m!r} must be an arm with role 'technique' (controls and the exploratory arm cannot join the stack)")
    solo = {m: sel["arms"][m]["mean_delta"] for m in members}
    record = {**sel, "rule_members": rule_members, "stack_members": members, "overridden": bool(args.override) and members != rule_members,
              "override_requested": args.override, "solo_deltas_phase1": solo, "phase1_seeds": spec["phase1_seeds"],
              "metric_values": {a: {str(s): v for s, v in d.items()} for a, d in metric.items()},
              "other_metric_values": {a: {str(s): v for s, v in d.items()} for a, d in other.items()},
              "artifact_bytes": {a: {str(s): v for s, v in d.items()} for a, d in artifact.items()}}
    write_json(root / "select" / "selection.json", record)
    write_stack_sig(root, members)
    print(f"[select] decision metric {dm}: pooled sd {sel['pooled_sd']:.5f} over {sel['pool']} -> threshold {sel['threshold']:.5f}; "
          f"all-arm pool (sensitivity) {sel['pooled_sd_all_arms']:.5f}; without the noisiest of the pool ({sel['largest_variance_arm']}) {sel['pooled_sd_without_largest']:.5f}")
    for a, r in sel["arms"].items():
        print(f"[select] {a:16s} {r['role']:11s} paired={str(r['paired']):5s} delta {r['mean_delta']:+.5f} -> {r['verdict']:12s} fits={r['fits_budget']} "
              f"other-metric delta {r['other_metric_mean_delta']:+.5f}")
    print(f"[select] rule members: {rule_members} | stack members used: {members}{'  (OVERRIDE)' if record['overridden'] else ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
