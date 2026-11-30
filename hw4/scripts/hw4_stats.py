"""The pre-registered statistics of HW4, in one place so the selection script and the analysis cannot disagree.

All deltas are (treated minus reference) in bits per byte, so NEGATIVE is better. Rules (PLAN.txt):
  pooled sd      root mean square of the within-arm sample sds (ddof 1) over the BASELINE AND THE TECHNIQUE ARMS of the phase. Controls and the
                 exploratory arm are left out of the pool: they can never join the stack, and a simulation showed that one badly behaved control
                 (sd 0.01 instead of 0.0018) doubles the pooled sd and cuts the power to flag a true -0.006 effect from about 93 to 44 percent.
                 The all-arm pool is still computed and printed as a sensitivity number.
  paired verdict "helps" if every per-seed delta is negative and |mean delta| > 2 x pooled sd; "hurts" symmetrically; else "not resolved"
  unpaired       "helps" if every treated run is below every reference run and the difference of the means exceeds 2 x pooled sd; symmetric for "hurts"
  stack members  technique arms that "help" on the decision metric and whose artifact fits the budget
  additivity     predicted gain = sum of the members' solo deltas; "consistent with additive" if |measured - predicted| < 2 x the combined
                 standard error. The k solo deltas all subtract the SAME phase 1 baseline mean, so their errors are positively correlated:
                 var(sum of k deltas) = pooled1^2 (k + k^2) / n, not 2 k pooled1^2 / n. Phase 2 adds pooled2^2 (2 / n).
                 This is a weak check at n = 3 (the gap must be about as large as the whole predicted gain), so "consistent with additive"
                 is mostly absence of evidence. The solo deltas were selected for being good (winner's curse), which biases the prediction
                 toward a larger gain than the truth, so a sub-additive result can be a selection artefact.
"""
from __future__ import annotations

import math
from statistics import mean, stdev


def pooled_sd(groups: dict[str, list[float]]) -> float:
    var = [stdev(v) ** 2 for v in groups.values() if len(v) >= 2]
    return math.sqrt(sum(var) / len(var)) if var else float("nan")


def verdict_paired(ref: dict, arm: dict, pooled: float) -> dict:
    seeds = sorted(set(ref) & set(arm))
    d = [arm[s] - ref[s] for s in seeds]
    m = mean(d) if d else float("nan")
    thr = 2 * pooled
    if len(d) >= 2 and all(x < 0 for x in d) and abs(m) > thr:
        v = "helps"
    elif len(d) >= 2 and all(x > 0 for x in d) and abs(m) > thr:
        v = "hurts"
    else:
        v = "not resolved"
    return {"design": "paired", "n": len(d), "per_seed_delta": dict(zip(seeds, d)), "mean_delta": m, "threshold": thr, "verdict": v}


def verdict_unpaired(ref: dict, arm: dict, pooled: float) -> dict:
    r, a = list(ref.values()), list(arm.values())
    m = mean(a) - mean(r)
    thr = 2 * pooled
    if len(r) >= 2 and len(a) >= 2 and max(a) < min(r) and abs(m) > thr:
        v = "helps"
    elif len(r) >= 2 and len(a) >= 2 and min(a) > max(r) and abs(m) > thr:
        v = "hurts"
    else:
        v = "not resolved"
    return {"design": "unpaired", "n": min(len(r), len(a)), "per_seed_delta": None, "mean_delta": m, "threshold": thr, "verdict": v,
            "reference_range": [min(r), max(r)], "arm_range": [min(a), max(a)]}


def verdict(ref: dict, arm: dict, paired: bool, pooled: float) -> dict:
    return (verdict_paired if paired else verdict_unpaired)(ref, arm, pooled)


def pool_without_largest(groups: dict[str, list[float]]) -> tuple[float, str | None]:
    """Pooled sd with the single largest-variance arm left out, and that arm's name (sensitivity, as in HW2)."""
    var = {k: stdev(v) ** 2 for k, v in groups.items() if len(v) >= 2}
    if len(var) < 3:
        return float("nan"), None
    worst = max(var, key=var.get)
    rest = {k: v for k, v in groups.items() if k != worst}
    return pooled_sd(rest), worst


def select_stack(spec: dict, metric: dict, other: dict, artifact: dict, paired_flags: dict, budget_bytes: float) -> dict:
    """metric/other/artifact: arm -> {seed: value}. paired_flags: arm -> bool (empirical, from hw4_common.paired_init).
    Returns the full record of the selection, with every verdict, the sensitivity check and the member list."""
    base = spec["baseline"]
    groups_all = {a: [metric[a][s] for s in sorted(metric[a])] for a in metric}
    groups = {a: v for a, v in groups_all.items() if a == base or spec["arms"][a]["role"] == "technique"}      # the pre-registered pool
    pooled = pooled_sd(groups)
    pooled_all = pooled_sd(groups_all)                                                                          # sensitivity: every arm
    alt, worst = pool_without_largest(groups)
    per_arm, members = {}, []
    for name, a in spec["arms"].items():
        if name == base or name not in metric:
            continue
        v = verdict(metric[base], metric[name], paired_flags[name], pooled)
        pool_other = {k: [other[k][s] for s in sorted(other[k])] for k in other if k == base or spec["arms"][k]["role"] == "technique"}
        v_other = verdict(other[base], other[name], paired_flags[name], pooled_sd(pool_other))
        v_alt = verdict(metric[base], metric[name], paired_flags[name], alt) if alt == alt else None
        fits = all(b <= budget_bytes for b in artifact[name].values())
        sign_agree = (v["mean_delta"] < 0) == (v_other["mean_delta"] < 0)
        shown = v["verdict"] if a["role"] == "technique" else f"not tested ({a['role']})"
        per_arm[name] = {"role": a["role"], "paired": paired_flags[name], **v, "verdict": shown, "rule_verdict": v["verdict"], "fits_budget": fits, "max_artifact_bytes": max(artifact[name].values()),
                         "other_metric_mean_delta": v_other["mean_delta"], "other_metric_verdict": v_other["verdict"],
                         "metrics_agree_in_sign": sign_agree,
                         "verdict_without_largest_variance_arm": (v_alt or {}).get("verdict")}
        if a["role"] == "technique" and v["verdict"] == "helps" and fits:
            members.append(name)
    return {"decision_metric": spec["decision_metric"], "pooled_sd": pooled, "threshold": 2 * pooled,
            "pooled_sd_without_largest": alt, "largest_variance_arm": worst, "pooled_sd_all_arms": pooled_all,
            "pool": sorted(groups), "arms": per_arm, "members": members,
            "rule": "technique arms whose verdict on the decision metric is 'helps' and whose int6+lzma artifact fits the budget"}


def additivity(solo_deltas: dict[str, float], measured: float, pooled_phase1: float, pooled_phase2: float, n: int = 3) -> dict:
    """solo_deltas: member -> phase 1 delta (arm minus baseline). measured: phase 2 (stack minus fresh baseline)."""
    k = len(solo_deltas)
    predicted = sum(solo_deltas.values())
    var_pred = pooled_phase1 ** 2 * (k + k ** 2) / n          # k arm means plus k times the shared baseline mean
    var_meas = pooled_phase2 ** 2 * 2 / n
    se = math.sqrt(var_pred + var_meas)
    gap = measured - predicted
    return {"predicted": predicted, "measured": measured, "gap": gap, "combined_se": se, "k": k,
            "consistent_with_additive": bool(abs(gap) < 2 * se), "adds_up": bool(abs(gap) < 2 * se),
            "ratio_measured_to_predicted": (measured / predicted) if predicted else float("nan")}
