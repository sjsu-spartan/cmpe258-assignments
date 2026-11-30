"""Tests of the pre-registered HW4 rules on synthetic numbers. Run:  python -m pytest hw4/tests -q"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import hw4_stats as S  # noqa: E402

REF = {1: 1.600, 2: 1.602, 3: 1.598}


def arm(delta, noise=(0.0, 0.001, -0.001)):
    return {s: REF[s] + delta + n for s, n in zip((1, 2, 3), noise)}


def test_pooled_sd_is_rms_of_within_arm_sds():
    g = {"a": [1.0, 1.1, 0.9], "b": [2.0, 2.2, 1.8]}
    assert math.isclose(S.pooled_sd(g), math.sqrt((0.1 ** 2 + 0.2 ** 2) / 2))


def test_paired_helps_hurts_and_not_resolved():
    p = 0.002
    assert S.verdict_paired(REF, arm(-0.01), p)["verdict"] == "helps"
    assert S.verdict_paired(REF, arm(+0.01), p)["verdict"] == "hurts"
    assert S.verdict_paired(REF, arm(-0.001), p)["verdict"] == "not resolved"          # mean below 2 x pooled sd
    mixed = {1: REF[1] - 0.02, 2: REF[2] + 0.001, 3: REF[3] - 0.02}                    # large mean but one seed worse
    assert S.verdict_paired(REF, mixed, p)["verdict"] == "not resolved"


def test_unpaired_needs_complete_separation():
    p = 0.002
    assert S.verdict_unpaired(REF, arm(-0.02), p)["verdict"] == "helps"
    assert S.verdict_unpaired(REF, arm(+0.02), p)["verdict"] == "hurts"
    overlapping = {1: 1.58, 2: 1.601, 3: 1.57}                                          # mean far below, but one run inside the reference range
    assert S.verdict_unpaired(REF, overlapping, p)["verdict"] == "not resolved"


def test_select_stack_respects_role_budget_and_rule():
    spec = {"baseline": "baseline", "decision_metric": "m", "arms": {
        "baseline": {"role": "baseline"}, "good": {"role": "technique"}, "too_big": {"role": "technique"},
        "ctl": {"role": "control"}, "flat": {"role": "technique"}, "bad": {"role": "technique"}}}
    metric = {"baseline": REF, "good": arm(-0.02), "too_big": arm(-0.02), "ctl": arm(-0.02), "flat": arm(0.0), "bad": arm(+0.02)}
    art = {k: {1: 6.0e6, 2: 6.0e6, 3: 6.0e6} for k in metric}
    art["too_big"] = {1: 7.0e6, 2: 7.0e6, 3: 7.0e6}
    sel = S.select_stack(spec, metric, metric, art, {k: True for k in metric}, 6.5e6)
    assert sel["members"] == ["good"]                       # not the control, not the one that does not fit, not flat, not harmful
    assert sel["arms"]["bad"]["verdict"] == "hurts" and sel["arms"]["flat"]["verdict"] == "not resolved"
    assert sel["arms"]["too_big"]["fits_budget"] is False and sel["arms"]["too_big"]["verdict"] == "helps"


def test_metric_disagreement_is_flagged():
    spec = {"baseline": "baseline", "decision_metric": "m", "arms": {"baseline": {"role": "baseline"}, "x": {"role": "technique"}}}
    metric = {"baseline": REF, "x": arm(-0.02)}
    other = {"baseline": REF, "x": arm(+0.02)}                # the other metric moves the other way
    art = {k: {1: 1, 2: 1, 3: 1} for k in metric}
    sel = S.select_stack(spec, metric, other, art, {"baseline": True, "x": True}, 6.5e6)
    assert sel["arms"]["x"]["metrics_agree_in_sign"] is False


def test_additivity_consistent_and_not():
    ok = S.additivity({"a": -0.010, "b": -0.008}, -0.017, 0.002, 0.002)
    assert ok["consistent_with_additive"] and math.isclose(ok["predicted"], -0.018)
    bad = S.additivity({"a": -0.010, "b": -0.008}, -0.040, 0.002, 0.002)               # tutorial-style "more than the sum of the parts"
    assert not bad["consistent_with_additive"] and bad["ratio_measured_to_predicted"] > 2


def test_additivity_se_counts_the_shared_baseline():
    # k solo deltas share one phase 1 baseline mean, so var = pooled1^2 (k + k^2) / n, which is larger than the independent 2 k pooled1^2 / n for k > 1
    for k in (2, 3, 4):
        r = S.additivity({f"m{i}": -0.005 for i in range(k)}, -0.005 * k, 0.002, 0.0)
        assert math.isclose(r["combined_se"], 0.002 * math.sqrt((k + k * k) / 3))
        assert r["combined_se"] > 0.002 * math.sqrt(2 * k / 3) - 1e-12


def test_control_and_exploratory_arms_get_no_verdict_word():
    spec = {"baseline": "baseline", "decision_metric": "m", "arms": {"baseline": {"role": "baseline"}, "ctl": {"role": "control"},
                                                                       "exp": {"role": "exploratory"}, "t": {"role": "technique"}}}
    metric = {"baseline": REF, "ctl": arm(-0.02), "exp": arm(+0.02), "t": arm(-0.02)}
    art = {k: {1: 1, 2: 1, 3: 1} for k in metric}
    sel = S.select_stack(spec, metric, metric, art, {k: True for k in metric}, 6.5e6)
    assert sel["arms"]["ctl"]["verdict"] == "not tested (control)" and sel["arms"]["exp"]["verdict"] == "not tested (exploratory)"
    assert sel["arms"]["t"]["verdict"] == "helps" and sel["members"] == ["t"]


def test_pool_without_largest_names_the_noisiest_arm():
    g = {"a": [1, 1.001, 0.999], "b": [1, 1.0012, 0.9988], "c": [1, 1.05, 0.95]}
    alt, worst = S.pool_without_largest(g)
    assert worst == "c" and alt < S.pooled_sd(g)


def test_noisy_control_does_not_inflate_the_pre_registered_pool():
    spec = {"baseline": "baseline", "decision_metric": "m", "arms": {"baseline": {"role": "baseline"}, "good": {"role": "technique"},
                                                                       "noisy_ctl": {"role": "control"}}}
    noisy = {1: REF[1] + 0.05, 2: REF[2] - 0.05, 3: REF[3]}                          # a control with a large spread
    metric = {"baseline": REF, "good": arm(-0.012), "noisy_ctl": noisy}
    art = {k: {1: 1, 2: 1, 3: 1} for k in metric}
    sel = S.select_stack(spec, metric, metric, art, {k: True for k in metric}, 6.5e6)
    assert sel["pool"] == ["baseline", "good"]                                       # the control is not in the pool
    assert sel["pooled_sd_all_arms"] > 5 * sel["pooled_sd"]                          # but the sensitivity number shows what it would have done
    assert sel["members"] == ["good"]                                                # so the real helper is still found
