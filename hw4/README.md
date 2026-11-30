# HW4: Parameter Golf at the L5 scale (CMPE 258)

**Status.** The study is built and tested with a tiny model on CPU (`--smoke`: 52 jobs, 0 check failures, 9 negative tests that fire as designed). **It has not run on a GPU and
there are no results.** Read `PLAN.txt` for the design and the assumptions (A1 to A5) that the student has not confirmed, then `RUNBOOK.md` for the steps on the pod.

## What the study does

- **Phase 1** (seeds 1337, 42, 7): the baseline (L5) and nine arms, each alone, 3 seeds: `recur`, `leaky`, `vres`, `xsa`, `mlp3x`, `share2_r4` (the new idea), plus controls
  `share2` and `mlp1x` (the parameter-matched control) and the exploratory `share2_r4_mlp3x`. 30 runs.
- **Selection**: a script applies a pre-registered rule to phase 1. No judgement is involved. A student override is recorded as an override.
- **Phase 2** (fresh seeds 11, 23, 99): a fresh baseline, the stack, and the stack minus each member (leave-one-out). Then `nanolm.compress` on the baseline and stack checkpoints.
- **Outputs**: ablation table, stack against a fresh baseline with an additivity check, leave-one-out table, bytes table (bits x compressor and the quantization cost), the leaderboard row,
  and a config that reproduces the final model.

## The new technique (`model.share_mlp`, `model.share_rank`)

Groups of `share_mlp` consecutive layers share one MLP (the same fc and proj tensors). With `share_rank = r` each layer adds its own low-rank delta `(1/r) A B`, starting at zero.
Both keys default to off. `hw4/scripts/verify_default_off.py` shows that five configurations are unchanged with the keys off (bit-identical logits on the machine that made the
reference, names, shapes and 1e-5 logits elsewhere). The library edit is in `nanolm_course/nanolm/{config.py,models/gpt.py,tests/test_nanolm.py}`: 13 new tests, 44 pass.

A probe at the real L5 size (250 steps, CPU, seed 1337) found that without the `1/r` factor, Muon made the delta as large as the shared weight (`||delta|| / ||W||` up to 1.33), and with
the factor 0.27. The factor was added before any phase 1 run. The RUNBOOK repeats the probe at full length on the pod.

## Files

| path | content |
|---|---|
| `PLAN.txt` | design, assumptions, hypothesis, pre-registered rules, error rates, estimates, controls |
| `RUNBOOK.md` | pod setup, decisions to make first, probe, two-step run, how to read the selection, limits on claims |
| `specs/hw4.yaml` | the arms, seeds, pinned settings, and the tiny-model smoke overrides |
| `scripts/run_hw4.py` | the driver (preflight, phase 1, select, phase 2, compress, check, analysis); resumable; refuses changed spec, library, device, GPU or torch |
| `scripts/hw4_stats.py` | the pre-registered rules, used by the selection script, the checker and the analysis |
| `scripts/select_stack.py`, `check_runs.py`, `analyze_hw4.py`, `monitor.py` | selection, verification, tables and figures, progress view |
| `scripts/verify_default_off.py`, `probe_delta_scale.py` | default-off proof; delta-size probe |
| `tests/test_hw4_stats.py` | 10 tests of the rules on synthetic numbers (`python -m pytest hw4/tests -q`) |
| `reference/` | reference outputs of the unmodified library for the default-off proof |

## Run it

```bash
cd courses/CMPE258-DeepLearning/assignments
python hw4/scripts/run_hw4.py --smoke                          # pipeline test with a tiny model (CPU, about 4 minutes)
python hw4/scripts/run_hw4.py --device cuda --dry-run          # on the pod: preflight and the job list
python hw4/scripts/run_hw4.py --device cuda --only p1 select   # phase 1 and the selection, then read selection.json
python hw4/scripts/run_hw4.py --device cuda                    # phase 2, compress, check, analysis
```

Reports are LaTeX and are written after the numbers exist. This folder has no report text.
