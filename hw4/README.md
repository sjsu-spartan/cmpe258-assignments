# HW4: Parameter Golf at the L5 scale (CMPE 258)

**Status.** Complete on an `NVIDIA GeForce RTX 4090` (`fp32`, `torch 2.8.0+cu128`, `52/52` jobs finished, `0` failures, `1` documented `--override-stack xsa vres leaky` warning). Final stack (`xsa + vres + leaky`) reaches **`1.5712 +- 0.0012` sliding int6+lzma bpb** (`1.5699` float vs. `1.5932` fresh baseline, `-0.0233` bpb) at `4.51 MB` (`hw4/configs/final_stack.yaml`). Report: `hw4/report/HW4_Report.pdf` (`HW4_Report.tex`).

## What the study does

- **Phase 1** (seeds 1337, 42, 7): the baseline (L5) and nine arms, each alone, 3 seeds: `recur`, `leaky`, `vres`, `xsa`, `mlp3x`, `share2_r4` (the new idea), plus controls
  `share2` and `mlp1x` (the parameter-matched control) and the exploratory `share2_r4_mlp3x`. 30 runs.
- **Selection**: a script applies a pre-registered rule to phase 1. No judgement is involved. A student override is recorded as an override.
- **Phase 2** (fresh seeds 11, 23, 99): a fresh baseline, the stack, and the stack minus each member (leave-one-out). Then `nanolm.compress` on the baseline and stack checkpoints.
- **Outputs**: ablation table, stack against a fresh baseline with an additivity check, leave-one-out table, bytes table (bits x compressor and the quantization cost), the leaderboard row,
  and a config that reproduces the final model.

## The new technique (`model.share_mlp`, `model.share_rank`)

Groups of `share_mlp` consecutive layers share one MLP (the same fc and proj tensors). With `share_rank = r` each layer adds its own low-rank delta `(1/r) A^T B`, starting at zero, with `A` stored wide `(r, out)` alongside `B` `(r, in)` so Muon's aspect-ratio scaling is `1.0` for all four factors. Both keys default to off. `hw4/scripts/verify_default_off.py` shows that five configurations are unchanged with the keys off (bit-identical logits on the machine that made the reference, names, shapes and 1e-5 logits elsewhere). The library edit is in `nanolm_course/nanolm/{config.py,models/gpt.py,tests/test_nanolm.py}`: 14 new tests, 43 pass (2 skipped).

Pre-Phase-1 probes (documented in `hw4/PROBE_LOG.md`): a 250-step CPU probe showed `max_ratio = 0.27` with `1/r`, whereas the full 2,500-step RTX 4090 probe with tall `(out, r)` `A` blew up to `max_ratio = 4.8353` because Muon amplified tall `fc_a`/`proj_a` updates by `9.8x` to `13.9x`. Switching `A` to wide `(r, out)` brought the 2,500-step GPU re-probe down to `max_ratio = 0.2402 <= 1.0` before Phase 1 started.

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
| `PROBE_LOG.md` | pre-Phase-1 delta-scale probe measurements, failure root cause, and post-fix verification |
| `results/`, `figures/`, `configs/` | verified Phase 1/2 CSVs, TeX tables, JSON summary, figures, and `final_stack.yaml` |
| `report/HW4_Report.tex`, `HW4_Report.pdf` | 6-page LaTeX report and compiled PDF |
| `reference/` | reference outputs of the unmodified library for the default-off proof |

## Run it

```bash
cd cmpe258-assignments
python hw4/scripts/run_hw4.py --smoke                          # pipeline test with a tiny model (CPU, about 4 minutes)
python hw4/scripts/run_hw4.py --device cuda --dry-run          # on the pod: preflight and the job list
python hw4/scripts/run_hw4.py --device cuda --only p1 select   # phase 1 and the selection, then read selection.json
python hw4/scripts/run_hw4.py --device cuda                    # phase 2, compress, check, analysis
```

Reports are LaTeX and are written after the numbers exist. This folder has no report text.
