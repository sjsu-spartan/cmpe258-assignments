# HW4 runbook: how to run it on the pod

Run everything from `courses/CMPE258-DeepLearning/assignments`. **Nothing here has run on a GPU yet.** The code was tested only with a tiny
model on CPU (`--smoke`). Read `PLAN.txt` first: it lists the assumptions (A1 to A5) that you can still change.

## 0. Decisions to make before the first run

The spec is hashed at the first run, and a later edit is refused. Decide these now.

- **A1 to A5 in `PLAN.txt`**: the new technique (MLP weight sharing), the six candidate techniques, fp32, the selection metric, int6 + lzma export.
- **Cut list.** The study is about 7.5 to 9 hours by estimate. If that is too long, delete arms from `specs/hw4.yaml` before the first run, in this order:
  `share2_r4_mlp3x`, `mlp1x`, `share2`. After the first run you cannot edit the spec.
- **Spending the artifact budget.** The baseline is about 4.4 MB at int6 (estimate), so the 6.5 MB budget never binds. Using the spare bytes for a wider
  model is a design change to make now, not after the results.
- Whether you will use `--override-stack` (see section 4). It must then be repeated identically on every relaunch.

## 1. One-time setup on the pod

Use `tmux`, so a dropped SSH session does not kill the driver.

```bash
git clone <your private repo URL> && cd spartan-msai/courses/CMPE258-DeepLearning/assignments
python3.11 -m venv nanolm_course/.venv && source nanolm_course/.venv/bin/activate
pip install torch numpy pyyaml sentencepiece tiktoken pandas matplotlib scipy huggingface_hub datasets pytest tabulate
cd nanolm_course && python -m pytest nanolm/tests -q && python -m nanolm.prepare --golf-shards 1 --dest data/golf && cd ..
ls -la nanolm_course/data/golf/fineweb10B_sp1024      # train shard about 200 MB, validation shard about 124 MB
nvidia-smi
```

The FineWeb shards are not in git. The GPU model and the torch version are written to `env.json`; a restart on different hardware or a different torch
is refused. If you must change machine, delete `nanolm_course/outputs/hw4_runs` and start over.

## 2. Dry run, probe, timing (before phase 1)

```bash
python hw4/scripts/run_hw4.py --device cuda --dry-run        # read every [preflight] line; fix anything it reports
```

**Delta probe (about 10 minutes).** The new technique adds a low-rank delta that Muon trains. A probe at the real L5 size showed that without a `1/r` factor the
delta became as large as the shared weight; the factor is in the code now. Check it at the real run length on the pod:

```bash
cd nanolm_course && python -m nanolm.train -c nanolm/configs/laptop/L5_golf_mini.yaml model.share_mlp=2 model.share_rank=4 precision=fp32 \
    data.sampler=sequential train.max_time_sec=0 train.save_checkpoint=true export.quant_bits=0 device=cuda name=probe run_dir=outputs/hw4_probe/full && cd ..
python hw4/scripts/probe_delta_scale.py --run nanolm_course/outputs/hw4_probe/full
```

If the printed `max_ratio` is above 1.0, **stop and ask**. Do not tune the factor after seeing phase 1 results.

**Timing.** `python -m nanolm.bench -c nanolm/configs/laptop/L5_golf_mini.yaml device=cuda` (from `nanolm_course`) projects one L5 run. The first
`[run] done p1/baseline_s1337 (N min)` line is the real figure. Each run also evaluates three times and exports, which adds minutes. Compare
your total with the 7.5 to 9 hour estimate and cut arms (section 0) before launching if needed.

## 3. Run it, in two steps

```bash
tmux new -s hw4
python hw4/scripts/run_hw4.py --device cuda --only p1 select 2>&1 | tee hw4_p1.log     # phase 1 and the selection (about 4.5 h)
python hw4/scripts/monitor.py --watch                                                   # in a second tmux pane
```

Then **read the selection before phase 2 starts**: `nanolm_course/outputs/hw4_runs/select/selection.json`, or the `[select]` lines at the end of `hw4_p1.log`.

```bash
python hw4/scripts/run_hw4.py --device cuda 2>&1 | tee hw4_p2.log                      # phase 2, compress, check, analysis
```

- The driver is resumable: after a crash run the same command again. Finished runs are skipped. A run whose prerequisite was re-run is re-run.
- **Never** edit the spec or the library files, or change flags, between launches. The driver refuses a changed spec, library, device, GPU or torch version.
- After `kill -9`, the training process may keep running. The next launch refuses until it ends. After a machine reboot the recorded pid may belong to another
  process: delete `nanolm_course/outputs/hw4_runs/driver_state.json` and `driver.lock`.
- At the end the driver runs `check_runs.py`. If it prints any `FAIL`, the analysis is not run and the numbers must not be used.

## 4. What the selection rule means

- The threshold is twice the pooled seed sd over the **baseline and the technique arms** (controls and the exploratory arm are not in the pool). Check the pooled sd printed
  by `select`, next to the all-arm number. One noisy technique arm can still raise the threshold and hide real helpers.
- "Not resolved" means "too small to see with 3 seeds" (about 0.004 bpb or less), **not** "no effect". About 1 technique in 100 enters the stack by chance, and about
  4 in 100 do when all are null (simulation, assumed per-run sd 0.0018, which is a tutorial figure and not measured on the pod).
- The members were chosen for their phase 1 deltas, which are therefore optimistic. Judge the stack on the fresh seeds only. A gap below the additive prediction can be selection bias.
- `--override-stack leaky vres` replaces the rule's choice by yours and is recorded as an override (the check prints a warning, and the report must say so).
  Only technique arms are allowed. Repeat the flag on every relaunch.
- If the rule picks **no** technique, phase 2 runs the fresh baseline only, and the final model, the bytes table and the leaderboard row are the baseline's. That is a
  measured negative result. With **one** member there is a stack but no leave-one-out and no additivity statement.

## 5. What it produces

| output | content |
|---|---|
| `hw4/results/p1_ablation.csv`, `.tex` | each arm alone: bpb (sliding and non-overlapping), artifact, verdict, whether the two metrics agree |
| `hw4/results/p2_stack.tex`, `p2_configs.csv`, `p2_leave_one_out.csv`, `.tex` | stack against a fresh baseline, additivity, leave-one-out |
| `hw4/results/bytes_table.csv`, `.tex` | final model: bits x compressor, size, round-trip bpb, quantization cost |
| `hw4/results/leaderboard_row.csv`, `hw4/configs/final_stack.yaml` | the leaderboard row and a config that reproduces the final model |
| `hw4/figures/*` | ablation, solo versus leave-one-out, bytes |
| `hw4/results/hw4_summary.json` | every number the tables use |

Copy `hw4/results` and `hw4/figures` and `hw4/configs/final_stack.yaml` off the pod, commit them, and stop the pod. Do not commit `nanolm_course/outputs` or checkpoints.

## 6. Things that limit what you can claim

- **Seeds change the initialisation only.** The data stream and the validation text are identical in every run, so the seed sd excludes data-order variance. Three seeds
  give two degrees of freedom.
- The selection metric is the sliding-window bpb of the **float** weights. The leaderboard metric is the sliding bpb of the **int6 round trip**. They differ by the quantization cost.
- CUDA runs are not bit-reproducible (TF32, atomics). The run uses fp32 weights, TF32 matmuls, and a bf16 Newton-Schulz step in Muon on CUDA.
- The tutorial's noise floor (0.0018 bpb) was measured on a Mac without TF32. Recompute it from your own phase 1 numbers.
- Trained artifact sizes, run times and detectability figures in `PLAN.txt` are estimates until you have measured them.
- `nanolm` was edited for this homework (two default-off keys and tests). `hw4/scripts/verify_default_off.py` shows they change nothing when off; on the Linux pod it can
  compare names, shapes, counts and logits to 1e-5, not bit-exactly. The HW2 results were produced before this edit.
