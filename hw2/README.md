# HW2: tokenizers and pre-training on web text (CMPE 258)

The scripts run the whole experiment from one command. **The plan was written for CPU on a laptop; the results in this folder
come from a single NVIDIA A40 GPU on Runpod (reported by the student; the result files do not record the GPU).** See
"What was actually run" below. The experiment code is the course `nanolm` package, vendored
unchanged under `../nanolm_course/` (upstream `lkk688/DeepDataMiningLearning`, commit `8418fc1`, directory `llm/`).
Plan and design decisions: `PLAN.txt`. Sweep definitions: `sweeps/`. Automation: `scripts/`.

## What was actually run

| | plan (`PLAN.txt`) | what ran |
|---|---|---|
| device | CPU, M2 Pro 16 GB | one NVIDIA A40 on Runpod, reported by the student, launched with `scripts/runpod_hw2.sh` |
| precision | fp32 | two complete sets: `runs_cuda_fp32/` (primary, matches the plan's pin) and `runs_cuda_bf16/` (a precision robustness check) |
| runs | 1 + 14 + 12 + 12 | the same 39 per set |
| library code | unchanged | unchanged during the HW2 runs. It was edited afterwards for HW4 (two default-off model keys `share_mlp`, `share_rank`, and tests); with the keys off the HW2 models are identical, see `../hw4/scripts/verify_default_off.py`. `git diff a19888c 6c4899d -- ../nanolm_course` was empty |

Facts about the GPU runs that the committed summary files alone do not record (see `report/AUDIT.txt` and Appendix B of `report/HW2_Report.tex`): the library enables TF32 matmuls on
CUDA, so the "fp32" set uses TF32; Muon's Newton-Schulz step runs in bf16 on CUDA in both sets; the two sets ran on different pods; and the commit in each `summary.json` is the laptop commit at sync time (`97ea9e7` on bf16 before committing `e51afea`; `e51afea` on fp32). Inspection of the local gitignored per-run `config.yaml`, `metrics.json`, and `runpod_hw2.log` files confirms `train.compile: false` across all 78 runs, `check_runs.py` passing 39/39 runs with 0 failures and 0 warnings in both sets, and genuine 5th-decimal fp32-vs-bf16 differences (`2.2e-5` to `7.3e-5` bpb) behind the apparent 4-decimal tie on `A_textbook` and `C_wsd`. The two sets share the plan, seeds, data, and code, so they are not independent confirmations of each other.
The committed evidence is the CSV, TeX, and `summary.json` files in `runs_cuda_*/results/`.

## Run it (CPU path, as planned)

```bash
cd courses/CMPE258-DeepLearning/assignments/nanolm_course
python3.11 -m venv .venv && source .venv/bin/activate
pip install torch numpy pyyaml sentencepiece tiktoken pandas matplotlib scipy huggingface_hub datasets pytest tabulate
cd ..
python hw2/scripts/run_hw2.py --smoke        # 4-step test of the whole pipeline, about 5 minutes
python hw2/scripts/run_hw2.py --dry-run      # list the real queue and a rough time estimate
python hw2/scripts/run_hw2.py                # the real runs, about 5 to 6 hours on an M2 Pro
```

Monitor from a second terminal: `python hw2/scripts/monitor.py --watch`.
For the GPU path the scripts take `--device` and `--precision`, and `scripts/runpod_hw2.sh` drives a pod over SSH; the exact commands used
on the pod are not recorded.
The driver is resumable: after an interruption or a crash, run the same command again. Finished runs are skipped.
A killed driver can leave its training processes running. A relaunch refuses to start until they exit.

Stages: preflight (deps, FineWeb download, `nanolm` tests) -> build tokenizer caches serially -> run the queue with
2 workers x 4 threads -> `check_runs.py` -> `analyze_hw2.py`. Smoke runs use `smoke_*` sweep names and write to
`nanolm_course/outputs/hw2_smoke/`, never to `hw2/results/`.

## Outputs

| path | content |
|---|---|
| `runs_cuda_fp32/results/`, `runs_cuda_bf16/results/` | tables for Tasks 1 to 3, paired differences, scaling slopes, `summary.json` (the GPU results) |
| `runs_cuda_fp32/figures/`, `runs_cuda_bf16/figures/` | tokenizer curves, recipe curves and bars, scaling plots |
| `report/HW2_Report.tex`, `report/HW2_Report.pdf` | the report draft (see the status below) |
| `report/make_tables.py`, `report/tables/`, `report/figures/` | table fragments generated from the committed CSV and JSON files, and copies of the figures |
| `report/AUDIT.txt` | read-only audit of the GPU results and the changes made to the scripts on the pod |
| `results/`, `figures/` | empty: the CPU runs the plan describes were not made |

Run directories and data live under `nanolm_course/outputs/` and `nanolm_course/data/` and are not committed.

## What the checks guarantee

`check_runs.py` fails the run (exit 1) if any planned run is missing, a run did not take exactly `max_steps` steps,
a wall-clock cap was set, a device or precision other than the one it is given was used (the pod version of the script takes them as arguments; the CPU and fp32 pin is no longer enforced), a run's `config.yaml`
differs from what its sweep file resolves to, or the compared rows differ in keys other than the intended ones.
It also fails if the replication run is not within 0.02 bpb of 1.879.

## Task to question map (for the report)

| report question | where the evidence is |
|---|---|
| per-token loss across tokenizers | `results/t1_tokenizers.csv` (loss per token, ppl, bytes/token, bpb) |
| which recipe change mattered most, which did not reproduce | `results/t2_paired.csv`, `figures/t2_recipe.*` |
| 2x model or 2x tokens | `results/summary.json` key `t3_iso`, `results/t3_scaling.csv`, `figures/t3_scaling.*` |

## Report status

`report/HW2_Report.tex` is formatted in two-column 10pt layout (at most 5 pages for Sections 1 to 5 plus an appendix), imports all numbers from `report/tables/numbers.tex` (generated by `report/make_tables.py`), states honestly that no pre-registered threshold exists in `PLAN.txt` for Task 1 and Task 3 flattening (reporting those descriptively without verdict words), includes bug-vs-genuine-negative-result reasoning for SwiGLU and Fix A annealing, and documents the audit resolutions from the local per-run configs and logs. Compile locally with `tectonic HW2_Report.tex` in `report/`.
