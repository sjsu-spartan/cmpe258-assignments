# HW2: tokenizers and pre-training on web text (CMPE 258)

Everything runs locally on CPU from one command. The experiment code is the course `nanolm` package, vendored
unchanged under `../nanolm_course/` (upstream `lkk688/DeepDataMiningLearning`, commit `8418fc1`, directory `llm/`).
Plan and design decisions: `PLAN.txt`. Sweep definitions: `sweeps/`. Automation: `scripts/`.

## Run it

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
The driver is resumable: after an interruption or a crash, run the same command again. Finished runs are skipped.
A killed driver can leave its training processes running. A relaunch refuses to start until they exit.

Stages: preflight (deps, FineWeb download, `nanolm` tests) -> build tokenizer caches serially -> run the queue with
2 workers x 4 threads -> `check_runs.py` -> `analyze_hw2.py`. Smoke runs use `smoke_*` sweep names and write to
`nanolm_course/outputs/hw2_smoke/`, never to `hw2/results/`.

## Outputs

| path | content |
|---|---|
| `results/*.csv`, `results/*.tex` | tables for Tasks 1 to 3, paired differences, scaling slopes, `summary.json` |
| `results/runs/` | per-run `metrics.json`, `config.yaml`, `meta.json`, logs (no checkpoints) |
| `figures/*.png`, `figures/*.pdf` | tokenizer curves, recipe curves and bars, scaling plots |

Run directories and data live under `nanolm_course/outputs/` and `nanolm_course/data/` and are not committed.

## What the checks guarantee

`check_runs.py` fails the run (exit 1) if any planned run is missing, a run did not take exactly `max_steps` steps,
a wall-clock cap was set, a device other than CPU or a precision other than fp32 was used, a run's `config.yaml`
differs from what its sweep file resolves to, or the compared rows differ in keys other than the intended ones.
It also fails if the replication run is not within 0.02 bpb of 1.879.

## Task to question map (for the report)

| report question | where the evidence is |
|---|---|
| per-token loss across tokenizers | `results/t1_tokenizers.csv` (loss per token, ppl, bytes/token, bpb) |
| which recipe change mattered most, which did not reproduce | `results/t2_paired.csv`, `figures/t2_recipe.*` |
| 2x model or 2x tokens | `results/summary.json` key `t3_iso`, `results/t3_scaling.csv`, `figures/t3_scaling.*` |

Reports are written in LaTeX after the numbers exist. This folder contains no report text.
