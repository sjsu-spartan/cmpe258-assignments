# CMPE 258 Deep Learning: homework 1 to 4

Code, results, and reports for the four homework assignments of CMPE 258 (Deep Learning). The questions are in
`CMPE258_HW1-4_Assignment_Questions.pdf` (LaTeX source: `.tex`).

## Layout

| path | content |
|---|---|
| `hw1-nanolm/` | HW1: character-level language models (RNN, LSTM, Transformer), analysis script, figures, LaTeX report (`hw1_report.pdf`) |
| `hw2/` | HW2: tokenizers and pre-training on web text. Sweeps, driver scripts, A40 results, report |
| `hw3/` | HW3: working with modern LLMs. Specs, driver scripts, results, report |
| `hw4/` | HW4: Parameter Golf at the L5 scale. Specs, driver scripts, tests, plan |
| `nanolm_course/` | The course `nanolm` package (upstream `lkk688/DeepDataMiningLearning`, directory `llm/`). HW2 to HW4 load their base configs from here |
| `LLM-Homework1_Hw1_Report.pdf` | HW1 report PDF |

Each `hwN/` folder has its own `README.md`, and `hw2/` to `hw4/` also have a `PLAN.txt`. `hw3/` and `hw4/` have a `RUNBOOK.md`.

## Setup

Run all commands from the repository root. Python 3.11 or newer.

```bash
uv venv .venv
uv pip install torch numpy pyyaml sentencepiece tiktoken pandas matplotlib scipy pytest tabulate
```

The `hw2/` to `hw4/` READMEs list further packages for the real runs (`datasets`, `transformers`, `peft`, `lm-eval`).
The repository has no lockfile.

## Checks that run on a laptop

```bash
.venv/bin/python -m pytest -q nanolm_course
.venv/bin/python -m pytest -q hw1-nanolm
.venv/bin/python -m pytest -q hw4
.venv/bin/python hw4/scripts/verify_default_off.py
.venv/bin/python hw2/scripts/run_hw2.py --dry-run
.venv/bin/python hw3/scripts/run_hw3.py --dry-run --device cpu --dtype fp32
.venv/bin/python hw4/scripts/run_hw4.py --dry-run --device cpu
```

The `--smoke` flag of each driver runs the full pipeline with tiny models. The smoke runs download data and take minutes.
The real runs of HW2 to HW4 need a GPU. See the README and RUNBOOK in each folder.

## Not in the repository

- Virtual environments, datasets, and run output directories (`nanolm_course/.venv`, `nanolm_course/data`, `nanolm_course/outputs`).
- Raw per-run output of the HW2 and HW3 pod runs. Only the summary files under `hw2/runs_cuda_*/results/` and `hw3/results/` are committed.
