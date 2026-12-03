# HW3: working with modern LLMs (CMPE 258)

**Status.** All five tasks are implemented and have been run. The real run (77 jobs) finished on a single NVIDIA A40 on Runpod
with `--device cuda --dtype fp32` (`results/hw3_summary.json`), and `check_runs.py` verified 77/77 finished jobs with 0 failures
(`report/HW3_Report.tex`, Section on setup). Tables are in `results/` and the report is in `report/`. `RUNBOOK.md` describes the
manual run. The design, decisions and the review history are in `PLAN.txt`.

## Layout

| path | content |
|---|---|
| `PLAN.txt` | design, decisions taken with the student, pre-registered statistics rules, open items |
| `RUNBOOK.md` | how to run it on the pod, what each output is, what to check before trusting a number |
| `specs/hw3.yaml` | models, benchmark groups, SFT and DPO settings, probe settings, and the tiny-model `smoke` overrides |
| `scripts/run_hw3.py` | the driver: preflight, one job at a time, resumable, refuses mixed device or dtype, then check and analysis |
| `scripts/check_runs.py` | verifies finished jobs against the spec (dtype, device, adapter paths, items, seeds, limits); exit 1 on any failure |
| `scripts/analyze_hw3.py` | tables (CSV and LaTeX), figures, paired statistics, and a copy of the small raw evidence files |
| `scripts/score_arc.py` | task 2: our multiple-choice scorer, character and token normalization from one pass |
| `scripts/per_example.py` | per-example SFT NLL and per-pair DPO log-probabilities from a saved adapter, checked against the run's totals |
| `scripts/probe_samples.py` | before and after answers to 24 fixed prompts, with stop-token-aware counts |
| `scripts/bpb_docs.py` | FineWeb bits per byte per document, cross-checked against the library's total |
| `scripts/monitor.py` | read-only progress view |
| `scripts/arch_report.py` | task 5 |
| `results/arch_*`, `figures/arch_*`, `results/configs/` | task 5 outputs and the three `config.json` files they come from |

Tasks 1 to 4 write their tables to `results/` and `figures/` when the driver finishes with all checks passing.
The library under `nanolm_course/nanolm` is never edited.

## What the real plan runs (77 jobs)

| stage | jobs | content |
|---|---:|---|
| arch | 1 | task 5 |
| bpb | 6 | FineWeb bpb for 3 models, library total plus per-document |
| bench | 16 | 3 models on commonsense, MMLU and GSM8K (not GPT-2 on GSM8K), plus shot-count controls for the two Qwen models |
| crosscheck | 4 | our scorer and lm_eval on the same 300 ARC-Easy items, Qwen2.5-0.5B and GPT-2 medium |
| sft | 6 | Qwen2.5-0.5B, LoRA rank 4, 16, 64 with alpha = 2 r, 2 seeds |
| tax | 12 | the adapters on the task 1 benchmarks, paired against the base (rank 16 with both seeds, ranks 4 and 64 with one) |
| dpo | 6 | Qwen2.5-0.5B-Instruct, beta 0.05, 0.1, 0.5, 2 seeds |
| perex | 12 | per-example SFT NLL and per-pair DPO records from the saved adapters, for paired standard errors |
| probe | 14 | greedy answers to 24 prompts for the base, SFT and DPO models |

Models: Qwen2.5-0.5B, Qwen3-0.6B-Base, GPT-2 medium (all below 0.8B). Qwen3-0.6B-Base is evaluated but not fine-tuned,
because its chat template inserts an empty think block into the trained turn. Llama-3.2-1B and Qwen3-1.7B appear only in
task 5.

## Task 5 numbers (from `scripts/arch_report.py --verify`)

| model | total params | non-embedding | KV cache 32k | KV cache 262k | fixed state |
|---|---:|---:|---:|---:|---:|
| Qwen3.5-2B, hybrid (18 linear + 6 full attention layers) | 1881.8M | 1373.3M | 0.40 GB | 3.22 GB | 0.02 GB |
| Qwen3-1.7B, dense | 1720.6M | 1409.4M | 3.76 GB | 30.06 GB | none |
| Llama-3.2-1B, dense (config from the unsloth mirror) | 1235.8M | 973.1M | 1.07 GB | 8.59 GB | none |
| Qwen3.5-2B with all 24 layers full attention (counterfactual) | 1767.0M | 1258.4M | 1.61 GB | 12.88 GB | none |

- **Similar size.** Qwen3-1.7B is the closest full-attention model: 1.72B against 1.88B in total (9% smaller), and 1409M against
  1373M non-embedding (3% apart). Llama-3.2-1B is about 30% smaller and is a secondary reference. All counts are for the
  text decoder only; the Qwen3.5 checkpoints also carry a vision encoder that is not counted.
- **Assumptions, not measured:** KV cache in bf16 (2 bytes), Gated DeltaNet state in fp32 (4 bytes), conv state in bf16. GB means 1e9 bytes,
  batch 1.
- **Beyond native context:** Qwen3-1.7B and Llama-3.2-1B support 40,960 and 131,072 tokens, so their 262k rows are beyond what they support.
- **Confound:** Qwen3-1.7B has 28 layers and 8 KV heads, so its gap to Qwen3.5-2B mixes layer count and head count. The
  counterfactual row keeps the same widths and heads and isolates the layer type: 4x less KV cache for the hybrid.

## Run only task 5

```bash
cd cmpe258-assignments
source nanolm_course/.venv/bin/activate
python hw3/scripts/arch_report.py --verify     # needs network for three small config.json files; no weights, no GPU
```

Reports are LaTeX and are written after the numbers exist. This folder has no report text.
