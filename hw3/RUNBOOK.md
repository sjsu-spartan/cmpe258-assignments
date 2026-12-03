# HW3 runbook: how to run it manually on the RunPod pod

All commands run from the repository root. The full run (77 jobs) was completed on an A40 on Runpod (see `README.md`). These steps are the ones to repeat it.
The code can be tested on CPU with tiny random models (`--smoke`).

## 1. One-time setup on the pod

Get the code onto the pod. The repository is private, so use a deploy key or a token that you create and keep in the
pod's own environment. Do not paste it into a chat or commit it. The HW3 files (`hw3/`, including `specs/` and `scripts/`)
must be committed and pushed first; check with `git status` that nothing under `hw3/` is untracked.

```bash
git clone <your private repo URL> && cd cmpe258-assignments
python3.11 -m venv nanolm_course/.venv && source nanolm_course/.venv/bin/activate
pip install torch==2.15.0 transformers==5.23.0 peft==0.22.0 lm-eval==0.4.13 datasets==5.2.0 accelerate==1.16.0 scipy==1.17.1 \
            numpy pyyaml sentencepiece tiktoken pandas matplotlib huggingface_hub pytest tabulate langdetect immutabledict
cd nanolm_course && python -m pytest nanolm/tests -q && python -m nanolm.prepare --golf-shards 1 --dest data/golf && cd ..
nvidia-smi        # note the GPU model: it is recorded in env.json and must not change between resumes
```

Those pinned versions are the ones the smoke run used. A newer `transformers` or `lm-eval` may behave differently; the
driver records the versions and refuses to resume under different ones.
The FineWeb shards (`data/`) are not in git, which is why `nanolm.prepare` runs on the pod (about 309 MB).
Models and datasets download from Hugging Face on first use (Qwen2.5-0.5B, Qwen2.5-0.5B-Instruct, Qwen3-0.6B-Base,
GPT-2 medium, Alpaca-cleaned, UltraFeedback-binarized, ARC, MMLU, HellaSwag, GSM8K). None is gated. Setting `HF_TOKEN` avoids rate limits.

## 2. Test the pipeline first

```bash
python hw3/scripts/run_hw3.py --smoke           # tiny random models; the numbers are meaningless, only the plumbing is tested
```

## 3. The real run

```bash
python hw3/scripts/run_hw3.py --device cuda --dtype fp32 --dry-run      # preflight and the job list; runs nothing
tmux new -s hw3        # or use nohup
python hw3/scripts/run_hw3.py --device cuda --dtype fp32 2>&1 | tee hw3_run.log
python hw3/scripts/monitor.py --watch                                    # second terminal
tail -3 hw3_run.log                                                      # look for "[run] finished: N failed or skipped"
```

- `--device` and `--dtype` are required for a real run on purpose. They are written to `nanolm_course/outputs/hw3_runs/env.json`.
  A resume with different values, a different GPU, or different library versions is refused.
- The driver runs a preflight (shards, tokenizer, packages, disk, GPU memory, Hugging Face) and stops before starting any job if it fails.
- It is resumable: after a crash, run the same command again. Finished jobs are skipped; a job whose prerequisite was re-run since
  it finished is treated as stale and re-run. If the driver was killed with `kill -9`, its running job can survive; the next
  launch refuses to start until that job exits.
- `--only arch bpb bench crosscheck sft tax dpo perex probe` runs some stages. The final check covers only those stages.
- At the end the driver runs `check_runs.py`. If it prints any `FAIL`, the analysis is NOT run and `hw3/results` keeps its last
  verified tables. Fix the failure (or re-run the failed jobs) and run the same command again.
- GPU memory: the batch sizes in `specs/hw3.yaml` were chosen for 40 GB or more (an estimate, not a measurement). On a smaller
  card lower `bench.groups.*.batch_size`; that does not change what is scored.

## 4. What it produces

| output | content |
|---|---|
| `hw3/results/t1_*.csv`, `t1_table.tex` | task 1: bpb (with a paired per-document bootstrap), accuracy, SE, chance, z, shot-count controls, GSM8K strict |
| `hw3/results/t2_crosscheck.csv`, `t2_table.tex` | task 2: our scorer against lm_eval, items differing, answers flipped under token normalization |
| `hw3/results/t3_*.csv`, `t3_*_table.tex` | task 3: SFT NLL by rank and seed, per-example paired NLL change and rank-to-rank pairs, alignment tax (paired, with CI and McNemar), probe counts with Wilson intervals |
| `hw3/results/t4_*.csv`, `t4_table.tex` | task 4: DPO accuracy, margin, margin/beta, per-pair accuracy and paired beta comparisons, probe counts |
| `hw3/results/raw/` | the small evidence files copied out of the (gitignored) output tree: metrics, logs, probe answers, per-document bpb |
| `hw3/results/raw/probe/side_by_side_*.txt` | the before and after answers to the same prompts, in prompt order |
| `hw3/figures/*.png`, `*.pdf` | one or more figures per task |

Commit `hw3/results`, `hw3/figures` and the log (`git add -f hw3_run.log`, because `*.log` is ignored). Do not commit
`nanolm_course/outputs`, checkpoints or datasets. Copy `hw3/results/raw` off the pod before it is destroyed.

## 5. Things to know before trusting a number

- **The library's own sample files are unreliable for the SFT model.** The library stops generation at the tokenizer's end token
  (`<|endoftext|>`), but SFT teaches Qwen to end a turn with `<|im_end|>`. Cite the `probe` outputs, which stop at both and use plain greedy decoding.
- **TF32:** `nanolm.finetune` and `bpb_docs.py` enable TF32 matmul on CUDA; `lm_eval`, the crosscheck scorer and the probes run strict fp32.
  Weights are fp32 in every job. CUDA kernels such as `index_add_` are also nondeterministic, so seed differences include kernel noise.
- **MMLU `limit: 300` is per subject**, giving about 10.9k questions re-weighted toward small subjects, so it is not the full-MMLU number a model card reports.
- **Model-card numbers** in `PLAN.txt` are marked [VERIFY]; confirm them against the source before quoting. The spec includes shot-count
  controls (ARC-C 25-shot, HellaSwag 10-shot, GSM8K 4-shot, MMLU 5-shot for the two Qwen models). Generative against log-likelihood
  scoring, the chat template and thinking mode can only be discussed: base models have no thinking mode.
- **DPO held-out set is 240 pairs**, the number of UltraFeedback test pairs that survive the score-gap and length filters. Reward accuracy
  has a binomial SE of about 0.03 and all betas share the same pairs, so the betas may not separate.
- **Qwen3-0.6B-Base is evaluated but not fine-tuned.** Its chat template inserts an empty think block into the trained turn.
- **Seeds:** 2 seeds give a seed sd with 1 degree of freedom, so the seed range is used as the floor.
- **GPT-2 medium** has a 1024-token context; `lm_eval` truncates a longer prompt on the left without a warning.

## 6. Compute estimate (not measured; GPU unknown)

Roughly 6 to 8.5 hours on an A100-class GPU in fp32 for all 77 jobs (the 12 per-example jobs add about 5 minutes each, an estimate), more on a smaller card. The probes (14 jobs, 24 prompts of up
to 384 new tokens at batch size 1) alone may take about an hour. If it is over budget, cut in this order: the 5-shot and 4-shot
controls, the GSM8K tax passes except rank 16, the DPO seed 42 runs, then `probe.n_prompts`.
