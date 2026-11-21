"""HW3 qualitative evidence with counts: greedy answers to a fixed prompt set, before and after tuning.

    python hw3/scripts/probe_samples.py --model Qwen/Qwen2.5-0.5B [--adapter RUN/adapter] --out DIR --device cuda --dtype fp32

The prompts are fixed (the first n_prompts of PROMPTS, in this order) so that every model and adapter sees the same
ones. For each answer it records the text, the number of generated tokens, whether generation ended with a stop
token before the cap (truncated otherwise), and whether the answer repeats a line. The summary reports counts (mean
length, stop rate, truncated fraction, repeated-line rate). The prompt is wrapped with the chat template when the
tokenizer has one, exactly as nanolm.finetune.sample_answers does.

Two details that change the numbers if missed (both checked against the model files):
  * stop tokens: SFT through the chat template teaches the model to end a turn with <|im_end|> (id 151645 for Qwen),
    but the base model's generation_config stops only at <|endoftext|> (151643). Both ids are passed as stop tokens
    for every model, so a model that learned to end its turn is not scored as never stopping;
  * decoding: Qwen2.5-Instruct's generation_config sets repetition_penalty 1.1, and do_sample=False does not remove it.
    Every run here passes repetition_penalty=1.0, temperature and top_p cleared, so decoding is plain greedy for all
    models and the repeated-line count is not shaped by a hidden penalty.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from hw3_common import setup_nanolm, write_json  # noqa: E402

PROMPTS = [
    "Give three tips for staying healthy.",
    "Explain what a language model is to a 10-year-old.",
    "Write a haiku about autumn.",
    "What is the capital of France, and why is it famous?",
    "Translate 'good morning' into Spanish and Chinese.",
    "List four differences between a list and a tuple in Python.",
    "Summarize the plot of Romeo and Juliet in two sentences.",
    "What is 17 times 23? Show the steps.",
    "Write a short email asking a colleague to move a meeting to Friday.",
    "Describe how photosynthesis works.",
    "Give me a recipe for scrambled eggs.",
    "What are the main causes of inflation?",
    "Explain the difference between weather and climate.",
    "Write a two-line poem about the ocean.",
    "How do I reverse a string in Python?",
    "Name three planets and one fact about each.",
    "Why is the sky blue?",
    "Suggest a name for a bakery and explain your choice.",
    "What does a compiler do?",
    "Give two pros and two cons of remote work.",
    "Rewrite this sentence more politely: Send me the report now.",
    "Explain what a prime number is and give five examples.",
    "What is the boiling point of water at sea level in Celsius and Fahrenheit?",
    "Write a one-sentence product description for a reusable water bottle.",
]


def repeated_line(text: str) -> bool:
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    return len(lines) != len(set(lines))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="fp32", choices=["fp32", "bf16"])
    ap.add_argument("--n-prompts", type=int, default=24)
    ap.add_argument("--max-new", type=int, default=128)
    args = ap.parse_args(argv)
    setup_nanolm()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    dt = {"fp32": torch.float32, "bf16": torch.bfloat16}[args.dtype]
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dt).to(args.device)
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    eos_ids = {tok.eos_token_id}
    for name in ("<|im_end|>", "<|endoftext|>"):
        tid = tok.convert_tokens_to_ids(name)
        if tid is not None and tid != tok.unk_token_id and tid >= 0:
            eos_ids.add(tid)
    if model.generation_config.eos_token_id is not None:
        g = model.generation_config.eos_token_id
        eos_ids |= set(g if isinstance(g, list) else [g])
    eos_ids.discard(None)
    rows = []
    for p in PROMPTS[: args.n_prompts]:
        if tok.chat_template:
            ids = tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, return_tensors="pt")
            ids = ids["input_ids"] if hasattr(ids, "input_ids") or isinstance(ids, dict) else ids
        else:
            ids = torch.tensor([tok.encode(f"### Instruction:\n{p}\n\n### Response:\n")])
        ids = ids.to(args.device)
        with torch.no_grad():
            gen = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=args.max_new,
                                 do_sample=False, temperature=None, top_p=None, top_k=None, repetition_penalty=1.0,
                                 eos_token_id=sorted(eos_ids), pad_token_id=tok.pad_token_id)
        new = gen[0, ids.size(1):].tolist()
        ended = any(t in eos_ids for t in new)
        if ended:                                              # cut at the first stop token, drop the padding after it
            new = new[: min(i for i, t in enumerate(new) if t in eos_ids) + 1]
        text = tok.decode(new, skip_special_tokens=True).strip()
        rows.append({"prompt": p, "answer": text, "new_tokens": len(new), "ended_with_eos": ended,
                     "repeated_line": repeated_line(text)})
    n = len(rows)
    summ = {"model": args.model, "adapter": args.adapter or None, "n_prompts": n, "device": args.device, "dtype": args.dtype,
            "mean_new_tokens": sum(r["new_tokens"] for r in rows) / n,
            "eos_rate": sum(r["ended_with_eos"] for r in rows) / n,
            "truncated_fraction": 1 - sum(r["ended_with_eos"] for r in rows) / n,
            "stop_token_ids": sorted(eos_ids),
            "repeated_line_rate": sum(r["repeated_line"] for r in rows) / n,
            "max_new_tokens": args.max_new}
    out = Path(args.out)
    write_json(out / "probe_summary.json", summ)
    write_json(out / "probe_answers.json", rows)
    (out / "probe_answers.txt").write_text("\n\n".join(f"### {r['prompt']}\n{r['answer']}" for r in rows))
    print(f"[probe] {args.model} adapter={args.adapter or '-'}: mean tokens {summ['mean_new_tokens']:.1f}, "
          f"stopped {summ['eos_rate']:.2f}, repeated-line {summ['repeated_line_rate']:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
