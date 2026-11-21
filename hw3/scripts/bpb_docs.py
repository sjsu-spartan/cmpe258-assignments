"""HW3 task 1a: FineWeb bits-per-byte per document, so models can be compared with a paired interval.

    python hw3/scripts/bpb_docs.py --model Qwen/Qwen2.5-0.5B --out DIR --device cuda --dtype fp32 --docs 200 --ctx-len 1024

nanolm.finetune.eval_bpb returns only totals over the documents. This script repeats the same loop (the same documents
from the golf shards, a start token, non-overlapping windows of ctx_len tokens, summed cross-entropy, bytes counted
from the document text) and records the nats, bytes and tokens of every document. Its totals are compared with the
library's own metrics.json for the same model (--compare) and must agree to 1e-5 relative (CPU runs agree to about 1e-12; on CUDA both use the same TF32 setting, so small kernel differences remain).
Output: bpb_docs.json with one row per document and the totals.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from hw3_common import setup_nanolm, write_json  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="fp32", choices=["fp32", "bf16"])
    ap.add_argument("--docs", type=int, default=200)
    ap.add_argument("--ctx-len", type=int, default=1024)
    ap.add_argument("--compare", default="", help="path of the library's metrics.json for the same model, to cross-check the totals")
    args = ap.parse_args(argv)
    setup_nanolm()
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from nanolm.config import DataConfig
    from nanolm.data import prepare_dataset, val_documents
    from nanolm.device import get_device
    get_device(args.device, "fp32")      # the library's eval_bpb runs after this call, which turns TF32 matmul on for CUDA: same here
    dt = {"fp32": torch.float32, "bf16": torch.bfloat16}[args.dtype]
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dt).to(args.device).eval()
    meta = prepare_dataset(DataConfig(source="shards", shard_dir="data/golf/fineweb10B_sp1024",
                                      tokenizer="sp:data/golf/tokenizers/fineweb_1024_bpe.model"))
    docs = val_documents(meta, args.docs)
    start = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
    rows, tot_nats, tot_bytes, tot_tok = [], 0.0, 0, 0
    with torch.no_grad():
        for i, doc in enumerate(docs):
            ids = [start] + tok.encode(doc, add_special_tokens=False)
            nats, ntok = 0.0, 0
            for s in range(0, len(ids) - 1, args.ctx_len):
                chunk = torch.tensor([ids[s: s + args.ctx_len + 1]], device=args.device)
                logits = model(chunk[:, :-1]).logits.float()
                nats += F.cross_entropy(logits[0], chunk[0, 1:], reduction="sum").item()
                ntok += chunk.size(1) - 1
            nbytes = len(doc.encode("utf-8"))
            rows.append({"doc": i, "nats": nats, "bytes": nbytes, "tokens": ntok, "bpb": nats / math.log(2) / nbytes})
            tot_nats, tot_bytes, tot_tok = tot_nats + nats, tot_bytes + nbytes, tot_tok + ntok
    summ = {"model": args.model, "device": args.device, "dtype": args.dtype, "docs": len(rows), "ctx_len": args.ctx_len,
            "total_bpb": tot_nats / math.log(2) / tot_bytes, "total_tokens": tot_tok, "total_bytes": tot_bytes}
    if args.compare and Path(args.compare).exists():
        lib = json.loads(Path(args.compare).read_text())
        rel = abs(summ["total_bpb"] - lib["val_bpb"]) / lib["val_bpb"]
        summ["library_val_bpb"], summ["relative_difference"], summ["matches_library"] = lib["val_bpb"], rel, rel < 1e-5
    write_json(Path(args.out) / "bpb_docs.json", {"summary": summ, "rows": rows})
    print(f"[bpb_docs] {args.model}: bpb {summ['total_bpb']:.4f} on {len(rows)} docs"
          + (f" | library {summ['library_val_bpb']:.4f} match={summ['matches_library']}" if "matches_library" in summ else ""))
    return 0 if summ.get("matches_library", True) else 2


if __name__ == "__main__":
    sys.exit(main())
