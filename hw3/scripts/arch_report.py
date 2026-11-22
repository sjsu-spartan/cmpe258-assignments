"""HW3 task 5: read an architecture from config.json alone.

    python hw3/scripts/arch_report.py [--verify] [--out hw3/results]

For each model it computes, by formula from config.json:
  * parameters per component (embedding, full attention, linear attention, MLP, norms, total);
  * the KV cache of the full-attention layers and the fixed recurrent state of the linear-attention
    layers, at 32k and 262k context (bytes, per sequence, batch 1).
The formulas are then checked against a model that transformers builds on the `meta` device from the
same config (no weights are downloaded): the total and every per-layer-type count must match exactly.
Models: Qwen3.5-2B (hybrid, 18 Gated DeltaNet + 6 full attention), Qwen3-1.7B (dense, full attention
only, similar size), and a counterfactual "Qwen3.5-2B with all 24 layers as full attention".

KV bytes per token per full-attention layer = 2 (K and V) x kv_heads x head_dim x bytes per element.
Cache dtype is taken as bf16 (2 bytes), the checkpoint dtype in config.json. The recurrent state of a
Gated DeltaNet layer is value_heads x key_dim x value_dim elements, held in fp32 (`mamba_ssm_dtype`),
plus a causal-conv state of (kernel - 1) x conv_channels elements in bf16. GB means 1e9 bytes.
Only config.json fields are used; nothing here is measured on hardware.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import urllib.request
from pathlib import Path

HW3 = Path(__file__).resolve().parents[1]
CONTEXTS = [32_768, 262_144]
KV_BYTES, STATE_BYTES, CONV_BYTES = 2, 4, 2

MODELS = {
    "Qwen3.5-2B (hybrid)": "Qwen/Qwen3.5-2B",
    "Qwen3-1.7B (dense)": "Qwen/Qwen3-1.7B",
    # meta-llama/Llama-3.2-1B is gated (HTTP 401 without an accepted licence and token), so the config is read from
    # the unsloth mirror. The mirror is checked against the parameter count in Meta's own repo metadata (EXPECTED_TOTAL).
    "Llama-3.2-1B (dense, mirror)": "unsloth/Llama-3.2-1B",
}
# Total parameters reported by the Hugging Face API for the official repo (safetensors metadata).
EXPECTED_TOTAL = {"Llama-3.2-1B (dense, mirror)": 1_235_814_400}


def fetch_config(repo: str, cache: Path) -> dict:
    cache.mkdir(parents=True, exist_ok=True)
    f = cache / (repo.replace("/", "__") + ".config.json")
    if not f.exists():
        url = f"https://huggingface.co/{repo}/resolve/main/config.json"
        f.write_bytes(urllib.request.urlopen(url, timeout=60).read())
    return json.loads(f.read_text())


def text_cfg(cfg: dict) -> dict:
    return cfg.get("text_config", cfg)


def layer_types(t: dict) -> list[str]:
    if t.get("layer_types"):
        return list(t["layer_types"])
    return ["full_attention"] * t["num_hidden_layers"]


def has_qk_norm(t: dict) -> bool:
    """QK-norm is not a config.json field; it is a property of the architecture class. Qwen3 and Qwen3.5 have it
    (q_norm / k_norm in the attention module), Llama does not. The meta-device check in verify() catches a wrong entry."""
    return str(t.get("model_type", "")).startswith("qwen3")


def param_counts(t: dict) -> dict:
    """Parameters of the language model by component, from config fields only."""
    if t.get("num_experts") or t.get("num_local_experts"):
        raise NotImplementedError("MoE configs are not handled")
    H, V, I = t["hidden_size"], t["vocab_size"], t["intermediate_size"]
    types = layer_types(t)
    hd = t["head_dim"]
    nq, nkv = t["num_attention_heads"], t["num_key_value_heads"]
    gate = 2 if t.get("attn_output_gate") else 1
    bias = bool(t.get("attention_bias"))
    full = H * nq * hd * gate + 2 * H * nkv * hd + nq * hd * H                  # q(+gate), k, v, o
    if has_qk_norm(t):
        full += 2 * hd                                                           # q_norm, k_norm weights (per head dim)
    if bias:
        full += nq * hd * gate + 2 * nkv * hd + H
    lin = 0
    if "linear_attention" in types:
        kh, vh = t["linear_num_key_heads"], t["linear_num_value_heads"]
        kd, vd = t["linear_key_head_dim"], t["linear_value_head_dim"]
        conv_ch = 2 * kh * kd + vh * vd
        lin = (H * conv_ch                      # in_proj_qkv
               + H * vh * vd                    # in_proj_z (output gate)
               + 2 * H * vh                     # in_proj_b, in_proj_a
               + conv_ch * t["linear_conv_kernel_dim"]   # depthwise conv1d, no bias
               + 2 * vh                         # dt_bias, A_log
               + vd                             # gated RMSNorm weight
               + vh * vd * H)                   # out_proj
    mlp = 3 * H * I
    norms_per_layer = 2 * H
    n_full, n_lin = types.count("full_attention"), types.count("linear_attention")
    out = {
        "embedding": V * H,
        "lm_head": 0 if t.get("tie_word_embeddings") else V * H,
        "full_attention": n_full * full,
        "linear_attention": n_lin * lin,
        "mlp": len(types) * mlp,
        "layer_norms": len(types) * norms_per_layer + H,
    }
    out["total"] = sum(out.values())
    out["non_embedding"] = out["total"] - out["embedding"] - out["lm_head"]
    out["per_full_layer_attn"] = full
    out["per_linear_layer_attn"] = lin
    out["n_full"], out["n_linear"], out["n_layers"] = n_full, n_lin, len(types)
    return out


def cache_bytes(t: dict, ctx: int) -> dict:
    types = layer_types(t)
    n_full, n_lin = types.count("full_attention"), types.count("linear_attention")
    kv = 2 * n_full * t["num_key_value_heads"] * t["head_dim"] * ctx * KV_BYTES
    state = conv = 0
    if n_lin:
        vh, kd, vd = t["linear_num_value_heads"], t["linear_key_head_dim"], t["linear_value_head_dim"]
        kh = t["linear_num_key_heads"]
        state = n_lin * vh * kd * vd * STATE_BYTES
        conv = n_lin * (2 * kh * kd + vh * vd) * (t["linear_conv_kernel_dim"] - 1) * CONV_BYTES
    return {"kv_cache": kv, "recurrent_state": state, "conv_state": conv, "total": kv + state + conv}


def all_full_variant(t: dict) -> dict:
    """Counterfactual: the same model with every layer as full attention (same widths and heads)."""
    v = copy.deepcopy(t)
    v["layer_types"] = ["full_attention"] * t["num_hidden_layers"]
    return v


def verify(name: str, repo: str, t: dict, counts: dict) -> list[str]:
    """Build the model on the meta device and compare counts. Returns a list of mismatches."""
    import torch
    import torch._dynamo  # noqa: F401  # pre-import before meta-device context avoids PyTorch 2.8 circular import
    from transformers import AutoConfig, AutoModelForCausalLM
    cfg = AutoConfig.from_pretrained(repo)
    cfg = getattr(cfg, "text_config", cfg)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg)
    got = {"embedding": 0, "full_attention": 0, "linear_attention": 0, "mlp": 0, "layer_norms": 0, "other": 0}
    seen = set()
    for n, p in model.named_parameters():
        if id(p) in seen:
            continue
        seen.add(id(p))
        if n.endswith("embed_tokens.weight"):
            got["embedding"] += p.numel()
        elif ".self_attn." in n:
            got["full_attention"] += p.numel()
        elif ".linear_attn." in n:
            got["linear_attention"] += p.numel()
        elif ".mlp." in n:
            got["mlp"] += p.numel()
        elif "layernorm" in n or n == "model.norm.weight":
            got["layer_norms"] += p.numel()
        else:
            got["other"] += p.numel()
    bad = []
    for k in ("embedding", "full_attention", "linear_attention", "mlp", "layer_norms"):
        if got[k] != counts[k]:
            bad.append(f"{name}: {k} formula {counts[k]:,} != built model {got[k]:,}")
    if got["other"]:
        bad.append(f"{name}: built model has {got['other']:,} parameters in an unclassified component (lm_head?)")
    total = sum(p.numel() for p in model.parameters())
    if name in EXPECTED_TOTAL and total != EXPECTED_TOTAL[name]:
        bad.append(f"{name}: built model has {total:,} parameters, official repo metadata says {EXPECTED_TOTAL[name]:,}")
    if total != counts["total"]:
        bad.append(f"{name}: total formula {counts['total']:,} != built model {total:,}")
    return bad


def gb(x: float) -> str:
    return f"{x / 1e9:.2f}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HW3 / "results"))
    ap.add_argument("--verify", action="store_true", help="check formulas against a meta-device build")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, cache_rows, problems = [], [], []
    cfgs = {}
    for name, repo in MODELS.items():
        raw = fetch_config(repo, out / "configs")
        t = text_cfg(raw)
        cfgs[name] = (repo, t)
    t35 = cfgs["Qwen3.5-2B (hybrid)"][1]
    cfgs["Qwen3.5-2B, all layers full attention (counterfactual)"] = ("Qwen/Qwen3.5-2B", all_full_variant(t35))
    for name, (repo, t) in cfgs.items():
        c = param_counts(t)
        if args.verify and "counterfactual" not in name:
            problems += verify(name, repo, t, c)
        rows.append({"model": name, "layers": c["n_layers"], "full_attn_layers": c["n_full"],
                     "linear_attn_layers": c["n_linear"], "hidden": t["hidden_size"], "mlp_width": t["intermediate_size"],
                     "q_heads": t["num_attention_heads"], "kv_heads": t["num_key_value_heads"], "head_dim": t["head_dim"],
                     "vocab": t["vocab_size"], "tied": bool(t.get("tie_word_embeddings")),
                     **{k: c[k] for k in ("embedding", "full_attention", "linear_attention", "mlp", "layer_norms", "total", "non_embedding")},
                     "embedding_share": c["embedding"] / c["total"]})
        for ctx in CONTEXTS:
            b = cache_bytes(t, ctx)
            native = t.get("max_position_embeddings")
            cache_rows.append({"model": name, "context": ctx, **b, "native_context": native,
                               "beyond_native": bool(native and ctx > native)})
    import csv
    for fn, data in (("arch_params.csv", rows), ("arch_cache.csv", cache_rows)):
        with open(out / fn, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)

    # context sweep for the figure
    import numpy as np
    ctxs = np.array([2 ** k for k in range(10, 19)])
    series = {n: [cache_bytes(t, int(c))["total"] for c in ctxs] for n, (_, t) in cfgs.items()}
    json.dump({"contexts": ctxs.tolist(), "bytes": series, "assumptions": {
        "kv_bytes_per_element": KV_BYTES, "recurrent_state_bytes": STATE_BYTES, "conv_state_bytes": CONV_BYTES,
        "units": "bytes, batch 1, GB = 1e9"}}, open(out / "arch_cache_sweep.json", "w"), indent=1)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for n, v in series.items():
        ax.plot(ctxs, np.array(v) / 1e9, marker="o", ms=3, label=n)
    for c in CONTEXTS:
        ax.axvline(c, color="grey", lw=0.6, ls=":")
    ax.set(xscale="log", yscale="log", xlabel="context length (tokens)", ylabel="cache per sequence (GB)")
    ax.grid(alpha=.3, which="both")
    ax.legend(fontsize=7)
    fig.tight_layout()
    (HW3 / "figures").mkdir(exist_ok=True)
    fig.savefig(HW3 / "figures" / "arch_cache_vs_context.png", dpi=150)
    fig.savefig(HW3 / "figures" / "arch_cache_vs_context.pdf")

    # LaTeX fragments
    def tex(path: Path, header: list[str], body: list[list[str]], fmt: str, cap: str, label: str):
        L = [r"\begin{table}[t]", r"\centering", r"\small", rf"\begin{{tabular}}{{{fmt}}}", r"\toprule",
             " & ".join(header) + r" \\", r"\midrule"] + [" & ".join(r) + r" \\" for r in body] + \
            [r"\bottomrule", r"\end{tabular}", rf"\caption{{{cap}}}", rf"\label{{{label}}}", r"\end{table}"]
        path.write_text("\n".join(L) + "\n")

    def short(n):
        return n.replace("_", r"\_").replace("counterfactual", "cf.")
    tex(out / "arch_params.tex", ["model", "embed", "full attn", "linear attn", "MLP", "norms", "total", "embed share"],
        [[short(r["model"])] + [f"{r[k] / 1e6:.1f}" for k in ("embedding", "full_attention", "linear_attention", "mlp", "layer_norms", "total")]
         + [f"{100 * r['embedding_share']:.0f}\\%"] for r in rows],
        "lrrrrrrr", "Parameters (millions) by component, computed from \\texttt{config.json} and checked against a meta-device build.",
        "tab:arch_params")
    body = []
    for n in cfgs:
        cells = [short(n)]
        for ctx in CONTEXTS:
            b = next(r for r in cache_rows if r["model"] == n and r["context"] == ctx)
            cells += [gb(b["kv_cache"]), gb(b["recurrent_state"] + b["conv_state"]), gb(b["total"])]
        body.append(cells)
    tex(out / "arch_cache.tex", ["model", "KV 32k", "state 32k", "total 32k", "KV 262k", "state 262k", "total 262k"], body,
        "lrrrrrr", "Cache per sequence in GB (1e9 bytes): KV of full-attention layers (bf16) and fixed recurrent state of linear-attention layers.",
        "tab:arch_cache")
    for r in rows:
        print(f"{r['model']}: total {r['total'] / 1e6:.1f}M, non-embedding {r['non_embedding'] / 1e6:.1f}M, embedding {100 * r['embedding_share']:.0f}%")
    for r in cache_rows:
        print(f"  {r['model'][:34]:34s} ctx {r['context']:>7d}: KV {gb(r['kv_cache'])} GB, state {gb(r['recurrent_state'] + r['conv_state'])} GB"
              + ("  [beyond native context]" if r["beyond_native"] else ""))
    if args.verify:
        print("verification:", "FAILED" if problems else "all formulas match the meta-device builds")
        for p in problems:
            print("  MISMATCH", p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
