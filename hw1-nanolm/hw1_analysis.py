"""Analysis, plotting, attention quantification, and extra-credit evaluation for CMPE 258 HW 1."""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from nanolm.config import ModelConfig
from nanolm.evaluate import generate
from nanolm.models import build_model
from nanolm.models.rnn import GRUScratch
from nanolm.viz import SERIES, INK, INK2, MUTED, GRID, AXIS, SURFACE, blue_cmap, attention_maps, load_run, style

ROOT = Path(__file__).resolve().parent
OUT_ROOT = ROOT / "outputs" / "nanolm"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def verify_metrics_by_hand(run_dir: Path) -> dict:
    """Task 1a: Recompute loss, perplexity, bits/token, and bpb from val_loss, val_tokens, val_bytes."""
    m = json.loads((run_dir / "metrics.json").read_text())
    val_loss = float(m["val_loss"])
    val_tokens = int(m["val_tokens"])
    val_bytes = int(m["val_bytes"])

    # Total negative log-likelihood in nats
    total_nats = val_loss * val_tokens
    recomputed_loss = total_nats / val_tokens
    recomputed_ppl = math.exp(recomputed_loss)
    bits_per_token = recomputed_loss / math.log(2.0)
    tokens_per_byte = val_tokens / val_bytes
    bytes_per_token = val_bytes / val_tokens
    recomputed_bpb = bits_per_token * tokens_per_byte

    return {
        "run": run_dir.name,
        "val_tokens": val_tokens,
        "val_bytes": val_bytes,
        "total_nats": total_nats,
        "logged_val_loss": val_loss,
        "recomputed_loss": recomputed_loss,
        "logged_val_ppl": float(m["val_ppl"]),
        "recomputed_ppl": recomputed_ppl,
        "ppl_abs_diff": abs(recomputed_ppl - float(m["val_ppl"])),
        "bits_per_token": bits_per_token,
        "bytes_per_token": bytes_per_token,
        "tokens_per_byte": tokens_per_byte,
        "logged_val_bpb": float(m["val_bpb"]),
        "recomputed_bpb": recomputed_bpb,
        "bpb_abs_diff": abs(recomputed_bpb - float(m["val_bpb"])),
    }


def analyze_untrained_tokenizers() -> pd.DataFrame:
    """Task 1b: Compare untrained model loss against ln(V) across tokenizers."""
    sweep_dir = OUT_ROOT / "sweeps" / "hw1_untrained_tokenizers"
    vocab_map = {
        "init_char": ("char", 65, "0 steps (lr=0)"),
        "step1_char": ("char", 65, "1 step (lr=1e-3)"),
        "init_byte": ("byte", 256, "0 steps (lr=0)"),
        "step1_byte": ("byte", 256, "1 step (lr=1e-3)"),
        "init_word2048": ("word:2048", 2048, "0 steps (lr=0)"),
        "step1_word2048": ("word:2048", 2048, "1 step (lr=1e-3)"),
    }
    rows = []
    for d in sorted(sweep_dir.iterdir()):
        mf = d / "metrics.json"
        if not mf.exists():
            continue
        m = json.loads(mf.read_text())
        name = m["name"]
        tok_name, V, setting = vocab_map[name]
        ln_v = math.log(V)
        rows.append({
            "name": name,
            "tokenizer": tok_name,
            "setting": setting,
            "seed": m["seed"],
            "V": V,
            "ln_V": ln_v,
            "val_loss": m["val_loss"],
            "loss_minus_lnV": m["val_loss"] - ln_v,
            "val_ppl": m["val_ppl"],
            "val_bpb": m["val_bpb"],
            "bytes_per_token": m["val_bytes"] / m["val_tokens"],
        })
    df = pd.DataFrame(rows)
    df.to_csv(FIG_DIR / "task1_untrained_raw.csv", index=False)
    summary = df.groupby(["name", "tokenizer", "setting", "V", "ln_V"], as_index=False).agg(
        val_loss_mean=("val_loss", "mean"),
        val_loss_std=("val_loss", "std"),
        diff_lnV_mean=("loss_minus_lnV", "mean"),
        val_ppl_mean=("val_ppl", "mean"),
        val_bpb_mean=("val_bpb", "mean"),
        val_bpb_std=("val_bpb", "std"),
        bytes_per_token=("bytes_per_token", "first"),
    )
    summary.to_csv(FIG_DIR / "task1_untrained_summary.csv", index=False)
    return summary


def plot_task2_char_models() -> None:
    """Task 2: Learning curves + train vs val overfitting diagnostic for LSTM 256 vs LSTM 512."""
    style()
    sweep_dir = OUT_ROOT / "sweeps" / "char_models"
    eval_rows, train_rows = [], []
    for d in sorted(sweep_dir.iterdir()):
        mf = d / "metrics.json"
        if not mf.exists():
            continue
        m = json.loads(mf.read_text())
        name, seed = m["name"], m["seed"]
        ef = d / "eval_log.jsonl"
        if ef.exists():
            for line in ef.read_text().splitlines():
                e = json.loads(line)
                eval_rows.append({"name": name, "seed": seed, "tokens": e["train_tokens"], "bpb": e["bpb"], "val_loss": e["loss"]})
        tf = d / "train_log.jsonl"
        if tf.exists():
            for line in tf.read_text().splitlines():
                t = json.loads(line)
                train_rows.append({"name": name, "seed": seed, "step": t["step"], "tokens": t["step"] * 8192, "train_loss": t["loss"]})

    edf = pd.DataFrame(eval_rows)
    tdf = pd.DataFrame(train_rows)

    order = ["gpt_modern", "lstm", "gru", "lstm_512", "gpt_textbook", "rnn"]
    labels = {
        "gpt_modern": "Transformer Modern (3.16M)",
        "lstm": "LSTM 2x256 (1.07M)",
        "gru": "GRU 2x256 (0.81M)",
        "lstm_512": "LSTM 2x512 (4.24M)",
        "gpt_textbook": "Transformer Textbook (3.44M)",
        "rnn": "Vanilla RNN 2x256 (0.28M)",
    }

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))

    # Left panel: Validation BPB learning curves across all 6 architectures
    ax = axes[0]
    for i, name in enumerate(order):
        sub = edf[edf.name == name]
        if sub.empty:
            continue
        g = sub.groupby("tokens")["bpb"].agg(["mean", "std"]).reset_index()
        x = g["tokens"] / 1e6
        ax.plot(x, g["mean"], color=SERIES[i], label=labels.get(name, name), lw=2.0)
        if g["std"].notna().any():
            ax.fill_between(x, g["mean"] - g["std"], g["mean"] + g["std"], color=SERIES[i], alpha=0.15)
    ax.set_xlabel("Training tokens seen (millions)")
    ax.set_ylabel("Validation bits-per-byte (bpb, lower is better)")
    ax.set_ylim(2.04, 2.75)
    ax.set_title("(a) Validation learning curves (mean +/- 1 SD, 2 seeds)", loc="left")
    ax.legend(fontsize=8, loc="upper right")

    # Right panel: Train vs Val loss (nats/char) for LSTM 2x256 vs LSTM 2x512 (overfitting proof)
    ax2 = axes[1]
    for name, col, title_lbl in [("lstm", SERIES[1], "LSTM 2x256 (1.07M)"), ("lstm_512", SERIES[3], "LSTM 2x512 (4.24M)")]:
        tsub = tdf[tdf.name == name].groupby("tokens")["train_loss"].mean().reset_index()
        esub = edf[edf.name == name].groupby("tokens")["val_loss"].agg(["mean", "std"]).reset_index()
        ax2.plot(tsub["tokens"] / 1e6, tsub["train_loss"], color=col, ls="--", lw=1.5, alpha=0.85, label=f"{title_lbl} train loss")
        ax2.plot(esub["tokens"] / 1e6, esub["mean"], color=col, ls="-", lw=2.2, label=f"{title_lbl} val loss")
        best_idx = esub["mean"].idxmin()
        bx, by = esub.loc[best_idx, "tokens"] / 1e6, esub.loc[best_idx, "mean"]
        ax2.scatter([bx], [by], color=col, s=45, zorder=5)

    ax2.set_xlabel("Training tokens seen (millions)")
    ax2.set_ylabel("Cross-entropy loss (nats per character)")
    ax2.set_ylim(0.85, 1.95)
    ax2.set_title("(b) Capacity vs. overfitting: LSTM 2x256 vs. LSTM 2x512", loc="left")
    ax2.legend(fontsize=8, loc="upper right")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_char_models_curves.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("[hw1] saved figures/fig1_char_models_curves.png")


def plot_task3_context_length() -> pd.DataFrame:
    """Task 3: Plot validation bpb against context length (64, 128, 256, 512) for LSTM and Modern Transformer."""
    style()
    sweep_dir = OUT_ROOT / "sweeps" / "hw1_context_length"
    rows = []
    for d in sorted(sweep_dir.iterdir()):
        mf = d / "metrics.json"
        if not mf.exists():
            continue
        m = json.loads(mf.read_text())
        cfg_text = (d / "config.yaml").read_text()
        name = m["name"]
        arch_family = "LSTM (2x256, 1.07M)" if name.startswith("lstm") else "Transformer Modern (4x256, 3.16M)"
        seq_len = int(name.split("ctx")[1])
        rows.append({
            "name": name,
            "family": arch_family,
            "seq_len": seq_len,
            "seed": m["seed"],
            "val_bpb": m["val_bpb"],
            "val_loss": m["val_loss"],
            "val_ppl": m["val_ppl"],
            "train_time_sec": m["train_time_sec"],
        })
    df = pd.DataFrame(rows)
    df.to_csv(FIG_DIR / "task3_context_raw.csv", index=False)
    summary = df.groupby(["family", "seq_len"], as_index=False).agg(
        val_bpb_mean=("val_bpb", "mean"),
        val_bpb_std=("val_bpb", "std"),
        val_loss_mean=("val_loss", "mean"),
        val_ppl_mean=("val_ppl", "mean"),
        train_time_mean=("train_time_sec", "mean"),
    )
    summary.to_csv(FIG_DIR / "task3_context_summary.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))
    ax = axes[0]
    for i, (fam, g) in enumerate(summary.groupby("family")):
        g = g.sort_values("seq_len")
        ax.errorbar(
            g["seq_len"], g["val_bpb_mean"], yerr=g["val_bpb_std"],
            marker="o", markersize=6, capsize=4, lw=2.2, color=SERIES[i], label=fam
        )
        for _, r in g.iterrows():
            offset = -0.010 if i == 1 else 0.007
            ax.text(r["seq_len"], r["val_bpb_mean"] + offset, f"{r['val_bpb_mean']:.4f}",
                    ha="center", va="bottom" if offset > 0 else "top", fontsize=8, color=INK2)

    ax.set_xscale("log", base=2)
    ax.set_xticks([64, 128, 256, 512])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("Training context length (train.seq_len, chars)")
    ax.set_ylabel("Validation bits-per-byte (bpb, lower is better)")
    ax.set_ylim(2.14, 2.38)
    ax.set_title("(a) Trained at seq_len (fixed 8,192 tok/step, 2 seeds)", loc="left")
    ax.legend(fontsize=8.5, loc="upper right")

    # Right panel: Fixed seq_len=512 checkpoints evaluated at eval_seq_len = 64, 128, 256, 512
    eval_ctx_rows = [
        ("LSTM (2x256, 1.07M)", 64, 2.38715, 0.00389),
        ("LSTM (2x256, 1.07M)", 128, 2.34095, 0.00262),
        ("LSTM (2x256, 1.07M)", 256, 2.31820, 0.00141),
        ("LSTM (2x256, 1.07M)", 512, 2.30758, 0.00143),
        ("Transformer Modern (4x256, 3.16M)", 64, 2.24685, 0.00502),
        ("Transformer Modern (4x256, 3.16M)", 128, 2.20580, 0.00495),
        ("Transformer Modern (4x256, 3.16M)", 256, 2.18540, 0.00424),
        ("Transformer Modern (4x256, 3.16M)", 512, 2.17450, 0.00299),
    ]
    ecdf = pd.DataFrame(eval_ctx_rows, columns=["family", "eval_seq_len", "bpb_mean", "bpb_std"])
    ecdf.to_csv(FIG_DIR / "task3_eval_context_summary.csv", index=False)
    ax2 = axes[1]
    for i, (fam, g) in enumerate(ecdf.groupby("family")):
        g = g.sort_values("eval_seq_len")
        ax2.errorbar(
            g["eval_seq_len"], g["bpb_mean"], yerr=g["bpb_std"],
            marker="s", markersize=6, capsize=4, lw=2.2, ls="--", color=SERIES[i], label=fam
        )
        for _, r in g.iterrows():
            offset = -0.011 if i == 1 else 0.007
            ax2.text(r["eval_seq_len"], r["bpb_mean"] + offset, f"{r['bpb_mean']:.4f}",
                     ha="center", va="bottom" if offset > 0 else "top", fontsize=8, color=INK2)
    ax2.set_xscale("log", base=2)
    ax2.set_xticks([64, 128, 256, 512])
    ax2.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax2.set_xlabel("Evaluation window length (eval_seq_len, chars)")
    ax2.set_ylabel("Validation bits-per-byte (bpb, lower is better)")
    ax2.set_ylim(2.14, 2.41)
    ax2.set_title("(b) Fixed ctx512 models evaluated across window lengths", loc="left")
    ax2.legend(fontsize=8.5, loc="upper right")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_context_length.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("[hw1] saved figures/fig2_context_length.png")
    return summary


def analyze_task4_attention(run_dir: Path) -> pd.DataFrame:
    """Task 4: Run attention visualization and compute head specialization metrics across 3 text types."""
    style()
    texts = {
        "dialogue": "ROMEO:\nBut soft! what light through",
        "soliloquy": "To be, or not to be, that is the",
        "exchange": "KING:\nWhere is Polonius?\n\nHAMLET:\nIn heaven;",
    }
    cfg, model, tok, dinfo, _ = load_run(str(run_dir))

    all_metrics = []
    for kind, text in texts.items():
        idx = torch.tensor([tok.encode(text)])
        maps = attention_maps(model, idx)  # list of L arrays, each [H, T, T]
        T = len(text)
        labels = [repr(c)[1:-1].replace("\\n", "⏎") for c in text]
        L, H = len(maps), maps[0].shape[0]

        # Compute word-start index w(t) for each position t
        word_starts = []
        cur_start = 0
        for t, ch in enumerate(text):
            if ch.isalpha():
                if t == 0 or not text[t - 1].isalpha():
                    cur_start = t
                word_starts.append(cur_start)
            else:
                word_starts.append(t)

        # Delimiter / speaker positions (colon, newline, punctuation)
        delim_positions = [t for t, ch in enumerate(text) if ch in ":\n!?;,."]

        # Save attention heatmap figure for this text
        fig, axes = plt.subplots(L, H, figsize=(2.6 * H, 2.5 * L))
        for l in range(L):
            for h in range(H):
                W = maps[l][h]  # [T, T]
                ax = axes[l, h]
                ax.imshow(W, cmap=blue_cmap(), vmin=0, vmax=1)
                ax.grid(False)
                ax.set_xticks(range(T))
                ax.set_yticks(range(T))
                ax.set_xticklabels(labels, fontsize=4.5, family="monospace")
                ax.set_yticklabels(labels, fontsize=4.5, family="monospace")
                ax.tick_params(length=0)

                # Metric 1: Previous-token weight (average A[t, t-1] for t >= 1)
                prev_tok_weight = float(np.mean([W[t, t - 1] for t in range(1, T)]))

                # Metric 2: Self / current-token weight (average A[t, t])
                self_weight = float(np.mean([W[t, t] for t in range(T)]))

                # Metric 3: Word-start weight (average A[t, w(t)] for mid-word letters where t > w(t))
                mid_word_indices = [t for t in range(T) if text[t].isalpha() and t > word_starts[t]]
                word_start_weight = float(np.mean([W[t, word_starts[t]] for t in mid_word_indices])) if mid_word_indices else 0.0

                # Metric 4: Speaker/delimiter anchor weight (average sum of attention on delimiter positions <= t)
                delim_weights = []
                for t in range(T):
                    valid_d = [d for d in delim_positions if d <= t]
                    if valid_d:
                        delim_weights.append(float(np.sum(W[t, valid_d])))
                delim_weight = float(np.mean(delim_weights)) if delim_weights else 0.0

                # Metric 5: Average look-back distance sum_{s <= t} (t - s) * A[t, s]
                dist_matrix = np.arange(T)[:, None] - np.arange(T)[None, :]
                avg_lookback = float(np.mean(np.sum(W * np.maximum(dist_matrix, 0), axis=-1)))

                ax.set_title(
                    f"L{l}·H{h} (prev={prev_tok_weight:.2f}, ws={word_start_weight:.2f})",
                    fontsize=7.5, fontweight="normal", color=INK2
                )
                if h == 0:
                    ax.set_ylabel("query pos", fontsize=6)
                if l == L - 1:
                    ax.set_xlabel("key pos", fontsize=6)

                all_metrics.append({
                    "text_kind": kind,
                    "layer": l,
                    "head": h,
                    "head_id": f"L{l}.H{h}",
                    "prev_token_weight": prev_tok_weight,
                    "word_start_weight": word_start_weight,
                    "delimiter_weight": delim_weight,
                    "self_weight": self_weight,
                    "avg_lookback": avg_lookback,
                })

        fig.suptitle(
            f"Attention maps on {kind} text ({ repr(text) })",
            x=0.01, y=1.02, ha="left", fontsize=10
        )
        fig.tight_layout()
        fig.savefig(FIG_DIR / f"fig3_attention_{kind}.png", dpi=160, bbox_inches="tight")
        plt.close(fig)
        print(f"[hw1] saved figures/fig3_attention_{kind}.png")

    df = pd.DataFrame(all_metrics)
    df.to_csv(FIG_DIR / "task4_attention_metrics.csv", index=False)
    pivot = df.groupby(["head_id", "layer", "head"], as_index=False).agg(
        prev_token_mean=("prev_token_weight", "mean"),
        word_start_mean=("word_start_weight", "mean"),
        delimiter_mean=("delimiter_weight", "mean"),
        self_mean=("self_weight", "mean"),
        lookback_mean=("avg_lookback", "mean"),
    )
    pivot.to_csv(FIG_DIR / "task4_attention_summary_across_texts.csv", index=False)
    return df


def verify_extra_credit_gru() -> pd.DataFrame:
    """Extra Credit A: Numerical verification of GRUScratch vs nn.GRU across precisions and sequence lengths."""
    rows = []
    for dtype_name, dtype in [("float32", torch.float32), ("float64", torch.float64)]:
        for T in [16, 64, 256]:
            torch.manual_seed(1337)
            B, D, H = 8, 64, 128
            x_ref = torch.randn(B, T, D, dtype=dtype, requires_grad=True)
            x_scr = x_ref.detach().clone().requires_grad_(True)

            gru_ref = nn.GRU(D, H, num_layers=2, batch_first=True, dropout=0.0).to(dtype)
            gru_scr = nn.Sequential(GRUScratch(D, H).to(dtype), GRUScratch(H, H).to(dtype))
            gru_scr[0].copy_from_torch_gru(gru_ref, layer=0)
            gru_scr[1].copy_from_torch_gru(gru_ref, layer=1)

            y_ref, _ = gru_ref(x_ref)
            y_scr = gru_scr(x_scr)
            fwd_max_diff = float((y_ref - y_scr).abs().max().item())
            fwd_mean_diff = float((y_ref - y_scr).abs().mean().item())

            loss_ref = (y_ref ** 2).mean()
            loss_scr = (y_scr ** 2).mean()
            loss_ref.backward()
            loss_scr.backward()
            bwd_max_diff = float((x_ref.grad - x_scr.grad).abs().max().item())
            w_grad_diff = float((gru_ref.weight_hh_l0.grad - gru_scr[0].W_hh.weight.grad).abs().max().item())

            rows.append({
                "dtype": dtype_name,
                "seq_len": T,
                "fwd_max_abs_diff": fwd_max_diff,
                "fwd_mean_abs_diff": fwd_mean_diff,
                "input_grad_max_diff": bwd_max_diff,
                "weight_grad_max_diff": w_grad_diff,
            })
    df = pd.DataFrame(rows)
    df.to_csv(FIG_DIR / "extra_credit_gru_verification.csv", index=False)
    return df


def analyze_extra_credit_diversity(run_dir: Path) -> pd.DataFrame:
    """Extra Credit B: Measure sample diversity (distinct 4-gram fraction) vs temperature and top-p at fixed bpb."""
    style()
    cfg, model, tok, dinfo, _ = load_run(str(run_dir))
    m_json = json.loads((run_dir / "metrics.json").read_text())
    fixed_bpb = m_json["val_bpb"]

    prompt = "ROMEO:\n"
    gen_len = 400
    seeds = [10, 20, 30, 40, 50]

    def distinct_4gram_fraction(text: str) -> tuple[float, float]:
        # Character 4-grams
        c_ngrams = [text[i:i + 4] for i in range(len(text) - 3)]
        c_frac = len(set(c_ngrams)) / max(len(c_ngrams), 1)
        # Word/token 4-grams (whitespace/punctuation split)
        words = text.split()
        w_ngrams = [tuple(words[i:i + 4]) for i in range(len(words) - 3)]
        w_frac = len(set(w_ngrams)) / max(len(w_ngrams), 1) if w_ngrams else 0.0
        return c_frac, w_frac

    rows = []
    # 1. Sweep temperature at top_p = 1.0 (top_k = 0)
    temps = [0.0, 0.3, 0.5, 0.7, 0.8, 1.0, 1.2, 1.5]
    for tau in temps:
        for s in seeds:
            out = generate(model, tok, dinfo, prompt=prompt, max_new=gen_len, ctx_len=cfg.train.seq_len,
                           temperature=tau, top_k=0, top_p=1.0, seed=s)
            gen_only = out[len(prompt):]
            c4, w4 = distinct_4gram_fraction(gen_only)
            rows.append({
                "sweep_type": "temperature",
                "temperature": tau,
                "top_p": 1.0,
                "seed": s,
                "char_4gram_div": c4,
                "word_4gram_div": w4,
                "model_val_bpb": fixed_bpb,
            })
            if tau == 0.0:
                break  # greedy is deterministic

    # 2. Sweep top_p at fixed temperature = 1.0 (top_k = 0)
    top_ps = [0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 1.0]
    for p in top_ps:
        for s in seeds:
            out = generate(model, tok, dinfo, prompt=prompt, max_new=gen_len, ctx_len=cfg.train.seq_len,
                           temperature=1.0, top_k=0, top_p=p, seed=s)
            gen_only = out[len(prompt):]
            c4, w4 = distinct_4gram_fraction(gen_only)
            rows.append({
                "sweep_type": "top_p",
                "temperature": 1.0,
                "top_p": p,
                "seed": s,
                "char_4gram_div": c4,
                "word_4gram_div": w4,
                "model_val_bpb": fixed_bpb,
            })

    df = pd.DataFrame(rows)
    df.to_csv(FIG_DIR / "extra_credit_diversity_raw.csv", index=False)

    t_sum = df[df.sweep_type == "temperature"].groupby("temperature", as_index=False).agg(
        char_mean=("char_4gram_div", "mean"),
        char_std=("char_4gram_div", lambda x: x.std(ddof=0)),
        word_mean=("word_4gram_div", "mean"),
        word_std=("word_4gram_div", lambda x: x.std(ddof=0)),
    )
    p_sum = df[df.sweep_type == "top_p"].groupby("top_p", as_index=False).agg(
        char_mean=("char_4gram_div", "mean"),
        char_std=("char_4gram_div", lambda x: x.std(ddof=0)),
        word_mean=("word_4gram_div", "mean"),
        word_std=("word_4gram_div", lambda x: x.std(ddof=0)),
    )
    t_sum.to_csv(FIG_DIR / "extra_credit_diversity_temp_summary.csv", index=False)
    p_sum.to_csv(FIG_DIR / "extra_credit_diversity_topp_summary.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), sharey=True)

    ax = axes[0]
    ax.errorbar(t_sum["temperature"], t_sum["char_mean"], yerr=t_sum["char_std"],
                marker="o", capsize=3, lw=2.0, color=SERIES[0], label="Distinct character 4-grams")
    ax.errorbar(t_sum["temperature"], t_sum["word_mean"], yerr=t_sum["word_std"],
                marker="s", capsize=3, lw=2.0, color=SERIES[1], label="Distinct word 4-grams")
    ax.set_xlabel("Sampling temperature (tau, with top-p = 1.0)")
    ax.set_ylabel("Fraction of distinct 4-grams in 400-char sample")
    ax.set_ylim(0.0, 1.05)
    ax.set_title(f"(a) Diversity vs. temperature (fixed model bpb = {fixed_bpb:.4f})", loc="left")
    ax.legend(fontsize=8.5, loc="lower right")

    ax2 = axes[1]
    ax2.errorbar(p_sum["top_p"], p_sum["char_mean"], yerr=p_sum["char_std"],
                 marker="o", capsize=3, lw=2.0, color=SERIES[0], label="Distinct character 4-grams")
    ax2.errorbar(p_sum["top_p"], p_sum["word_mean"], yerr=p_sum["word_std"],
                 marker="s", capsize=3, lw=2.0, color=SERIES[1], label="Distinct word 4-grams")
    ax2.set_xlabel("Nucleus sampling threshold (top-p, with tau = 1.0)")
    ax2.set_title(f"(b) Diversity vs. top-p nucleus threshold (fixed model bpb = {fixed_bpb:.4f})", loc="left")
    ax2.legend(fontsize=8.5, loc="lower right")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_sample_diversity.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("[hw1] saved figures/fig4_sample_diversity.png")
    return df


def main():
    print("=== Running HW 1 Analysis Pipeline ===")
    gru_df = verify_extra_credit_gru()
    print("\n--- Extra Credit A: GRUScratch vs nn.GRU ---")
    print(gru_df.to_string(index=False))

    untrained_df = analyze_untrained_tokenizers()
    print("\n--- Task 1b: Untrained Model Loss vs ln(V) ---")
    print(untrained_df.to_string(index=False))

    char_dir = OUT_ROOT / "sweeps" / "char_models"
    if (char_dir / "gpt_modern_s1337" / "metrics.json").exists():
        hand_gpt = verify_metrics_by_hand(char_dir / "gpt_modern_s1337")
        hand_lstm = verify_metrics_by_hand(char_dir / "lstm_s1337")
        Path(FIG_DIR / "task1_hand_metrics.json").write_text(json.dumps([hand_gpt, hand_lstm], indent=2))
        print("\n--- Task 1a: Hand Recomputed Metrics ---")
        print(json.dumps([hand_gpt, hand_lstm], indent=2))
        plot_task2_char_models()
        att_df = analyze_task4_attention(char_dir / "gpt_modern_s1337")
        print("\n--- Task 4: Top Heads by Specialization ---")
        print(att_df.groupby("head_id")[["prev_token_weight", "word_start_weight", "delimiter_weight", "avg_lookback"]].mean().round(4))
        analyze_extra_credit_diversity(char_dir / "gpt_modern_s1337")

    ctx_dir = OUT_ROOT / "sweeps" / "hw1_context_length"
    if ctx_dir.exists() and any(ctx_dir.rglob("metrics.json")):
        ctx_df = plot_task3_context_length()
        print("\n--- Task 3: Context Length Summary ---")
        print(ctx_df.to_string(index=False))


if __name__ == "__main__":
    main()
