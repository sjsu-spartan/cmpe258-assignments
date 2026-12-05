"""Correctness tests -- run before trusting any number.   python -m pytest nanolm/tests -q

The most important one is test_causality: a model that can peek at future tokens gets a
spectacular (and meaningless) bpb. Every input add-on (SmearGate, BigramHash, ...) is a chance
to leak, so each golf feature is checked individually.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from nanolm.config import ModelConfig, TrainConfig, load_config
from nanolm.data import ByteTokenizer, CharTokenizer, byte_lut_tensors, count_bytes
from nanolm.device import get_device
from nanolm.evaluate import evaluate
from nanolm.models import build_model
from nanolm.optim import zeropower_via_newtonschulz5, lr_multiplier
from nanolm.quant import export_artifact

GOLF_FEATURES = {
    "plain": {},
    "golf_baseline": dict(qk_norm=True, qk_gain_init=1.5, logit_softcap=30.0, zero_init_proj=True,
                          embed_norm=True, layer_scales=True, resid_mix=True, unet_skips=True,
                          mlp="relu2", n_kv_heads=2),
    "smear": dict(smear_gate=True),
    "bigram": dict(bigram_buckets=257, bigram_dim=16),
    "xsa": dict(xsa_last_n=2),
    "value_residual": dict(value_residual=True),
    "partial_rope_lnscale": dict(rope_dims=4, ln_scale=True),
    "parallel": dict(parallel_from=1),
    "attn_gate": dict(attn_gate=True),
    "recurrence": dict(recur_layers=[1, 2], recur_times=2),
    "learned_pos_layernorm": dict(pos="learned", norm="layernorm", mlp="gelu", bias=True),
    "swiglu": dict(mlp="swiglu"),
    "share_mlp": dict(share_mlp=2),
    "share_mlp_rank": dict(share_mlp=2, share_rank=4),
    "share_mlp_all": dict(share_mlp=4, share_rank=2),
}


def small_cfg(**kw):
    base = dict(arch="gpt", vocab_size=97, dim=32, n_layers=4, n_heads=4, max_seq_len=64)
    base.update(kw)
    return ModelConfig(**base)


@pytest.mark.parametrize("feature", list(GOLF_FEATURES))
def test_causality(feature):
    torch.manual_seed(0)
    model = build_model(small_cfg(**GOLF_FEATURES[feature])).eval()
    # zero-init projections make blocks identity at init -> perturb so the test is meaningful
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.05 * torch.randn_like(p))
    x = torch.randint(0, 97, (2, 24))
    x2 = x.clone()
    x2[:, 15:] = torch.randint(0, 97, (2, 9))            # change only the future
    with torch.no_grad():
        a, b = model(x), model(x2)
    assert torch.allclose(a[:, :15], b[:, :15], atol=1e-5), f"{feature}: future tokens leak into the past"
    assert not torch.allclose(a[:, 15:], b[:, 15:]), f"{feature}: model ignores its input"


@pytest.mark.parametrize("arch", ["rnn", "gru", "lstm", "lstm_scratch"])
def test_recurrent_shapes_and_causality(arch):
    torch.manual_seed(0)
    m = build_model(ModelConfig(arch=arch, vocab_size=50, dim=16, n_layers=2)).eval()
    x = torch.randint(0, 50, (3, 12))
    x2 = x.clone()
    x2[:, 8:] = 0
    with torch.no_grad():
        a, b = m(x), m(x2)
    assert a.shape == (3, 12, 50)
    assert torch.allclose(a[:, :8], b[:, :8], atol=1e-5)


def test_gqa_matches_shapes_and_params():
    mha = build_model(small_cfg())
    gqa = build_model(small_cfg(n_kv_heads=1))
    n = lambda m: sum(p.numel() for p in m.parameters())
    assert n(gqa) < n(mha)
    assert gqa(torch.randint(0, 97, (1, 8))).shape == (1, 8, 97)


def test_newton_schulz_orthogonalizes():
    torch.manual_seed(0)
    G = torch.randn(64, 128) @ torch.diag(torch.logspace(-2, 1, 128))   # badly conditioned
    s = torch.linalg.svdvals(zeropower_via_newtonschulz5(G, steps=5).float())
    # quintic NS is tuned for speed, not exactness: singular values land in roughly [0.7, 1.2]
    assert s.max() < 1.3 and s.min() > 0.5, s


def test_byte_luts_count_utf8_bytes():
    text = "héllo wörld — ok"
    for tok in (CharTokenizer.from_text(text), ByteTokenizer()):
        ids = torch.tensor([tok.encode(text)])
        base, lead, boundary = (torch.tensor(a) for a in tok.byte_luts())
        nbytes = count_bytes(ids[:, :-1], ids[:, 1:], (base.int(), lead, boundary)).sum().item()
        first = len(tok.decode(ids[0, :1].tolist()).encode())
        assert nbytes + first == len(text.encode("utf-8"))


def test_sentencepiece_luts_if_available():
    import os
    path = "data/golf/tokenizers/fineweb_1024_bpe.model"
    if not os.path.exists(path):
        pytest.skip("golf tokenizer not downloaded")
    from nanolm.data import SentencePieceTokenizer
    tok = SentencePieceTokenizer(path)
    text = "The quick brown fox jumps over the lazy dog. Ünïcödé too!"
    ids = torch.tensor([[1] + tok.encode(text)])               # BOS then text, as in the golf shards
    luts = tuple(torch.tensor(a) for a in tok.byte_luts())
    nbytes = count_bytes(ids[:, :-1], ids[:, 1:], (luts[0].int(), luts[1], luts[2])).sum().item()
    assert nbytes == len(text.encode("utf-8"))


@pytest.mark.parametrize("stride", [0, 8, 16])
def test_eval_scores_each_token_once(stride):
    torch.manual_seed(0)
    d = get_device("cpu")
    m = build_model(small_cfg())
    val = np.random.default_rng(0).integers(0, 97, size=400).astype(np.uint16)
    luts = (torch.ones(97, dtype=torch.int32), torch.zeros(97, dtype=torch.bool), torch.zeros(97, dtype=torch.bool))
    r = evaluate(m, val, 32, 4, luts, d, stride=stride)
    expected = (399 // 32) * 32 if stride == 0 else 399
    assert r["tokens"] == expected
    assert math.isclose(r["bpb"], r["loss"] / math.log(2), rel_tol=1e-6)    # 1 byte per token here


def test_quant_roundtrip_small_error():
    torch.manual_seed(0)
    m = build_model(small_cfg(dim=512, n_layers=1, n_heads=8))
    for bits, tol in ((8, 0.02), (6, 0.08)):
        blob, deq = export_artifact(m, bits, "lzma")
        sd = m.state_dict()
        w, wq = sd["blocks.0.mlp.fc.weight"], deq["blocks.0.mlp.fc.weight"]
        assert (w - wq).norm() / w.norm() < tol
        assert len(blob) < sum(t.numel() for t in sd.values()) * 4


def test_config_rejects_typos():
    with pytest.raises(KeyError):
        load_config(None, ["model.n_layer=6"])
    cfg = load_config(None, ["model.recur_layers=[3,4]", "train.lr=1e-3"])
    assert cfg.model.recur_layers == [3, 4] and cfg.train.lr == 1e-3


def test_wsd_schedule_shape():
    t = TrainConfig(schedule="wsd", warmup_steps=0, warmdown_frac=0.2, min_lr_frac=0.0)
    assert lr_multiplier(t, 0, 0.5) == 1.0
    assert abs(lr_multiplier(t, 0, 0.9) - 0.5) < 1e-9
    assert abs(lr_multiplier(t, 0, 1.0)) < 1e-9


# ------------------------------------------------------------------ tokenizers added for Part 1
SHAKESPEARE_LIKE = ("First Citizen:\nBefore we proceed any further, hear me speak.\n\n"
                    "All:\nSpeak, speak.  Naïve café — 1234 tokens!\n") * 20


def _exact_bytes(tok, text):
    ids = torch.tensor([tok.encode(text)])
    base, lead, boundary = (torch.tensor(a) for a in tok.byte_luts())
    n = count_bytes(ids[:, :-1], ids[:, 1:], (base.int(), lead, boundary)).sum().item()
    first = int(base[ids[0, 0]])
    return n + first


def test_word_tokenizer_lossless_with_byte_fallback():
    from nanolm.data import WordTokenizer
    tok = WordTokenizer.train(SHAKESPEARE_LIKE, vocab_size=280)
    unseen = "Zebra-quagga met Ünïcödé friends 😀 in 2026."
    for text in (SHAKESPEARE_LIKE, unseen):
        assert tok.decode(tok.encode(text)) == text
        assert _exact_bytes(tok, text) == len(text.encode("utf-8"))
    assert any(i < 256 for i in tok.encode(unseen))      # OOV words fell back to bytes


def test_trained_sentencepiece_is_lossless(tmp_path):
    from nanolm.data import SentencePieceTokenizer, train_sentencepiece
    model = train_sentencepiece(SHAKESPEARE_LIKE, "bpe", 300, str(tmp_path / "sp"))
    tok = SentencePieceTokenizer(model)
    text = "Before we proceed, hear me.\n\nAll:\n  Speak café 😀!"
    assert tok.decode(tok.encode(text)) == text
    # the very first piece carries SentencePiece's dummy-prefix space, which is not a real byte
    assert abs(_exact_bytes(tok, text) - len(text.encode("utf-8"))) <= 1


def test_uint32_shards_roundtrip(tmp_path):
    from nanolm.data import read_shard, write_shard
    ids = np.array([0, 5, 70000, 151000], dtype=np.int64)
    write_shard(tmp_path / "x.bin", ids, vocab_size=151_936)
    assert read_shard(tmp_path / "x.bin").tolist() == ids.tolist()
    write_shard(tmp_path / "y.bin", ids[:2], vocab_size=1024)
    assert read_shard(tmp_path / "y.bin").dtype.itemsize == 2


# ------------------------------------------------------------------ Part 2 (pretrained models)
def _tiny_llama():
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    cfg = transformers.LlamaConfig(vocab_size=101, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64)
    return transformers.LlamaForCausalLM(cfg).eval()


def test_token_logprobs_matches_hf_loss():
    from nanolm.finetune import IGNORE, token_logprobs
    model = _tiny_llama()
    ids = torch.randint(0, 101, (3, 20))
    att = torch.ones_like(ids)
    labels = ids.clone()
    labels[:, :8] = IGNORE                        # prompt tokens are not scored
    with torch.no_grad():
        lp, n = token_logprobs(model, ids, att, labels, chunk=7)     # odd chunk size on purpose
        hf = model(input_ids=ids, attention_mask=att, labels=labels).loss
    assert torch.allclose(-(lp.sum() / n.sum()), hf, atol=1e-5)
    assert n.tolist() == [12.0, 12.0, 12.0]


def test_dpo_starts_at_zero_margin_with_lora():
    peft = pytest.importorskip("peft")
    from nanolm.finetune import IGNORE, dpo_terms
    model = peft.get_peft_model(_tiny_llama(), peft.LoraConfig(r=4, target_modules=["q_proj", "v_proj"]))
    model.eval()
    def batch():
        ids = torch.randint(0, 101, (2, 16))
        lab = ids.clone()
        lab[:, :6] = IGNORE
        return ids, torch.ones_like(ids), lab
    with torch.no_grad():
        loss, acc, margin = dpo_terms(model, (batch(), batch()), beta=0.1)
    assert abs(margin.item()) < 1e-6              # LoRA B starts at 0: policy == reference
    assert abs(loss.item() - math.log(2)) < 1e-5  # -log sigmoid(0)
    assert acc.item() == 0.5                      # ties count as half


# ------------------------------------------------------------------------------ HW 4: share_mlp / share_rank
def _perturbed(**kw):
    torch.manual_seed(0)
    m = build_model(small_cfg(n_layers=4, **kw)).eval()
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.05 * torch.randn_like(p))
    return m


def test_share_mlp_ties_tensors_and_saves_parameters():
    base = build_model(small_cfg(n_layers=4))
    shared = build_model(small_cfg(n_layers=4, share_mlp=2))
    n = lambda m: sum(p.numel() for p in m.parameters())
    assert shared.blocks[0].mlp.fc.weight is shared.blocks[1].mlp.fc.weight          # same tensor within a group
    assert shared.blocks[2].mlp.fc.weight is shared.blocks[3].mlp.fc.weight
    assert shared.blocks[0].mlp.fc.weight is not shared.blocks[2].mlp.fc.weight      # different groups differ
    one_mlp = sum(p.numel() for p in base.blocks[0].mlp.parameters())
    assert n(base) - n(shared) == 2 * one_mlp                                        # two MLPs removed from a 4-layer model
    assert len({id(p) for p in shared.matrix_params()}) == len(shared.matrix_params())   # Muon never sees a tensor twice


def test_share_mlp_rank_adds_layer_specific_parameters_that_start_as_pure_sharing():
    torch.manual_seed(0)
    plain = build_model(small_cfg(n_layers=4, share_mlp=2)).eval()
    torch.manual_seed(0)
    ranked = build_model(small_cfg(n_layers=4, share_mlp=2, share_rank=4)).eval()
    assert ranked.blocks[0].mlp.fc_a is not ranked.blocks[1].mlp.fc_a                # deltas are per layer
    assert float(ranked.blocks[1].mlp.fc_a.detach().abs().sum()) == 0.0                       # delta starts at zero
    x = torch.randint(0, 97, (2, 16))
    # zero delta: the output must not depend on the delta's B matrix, so zeroing B changes nothing
    with torch.no_grad():
        a = ranked(x)
        for b in ranked.blocks:
            b.mlp.fc_b.zero_(); b.mlp.proj_b.zero_()
        assert torch.allclose(a, ranked(x), atol=1e-6)


def test_share_mlp_gradients_accumulate_into_the_shared_tensor():
    torch.manual_seed(0)
    m = build_model(small_cfg(n_layers=4, share_mlp=2))
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.05 * torch.randn_like(p))
    x = torch.randint(0, 97, (2, 16))
    torch.nn.functional.cross_entropy(m(x).view(-1, 97), x.view(-1)).backward()
    assert m.blocks[0].mlp.fc.weight.grad is not None and float(m.blocks[0].mlp.fc.weight.grad.abs().sum()) > 0


def test_share_mlp_off_by_default_and_group_larger_than_depth_is_one_shared_mlp():
    cfg = small_cfg(n_layers=4)
    assert cfg.share_mlp == 0 and cfg.share_rank == 0
    m = build_model(small_cfg(n_layers=4, share_mlp=4))
    assert len({id(b.mlp.fc.weight) for b in m.blocks}) == 1


def test_share_mlp_uneven_groups():
    m = build_model(small_cfg(n_layers=5, share_mlp=2))                               # groups: [0,1] [2,3] [4]
    ids = [id(b.mlp.fc.weight) for b in m.blocks]
    assert ids[0] == ids[1] and ids[2] == ids[3] and len({ids[0], ids[2], ids[4]}) == 3


def test_share_mlp_logits_up_to_t_ignore_all_later_tokens():
    # strongest causality statement for the new key: changing ANY token after position t never changes logits at or before t
    m = _perturbed(share_mlp=2, share_rank=4)
    x = torch.randint(0, 97, (3, 20))
    for t in (0, 5, 12):
        x2 = x.clone()
        x2[:, t + 1:] = torch.randint(0, 97, (3, 20 - t - 1))
        with torch.no_grad():
            assert torch.allclose(m(x)[:, : t + 1], m(x2)[:, : t + 1], atol=1e-5), f"leak at t={t}"


def test_share_rank_delta_gradients_at_step_zero():
    # With A = 0 and B random: dL/dB = 0 exactly (the output does not depend on B yet) and dL/dA is not zero. Muon therefore
    # starts moving A first. This pins down the intended behaviour of the zero-initialised delta.
    torch.manual_seed(0)
    m = build_model(small_cfg(n_layers=4, share_mlp=2, share_rank=4))
    with torch.no_grad():
        for n, p in m.named_parameters():
            if not n.endswith(("fc_a", "proj_a", "fc_b", "proj_b")):
                p.add_(0.05 * torch.randn_like(p))
    x = torch.randint(0, 97, (2, 16))
    torch.nn.functional.cross_entropy(m(x).view(-1, 97), x.view(-1)).backward()
    mlp = m.blocks[1].mlp
    assert float(mlp.fc_b.grad.abs().sum()) == 0.0 and float(mlp.proj_b.grad.abs().sum()) == 0.0
    assert float(mlp.fc_a.grad.abs().sum()) > 0.0 and float(mlp.proj_a.grad.abs().sum()) > 0.0


def test_share_mlp_exported_artifact_stores_a_shared_tensor_once():
    from nanolm.quant import dequantize_state_dict, quantize_state_dict
    torch.manual_seed(0)
    # dim 192: the MLP matrices (192 x 768 = 147k) are above quantize's 65,536-element threshold, so they are really quantized
    base = build_model(small_cfg(dim=192, n_layers=4, n_heads=4, max_seq_len=64))
    shared = build_model(small_cfg(dim=192, n_layers=4, n_heads=4, max_seq_len=64, share_mlp=2))
    qb = quantize_state_dict(dict(base.state_dict()), 8)
    qs = quantize_state_dict(dict(shared.state_dict()), 8)
    # fc and proj of layers 1 and 3 are aliases of layers 0 and 2: stored once, restored on load
    assert len(qs["aliases"]) >= 4 and len(qs["q"]) < len(qb["q"])
    deq = dequantize_state_dict(qs)
    assert torch.equal(deq["blocks.1.mlp.fc.weight"], deq["blocks.0.mlp.fc.weight"])
    assert torch.equal(deq["blocks.3.mlp.proj.weight"], deq["blocks.2.mlp.proj.weight"])


def test_share_mlp_forward_equals_an_unshared_model_with_tiled_weights_and_gradients_add_up():
    # The strong test: a shared model must compute exactly what an UNSHARED model computes when that model's layer-1 MLP is a copy of its layer-0 MLP
    # (and layer 3 of layer 2), and the shared tensor's gradient must be the SUM of the two copies' gradients. It fails if layer 1 ignored the shared tensor.
    torch.manual_seed(0)
    shared = build_model(small_cfg(n_layers=4, share_mlp=2))
    torch.manual_seed(0)
    plain = build_model(small_cfg(n_layers=4))
    with torch.no_grad():
        for p in shared.parameters():
            p.add_(0.05 * torch.randn_like(p))
        sd = {k: v.clone() for k, v in shared.state_dict().items()}
        for i in range(4):
            lead = (i // 2) * 2
            for k in ("fc.weight", "proj.weight"):
                sd[f"blocks.{i}.mlp.{k}"] = sd[f"blocks.{lead}.mlp.{k}"].clone()
        plain.load_state_dict(sd)
    x = torch.randint(0, 97, (2, 16))
    ys, yp = shared(x), plain(x)
    assert torch.allclose(ys, yp, atol=1e-6)
    torch.nn.functional.cross_entropy(ys.view(-1, 97), x.view(-1)).backward()
    torch.nn.functional.cross_entropy(yp.view(-1, 97), x.view(-1)).backward()
    for lead in (0, 2):
        g = shared.blocks[lead].mlp.fc.weight.grad
        assert torch.allclose(g, plain.blocks[lead].mlp.fc.weight.grad + plain.blocks[lead + 1].mlp.fc.weight.grad, atol=1e-5)


def test_share_rank_delta_with_zero_init_projection_only_the_proj_delta_moves_first():
    # With the golf baseline's zero_init_proj the proj weights start at zero, so the hidden activations feeding fc's delta get no gradient at step 0:
    # fc_a.grad is exactly zero and only proj_a moves. Documented so nobody is surprised by a flat fc delta at the start of a run.
    torch.manual_seed(0)
    m = build_model(small_cfg(n_layers=4, share_mlp=2, share_rank=4, zero_init_proj=True))
    x = torch.randint(0, 97, (2, 16))
    torch.nn.functional.cross_entropy(m(x).view(-1, 97), x.view(-1)).backward()
    mlp = m.blocks[1].mlp
    assert float(mlp.fc_a.grad.abs().sum()) == 0.0
    assert float(mlp.proj_a.grad.abs().sum()) > 0.0


def test_share_rank_factors_are_wide_for_muon_symmetry():
    m = build_model(small_cfg(n_layers=4, share_mlp=2, share_rank=4))
    for b in m.blocks:
        mlp = b.mlp
        assert mlp.fc_a.shape == (4, mlp.fc.out_features)
        assert mlp.fc_b.shape == (4, mlp.fc.in_features)
        assert mlp.proj_a.shape == (4, mlp.proj.out_features)
        assert mlp.proj_b.shape == (4, mlp.proj.in_features)
        for p in (mlp.fc_a, mlp.fc_b, mlp.proj_a, mlp.proj_b):
            assert p.shape[0] < p.shape[1]
