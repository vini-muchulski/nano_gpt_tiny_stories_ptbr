from __future__ import annotations

import math
import sys
from pathlib import Path

EXPERIMENT_DIR = Path(__file__).resolve().parent.parent
QAT_DIR = EXPERIMENT_DIR / "qat"
for path_entry in (EXPERIMENT_DIR, QAT_DIR):
    if str(path_entry) not in sys.path:
        sys.path.append(str(path_entry))

import numpy as np
import torch
import torch.nn as nn

from config import ExperimentConfig, ModelConfig
from data import ParallelTokenDataset, _passthrough_collate
from engine import (
    build_optimizer_param_groups,
    cosine_warmup_lr,
    create_optimizer_and_scheduler,
    set_global_seeds,
)
from model import RMSNorm, RotaryEmbedding, Transformer, masked_loss_stats, translate_greedy
from qat_utils import (
    PoTActivationFakeQuant,
    QATConfig,
    apply_qat_wrappers,
    extract_clean_state_dict,
    extract_observer_state_dict,
)
from tokenizer import SubwordTokenizer


def test_parameter_count_weight_tying_and_bias_free() -> None:
    cfg = ModelConfig(
        vocab_size=8192,
        d_model=384,
        num_encoder_layers=6,
        num_decoder_layers=6,
        ffn_units=1024,
        num_heads=6,
        num_kv_heads=3,
        dropout_rate=0.1,
        norm_eps=1e-6,
        rope_theta=10000.0,
        use_qk_norm=True,
        padding_id=0,
        tie_weights=True,
    )
    model = Transformer(cfg)
    assert model.count_parameters() == 25_278_720, (
        f"Esperado 25.278.720, obtido {model.count_parameters()}"
    )
    assert model.shared_embedding is not None
    assert model.encoder.embedding is model.shared_embedding
    assert model.decoder.embedding is model.shared_embedding
    assert model.output_projection.weight is model.shared_embedding.weight
    assert len(model.encoder.encoder_layers) == 6
    assert len(model.decoder.decoder_layers) == 6

    for module in model.modules():
        if isinstance(module, nn.Linear):
            assert module.bias is None, "Projeções Linear devem ser sem bias"


def test_rope_preserves_norm_and_relative_dot() -> None:
    set_global_seeds(42)
    rope = RotaryEmbedding(head_dim=32, max_len=64, theta=10000.0)
    q = torch.randn(2, 4, 16, 32)
    k = torch.randn(2, 4, 16, 32)
    q_rot = rope(q)
    k_rot = rope(k)
    assert torch.allclose(q.norm(dim=-1), q_rot.norm(dim=-1), atol=1e-5)

    same_vec_q = torch.randn(1, 1, 1, 32).expand(1, 1, 10, 32).contiguous()
    same_vec_k = torch.randn(1, 1, 1, 32).expand(1, 1, 10, 32).contiguous()
    rq = rope(same_vec_q)
    rk = rope(same_vec_k)
    dot_2_5 = (rq[0, 0, 2] * rk[0, 0, 5]).sum()
    dot_6_9 = (rq[0, 0, 6] * rk[0, 0, 9]).sum()
    assert torch.allclose(dot_2_5, dot_6_9, atol=1e-5)


def test_initial_loss_scale_and_label_smoothing() -> None:
    set_global_seeds(42)
    cfg = ModelConfig(
        vocab_size=8192,
        d_model=128,
        num_encoder_layers=4,
        num_decoder_layers=2,
        ffn_units=256,
        num_heads=4,
        num_kv_heads=2,
    )
    model = Transformer(cfg).eval()
    src = torch.randint(4, 100, (2, 16), dtype=torch.long)
    tgt = torch.randint(4, 100, (2, 17), dtype=torch.long)
    with torch.no_grad():
        logits = model(src, tgt[:, :-1])
        loss_clean, _, _, _ = masked_loss_stats(tgt[:, 1:], logits, padding_id=0, label_smoothing=0.0)
        loss_smooth, _, _, _ = masked_loss_stats(tgt[:, 1:], logits, padding_id=0, label_smoothing=0.1)
    expected = math.log(8192)
    assert abs(float(loss_clean.item()) - expected) < 1.5, (
        f"Loss inicial inesperada: {loss_clean.item():.4f}"
    )
    assert torch.isfinite(loss_smooth)


def test_causal_and_padding_masks() -> None:
    set_global_seeds(42)
    cfg = ModelConfig(
        vocab_size=64,
        d_model=32,
        num_encoder_layers=2,
        num_decoder_layers=2,
        ffn_units=64,
        num_heads=4,
        num_kv_heads=2,
        dropout_rate=0.0,
    )
    model = Transformer(cfg).eval()

    src_a = torch.tensor([[2, 10, 11, 3, 0, 0]], dtype=torch.long)
    src_b = torch.tensor([[2, 10, 11, 3, 0, 0]], dtype=torch.long)
    tgt_a = torch.tensor([[2, 5, 6, 7, 8]], dtype=torch.long)
    tgt_b = torch.tensor([[2, 5, 6, 20, 30]], dtype=torch.long)

    with torch.no_grad():
        logits_a = model(src_a, tgt_a)
        logits_b = model(src_b, tgt_b)

    diff_prefix = (logits_a[:, :3, :] - logits_b[:, :3, :]).abs().max().item()
    assert diff_prefix < 1e-5, f"Vazamento causal detectado: max_diff={diff_prefix}"

    src_pad_a = torch.tensor([[2, 10, 11, 3, 0, 0]], dtype=torch.long)
    src_pad_b = torch.tensor([[2, 10, 11, 3]], dtype=torch.long)
    with torch.no_grad():
        out_a, _ = model.encode(src_pad_a)
        out_b, _ = model.encode(src_pad_b)
    assert torch.allclose(out_a[:, :4, :], out_b, atol=1e-5)


def test_cosine_schedule_and_weight_decay_groups() -> None:
    peak = 8e-4
    min_lr = 3e-5
    warmup = 4_000
    max_steps = 100_000

    assert math.isclose(cosine_warmup_lr(0, warmup, max_steps, peak, min_lr), peak / warmup, rel_tol=1e-9)
    assert math.isclose(cosine_warmup_lr(warmup - 1, warmup, max_steps, peak, min_lr), peak, rel_tol=1e-9)
    mid_step = warmup + (max_steps - warmup) // 2 - 1
    assert math.isclose(
        cosine_warmup_lr(mid_step, warmup, max_steps, peak, min_lr),
        0.5 * (peak + min_lr),
        rel_tol=1e-4,
    )
    assert math.isclose(cosine_warmup_lr(max_steps - 1, warmup, max_steps, peak, min_lr), min_lr, rel_tol=1e-9)

    model = Transformer(ModelConfig(vocab_size=64, d_model=32, num_encoder_layers=2, num_decoder_layers=1, ffn_units=64, num_heads=4, num_kv_heads=2))
    groups = build_optimizer_param_groups(model, weight_decay=0.05)
    assert len(groups) == 2
    decay_ids = {id(p) for p in groups[0]["params"]}
    no_decay_ids = {id(p) for p in groups[1]["params"]}
    assert id(model.shared_embedding.weight) in no_decay_ids
    assert id(model.shared_embedding.weight) not in decay_ids
    for module in model.modules():
        if isinstance(module, RMSNorm):
            assert id(module.weight) in no_decay_ids


def test_batched_int16_dataset() -> None:
    src = np.arange(32, dtype=np.int16).reshape(4, 8)
    tgt = np.arange(32, 64, dtype=np.int16).reshape(4, 8)
    ds = ParallelTokenDataset(src, tgt)
    batch_src, batch_tgt = _passthrough_collate(ds.__getitems__([2, 0]))
    assert batch_src.dtype == torch.int16 and batch_tgt.dtype == torch.int16
    assert tuple(batch_src.shape) == (2, 8)
    assert torch.equal(batch_src[0], torch.from_numpy(src[2]))
    assert torch.equal(batch_tgt[1], torch.from_numpy(tgt[0]))


def test_overfit_single_batch() -> None:
    set_global_seeds(42)
    exp_cfg = ExperimentConfig(
        model=ModelConfig(
            vocab_size=64,
            d_model=32,
            num_encoder_layers=2,
            num_decoder_layers=1,
            ffn_units=64,
            num_heads=4,
            num_kv_heads=2,
            dropout_rate=0.0,
            max_source_length=16,
            max_target_length=16,
        )
    )
    exp_cfg.train.warmup_steps = 5
    exp_cfg.train.max_steps = 40
    exp_cfg.train.peak_lr = 5e-3
    exp_cfg.train.min_lr = 5e-4
    exp_cfg.train.label_smoothing = 0.0
    model = Transformer(exp_cfg.model)
    optimizer, scheduler = create_optimizer_and_scheduler(model, exp_cfg)

    src = torch.tensor([[2, 5, 6, 7, 8, 3, 0, 0], [2, 9, 10, 11, 3, 0, 0, 0]], dtype=torch.long)
    tgt = torch.tensor([[2, 12, 13, 14, 3, 0, 0, 0], [2, 15, 16, 17, 18, 3, 0, 0]], dtype=torch.long)

    first_loss = None
    last_loss = None
    for _ in range(40):
        optimizer.zero_grad(set_to_none=True)
        logits = model(src, tgt[:, :-1])
        loss, _, _, _ = masked_loss_stats(tgt[:, 1:], logits, padding_id=0)
        assert torch.isfinite(loss), "Loss NaN/Inf durante overfit"
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        val = float(loss.item())
        if first_loss is None:
            first_loss = val
        last_loss = val

    assert first_loss is not None and last_loss is not None
    assert last_loss < first_loss * 0.5, f"Overfit falhou: {first_loss:.4f} -> {last_loss:.4f}"


def test_shared_tokenizer_and_greedy() -> None:
    cfg = ExperimentConfig().resolve_paths()
    assert cfg.tokenizer_path is not None and cfg.tokenizer_path.is_file()
    tok = SubwordTokenizer.load(cfg.tokenizer_path)
    assert tok.vocab_size == 8192
    sample = "Once upon a time, Lívia ate pão e maçã!"
    ids = tok.encode(sample, max_length=64)
    assert ids[0] == tok.start_id and ids[-1] == tok.end_id
    assert tok.decode(ids) == sample

    model = Transformer(
        ModelConfig(
            vocab_size=tok.vocab_size,
            d_model=32,
            num_encoder_layers=2,
            num_decoder_layers=1,
            ffn_units=64,
            num_heads=2,
            num_kv_heads=1,
        )
    )
    out = translate_greedy(model, sample, tok, max_source_length=32, max_target_length=8, device=torch.device("cpu"))
    assert isinstance(out, str)


def test_kv_cache_matches_full_forward() -> None:
    set_global_seeds(42)
    cfg = ModelConfig(
        vocab_size=64,
        d_model=32,
        num_encoder_layers=2,
        num_decoder_layers=2,
        ffn_units=64,
        num_heads=4,
        num_kv_heads=2,
        dropout_rate=0.0,
    )
    model = Transformer(cfg).eval()
    src = torch.tensor([[2, 10, 11, 12, 3, 0, 0]], dtype=torch.long)
    tgt = torch.tensor([[2, 5, 6, 7, 8, 9]], dtype=torch.long)

    with torch.no_grad():
        full_logits = model(src, tgt)
        cross_kv_cache, cross_mask = model.encode_kv(src)
        assert len(cross_kv_cache) == 2
        assert tuple(cross_kv_cache[0][0].shape) == (1, 2, 7, 8)

        step_logits = []
        self_kv_cache = None
        for pos in range(tgt.size(1)):
            logits_t, self_kv_cache = model.decode_step(
                tgt[:, pos : pos + 1],
                pos=pos,
                self_kv_cache=self_kv_cache,
                cross_kv_cache=cross_kv_cache,
                cross_attention_mask=cross_mask,
            )
            step_logits.append(logits_t)
        incremental_logits = torch.cat(step_logits, dim=1)

    max_diff = (full_logits - incremental_logits).abs().max().item()
    assert max_diff < 1e-5, f"Divergência KV-cache vs. forward completo: max_diff={max_diff}"


def test_qat_wrappers_observers_and_clean_export() -> None:
    set_global_seeds(42)
    cfg = ModelConfig(
        vocab_size=64,
        d_model=32,
        num_encoder_layers=2,
        num_decoder_layers=1,
        ffn_units=64,
        num_heads=4,
        num_kv_heads=2,
        dropout_rate=0.0,
    )
    model = Transformer(cfg)
    expected_params = model.count_parameters()
    qat_cfg = QATConfig(weight_bits=8, activation_bits=8, ema_decay=0.99, quantize_embedding=True)
    summary = apply_qat_wrappers(model, qat_cfg)
    assert summary["total_parameters"] == expected_params
    assert summary["attention_wrapped"] == 4
    assert summary["swiglu_wrapped"] == 3
    assert summary["observers"] > 0
    assert model.encoder.embedding.weight is model.decoder.embedding.weight
    assert model.output_projection.weight is model.encoder.embedding.weight

    model_device = next(model.parameters()).device
    for module in model.modules():
        if isinstance(module, PoTActivationFakeQuant):
            assert module.running_max.device == model_device
            assert module.initialized.device == model_device

    src = torch.tensor([[2, 5, 6, 7, 3, 0]], dtype=torch.long)
    tgt = torch.tensor([[2, 8, 9, 10, 3, 0]], dtype=torch.long)
    logits = model(src, tgt[:, :-1])
    loss, _, _, _ = masked_loss_stats(tgt[:, 1:], logits, padding_id=0)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.shared_embedding.weight.grad is not None
    assert torch.isfinite(model.shared_embedding.weight.grad).all()

    clean_state = extract_clean_state_dict(model)
    observer_state = extract_observer_state_dict(model)
    assert len(observer_state) == summary["observers"] * 2

    clean_model = Transformer(cfg)
    clean_model.load_state_dict(clean_state, strict=True)

    model.eval()
    with torch.no_grad():
        ref_logits = model(src, tgt[:, :-1])
        cross_kv, cross_mask = model.encode_kv(src)
        self_kv = None
        inc_list = []
        for pos in range(tgt.size(1) - 1):
            lt, self_kv = model.decode_step(
                tgt[:, pos : pos + 1],
                pos=pos,
                self_kv_cache=self_kv,
                cross_kv_cache=cross_kv,
                cross_attention_mask=cross_mask,
            )
            inc_list.append(lt)
        inc_logits = torch.cat(inc_list, dim=1)
    assert torch.allclose(ref_logits, inc_logits, atol=1e-5)

    restored = Transformer(cfg)
    restored.load_state_dict(clean_state, strict=True)
    apply_qat_wrappers(restored, qat_cfg)
    restored.load_state_dict(observer_state, strict=False)
    restored.eval()
    with torch.no_grad():
        restored_logits = restored(src, tgt[:, :-1])
    assert torch.allclose(ref_logits, restored_logits, atol=1e-6)


def run_all() -> None:
    tests = [
        test_parameter_count_weight_tying_and_bias_free,
        test_rope_preserves_norm_and_relative_dot,
        test_initial_loss_scale_and_label_smoothing,
        test_causal_and_padding_masks,
        test_kv_cache_matches_full_forward,
        test_cosine_schedule_and_weight_decay_groups,
        test_batched_int16_dataset,
        test_overfit_single_batch,
        test_shared_tokenizer_and_greedy,
        test_qat_wrappers_observers_and_clean_export,
    ]
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}")


if __name__ == "__main__":
    run_all()
