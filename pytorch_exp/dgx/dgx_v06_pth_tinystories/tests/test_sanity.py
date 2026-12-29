from __future__ import annotations

import math
import sys
from pathlib import Path

EXPERIMENT_DIR = Path(__file__).resolve().parent.parent
if str(EXPERIMENT_DIR) not in sys.path:
    sys.path.append(str(EXPERIMENT_DIR))

import torch

from config import ExperimentConfig, ModelConfig
from engine import create_optimizer_and_scheduler, noam_lr_factor, set_global_seeds
from model import Transformer, masked_loss_stats, translate_greedy
from pytorch_exp.dgx.dgx_v06_pth_tinystories.tokenizer import SubwordTokenizer


def test_parameter_count_and_weight_tying() -> None:
    cfg = ModelConfig(
        vocab_size=8192,
        d_model=128,
        num_layers=2,
        ffn_units=256,
        num_heads=4,
        dropout_rate=0.1,
        padding_id=0,
        tie_weights=True,
    )
    model = Transformer(cfg)
    assert model.count_parameters() == 1_719_296, f"Esperado 1.719.296, obtido {model.count_parameters()}"
    assert model.shared_embedding is not None
    assert model.encoder.embedding is model.shared_embedding
    assert model.decoder.embedding is model.shared_embedding
    assert model.output_projection.weight is model.shared_embedding.weight


def test_initial_loss_scale() -> None:
    set_global_seeds(42)
    cfg = ModelConfig(vocab_size=8192, d_model=128, num_layers=2, ffn_units=256, num_heads=4)
    model = Transformer(cfg).eval()
    src = torch.randint(4, 100, (2, 16), dtype=torch.long)
    tgt = torch.randint(4, 100, (2, 17), dtype=torch.long)
    with torch.no_grad():
        logits = model(src, tgt[:, :-1])
        loss, _, _, _ = masked_loss_stats(tgt[:, 1:], logits, padding_id=0)
    expected = math.log(8192)
    assert abs(float(loss.item()) - expected) < 1.5, f"Loss inicial inesperada: {loss.item():.4f}"


def test_causal_and_padding_masks() -> None:
    set_global_seeds(42)
    cfg = ModelConfig(vocab_size=64, d_model=32, num_layers=2, ffn_units=64, num_heads=4, dropout_rate=0.0)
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


def test_noam_schedule_matches_tf() -> None:
    d_model = 128
    warmup = 2000
    lr0 = noam_lr_factor(0, d_model, warmup)
    lr_peak = noam_lr_factor(warmup - 1, d_model, warmup)
    expected_lr0 = (d_model ** -0.5) * (1.0 * (warmup ** -1.5))
    expected_peak = (d_model ** -0.5) * (warmup ** -0.5)
    assert math.isclose(lr0, expected_lr0, rel_tol=1e-9)
    assert math.isclose(lr_peak, expected_peak, rel_tol=1e-9)


def test_overfit_single_batch() -> None:
    set_global_seeds(42)
    exp_cfg = ExperimentConfig(
        model=ModelConfig(
            vocab_size=64,
            d_model=32,
            num_layers=2,
            ffn_units=64,
            num_heads=4,
            dropout_rate=0.0,
            max_source_length=16,
            max_target_length=16,
        )
    )
    exp_cfg.train.warmup_steps = 10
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

    model = Transformer(ModelConfig(vocab_size=tok.vocab_size, d_model=32, num_layers=1, ffn_units=64, num_heads=2))
    out = translate_greedy(model, sample, tok, max_source_length=32, max_target_length=8, device=torch.device("cpu"))
    assert isinstance(out, str)


def run_all() -> None:
    tests = [
        test_parameter_count_and_weight_tying,
        test_initial_loss_scale,
        test_causal_and_padding_masks,
        test_noam_schedule_matches_tf,
        test_overfit_single_batch,
        test_shared_tokenizer_and_greedy,
    ]
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}")


if __name__ == "__main__":
    run_all()
