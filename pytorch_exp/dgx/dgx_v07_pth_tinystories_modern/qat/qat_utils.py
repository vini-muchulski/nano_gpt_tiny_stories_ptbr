from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from config import ExperimentConfig, ModelConfig
from engine import (
    RunningTokenMetrics,
    append_history_entry,
    create_optimizer_and_scheduler,
    evaluate_loader,
    format_duration,
    load_history,
    load_model_from_best_weights,
)
from model import TiedEmbeddingOutput, Transformer, masked_loss_stats


@dataclass
class QATConfig:
    weight_bits: int = 8
    activation_bits: int = 8
    ema_decay: float = 0.99
    quantize_embedding: bool = True
    calibration_batches: int = 32

    @property
    def mode_tag(self) -> str:
        return f"w{self.weight_bits}a{self.activation_bits}"


def pot_fake_quant(
    inputs: torch.Tensor,
    max_val: torch.Tensor,
    bits: int,
) -> torch.Tensor:
    qmin = float(-(1 << (bits - 1)))
    qmax = float((1 << (bits - 1)) - 1)
    x_f32 = inputs.float()
    safe_max = max_val.detach().float().clamp_min(1e-8)
    exponent = torch.ceil(torch.log2(safe_max / qmax))
    scale = torch.pow(2.0, exponent)
    quantized = torch.clamp(torch.floor(x_f32 / scale + 0.5), qmin, qmax)
    dequantized = (quantized * scale).to(dtype=inputs.dtype)
    return inputs + (dequantized - inputs).detach()


class PoTActivationFakeQuant(nn.Module):
    def __init__(self, bits: int = 8, ema_decay: float = 0.99):
        super().__init__()
        self.bits = bits
        self.ema_decay = ema_decay
        self.register_buffer("running_max", torch.zeros((), dtype=torch.float32))
        self.register_buffer("initialized", torch.zeros((), dtype=torch.bool))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if self.training or not bool(self.initialized.item()):
            batch_max = inputs.detach().float().abs().amax().clamp_min(1e-8)
            if not bool(self.initialized.item()):
                self.running_max.copy_(batch_max)
                self.initialized.fill_(True)
            else:
                self.running_max.mul_(self.ema_decay).add_(batch_max * (1.0 - self.ema_decay))
        return pot_fake_quant(inputs, self.running_max, self.bits)


class QATLinear(nn.Module):
    def __init__(
        self,
        linear: nn.Linear,
        weight_bits: int = 8,
        activation_bits: int = 8,
        ema_decay: float = 0.99,
    ):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.weight_bits = weight_bits
        self.weight = linear.weight
        self.bias = linear.bias
        self.act_quant = PoTActivationFakeQuant(bits=activation_bits, ema_decay=ema_decay)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x_q = self.act_quant(inputs)
        w_max = self.weight.detach().float().abs().amax()
        w_q = pot_fake_quant(self.weight, w_max, self.weight_bits).to(dtype=x_q.dtype)
        bias = self.bias.to(dtype=x_q.dtype) if self.bias is not None else None
        return F.linear(x_q, w_q, bias)


class QATEmbedding(nn.Module):
    def __init__(self, embedding: nn.Embedding, weight_bits: int = 8):
        super().__init__()
        self.num_embeddings = embedding.num_embeddings
        self.embedding_dim = embedding.embedding_dim
        self.padding_idx = embedding.padding_idx
        self.weight_bits = weight_bits
        self.weight = embedding.weight

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        w_max = self.weight.detach().float().abs().amax()
        w_q = pot_fake_quant(self.weight, w_max, self.weight_bits)
        return F.embedding(indices, w_q, self.padding_idx)


class QATTiedEmbeddingOutput(nn.Module):
    def __init__(
        self,
        tied_output: TiedEmbeddingOutput,
        weight_bits: int = 8,
        activation_bits: int = 8,
        ema_decay: float = 0.99,
    ):
        super().__init__()
        self.weight_bits = weight_bits
        self.weight = tied_output.weight
        self.act_quant = PoTActivationFakeQuant(bits=activation_bits, ema_decay=ema_decay)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x_q = self.act_quant(inputs)
        w_max = self.weight.detach().float().abs().amax()
        w_q = pot_fake_quant(self.weight, w_max, self.weight_bits).to(dtype=x_q.dtype)
        return F.linear(x_q, w_q, None)


def _replace_linear_modules(module: nn.Module, qat_cfg: QATConfig) -> int:
    replaced = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            setattr(
                module,
                name,
                QATLinear(
                    child,
                    weight_bits=qat_cfg.weight_bits,
                    activation_bits=qat_cfg.activation_bits,
                    ema_decay=qat_cfg.ema_decay,
                ),
            )
            replaced += 1
        elif isinstance(child, TiedEmbeddingOutput):
            setattr(
                module,
                name,
                QATTiedEmbeddingOutput(
                    child,
                    weight_bits=qat_cfg.weight_bits,
                    activation_bits=qat_cfg.activation_bits,
                    ema_decay=qat_cfg.ema_decay,
                ),
            )
            replaced += 1
        else:
            replaced += _replace_linear_modules(child, qat_cfg)
    return replaced


def apply_qat_wrappers(model: Transformer, qat_cfg: QATConfig) -> dict[str, int]:
    embedding_wrapped = 0
    if qat_cfg.quantize_embedding:
        if model.shared_embedding is not None:
            qat_emb = QATEmbedding(model.shared_embedding, weight_bits=qat_cfg.weight_bits)
            model.shared_embedding = qat_emb
            model.encoder.embedding = qat_emb
            model.decoder.embedding = qat_emb
            embedding_wrapped = 1
        else:
            model.encoder.embedding = QATEmbedding(
                model.encoder.embedding,
                weight_bits=qat_cfg.weight_bits,
            )
            model.decoder.embedding = QATEmbedding(
                model.decoder.embedding,
                weight_bits=qat_cfg.weight_bits,
            )
            embedding_wrapped = 2

    linear_wrapped = _replace_linear_modules(model, qat_cfg)
    return {
        "linear_and_head_wrapped": linear_wrapped,
        "embedding_wrapped": embedding_wrapped,
        "total_parameters": model.count_parameters(),
    }


def extract_clean_state_dict(model: Transformer) -> dict[str, torch.Tensor]:
    clean: dict[str, torch.Tensor] = {}
    for key, value in model.state_dict().items():
        if ".act_quant." in key:
            continue
        clean[key] = value.detach().cpu().float()
    return clean


def load_base_model_for_qat(
    base_weights_path: Path,
    device: torch.device,
    qat_dropout: float = 0.0,
) -> tuple[Transformer, dict[str, Any]]:
    if not base_weights_path.is_file():
        raise FileNotFoundError(f"Pesos base FP32 não encontrados: {base_weights_path}")
    payload = torch.load(base_weights_path, map_location=device, weights_only=False)
    model_cfg = ModelConfig(**payload["model_config"])
    model_cfg.dropout_rate = qat_dropout
    model = Transformer(model_cfg).to(device)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    return model, payload


@torch.no_grad()
def calibrate_qat_observers(
    model: Transformer,
    loader: DataLoader,
    device: torch.device,
    num_batches: int = 32,
) -> int:
    was_training = model.training
    model.train()
    non_blocking = device.type == "cuda"
    batches_run = 0
    try:
        for batch_idx, (source_inputs, targets) in enumerate(loader):
            if batch_idx >= num_batches:
                break
            source_inputs = source_inputs.to(device, non_blocking=non_blocking).long()
            targets = targets.to(device, non_blocking=non_blocking).long()
            _ = model(source_inputs, targets[:, :-1])
            batches_run += 1
        return batches_run
    finally:
        if not was_training:
            model.eval()


def save_qat_checkpoint(
    path: Path,
    model: Transformer,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    qat_cfg: QATConfig,
    step: int,
    best_step: int,
    best_validation_loss: float,
    evals_without_improvement: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "step": int(step),
        "best_step": int(best_step),
        "best_validation_loss": float(best_validation_loss),
        "evals_without_improvement": int(evals_without_improvement),
        "model_config": asdict(model.config),
        "qat_config": asdict(qat_cfg),
        "qat_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
    }
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(path)


def save_best_qat_weights(
    path: Path,
    model: Transformer,
    qat_cfg: QATConfig,
    step: int,
    best_validation_loss: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clean_state = extract_clean_state_dict(model)
    payload = {
        "step": int(step),
        "best_validation_loss": float(best_validation_loss),
        "model_config": asdict(model.config),
        "qat_config": asdict(qat_cfg),
        "model_state_dict": clean_state,
    }
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(path)


def _infinite_loader(loader: DataLoader):
    while True:
        for batch in loader:
            yield batch


def run_qat_finetuning(
    model: Transformer,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg: ExperimentConfig,
    qat_cfg: QATConfig,
    device: torch.device,
    train_batch_count: int,
) -> dict[str, Any]:
    optimizer, scheduler = create_optimizer_and_scheduler(model, cfg)
    start_step = 0
    best_step = 0
    best_validation_loss = float("inf")
    evals_without_improvement = 0

    if cfg.latest_checkpoint_path.is_file():
        ckpt = torch.load(cfg.latest_checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["qat_state_dict"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_step = int(ckpt["step"])
        best_step = int(ckpt["best_step"])
        best_validation_loss = float(ckpt["best_validation_loss"])
        evals_without_improvement = int(ckpt.get("evals_without_improvement", 0))
        print(
            f"Checkpoint QAT restaurado: {cfg.latest_checkpoint_path} "
            f"(step={start_step:,}, best_step={best_step:,}, best_val_loss={best_validation_loss:.4f})"
        )
    else:
        pre_val_loss, pre_val_acc, _ = evaluate_loader(
            model,
            val_loader,
            device=device,
            use_bf16=False,
            padding_id=cfg.model.padding_id,
        )
        best_validation_loss = pre_val_loss
        save_best_qat_weights(
            cfg.best_weights_path,
            model,
            qat_cfg=qat_cfg,
            step=0,
            best_validation_loss=best_validation_loss,
        )
        print(
            f"Baseline QAT ({qat_cfg.mode_tag}) pré-fine-tuning | "
            f"val_loss={pre_val_loss:.4f} | val_acc={pre_val_acc:.4f}"
        )

    print(
        f"Próximo step QAT: {start_step + 1:,} / {cfg.train.max_steps:,} "
        f"(validação a cada {cfg.train.eval_every_steps:,} steps)"
    )

    train_metrics = RunningTokenMetrics(device)
    train_iter = _infinite_loader(train_loader)
    non_blocking = device.type == "cuda"
    padding_id = cfg.model.padding_id
    steps_ran = start_step

    tb_writer = None
    if cfg.train.use_tensorboard:
        from torch.utils.tensorboard import SummaryWriter

        cfg.tensorboard_dir.mkdir(parents=True, exist_ok=True)
        tb_writer = SummaryWriter(log_dir=str(cfg.tensorboard_dir))

    model.train()
    session_started_at = time.perf_counter()
    window_started_at = session_started_at
    window_steps_done = 0

    progress = tqdm(
        range(start_step + 1, cfg.train.max_steps + 1),
        initial=start_step,
        total=cfg.train.max_steps,
        desc=f"QAT {qat_cfg.mode_tag} (steps)",
        unit="step",
    )

    try:
        for step in progress:
            source_inputs, targets = next(train_iter)
            source_inputs = source_inputs.to(device, non_blocking=non_blocking).long()
            targets = targets.to(device, non_blocking=non_blocking).long()
            decoder_inputs = targets[:, :-1]
            expected_outputs = targets[:, 1:]

            optimizer.zero_grad(set_to_none=True)
            logits = model(source_inputs, decoder_inputs)
            loss, loss_sum, correct, token_count = masked_loss_stats(
                expected_outputs,
                logits,
                padding_id=padding_id,
                label_smoothing=cfg.train.label_smoothing,
            )

            loss.backward()
            if cfg.train.grad_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    cfg.train.grad_clip_norm,
                )
            optimizer.step()
            scheduler.step()

            train_metrics.update(loss_sum, correct, token_count)
            window_steps_done += 1
            steps_ran = step

            if step % cfg.train.log_every_steps == 0 or step == cfg.train.max_steps:
                t_loss, t_acc, _ = train_metrics.compute()
                progress.set_postfix(loss=f"{t_loss:.4f}", acc=f"{t_acc:.4f}")
                if tb_writer is not None:
                    tb_writer.add_scalar("qat_train/loss", t_loss, step)
                    tb_writer.add_scalar("qat_train/accuracy", t_acc, step)
                    tb_writer.add_scalar("qat_train/lr", float(scheduler.get_last_lr()[0]), step)

            if step % cfg.train.eval_every_steps == 0 or step == cfg.train.max_steps:
                current_train_loss, current_train_acc, _ = train_metrics.compute()
                current_val_loss, current_val_acc, _ = evaluate_loader(
                    model,
                    val_loader,
                    device=device,
                    use_bf16=False,
                    padding_id=padding_id,
                )
                model.train()

                current_lr = float(scheduler.get_last_lr()[0])
                window_duration = time.perf_counter() - window_started_at
                steps_per_sec = window_steps_done / max(window_duration, 1e-6)
                eta_seconds = (cfg.train.max_steps - step) / max(steps_per_sec, 1e-6)

                if tb_writer is not None:
                    tb_writer.add_scalar("qat_val/loss", current_val_loss, step)
                    tb_writer.add_scalar("qat_val/accuracy", current_val_acc, step)
                    tb_writer.add_scalar("qat_perf/steps_per_sec", steps_per_sec, step)
                    tb_writer.flush()

                saved_best = False
                if current_val_loss < best_validation_loss:
                    best_validation_loss = current_val_loss
                    best_step = step
                    evals_without_improvement = 0
                    save_best_qat_weights(
                        cfg.best_weights_path,
                        model,
                        qat_cfg=qat_cfg,
                        step=step,
                        best_validation_loss=best_validation_loss,
                    )
                    saved_best = True
                else:
                    evals_without_improvement += 1

                save_qat_checkpoint(
                    cfg.latest_checkpoint_path,
                    model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    qat_cfg=qat_cfg,
                    step=step,
                    best_step=best_step,
                    best_validation_loss=best_validation_loss,
                    evals_without_improvement=evals_without_improvement,
                )

                entry = {
                    "step": step,
                    "lr": current_lr,
                    "train_loss": current_train_loss,
                    "train_accuracy": current_train_acc,
                    "validation_loss": current_val_loss,
                    "validation_accuracy": current_val_acc,
                    "window_seconds": round(window_duration, 2),
                    "saved_best": saved_best,
                }
                append_history_entry(cfg.history_path, entry)

                epochs_equiv = step / max(train_batch_count, 1)
                print(
                    f"QAT Step {step:>6,}/{cfg.train.max_steps:,} ({epochs_equiv:4.2f} ép) | "
                    f"lr={current_lr:.6f} | "
                    f"train_loss={current_train_loss:.4f} | "
                    f"train_acc={current_train_acc:.4f} | "
                    f"val_loss={current_val_loss:.4f} | "
                    f"val_acc={current_val_acc:.4f} | "
                    f"tempo={window_duration:.1f}s ({steps_per_sec:.1f} step/s, ETA {format_duration(eta_seconds)}) | "
                    f"best={'SIM' if saved_best else 'nao'}"
                )

                train_metrics.reset()
                window_started_at = time.perf_counter()
                window_steps_done = 0

                if evals_without_improvement >= cfg.train.early_stopping_patience:
                    print(
                        f"Early stopping QAT no step {step:,}: "
                        f"{cfg.train.early_stopping_patience} avaliações sem melhora "
                        f"(melhor step: {best_step:,})."
                    )
                    break
    finally:
        if tb_writer is not None:
            tb_writer.close()

    total_seconds = time.perf_counter() - session_started_at
    history = load_history(cfg.history_path)
    return {
        "steps_ran": steps_ran,
        "best_step": best_step,
        "best_validation_loss": best_validation_loss,
        "session_seconds": round(total_seconds, 2),
        "history": history,
    }


def evaluate_qat_and_save_results(
    cfg: ExperimentConfig,
    qat_cfg: QATConfig,
    base_weights_path: Path,
    train_loader: DataLoader,
    test_loader: DataLoader,
    test_batch_count: int,
    train_batch_count: int,
    data_summary: dict[str, int],
    steps_ran: int,
    device: torch.device,
) -> tuple[Transformer, Transformer, dict[str, Any]]:
    if not cfg.best_weights_path.is_file():
        raise FileNotFoundError(f"Pesos QAT não encontrados: {cfg.best_weights_path}")

    clean_model, payload = load_model_from_best_weights(cfg.best_weights_path, device=device)
    best_step = int(payload["step"])
    best_validation_loss = float(payload["best_validation_loss"])

    clean_test_loss, clean_test_acc, _ = evaluate_loader(
        clean_model,
        test_loader,
        device=device,
        use_bf16=False,
        padding_id=cfg.model.padding_id,
        desc="Teste [FP32 pós-QAT]",
        total_batches=test_batch_count,
    )

    qat_eval_model, _ = load_model_from_best_weights(cfg.best_weights_path, device=device)
    apply_qat_wrappers(qat_eval_model, qat_cfg)
    calibrate_qat_observers(
        qat_eval_model,
        train_loader,
        device=device,
        num_batches=qat_cfg.calibration_batches,
    )
    qat_test_loss, qat_test_acc, _ = evaluate_loader(
        qat_eval_model,
        test_loader,
        device=device,
        use_bf16=False,
        padding_id=cfg.model.padding_id,
        desc=f"Teste [FakeQuant {qat_cfg.mode_tag}]",
        total_batches=test_batch_count,
    )

    results = {
        "experiment": cfg.experiment_name,
        "base_weights_file": str(base_weights_path),
        "best_qat_weights_file": str(cfg.best_weights_path),
        "framework": f"pytorch {torch.__version__}",
        "params": clean_model.count_parameters(),
        "qat_config": asdict(qat_cfg),
        "config": cfg.to_results_config(),
        "training": {
            "steps_per_epoch_equiv": train_batch_count,
            "steps_ran": int(steps_ran),
            "best_step": best_step,
        },
        "splits": data_summary,
        "best_qat_validation_loss": round(best_validation_loss, 4),
        "test_fp32_post_qat": {
            "loss": round(clean_test_loss, 4),
            "perplexity": round(math.exp(clean_test_loss), 4),
            "accuracy": round(clean_test_acc, 4),
        },
        f"test_fakequant_{qat_cfg.mode_tag}": {
            "loss": round(qat_test_loss, 4),
            "perplexity": round(math.exp(qat_test_loss), 4),
            "accuracy": round(qat_test_acc, 4),
        },
    }

    cfg.results_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.results_path.write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(results, ensure_ascii=False, indent=2))
    print(f"Resultados QAT salvos em: {cfg.results_path}")
    return clean_model, qat_eval_model, results
