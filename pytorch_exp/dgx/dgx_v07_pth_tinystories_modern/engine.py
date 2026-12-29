from __future__ import annotations

from dataclasses import asdict
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from config import ExperimentConfig, ModelConfig
from model import RMSNorm, Transformer, masked_loss_stats


def set_global_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device_and_amp(cfg: ExperimentConfig) -> tuple[torch.device, bool]:
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
        use_bf16 = cfg.train.mixed_precision == "bfloat16" and torch.cuda.is_bf16_supported()
        return torch.device("cuda"), use_bf16
    return torch.device("cpu"), False


def cosine_warmup_lr(
    step: int,
    warmup_steps: int,
    max_steps: int,
    peak_lr: float,
    min_lr: float,
) -> float:
    s = step + 1
    if warmup_steps > 0 and s <= warmup_steps:
        return peak_lr * (float(s) / float(warmup_steps))
    if s >= max_steps:
        return min_lr
    decay_steps = max(max_steps - warmup_steps, 1)
    progress = float(s - warmup_steps) / float(decay_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (peak_lr - min_lr) * cosine


def build_optimizer_param_groups(
    model: nn.Module,
    weight_decay: float,
) -> list[dict[str, Any]]:
    no_decay_ids = {
        id(param)
        for module in model.modules()
        if isinstance(module, (nn.Embedding, RMSNorm, nn.LayerNorm))
        for param in module.parameters(recurse=False)
    }
    decay_params: list[nn.Parameter] = []
    no_decay_params: list[nn.Parameter] = []
    for param in model.parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or id(param) in no_decay_ids:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    groups: list[dict[str, Any]] = []
    if decay_params:
        groups.append({"params": decay_params, "weight_decay": weight_decay})
    if no_decay_params:
        groups.append({"params": no_decay_params, "weight_decay": 0.0})
    return groups


def create_optimizer_and_scheduler(
    model: nn.Module,
    cfg: ExperimentConfig,
) -> tuple[torch.optim.AdamW, torch.optim.lr_scheduler.LambdaLR]:
    param_groups = build_optimizer_param_groups(model, cfg.train.weight_decay)
    first_param = next(model.parameters(), None)
    use_fused = first_param is not None and first_param.device.type == "cuda"
    optimizer = torch.optim.AdamW(
        param_groups,
        lr=1.0,
        betas=(cfg.train.adam_beta1, cfg.train.adam_beta2),
        eps=cfg.train.adam_eps,
        fused=use_fused,
    )
    warmup_steps = cfg.train.warmup_steps
    max_steps = cfg.train.max_steps
    peak_lr = cfg.train.peak_lr
    min_lr = cfg.train.min_lr
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: cosine_warmup_lr(
            step,
            warmup_steps=warmup_steps,
            max_steps=max_steps,
            peak_lr=peak_lr,
            min_lr=min_lr,
        ),
    )
    return optimizer, scheduler


def unwrap_model(model: nn.Module) -> Transformer:
    raw = getattr(model, "_orig_mod", model)
    return raw


class CompiledTrainStep(nn.Module):
    def __init__(self, model: Transformer, padding_id: int, label_smoothing: float):
        super().__init__()
        self.model = model
        self.padding_id = padding_id
        self.label_smoothing = label_smoothing

    def forward(
        self,
        source_inputs: torch.Tensor,
        decoder_inputs: torch.Tensor,
        expected_outputs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.model(source_inputs, decoder_inputs)
        return masked_loss_stats(
            expected_outputs,
            logits,
            padding_id=self.padding_id,
            label_smoothing=self.label_smoothing,
        )


class RunningTokenMetrics:
    def __init__(self, device: torch.device):
        self.device = device
        self.loss_sum = torch.zeros((), dtype=torch.float64, device=device)
        self.correct_sum = torch.zeros((), dtype=torch.int64, device=device)
        self.token_sum = torch.zeros((), dtype=torch.int64, device=device)

    def reset(self) -> None:
        self.loss_sum.zero_()
        self.correct_sum.zero_()
        self.token_sum.zero_()

    def update(
        self,
        loss_sum: torch.Tensor,
        correct: torch.Tensor,
        token_count: torch.Tensor,
    ) -> None:
        self.loss_sum += loss_sum.to(torch.float64)
        self.correct_sum += correct.to(torch.int64)
        self.token_sum += token_count.to(torch.int64)

    def compute(self) -> tuple[float, float, int]:
        tokens = int(self.token_sum.item())
        if tokens == 0:
            return 0.0, 0.0, 0
        mean_loss = float(self.loss_sum.item()) / float(tokens)
        accuracy = float(self.correct_sum.item()) / float(tokens)
        return mean_loss, accuracy, tokens


def format_duration(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}h{minutes:02d}m{secs:02d}s"
    if minutes > 0:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


def append_history_entry(history_path: Path, entry: dict[str, Any]) -> None:
    history_path.parent.mkdir(parents=True, exist_ok=True)
    with history_path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(entry, ensure_ascii=False) + "\n")


def load_history(history_path: Path) -> dict[str, list[float]]:
    history: dict[str, list[float]] = {
        "step": [],
        "lr": [],
        "train_loss": [],
        "train_accuracy": [],
        "validation_loss": [],
        "validation_accuracy": [],
    }
    if not history_path.is_file():
        return history
    for line in history_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        record = json.loads(line)
        for key in history:
            if key in record:
                history[key].append(record[key])
    return history


def save_training_plot(
    history: dict[str, list[float]],
    best_step: int,
    plot_path: Path | None = None,
    show: bool = False,
) -> None:
    if not history.get("step"):
        return
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps_k = [s / 1000.0 for s in history["step"]]
    figure, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(steps_k, history["train_loss"], label="treino (janela)")
    axes[0].plot(steps_k, history["validation_loss"], label="validação")
    if best_step > 0:
        axes[0].axvline(
            best_step / 1000.0,
            color="gray",
            linestyle="--",
            alpha=0.6,
            label=f"melhor ({best_step:,})",
        )
    axes[0].set_title("Loss mascarada vs. Steps")
    axes[0].set_xlabel("Steps (milhares)")
    axes[0].legend()

    axes[1].plot(steps_k, history["train_accuracy"], label="treino (janela)")
    axes[1].plot(steps_k, history["validation_accuracy"], label="validação")
    if best_step > 0:
        axes[1].axvline(
            best_step / 1000.0,
            color="gray",
            linestyle="--",
            alpha=0.6,
            label=f"melhor ({best_step:,})",
        )
    axes[1].set_title("Accuracy mascarada vs. Steps")
    axes[1].set_xlabel("Steps (milhares)")
    axes[1].legend()

    plt.tight_layout()
    if plot_path is not None:
        plot_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(plot_path, dpi=150)
    if show:
        plt.show()
    else:
        plt.close(figure)


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    step: int,
    best_step: int,
    best_validation_loss: float,
    evals_without_improvement: int,
) -> None:
    raw = unwrap_model(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "step": int(step),
        "best_step": int(best_step),
        "best_validation_loss": float(best_validation_loss),
        "evals_without_improvement": int(evals_without_improvement),
        "model_config": asdict(raw.config),
        "model_state_dict": raw.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
    }
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(path)


def save_best_weights(
    path: Path,
    model: nn.Module,
    step: int,
    best_validation_loss: float,
) -> None:
    raw = unwrap_model(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "step": int(step),
        "best_validation_loss": float(best_validation_loss),
        "model_config": asdict(raw.config),
        "model_state_dict": {k: v.detach().cpu().float() for k, v in raw.state_dict().items()},
    }
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(path)


def load_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    payload = torch.load(path, map_location=device, weights_only=False)
    raw = unwrap_model(model)
    raw.load_state_dict(payload["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in payload:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    if scheduler is not None and "scheduler_state_dict" in payload:
        scheduler.load_state_dict(payload["scheduler_state_dict"])
    return payload


def load_model_from_best_weights(
    path: Path,
    device: torch.device,
) -> tuple[Transformer, dict[str, Any]]:
    payload = torch.load(path, map_location=device, weights_only=False)
    model_cfg = ModelConfig(**payload["model_config"])
    model = Transformer(model_cfg).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model, payload


@torch.inference_mode()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_bf16: bool,
    padding_id: int = 0,
    desc: str | None = None,
    total_batches: int | None = None,
) -> tuple[float, float, int]:
    was_training = model.training
    model.eval()
    metrics = RunningTokenMetrics(device)
    iterator = (
        tqdm(loader, total=total_batches, desc=desc, unit="batch")
        if desc is not None
        else loader
    )
    non_blocking = device.type == "cuda"
    try:
        for batch_idx, (source_inputs, targets) in enumerate(iterator, start=1):
            source_inputs = source_inputs.to(device, non_blocking=non_blocking).long()
            targets = targets.to(device, non_blocking=non_blocking).long()
            decoder_inputs = targets[:, :-1]
            expected_outputs = targets[:, 1:]
            with torch.amp.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=use_bf16,
            ):
                logits = model(source_inputs, decoder_inputs)
            _, loss_sum, correct, token_count = masked_loss_stats(
                expected_outputs,
                logits,
                padding_id=padding_id,
                label_smoothing=0.0,
            )
            metrics.update(loss_sum, correct, token_count)
            if desc is not None and (batch_idx % 25 == 0 or batch_idx == total_batches):
                loss_now, acc_now, _ = metrics.compute()
                iterator.set_postfix(loss=f"{loss_now:.4f}", acc=f"{acc_now:.4f}")
        return metrics.compute()
    finally:
        if was_training:
            model.train()


def _infinite_loader(loader: DataLoader):
    while True:
        for batch in loader:
            yield batch


def train_model(
    model: Transformer,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg: ExperimentConfig,
    device: torch.device,
    use_bf16: bool,
    train_batch_count: int,
) -> dict[str, Any]:
    optimizer, scheduler = create_optimizer_and_scheduler(model, cfg)
    start_step = 0
    best_step = 0
    best_validation_loss = float("inf")
    evals_without_improvement = 0

    if cfg.latest_checkpoint_path.is_file():
        ckpt = load_checkpoint(
            cfg.latest_checkpoint_path,
            model,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
        )
        start_step = int(ckpt["step"])
        best_step = int(ckpt["best_step"])
        best_validation_loss = float(ckpt["best_validation_loss"])
        evals_without_improvement = int(ckpt.get("evals_without_improvement", 0))
        print(
            f"Checkpoint restaurado: {cfg.latest_checkpoint_path} "
            f"(step={start_step:,}, best_step={best_step:,}, best_val_loss={best_validation_loss:.4f})"
        )
    else:
        print("Nenhum checkpoint encontrado; iniciando do zero.")

    padding_id = cfg.model.padding_id
    train_step_module: nn.Module = CompiledTrainStep(
        model,
        padding_id=padding_id,
        label_smoothing=cfg.train.label_smoothing,
    )
    train_step_fn: nn.Module = train_step_module
    if cfg.train.compile_model and device.type == "cuda":
        train_step_fn = torch.compile(train_step_module)

    print(
        f"Próximo step: {start_step + 1:,} / {cfg.train.max_steps:,} "
        f"(validação a cada {cfg.train.eval_every_steps:,} steps)"
    )

    train_metrics = RunningTokenMetrics(device)
    train_iter = _infinite_loader(train_loader)
    non_blocking = device.type == "cuda"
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
        desc="Treino (steps)",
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
            with torch.amp.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=use_bf16,
            ):
                loss, loss_sum, correct, token_count = train_step_fn(
                    source_inputs,
                    decoder_inputs,
                    expected_outputs,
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
                    tb_writer.add_scalar("train/loss", t_loss, step)
                    tb_writer.add_scalar("train/accuracy", t_acc, step)
                    tb_writer.add_scalar("train/lr", float(scheduler.get_last_lr()[0]), step)

            if step % cfg.train.eval_every_steps == 0 or step == cfg.train.max_steps:
                current_train_loss, current_train_acc, _ = train_metrics.compute()
                current_val_loss, current_val_acc, _ = evaluate_loader(
                    model,
                    val_loader,
                    device=device,
                    use_bf16=use_bf16,
                    padding_id=padding_id,
                )
                model.train()

                current_lr = float(scheduler.get_last_lr()[0])
                window_duration = time.perf_counter() - window_started_at
                steps_per_sec = window_steps_done / max(window_duration, 1e-6)
                eta_seconds = (cfg.train.max_steps - step) / max(steps_per_sec, 1e-6)

                if tb_writer is not None:
                    tb_writer.add_scalar("val/loss", current_val_loss, step)
                    tb_writer.add_scalar("val/accuracy", current_val_acc, step)
                    tb_writer.add_scalar("perf/steps_per_sec", steps_per_sec, step)
                    tb_writer.flush()

                saved_best = False
                if current_val_loss < best_validation_loss:
                    best_validation_loss = current_val_loss
                    best_step = step
                    evals_without_improvement = 0
                    save_best_weights(
                        cfg.best_weights_path,
                        model,
                        step=step,
                        best_validation_loss=best_validation_loss,
                    )
                    saved_best = True
                else:
                    evals_without_improvement += 1

                save_checkpoint(
                    cfg.latest_checkpoint_path,
                    model,
                    optimizer=optimizer,
                    scheduler=scheduler,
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
                    f"Step {step:>7,}/{cfg.train.max_steps:,} ({epochs_equiv:5.2f} ép) | "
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
                        f"Early stopping no step {step:,}: "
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
