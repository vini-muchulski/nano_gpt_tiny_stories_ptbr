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
    cosine_warmup_lr,
    evaluate_loader,
    format_duration,
    load_history,
    load_model_from_best_weights,
)
from model import (
    MultiHeadAttention,
    RMSNorm,
    RotaryEmbedding,
    SwiGLU,
    TiedEmbeddingOutput,
    Transformer,
    masked_loss_stats,
)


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
    def __init__(
        self,
        bits: int = 8,
        ema_decay: float = 0.99,
        device: torch.device | None = None,
    ):
        super().__init__()
        self.bits = bits
        self.ema_decay = ema_decay
        self._has_init = False
        self.register_buffer("running_max", torch.zeros((), dtype=torch.float32, device=device))
        self.register_buffer("initialized", torch.zeros((), dtype=torch.bool, device=device))

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
        self._has_init = bool(self.initialized.item())

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if self.training or not self._has_init:
            batch_max = inputs.detach().float().abs().amax().clamp_min(1e-8)
            if not self._has_init:
                self.running_max.copy_(batch_max)
                self.initialized.fill_(True)
                self._has_init = True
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
        self.act_quant = PoTActivationFakeQuant(
            bits=activation_bits,
            ema_decay=ema_decay,
            device=linear.weight.device,
        )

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
        self.act_quant = PoTActivationFakeQuant(
            bits=activation_bits,
            ema_decay=ema_decay,
            device=tied_output.weight.device,
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x_q = self.act_quant(inputs)
        w_max = self.weight.detach().float().abs().amax()
        w_q = pot_fake_quant(self.weight, w_max, self.weight_bits).to(dtype=x_q.dtype)
        return F.linear(x_q, w_q, None)


class QATSwiGLU(nn.Module):
    def __init__(self, ffn: SwiGLU, qat_cfg: QATConfig):
        super().__init__()
        device = ffn.gate_proj.weight.device
        self.gate_proj = QATLinear(
            ffn.gate_proj,
            weight_bits=qat_cfg.weight_bits,
            activation_bits=qat_cfg.activation_bits,
            ema_decay=qat_cfg.ema_decay,
        )
        self.up_proj = QATLinear(
            ffn.up_proj,
            weight_bits=qat_cfg.weight_bits,
            activation_bits=qat_cfg.activation_bits,
            ema_decay=qat_cfg.ema_decay,
        )
        self.down_proj = QATLinear(
            ffn.down_proj,
            weight_bits=qat_cfg.weight_bits,
            activation_bits=qat_cfg.activation_bits,
            ema_decay=qat_cfg.ema_decay,
        )
        self.gate_quant = PoTActivationFakeQuant(
            bits=qat_cfg.activation_bits,
            ema_decay=qat_cfg.ema_decay,
            device=device,
        )
        self.up_quant = PoTActivationFakeQuant(
            bits=qat_cfg.activation_bits,
            ema_decay=qat_cfg.ema_decay,
            device=device,
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        gate = self.gate_quant(F.silu(self.gate_proj(inputs)))
        up = self.up_quant(self.up_proj(inputs))
        return self.down_proj(gate * up)


class QATMultiHeadAttention(nn.Module):
    def __init__(self, attn: MultiHeadAttention, qat_cfg: QATConfig):
        super().__init__()
        device = attn.query_projection.weight.device
        self.d_model = attn.d_model
        self.num_heads = attn.num_heads
        self.num_kv_heads = attn.num_kv_heads
        self.num_kv_groups = attn.num_kv_groups
        self.head_depth = attn.head_depth
        self.kv_dim = attn.kv_dim
        self.use_qk_norm = attn.use_qk_norm
        self.query_projection = QATLinear(
            attn.query_projection,
            weight_bits=qat_cfg.weight_bits,
            activation_bits=qat_cfg.activation_bits,
            ema_decay=qat_cfg.ema_decay,
        )
        self.key_projection = QATLinear(
            attn.key_projection,
            weight_bits=qat_cfg.weight_bits,
            activation_bits=qat_cfg.activation_bits,
            ema_decay=qat_cfg.ema_decay,
        )
        self.value_projection = QATLinear(
            attn.value_projection,
            weight_bits=qat_cfg.weight_bits,
            activation_bits=qat_cfg.activation_bits,
            ema_decay=qat_cfg.ema_decay,
        )
        self.output_projection = QATLinear(
            attn.output_projection,
            weight_bits=qat_cfg.weight_bits,
            activation_bits=qat_cfg.activation_bits,
            ema_decay=qat_cfg.ema_decay,
        )
        self.q_norm = attn.q_norm
        self.k_norm = attn.k_norm
        self.q_quant = PoTActivationFakeQuant(
            bits=qat_cfg.activation_bits,
            ema_decay=qat_cfg.ema_decay,
            device=device,
        )
        self.k_quant = PoTActivationFakeQuant(
            bits=qat_cfg.activation_bits,
            ema_decay=qat_cfg.ema_decay,
            device=device,
        )
        self.v_quant = PoTActivationFakeQuant(
            bits=qat_cfg.activation_bits,
            ema_decay=qat_cfg.ema_decay,
            device=device,
        )

    def _split_heads(self, inputs: torch.Tensor, heads: int) -> torch.Tensor:
        batch_size, seq_len, _ = inputs.shape
        return inputs.view(batch_size, seq_len, heads, self.head_depth).transpose(1, 2)

    def _expand_kv(self, kv: torch.Tensor) -> torch.Tensor:
        if self.num_kv_groups == 1:
            return kv
        batch_size, kv_heads, seq_len, head_depth = kv.shape
        return (
            kv.unsqueeze(2)
            .expand(batch_size, kv_heads, self.num_kv_groups, seq_len, head_depth)
            .reshape(batch_size, self.num_heads, seq_len, head_depth)
        )

    def project_kv(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        k = self._split_heads(self.key_projection(keys), self.num_kv_heads)
        v = self._split_heads(self.value_projection(values), self.num_kv_heads)
        if self.k_norm is not None:
            k = self.k_norm(k)
        return self.k_quant(k), self.v_quant(v)

    def forward(
        self,
        queries: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        is_causal: bool = False,
        rotary: RotaryEmbedding | None = None,
    ) -> torch.Tensor:
        batch_size, query_len, _ = queries.shape
        q = self._split_heads(self.query_projection(queries), self.num_heads)
        k = self._split_heads(self.key_projection(keys), self.num_kv_heads)
        v = self._split_heads(self.value_projection(values), self.num_kv_heads)
        if self.q_norm is not None and self.k_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)
        if rotary is not None:
            q = rotary(q, start_pos=0)
            k = rotary(k, start_pos=0)
        q = self.q_quant(q)
        k = self.k_quant(k)
        v = self.v_quant(v)
        k_exp = self._expand_kv(k)
        v_exp = self._expand_kv(v)
        sdpa_mask = None if attention_mask is None else attention_mask.to(dtype=q.dtype)
        attn = F.scaled_dot_product_attention(
            q,
            k_exp,
            v_exp,
            attn_mask=sdpa_mask,
            is_causal=is_causal,
        )
        attn = attn.transpose(1, 2).contiguous().view(batch_size, query_len, self.d_model)
        return self.output_projection(attn)

    def forward_step(
        self,
        queries: torch.Tensor,
        keys: torch.Tensor | None = None,
        values: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        rotary: RotaryEmbedding | None = None,
        start_pos: int = 0,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        precomputed_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        batch_size, query_len, _ = queries.shape
        q = self._split_heads(self.query_projection(queries), self.num_heads)
        if self.q_norm is not None:
            q = self.q_norm(q)
        if rotary is not None:
            q = rotary(q, start_pos=start_pos)
        q = self.q_quant(q)

        if precomputed_kv is not None:
            k, v = precomputed_kv
            use_causal = False
        else:
            src_k = queries if keys is None else keys
            src_v = queries if values is None else values
            k = self._split_heads(self.key_projection(src_k), self.num_kv_heads)
            v = self._split_heads(self.value_projection(src_v), self.num_kv_heads)
            if self.k_norm is not None:
                k = self.k_norm(k)
            if rotary is not None:
                k = rotary(k, start_pos=start_pos)
            k = self.k_quant(k)
            v = self.v_quant(v)
            if past_kv is not None:
                k = torch.cat((past_kv[0], k), dim=2)
                v = torch.cat((past_kv[1], v), dim=2)
                use_causal = False
            else:
                use_causal = query_len > 1

        k_exp = self._expand_kv(k)
        v_exp = self._expand_kv(v)
        sdpa_mask = None if attention_mask is None else attention_mask.to(dtype=q.dtype)
        attn = F.scaled_dot_product_attention(
            q,
            k_exp,
            v_exp,
            attn_mask=sdpa_mask,
            is_causal=use_causal,
        )
        attn = attn.transpose(1, 2).contiguous().view(batch_size, query_len, self.d_model)
        return self.output_projection(attn), (k, v)


def _replace_qat_modules(module: nn.Module, qat_cfg: QATConfig, counts: dict[str, int]) -> None:
    for name, child in list(module.named_children()):
        if isinstance(child, MultiHeadAttention):
            setattr(module, name, QATMultiHeadAttention(child, qat_cfg))
            counts["attention_wrapped"] += 1
        elif isinstance(child, SwiGLU):
            setattr(module, name, QATSwiGLU(child, qat_cfg))
            counts["swiglu_wrapped"] += 1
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
            counts["head_wrapped"] += 1
        elif isinstance(child, nn.Linear):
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
            counts["linear_wrapped"] += 1
        else:
            _replace_qat_modules(child, qat_cfg, counts)


def apply_qat_wrappers(model: Transformer, qat_cfg: QATConfig) -> dict[str, int]:
    counts = {
        "attention_wrapped": 0,
        "swiglu_wrapped": 0,
        "head_wrapped": 0,
        "linear_wrapped": 0,
        "embedding_wrapped": 0,
    }
    if qat_cfg.quantize_embedding:
        if model.shared_embedding is not None:
            qat_emb = QATEmbedding(model.shared_embedding, weight_bits=qat_cfg.weight_bits)
            model.shared_embedding = qat_emb
            model.encoder.embedding = qat_emb
            model.decoder.embedding = qat_emb
            counts["embedding_wrapped"] = 1
        else:
            model.encoder.embedding = QATEmbedding(
                model.encoder.embedding,
                weight_bits=qat_cfg.weight_bits,
            )
            model.decoder.embedding = QATEmbedding(
                model.decoder.embedding,
                weight_bits=qat_cfg.weight_bits,
            )
            counts["embedding_wrapped"] = 2

    _replace_qat_modules(model, qat_cfg, counts)
    counts["observers"] = sum(
        1 for m in model.modules() if isinstance(m, PoTActivationFakeQuant)
    )
    counts["total_parameters"] = model.count_parameters()
    return counts


def _observer_state_keys(model: nn.Module) -> set[str]:
    keys: set[str] = set()
    for module_name, module in model.named_modules():
        if isinstance(module, PoTActivationFakeQuant):
            prefix = f"{module_name}." if module_name else ""
            for buf_name, _ in module.named_buffers(recurse=False):
                keys.add(f"{prefix}{buf_name}")
    return keys


def extract_clean_state_dict(model: Transformer) -> dict[str, torch.Tensor]:
    observer_keys = _observer_state_keys(model)
    return {
        key: value.detach().cpu().float()
        for key, value in model.state_dict().items()
        if key not in observer_keys
    }


def extract_observer_state_dict(model: Transformer) -> dict[str, torch.Tensor]:
    observer_keys = _observer_state_keys(model)
    return {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
        if key in observer_keys
    }


def create_qat_optimizer_and_scheduler(
    model: nn.Module,
    cfg: ExperimentConfig,
) -> tuple[torch.optim.AdamW, torch.optim.lr_scheduler.LambdaLR]:
    no_decay_ids = {
        id(param)
        for module in model.modules()
        if isinstance(module, (nn.Embedding, QATEmbedding, RMSNorm, nn.LayerNorm))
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

    param_groups: list[dict[str, Any]] = []
    if decay_params:
        param_groups.append({"params": decay_params, "weight_decay": cfg.train.weight_decay})
    if no_decay_params:
        param_groups.append({"params": no_decay_params, "weight_decay": 0.0})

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
    payload = {
        "step": int(step),
        "best_validation_loss": float(best_validation_loss),
        "model_config": asdict(model.config),
        "qat_config": asdict(qat_cfg),
        "model_state_dict": extract_clean_state_dict(model),
        "qat_observer_state": extract_observer_state_dict(model),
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
    optimizer, scheduler = create_qat_optimizer_and_scheduler(model, cfg)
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
    observer_state = payload.get("qat_observer_state")
    if observer_state:
        missing, unexpected = qat_eval_model.load_state_dict(observer_state, strict=False)
        if unexpected:
            raise RuntimeError(f"Chaves inesperadas em qat_observer_state: {unexpected}")
        observer_source = "checkpoint_best_step"
    else:
        calibrate_qat_observers(
            qat_eval_model,
            train_loader,
            device=device,
            num_batches=qat_cfg.calibration_batches,
        )
        observer_source = f"recalibrated_{qat_cfg.calibration_batches}_batches"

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
        "observer_source": observer_source,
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
