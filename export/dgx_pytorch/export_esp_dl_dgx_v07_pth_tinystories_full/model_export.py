from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


ESP_DL_SUPPORTED_OPS: frozenset[str] = frozenset(
    {
        "Add",
        "And",
        "Attention",
        "AveragePool",
        "Clip",
        "Concat",
        "Constant",
        "Conv",
        "ConvTranspose",
        "DepthToSpace",
        "Div",
        "Elu",
        "Equal",
        "Exp",
        "Flatten",
        "Gather",
        "Gemm",
        "GlobalAveragePool",
        "Greater",
        "GreaterOrEqual",
        "GRU",
        "HardSigmoid",
        "HardSwish",
        "InverseSigmoid",
        "LayerNormalization",
        "LeakyRelu",
        "Less",
        "LessOrEqual",
        "Log",
        "LogSoftmax",
        "LpNormalization",
        "LSTM",
        "MatMul",
        "Max",
        "MaxPool",
        "Min",
        "Mod",
        "Mul",
        "Neg",
        "Or",
        "Pad",
        "Pow",
        "PRelu",
        "ReduceL1",
        "ReduceL2",
        "ReduceLogSum",
        "ReduceLogSumExp",
        "ReduceMax",
        "ReduceMean",
        "ReduceMin",
        "ReduceProd",
        "ReduceSum",
        "ReduceSumSquare",
        "Relu",
        "Reshape",
        "Resize",
        "ReverseSequence",
        "RMSNormalization",
        "RotaryEmbedding",
        "ScatterND",
        "Sigmoid",
        "Slice",
        "Softmax",
        "SpaceToDepth",
        "Split",
        "Sqrt",
        "Squeeze",
        "Sub",
        "Swish",
        "Tanh",
        "TopK",
        "Transpose",
        "Unsqueeze",
        "Xor",
    }
)


@dataclass
class ExportModelConfig:
    vocab_size: int = 8192
    d_model: int = 128
    num_encoder_layers: int = 4
    num_decoder_layers: int = 2
    ffn_units: int = 256
    num_heads: int = 4
    dropout_rate: float = 0.05
    norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    use_qk_norm: bool = True
    padding_id: int = 0
    tie_weights: bool = True
    max_source_length: int = 512
    max_target_length: int = 512


def build_rotary_tables(
    seq_len: int,
    head_dim: int,
    theta: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    if head_dim % 2 != 0:
        raise ValueError("head_dim deve ser par para RoPE")
    inv_freq = 1.0 / torch.pow(
        theta,
        torch.arange(0, head_dim, 2, dtype=torch.float32) / float(head_dim),
    )
    positions = torch.arange(seq_len, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)
    cos = torch.cos(freqs).unsqueeze(0).unsqueeze(0)
    sin = torch.sin(freqs).unsqueeze(0).unsqueeze(0)
    return cos, sin


def apply_rotary_tables(
    inputs: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    half_dim: int,
) -> torch.Tensor:
    x1, x2 = torch.split(inputs, half_dim, dim=-1)
    out1 = x1 * cos - x2 * sin
    out2 = x2 * cos + x1 * sin
    return torch.cat((out1, out2), dim=-1)


def build_causal_bias(seq_len: int, mask_value: float) -> torch.Tensor:
    upper = torch.triu(torch.ones((seq_len, seq_len), dtype=torch.float32), diagonal=1)
    return (upper * float(mask_value)).unsqueeze(0).unsqueeze(0)


def build_rms_norm(dim: int, eps: float = 1e-6) -> nn.RMSNorm:
    return nn.RMSNorm(dim, eps=eps)


class ExportSwiGLU(nn.Module):
    def __init__(self, d_model: int, ffn_units: int):
        super().__init__()
        self.d_model = d_model
        self.gate_proj = nn.Linear(d_model, ffn_units, bias=False)
        self.up_proj = nn.Linear(d_model, ffn_units, bias=False)
        self.down_proj = nn.Linear(ffn_units, d_model, bias=False)

    def forward(self, inputs: torch.Tensor, seq_len: int) -> torch.Tensor:
        flat = inputs.reshape(seq_len, self.d_model)
        gate = self.gate_proj(flat)
        act = gate * torch.sigmoid(gate)
        hidden = act * self.up_proj(flat)
        return self.down_proj(hidden).reshape(1, seq_len, self.d_model)


class ExportMultiHeadAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        norm_eps: float = 1e-6,
        use_qk_norm: bool = True,
    ):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model deve ser divisível por num_heads")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_depth = d_model // num_heads
        self.half_head_depth = self.head_depth // 2
        self.inv_sqrt_head_depth = 1.0 / math.sqrt(float(self.head_depth))
        self.use_qk_norm = use_qk_norm
        self.query_projection = nn.Linear(d_model, d_model, bias=False)
        self.key_projection = nn.Linear(d_model, d_model, bias=False)
        self.value_projection = nn.Linear(d_model, d_model, bias=False)
        self.output_projection = nn.Linear(d_model, d_model, bias=False)
        if use_qk_norm:
            self.q_norm: nn.RMSNorm | None = build_rms_norm(self.head_depth, eps=norm_eps)
            self.k_norm: nn.RMSNorm | None = build_rms_norm(self.head_depth, eps=norm_eps)
        else:
            self.q_norm = None
            self.k_norm = None

    def _project_and_split(
        self,
        linear: nn.Linear,
        inputs: torch.Tensor,
        seq_len: int,
    ) -> torch.Tensor:
        proj = linear(inputs.reshape(seq_len, self.d_model))
        return proj.reshape(1, seq_len, self.num_heads, self.head_depth).transpose(1, 2)

    def forward(
        self,
        queries: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        attention_bias: torch.Tensor | None,
        q_len: int,
        k_len: int,
        rope_cos: torch.Tensor | None = None,
        rope_sin: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q = self._project_and_split(self.query_projection, queries, q_len)
        k = self._project_and_split(self.key_projection, keys, k_len)
        v = self._project_and_split(self.value_projection, values, k_len)
        if self.q_norm is not None and self.k_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)
        if rope_cos is not None and rope_sin is not None:
            q = apply_rotary_tables(q, rope_cos, rope_sin, self.half_head_depth)
            k = apply_rotary_tables(k, rope_cos, rope_sin, self.half_head_depth)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.inv_sqrt_head_depth
        if attention_bias is not None:
            scores = scores + attention_bias
        weights = F.softmax(scores, dim=-1)
        context = torch.matmul(weights, v)
        merged = context.transpose(1, 2).reshape(q_len, self.d_model)
        return self.output_projection(merged).reshape(1, q_len, self.d_model)


class ExportEncoderLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        ffn_units: int,
        num_heads: int,
        norm_eps: float = 1e-6,
        use_qk_norm: bool = True,
    ):
        super().__init__()
        self.attention_norm = build_rms_norm(d_model, eps=norm_eps)
        self.self_attention = ExportMultiHeadAttention(
            d_model,
            num_heads,
            norm_eps=norm_eps,
            use_qk_norm=use_qk_norm,
        )
        self.ffn_norm = build_rms_norm(d_model, eps=norm_eps)
        self.feed_forward = ExportSwiGLU(d_model, ffn_units)

    def forward(
        self,
        inputs: torch.Tensor,
        attention_bias: torch.Tensor,
        seq_len: int,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
    ) -> torch.Tensor:
        norm_inputs = self.attention_norm(inputs)
        attn = self.self_attention(
            norm_inputs,
            norm_inputs,
            norm_inputs,
            attention_bias,
            seq_len,
            seq_len,
            rope_cos=rope_cos,
            rope_sin=rope_sin,
        )
        hidden = inputs + attn
        return hidden + self.feed_forward(self.ffn_norm(hidden), seq_len)


class ExportDecoderLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        ffn_units: int,
        num_heads: int,
        norm_eps: float = 1e-6,
        use_qk_norm: bool = True,
    ):
        super().__init__()
        self.self_attention_norm = build_rms_norm(d_model, eps=norm_eps)
        self.self_attention = ExportMultiHeadAttention(
            d_model,
            num_heads,
            norm_eps=norm_eps,
            use_qk_norm=use_qk_norm,
        )
        self.cross_attention_norm = build_rms_norm(d_model, eps=norm_eps)
        self.cross_attention = ExportMultiHeadAttention(
            d_model,
            num_heads,
            norm_eps=norm_eps,
            use_qk_norm=use_qk_norm,
        )
        self.ffn_norm = build_rms_norm(d_model, eps=norm_eps)
        self.feed_forward = ExportSwiGLU(d_model, ffn_units)

    def forward(
        self,
        inputs: torch.Tensor,
        encoder_outputs: torch.Tensor,
        self_attention_bias: torch.Tensor,
        cross_attention_bias: torch.Tensor,
        tgt_len: int,
        src_len: int,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
    ) -> torch.Tensor:
        norm_inputs = self.self_attention_norm(inputs)
        self_attn = self.self_attention(
            norm_inputs,
            norm_inputs,
            norm_inputs,
            self_attention_bias,
            tgt_len,
            tgt_len,
            rope_cos=rope_cos,
            rope_sin=rope_sin,
        )
        hidden = inputs + self_attn
        norm_hidden = self.cross_attention_norm(hidden)
        cross_attn = self.cross_attention(
            norm_hidden,
            encoder_outputs,
            encoder_outputs,
            cross_attention_bias,
            tgt_len,
            src_len,
        )
        hidden = hidden + cross_attn
        return hidden + self.feed_forward(self.ffn_norm(hidden), tgt_len)


class ExportEncoderBlock(nn.Module):
    def __init__(self, config: ExportModelConfig, embedding: nn.Embedding | None = None):
        super().__init__()
        self.d_model = config.d_model
        self.embedding = (
            embedding if embedding is not None else nn.Embedding(config.vocab_size, config.d_model)
        )
        self.encoder_layers = nn.ModuleList(
            [
                ExportEncoderLayer(
                    config.d_model,
                    config.ffn_units,
                    config.num_heads,
                    norm_eps=config.norm_eps,
                    use_qk_norm=config.use_qk_norm,
                )
                for _ in range(config.num_encoder_layers)
            ]
        )
        self.final_norm = build_rms_norm(config.d_model, eps=config.norm_eps)


class ExportDecoderBlock(nn.Module):
    def __init__(self, config: ExportModelConfig, embedding: nn.Embedding | None = None):
        super().__init__()
        self.d_model = config.d_model
        self.embedding = (
            embedding if embedding is not None else nn.Embedding(config.vocab_size, config.d_model)
        )
        self.decoder_layers = nn.ModuleList(
            [
                ExportDecoderLayer(
                    config.d_model,
                    config.ffn_units,
                    config.num_heads,
                    norm_eps=config.norm_eps,
                    use_qk_norm=config.use_qk_norm,
                )
                for _ in range(config.num_decoder_layers)
            ]
        )
        self.final_norm = build_rms_norm(config.d_model, eps=config.norm_eps)


class ExportTiedOutput(nn.Module):
    def __init__(self, embedding: nn.Embedding):
        super().__init__()
        self.weight = embedding.weight


class TransformerStateContainer(nn.Module):
    def __init__(self, config: ExportModelConfig):
        super().__init__()
        self.config = config
        shared_embedding: nn.Embedding | None = None
        if config.tie_weights:
            shared_embedding = nn.Embedding(config.vocab_size, config.d_model)
            self.shared_embedding = shared_embedding
        else:
            self.shared_embedding = None

        self.encoder = ExportEncoderBlock(config, embedding=shared_embedding)
        self.decoder = ExportDecoderBlock(config, embedding=shared_embedding)
        self.output_projection: nn.Module = (
            ExportTiedOutput(shared_embedding)
            if shared_embedding is not None
            else nn.Linear(config.d_model, config.vocab_size, bias=False)
        )
        self._init_pilot_weights()

    def _init_pilot_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.uniform_(module.weight, -0.05, 0.05)
            elif isinstance(module, nn.RMSNorm):
                nn.init.ones_(module.weight)


class EncoderExportModule(nn.Module):
    def __init__(self, container: TransformerStateContainer, seq_len: int):
        super().__init__()
        cfg = container.config
        self.seq_len = seq_len
        self.d_model = cfg.d_model
        self.embed_scale = math.sqrt(float(cfg.d_model))
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.embedding.weight.data.copy_(container.encoder.embedding.weight.detach())
        cos, sin = build_rotary_tables(seq_len, cfg.d_model // cfg.num_heads, cfg.rope_theta)
        self.register_buffer("rope_cos", cos)
        self.register_buffer("rope_sin", sin)
        self.encoder_layers = container.encoder.encoder_layers
        self.final_norm = container.encoder.final_norm

    def forward(
        self,
        source_ids: torch.Tensor,
        encoder_attn_bias: torch.Tensor,
    ) -> torch.Tensor:
        x = self.embedding(source_ids) * self.embed_scale
        for layer in self.encoder_layers:
            x = layer(x, encoder_attn_bias, self.seq_len, self.rope_cos, self.rope_sin)
        return self.final_norm(x)


class DecoderStepExportModule(nn.Module):
    def __init__(
        self,
        container: TransformerStateContainer,
        src_len: int,
        tgt_len: int,
        mask_value: float = -20.0,
    ):
        super().__init__()
        cfg = container.config
        self.src_len = src_len
        self.tgt_len = tgt_len
        self.d_model = cfg.d_model
        self.embed_scale = math.sqrt(float(cfg.d_model))
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.embedding.weight.data.copy_(container.decoder.embedding.weight.detach())
        cos, sin = build_rotary_tables(tgt_len, cfg.d_model // cfg.num_heads, cfg.rope_theta)
        self.register_buffer("rope_cos", cos)
        self.register_buffer("rope_sin", sin)
        self.register_buffer("causal_bias", build_causal_bias(tgt_len, mask_value))
        self.decoder_layers = container.decoder.decoder_layers
        self.final_norm = container.decoder.final_norm

        self.output_projection = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.output_projection.weight.data.copy_(container.output_projection.weight.detach())

    def forward(
        self,
        decoder_ids: torch.Tensor,
        cross_attn_bias: torch.Tensor,
        encoder_outputs: torch.Tensor,
        step_idx: torch.Tensor,
    ) -> torch.Tensor:
        x = self.embedding(decoder_ids) * self.embed_scale
        for layer in self.decoder_layers:
            x = layer(
                x,
                encoder_outputs,
                self.causal_bias,
                cross_attn_bias,
                self.tgt_len,
                self.src_len,
                self.rope_cos,
                self.rope_sin,
            )
        x = self.final_norm(x)
        step_hidden = torch.index_select(x, dim=1, index=step_idx).reshape(1, self.d_model)
        return self.output_projection(step_hidden)


def load_export_modules(
    weights_path: Path | None,
    src_len: int,
    tgt_len: int,
    mask_value: float = -20.0,
    pilot_config: ExportModelConfig | None = None,
    pilot_seed: int = 42,
) -> tuple[EncoderExportModule, DecoderStepExportModule, ExportModelConfig, dict[str, Any]]:
    meta: dict[str, Any] = {}
    if weights_path is None:
        torch.manual_seed(pilot_seed)
        cfg = pilot_config if pilot_config is not None else ExportModelConfig()
        container = TransformerStateContainer(cfg)
        meta = {"mode": "pilot_random_weights", "step": 0, "best_validation_loss": None}
    else:
        payload = torch.load(weights_path, map_location="cpu", weights_only=False)
        raw_cfg = payload["model_config"]
        cfg = ExportModelConfig(**raw_cfg)
        container = TransformerStateContainer(cfg)
        container.load_state_dict(payload["model_state_dict"], strict=True)
        meta = {
            "mode": "checkpoint",
            "weights_path": str(weights_path),
            "step": int(payload.get("step", 0)),
            "best_validation_loss": payload.get("best_validation_loss"),
            "qat_config": payload.get("qat_config"),
        }

    container.eval()
    encoder_mod = EncoderExportModule(container, seq_len=src_len).cpu().float().eval()
    decoder_mod = DecoderStepExportModule(
        container,
        src_len=src_len,
        tgt_len=tgt_len,
        mask_value=mask_value,
    ).cpu().float().eval()
    meta["model_config"] = asdict(cfg)
    return encoder_mod, decoder_mod, cfg, meta
