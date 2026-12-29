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
    num_layers: int = 2
    ffn_units: int = 256
    num_heads: int = 4
    dropout_rate: float = 0.1
    padding_id: int = 0
    tie_weights: bool = True
    max_source_length: int = 512
    max_target_length: int = 512


def build_sinusoidal_table(seq_len: int, d_model: int) -> torch.Tensor:
    positions = torch.arange(seq_len, dtype=torch.float32).unsqueeze(1)
    dimensions = torch.arange(d_model, dtype=torch.float32).unsqueeze(0)
    angle_rates = torch.pow(10000.0, -(2.0 * torch.floor(dimensions / 2.0)) / float(d_model))
    angles = positions * angle_rates
    odd_mask = (torch.arange(d_model) % 2 == 1).unsqueeze(0)
    encoding = torch.where(odd_mask, torch.cos(angles), torch.sin(angles))
    return encoding.unsqueeze(0)


def build_causal_bias(seq_len: int, mask_value: float) -> torch.Tensor:
    upper = torch.triu(torch.ones((seq_len, seq_len), dtype=torch.float32), diagonal=1)
    return (upper * float(mask_value)).unsqueeze(0).unsqueeze(0)


class ExportMultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model deve ser divisível por num_heads")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_depth = d_model // num_heads
        self.inv_sqrt_head_depth = 1.0 / math.sqrt(float(self.head_depth))
        self.query_projection = nn.Linear(d_model, d_model)
        self.key_projection = nn.Linear(d_model, d_model)
        self.value_projection = nn.Linear(d_model, d_model)
        self.output_projection = nn.Linear(d_model, d_model)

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
    ) -> torch.Tensor:
        q = self._project_and_split(self.query_projection, queries, q_len)
        k = self._project_and_split(self.key_projection, keys, k_len)
        v = self._project_and_split(self.value_projection, values, k_len)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.inv_sqrt_head_depth
        if attention_bias is not None:
            scores = scores + attention_bias
        weights = F.softmax(scores, dim=-1)
        context = torch.matmul(weights, v)
        merged = context.transpose(1, 2).reshape(q_len, self.d_model)
        return self.output_projection(merged).reshape(1, q_len, self.d_model)


class ExportEncoderLayer(nn.Module):
    def __init__(self, d_model: int, ffn_units: int, num_heads: int):
        super().__init__()
        self.d_model = d_model
        self.self_attention = ExportMultiHeadAttention(d_model, num_heads)
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, ffn_units),
            nn.ReLU(),
            nn.Linear(ffn_units, d_model),
        )
        self.attention_normalization = nn.LayerNorm(d_model, eps=1e-6)
        self.output_normalization = nn.LayerNorm(d_model, eps=1e-6)

    def forward(
        self,
        inputs: torch.Tensor,
        attention_bias: torch.Tensor,
        seq_len: int,
    ) -> torch.Tensor:
        attn = self.self_attention(inputs, inputs, inputs, attention_bias, seq_len, seq_len)
        x = self.attention_normalization(inputs + attn)
        ffn = self.feed_forward(x.reshape(seq_len, self.d_model)).reshape(1, seq_len, self.d_model)
        return self.output_normalization(x + ffn)


class ExportDecoderLayer(nn.Module):
    def __init__(self, d_model: int, ffn_units: int, num_heads: int):
        super().__init__()
        self.d_model = d_model
        self.self_attention = ExportMultiHeadAttention(d_model, num_heads)
        self.cross_attention = ExportMultiHeadAttention(d_model, num_heads)
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, ffn_units),
            nn.ReLU(),
            nn.Linear(ffn_units, d_model),
        )
        self.self_attention_normalization = nn.LayerNorm(d_model, eps=1e-6)
        self.cross_attention_normalization = nn.LayerNorm(d_model, eps=1e-6)
        self.output_normalization = nn.LayerNorm(d_model, eps=1e-6)

    def forward(
        self,
        inputs: torch.Tensor,
        encoder_outputs: torch.Tensor,
        self_attention_bias: torch.Tensor,
        cross_attention_bias: torch.Tensor,
        tgt_len: int,
        src_len: int,
    ) -> torch.Tensor:
        self_attn = self.self_attention(inputs, inputs, inputs, self_attention_bias, tgt_len, tgt_len)
        x = self.self_attention_normalization(inputs + self_attn)
        cross_attn = self.cross_attention(
            x,
            encoder_outputs,
            encoder_outputs,
            cross_attention_bias,
            tgt_len,
            src_len,
        )
        y = self.cross_attention_normalization(x + cross_attn)
        ffn = self.feed_forward(y.reshape(tgt_len, self.d_model)).reshape(1, tgt_len, self.d_model)
        return self.output_normalization(y + ffn)


class ExportEncoderBlock(nn.Module):
    def __init__(self, config: ExportModelConfig, embedding: nn.Embedding | None = None):
        super().__init__()
        self.d_model = config.d_model
        self.embedding = (
            embedding if embedding is not None else nn.Embedding(config.vocab_size, config.d_model)
        )
        self.encoder_layers = nn.ModuleList(
            [
                ExportEncoderLayer(config.d_model, config.ffn_units, config.num_heads)
                for _ in range(config.num_layers)
            ]
        )


class ExportDecoderBlock(nn.Module):
    def __init__(self, config: ExportModelConfig, embedding: nn.Embedding | None = None):
        super().__init__()
        self.d_model = config.d_model
        self.embedding = (
            embedding if embedding is not None else nn.Embedding(config.vocab_size, config.d_model)
        )
        self.decoder_layers = nn.ModuleList(
            [
                ExportDecoderLayer(config.d_model, config.ffn_units, config.num_heads)
                for _ in range(config.num_layers)
            ]
        )


class ExportTiedOutput(nn.Module):
    def __init__(self, embedding: nn.Embedding):
        super().__init__()
        self.weight = embedding.weight
        self.bias = nn.Parameter(torch.zeros(embedding.num_embeddings))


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
            else nn.Linear(config.d_model, config.vocab_size)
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
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, ExportTiedOutput):
                nn.init.zeros_(module.bias)


class EncoderExportModule(nn.Module):
    def __init__(self, container: TransformerStateContainer, seq_len: int):
        super().__init__()
        cfg = container.config
        self.seq_len = seq_len
        self.d_model = cfg.d_model
        self.embed_scale = math.sqrt(float(cfg.d_model))
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.embedding.weight.data.copy_(container.encoder.embedding.weight.detach())
        self.register_buffer("pe_table", build_sinusoidal_table(seq_len, cfg.d_model))
        self.encoder_layers = container.encoder.encoder_layers

    def forward(
        self,
        source_ids: torch.Tensor,
        encoder_attn_bias: torch.Tensor,
    ) -> torch.Tensor:
        x = self.embedding(source_ids) * self.embed_scale + self.pe_table
        for layer in self.encoder_layers:
            x = layer(x, encoder_attn_bias, self.seq_len)
        return x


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
        self.register_buffer("pe_table", build_sinusoidal_table(tgt_len, cfg.d_model))
        self.register_buffer("causal_bias", build_causal_bias(tgt_len, mask_value))
        self.decoder_layers = container.decoder.decoder_layers

        self.output_projection = nn.Linear(cfg.d_model, cfg.vocab_size, bias=True)
        self.output_projection.weight.data.copy_(container.output_projection.weight.detach())
        self.output_projection.bias.data.copy_(container.output_projection.bias.detach())

    def forward(
        self,
        decoder_ids: torch.Tensor,
        cross_attn_bias: torch.Tensor,
        encoder_outputs: torch.Tensor,
        step_idx: torch.Tensor,
    ) -> torch.Tensor:
        x = self.embedding(decoder_ids) * self.embed_scale + self.pe_table
        for layer in self.decoder_layers:
            x = layer(
                x,
                encoder_outputs,
                self.causal_bias,
                cross_attn_bias,
                self.tgt_len,
                self.src_len,
            )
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
