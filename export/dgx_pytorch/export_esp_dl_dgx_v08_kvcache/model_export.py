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
    num_encoder_layers: int = 6
    num_decoder_layers: int = 2
    ffn_units: int = 384
    num_heads: int = 4
    num_kv_heads: int = 2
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


def _clone_linear(source: nn.Linear) -> nn.Linear:
    cloned = nn.Linear(source.in_features, source.out_features, bias=source.bias is not None)
    cloned.weight.data.copy_(source.weight.detach())
    if source.bias is not None and cloned.bias is not None:
        cloned.bias.data.copy_(source.bias.detach())
    return cloned


def _clone_rms_norm(source: nn.RMSNorm) -> nn.RMSNorm:
    dim = int(source.weight.numel())
    eps = 1e-6 if source.eps is None else float(source.eps)
    cloned = build_rms_norm(dim, eps=eps)
    cloned.weight.data.copy_(source.weight.detach())
    return cloned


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


def _clone_swiglu(source: ExportSwiGLU) -> ExportSwiGLU:
    cloned = ExportSwiGLU(source.d_model, source.gate_proj.out_features)
    cloned.gate_proj.weight.data.copy_(source.gate_proj.weight.detach())
    cloned.up_proj.weight.data.copy_(source.up_proj.weight.detach())
    cloned.down_proj.weight.data.copy_(source.down_proj.weight.detach())
    return cloned


class ExportGroupedQueryAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        num_kv_heads: int,
        norm_eps: float = 1e-6,
        use_qk_norm: bool = True,
    ):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model deve ser divisível por num_heads")
        if num_kv_heads <= 0 or num_heads % num_kv_heads != 0:
            raise ValueError("num_heads deve ser múltiplo positivo de num_kv_heads")
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.num_kv_groups = num_heads // num_kv_heads
        self.head_depth = d_model // num_heads
        self.kv_dim = num_kv_heads * self.head_depth
        self.half_head_depth = self.head_depth // 2
        self.inv_sqrt_head_depth = 1.0 / math.sqrt(float(self.head_depth))
        self.use_qk_norm = use_qk_norm
        self.query_projection = nn.Linear(d_model, d_model, bias=False)
        self.key_projection = nn.Linear(d_model, self.kv_dim, bias=False)
        self.value_projection = nn.Linear(d_model, self.kv_dim, bias=False)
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
        heads: int,
    ) -> torch.Tensor:
        proj = linear(inputs.reshape(seq_len, self.d_model))
        return proj.reshape(1, seq_len, heads, self.head_depth).transpose(1, 2)

    def forward_bidirectional(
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
        q = self._project_and_split(self.query_projection, queries, q_len, self.num_heads)
        k = self._project_and_split(self.key_projection, keys, k_len, self.num_kv_heads)
        v = self._project_and_split(self.value_projection, values, k_len, self.num_kv_heads)
        if self.q_norm is not None and self.k_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)
        if rope_cos is not None and rope_sin is not None:
            q = apply_rotary_tables(q, rope_cos, rope_sin, self.half_head_depth)
            k = apply_rotary_tables(k, rope_cos, rope_sin, self.half_head_depth)
        q_grouped = q.reshape(1, self.num_kv_heads, self.num_kv_groups * q_len, self.head_depth)
        scores = torch.matmul(q_grouped, k.transpose(-2, -1)) * self.inv_sqrt_head_depth
        if attention_bias is not None:
            scores = scores + attention_bias
        weights = F.softmax(scores, dim=-1)
        context = torch.matmul(weights, v)
        context = context.reshape(1, self.num_heads, q_len, self.head_depth)
        merged = context.transpose(1, 2).reshape(q_len, self.d_model)
        return self.output_projection(merged).reshape(1, q_len, self.d_model)

    def forward_reference(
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
        q = self._project_and_split(self.query_projection, queries, q_len, self.num_heads)
        k = self._project_and_split(self.key_projection, keys, k_len, self.num_kv_heads)
        v = self._project_and_split(self.value_projection, values, k_len, self.num_kv_heads)
        if self.q_norm is not None and self.k_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)
        if rope_cos is not None and rope_sin is not None:
            q = apply_rotary_tables(q, rope_cos, rope_sin, self.half_head_depth)
            k = apply_rotary_tables(k, rope_cos, rope_sin, self.half_head_depth)
        if self.num_kv_groups > 1:
            k = (
                k.unsqueeze(2)
                .expand(1, self.num_kv_heads, self.num_kv_groups, k_len, self.head_depth)
                .reshape(1, self.num_heads, k_len, self.head_depth)
            )
            v = (
                v.unsqueeze(2)
                .expand(1, self.num_kv_heads, self.num_kv_groups, k_len, self.head_depth)
                .reshape(1, self.num_heads, k_len, self.head_depth)
            )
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
        num_kv_heads: int,
        norm_eps: float = 1e-6,
        use_qk_norm: bool = True,
    ):
        super().__init__()
        self.attention_norm = build_rms_norm(d_model, eps=norm_eps)
        self.self_attention = ExportGroupedQueryAttention(
            d_model,
            num_heads,
            num_kv_heads,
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
        attn = self.self_attention.forward_bidirectional(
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


class ExportDecoderLayerState(nn.Module):
    def __init__(
        self,
        d_model: int,
        ffn_units: int,
        num_heads: int,
        num_kv_heads: int,
        norm_eps: float = 1e-6,
        use_qk_norm: bool = True,
    ):
        super().__init__()
        self.self_attention_norm = build_rms_norm(d_model, eps=norm_eps)
        self.self_attention = ExportGroupedQueryAttention(
            d_model,
            num_heads,
            num_kv_heads,
            norm_eps=norm_eps,
            use_qk_norm=use_qk_norm,
        )
        self.cross_attention_norm = build_rms_norm(d_model, eps=norm_eps)
        self.cross_attention = ExportGroupedQueryAttention(
            d_model,
            num_heads,
            num_kv_heads,
            norm_eps=norm_eps,
            use_qk_norm=use_qk_norm,
        )
        self.ffn_norm = build_rms_norm(d_model, eps=norm_eps)
        self.feed_forward = ExportSwiGLU(d_model, ffn_units)

    def forward_reference(
        self,
        inputs: torch.Tensor,
        encoder_outputs: torch.Tensor,
        causal_bias: torch.Tensor,
        cross_attention_bias: torch.Tensor,
        tgt_len: int,
        src_len: int,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
    ) -> torch.Tensor:
        norm_inputs = self.self_attention_norm(inputs)
        self_attn = self.self_attention.forward_reference(
            norm_inputs,
            norm_inputs,
            norm_inputs,
            causal_bias,
            tgt_len,
            tgt_len,
            rope_cos=rope_cos,
            rope_sin=rope_sin,
        )
        hidden = inputs + self_attn
        norm_hidden = self.cross_attention_norm(hidden)
        cross_attn = self.cross_attention.forward_reference(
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
                    config.num_kv_heads,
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
                ExportDecoderLayerState(
                    config.d_model,
                    config.ffn_units,
                    config.num_heads,
                    config.num_kv_heads,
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

    @torch.inference_mode()
    def reference_forward(
        self,
        source_ids: torch.Tensor,
        encoder_attn_bias: torch.Tensor,
        decoder_ids: torch.Tensor,
        mask_value: float = -20.0,
    ) -> torch.Tensor:
        cfg = self.config
        src_len = int(source_ids.size(1))
        tgt_len = int(decoder_ids.size(1))
        head_dim = cfg.d_model // cfg.num_heads
        embed_scale = math.sqrt(float(cfg.d_model))

        src_cos, src_sin = build_rotary_tables(src_len, head_dim, cfg.rope_theta)
        enc_x = self.encoder.embedding(source_ids) * embed_scale
        for layer in self.encoder.encoder_layers:
            enc_x = layer(enc_x, encoder_attn_bias, src_len, src_cos, src_sin)
        enc_out = self.encoder.final_norm(enc_x)

        tgt_cos, tgt_sin = build_rotary_tables(tgt_len, head_dim, cfg.rope_theta)
        causal_bias = build_causal_bias(tgt_len, mask_value)
        dec_x = self.decoder.embedding(decoder_ids) * embed_scale
        for layer in self.decoder.decoder_layers:
            dec_x = layer.forward_reference(
                dec_x,
                enc_out,
                causal_bias,
                encoder_attn_bias,
                tgt_len,
                src_len,
                tgt_cos,
                tgt_sin,
            )
        dec_out = self.decoder.final_norm(dec_x)
        return F.linear(dec_out, self.output_projection.weight, None)


class ExportCrossKVProjector(nn.Module):
    def __init__(self, source_attn: ExportGroupedQueryAttention):
        super().__init__()
        self.d_model = source_attn.d_model
        self.num_kv_heads = source_attn.num_kv_heads
        self.head_depth = source_attn.head_depth
        self.key_projection = _clone_linear(source_attn.key_projection)
        self.value_projection = _clone_linear(source_attn.value_projection)
        self.k_norm: nn.RMSNorm | None = (
            _clone_rms_norm(source_attn.k_norm) if source_attn.k_norm is not None else None
        )

    def forward(
        self,
        encoder_outputs: torch.Tensor,
        seq_len: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        flat = encoder_outputs.reshape(seq_len, self.d_model)
        k = (
            self.key_projection(flat)
            .reshape(1, seq_len, self.num_kv_heads, self.head_depth)
            .transpose(1, 2)
        )
        v = (
            self.value_projection(flat)
            .reshape(1, seq_len, self.num_kv_heads, self.head_depth)
            .transpose(1, 2)
        )
        if self.k_norm is not None:
            k = self.k_norm(k)
        return k, v


class ExportDecoderSelfAttentionStep(nn.Module):
    def __init__(self, source_attn: ExportGroupedQueryAttention):
        super().__init__()
        self.d_model = source_attn.d_model
        self.num_heads = source_attn.num_heads
        self.num_kv_heads = source_attn.num_kv_heads
        self.num_kv_groups = source_attn.num_kv_groups
        self.head_depth = source_attn.head_depth
        self.half_head_depth = source_attn.half_head_depth
        self.inv_sqrt_head_depth = source_attn.inv_sqrt_head_depth
        self.query_projection = _clone_linear(source_attn.query_projection)
        self.key_projection = _clone_linear(source_attn.key_projection)
        self.value_projection = _clone_linear(source_attn.value_projection)
        self.output_projection = _clone_linear(source_attn.output_projection)
        self.q_norm: nn.RMSNorm | None = (
            _clone_rms_norm(source_attn.q_norm) if source_attn.q_norm is not None else None
        )
        self.k_norm: nn.RMSNorm | None = (
            _clone_rms_norm(source_attn.k_norm) if source_attn.k_norm is not None else None
        )

    def forward(
        self,
        queries: torch.Tensor,
        past_k: torch.Tensor,
        past_v: torch.Tensor,
        self_attn_bias: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        flat = queries.reshape(1, self.d_model)
        q = self.query_projection(flat).reshape(1, self.num_heads, 1, self.head_depth)
        new_k = self.key_projection(flat).reshape(1, self.num_kv_heads, 1, self.head_depth)
        new_v = self.value_projection(flat).reshape(1, self.num_kv_heads, 1, self.head_depth)
        if self.q_norm is not None:
            q = self.q_norm(q)
        if self.k_norm is not None:
            new_k = self.k_norm(new_k)
        q = apply_rotary_tables(q, rope_cos, rope_sin, self.half_head_depth)
        new_k = apply_rotary_tables(new_k, rope_cos, rope_sin, self.half_head_depth)
        full_k = torch.cat((past_k, new_k), dim=2)
        full_v = torch.cat((past_v, new_v), dim=2)
        q_grouped = q.reshape(1, self.num_kv_heads, self.num_kv_groups, self.head_depth)
        scores = torch.matmul(q_grouped, full_k.transpose(-2, -1)) * self.inv_sqrt_head_depth
        scores = scores + self_attn_bias
        weights = F.softmax(scores, dim=-1)
        context = torch.matmul(weights, full_v).reshape(1, self.d_model)
        out = self.output_projection(context).reshape(1, 1, self.d_model)
        return out, new_k, new_v


class ExportDecoderCrossAttentionStep(nn.Module):
    def __init__(self, source_attn: ExportGroupedQueryAttention):
        super().__init__()
        self.d_model = source_attn.d_model
        self.num_heads = source_attn.num_heads
        self.num_kv_heads = source_attn.num_kv_heads
        self.num_kv_groups = source_attn.num_kv_groups
        self.head_depth = source_attn.head_depth
        self.inv_sqrt_head_depth = source_attn.inv_sqrt_head_depth
        self.query_projection = _clone_linear(source_attn.query_projection)
        self.output_projection = _clone_linear(source_attn.output_projection)
        self.q_norm: nn.RMSNorm | None = (
            _clone_rms_norm(source_attn.q_norm) if source_attn.q_norm is not None else None
        )

    def forward(
        self,
        queries: torch.Tensor,
        cross_k: torch.Tensor,
        cross_v: torch.Tensor,
        cross_attn_bias: torch.Tensor,
    ) -> torch.Tensor:
        flat = queries.reshape(1, self.d_model)
        q = self.query_projection(flat).reshape(1, self.num_heads, 1, self.head_depth)
        if self.q_norm is not None:
            q = self.q_norm(q)
        q_grouped = q.reshape(1, self.num_kv_heads, self.num_kv_groups, self.head_depth)
        scores = torch.matmul(q_grouped, cross_k.transpose(-2, -1)) * self.inv_sqrt_head_depth
        scores = scores + cross_attn_bias
        weights = F.softmax(scores, dim=-1)
        context = torch.matmul(weights, cross_v).reshape(1, self.d_model)
        return self.output_projection(context).reshape(1, 1, self.d_model)


class ExportDecoderLayerStep(nn.Module):
    def __init__(self, source_layer: ExportDecoderLayerState):
        super().__init__()
        self.self_attention_norm = _clone_rms_norm(source_layer.self_attention_norm)
        self.self_attention = ExportDecoderSelfAttentionStep(source_layer.self_attention)
        self.cross_attention_norm = _clone_rms_norm(source_layer.cross_attention_norm)
        self.cross_attention = ExportDecoderCrossAttentionStep(source_layer.cross_attention)
        self.ffn_norm = _clone_rms_norm(source_layer.ffn_norm)
        self.feed_forward = _clone_swiglu(source_layer.feed_forward)

    def forward(
        self,
        inputs: torch.Tensor,
        past_self_k: torch.Tensor,
        past_self_v: torch.Tensor,
        cross_k: torch.Tensor,
        cross_v: torch.Tensor,
        self_attn_bias: torch.Tensor,
        cross_attn_bias: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self_attn, new_k, new_v = self.self_attention(
            self.self_attention_norm(inputs),
            past_self_k,
            past_self_v,
            self_attn_bias,
            rope_cos,
            rope_sin,
        )
        hidden = inputs + self_attn
        cross_attn = self.cross_attention(
            self.cross_attention_norm(hidden),
            cross_k,
            cross_v,
            cross_attn_bias,
        )
        hidden = hidden + cross_attn
        out = hidden + self.feed_forward(self.ffn_norm(hidden), 1)
        return out, new_k, new_v


def _clone_encoder_layer(source_layer: ExportEncoderLayer) -> ExportEncoderLayer:
    attn = source_layer.self_attention
    cloned = ExportEncoderLayer(
        d_model=attn.d_model,
        ffn_units=source_layer.feed_forward.gate_proj.out_features,
        num_heads=attn.num_heads,
        num_kv_heads=attn.num_kv_heads,
        norm_eps=1e-6 if source_layer.attention_norm.eps is None else float(source_layer.attention_norm.eps),
        use_qk_norm=attn.use_qk_norm,
    )
    cloned.load_state_dict(source_layer.state_dict(), strict=True)
    return cloned


class EncoderKVExportModule(nn.Module):
    def __init__(self, container: TransformerStateContainer, seq_len: int):
        super().__init__()
        cfg = container.config
        if cfg.num_decoder_layers != 2:
            raise ValueError("EncoderKVExportModule espera num_decoder_layers=2")
        self.seq_len = seq_len
        self.d_model = cfg.d_model
        self.embed_scale = math.sqrt(float(cfg.d_model))
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.embedding.weight.data.copy_(container.encoder.embedding.weight.detach())
        cos, sin = build_rotary_tables(seq_len, cfg.d_model // cfg.num_heads, cfg.rope_theta)
        self.register_buffer("rope_cos", cos)
        self.register_buffer("rope_sin", sin)
        self.encoder_layers = nn.ModuleList(
            [_clone_encoder_layer(layer) for layer in container.encoder.encoder_layers]
        )
        self.final_norm = _clone_rms_norm(container.encoder.final_norm)
        self.cross_kv_projectors = nn.ModuleList(
            [
                ExportCrossKVProjector(layer.cross_attention)
                for layer in container.decoder.decoder_layers
            ]
        )

    def forward(
        self,
        source_ids: torch.Tensor,
        encoder_attn_bias: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.embedding(source_ids) * self.embed_scale
        for layer in self.encoder_layers:
            x = layer(x, encoder_attn_bias, self.seq_len, self.rope_cos, self.rope_sin)
        enc_out = self.final_norm(x)
        cross_k_0, cross_v_0 = self.cross_kv_projectors[0](enc_out, self.seq_len)
        cross_k_1, cross_v_1 = self.cross_kv_projectors[1](enc_out, self.seq_len)
        return cross_k_0, cross_v_0, cross_k_1, cross_v_1


class DecoderKVStepExportModule(nn.Module):
    def __init__(
        self,
        container: TransformerStateContainer,
        src_len: int,
        tgt_len: int,
    ):
        super().__init__()
        cfg = container.config
        if cfg.num_decoder_layers != 2:
            raise ValueError("DecoderKVStepExportModule espera num_decoder_layers=2")
        self.src_len = src_len
        self.tgt_len = tgt_len
        self.d_model = cfg.d_model
        self.half_head_depth = (cfg.d_model // cfg.num_heads) // 2
        self.embed_scale = math.sqrt(float(cfg.d_model))
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.embedding.weight.data.copy_(container.decoder.embedding.weight.detach())
        cos, sin = build_rotary_tables(tgt_len, cfg.d_model // cfg.num_heads, cfg.rope_theta)
        self.register_buffer("rope_cos_table", cos.reshape(tgt_len, self.half_head_depth))
        self.register_buffer("rope_sin_table", sin.reshape(tgt_len, self.half_head_depth))
        self.decoder_layers = nn.ModuleList(
            [ExportDecoderLayerStep(layer) for layer in container.decoder.decoder_layers]
        )
        self.final_norm = _clone_rms_norm(container.decoder.final_norm)
        self.output_projection = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.output_projection.weight.data.copy_(container.output_projection.weight.detach())

    def forward(
        self,
        token_id: torch.Tensor,
        step_idx: torch.Tensor,
        self_attn_bias: torch.Tensor,
        cross_attn_bias: torch.Tensor,
        past_self_k_0: torch.Tensor,
        past_self_v_0: torch.Tensor,
        cross_k_0: torch.Tensor,
        cross_v_0: torch.Tensor,
        past_self_k_1: torch.Tensor,
        past_self_v_1: torch.Tensor,
        cross_k_1: torch.Tensor,
        cross_v_1: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.embedding(token_id) * self.embed_scale
        rope_cos = torch.index_select(self.rope_cos_table, dim=0, index=step_idx).reshape(
            1, 1, 1, self.half_head_depth
        )
        rope_sin = torch.index_select(self.rope_sin_table, dim=0, index=step_idx).reshape(
            1, 1, 1, self.half_head_depth
        )
        x, new_self_k_0, new_self_v_0 = self.decoder_layers[0](
            x,
            past_self_k_0,
            past_self_v_0,
            cross_k_0,
            cross_v_0,
            self_attn_bias,
            cross_attn_bias,
            rope_cos,
            rope_sin,
        )
        x, new_self_k_1, new_self_v_1 = self.decoder_layers[1](
            x,
            past_self_k_1,
            past_self_v_1,
            cross_k_1,
            cross_v_1,
            self_attn_bias,
            cross_attn_bias,
            rope_cos,
            rope_sin,
        )
        x = self.final_norm(x)
        logits = self.output_projection(x.reshape(1, self.d_model))
        return logits, new_self_k_0, new_self_v_0, new_self_k_1, new_self_v_1


def load_export_modules(
    weights_path: Path | None,
    src_len: int,
    tgt_len: int,
    pilot_config: ExportModelConfig | None = None,
    pilot_seed: int = 42,
) -> tuple[
    EncoderKVExportModule,
    DecoderKVStepExportModule,
    TransformerStateContainer,
    ExportModelConfig,
    dict[str, Any],
]:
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

    container = container.cpu().float().eval()
    encoder_mod = EncoderKVExportModule(container, seq_len=src_len).cpu().float().eval()
    decoder_mod = DecoderKVStepExportModule(
        container,
        src_len=src_len,
        tgt_len=tgt_len,
    ).cpu().float().eval()
    meta["model_config"] = asdict(cfg)
    return encoder_mod, decoder_mod, container, cfg, meta
