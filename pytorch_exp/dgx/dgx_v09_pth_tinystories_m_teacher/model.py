from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import ModelConfig
from tokenizer import SubwordTokenizer


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x_f32 = inputs.float()
        inv_rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f32 * inv_rms).to(dtype=inputs.dtype) * self.weight.to(dtype=inputs.dtype)


def _build_rotary_tables(
    max_len: int,
    head_dim: int,
    theta: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    if head_dim % 2 != 0:
        raise ValueError("head_dim deve ser par para RoPE")
    inv_freq = 1.0 / torch.pow(
        theta,
        torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / float(head_dim),
    )
    positions = torch.arange(max_len, dtype=torch.float32, device=device)
    freqs = torch.outer(positions, inv_freq)
    cos = torch.cos(freqs).unsqueeze(0).unsqueeze(0)
    sin = torch.sin(freqs).unsqueeze(0).unsqueeze(0)
    return cos, sin


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, max_len: int = 512, theta: float = 10000.0):
        super().__init__()
        self.head_dim = head_dim
        self.theta = theta
        cos, sin = _build_rotary_tables(max_len, head_dim, theta, torch.device("cpu"))
        self.register_buffer("cos_cache", cos, persistent=False)
        self.register_buffer("sin_cache", sin, persistent=False)

    def _ensure_length(self, required_len: int, device: torch.device) -> None:
        if required_len > self.cos_cache.size(2):
            cos, sin = _build_rotary_tables(required_len, self.head_dim, self.theta, device)
            self.cos_cache = cos
            self.sin_cache = sin

    def forward(self, inputs: torch.Tensor, start_pos: int = 0) -> torch.Tensor:
        seq_len = inputs.size(2)
        end_pos = start_pos + seq_len
        self._ensure_length(end_pos, inputs.device)
        cos = self.cos_cache[:, :, start_pos:end_pos, :].to(device=inputs.device, dtype=inputs.dtype)
        sin = self.sin_cache[:, :, start_pos:end_pos, :].to(device=inputs.device, dtype=inputs.dtype)
        half = self.head_dim // 2
        x1 = inputs[..., :half]
        x2 = inputs[..., half:]
        out1 = x1 * cos - x2 * sin
        out2 = x2 * cos + x1 * sin
        return torch.cat((out1, out2), dim=-1)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, ffn_units: int):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, ffn_units, bias=False)
        self.up_proj = nn.Linear(d_model, ffn_units, bias=False)
        self.down_proj = nn.Linear(ffn_units, d_model, bias=False)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(inputs)) * self.up_proj(inputs))


class MultiHeadAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        num_kv_heads: int | None = None,
        norm_eps: float = 1e-6,
        use_qk_norm: bool = True,
    ):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model deve ser divisível por num_heads")
        kv_heads = num_heads if num_kv_heads is None else num_kv_heads
        if kv_heads <= 0 or num_heads % kv_heads != 0:
            raise ValueError("num_heads deve ser múltiplo positivo de num_kv_heads")
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_kv_heads = kv_heads
        self.num_kv_groups = num_heads // kv_heads
        self.head_depth = d_model // num_heads
        self.kv_dim = kv_heads * self.head_depth
        self.use_qk_norm = use_qk_norm
        self.query_projection = nn.Linear(d_model, d_model, bias=False)
        self.key_projection = nn.Linear(d_model, self.kv_dim, bias=False)
        self.value_projection = nn.Linear(d_model, self.kv_dim, bias=False)
        self.output_projection = nn.Linear(d_model, d_model, bias=False)
        if use_qk_norm:
            self.q_norm: RMSNorm | None = RMSNorm(self.head_depth, eps=norm_eps)
            self.k_norm: RMSNorm | None = RMSNorm(self.head_depth, eps=norm_eps)
        else:
            self.q_norm = None
            self.k_norm = None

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
        return k, v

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


class EncoderLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        ffn_units: int,
        num_heads: int,
        num_kv_heads: int,
        dropout_rate: float,
        norm_eps: float = 1e-6,
        use_qk_norm: bool = True,
    ):
        super().__init__()
        self.attention_norm = RMSNorm(d_model, eps=norm_eps)
        self.self_attention = MultiHeadAttention(
            d_model,
            num_heads,
            num_kv_heads=num_kv_heads,
            norm_eps=norm_eps,
            use_qk_norm=use_qk_norm,
        )
        self.attention_dropout = nn.Dropout(dropout_rate)
        self.ffn_norm = RMSNorm(d_model, eps=norm_eps)
        self.feed_forward = SwiGLU(d_model, ffn_units)
        self.output_dropout = nn.Dropout(dropout_rate)

    def forward(
        self,
        inputs: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        rotary: RotaryEmbedding | None = None,
    ) -> torch.Tensor:
        norm_inputs = self.attention_norm(inputs)
        attention = self.self_attention(
            norm_inputs,
            norm_inputs,
            norm_inputs,
            attention_mask=attention_mask,
            rotary=rotary,
        )
        hidden = inputs + self.attention_dropout(attention)
        outputs = self.feed_forward(self.ffn_norm(hidden))
        return hidden + self.output_dropout(outputs)


class Encoder(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        num_layers: int,
        ffn_units: int,
        num_heads: int,
        num_kv_heads: int,
        dropout_rate: float,
        norm_eps: float = 1e-6,
        rope_theta: float = 10000.0,
        use_qk_norm: bool = True,
        max_len: int = 512,
        embedding: nn.Embedding | None = None,
    ):
        super().__init__()
        self.d_model = d_model
        self.scale = math.sqrt(float(d_model))
        self.embedding = embedding if embedding is not None else nn.Embedding(vocab_size, d_model)
        self.rotary = RotaryEmbedding(d_model // num_heads, max_len=max_len, theta=rope_theta)
        self.dropout = nn.Dropout(dropout_rate)
        self.encoder_layers = nn.ModuleList(
            [
                EncoderLayer(
                    d_model,
                    ffn_units,
                    num_heads,
                    num_kv_heads,
                    dropout_rate,
                    norm_eps=norm_eps,
                    use_qk_norm=use_qk_norm,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = RMSNorm(d_model, eps=norm_eps)

    def forward(
        self,
        inputs: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        outputs = self.dropout(self.embedding(inputs) * self.scale)
        for encoder_layer in self.encoder_layers:
            outputs = encoder_layer(outputs, attention_mask=attention_mask, rotary=self.rotary)
        return self.final_norm(outputs)


class DecoderLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        ffn_units: int,
        num_heads: int,
        num_kv_heads: int,
        dropout_rate: float,
        norm_eps: float = 1e-6,
        use_qk_norm: bool = True,
    ):
        super().__init__()
        self.self_attention_norm = RMSNorm(d_model, eps=norm_eps)
        self.self_attention = MultiHeadAttention(
            d_model,
            num_heads,
            num_kv_heads=num_kv_heads,
            norm_eps=norm_eps,
            use_qk_norm=use_qk_norm,
        )
        self.self_attention_dropout = nn.Dropout(dropout_rate)
        self.cross_attention_norm = RMSNorm(d_model, eps=norm_eps)
        self.cross_attention = MultiHeadAttention(
            d_model,
            num_heads,
            num_kv_heads=num_kv_heads,
            norm_eps=norm_eps,
            use_qk_norm=use_qk_norm,
        )
        self.cross_attention_dropout = nn.Dropout(dropout_rate)
        self.ffn_norm = RMSNorm(d_model, eps=norm_eps)
        self.feed_forward = SwiGLU(d_model, ffn_units)
        self.output_dropout = nn.Dropout(dropout_rate)

    def forward(
        self,
        inputs: torch.Tensor,
        encoder_outputs: torch.Tensor,
        cross_attention_mask: torch.Tensor | None = None,
        rotary: RotaryEmbedding | None = None,
    ) -> torch.Tensor:
        norm_inputs = self.self_attention_norm(inputs)
        self_attn = self.self_attention(
            norm_inputs,
            norm_inputs,
            norm_inputs,
            is_causal=True,
            rotary=rotary,
        )
        hidden = inputs + self.self_attention_dropout(self_attn)
        norm_hidden = self.cross_attention_norm(hidden)
        cross_attn = self.cross_attention(
            norm_hidden,
            encoder_outputs,
            encoder_outputs,
            attention_mask=cross_attention_mask,
        )
        hidden = hidden + self.cross_attention_dropout(cross_attn)
        outputs = self.feed_forward(self.ffn_norm(hidden))
        return hidden + self.output_dropout(outputs)

    def forward_step(
        self,
        inputs: torch.Tensor,
        cross_kv: tuple[torch.Tensor, torch.Tensor],
        cross_attention_mask: torch.Tensor | None = None,
        rotary: RotaryEmbedding | None = None,
        start_pos: int = 0,
        past_self_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        norm_inputs = self.self_attention_norm(inputs)
        self_attn, next_self_kv = self.self_attention.forward_step(
            norm_inputs,
            rotary=rotary,
            start_pos=start_pos,
            past_kv=past_self_kv,
        )
        hidden = inputs + self.self_attention_dropout(self_attn)
        norm_hidden = self.cross_attention_norm(hidden)
        cross_attn, _ = self.cross_attention.forward_step(
            norm_hidden,
            attention_mask=cross_attention_mask,
            precomputed_kv=cross_kv,
        )
        hidden = hidden + self.cross_attention_dropout(cross_attn)
        outputs = self.feed_forward(self.ffn_norm(hidden))
        return hidden + self.output_dropout(outputs), next_self_kv


class Decoder(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        num_layers: int,
        ffn_units: int,
        num_heads: int,
        num_kv_heads: int,
        dropout_rate: float,
        norm_eps: float = 1e-6,
        rope_theta: float = 10000.0,
        use_qk_norm: bool = True,
        max_len: int = 512,
        embedding: nn.Embedding | None = None,
    ):
        super().__init__()
        self.d_model = d_model
        self.scale = math.sqrt(float(d_model))
        self.embedding = embedding if embedding is not None else nn.Embedding(vocab_size, d_model)
        self.rotary = RotaryEmbedding(d_model // num_heads, max_len=max_len, theta=rope_theta)
        self.dropout = nn.Dropout(dropout_rate)
        self.decoder_layers = nn.ModuleList(
            [
                DecoderLayer(
                    d_model,
                    ffn_units,
                    num_heads,
                    num_kv_heads,
                    dropout_rate,
                    norm_eps=norm_eps,
                    use_qk_norm=use_qk_norm,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = RMSNorm(d_model, eps=norm_eps)

    def forward(
        self,
        inputs: torch.Tensor,
        encoder_outputs: torch.Tensor,
        cross_attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        outputs = self.dropout(self.embedding(inputs) * self.scale)
        for decoder_layer in self.decoder_layers:
            outputs = decoder_layer(
                outputs,
                encoder_outputs,
                cross_attention_mask=cross_attention_mask,
                rotary=self.rotary,
            )
        return self.final_norm(outputs)


class TiedEmbeddingOutput(nn.Module):
    def __init__(self, embedding: nn.Embedding):
        super().__init__()
        self.weight = embedding.weight

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        weight = self.weight.to(dtype=inputs.dtype)
        return F.linear(inputs, weight, None)


class Transformer(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.padding_id = config.padding_id
        self.tie_weights = config.tie_weights

        shared_embedding: nn.Embedding | None = None
        if config.tie_weights:
            shared_embedding = nn.Embedding(config.vocab_size, config.d_model)
            self.shared_embedding = shared_embedding
        else:
            self.shared_embedding = None

        self.encoder = Encoder(
            vocab_size=config.vocab_size,
            d_model=config.d_model,
            num_layers=config.num_encoder_layers,
            ffn_units=config.ffn_units,
            num_heads=config.num_heads,
            num_kv_heads=config.num_kv_heads,
            dropout_rate=config.dropout_rate,
            norm_eps=config.norm_eps,
            rope_theta=config.rope_theta,
            use_qk_norm=config.use_qk_norm,
            max_len=config.max_source_length,
            embedding=shared_embedding,
        )
        self.decoder = Decoder(
            vocab_size=config.vocab_size,
            d_model=config.d_model,
            num_layers=config.num_decoder_layers,
            ffn_units=config.ffn_units,
            num_heads=config.num_heads,
            num_kv_heads=config.num_kv_heads,
            dropout_rate=config.dropout_rate,
            norm_eps=config.norm_eps,
            rope_theta=config.rope_theta,
            use_qk_norm=config.use_qk_norm,
            max_len=config.max_target_length,
            embedding=shared_embedding,
        )
        self.output_projection: nn.Module = (
            TiedEmbeddingOutput(shared_embedding)
            if shared_embedding is not None
            else nn.Linear(config.d_model, config.vocab_size, bias=False)
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.uniform_(module.weight, -0.05, 0.05)
            elif isinstance(module, RMSNorm):
                nn.init.ones_(module.weight)

    def create_additive_key_mask(self, sequence: torch.Tensor) -> torch.Tensor:
        pad_mask = sequence.eq(self.padding_id).unsqueeze(1).unsqueeze(2)
        mask = torch.zeros(
            (sequence.size(0), 1, 1, sequence.size(1)),
            dtype=torch.float32,
            device=sequence.device,
        )
        return mask.masked_fill(pad_mask, float("-inf"))

    def encode(self, encoder_inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        encoder_mask = self.create_additive_key_mask(encoder_inputs)
        encoder_outputs = self.encoder(encoder_inputs, attention_mask=encoder_mask)
        return encoder_outputs, encoder_mask

    def encode_kv(
        self,
        encoder_inputs: torch.Tensor,
    ) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], torch.Tensor]:
        encoder_outputs, cross_mask = self.encode(encoder_inputs)
        cross_kv_cache = [
            layer.cross_attention.project_kv(encoder_outputs, encoder_outputs)
            for layer in self.decoder.decoder_layers
        ]
        return cross_kv_cache, cross_mask

    def decode(
        self,
        decoder_inputs: torch.Tensor,
        encoder_outputs: torch.Tensor,
        cross_attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        decoder_outputs = self.decoder(
            decoder_inputs,
            encoder_outputs,
            cross_attention_mask=cross_attention_mask,
        )
        return self.output_projection(decoder_outputs)

    def decode_step(
        self,
        token_ids: torch.Tensor,
        pos: int,
        self_kv_cache: list[tuple[torch.Tensor, torch.Tensor] | None] | None,
        cross_kv_cache: list[tuple[torch.Tensor, torch.Tensor]],
        cross_attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        outputs = self.decoder.dropout(self.decoder.embedding(token_ids) * self.decoder.scale)
        next_self_kv_cache: list[tuple[torch.Tensor, torch.Tensor]] = []
        for idx, layer in enumerate(self.decoder.decoder_layers):
            past_kv = None if self_kv_cache is None else self_kv_cache[idx]
            outputs, new_kv = layer.forward_step(
                outputs,
                cross_kv=cross_kv_cache[idx],
                cross_attention_mask=cross_attention_mask,
                rotary=self.decoder.rotary,
                start_pos=pos,
                past_self_kv=past_kv,
            )
            next_self_kv_cache.append(new_kv)
        outputs = self.decoder.final_norm(outputs)
        return self.output_projection(outputs), next_self_kv_cache

    def forward(
        self,
        encoder_inputs: torch.Tensor,
        decoder_inputs: torch.Tensor,
    ) -> torch.Tensor:
        encoder_outputs, cross_mask = self.encode(encoder_inputs)
        return self.decode(decoder_inputs, encoder_outputs, cross_mask)

    def count_parameters(self, trainable_only: bool = True) -> int:
        params = (p for p in self.parameters() if (p.requires_grad or not trainable_only))
        return int(sum(p.numel() for p in params))


def masked_loss_stats(
    targets: torch.Tensor,
    logits: torch.Tensor,
    padding_id: int = 0,
    label_smoothing: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    logits_f32 = logits.float()
    vocab_size = logits_f32.size(-1)
    loss_sum = F.cross_entropy(
        logits_f32.reshape(-1, vocab_size),
        targets.reshape(-1),
        ignore_index=padding_id,
        reduction="sum",
        label_smoothing=label_smoothing,
    )
    mask = targets.ne(padding_id)
    token_count = mask.sum()
    mean_loss = loss_sum / token_count.clamp_min(1).to(loss_sum.dtype)
    with torch.no_grad():
        predictions = logits_f32.argmax(dim=-1)
        correct = (predictions.eq(targets) & mask).sum()
    return mean_loss, loss_sum.detach(), correct, token_count


@torch.inference_mode()
def translate_greedy(
    model: Transformer,
    sentence: str,
    tokenizer: SubwordTokenizer,
    max_source_length: int,
    max_target_length: int,
    device: torch.device,
) -> str:
    if max_source_length < 2 or max_target_length < 2:
        raise ValueError("Os comprimentos máximos devem ser maiores ou iguais a dois")

    was_training = model.training
    model.eval()
    try:
        source_ids = tokenizer.encode(sentence, max_length=max_source_length)
        encoder_inputs = torch.tensor([source_ids], dtype=torch.long, device=device)
        cross_kv_cache, cross_mask = model.encode_kv(encoder_inputs)

        generated_ids = [tokenizer.start_id]
        self_kv_cache: list[tuple[torch.Tensor, torch.Tensor] | None] | None = None
        current_token = tokenizer.start_id
        for pos in range(max_target_length - 1):
            token_tensor = torch.tensor([[current_token]], dtype=torch.long, device=device)
            logits, self_kv_cache = model.decode_step(
                token_tensor,
                pos=pos,
                self_kv_cache=self_kv_cache,
                cross_kv_cache=cross_kv_cache,
                cross_attention_mask=cross_mask,
            )
            predicted_id = int(logits[0, -1].argmax(dim=-1).item())
            if predicted_id == tokenizer.end_id:
                break
            generated_ids.append(predicted_id)
            current_token = predicted_id
        return tokenizer.decode(generated_ids)
    finally:
        if was_training:
            model.train()
