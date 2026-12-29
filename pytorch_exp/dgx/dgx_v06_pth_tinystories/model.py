from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import ModelConfig
from pytorch_exp.dgx.dgx_v06_pth_tinystories.tokenizer import SubwordTokenizer


def _build_sinusoidal_table(max_len: int, d_model: int, device: torch.device) -> torch.Tensor:
    positions = torch.arange(max_len, dtype=torch.float32, device=device).unsqueeze(1)
    dimensions = torch.arange(d_model, dtype=torch.float32, device=device).unsqueeze(0)
    angle_rates = torch.pow(10000.0, -(2.0 * torch.floor(dimensions / 2.0)) / float(d_model))
    angles = positions * angle_rates
    odd_mask = (torch.arange(d_model, device=device) % 2 == 1).unsqueeze(0)
    encoding = torch.where(odd_mask, torch.cos(angles), torch.sin(angles))
    return encoding.unsqueeze(0)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        self.d_model = d_model
        pe = _build_sinusoidal_table(max_len, d_model, torch.device("cpu"))
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        seq_len = inputs.size(1)
        if seq_len > self.pe.size(1):
            self.pe = _build_sinusoidal_table(seq_len, self.d_model, inputs.device)
        return inputs + self.pe[:, :seq_len, :].to(device=inputs.device, dtype=inputs.dtype)


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model deve ser divisível por num_heads")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_depth = d_model // num_heads
        self.query_projection = nn.Linear(d_model, d_model)
        self.key_projection = nn.Linear(d_model, d_model)
        self.value_projection = nn.Linear(d_model, d_model)
        self.output_projection = nn.Linear(d_model, d_model)

    def _split_heads(self, inputs: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = inputs.shape
        return inputs.view(batch_size, seq_len, self.num_heads, self.head_depth).transpose(1, 2)

    def forward(
        self,
        queries: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch_size, query_len, _ = queries.shape
        q = self._split_heads(self.query_projection(queries))
        k = self._split_heads(self.key_projection(keys))
        v = self._split_heads(self.value_projection(values))
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask)
        attn = attn.transpose(1, 2).contiguous().view(batch_size, query_len, self.d_model)
        return self.output_projection(attn)


class EncoderLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        ffn_units: int,
        num_heads: int,
        dropout_rate: float,
    ):
        super().__init__()
        self.self_attention = MultiHeadAttention(d_model, num_heads)
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, ffn_units),
            nn.ReLU(),
            nn.Linear(ffn_units, d_model),
        )
        self.attention_dropout = nn.Dropout(dropout_rate)
        self.output_dropout = nn.Dropout(dropout_rate)
        self.attention_normalization = nn.LayerNorm(d_model, eps=1e-6)
        self.output_normalization = nn.LayerNorm(d_model, eps=1e-6)

    def forward(
        self,
        inputs: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        attention = self.self_attention(inputs, inputs, inputs, attention_mask=attention_mask)
        attention = self.attention_dropout(attention)
        attention = self.attention_normalization(inputs + attention)
        outputs = self.feed_forward(attention)
        outputs = self.output_dropout(outputs)
        return self.output_normalization(attention + outputs)


class Encoder(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        num_layers: int,
        ffn_units: int,
        num_heads: int,
        dropout_rate: float,
        max_len: int = 512,
        embedding: nn.Embedding | None = None,
    ):
        super().__init__()
        self.d_model = d_model
        self.scale = math.sqrt(float(d_model))
        self.embedding = embedding if embedding is not None else nn.Embedding(vocab_size, d_model)
        self.positional_encoding = PositionalEncoding(d_model, max_len=max_len)
        self.dropout = nn.Dropout(dropout_rate)
        self.encoder_layers = nn.ModuleList(
            [EncoderLayer(d_model, ffn_units, num_heads, dropout_rate) for _ in range(num_layers)]
        )

    def forward(
        self,
        inputs: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        outputs = self.embedding(inputs) * self.scale
        outputs = self.positional_encoding(outputs)
        outputs = self.dropout(outputs)
        for encoder_layer in self.encoder_layers:
            outputs = encoder_layer(outputs, attention_mask=attention_mask)
        return outputs


class DecoderLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        ffn_units: int,
        num_heads: int,
        dropout_rate: float,
    ):
        super().__init__()
        self.self_attention = MultiHeadAttention(d_model, num_heads)
        self.cross_attention = MultiHeadAttention(d_model, num_heads)
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, ffn_units),
            nn.ReLU(),
            nn.Linear(ffn_units, d_model),
        )
        self.self_attention_dropout = nn.Dropout(dropout_rate)
        self.cross_attention_dropout = nn.Dropout(dropout_rate)
        self.output_dropout = nn.Dropout(dropout_rate)
        self.self_attention_normalization = nn.LayerNorm(d_model, eps=1e-6)
        self.cross_attention_normalization = nn.LayerNorm(d_model, eps=1e-6)
        self.output_normalization = nn.LayerNorm(d_model, eps=1e-6)

    def forward(
        self,
        inputs: torch.Tensor,
        encoder_outputs: torch.Tensor,
        self_attention_mask: torch.Tensor | None = None,
        cross_attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        attention = self.self_attention(inputs, inputs, inputs, attention_mask=self_attention_mask)
        attention = self.self_attention_dropout(attention)
        attention = self.self_attention_normalization(inputs + attention)
        cross_attention = self.cross_attention(
            attention,
            encoder_outputs,
            encoder_outputs,
            attention_mask=cross_attention_mask,
        )
        cross_attention = self.cross_attention_dropout(cross_attention)
        cross_attention = self.cross_attention_normalization(attention + cross_attention)
        outputs = self.feed_forward(cross_attention)
        outputs = self.output_dropout(outputs)
        return self.output_normalization(cross_attention + outputs)


class Decoder(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        num_layers: int,
        ffn_units: int,
        num_heads: int,
        dropout_rate: float,
        max_len: int = 512,
        embedding: nn.Embedding | None = None,
    ):
        super().__init__()
        self.d_model = d_model
        self.scale = math.sqrt(float(d_model))
        self.embedding = embedding if embedding is not None else nn.Embedding(vocab_size, d_model)
        self.positional_encoding = PositionalEncoding(d_model, max_len=max_len)
        self.dropout = nn.Dropout(dropout_rate)
        self.decoder_layers = nn.ModuleList(
            [DecoderLayer(d_model, ffn_units, num_heads, dropout_rate) for _ in range(num_layers)]
        )

    def forward(
        self,
        inputs: torch.Tensor,
        encoder_outputs: torch.Tensor,
        self_attention_mask: torch.Tensor | None = None,
        cross_attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        outputs = self.embedding(inputs) * self.scale
        outputs = self.positional_encoding(outputs)
        outputs = self.dropout(outputs)
        for decoder_layer in self.decoder_layers:
            outputs = decoder_layer(
                outputs,
                encoder_outputs,
                self_attention_mask=self_attention_mask,
                cross_attention_mask=cross_attention_mask,
            )
        return outputs


class TiedEmbeddingOutput(nn.Module):
    def __init__(self, embedding: nn.Embedding, use_bias: bool = True):
        super().__init__()
        self.weight = embedding.weight
        if use_bias:
            self.bias = nn.Parameter(torch.zeros(embedding.num_embeddings))
        else:
            self.register_parameter("bias", None)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        weight = self.weight.to(dtype=inputs.dtype)
        bias = self.bias.to(dtype=inputs.dtype) if self.bias is not None else None
        return F.linear(inputs, weight, bias)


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
            num_layers=config.num_layers,
            ffn_units=config.ffn_units,
            num_heads=config.num_heads,
            dropout_rate=config.dropout_rate,
            max_len=config.max_source_length,
            embedding=shared_embedding,
        )
        self.decoder = Decoder(
            vocab_size=config.vocab_size,
            d_model=config.d_model,
            num_layers=config.num_layers,
            ffn_units=config.ffn_units,
            num_heads=config.num_heads,
            dropout_rate=config.dropout_rate,
            max_len=config.max_target_length,
            embedding=shared_embedding,
        )
        self.output_projection: nn.Module = (
            TiedEmbeddingOutput(shared_embedding)
            if shared_embedding is not None
            else nn.Linear(config.d_model, config.vocab_size)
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
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, TiedEmbeddingOutput) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def create_key_allow_mask(self, sequence: torch.Tensor) -> torch.Tensor:
        return sequence.ne(self.padding_id).unsqueeze(1).unsqueeze(2)

    def create_decoder_self_mask(self, sequence: torch.Tensor) -> torch.Tensor:
        seq_len = sequence.size(1)
        key_allow = self.create_key_allow_mask(sequence)
        causal = torch.tril(
            torch.ones((seq_len, seq_len), dtype=torch.bool, device=sequence.device)
        ).unsqueeze(0).unsqueeze(0)
        return key_allow & causal

    def encode(self, encoder_inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        encoder_mask = self.create_key_allow_mask(encoder_inputs)
        encoder_outputs = self.encoder(encoder_inputs, attention_mask=encoder_mask)
        return encoder_outputs, encoder_mask

    def decode(
        self,
        decoder_inputs: torch.Tensor,
        encoder_outputs: torch.Tensor,
        cross_attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        decoder_mask = self.create_decoder_self_mask(decoder_inputs)
        decoder_outputs = self.decoder(
            decoder_inputs,
            encoder_outputs,
            self_attention_mask=decoder_mask,
            cross_attention_mask=cross_attention_mask,
        )
        return self.output_projection(decoder_outputs)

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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    logits_f32 = logits.float()
    vocab_size = logits_f32.size(-1)
    loss_sum = F.cross_entropy(
        logits_f32.reshape(-1, vocab_size),
        targets.reshape(-1),
        ignore_index=padding_id,
        reduction="sum",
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
        encoder_outputs, cross_mask = model.encode(encoder_inputs)

        generated_ids = [tokenizer.start_id]
        for _ in range(max_target_length - 1):
            decoder_inputs = torch.tensor([generated_ids], dtype=torch.long, device=device)
            logits = model.decode(decoder_inputs, encoder_outputs, cross_mask)
            predicted_id = int(logits[0, -1].argmax(dim=-1).item())
            if predicted_id == tokenizer.end_id:
                break
            generated_ids.append(predicted_id)
        return tokenizer.decode(generated_ids)
    finally:
        if was_training:
            model.train()
