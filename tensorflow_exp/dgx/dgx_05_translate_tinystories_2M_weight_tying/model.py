import json
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers
from tokenizers import Tokenizer


PAD_TOKEN = "[PAD]"
UNK_TOKEN = "[UNK]"
START_TOKEN = "[START]"
END_TOKEN = "[END]"
SPECIAL_TOKENS = (PAD_TOKEN, UNK_TOKEN, START_TOKEN, END_TOKEN)


def find_repo_root(
    start: str | Path | None = None,
    marker: str = "dataset/raw/TinyStories-pt-BR/data",
) -> Path:
    origin = Path(start).resolve() if start is not None else Path.cwd().resolve()
    for candidate in (origin, *origin.parents):
        if (candidate / marker).exists():
            return candidate
    raise FileNotFoundError(f"Raiz do repositório não encontrada a partir de {origin} (esperado: {marker})")


def _resolve_dataset_files(path: str | Path | Sequence[str | Path]) -> list[Path]:
    if isinstance(path, (list, tuple)):
        files = [Path(p) for p in path]
    else:
        raw = str(path)
        if any(ch in raw for ch in "*?[]"):
            p = Path(raw)
            files = sorted(p.parent.glob(p.name))
        else:
            p = Path(path)
            if p.is_dir():
                files = sorted(p.glob("*.parquet"))
            else:
                files = [p]
    if not files or not all(f.is_file() for f in files):
        raise FileNotFoundError(f"Nenhum arquivo de dataset encontrado em: {path}")
    return files


def load_parallel_pairs(
    path: str | Path | Sequence[str | Path],
    source_key: str = "text_en",
    target_key: str = "text",
    max_samples: int | None = None,
    skip_samples: int = 0,
) -> tuple[list[tuple[str, str]], int]:
    if max_samples is not None and max_samples <= 0:
        raise ValueError("max_samples deve ser positivo ou None")
    if skip_samples < 0:
        raise ValueError("skip_samples deve ser >= 0")

    files = _resolve_dataset_files(path)
    pairs: list[tuple[str, str]] = []
    discarded = 0
    valid_seen = 0

    if files[0].suffix.lower() == ".json":
        with files[0].open(encoding="utf-8") as stream:
            records = json.load(stream)
        if not isinstance(records, list):
            raise ValueError("O dataset deve ser uma lista JSON")

        for index, record in enumerate(records):
            if not isinstance(record, dict):
                raise ValueError(f"Registro {index} deve ser um objeto JSON")
            source = record.get(source_key)
            target = record.get(target_key)
            if not isinstance(source, str) or not isinstance(target, str):
                discarded += 1
                continue
            source = source.strip()
            target = target.strip()
            if not source or not target:
                discarded += 1
                continue
            if valid_seen < skip_samples:
                valid_seen += 1
                continue
            pairs.append((source, target))
            valid_seen += 1
            if max_samples is not None and len(pairs) >= max_samples:
                break
        return pairs, discarded

    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError(
            "O pacote 'pyarrow' é necessário para ler arquivos Parquet. Instale com: pip install pyarrow"
        ) from exc

    for parquet_path in files:
        pf = pq.ParquetFile(parquet_path)
        for batch in pf.iter_batches(batch_size=8192, columns=[source_key, target_key]):
            sources = batch.column(source_key).to_pylist()
            targets = batch.column(target_key).to_pylist()
            for source, target in zip(sources, targets):
                if not isinstance(source, str) or not isinstance(target, str):
                    discarded += 1
                    continue
                source = source.strip()
                target = target.strip()
                if not source or not target:
                    discarded += 1
                    continue
                if valid_seen < skip_samples:
                    valid_seen += 1
                    continue
                pairs.append((source, target))
                valid_seen += 1
                if max_samples is not None and len(pairs) >= max_samples:
                    return pairs, discarded

    return pairs, discarded


class SubwordTokenizer:
    def __init__(self, tokenizer: Tokenizer):
        self._tokenizer = tokenizer
        self._validate_special_tokens()

    @classmethod
    def train(
        cls,
        corpus: Iterable[str],
        vocab_size: int = 8192,
        min_frequency: int = 2,
        mode: str = "bytelevel",
    ) -> "SubwordTokenizer":
        if vocab_size <= len(SPECIAL_TOKENS):
            raise ValueError("vocab_size deve comportar os tokens especiais")

        from tokenizers import decoders
        from tokenizers.models import BPE
        from tokenizers.pre_tokenizers import ByteLevel, Whitespace
        from tokenizers.trainers import BpeTrainer

        tokenizer = Tokenizer(BPE(unk_token=UNK_TOKEN))
        if mode == "bytelevel":
            tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
            tokenizer.decoder = decoders.ByteLevel()
            trainer = BpeTrainer(
                vocab_size=vocab_size,
                min_frequency=min_frequency,
                special_tokens=list(SPECIAL_TOKENS),
                initial_alphabet=ByteLevel.alphabet(),
            )
        elif mode == "whitespace":
            tokenizer.pre_tokenizer = Whitespace()
            trainer = BpeTrainer(
                vocab_size=vocab_size,
                min_frequency=min_frequency,
                special_tokens=list(SPECIAL_TOKENS),
            )
        else:
            raise ValueError(f"mode inválido: {mode} (use 'bytelevel' ou 'whitespace')")

        tokenizer.train_from_iterator(corpus, trainer=trainer)
        return cls(tokenizer)

    @classmethod
    def load(cls, path: str | Path) -> "SubwordTokenizer":
        return cls(Tokenizer.from_file(str(path)))

    @property
    def vocab_size(self) -> int:
        return self._tokenizer.get_vocab_size()

    @property
    def pad_id(self) -> int:
        return self._token_id(PAD_TOKEN)

    @property
    def unknown_id(self) -> int:
        return self._token_id(UNK_TOKEN)

    @property
    def start_id(self) -> int:
        return self._token_id(START_TOKEN)

    @property
    def end_id(self) -> int:
        return self._token_id(END_TOKEN)

    def encode(
        self,
        text: str,
        add_special_tokens: bool = True,
        max_length: int | None = None,
    ) -> list[int]:
        token_ids = self._tokenizer.encode(text).ids
        if add_special_tokens:
            token_ids = [self.start_id, *token_ids, self.end_id]

        if max_length is None or len(token_ids) <= max_length:
            return token_ids
        if max_length <= 0:
            raise ValueError("max_length deve ser positivo")
        if add_special_tokens and max_length < 2:
            raise ValueError("max_length deve comportar os tokens de início e fim")

        token_ids = token_ids[:max_length]
        if add_special_tokens:
            token_ids[-1] = self.end_id
        return token_ids

    def decode(self, token_ids: Sequence[int]) -> str:
        return self._tokenizer.decode(
            [int(token_id) for token_id in token_ids],
            skip_special_tokens=True,
        )

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        self._tokenizer.save(str(destination))

    def _token_id(self, token: str) -> int:
        token_id = self._tokenizer.token_to_id(token)
        if token_id is None:
            raise ValueError(f"Token especial ausente: {token}")
        return token_id

    def _validate_special_tokens(self) -> None:
        token_ids = [self._token_id(token) for token in SPECIAL_TOKENS]
        if token_ids != list(range(len(SPECIAL_TOKENS))):
            raise ValueError("Tokens especiais devem possuir IDs de 0 a 3")


def encode_parallel_pairs(
    pairs: Sequence[tuple[str, str]],
    source_tokenizer: SubwordTokenizer,
    target_tokenizer: SubwordTokenizer,
    max_source_length: int,
    max_target_length: int,
    chunk_size: int = 32_768,
) -> tuple[np.ndarray, np.ndarray]:
    if max_source_length < 2 or max_target_length < 2:
        raise ValueError("max_source_length e max_target_length devem ser >= 2")

    num_pairs = len(pairs)
    src_dtype = np.int16 if source_tokenizer.vocab_size <= 32_767 else np.int32
    tgt_dtype = np.int16 if target_tokenizer.vocab_size <= 32_767 else np.int32

    source_tokens = np.full((num_pairs, max_source_length), source_tokenizer.pad_id, dtype=src_dtype)
    target_tokens = np.full((num_pairs, max_target_length), target_tokenizer.pad_id, dtype=tgt_dtype)

    src_start, src_end = source_tokenizer.start_id, source_tokenizer.end_id
    tgt_start, tgt_end = target_tokenizer.start_id, target_tokenizer.end_id
    src_max_inner = max_source_length - 2
    tgt_max_inner = max_target_length - 2

    for start in range(0, num_pairs, chunk_size):
        end = min(start + chunk_size, num_pairs)
        chunk = pairs[start:end]
        src_encs = source_tokenizer._tokenizer.encode_batch([s for s, _ in chunk])
        tgt_encs = target_tokenizer._tokenizer.encode_batch([t for _, t in chunk])

        for offset, (s_enc, t_enc) in enumerate(zip(src_encs, tgt_encs)):
            row = start + offset
            s_ids = s_enc.ids[:src_max_inner]
            s_len = len(s_ids)
            source_tokens[row, 0] = src_start
            if s_len:
                source_tokens[row, 1 : 1 + s_len] = s_ids
            source_tokens[row, 1 + s_len] = src_end

            t_ids = t_enc.ids[:tgt_max_inner]
            t_len = len(t_ids)
            target_tokens[row, 0] = tgt_start
            if t_len:
                target_tokens[row, 1 : 1 + t_len] = t_ids
            target_tokens[row, 1 + t_len] = tgt_end

    return source_tokens, target_tokens


def _pad_sequences(
    sequences: Sequence[Sequence[int]],
    max_length: int,
    padding_id: int,
) -> np.ndarray:
    if max_length <= 0:
        raise ValueError("max_length deve ser positivo")

    padded = np.full((len(sequences), max_length), padding_id, dtype=np.int32)
    for index, sequence in enumerate(sequences):
        length = min(len(sequence), max_length)
        padded[index, :length] = sequence[:length]
    return padded


def create_translation_dataset(
    source_tokens: np.ndarray,
    target_tokens: np.ndarray,
    batch_size: int,
    training: bool,
    shuffle_buffer_size: int | None = None,
    seed: int | None = None,
    drop_remainder: bool = False,
) -> tf.data.Dataset:
    if source_tokens.ndim != 2 or target_tokens.ndim != 2:
        raise ValueError("Os tensores de entrada devem possuir duas dimensões")
    if len(source_tokens) != len(target_tokens):
        raise ValueError("Entradas e alvos devem possuir o mesmo número de exemplos")
    if len(source_tokens) == 0:
        raise ValueError("O dataset não pode estar vazio")
    if batch_size <= 0:
        raise ValueError("batch_size deve ser positivo")

    num_samples = len(source_tokens)
    src_len = int(source_tokens.shape[1])
    tgt_len = int(target_tokens.shape[1])
    # Usa from_generator para evitar o limite de 2 GB do GraphDef/Protobuf em datasets de 2M+ amostras
    # e garantir shuffle global real a cada época sem duplicar os arrays na RAM.
    rng = np.random.default_rng(seed)
    limit = (num_samples // batch_size) * batch_size if drop_remainder else num_samples

    def batch_generator():
        if training:
            indices = rng.permutation(num_samples)
            for start in range(0, limit, batch_size):
                batch_idx = indices[start : start + batch_size]
                yield (
                    source_tokens[batch_idx].astype(np.int32, copy=False),
                    target_tokens[batch_idx].astype(np.int32, copy=False),
                )
        else:
            for start in range(0, limit, batch_size):
                end = min(start + batch_size, num_samples)
                yield (
                    source_tokens[start:end].astype(np.int32, copy=False),
                    target_tokens[start:end].astype(np.int32, copy=False),
                )

    out_batch_dim = batch_size if drop_remainder else None
    output_signature = (
        tf.TensorSpec(shape=(out_batch_dim, src_len), dtype=tf.int32),
        tf.TensorSpec(shape=(out_batch_dim, tgt_len), dtype=tf.int32),
    )
    return tf.data.Dataset.from_generator(
        batch_generator,
        output_signature=output_signature,
    ).prefetch(tf.data.AUTOTUNE)


class PositionalEncoding(layers.Layer):
    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        sequence_length = tf.shape(inputs)[1]
        depth = tf.shape(inputs)[2]
        positions = tf.cast(tf.range(sequence_length)[:, tf.newaxis], tf.float32)
        dimensions = tf.cast(tf.range(depth)[tf.newaxis, :], tf.float32)
        depth_float = tf.cast(depth, tf.float32)
        angle_rates = tf.pow(
            10000.0,
            -(2.0 * tf.floor(dimensions / 2.0)) / depth_float,
        )
        angles = positions * angle_rates
        odd_dimensions = tf.equal(tf.math.mod(tf.range(depth), 2), 1)
        encoding = tf.where(odd_dimensions[tf.newaxis, :], tf.cos(angles), tf.sin(angles))
        return inputs + tf.cast(encoding[tf.newaxis, :, :], inputs.dtype)


def scaled_dot_product_attention(
    queries: tf.Tensor,
    keys: tf.Tensor,
    values: tf.Tensor,
    attention_mask: tf.Tensor | None = None,
) -> tf.Tensor:
    logits = tf.matmul(queries, keys, transpose_b=True)
    key_depth = tf.cast(tf.shape(keys)[-1], logits.dtype)
    logits /= tf.math.sqrt(key_depth)
    if attention_mask is not None:
        logits += tf.cast(attention_mask, logits.dtype) * tf.cast(-1e9, logits.dtype)
    weights = tf.nn.softmax(logits, axis=-1)
    return tf.matmul(weights, values)


class MultiHeadAttention(layers.Layer):
    def __init__(self, d_model: int, num_heads: int):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model deve ser divisível por num_heads")

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_depth = d_model // num_heads
        self.query_projection = layers.Dense(d_model)
        self.key_projection = layers.Dense(d_model)
        self.value_projection = layers.Dense(d_model)
        self.output_projection = layers.Dense(d_model)

    def call(
        self,
        queries: tf.Tensor,
        keys: tf.Tensor,
        values: tf.Tensor,
        attention_mask: tf.Tensor | None = None,
    ) -> tf.Tensor:
        batch_size = tf.shape(queries)[0]
        queries = self._split_heads(self.query_projection(queries), batch_size)
        keys = self._split_heads(self.key_projection(keys), batch_size)
        values = self._split_heads(self.value_projection(values), batch_size)
        attention = scaled_dot_product_attention(
            queries,
            keys,
            values,
            attention_mask,
        )
        attention = tf.transpose(attention, perm=(0, 2, 1, 3))
        attention = tf.reshape(attention, (batch_size, -1, self.d_model))
        return self.output_projection(attention)

    def _split_heads(self, inputs: tf.Tensor, batch_size: tf.Tensor) -> tf.Tensor:
        inputs = tf.reshape(
            inputs,
            (batch_size, -1, self.num_heads, self.head_depth),
        )
        return tf.transpose(inputs, perm=(0, 2, 1, 3))


class EncoderLayer(layers.Layer):
    def __init__(
        self,
        d_model: int,
        ffn_units: int,
        num_heads: int,
        dropout_rate: float,
    ):
        super().__init__()
        self.self_attention = MultiHeadAttention(d_model, num_heads)
        self.feed_forward = tf.keras.Sequential(
            (
                layers.Dense(ffn_units, activation="relu"),
                layers.Dense(d_model),
            )
        )
        self.attention_dropout = layers.Dropout(dropout_rate)
        self.output_dropout = layers.Dropout(dropout_rate)
        self.attention_normalization = layers.LayerNormalization(epsilon=1e-6)
        self.output_normalization = layers.LayerNormalization(epsilon=1e-6)

    def call(
        self,
        inputs: tf.Tensor,
        attention_mask: tf.Tensor | None = None,
        training: bool | None = None,
    ) -> tf.Tensor:
        attention = self.self_attention(
            inputs,
            inputs,
            inputs,
            attention_mask=attention_mask,
        )
        attention = self.attention_dropout(attention, training=training)
        attention = self.attention_normalization(inputs + attention)
        outputs = self.feed_forward(attention)
        outputs = self.output_dropout(outputs, training=training)
        return self.output_normalization(attention + outputs)


class Encoder(layers.Layer):
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        num_layers: int,
        ffn_units: int,
        num_heads: int,
        dropout_rate: float,
        embedding: layers.Embedding | None = None,
    ):
        super().__init__()
        self.d_model = d_model
        self.embedding = embedding if embedding is not None else layers.Embedding(vocab_size, d_model)
        self.positional_encoding = PositionalEncoding()
        self.dropout = layers.Dropout(dropout_rate)
        self.encoder_layers = [
            EncoderLayer(d_model, ffn_units, num_heads, dropout_rate)
            for _ in range(num_layers)
        ]

    def call(
        self,
        inputs: tf.Tensor,
        attention_mask: tf.Tensor | None = None,
        training: bool | None = None,
    ) -> tf.Tensor:
        outputs = self.embedding(inputs)
        outputs *= tf.math.sqrt(tf.cast(self.d_model, outputs.dtype))
        outputs = self.positional_encoding(outputs)
        outputs = self.dropout(outputs, training=training)
        for encoder_layer in self.encoder_layers:
            outputs = encoder_layer(
                outputs,
                attention_mask=attention_mask,
                training=training,
            )
        return outputs


class DecoderLayer(layers.Layer):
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
        self.feed_forward = tf.keras.Sequential(
            (
                layers.Dense(ffn_units, activation="relu"),
                layers.Dense(d_model),
            )
        )
        self.self_attention_dropout = layers.Dropout(dropout_rate)
        self.cross_attention_dropout = layers.Dropout(dropout_rate)
        self.output_dropout = layers.Dropout(dropout_rate)
        self.self_attention_normalization = layers.LayerNormalization(epsilon=1e-6)
        self.cross_attention_normalization = layers.LayerNormalization(epsilon=1e-6)
        self.output_normalization = layers.LayerNormalization(epsilon=1e-6)

    def call(
        self,
        inputs: tf.Tensor,
        encoder_outputs: tf.Tensor,
        self_attention_mask: tf.Tensor | None = None,
        cross_attention_mask: tf.Tensor | None = None,
        training: bool | None = None,
    ) -> tf.Tensor:
        attention = self.self_attention(
            inputs,
            inputs,
            inputs,
            attention_mask=self_attention_mask,
        )
        attention = self.self_attention_dropout(attention, training=training)
        attention = self.self_attention_normalization(inputs + attention)
        cross_attention = self.cross_attention(
            attention,
            encoder_outputs,
            encoder_outputs,
            attention_mask=cross_attention_mask,
        )
        cross_attention = self.cross_attention_dropout(
            cross_attention,
            training=training,
        )
        cross_attention = self.cross_attention_normalization(
            attention + cross_attention
        )
        outputs = self.feed_forward(cross_attention)
        outputs = self.output_dropout(outputs, training=training)
        return self.output_normalization(cross_attention + outputs)


class Decoder(layers.Layer):
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        num_layers: int,
        ffn_units: int,
        num_heads: int,
        dropout_rate: float,
        embedding: layers.Embedding | None = None,
    ):
        super().__init__()
        self.d_model = d_model
        self.embedding = embedding if embedding is not None else layers.Embedding(vocab_size, d_model)
        self.positional_encoding = PositionalEncoding()
        self.dropout = layers.Dropout(dropout_rate)
        self.decoder_layers = [
            DecoderLayer(d_model, ffn_units, num_heads, dropout_rate)
            for _ in range(num_layers)
        ]

    def call(
        self,
        inputs: tf.Tensor,
        encoder_outputs: tf.Tensor,
        self_attention_mask: tf.Tensor | None = None,
        cross_attention_mask: tf.Tensor | None = None,
        training: bool | None = None,
    ) -> tf.Tensor:
        outputs = self.embedding(inputs)
        outputs *= tf.math.sqrt(tf.cast(self.d_model, outputs.dtype))
        outputs = self.positional_encoding(outputs)
        outputs = self.dropout(outputs, training=training)
        for decoder_layer in self.decoder_layers:
            outputs = decoder_layer(
                outputs,
                encoder_outputs,
                self_attention_mask=self_attention_mask,
                cross_attention_mask=cross_attention_mask,
                training=training,
            )
        return outputs


class TiedEmbeddingOutput(layers.Layer):
    """Projeção de saída que reutiliza a transposta da matriz de Embedding (Weight Tying)."""

    def __init__(self, embedding_layer: layers.Embedding, use_bias: bool = True):
        super().__init__()
        self.embedding_layer = embedding_layer
        self.use_bias = use_bias
        self.bias = None

    def build(self, input_shape) -> None:
        if self.use_bias:
            self.bias = self.add_weight(
                name="bias",
                shape=(self.embedding_layer.input_dim,),
                initializer="zeros",
                trainable=True,
            )
        super().build(input_shape)

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        weight = tf.cast(self.embedding_layer.embeddings, inputs.dtype)
        logits = tf.matmul(inputs, weight, transpose_b=True)
        if self.bias is not None:
            logits = logits + tf.cast(self.bias, inputs.dtype)
        return logits


class Transformer(tf.keras.Model):
    def __init__(
        self,
        source_vocab_size: int,
        target_vocab_size: int,
        d_model: int = 128,
        num_layers: int = 4,
        ffn_units: int = 512,
        num_heads: int = 8,
        dropout_rate: float = 0.1,
        padding_id: int = 0,
        tie_weights: bool = False,
    ):
        super().__init__()
        self.padding_id = padding_id
        self.tie_weights = tie_weights

        shared_embedding = None
        if tie_weights:
            if source_vocab_size != target_vocab_size:
                raise ValueError(
                    "tie_weights=True exige source_vocab_size == target_vocab_size "
                    f"(recebido {source_vocab_size} vs {target_vocab_size})"
                )
            shared_embedding = layers.Embedding(source_vocab_size, d_model, name="shared_embedding")
            self.shared_embedding = shared_embedding

        self.encoder = Encoder(
            source_vocab_size,
            d_model,
            num_layers,
            ffn_units,
            num_heads,
            dropout_rate,
            embedding=shared_embedding,
        )
        self.decoder = Decoder(
            target_vocab_size,
            d_model,
            num_layers,
            ffn_units,
            num_heads,
            dropout_rate,
            embedding=shared_embedding,
        )
        self.output_projection = (
            TiedEmbeddingOutput(shared_embedding)
            if tie_weights
            else layers.Dense(target_vocab_size)
        )

    def call(
        self,
        encoder_inputs: tf.Tensor,
        decoder_inputs: tf.Tensor,
        training: bool | None = None,
    ) -> tf.Tensor:
        encoder_mask = self.create_padding_mask(encoder_inputs)
        decoder_mask = tf.maximum(
            self.create_padding_mask(decoder_inputs),
            self.create_look_ahead_mask(decoder_inputs),
        )
        cross_attention_mask = self.create_padding_mask(encoder_inputs)
        encoder_outputs = self.encoder(
            encoder_inputs,
            attention_mask=encoder_mask,
            training=training,
        )
        decoder_outputs = self.decoder(
            decoder_inputs,
            encoder_outputs,
            self_attention_mask=decoder_mask,
            cross_attention_mask=cross_attention_mask,
            training=training,
        )
        return self.output_projection(decoder_outputs)

    def create_padding_mask(self, sequence: tf.Tensor) -> tf.Tensor:
        mask = tf.cast(tf.equal(sequence, self.padding_id), tf.float32)
        return mask[:, tf.newaxis, tf.newaxis, :]

    @staticmethod
    def create_look_ahead_mask(sequence: tf.Tensor) -> tf.Tensor:
        sequence_length = tf.shape(sequence)[1]
        return 1.0 - tf.linalg.band_part(
            tf.ones((sequence_length, sequence_length), dtype=tf.float32),
            -1,
            0,
        )


class TransformerLearningRateSchedule(tf.keras.optimizers.schedules.LearningRateSchedule):
    def __init__(self, d_model: int, warmup_steps: int = 4000):
        super().__init__()
        if d_model <= 0 or warmup_steps <= 0:
            raise ValueError("d_model e warmup_steps devem ser positivos")
        self.d_model = d_model
        self.warmup_steps = warmup_steps

    def __call__(self, step: tf.Tensor) -> tf.Tensor:
        step = tf.cast(step, tf.float32) + 1.0
        d_model = tf.cast(self.d_model, tf.float32)
        warmup_steps = tf.cast(self.warmup_steps, tf.float32)
        inverse_square_root = tf.math.rsqrt(step)
        warmup = step * tf.math.pow(warmup_steps, -1.5)
        return tf.math.rsqrt(d_model) * tf.math.minimum(
            inverse_square_root,
            warmup,
        )

    def get_config(self) -> dict[str, int]:
        return {
            "d_model": self.d_model,
            "warmup_steps": self.warmup_steps,
        }


def masked_loss(
    targets: tf.Tensor,
    logits: tf.Tensor,
    padding_id: int = 0,
) -> tf.Tensor:
    logits = tf.cast(logits, tf.float32)
    losses = tf.keras.losses.sparse_categorical_crossentropy(
        targets,
        logits,
        from_logits=True,
    )
    mask = tf.cast(tf.not_equal(targets, padding_id), losses.dtype)
    return tf.math.divide_no_nan(
        tf.reduce_sum(losses * mask),
        tf.reduce_sum(mask),
    )


class MaskedTokenAccuracy(tf.keras.metrics.Metric):
    def __init__(self, padding_id: int = 0, name: str = "masked_token_accuracy"):
        super().__init__(name=name)
        self.padding_id = padding_id
        self.correct_tokens = self.add_weight(name="correct_tokens", initializer="zeros")
        self.total_tokens = self.add_weight(name="total_tokens", initializer="zeros")

    def update_state(
        self,
        targets: tf.Tensor,
        logits: tf.Tensor,
        sample_weight: tf.Tensor | None = None,
    ) -> None:
        predictions = tf.argmax(logits, axis=-1, output_type=targets.dtype)
        mask = tf.not_equal(targets, self.padding_id)
        matches = tf.logical_and(tf.equal(targets, predictions), mask)
        weights = tf.cast(mask, self.dtype)
        correct = tf.cast(matches, self.dtype)
        if sample_weight is not None:
            sample_weight = tf.cast(sample_weight, self.dtype)
            if sample_weight.shape.rank == 1:
                sample_weight = sample_weight[:, tf.newaxis]
            sample_weight = tf.broadcast_to(sample_weight, tf.shape(weights))
            weights *= sample_weight
            correct *= sample_weight
        self.correct_tokens.assign_add(tf.reduce_sum(correct))
        self.total_tokens.assign_add(tf.reduce_sum(weights))

    def result(self) -> tf.Tensor:
        return tf.math.divide_no_nan(self.correct_tokens, self.total_tokens)

    def get_config(self) -> dict[str, int | str]:
        config = super().get_config()
        config.update({"padding_id": self.padding_id})
        return config


def translate_greedy(
    model: Transformer,
    sentence: str,
    source_tokenizer: SubwordTokenizer,
    target_tokenizer: SubwordTokenizer,
    max_source_length: int,
    max_target_length: int,
) -> str:
    if max_source_length < 2 or max_target_length < 2:
        raise ValueError("Os comprimentos máximos devem ser maiores ou iguais a dois")

    source_ids = source_tokenizer.encode(
        sentence,
        max_length=max_source_length,
    )
    encoder_inputs = tf.convert_to_tensor([source_ids], dtype=tf.int32)
    generated_ids = [target_tokenizer.start_id]

    for _ in range(max_target_length - 1):
        decoder_inputs = tf.convert_to_tensor([generated_ids], dtype=tf.int32)
        logits = model(encoder_inputs, decoder_inputs, training=False)
        predicted_id = int(tf.argmax(logits[0, -1], axis=-1).numpy())
        if predicted_id == target_tokenizer.end_id:
            break
        generated_ids.append(predicted_id)

    return target_tokenizer.decode(generated_ids)
