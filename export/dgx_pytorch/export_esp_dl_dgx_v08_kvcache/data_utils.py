from __future__ import annotations

import json
import math
import random
import struct
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from tokenizers import Tokenizer


DATA_MARKER = Path("dataset/raw/TinyStories-pt-BR/data")
SHARED_TOKENIZER_REL = Path("tokenizers/bpe_bytelevel_8k_bilingual/tokenizer.json")
PAD_ID = 0
UNK_ID = 1
START_ID = 2
END_ID = 3

EMB_MAGIC_INT8 = 0x384D4556
EMB_MAGIC_INT16 = 0x324D4556
EMB_HEADER_FMT = "<IIIi"

ENCODER_INPUT_NAMES: tuple[str, ...] = ("encoder_embeds", "encoder_attn_bias")

SAMPLE_TEST_SENTENCES: tuple[str, ...] = (
    "Once upon a time there was a little cat who loved to play in the park.",
    "The boy opened the door and saw a big red ball waiting for him.",
    "Lily smiled and thanked her mom for the yummy cake.",
    "It started to rain, so they ran back inside the house.",
)


def get_encoder_output_names(num_decoder_layers: int) -> list[str]:
    names: list[str] = []
    for layer_idx in range(num_decoder_layers):
        names.append(f"cross_k_{layer_idx}")
        names.append(f"cross_v_{layer_idx}")
    return names


def get_decoder_input_names(num_decoder_layers: int) -> list[str]:
    names = ["token_embed", "rope_cos", "rope_sin", "self_attn_bias", "cross_attn_bias"]
    for layer_idx in range(num_decoder_layers):
        names.extend(
            [
                f"past_self_k_{layer_idx}",
                f"past_self_v_{layer_idx}",
                f"cross_k_{layer_idx}",
                f"cross_v_{layer_idx}",
            ]
        )
    return names


def get_decoder_output_names(num_decoder_layers: int) -> list[str]:
    names = ["logits"]
    for layer_idx in range(num_decoder_layers):
        names.append(f"new_self_k_{layer_idx}")
        names.append(f"new_self_v_{layer_idx}")
    return names


def find_repo_root(start: str | Path | None = None) -> Path:
    origin = Path(start).resolve() if start is not None else Path.cwd().resolve()
    for candidate in (origin, *origin.parents):
        if (candidate / DATA_MARKER).is_dir() or (candidate / SHARED_TOKENIZER_REL).is_file():
            return candidate
    raise FileNotFoundError(f"Raiz do repositório não encontrada a partir de {origin}")


def resolve_tokenizer_path(
    explicit_path: Path | None,
    export_dir: Path,
) -> Path:
    if explicit_path is not None:
        resolved = explicit_path.resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Tokenizador não encontrado: {resolved}")
        return resolved
    local_candidate = export_dir / "assets" / "tokenizer.json"
    if local_candidate.is_file():
        return local_candidate
    repo_root = find_repo_root(export_dir)
    shared = repo_root / SHARED_TOKENIZER_REL
    if not shared.is_file():
        raise FileNotFoundError(f"Tokenizador não encontrado em {local_candidate} nem em {shared}")
    return shared


def resolve_dataset_dir(explicit_dir: Path | None, export_dir: Path) -> Path:
    if explicit_dir is not None:
        resolved = explicit_dir.resolve()
        if not resolved.is_dir():
            raise FileNotFoundError(f"Diretório de dataset não encontrado: {resolved}")
        return resolved
    return find_repo_root(export_dir) / DATA_MARKER


class ExportTokenizer:
    def __init__(self, path: Path):
        self._tok = Tokenizer.from_file(str(path))
        self.path = path

    @property
    def vocab_size(self) -> int:
        return self._tok.get_vocab_size()

    def encode(self, text: str, max_length: int) -> list[int]:
        ids = [START_ID, *self._tok.encode(text).ids, END_ID]
        if len(ids) > max_length:
            ids = ids[:max_length]
            ids[-1] = END_ID
        return ids

    def decode(self, ids: Sequence[int]) -> str:
        return self._tok.decode([int(x) for x in ids], skip_special_tokens=True)


def save_quantized_embedding_table(
    path: Path,
    scaled_weight: np.ndarray,
    bits: int = 8,
) -> dict[str, int | float | str]:
    if bits not in (8, 16):
        raise ValueError("bits deve ser 8 ou 16")
    arr = np.ascontiguousarray(scaled_weight, dtype=np.float32)
    vocab_size, d_model = arr.shape
    qmax = 127 if bits == 8 else 32767
    qmin = -128 if bits == 8 else -32768
    max_abs = float(np.max(np.abs(arr)))
    exponent = 0 if max_abs <= 0.0 else int(math.ceil(math.log2(max_abs / float(qmax))))
    inv_scale = math.ldexp(1.0, -exponent)
    quant = np.clip(np.floor(arr * inv_scale + 0.5), qmin, qmax)
    q_arr = quant.astype(np.int8 if bits == 8 else np.int16)
    magic = EMB_MAGIC_INT8 if bits == 8 else EMB_MAGIC_INT16

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        stream.write(struct.pack(EMB_HEADER_FMT, magic, vocab_size, d_model, exponent))
        stream.write(q_arr.tobytes())

    return {
        "file": path.name,
        "bits": bits,
        "vocab_size": int(vocab_size),
        "d_model": int(d_model),
        "exponent": exponent,
        "scale": math.ldexp(1.0, exponent),
        "size_bytes": path.stat().st_size,
    }


def load_quantized_embedding_table_fp32(path: Path) -> tuple[np.ndarray, dict[str, int]]:
    raw = path.read_bytes()
    header_size = struct.calcsize(EMB_HEADER_FMT)
    magic, vocab_size, d_model, exponent = struct.unpack(EMB_HEADER_FMT, raw[:header_size])
    if magic == EMB_MAGIC_INT8:
        bits = 8
        dtype = np.int8
    elif magic == EMB_MAGIC_INT16:
        bits = 16
        dtype = np.int16
    else:
        raise ValueError(f"Magic invalido em {path}: 0x{magic:08x}")
    q_arr = np.frombuffer(raw, dtype=dtype, offset=header_size).reshape(vocab_size, d_model)
    table = q_arr.astype(np.float32) * np.float32(math.ldexp(1.0, exponent))
    return table, {
        "bits": bits,
        "vocab_size": int(vocab_size),
        "d_model": int(d_model),
        "exponent": int(exponent),
    }


def build_numpy_rotary_tables(
    seq_len: int,
    head_dim: int,
    theta: float = 10000.0,
) -> tuple[np.ndarray, np.ndarray]:
    inv_freq = 1.0 / np.power(
        theta,
        np.arange(0, head_dim, 2, dtype=np.float32) / float(head_dim),
    )
    positions = np.arange(seq_len, dtype=np.float32)
    freqs = np.outer(positions, inv_freq)
    cos = np.cos(freqs).astype(np.float32)
    sin = np.sin(freqs).astype(np.float32)
    return cos, sin


def load_parquet_pairs(
    glob_pattern: Path,
    max_samples: int | None = None,
    skip_samples: int = 0,
    source_key: str = "text_en",
    target_key: str = "text",
) -> list[tuple[str, str]]:
    import pyarrow.parquet as pq

    files = sorted(glob_pattern.parent.glob(glob_pattern.name))
    if not files:
        raise FileNotFoundError(f"Nenhum Parquet encontrado em: {glob_pattern}")

    pairs: list[tuple[str, str]] = []
    valid_seen = 0
    for parquet_path in files:
        pf = pq.ParquetFile(parquet_path)
        for batch in pf.iter_batches(batch_size=8192, columns=[source_key, target_key]):
            sources = batch.column(source_key).to_pylist()
            targets = batch.column(target_key).to_pylist()
            for source, target in zip(sources, targets):
                if not isinstance(source, str) or not isinstance(target, str):
                    continue
                source = source.strip()
                target = target.strip()
                if not source or not target:
                    continue
                if valid_seen < skip_samples:
                    valid_seen += 1
                    continue
                pairs.append((source, target))
                valid_seen += 1
                if max_samples is not None and len(pairs) >= max_samples:
                    return pairs
    return pairs


def load_calibration_and_test_pairs(
    dataset_dir: Path,
    num_calib_samples: int = 200,
    num_test_samples: int = 120,
    val_skip: int = 5_000,
    seed: int = 42,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    test_all = load_parquet_pairs(dataset_dir / "validation-*.parquet", max_samples=None)
    test_sources = {s for s, _ in test_all}

    train_pool = load_parquet_pairs(
        dataset_dir / "train-*.parquet",
        max_samples=max(num_calib_samples * 4, 2_000),
        skip_samples=val_skip,
    )
    train_clean = [(s, t) for s, t in train_pool if s not in test_sources]

    rng = random.Random(seed)
    calib_pairs = rng.sample(train_clean, min(num_calib_samples, len(train_clean)))
    test_pairs = rng.sample(test_all, min(num_test_samples, len(test_all)))
    return calib_pairs, test_pairs


def build_encoder_tensors(
    src_ids: Sequence[int],
    src_len: int,
    emb_table: np.ndarray,
    mask_value: float = -20.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    src = np.full((src_len,), PAD_ID, dtype=np.int64)
    n = min(len(src_ids), src_len)
    src[:n] = src_ids[:n]
    embeds = emb_table[src][None, :, :].astype(np.float32, copy=True)
    bias = np.where(src == PAD_ID, mask_value, 0.0).astype(np.float32).reshape(1, 1, 1, src_len)
    return torch.from_numpy(embeds), torch.from_numpy(bias)


def init_empty_self_kv_cache(
    num_decoder_layers: int,
    num_kv_heads: int,
    tgt_len: int,
    head_depth: int,
) -> list[torch.Tensor]:
    past_len = tgt_len - 1
    return [
        torch.zeros((1, num_kv_heads, past_len, head_depth), dtype=torch.float32)
        for _ in range(num_decoder_layers * 2)
    ]


def update_self_kv_cache_inplace(
    past_self_kv: list[torch.Tensor],
    new_self_kv: Sequence[torch.Tensor],
    step: int,
) -> None:
    past_len = past_self_kv[0].size(2)
    if step < past_len:
        for idx in range(len(past_self_kv)):
            past_self_kv[idx][:, :, step : step + 1, :] = new_self_kv[idx]


def build_self_attn_bias(
    step: int,
    tgt_len: int,
    mask_value: float = -20.0,
) -> torch.Tensor:
    bias = np.full((1, 1, 1, tgt_len), mask_value, dtype=np.float32)
    if step > 0:
        bias[0, 0, 0, : min(step, tgt_len - 1)] = 0.0
    bias[0, 0, 0, tgt_len - 1] = 0.0
    return torch.from_numpy(bias)


def build_decoder_step_tensors(
    token_id: int,
    step: int,
    emb_table: np.ndarray,
    rope_cos_table: np.ndarray,
    rope_sin_table: np.ndarray,
    cross_attn_bias: torch.Tensor,
    past_self_kv: Sequence[torch.Tensor],
    cross_kv: Sequence[torch.Tensor],
    tgt_len: int,
    mask_value: float = -20.0,
    clone_state: bool = False,
) -> tuple[torch.Tensor, ...]:
    tok_embed = emb_table[int(token_id)].reshape(1, 1, -1).astype(np.float32, copy=True)
    cos_step = rope_cos_table[int(step)].reshape(1, 1, 1, -1).astype(np.float32, copy=True)
    sin_step = rope_sin_table[int(step)].reshape(1, 1, 1, -1).astype(np.float32, copy=True)
    self_bias = build_self_attn_bias(step, tgt_len, mask_value)
    cross_bias = cross_attn_bias.clone() if clone_state else cross_attn_bias

    num_layers = len(past_self_kv) // 2
    tensors: list[torch.Tensor] = [
        torch.from_numpy(tok_embed),
        torch.from_numpy(cos_step),
        torch.from_numpy(sin_step),
        self_bias,
        cross_bias,
    ]
    for layer_idx in range(num_layers):
        pk = past_self_kv[2 * layer_idx]
        pv = past_self_kv[2 * layer_idx + 1]
        ck = cross_kv[2 * layer_idx]
        cv = cross_kv[2 * layer_idx + 1]
        if clone_state:
            tensors.extend([pk.clone(), pv.clone(), ck.clone(), cv.clone()])
        else:
            tensors.extend([pk, pv, ck, cv])
    return tuple(tensors)


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
