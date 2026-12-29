from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from config import ExperimentConfig
from tokenizer import SubwordTokenizer, file_sha256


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
            files = sorted(p.glob("*.parquet")) if p.is_dir() else [p]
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


def load_deduplicated_splits(
    dataset_dir: Path,
    source_key: str = "text_en",
    target_key: str = "text",
    val_max_samples: int = 5_000,
    train_max_samples: int | None = None,
) -> tuple[
    list[tuple[str, str]],
    list[tuple[str, str]],
    list[tuple[str, str]],
    dict[str, int],
]:
    train_glob = dataset_dir / "train-*.parquet"
    test_glob = dataset_dir / "validation-*.parquet"

    validation_pairs, discarded_validation_pairs = load_parallel_pairs(
        train_glob,
        source_key=source_key,
        target_key=target_key,
        max_samples=val_max_samples,
        skip_samples=0,
    )
    train_pairs, discarded_train_pairs = load_parallel_pairs(
        train_glob,
        source_key=source_key,
        target_key=target_key,
        max_samples=train_max_samples,
        skip_samples=val_max_samples,
    )
    test_pairs, discarded_test_pairs = load_parallel_pairs(
        test_glob,
        source_key=source_key,
        target_key=target_key,
        max_samples=None,
    )

    test_sources = {source for source, _ in test_pairs}
    val_before = len(validation_pairs)
    validation_pairs = [(s, t) for s, t in validation_pairs if s not in test_sources]
    removed_val_overlap = val_before - len(validation_pairs)

    heldout_sources = test_sources | {source for source, _ in validation_pairs}
    train_before = len(train_pairs)
    train_pairs = [(s, t) for s, t in train_pairs if s not in heldout_sources]
    removed_train_overlap = train_before - len(train_pairs)

    train_sources = {s for s, _ in train_pairs}
    val_sources = {s for s, _ in validation_pairs}
    assert not train_sources.intersection(val_sources), "Sobreposição entre treino e validação!"
    assert not train_sources.intersection(test_sources), "Sobreposição entre treino e teste!"
    assert not val_sources.intersection(test_sources), "Sobreposição entre validação e teste!"

    summary = {
        "train_pairs": len(train_pairs),
        "discarded_train_pairs": discarded_train_pairs,
        "removed_train_overlap": removed_train_overlap,
        "validation_pairs": len(validation_pairs),
        "discarded_validation_pairs": discarded_validation_pairs,
        "removed_validation_overlap": removed_val_overlap,
        "test_pairs": len(test_pairs),
        "discarded_test_pairs": discarded_test_pairs,
    }
    return train_pairs, validation_pairs, test_pairs, summary


def encode_parallel_pairs(
    pairs: Sequence[tuple[str, str]],
    tokenizer: SubwordTokenizer,
    max_source_length: int,
    max_target_length: int,
    chunk_size: int = 32_768,
    src_out_path: Path | None = None,
    tgt_out_path: Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if max_source_length < 2 or max_target_length < 2:
        raise ValueError("max_source_length e max_target_length devem ser >= 2")

    num_pairs = len(pairs)
    dtype = np.int16 if tokenizer.vocab_size <= 32_767 else np.int32

    if src_out_path is not None and tgt_out_path is not None:
        src_out_path.parent.mkdir(parents=True, exist_ok=True)
        tgt_out_path.parent.mkdir(parents=True, exist_ok=True)
        source_tokens = np.lib.format.open_memmap(
            src_out_path,
            mode="w+",
            dtype=dtype,
            shape=(num_pairs, max_source_length),
        )
        target_tokens = np.lib.format.open_memmap(
            tgt_out_path,
            mode="w+",
            dtype=dtype,
            shape=(num_pairs, max_target_length),
        )
    else:
        source_tokens = np.empty((num_pairs, max_source_length), dtype=dtype)
        target_tokens = np.empty((num_pairs, max_target_length), dtype=dtype)

    pad_id = tokenizer.pad_id
    start_id = tokenizer.start_id
    end_id = tokenizer.end_id
    src_max_inner = max_source_length - 2
    tgt_max_inner = max_target_length - 2

    for start in range(0, num_pairs, chunk_size):
        end = min(start + chunk_size, num_pairs)
        chunk = pairs[start:end]
        src_encs = tokenizer.encode_batch_ids([s for s, _ in chunk])
        tgt_encs = tokenizer.encode_batch_ids([t for _, t in chunk])

        src_block = np.full((end - start, max_source_length), pad_id, dtype=dtype)
        tgt_block = np.full((end - start, max_target_length), pad_id, dtype=dtype)

        for offset, (s_ids, t_ids) in enumerate(zip(src_encs, tgt_encs)):
            s_slice = s_ids[:src_max_inner]
            s_len = len(s_slice)
            src_block[offset, 0] = start_id
            if s_len:
                src_block[offset, 1 : 1 + s_len] = s_slice
            src_block[offset, 1 + s_len] = end_id

            t_slice = t_ids[:tgt_max_inner]
            t_len = len(t_slice)
            tgt_block[offset, 0] = start_id
            if t_len:
                tgt_block[offset, 1 : 1 + t_len] = t_slice
            tgt_block[offset, 1 + t_len] = end_id

        source_tokens[start:end] = src_block
        target_tokens[start:end] = tgt_block

    if isinstance(source_tokens, np.memmap):
        source_tokens.flush()
    if isinstance(target_tokens, np.memmap):
        target_tokens.flush()

    return source_tokens, target_tokens


class ParallelTokenDataset(Dataset):
    def __init__(self, source_tokens: np.ndarray, target_tokens: np.ndarray):
        if source_tokens.ndim != 2 or target_tokens.ndim != 2:
            raise ValueError("Os arrays de entrada devem possuir duas dimensões")
        if len(source_tokens) != len(target_tokens):
            raise ValueError("Entradas e alvos devem possuir o mesmo número de exemplos")
        if len(source_tokens) == 0:
            raise ValueError("O dataset não pode estar vazio")
        self.source_tokens = source_tokens
        self.target_tokens = target_tokens

    def __len__(self) -> int:
        return int(len(self.source_tokens))

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        src = np.array(self.source_tokens[index], copy=True)
        tgt = np.array(self.target_tokens[index], copy=True)
        return torch.from_numpy(src), torch.from_numpy(tgt)

    def __getitems__(self, indices: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        idx = np.asarray(indices, dtype=np.int64)
        src = np.ascontiguousarray(self.source_tokens[idx])
        tgt = np.ascontiguousarray(self.target_tokens[idx])
        return torch.from_numpy(src), torch.from_numpy(tgt)


def _passthrough_collate(
    batch: tuple[torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    return batch


@dataclass
class PreparedData:
    train_source: np.ndarray
    train_target: np.ndarray
    val_source: np.ndarray
    val_target: np.ndarray
    test_source: np.ndarray
    test_target: np.ndarray
    summary: dict[str, int]
    test_pairs: list[tuple[str, str]] | None = None
    from_cache: bool = False


def _cache_files(cache_dir: Path) -> dict[str, Path]:
    return {
        "meta": cache_dir / "meta.json",
        "train_src": cache_dir / "train_src.npy",
        "train_tgt": cache_dir / "train_tgt.npy",
        "val_src": cache_dir / "val_src.npy",
        "val_tgt": cache_dir / "val_tgt.npy",
        "test_src": cache_dir / "test_src.npy",
        "test_tgt": cache_dir / "test_tgt.npy",
    }


def _cache_is_valid(files: dict[str, Path], expected_signature: dict[str, Any]) -> bool:
    if not all(path.is_file() for path in files.values()):
        return False
    try:
        meta = json.loads(files["meta"].read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return meta.get("signature") == expected_signature


def prepare_tokenized_data(
    cfg: ExperimentConfig,
    tokenizer: SubwordTokenizer,
    keep_test_pairs: bool = False,
) -> PreparedData:
    assert cfg.dataset_dir is not None
    assert cfg.tokenizer_path is not None
    assert cfg.cache_dir is not None

    signature = {
        "tokenizer_sha256": file_sha256(cfg.tokenizer_path),
        "vocab_size": tokenizer.vocab_size,
        "max_source_length": cfg.model.max_source_length,
        "max_target_length": cfg.model.max_target_length,
        "val_max_samples": cfg.data.val_max_samples,
        "train_max_samples": cfg.data.train_max_samples,
        "source_key": cfg.data.source_key,
        "target_key": cfg.data.target_key,
    }
    files = _cache_files(cfg.cache_dir)

    if cfg.data.use_cache and _cache_is_valid(files, signature):
        meta = json.loads(files["meta"].read_text(encoding="utf-8"))
        test_pairs = None
        if keep_test_pairs:
            test_pairs, _ = load_parallel_pairs(
                cfg.dataset_dir / "validation-*.parquet",
                source_key=cfg.data.source_key,
                target_key=cfg.data.target_key,
                max_samples=None,
            )
        return PreparedData(
            train_source=np.load(files["train_src"], mmap_mode="r"),
            train_target=np.load(files["train_tgt"], mmap_mode="r"),
            val_source=np.load(files["val_src"], mmap_mode="r"),
            val_target=np.load(files["val_tgt"], mmap_mode="r"),
            test_source=np.load(files["test_src"], mmap_mode="r"),
            test_target=np.load(files["test_tgt"], mmap_mode="r"),
            summary=meta["summary"],
            test_pairs=test_pairs,
            from_cache=True,
        )

    train_pairs, val_pairs, test_pairs, summary = load_deduplicated_splits(
        cfg.dataset_dir,
        source_key=cfg.data.source_key,
        target_key=cfg.data.target_key,
        val_max_samples=cfg.data.val_max_samples,
        train_max_samples=cfg.data.train_max_samples,
    )

    if cfg.data.use_cache:
        cfg.cache_dir.mkdir(parents=True, exist_ok=True)
        encode_parallel_pairs(
            train_pairs,
            tokenizer,
            cfg.model.max_source_length,
            cfg.model.max_target_length,
            chunk_size=cfg.data.encode_chunk_size,
            src_out_path=files["train_src"],
            tgt_out_path=files["train_tgt"],
        )
        encode_parallel_pairs(
            val_pairs,
            tokenizer,
            cfg.model.max_source_length,
            cfg.model.max_target_length,
            chunk_size=cfg.data.encode_chunk_size,
            src_out_path=files["val_src"],
            tgt_out_path=files["val_tgt"],
        )
        encode_parallel_pairs(
            test_pairs,
            tokenizer,
            cfg.model.max_source_length,
            cfg.model.max_target_length,
            chunk_size=cfg.data.encode_chunk_size,
            src_out_path=files["test_src"],
            tgt_out_path=files["test_tgt"],
        )
        files["meta"].write_text(
            json.dumps({"signature": signature, "summary": summary}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return PreparedData(
            train_source=np.load(files["train_src"], mmap_mode="r"),
            train_target=np.load(files["train_tgt"], mmap_mode="r"),
            val_source=np.load(files["val_src"], mmap_mode="r"),
            val_target=np.load(files["val_tgt"], mmap_mode="r"),
            test_source=np.load(files["test_src"], mmap_mode="r"),
            test_target=np.load(files["test_tgt"], mmap_mode="r"),
            summary=summary,
            test_pairs=test_pairs if keep_test_pairs else None,
            from_cache=False,
        )

    train_src, train_tgt = encode_parallel_pairs(
        train_pairs,
        tokenizer,
        cfg.model.max_source_length,
        cfg.model.max_target_length,
        chunk_size=cfg.data.encode_chunk_size,
    )
    val_src, val_tgt = encode_parallel_pairs(
        val_pairs,
        tokenizer,
        cfg.model.max_source_length,
        cfg.model.max_target_length,
        chunk_size=cfg.data.encode_chunk_size,
    )
    test_src, test_tgt = encode_parallel_pairs(
        test_pairs,
        tokenizer,
        cfg.model.max_source_length,
        cfg.model.max_target_length,
        chunk_size=cfg.data.encode_chunk_size,
    )
    return PreparedData(
        train_source=train_src,
        train_target=train_tgt,
        val_source=val_src,
        val_target=val_tgt,
        test_source=test_src,
        test_target=test_tgt,
        summary=summary,
        test_pairs=test_pairs if keep_test_pairs else None,
        from_cache=False,
    )


def create_dataloaders(
    prepared: PreparedData,
    cfg: ExperimentConfig,
    use_cuda: bool,
) -> tuple[DataLoader, DataLoader, DataLoader, dict[str, int]]:
    train_ds = ParallelTokenDataset(prepared.train_source, prepared.train_target)
    val_ds = ParallelTokenDataset(prepared.val_source, prepared.val_target)
    test_ds = ParallelTokenDataset(prepared.test_source, prepared.test_target)

    num_workers = cfg.data.num_workers
    pin_memory = cfg.data.pin_memory and use_cuda
    persistent_workers = num_workers > 0

    generator = torch.Generator()
    generator.manual_seed(cfg.train.seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.train.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        collate_fn=_passthrough_collate,
        generator=generator,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.train.eval_batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=_passthrough_collate,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.train.eval_batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=_passthrough_collate,
    )

    batch_counts = {
        "train": len(train_ds) // cfg.train.batch_size,
        "validation": math.ceil(len(val_ds) / cfg.train.eval_batch_size),
        "test": math.ceil(len(test_ds) / cfg.train.eval_batch_size),
    }
    return train_loader, val_loader, test_loader, batch_counts
