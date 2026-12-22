#!/usr/bin/env python3
"""Baixa e valida o dataset DominuZ/TinyStories-pt-BR em dataset/raw/TinyStories-pt-BR.

Equivalente em script do notebook ``dataset/download_dataset_tiny_stories_ptbr.ipynb``,
pronto para execução local, em Docker, no DGX ou no Google Colab (via terminal ou célula):

Exemplos de uso:
    python dataset/script_download_dataset_tiny_stories_ptbr.py
    python dataset/script_download_dataset_tiny_stories_ptbr.py --parquet-only
    python dataset/script_download_dataset_tiny_stories_ptbr.py --output-dir /content/dataset/raw/TinyStories-pt-BR
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
from collections import Counter
from pathlib import Path

DEFAULT_REPO_ID = "DominuZ/TinyStories-pt-BR"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "raw" / "TinyStories-pt-BR"


def count_downloaded_files(root: Path) -> int:
    """Conta arquivos completos já presentes em ``root``, ignorando ``.cache`` e ``.incomplete``."""
    if not root.exists():
        return 0
    total = 0
    stack = [root]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as entries:
                for entry in entries:
                    if entry.name == ".cache":
                        continue
                    if entry.is_dir(follow_symlinks=False):
                        stack.append(Path(entry.path))
                    elif entry.is_file(follow_symlinks=False) and not entry.name.endswith(".incomplete"):
                        total += 1
        except OSError:
            continue
    return total


def verify_dataset(dataset_dir: Path) -> dict[str, object]:
    """Inspeciona os arquivos baixados e valida a presença dos shards Parquet."""
    files = sorted(
        p for p in dataset_dir.rglob("*")
        if p.is_file() and ".cache" not in p.parts
    )
    ext_counts = Counter(p.suffix.lower() for p in files)
    top_dirs = sorted(
        p.name for p in dataset_dir.iterdir()
        if p.is_dir() and not p.name.startswith(".")
    )
    train_shards = sorted((dataset_dir / "data").glob("train-*.parquet"))
    val_shards = sorted((dataset_dir / "data").glob("validation-*.parquet"))

    print(f"\nPasta:             {dataset_dir.resolve()}")
    print(f"Subpastas:         {top_dirs}")
    print(f"Total de arquivos: {len(files)}")
    print(f"Por extensão:      {dict(ext_counts)}")
    print(f"Shards Parquet:    {len(train_shards)} train | {len(val_shards)} validation")
    print("Exemplos:         ", [str(p.relative_to(dataset_dir)) for p in files[:5]])

    if not train_shards or not val_shards:
        raise RuntimeError(
            f"Shards Parquet esperados não encontrados em {dataset_dir / 'data'} "
            f"(train={len(train_shards)}, validation={len(val_shards)})."
        )

    return {
        "dataset_dir": str(dataset_dir.resolve()),
        "top_dirs": top_dirs,
        "total_files": len(files),
        "ext_counts": dict(ext_counts),
        "train_shards": len(train_shards),
        "validation_shards": len(val_shards),
    }


def download_dataset(
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    repo_id: str = DEFAULT_REPO_ID,
    max_workers: int = 16,
    token: str | bool | None = False,
    parquet_only: bool = False,
    disable_xet: bool = False,
) -> Path:
    """Baixa o dataset do Hugging Face Hub para ``output_dir`` e valida os arquivos."""
    # IMPORTANTE: definir variáveis de ambiente ANTES de importar huggingface_hub
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    if disable_xet:
        os.environ["HF_HUB_DISABLE_XET"] = "1"

    try:
        from huggingface_hub import HfApi, snapshot_download
        from huggingface_hub.utils import disable_progress_bars
        from tqdm.auto import tqdm
    except ImportError as exc:
        raise ImportError(
            "Dependências ausentes. Instale com:\n"
            "  pip install -U huggingface_hub hf_xet tqdm brotli"
        ) from exc

    disable_progress_bars()
    dataset_dir = Path(output_dir).expanduser().resolve()
    dataset_dir.mkdir(parents=True, exist_ok=True)

    auth_mode = "público (sem token)" if token is False else "autenticado (HF_TOKEN)"
    print(f"Repositório:  {repo_id} ({auth_mode})")
    print(f"Destino:      {dataset_dir}")

    allow_patterns = ["data/*.parquet"] if parquet_only else None
    repo_files = HfApi().list_repo_files(repo_id, repo_type="dataset", token=token)
    if parquet_only:
        repo_files = [f for f in repo_files if f.startswith("data/") and f.endswith(".parquet")]
    total_files = len(repo_files)
    initial_files = count_downloaded_files(dataset_dir)

    t0 = time.perf_counter()
    stop_event = threading.Event()
    pbar = tqdm(total=total_files, initial=initial_files, unit="arq", desc="Baixando dataset")

    def monitor_progress() -> None:
        while not stop_event.wait(2.0):
            current = count_downloaded_files(dataset_dir)
            if current > pbar.n:
                pbar.update(current - pbar.n)

    monitor_thread = threading.Thread(target=monitor_progress, daemon=True)
    monitor_thread.start()

    download_kwargs = {
        "repo_id": repo_id,
        "repo_type": "dataset",
        "local_dir": str(dataset_dir),
        "max_workers": max_workers,
        "allow_patterns": allow_patterns,
        "token": token,
    }

    try:
        try:
            snapshot_download(**download_kwargs)
        except TypeError as exc:
            # Contorno para incompatibilidade conhecida de httpx2 + brotli em alguns containers
            if "keyword arguments" not in str(exc):
                raise
            print("[Aviso] Fallback HTTP sem brotli (Accept-Encoding: gzip, deflate)...")
            snapshot_download(
                **download_kwargs,
                headers={"Accept-Encoding": "gzip, deflate"},
            )

        final_count = count_downloaded_files(dataset_dir)
        if final_count > pbar.n:
            pbar.update(final_count - pbar.n)
    finally:
        stop_event.set()
        monitor_thread.join(timeout=5)
        pbar.close()

    elapsed = time.perf_counter() - t0
    print(f"Concluído em {elapsed / 60:.1f} min ({elapsed:.1f}s) -> {dataset_dir}")
    verify_dataset(dataset_dir)
    return dataset_dir


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Baixa o dataset DominuZ/TinyStories-pt-BR do Hugging Face para uso local ou no Google Colab."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Diretório de destino (padrão: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        default=DEFAULT_REPO_ID,
        help=f"ID do dataset no Hugging Face (padrão: {DEFAULT_REPO_ID})",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=16,
        help="Número de threads paralelas de download (padrão: 16)",
    )
    parser.add_argument(
        "--parquet-only",
        action="store_true",
        help="Baixa apenas os shards data/*.parquet (ignora README/capa).",
    )
    parser.add_argument(
        "--disable-xet",
        action="store_true",
        help="Desativa o backend Xet caso trave em alguma rede/container.",
    )
    parser.add_argument(
        "--use-env-token",
        action="store_true",
        help="Usa HF_TOKEN do ambiente/cache do Hugging Face para maior rate limit.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    token: str | bool | None = None if args.use_env_token else False
    download_dataset(
        output_dir=args.output_dir,
        repo_id=args.repo_id,
        max_workers=args.max_workers,
        token=token,
        parquet_only=args.parquet_only,
        disable_xet=args.disable_xet,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
