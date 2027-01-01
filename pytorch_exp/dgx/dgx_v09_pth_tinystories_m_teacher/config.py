from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import os
from pathlib import Path
import sys
from typing import Any


def apply_gpu_from_argv(argv: list[str] | None = None) -> None:
    tokens = sys.argv[1:] if argv is None else argv
    for index, token in enumerate(tokens):
        if token == "--gpu" and index + 1 < len(tokens):
            os.environ["CUDA_VISIBLE_DEVICES"] = tokens[index + 1]
            return
        if token.startswith("--gpu="):
            os.environ["CUDA_VISIBLE_DEVICES"] = token.split("=", 1)[1]
            return


EXPERIMENT_NAME = "dgx_v09_pth_tinystories_m_teacher"
DATA_MARKER = Path("dataset/raw/TinyStories-pt-BR/data")
SHARED_TOKENIZER_REL = Path("tokenizers/bpe_bytelevel_8k_bilingual/tokenizer.json")


def find_repo_root(start: str | Path | None = None) -> Path:
    origin = Path(start).resolve() if start is not None else Path.cwd().resolve()
    for candidate in (origin, *origin.parents):
        if (candidate / DATA_MARKER).is_dir() or (candidate / SHARED_TOKENIZER_REL).is_file():
            return candidate
    raise FileNotFoundError(
        f"Raiz do repositório não encontrada a partir de {origin} (esperado: {DATA_MARKER})"
    )


def find_experiment_dir(start: str | Path | None = None) -> Path:
    if start is not None:
        return Path(start).resolve()
    return Path(__file__).resolve().parent


@dataclass
class ModelConfig:
    vocab_size: int = 8192
    d_model: int = 384
    num_encoder_layers: int = 6
    num_decoder_layers: int = 6
    ffn_units: int = 1024
    num_heads: int = 6
    num_kv_heads: int = 3
    dropout_rate: float = 0.1
    norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    use_qk_norm: bool = True
    padding_id: int = 0
    tie_weights: bool = True
    max_source_length: int = 512
    max_target_length: int = 512


@dataclass
class DataConfig:
    source_key: str = "text_en"
    target_key: str = "text"
    val_max_samples: int = 5_000
    train_max_samples: int | None = None
    encode_chunk_size: int = 32_768
    use_cache: bool = True
    num_workers: int = 4
    pin_memory: bool = True


@dataclass
class TrainConfig:
    batch_size: int = 128
    eval_batch_size: int = 128
    peak_lr: float = 8e-4
    min_lr: float = 3e-5
    warmup_steps: int = 4_000
    max_steps: int = 100_000
    eval_every_steps: int = 5_000
    log_every_steps: int = 200
    early_stopping_patience: int = 6
    adam_beta1: float = 0.9
    adam_beta2: float = 0.95
    adam_eps: float = 1e-8
    weight_decay: float = 0.05
    label_smoothing: float = 0.0
    grad_clip_norm: float | None = 1.0
    mixed_precision: str = "bfloat16"
    compile_model: bool = True
    use_tensorboard: bool = True
    max_generation_length: int = 256
    num_sample_translations: int = 10
    num_bleu_samples: int = 200
    seed: int = 42


@dataclass
class ExperimentConfig:
    experiment_name: str = EXPERIMENT_NAME
    checkpoint_subdir: str = "transformer_25.3M_6e6d_d384_gqa6x3_swiglu1024_qknorm_b128_bf16"
    gpu_id: str | None = None
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    repo_root: Path | None = None
    experiment_dir: Path | None = None
    dataset_dir: Path | None = None
    cache_dir: Path | None = None
    tokenizer_path: Path | None = None
    output_dir: Path | None = None

    def resolve_paths(self) -> "ExperimentConfig":
        self.experiment_dir = find_experiment_dir(self.experiment_dir)
        self.repo_root = find_repo_root(self.repo_root or self.experiment_dir)
        if self.dataset_dir is None:
            self.dataset_dir = self.repo_root / DATA_MARKER
        else:
            self.dataset_dir = Path(self.dataset_dir).resolve()
        if self.tokenizer_path is None:
            self.tokenizer_path = self.repo_root / SHARED_TOKENIZER_REL
        else:
            self.tokenizer_path = Path(self.tokenizer_path).resolve()
        if self.cache_dir is None:
            cache_tag = (
                f"tinystories_bpe8k_dedup_"
                f"src{self.model.max_source_length}_tgt{self.model.max_target_length}_"
                f"val{self.data.val_max_samples}_train{self.data.train_max_samples or 'all'}"
            )
            self.cache_dir = self.repo_root / "dataset" / "processed" / cache_tag
        else:
            self.cache_dir = Path(self.cache_dir).resolve()
        if self.output_dir is None:
            self.output_dir = self.experiment_dir
        else:
            self.output_dir = Path(self.output_dir).resolve()
        return self

    @property
    def checkpoint_dir(self) -> Path:
        assert self.output_dir is not None
        return self.output_dir / "checkpoints" / self.checkpoint_subdir

    @property
    def latest_checkpoint_path(self) -> Path:
        return self.checkpoint_dir / "latest.pt"

    @property
    def best_weights_path(self) -> Path:
        return self.checkpoint_dir / "best_model.pt"

    @property
    def history_path(self) -> Path:
        return self.checkpoint_dir / "history.jsonl"

    @property
    def plot_path(self) -> Path:
        return self.checkpoint_dir / "training_curves.png"

    @property
    def tensorboard_dir(self) -> Path:
        return self.checkpoint_dir / "tb_logs"

    @property
    def results_path(self) -> Path:
        assert self.output_dir is not None
        return self.output_dir / "results.json"

    def to_results_config(self) -> dict[str, Any]:
        return {
            "d_model": self.model.d_model,
            "num_encoder_layers": self.model.num_encoder_layers,
            "num_decoder_layers": self.model.num_decoder_layers,
            "ffn_units": self.model.ffn_units,
            "num_heads": self.model.num_heads,
            "num_kv_heads": self.model.num_kv_heads,
            "vocab_size": self.model.vocab_size,
            "dropout_rate": self.model.dropout_rate,
            "norm_eps": self.model.norm_eps,
            "rope_theta": self.model.rope_theta,
            "use_qk_norm": self.model.use_qk_norm,
            "tie_weights": self.model.tie_weights,
            "max_source_length": self.model.max_source_length,
            "max_target_length": self.model.max_target_length,
            "batch_size": self.train.batch_size,
            "eval_batch_size": self.train.eval_batch_size,
            "peak_lr": self.train.peak_lr,
            "min_lr": self.train.min_lr,
            "warmup_steps": self.train.warmup_steps,
            "max_steps": self.train.max_steps,
            "eval_every_steps": self.train.eval_every_steps,
            "early_stopping_patience": self.train.early_stopping_patience,
            "weight_decay": self.train.weight_decay,
            "label_smoothing": self.train.label_smoothing,
            "grad_clip_norm": self.train.grad_clip_norm,
            "mixed_precision": self.train.mixed_precision,
            "compile_model": self.train.compile_model,
            "num_bleu_samples": self.train.num_bleu_samples,
            "seed": self.train.seed,
        }

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        for key in (
            "repo_root",
            "experiment_dir",
            "dataset_dir",
            "cache_dir",
            "tokenizer_path",
            "output_dir",
        ):
            if raw[key] is not None:
                raw[key] = str(raw[key])
        return raw


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Treino PyTorch do Transformer Professor Medium GQA TinyStories EN-PTBR (v09-M)."
    )
    parser.add_argument("--experiment-name", type=str, default=EXPERIMENT_NAME)
    parser.add_argument("--gpu", type=str, default=None)
    parser.add_argument("--dataset-dir", type=Path, default=None)
    parser.add_argument("--tokenizer-path", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--no-cache", action="store_true")

    parser.add_argument("--d-model", type=int, default=384)
    parser.add_argument("--num-encoder-layers", type=int, default=6)
    parser.add_argument("--num-decoder-layers", type=int, default=6)
    parser.add_argument("--ffn-units", type=int, default=1024)
    parser.add_argument("--num-heads", type=int, default=6)
    parser.add_argument("--num-kv-heads", type=int, default=3)
    parser.add_argument("--dropout-rate", type=float, default=0.1)
    parser.add_argument("--norm-eps", type=float, default=1e-6)
    parser.add_argument("--rope-theta", type=float, default=10000.0)
    parser.add_argument("--no-qk-norm", action="store_true")
    parser.add_argument("--no-tie-weights", action="store_true")
    parser.add_argument("--max-source-length", type=int, default=512)
    parser.add_argument("--max-target-length", type=int, default=512)
    parser.add_argument("--max-generation-length", type=int, default=256)

    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--peak-lr", type=float, default=8e-4)
    parser.add_argument("--min-lr", type=float, default=3e-5)
    parser.add_argument("--warmup-steps", type=int, default=4_000)
    parser.add_argument("--max-steps", type=int, default=100_000)
    parser.add_argument("--eval-every", type=int, default=5_000)
    parser.add_argument("--log-every", type=int, default=200)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--grad-clip-norm", type=float, default=1.0)
    parser.add_argument(
        "--precision",
        type=str,
        choices=("bfloat16", "float32"),
        default="bfloat16",
    )
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--no-tensorboard", action="store_true")
    parser.add_argument("--num-workers", type=int, default=4)

    parser.add_argument("--val-max-samples", type=int, default=5_000)
    parser.add_argument("--train-max-samples", type=int, default=None)
    parser.add_argument("--num-sample-translations", type=int, default=10)
    parser.add_argument("--num-bleu-samples", type=int, default=200)
    parser.add_argument("--skip-test", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def config_from_args(args: argparse.Namespace) -> ExperimentConfig:
    train_max = None if args.train_max_samples in (None, 0) else args.train_max_samples
    grad_clip = None if args.grad_clip_norm is not None and args.grad_clip_norm <= 0 else args.grad_clip_norm
    cfg = ExperimentConfig(
        experiment_name=args.experiment_name,
        gpu_id=args.gpu,
        dataset_dir=args.dataset_dir,
        tokenizer_path=args.tokenizer_path,
        cache_dir=args.cache_dir,
        output_dir=args.output_dir,
        model=ModelConfig(
            d_model=args.d_model,
            num_encoder_layers=args.num_encoder_layers,
            num_decoder_layers=args.num_decoder_layers,
            ffn_units=args.ffn_units,
            num_heads=args.num_heads,
            num_kv_heads=args.num_kv_heads,
            dropout_rate=args.dropout_rate,
            norm_eps=args.norm_eps,
            rope_theta=args.rope_theta,
            use_qk_norm=not args.no_qk_norm,
            tie_weights=not args.no_tie_weights,
            max_source_length=args.max_source_length,
            max_target_length=args.max_target_length,
        ),
        data=DataConfig(
            val_max_samples=args.val_max_samples,
            train_max_samples=train_max,
            use_cache=not args.no_cache,
            num_workers=args.num_workers,
        ),
        train=TrainConfig(
            batch_size=args.batch_size,
            eval_batch_size=args.eval_batch_size,
            peak_lr=args.peak_lr,
            min_lr=args.min_lr,
            warmup_steps=args.warmup_steps,
            max_steps=args.max_steps,
            eval_every_steps=args.eval_every,
            log_every_steps=args.log_every,
            early_stopping_patience=args.patience,
            weight_decay=args.weight_decay,
            label_smoothing=args.label_smoothing,
            grad_clip_norm=grad_clip,
            mixed_precision=args.precision,
            compile_model=not args.no_compile,
            use_tensorboard=not args.no_tensorboard,
            max_generation_length=args.max_generation_length,
            num_sample_translations=args.num_sample_translations,
            num_bleu_samples=args.num_bleu_samples,
            seed=args.seed,
        ),
    )
    return cfg.resolve_paths()
