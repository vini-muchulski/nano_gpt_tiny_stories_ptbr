from __future__ import annotations

import json
import os
from importlib.metadata import version
from typing import Any

from config import (
    ExperimentConfig,
    apply_gpu_from_argv,
    build_arg_parser,
    config_from_args,
)

if __name__ == "__main__":
    apply_gpu_from_argv()

import torch

from data import create_dataloaders, prepare_tokenized_data
from engine import (
    resolve_device_and_amp,
    save_training_plot,
    set_global_seeds,
    train_model,
)
from evaluate import (
    compute_corpus_metrics,
    evaluate_test_and_save_results,
    generate_sample_translations,
    save_generation_metrics_to_results,
)
from model import Transformer
from tokenizer import SubwordTokenizer


def print_environment_summary(
    cfg: ExperimentConfig,
    device: torch.device,
    use_bf16: bool,
) -> None:
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"PyTorch:     {torch.__version__}")
    print(f"tokenizers:  {version('tokenizers')}")
    print(f"Device:      {device} ({gpu_name})")
    print(f"Precision:   {'bfloat16' if use_bf16 else 'float32'} | torch.compile: {cfg.train.compile_model and device.type == 'cuda'}")
    print(
        f"Modelo:      {cfg.model.num_encoder_layers}E/{cfg.model.num_decoder_layers}D | "
        f"d={cfg.model.d_model} | H={cfg.model.num_heads} (kv={cfg.model.num_kv_heads}) | "
        f"SwiGLU={cfg.model.ffn_units} | QK-Norm={cfg.model.use_qk_norm} | dropout={cfg.model.dropout_rate}"
    )
    print(
        f"Otimização:  AdamW(wd={cfg.train.weight_decay}) | "
        f"Cosine({cfg.train.peak_lr:.1e}->{cfg.train.min_lr:.1e}, warmup={cfg.train.warmup_steps}, max={cfg.train.max_steps:,}) | "
        f"label_smoothing={cfg.train.label_smoothing} | grad_clip={cfg.train.grad_clip_norm}"
    )
    print(f"Dataset:     {cfg.dataset_dir}")
    print(f"Cache:       {cfg.cache_dir} (ativo={cfg.data.use_cache})")
    print(f"Tokenizer:   {cfg.tokenizer_path}")
    print(f"Checkpoints: {cfg.checkpoint_dir}")
    print(f"TensorBoard: {cfg.tensorboard_dir} (ativo={cfg.train.use_tensorboard})")


def run_experiment(
    cfg: ExperimentConfig,
    skip_test: bool = False,
    show_plot: bool = False,
) -> dict[str, Any]:
    cfg.resolve_paths()
    set_global_seeds(cfg.train.seed)
    device, use_bf16 = resolve_device_and_amp(cfg)
    print_environment_summary(cfg, device, use_bf16)

    assert cfg.tokenizer_path is not None
    tokenizer = SubwordTokenizer.load(cfg.tokenizer_path)
    cfg.model.vocab_size = tokenizer.vocab_size
    cfg.model.padding_id = tokenizer.pad_id
    print("Tokenizador:", json.dumps(tokenizer.summary()))

    prepared = prepare_tokenized_data(cfg, tokenizer, keep_test_pairs=not skip_test)
    print(
        f"Splits ({'cache memmap' if prepared.from_cache else 'tokenizado agora'}):",
        json.dumps(prepared.summary, ensure_ascii=False),
    )

    train_loader, val_loader, test_loader, batch_counts = create_dataloaders(
        prepared,
        cfg,
        use_cuda=(device.type == "cuda"),
    )
    print(f"Batches: {json.dumps(batch_counts)}")

    model = Transformer(cfg.model).to(device)
    if cfg.model.tie_weights:
        assert model.encoder.embedding is model.decoder.embedding
        assert model.output_projection.weight is model.encoder.embedding.weight
    print(f"Parâmetros: {model.count_parameters():,} | Weight tying (3-way): {cfg.model.tie_weights}")

    train_summary = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        cfg=cfg,
        device=device,
        use_bf16=use_bf16,
        train_batch_count=batch_counts["train"],
    )

    save_training_plot(
        train_summary["history"],
        best_step=train_summary["best_step"],
        plot_path=cfg.plot_path,
        show=show_plot,
    )

    results = None
    if not skip_test:
        best_model, results = evaluate_test_and_save_results(
            cfg=cfg,
            test_loader=test_loader,
            test_batch_count=batch_counts["test"],
            train_batch_count=batch_counts["train"],
            data_summary=prepared.summary,
            steps_ran=train_summary["steps_ran"],
            device=device,
            use_bf16=use_bf16,
        )
        if prepared.test_pairs and max(cfg.train.num_sample_translations, cfg.train.num_bleu_samples) > 0:
            samples = generate_sample_translations(
                best_model,
                prepared.test_pairs,
                tokenizer,
                cfg,
                device,
                print_limit=cfg.train.num_sample_translations,
            )
            corpus_scores = compute_corpus_metrics(samples)
            if corpus_scores is not None:
                save_generation_metrics_to_results(cfg.results_path, corpus_scores)
                print("\nMétricas de geração:", json.dumps(corpus_scores, indent=2))

    return {
        "train_summary": train_summary,
        "results": results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    cfg = config_from_args(args)
    run_experiment(cfg, skip_test=args.skip_test, show_plot=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
