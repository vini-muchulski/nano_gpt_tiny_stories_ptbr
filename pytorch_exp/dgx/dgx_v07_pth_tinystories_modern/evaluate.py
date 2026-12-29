from __future__ import annotations

import argparse
import json
import math
import os
import random
from pathlib import Path
from typing import Any, Sequence

from config import (
    ExperimentConfig,
    apply_gpu_from_argv,
    build_arg_parser,
    config_from_args,
)

if __name__ == "__main__":
    apply_gpu_from_argv()

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from data import create_dataloaders, load_parallel_pairs, prepare_tokenized_data
from engine import (
    evaluate_loader,
    load_model_from_best_weights,
    resolve_device_and_amp,
    set_global_seeds,
)
from model import Transformer, translate_greedy
from tokenizer import SubwordTokenizer


def evaluate_test_and_save_results(
    cfg: ExperimentConfig,
    test_loader: DataLoader,
    test_batch_count: int,
    train_batch_count: int,
    data_summary: dict[str, int],
    steps_ran: int,
    device: torch.device,
    use_bf16: bool,
) -> tuple[Transformer, dict[str, Any]]:
    if not cfg.best_weights_path.is_file():
        raise FileNotFoundError(f"Melhores pesos não encontrados: {cfg.best_weights_path}")

    model, payload = load_model_from_best_weights(cfg.best_weights_path, device=device)
    best_step = int(payload["step"])
    best_validation_loss = float(payload["best_validation_loss"])
    print(f"Melhores pesos restaurados: {cfg.best_weights_path} (step {best_step:,})")

    test_loss, test_accuracy, _ = evaluate_loader(
        model,
        test_loader,
        device=device,
        use_bf16=use_bf16,
        padding_id=cfg.model.padding_id,
        desc="Avaliação final [Teste completo]",
        total_batches=test_batch_count,
    )
    test_perplexity = math.exp(test_loss)

    results = {
        "experiment": cfg.experiment_name,
        "framework": f"pytorch {torch.__version__}",
        "params": model.count_parameters(),
        "best_weights_file": cfg.best_weights_path.name,
        "tokenizer_type": "bpe_bytelevel_8k_bilingual",
        "config": cfg.to_results_config(),
        "training": {
            "steps_per_epoch_equiv": train_batch_count,
            "steps_ran": int(steps_ran),
            "best_step": best_step,
            "epochs_equiv_ran": round(steps_ran / max(train_batch_count, 1), 2),
        },
        "splits": data_summary,
        "best_validation_loss": best_validation_loss,
        "test_loss": round(test_loss, 4),
        "test_perplexity": round(test_perplexity, 4),
        "test_accuracy": round(test_accuracy, 4),
    }

    cfg.results_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.results_path.write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(results, ensure_ascii=False, indent=2))
    print(f"Resultados salvos em: {cfg.results_path}")
    return model, results


def generate_sample_translations(
    model: Transformer,
    test_pairs: Sequence[tuple[str, str]],
    tokenizer: SubwordTokenizer,
    cfg: ExperimentConfig,
    device: torch.device,
    num_samples: int | None = None,
    print_limit: int | None = None,
) -> list[dict[str, str]]:
    count = num_samples if num_samples is not None else max(
        cfg.train.num_sample_translations,
        cfg.train.num_bleu_samples,
    )
    count = min(count, len(test_pairs))
    if count <= 0:
        return []

    to_print = count if print_limit is None else min(print_limit, count)
    sampled = random.Random(cfg.train.seed).sample(list(test_pairs), count)
    outputs: list[dict[str, str]] = []
    iterator = tqdm(sampled, desc=f"Traduções greedy ({count} amostras)", unit="frase") if count > 20 else sampled
    for index, (source, reference) in enumerate(iterator, start=1):
        prediction = translate_greedy(
            model,
            source,
            tokenizer,
            max_source_length=cfg.model.max_source_length,
            max_target_length=cfg.train.max_generation_length,
            device=device,
        )
        outputs.append(
            {
                "source": source,
                "reference": reference,
                "prediction": prediction,
            }
        )
        if index <= to_print:
            print(f"\nEXEMPLO {index}")
            print(f"INGLÊS\n{source}")
            print(f"REFERÊNCIA\n{reference}")
            print(f"PREDIÇÃO\n{prediction}")
    return outputs


def compute_corpus_metrics(
    samples: Sequence[dict[str, str]],
) -> dict[str, Any] | None:
    if not samples:
        return None
    try:
        import sacrebleu
    except ImportError:
        return None
    hyps = [item["prediction"] for item in samples]
    refs = [[item["reference"] for item in samples]]
    bleu = sacrebleu.corpus_bleu(hyps, refs).score
    chrf = sacrebleu.corpus_chrf(hyps, refs).score
    return {
        "num_samples": len(samples),
        "bleu": round(float(bleu), 2),
        "chrf": round(float(chrf), 2),
    }


def save_generation_metrics_to_results(
    results_path: Path,
    metrics: dict[str, Any] | None,
) -> None:
    if metrics is None or not results_path.is_file():
        return
    data = json.loads(results_path.read_text(encoding="utf-8"))
    data["generation_metrics"] = metrics
    results_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser: argparse.ArgumentParser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    cfg = config_from_args(args)
    set_global_seeds(cfg.train.seed)
    device, use_bf16 = resolve_device_and_amp(cfg)

    assert cfg.tokenizer_path is not None
    assert cfg.dataset_dir is not None
    tokenizer = SubwordTokenizer.load(cfg.tokenizer_path)
    cfg.model.vocab_size = tokenizer.vocab_size
    cfg.model.padding_id = tokenizer.pad_id

    prepared = prepare_tokenized_data(cfg, tokenizer, keep_test_pairs=True)
    _, _, test_loader, batch_counts = create_dataloaders(
        prepared,
        cfg,
        use_cuda=(device.type == "cuda"),
    )

    steps_ran = 0
    if cfg.latest_checkpoint_path.is_file():
        ckpt = torch.load(cfg.latest_checkpoint_path, map_location="cpu", weights_only=False)
        steps_ran = int(ckpt.get("step", 0))
    elif cfg.best_weights_path.is_file():
        best_payload = torch.load(cfg.best_weights_path, map_location="cpu", weights_only=False)
        steps_ran = int(best_payload.get("step", 0))

    model, _ = evaluate_test_and_save_results(
        cfg=cfg,
        test_loader=test_loader,
        test_batch_count=batch_counts["test"],
        train_batch_count=batch_counts["train"],
        data_summary=prepared.summary,
        steps_ran=steps_ran,
        device=device,
        use_bf16=use_bf16,
    )

    test_pairs = prepared.test_pairs
    if test_pairs is None:
        test_pairs, _ = load_parallel_pairs(
            cfg.dataset_dir / "validation-*.parquet",
            source_key=cfg.data.source_key,
            target_key=cfg.data.target_key,
        )
    samples = generate_sample_translations(
        model,
        test_pairs,
        tokenizer,
        cfg,
        device,
        print_limit=cfg.train.num_sample_translations,
    )
    corpus_scores = compute_corpus_metrics(samples)
    if corpus_scores is not None:
        save_generation_metrics_to_results(cfg.results_path, corpus_scores)
        print("\nMétricas de geração:", json.dumps(corpus_scores, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
