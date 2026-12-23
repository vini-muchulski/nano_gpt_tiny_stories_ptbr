#!/usr/bin/env python3
"""Treinamento em script CLI do Transformer TinyStories EN-PTBR (colab_06, d=128 + Weight Tying).

Adaptado para rodar no Google Colab (T4 / L4 / A100 / H100) ou localmente sem depender de Jupyter:
- Auto-detecta GPU, precisão (BF16 vs. FP32 na T4), batch e RAM de CPU.
- Mostra progresso contínuo, velocidade (step/s), tempo decorrido e ETA (quanto falta).
- Salva checkpoints, pesos, history.json e gráfico incrementalmente (compatível com Google Drive)
  e retoma automaticamente do último step em caso de desconexão do Colab.

Exemplo no Google Colab:
    !python -u /content/nano_gpt_tiny_stories_ptbr/tensorflow_exp/colab/colab_06_translate_tinystories_2M_expanded_model/train.py \
        --output-dir /content/drive/MyDrive/nano_gpt_runs/colab_06
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
from importlib.metadata import version
from pathlib import Path

# Silencia INFO/WARNING do XLA/ptxas e local_rendezvous ANTES de importar TensorFlow
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

# Evita que a pasta local `tokenizers/` sombreie o pacote `tokenizers` do pip
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path = [p for p in sys.path if Path(p or ".").resolve() != SCRIPT_DIR]
try:
    import tokenizers as _hf_tokenizers  # noqa: F401
except ImportError as exc:
    raise ImportError(
        "Pacote 'tokenizers' não instalado. Rode:\n"
        '  pip install -q "tokenizers<1.0.0" tqdm matplotlib pyarrow'
    ) from exc
sys.path.insert(0, str(SCRIPT_DIR))

import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402

from model import (  # noqa: E402
    MaskedTokenAccuracy,
    SubwordTokenizer,
    Transformer,
    TransformerLearningRateSchedule,
    create_translation_dataset,
    encode_parallel_pairs,
    load_parallel_pairs,
    masked_loss,
    translate_greedy,
)
from utils import (  # noqa: E402
    ProgressTracker,
    detect_hardware_profile,
    format_duration,
    hardware_profile_to_dict,
    load_history,
    resolve_paths,
    save_history_and_plot,
    set_global_seeds,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Treina o Transformer EN-PTBR (d=128, Weight Tying) com progresso/ETA e retomada automática."
    )
    parser.add_argument("--experiment-name", type=str, default="colab_06_translate_tinystories_2M_expanded_model")
    parser.add_argument("--output-dir", type=Path, default=None, help="Pasta para checkpoints, plots e results.json (ex.: Google Drive).")
    parser.add_argument("--dataset-dir", type=Path, default=None, help="Pasta com os Parquets (padrão: detecção automática).")
    parser.add_argument("--tokenizer-path", type=Path, default=None, help="Caminho para tokenizer.json (padrão: detecção automática).")

    # Arquitetura (Sweet Spot ESP32-S3: 1.719.296 params)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--ffn-units", type=int, default=256)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--dropout-rate", type=float, default=0.1)
    parser.add_argument("--no-tie-weights", action="store_true", help="Desativa 3-way Weight Tying.")
    parser.add_argument("--max-source-length", type=int, default=512)
    parser.add_argument("--max-target-length", type=int, default=512)
    parser.add_argument("--max-generation-length", type=int, default=256)

    # Treinamento & hardware (None = auto-detectado conforme GPU/RAM do Colab)
    parser.add_argument("--batch-size", type=int, default=None, help="Batch de treino (padrão: auto pela GPU).")
    parser.add_argument("--eval-batch-size", type=int, default=None, help="Batch de validação/teste (padrão: auto pela GPU).")
    parser.add_argument(
        "--precision",
        type=str,
        choices=("auto", "mixed_bfloat16", "float32"),
        default="auto",
        help="Política de precisão (padrão: auto -> BF16 em Ampere/L4/A100/H100, FP32 em T4/CPU).",
    )
    parser.add_argument("--no-xla", action="store_true", help="Desativa XLA jit_compile=True.")
    parser.add_argument("--warmup-steps", type=int, default=2000)
    parser.add_argument("--max-steps", type=int, default=200_000)
    parser.add_argument("--eval-every", type=int, default=5_000, help="Intervalo em steps para validação e checkpoint.")
    parser.add_argument("--log-every", type=int, default=250, help="Intervalo em steps para imprimir progresso e ETA.")
    parser.add_argument("--patience", type=int, default=6, help="Avaliações consecutivas sem melhora para early stopping.")

    # Dataset (Opção B)
    parser.add_argument("--val-max-samples", type=int, default=5_000)
    parser.add_argument(
        "--train-max-samples",
        type=int,
        default=None,
        help="Limite de amostras de treino (padrão: auto pela RAM; passe 0 para forçar todos os 2,1M pares).",
    )
    parser.add_argument("--num-sample-translations", type=int, default=10)
    parser.add_argument("--skip-test", action="store_true", help="Pula avaliação final no teste completo.")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    tie_weights = not args.no_tie_weights

    # 1. Hardware, precisão e caminhos
    hw = detect_hardware_profile(tf)
    precision = hw.recommended_precision if args.precision == "auto" else args.precision
    batch_size = args.batch_size if args.batch_size is not None else hw.recommended_batch_size
    eval_batch_size = args.eval_batch_size if args.eval_batch_size is not None else hw.recommended_eval_batch_size
    jit_compile = False if args.no_xla else hw.recommended_jit_compile

    if args.train_max_samples is None:
        train_max_samples = hw.recommended_train_max_samples
    elif args.train_max_samples <= 0:
        train_max_samples = None
    else:
        train_max_samples = args.train_max_samples

    tf.keras.mixed_precision.set_global_policy(precision)
    set_global_seeds(args.seed, tf)

    paths = resolve_paths(
        SCRIPT_DIR,
        output_dir=args.output_dir,
        dataset_dir=args.dataset_dir,
        tokenizer_path=args.tokenizer_path,
    )

    print("=" * 90, flush=True)
    print(f"Experimento:  {args.experiment_name}", flush=True)
    print(f"TensorFlow:   {tf.__version__} | tokenizers: {version('tokenizers')}", flush=True)
    print(
        f"Hardware:     {hw.gpu_name} (CC={hw.compute_capability}) | "
        f"CPU RAM={hw.cpu_ram_gb} GB | Colab={hw.in_colab}",
        flush=True,
    )
    print(
        f"Execução:     precision={precision} | XLA={jit_compile} | "
        f"B={batch_size} | eval_B={eval_batch_size} | max_steps={args.max_steps:,} | eval_every={args.eval_every:,}",
        flush=True,
    )
    print(
        f"Arquitetura:  d={args.d_model}, L={args.num_layers}, H={args.num_heads}, "
        f"FFN={args.ffn_units}, tie_weights={tie_weights}, max_len={args.max_source_length}",
        flush=True,
    )
    print(f"Dataset:      {paths['dataset_dir']}", flush=True)
    print(f"Tokenizer:    {paths['tokenizer_path']}", flush=True)
    print(f"Saída/Ckpts:  {paths['output_dir']}", flush=True)
    for note in hw.notes:
        print(f"[Info] {note}", flush=True)
    print("=" * 90, flush=True)

    # 2. Carregamento e deduplicação estrita (Opção B — zero vazamento)
    t_data = time.perf_counter()
    train_glob = paths["dataset_dir"] / "train-*.parquet"
    test_glob = paths["dataset_dir"] / "validation-*.parquet"

    print("\n[1/5] Carregando e deduplicando splits (Opção B)...", flush=True)
    validation_pairs, discarded_val = load_parallel_pairs(
        train_glob, max_samples=args.val_max_samples, skip_samples=0
    )
    train_pairs, discarded_train = load_parallel_pairs(
        train_glob, max_samples=train_max_samples, skip_samples=args.val_max_samples
    )
    test_pairs, discarded_test = load_parallel_pairs(test_glob, max_samples=None)

    test_sources = {s for s, _ in test_pairs}
    val_before = len(validation_pairs)
    validation_pairs = [(s, t) for s, t in validation_pairs if s not in test_sources]
    removed_val_overlap = val_before - len(validation_pairs)

    heldout_sources = test_sources | {s for s, _ in validation_pairs}
    train_before = len(train_pairs)
    train_pairs = [(s, t) for s, t in train_pairs if s not in heldout_sources]
    removed_train_overlap = train_before - len(train_pairs)

    train_sources = {s for s, _ in train_pairs}
    val_sources = {s for s, _ in validation_pairs}
    assert not train_sources.intersection(val_sources), "Sobreposição entre treino e validação!"
    assert not train_sources.intersection(test_sources), "Sobreposição entre treino e teste!"
    assert not val_sources.intersection(test_sources), "Sobreposição entre validação e teste!"
    del train_sources, val_sources, test_sources, heldout_sources

    data_summary = {
        "train_pairs": len(train_pairs),
        "discarded_train_pairs": discarded_train,
        "removed_train_overlap": removed_train_overlap,
        "validation_pairs": len(validation_pairs),
        "discarded_validation_pairs": discarded_val,
        "removed_validation_overlap": removed_val_overlap,
        "test_pairs": len(test_pairs),
        "discarded_test_pairs": discarded_test,
    }
    print(
        f"  Splits prontos em {format_duration(time.perf_counter() - t_data)}: "
        f"train={len(train_pairs):,} | val={len(validation_pairs):,} | test={len(test_pairs):,}",
        flush=True,
    )

    # 3. Tokenização em int16 + liberação das strings brutas
    print("\n[2/5] Carregando tokenizador e codificando sequências...", flush=True)
    t_tok = time.perf_counter()
    source_tokenizer = SubwordTokenizer.load(paths["tokenizer_path"])
    target_tokenizer = SubwordTokenizer.load(paths["tokenizer_path"])
    assert source_tokenizer.pad_id == target_tokenizer.pad_id

    train_src, train_tgt = encode_parallel_pairs(
        train_pairs, source_tokenizer, target_tokenizer, args.max_source_length, args.max_target_length
    )
    val_src, val_tgt = encode_parallel_pairs(
        validation_pairs, source_tokenizer, target_tokenizer, args.max_source_length, args.max_target_length
    )
    test_src, test_tgt = encode_parallel_pairs(
        test_pairs, source_tokenizer, target_tokenizer, args.max_source_length, args.max_target_length
    )
    del train_pairs, validation_pairs
    gc.collect()

    train_mem_gb = (train_src.nbytes + train_tgt.nbytes) / 1e9
    print(
        f"  Tokenização concluída em {format_duration(time.perf_counter() - t_tok)} | "
        f"vocab={source_tokenizer.vocab_size:,} | train={train_src.shape} ({train_src.dtype}, {train_mem_gb:.2f} GB)",
        flush=True,
    )

    train_dataset = create_translation_dataset(
        train_src,
        train_tgt,
        batch_size=batch_size,
        training=True,
        seed=args.seed,
        drop_remainder=True,
    )
    validation_dataset = create_translation_dataset(
        val_src, val_tgt, batch_size=eval_batch_size, training=False
    )
    test_dataset = create_translation_dataset(
        test_src, test_tgt, batch_size=eval_batch_size, training=False
    )

    train_batch_count = len(train_src) // batch_size
    val_batch_count = math.ceil(len(val_src) / eval_batch_size)
    test_batch_count = math.ceil(len(test_src) / eval_batch_size)
    print(
        f"  Batches/época equiv.: train={train_batch_count:,} | val={val_batch_count} | test={test_batch_count}",
        flush=True,
    )

    # 4. Construção do modelo, otimizador e checkpointing resiliente
    print("\n[3/5] Construindo modelo e verificando checkpoints...", flush=True)
    tf.keras.backend.clear_session()
    transformer = Transformer(
        source_vocab_size=source_tokenizer.vocab_size,
        target_vocab_size=target_tokenizer.vocab_size,
        d_model=args.d_model,
        num_layers=args.num_layers,
        ffn_units=args.ffn_units,
        num_heads=args.num_heads,
        dropout_rate=args.dropout_rate,
        padding_id=source_tokenizer.pad_id,
        tie_weights=tie_weights,
    )
    sample_src, sample_tgt = next(iter(train_dataset))
    sample_logits = transformer(sample_src[:2], sample_tgt[:2, :-1], training=False)
    expected_shape = (2, args.max_target_length - 1, target_tokenizer.vocab_size)
    if tuple(sample_logits.shape) != expected_shape:
        raise ValueError(f"Shape inválido: {sample_logits.shape}, esperado: {expected_shape}")
    if tie_weights:
        assert transformer.encoder.embedding is transformer.decoder.embedding
        assert transformer.output_projection.embedding_layer is transformer.encoder.embedding

    learning_rate = TransformerLearningRateSchedule(d_model=args.d_model, warmup_steps=args.warmup_steps)
    optimizer = tf.keras.optimizers.Adam(
        learning_rate=learning_rate, beta_1=0.9, beta_2=0.98, epsilon=1e-9
    )
    optimizer.build(transformer.trainable_variables)

    train_loss_metric = tf.keras.metrics.Mean(name="train_loss")
    val_loss_metric = tf.keras.metrics.Mean(name="validation_loss")
    train_acc_metric = MaskedTokenAccuracy(padding_id=target_tokenizer.pad_id, name="train_accuracy")
    val_acc_metric = MaskedTokenAccuracy(padding_id=target_tokenizer.pad_id, name="validation_accuracy")

    completed_steps = tf.Variable(0, dtype=tf.int64, trainable=False)
    best_step_var = tf.Variable(0, dtype=tf.int64, trainable=False)
    best_val_loss_var = tf.Variable(float("inf"), dtype=tf.float32, trainable=False)
    no_improve_var = tf.Variable(0, dtype=tf.int64, trainable=False)

    checkpoint = tf.train.Checkpoint(
        completed_steps=completed_steps,
        best_step=best_step_var,
        best_validation_loss=best_val_loss_var,
        evals_without_improvement=no_improve_var,
        optimizer=optimizer,
        transformer=transformer,
    )
    checkpoint_manager = tf.train.CheckpointManager(
        checkpoint, str(paths["checkpoint_dir"]), max_to_keep=1
    )

    if checkpoint_manager.latest_checkpoint:
        checkpoint.restore(checkpoint_manager.latest_checkpoint).expect_partial()
        print(
            f"  Checkpoint restaurado: {checkpoint_manager.latest_checkpoint} "
            f"(completed_steps={int(completed_steps.numpy()):,}, best_step={int(best_step_var.numpy()):,}, "
            f"best_val_loss={float(best_val_loss_var.numpy()):.4f})",
            flush=True,
        )
    else:
        print("  Nenhum checkpoint anterior encontrado. Iniciando do zero.", flush=True)

    start_step = int(completed_steps.numpy())
    best_step = int(best_step_var.numpy())
    evals_without_improvement = int(no_improve_var.numpy())
    print(f"  Parâmetros totais: {transformer.count_params():,} | Próximo step: {start_step + 1:,}/{args.max_steps:,}", flush=True)

    @tf.function(jit_compile=jit_compile, reduce_retracing=True)
    def train_step(source_inputs, targets):
        decoder_inputs = targets[:, :-1]
        expected_outputs = targets[:, 1:]
        with tf.GradientTape() as tape:
            logits = transformer(source_inputs, decoder_inputs, training=True)
            loss = masked_loss(expected_outputs, logits, padding_id=target_tokenizer.pad_id)
        gradients = tape.gradient(loss, transformer.trainable_variables)
        optimizer.apply_gradients(zip(gradients, transformer.trainable_variables))
        token_count = tf.reduce_sum(
            tf.cast(tf.not_equal(expected_outputs, target_tokenizer.pad_id), tf.float32)
        )
        train_loss_metric.update_state(loss, sample_weight=token_count)
        train_acc_metric.update_state(expected_outputs, logits)

    @tf.function(jit_compile=jit_compile, reduce_retracing=True)
    def eval_step(source_inputs, targets):
        decoder_inputs = targets[:, :-1]
        expected_outputs = targets[:, 1:]
        logits = transformer(source_inputs, decoder_inputs, training=False)
        loss = masked_loss(expected_outputs, logits, padding_id=target_tokenizer.pad_id)
        token_count = tf.reduce_sum(
            tf.cast(tf.not_equal(expected_outputs, target_tokenizer.pad_id), tf.float32)
        )
        val_loss_metric.update_state(loss, sample_weight=token_count)
        val_acc_metric.update_state(expected_outputs, logits)

    # 5. Loop de treinamento orientado a steps com progresso e ETA
    history = load_history(paths["history_path"], max_valid_step=start_step)

    if start_step < args.max_steps:
        print("\n[4/5] Iniciando treinamento (1o step compila XLA e pode levar ~30-60s)...", flush=True)
        train_iter = iter(train_dataset.repeat())
        train_loss_metric.reset_state()
        train_acc_metric.reset_state()
        tracker = ProgressTracker(start_step=start_step, max_steps=args.max_steps)
        window_t0 = time.perf_counter()

        try:
            for step in range(start_step + 1, args.max_steps + 1):
                src_batch, tgt_batch = next(train_iter)
                train_step(src_batch, tgt_batch)

                if step % args.log_every == 0 or step == args.max_steps:
                    print(
                        tracker.format_step_line(
                            step,
                            float(train_loss_metric.result().numpy()),
                            float(train_acc_metric.result().numpy()),
                        ),
                        flush=True,
                    )

                if step % args.eval_every == 0 or step == args.max_steps:
                    val_loss_metric.reset_state()
                    val_acc_metric.reset_state()
                    for val_s, val_t in validation_dataset:
                        eval_step(val_s, val_t)

                    cur_train_loss = float(train_loss_metric.result().numpy())
                    cur_train_acc = float(train_acc_metric.result().numpy())
                    cur_val_loss = float(val_loss_metric.result().numpy())
                    cur_val_acc = float(val_acc_metric.result().numpy())
                    cur_lr = float(learning_rate(tf.cast(optimizer.iterations, tf.float32)).numpy())
                    window_s = time.perf_counter() - window_t0

                    completed_steps.assign(step)
                    improved = cur_val_loss < float(best_val_loss_var.numpy())
                    if improved:
                        best_val_loss_var.assign(cur_val_loss)
                        best_step_var.assign(step)
                        best_step = step
                        evals_without_improvement = 0
                        transformer.save_weights(str(paths["best_weights_path"]))
                        status_tag = "★ novo melhor salvo!"
                    else:
                        evals_without_improvement += 1
                        status_tag = f"sem melhora ({evals_without_improvement}/{args.patience})"

                    no_improve_var.assign(evals_without_improvement)
                    ckpt_path = checkpoint_manager.save(checkpoint_number=step)

                    history["step"].append(step)
                    history["lr"].append(cur_lr)
                    history["train_loss"].append(cur_train_loss)
                    history["train_accuracy"].append(cur_train_acc)
                    history["validation_loss"].append(cur_val_loss)
                    history["validation_accuracy"].append(cur_val_acc)
                    save_history_and_plot(history, paths["history_path"], paths["plot_path"], best_step)

                    print(
                        f">>> VAL Step {step:>7,}/{args.max_steps:,} ({step / max(1, train_batch_count):4.2f} ép) | "
                        f"lr={cur_lr:.6f} | train_loss={cur_train_loss:.4f} | "
                        f"val_loss={cur_val_loss:.4f} | val_acc={cur_val_acc:.4f} | "
                        f"bloco={format_duration(window_s)} | {status_tag} ({Path(ckpt_path).name})",
                        flush=True,
                    )

                    train_loss_metric.reset_state()
                    train_acc_metric.reset_state()
                    window_t0 = time.perf_counter()

                    if evals_without_improvement >= args.patience:
                        print(
                            f"Early stopping no step {step:,}: "
                            f"{args.patience} avaliações sem melhora (melhor step: {best_step:,}).",
                            flush=True,
                        )
                        break
        except KeyboardInterrupt:
            interrupted_step = int(optimizer.iterations.numpy())
            completed_steps.assign(interrupted_step)
            ckpt_path = checkpoint_manager.save(checkpoint_number=interrupted_step)
            print(
                f"\n[Interrompido pelo usuário] Checkpoint salvo em {ckpt_path} "
                f"(step {interrupted_step:,}). Rode o mesmo comando para retomar.",
                flush=True,
            )
            return 130
    else:
        print(f"\n[4/5] Treinamento já atingiu {start_step:,}/{args.max_steps:,} steps.", flush=True)

    # 6. Avaliação final no conjunto de teste oficial completo (21.990 pares)
    if args.skip_test:
        print("\n[5/5] Avaliação final pulada (--skip-test).", flush=True)
        return 0

    print("\n[5/5] Avaliando melhor modelo no teste oficial completo...", flush=True)
    if paths["best_weights_path"].is_file():
        transformer.load_weights(str(paths["best_weights_path"]))
        print(f"  Pesos restaurados: {paths['best_weights_path']} (best_step={best_step:,})", flush=True)
    elif checkpoint_manager.latest_checkpoint:
        checkpoint.restore(checkpoint_manager.latest_checkpoint).expect_partial()
        print(f"  Checkpoint restaurado: {checkpoint_manager.latest_checkpoint}", flush=True)
    else:
        raise FileNotFoundError("Nenhum peso ou checkpoint encontrado para avaliação final.")

    val_loss_metric.reset_state()
    val_acc_metric.reset_state()
    t_test = time.perf_counter()
    for batch_idx, (src_b, tgt_b) in enumerate(test_dataset, start=1):
        eval_step(src_b, tgt_b)
        if batch_idx % 25 == 0 or batch_idx == test_batch_count:
            print(
                f"  [Teste {batch_idx:>3}/{test_batch_count}] "
                f"loss={val_loss_metric.result().numpy():.4f} | acc={val_acc_metric.result().numpy():.4f}",
                flush=True,
            )

    test_loss = float(val_loss_metric.result().numpy())
    test_acc = float(val_acc_metric.result().numpy())
    test_ppl = math.exp(test_loss)
    steps_ran_total = int(completed_steps.numpy())

    results = {
        "experiment": args.experiment_name,
        "framework": f"tensorflow {tf.__version__}",
        "hardware": hardware_profile_to_dict(hw),
        "params": int(transformer.count_params()),
        "best_weights_file": paths["best_weights_path"].name,
        "tokenizer_type": "bpe_bytelevel_8k_bilingual",
        "config": {
            "d_model": args.d_model,
            "num_layers": args.num_layers,
            "ffn_units": args.ffn_units,
            "num_heads": args.num_heads,
            "vocab_size": source_tokenizer.vocab_size,
            "tie_weights": tie_weights,
            "max_source_length": args.max_source_length,
            "max_target_length": args.max_target_length,
            "batch_size": batch_size,
            "eval_batch_size": eval_batch_size,
            "warmup_steps": args.warmup_steps,
            "max_steps": args.max_steps,
            "eval_every_steps": args.eval_every,
            "early_stopping_patience": args.patience,
            "mixed_precision": precision,
            "jit_compile": jit_compile,
            "seed": args.seed,
        },
        "training": {
            "steps_per_epoch_equiv": train_batch_count,
            "steps_ran": steps_ran_total,
            "best_step": best_step,
            "epochs_equiv_ran": round(steps_ran_total / max(1, train_batch_count), 2),
        },
        "splits": data_summary,
        "best_validation_loss": float(best_val_loss_var.numpy()),
        "test_loss": round(test_loss, 4),
        "test_perplexity": round(test_ppl, 4),
        "test_accuracy": round(test_acc, 4),
    }
    paths["results_path"].write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"\n[OK] Teste concluído em {format_duration(time.perf_counter() - t_test)} | "
        f"test_loss={test_loss:.4f} | test_ppl={test_ppl:.4f} | test_acc={test_acc:.4f}",
        flush=True,
    )
    print(f"Resultados salvos em: {paths['results_path']}", flush=True)

    # 7. Amostras qualitativas de tradução
    if args.num_sample_translations > 0:
        sample_pairs = random.Random(args.seed).sample(
            test_pairs, min(args.num_sample_translations, len(test_pairs))
        )
        blocks = []
        for idx, (src_text, ref_text) in enumerate(sample_pairs, start=1):
            pred_text = translate_greedy(
                transformer,
                src_text,
                source_tokenizer,
                target_tokenizer,
                max_source_length=args.max_source_length,
                max_target_length=args.max_generation_length,
            )
            block = (
                f"{'=' * 80}\nEXEMPLO {idx}\n"
                f"[INGLÊS]\n{src_text}\n\n"
                f"[REFERÊNCIA]\n{ref_text}\n\n"
                f"[PREDIÇÃO]\n{pred_text}\n"
            )
            blocks.append(block)
            if idx <= 3:
                print(block, flush=True)
        paths["samples_path"].write_text("\n".join(blocks), encoding="utf-8")
        print(f"Amostras de tradução salvas em: {paths['samples_path']}", flush=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
