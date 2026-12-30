from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Callable

import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F

from data_utils import (
    END_ID,
    PAD_ID,
    SAMPLE_TEST_SENTENCES,
    START_ID,
    ExportTokenizer,
    build_decoder_step_tensors,
    build_encoder_tensors,
    build_numpy_rotary_tables,
    get_decoder_input_names,
    init_empty_self_kv_cache,
    load_calibration_and_test_pairs,
    load_quantized_embedding_table_fp32,
    resolve_dataset_dir,
    resolve_tokenizer_path,
    save_json,
    update_self_kv_cache_inplace,
)
from quantize_espdl import (
    VALID_MODES,
    _build_calib_samples_from_pairs,
    quantize_onnx_component,
)


EncFn = Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, ...]]
DecFn = Callable[..., tuple[torch.Tensor, ...]]


def _make_ort_runners(
    enc_onnx: Path,
    dec_onnx: Path,
    num_decoder_layers: int,
) -> tuple[EncFn, DecFn]:
    enc_sess = ort.InferenceSession(str(enc_onnx), providers=["CPUExecutionProvider"])
    dec_sess = ort.InferenceSession(str(dec_onnx), providers=["CPUExecutionProvider"])
    dec_input_names = get_decoder_input_names(num_decoder_layers)

    def run_enc(embeds: torch.Tensor, bias: torch.Tensor) -> tuple[torch.Tensor, ...]:
        outs = enc_sess.run(
            None,
            {"encoder_embeds": embeds.numpy(), "encoder_attn_bias": bias.numpy()},
        )
        return tuple(torch.from_numpy(arr) for arr in outs)

    def run_dec(*dec_inputs: torch.Tensor) -> tuple[torch.Tensor, ...]:
        feed = {name: t.numpy() for name, t in zip(dec_input_names, dec_inputs)}
        outs = dec_sess.run(None, feed)
        return tuple(torch.from_numpy(arr) for arr in outs)

    return run_enc, run_dec


def _make_ppq_runners(enc_graph: Any, dec_graph: Any, device: str) -> tuple[EncFn, DecFn]:
    from esp_ppq import TorchExecutor

    enc_exec = TorchExecutor(graph=enc_graph, device=device)
    dec_exec = TorchExecutor(graph=dec_graph, device=device)

    def run_enc(embeds: torch.Tensor, bias: torch.Tensor) -> tuple[torch.Tensor, ...]:
        outs = enc_exec.forward(inputs=[embeds.to(device), bias.to(device)])
        return tuple(out.detach().cpu().float() for out in outs)

    def run_dec(*dec_inputs: torch.Tensor) -> tuple[torch.Tensor, ...]:
        outs = dec_exec.forward(inputs=[t.to(device) for t in dec_inputs])
        return tuple(out.detach().cpu().float() for out in outs)

    return run_enc, run_dec


def evaluate_teacher_forced(
    run_enc: EncFn,
    run_dec: DecFn,
    pairs: list[tuple[str, str]],
    tokenizer: ExportTokenizer,
    emb_table: np.ndarray,
    rope_cos_table: np.ndarray,
    rope_sin_table: np.ndarray,
    seq_len: int,
    mask_value: float,
    num_decoder_layers: int,
    num_kv_heads: int,
    head_depth: int,
) -> dict[str, Any]:
    total_loss = 0.0
    total_correct = 0
    total_tokens = 0

    for src_text, tgt_text in pairs:
        src_ids = tokenizer.encode(src_text, max_length=seq_len)
        tgt_ids = tokenizer.encode(tgt_text, max_length=seq_len)
        enc_embeds, bias_tensor = build_encoder_tensors(src_ids, seq_len, emb_table, mask_value)
        cross_kv = run_enc(enc_embeds, bias_tensor)
        past_self_kv = init_empty_self_kv_cache(
            num_decoder_layers,
            num_kv_heads,
            seq_len,
            head_depth,
        )

        steps = min(len(tgt_ids) - 1, seq_len - 1)
        for step in range(steps):
            target_id = tgt_ids[step + 1]
            dec_inputs = build_decoder_step_tensors(
                tgt_ids[step],
                step,
                emb_table,
                rope_cos_table,
                rope_sin_table,
                bias_tensor,
                past_self_kv,
                cross_kv,
                tgt_len=seq_len,
                mask_value=mask_value,
                clone_state=False,
            )
            dec_out = run_dec(*dec_inputs)
            logits = dec_out[0].float()
            update_self_kv_cache_inplace(past_self_kv, dec_out[1:], step)
            if target_id == PAD_ID:
                continue
            target_t = torch.tensor([target_id], dtype=torch.long)
            total_loss += float(F.cross_entropy(logits, target_t, reduction="sum").item())
            total_correct += int(int(logits[0].argmax().item()) == target_id)
            total_tokens += 1

    mean_loss = total_loss / max(total_tokens, 1)
    return {
        "loss": round(mean_loss, 4),
        "perplexity": round(math.exp(min(mean_loss, 50.0)), 4),
        "token_accuracy": round(total_correct / max(total_tokens, 1), 4),
        "tokens_evaluated": total_tokens,
    }


def translate_greedy_runner(
    run_enc: EncFn,
    run_dec: DecFn,
    text: str,
    tokenizer: ExportTokenizer,
    emb_table: np.ndarray,
    rope_cos_table: np.ndarray,
    rope_sin_table: np.ndarray,
    seq_len: int,
    mask_value: float,
    num_decoder_layers: int,
    num_kv_heads: int,
    head_depth: int,
) -> tuple[str, list[int]]:
    src_ids = tokenizer.encode(text, max_length=seq_len)
    enc_embeds, bias_tensor = build_encoder_tensors(src_ids, seq_len, emb_table, mask_value)
    cross_kv = run_enc(enc_embeds, bias_tensor)
    past_self_kv = init_empty_self_kv_cache(
        num_decoder_layers,
        num_kv_heads,
        seq_len,
        head_depth,
    )

    generated: list[int] = [START_ID]
    current_token = START_ID
    for step in range(seq_len - 1):
        dec_inputs = build_decoder_step_tensors(
            current_token,
            step,
            emb_table,
            rope_cos_table,
            rope_sin_table,
            bias_tensor,
            past_self_kv,
            cross_kv,
            tgt_len=seq_len,
            mask_value=mask_value,
            clone_state=False,
        )
        dec_out = run_dec(*dec_inputs)
        logits = dec_out[0]
        update_self_kv_cache_inplace(past_self_kv, dec_out[1:], step)
        next_id = int(logits[0].argmax().item())
        if next_id == END_ID:
            break
        generated.append(next_id)
        current_token = next_id
    return tokenizer.decode(generated), generated[1:]


def evaluate_generation(
    run_enc: EncFn,
    run_dec: DecFn,
    pairs: list[tuple[str, str]],
    tokenizer: ExportTokenizer,
    emb_table: np.ndarray,
    rope_cos_table: np.ndarray,
    rope_sin_table: np.ndarray,
    seq_len: int,
    mask_value: float,
    num_decoder_layers: int,
    num_kv_heads: int,
    head_depth: int,
) -> dict[str, Any]:
    hyps: list[str] = []
    refs: list[str] = []
    for src_text, ref_text in pairs:
        ref_truncated = tokenizer.decode(tokenizer.encode(ref_text, max_length=seq_len))
        pred, _ = translate_greedy_runner(
            run_enc,
            run_dec,
            src_text,
            tokenizer,
            emb_table,
            rope_cos_table,
            rope_sin_table,
            seq_len,
            mask_value,
            num_decoder_layers,
            num_kv_heads,
            head_depth,
        )
        hyps.append(pred)
        refs.append(ref_truncated)

    metrics: dict[str, Any] = {"num_samples": len(pairs)}
    try:
        import sacrebleu

        metrics["bleu"] = round(float(sacrebleu.corpus_bleu(hyps, [refs]).score), 2)
        metrics["chrf"] = round(float(sacrebleu.corpus_chrf(hyps, [refs]).score), 2)
    except ImportError:
        metrics["bleu"] = None
        metrics["chrf"] = None
    return metrics


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Avalia ONNX FP32 vs. simulação ESP-PPQ (KV-cache sem Gather/Split) no teste."
    )
    parser.add_argument("--onnx-dir", type=Path, required=True)
    parser.add_argument("--modes", nargs="+", default=["w8a8", "w8a16"], choices=VALID_MODES)
    parser.add_argument("--target", type=str, default="esp32s3")
    parser.add_argument("--calib-samples", type=int, default=128)
    parser.add_argument("--decoder-steps-per-sample", type=int, default=2)
    parser.add_argument("--max-decoder-steps", type=int, default=256)
    parser.add_argument("--eval-tf-samples", type=int, default=40)
    parser.add_argument("--eval-gen-samples", type=int, default=20)
    parser.add_argument("--device", type=str, default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--tokenizer-path", type=Path, default=None)
    parser.add_argument("--dataset-dir", type=Path, default=None)
    parser.add_argument("--encoder-dispatch-json", type=Path, default=None)
    parser.add_argument("--decoder-dispatch-json", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    export_dir = Path(__file__).resolve().parent
    onnx_dir = args.onnx_dir.resolve()
    enc_onnx = onnx_dir / "encoder.onnx"
    dec_onnx = onnx_dir / "decoder.onnx"
    emb_bin = onnx_dir / "emb_table.bin"
    emb_fp32_npy = onnx_dir / "emb_table_fp32.npy"
    onnx_manifest = json.loads((onnx_dir / "onnx_manifest.json").read_text(encoding="utf-8"))

    seq_len = int(onnx_manifest["seq_len"])
    mask_value = float(onnx_manifest["mask_value"])
    model_cfg = onnx_manifest["source"]["model_config"]
    num_decoder_layers = int(model_cfg["num_decoder_layers"])
    num_kv_heads = int(model_cfg["num_kv_heads"])
    head_depth = int(model_cfg["d_model"]) // int(model_cfg["num_heads"])
    rope_theta = float(model_cfg["rope_theta"])

    emb_table_quant, _ = load_quantized_embedding_table_fp32(emb_bin)
    emb_table_fp32 = np.load(emb_fp32_npy) if emb_fp32_npy.is_file() else emb_table_quant
    rope_cos_table, rope_sin_table = build_numpy_rotary_tables(seq_len, head_depth, rope_theta)

    tok_path = resolve_tokenizer_path(args.tokenizer_path, export_dir)
    dataset_dir = resolve_dataset_dir(args.dataset_dir, export_dir)
    tokenizer = ExportTokenizer(tok_path)

    calib_pairs, test_pairs = load_calibration_and_test_pairs(
        dataset_dir,
        num_calib_samples=args.calib_samples,
        num_test_samples=max(args.eval_tf_samples, args.eval_gen_samples),
        seed=args.seed,
    )
    tf_pairs = test_pairs[: args.eval_tf_samples]
    gen_pairs = test_pairs[: args.eval_gen_samples]

    enc_calib, dec_calib = _build_calib_samples_from_pairs(
        calib_pairs,
        tokenizer=tokenizer,
        enc_onnx_path=enc_onnx,
        dec_onnx_path=dec_onnx,
        emb_table=emb_table_quant,
        rope_cos_table=rope_cos_table,
        rope_sin_table=rope_sin_table,
        seq_len=seq_len,
        mask_value=mask_value,
        num_decoder_layers=num_decoder_layers,
        num_kv_heads=num_kv_heads,
        head_depth=head_depth,
        decoder_steps_per_sample=args.decoder_steps_per_sample,
        max_decoder_steps=args.max_decoder_steps,
        seed=args.seed,
    )

    report: dict[str, Any] = {
        "onnx_dir": str(onnx_dir),
        "kv_cache": True,
        "external_embedding": True,
        "seq_len": seq_len,
        "past_seq_len": seq_len - 1,
        "target": args.target,
        "eval_tf_samples": len(tf_pairs),
        "eval_gen_samples": len(gen_pairs),
        "variants": {},
        "sample_translations": {},
    }

    ort_enc, ort_dec = _make_ort_runners(enc_onnx, dec_onnx, num_decoder_layers)
    fp32_tf = evaluate_teacher_forced(
        ort_enc,
        ort_dec,
        tf_pairs,
        tokenizer,
        emb_table_fp32,
        rope_cos_table,
        rope_sin_table,
        seq_len,
        mask_value,
        num_decoder_layers,
        num_kv_heads,
        head_depth,
    )
    fp32_gen = evaluate_generation(
        ort_enc,
        ort_dec,
        gen_pairs,
        tokenizer,
        emb_table_fp32,
        rope_cos_table,
        rope_sin_table,
        seq_len,
        mask_value,
        num_decoder_layers,
        num_kv_heads,
        head_depth,
    )
    emb_bytes = emb_bin.stat().st_size
    fp32_size_kb = round(
        (enc_onnx.stat().st_size + dec_onnx.stat().st_size + emb_table_fp32.nbytes) / 1024.0, 2
    )
    report["variants"]["onnx_fp32"] = {
        "size_kb": fp32_size_kb,
        "tf_metrics": fp32_tf,
        "gen_metrics": fp32_gen,
    }
    report["sample_translations"]["onnx_fp32"] = {
        s: translate_greedy_runner(
            ort_enc,
            ort_dec,
            s,
            tokenizer,
            emb_table_fp32,
            rope_cos_table,
            rope_sin_table,
            seq_len,
            mask_value,
            num_decoder_layers,
            num_kv_heads,
            head_depth,
        )[0]
        for s in SAMPLE_TEST_SENTENCES
    }

    rows: list[dict[str, Any]] = [
        {
            "variant": "onnx_fp32",
            "size_kb": fp32_size_kb,
            "loss": fp32_tf["loss"],
            "ppl": fp32_tf["perplexity"],
            "acc": fp32_tf["token_accuracy"],
            "bleu": fp32_gen["bleu"],
            "chrf": fp32_gen["chrf"],
        }
    ]

    with TemporaryDirectory() as temp_dir:
        tmp_path = Path(temp_dir)
        for mode in args.modes:
            enc_graph, enc_meta = quantize_onnx_component(
                enc_onnx,
                tmp_path / f"enc_{mode}.espdl",
                enc_calib,
                target=args.target,
                quant_type=mode,
                device=args.device,
                export_test_values=False,
                dispatch_json=args.encoder_dispatch_json,
            )
            dec_graph, dec_meta = quantize_onnx_component(
                dec_onnx,
                tmp_path / f"dec_{mode}.espdl",
                dec_calib,
                target=args.target,
                quant_type=mode,
                device=args.device,
                export_test_values=False,
                dispatch_json=args.decoder_dispatch_json,
            )
            ppq_enc, ppq_dec = _make_ppq_runners(enc_graph, dec_graph, device=args.device)
            tf_res = evaluate_teacher_forced(
                ppq_enc,
                ppq_dec,
                tf_pairs,
                tokenizer,
                emb_table_quant,
                rope_cos_table,
                rope_sin_table,
                seq_len,
                mask_value,
                num_decoder_layers,
                num_kv_heads,
                head_depth,
            )
            gen_res = evaluate_generation(
                ppq_enc,
                ppq_dec,
                gen_pairs,
                tokenizer,
                emb_table_quant,
                rope_cos_table,
                rope_sin_table,
                seq_len,
                mask_value,
                num_decoder_layers,
                num_kv_heads,
                head_depth,
            )
            size_kb = round((enc_meta["size_bytes"] + dec_meta["size_bytes"] + emb_bytes) / 1024.0, 2)
            report["variants"][mode] = {
                "size_kb": size_kb,
                "tf_metrics": tf_res,
                "gen_metrics": gen_res,
            }
            report["sample_translations"][mode] = {
                s: translate_greedy_runner(
                    ppq_enc,
                    ppq_dec,
                    s,
                    tokenizer,
                    emb_table_quant,
                    rope_cos_table,
                    rope_sin_table,
                    seq_len,
                    mask_value,
                    num_decoder_layers,
                    num_kv_heads,
                    head_depth,
                )[0]
                for s in SAMPLE_TEST_SENTENCES
            }
            rows.append(
                {
                    "variant": mode,
                    "size_kb": size_kb,
                    "loss": tf_res["loss"],
                    "ppl": tf_res["perplexity"],
                    "acc": tf_res["token_accuracy"],
                    "bleu": gen_res["bleu"],
                    "chrf": gen_res["chrf"],
                }
            )

    save_json(onnx_dir / "espdl_evaluation_report.json", report)
    csv_path = onnx_dir / "espdl_evaluation_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["variant", "size_kb", "loss", "ppl", "acc", "bleu", "chrf"],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Relatório salvo em: {onnx_dir / 'espdl_evaluation_report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
