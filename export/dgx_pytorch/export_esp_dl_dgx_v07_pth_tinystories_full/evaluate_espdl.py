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
    build_decoder_tensors,
    build_encoder_tensors,
    load_calibration_and_test_pairs,
    resolve_dataset_dir,
    resolve_tokenizer_path,
    save_json,
)
from quantize_espdl import (
    VALID_MODES,
    _build_calib_samples_from_pairs,
    quantize_onnx_component,
)


EncFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
DecFn = Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


def _make_ort_runners(enc_onnx: Path, dec_onnx: Path) -> tuple[EncFn, DecFn]:
    enc_sess = ort.InferenceSession(str(enc_onnx), providers=["CPUExecutionProvider"])
    dec_sess = ort.InferenceSession(str(dec_onnx), providers=["CPUExecutionProvider"])

    def run_enc(src: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        out = enc_sess.run(
            None,
            {"source_ids": src.numpy(), "encoder_attn_bias": bias.numpy()},
        )[0]
        return torch.from_numpy(out)

    def run_dec(
        dec_ids: torch.Tensor,
        bias: torch.Tensor,
        enc_out: torch.Tensor,
        step_idx: torch.Tensor,
    ) -> torch.Tensor:
        out = dec_sess.run(
            None,
            {
                "decoder_ids": dec_ids.numpy(),
                "cross_attn_bias": bias.numpy(),
                "encoder_outputs": enc_out.numpy(),
                "step_idx": step_idx.numpy(),
            },
        )[0]
        return torch.from_numpy(out)

    return run_enc, run_dec


def _make_ppq_runners(enc_graph: Any, dec_graph: Any, device: str) -> tuple[EncFn, DecFn]:
    from esp_ppq import TorchExecutor

    enc_exec = TorchExecutor(graph=enc_graph, device=device)
    dec_exec = TorchExecutor(graph=dec_graph, device=device)

    def run_enc(src: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        out = enc_exec.forward(inputs=[src.to(device), bias.to(device)])[0]
        return out.detach().cpu().float()

    def run_dec(
        dec_ids: torch.Tensor,
        bias: torch.Tensor,
        enc_out: torch.Tensor,
        step_idx: torch.Tensor,
    ) -> torch.Tensor:
        out = dec_exec.forward(
            inputs=[
                dec_ids.to(device),
                bias.to(device),
                enc_out.to(device),
                step_idx.to(device),
            ]
        )[0]
        return out.detach().cpu().float()

    return run_enc, run_dec


def evaluate_teacher_forced(
    run_enc: EncFn,
    run_dec: DecFn,
    pairs: list[tuple[str, str]],
    tokenizer: ExportTokenizer,
    seq_len: int,
    mask_value: float,
) -> dict[str, Any]:
    total_loss = 0.0
    total_correct = 0
    total_tokens = 0

    for src_text, tgt_text in pairs:
        src_ids = tokenizer.encode(src_text, max_length=seq_len)
        tgt_ids = tokenizer.encode(tgt_text, max_length=seq_len)
        src_tensor, bias_tensor = build_encoder_tensors(src_ids, seq_len, mask_value)
        enc_out = run_enc(src_tensor, bias_tensor)

        steps = min(len(tgt_ids) - 1, seq_len - 1)
        for step in range(steps):
            target_id = tgt_ids[step + 1]
            if target_id == PAD_ID:
                continue
            dec_inputs = build_decoder_tensors(
                tgt_ids[: step + 1],
                bias_tensor,
                enc_out,
                step=step,
                tgt_len=seq_len,
            )
            logits = run_dec(*dec_inputs).float()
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
    seq_len: int,
    mask_value: float,
) -> tuple[str, list[int]]:
    src_ids = tokenizer.encode(text, max_length=seq_len)
    src_tensor, bias_tensor = build_encoder_tensors(src_ids, seq_len, mask_value)
    enc_out = run_enc(src_tensor, bias_tensor)

    generated: list[int] = [START_ID]
    for step in range(seq_len - 1):
        dec_inputs = build_decoder_tensors(
            generated,
            bias_tensor,
            enc_out,
            step=step,
            tgt_len=seq_len,
        )
        logits = run_dec(*dec_inputs)
        next_id = int(logits[0].argmax().item())
        if next_id == END_ID:
            break
        generated.append(next_id)
    return tokenizer.decode(generated), generated[1:]


def evaluate_generation(
    run_enc: EncFn,
    run_dec: DecFn,
    pairs: list[tuple[str, str]],
    tokenizer: ExportTokenizer,
    seq_len: int,
    mask_value: float,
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
            seq_len,
            mask_value,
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
        description="Avalia ONNX FP32 vs. simulação ESP-PPQ (w8a8/w8a16/w16a16/none) no teste."
    )
    parser.add_argument("--onnx-dir", type=Path, required=True)
    parser.add_argument("--modes", nargs="+", default=["w8a16", "w8a8"], choices=VALID_MODES)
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
    parser.add_argument("--keep-emb-int16", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    export_dir = Path(__file__).resolve().parent
    onnx_dir = args.onnx_dir.resolve()
    enc_onnx = onnx_dir / "encoder.onnx"
    dec_onnx = onnx_dir / "decoder.onnx"
    onnx_manifest = json.loads((onnx_dir / "onnx_manifest.json").read_text(encoding="utf-8"))

    seq_len = int(onnx_manifest["seq_len"])
    mask_value = float(onnx_manifest["mask_value"])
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
        seq_len=seq_len,
        mask_value=mask_value,
        decoder_steps_per_sample=args.decoder_steps_per_sample,
        max_decoder_steps=args.max_decoder_steps,
        seed=args.seed,
    )

    report: dict[str, Any] = {
        "onnx_dir": str(onnx_dir),
        "seq_len": seq_len,
        "target": args.target,
        "eval_tf_samples": len(tf_pairs),
        "eval_gen_samples": len(gen_pairs),
        "variants": {},
        "sample_translations": {},
    }

    ort_enc, ort_dec = _make_ort_runners(enc_onnx, dec_onnx)
    fp32_tf = evaluate_teacher_forced(ort_enc, ort_dec, tf_pairs, tokenizer, seq_len, mask_value)
    fp32_gen = evaluate_generation(ort_enc, ort_dec, gen_pairs, tokenizer, seq_len, mask_value)
    report["variants"]["onnx_fp32"] = {
        "size_kb": round((enc_onnx.stat().st_size + dec_onnx.stat().st_size) / 1024.0, 2),
        "tf_metrics": fp32_tf,
        "gen_metrics": fp32_gen,
    }
    report["sample_translations"]["onnx_fp32"] = {
        s: translate_greedy_runner(ort_enc, ort_dec, s, tokenizer, seq_len, mask_value)[0]
        for s in SAMPLE_TEST_SENTENCES
    }

    rows: list[dict[str, Any]] = [
        {
            "variant": "onnx_fp32",
            "size_kb": report["variants"]["onnx_fp32"]["size_kb"],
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
                emb_int8_in_w8a16=not args.keep_emb_int16,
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
                emb_int8_in_w8a16=not args.keep_emb_int16,
            )
            ppq_enc, ppq_dec = _make_ppq_runners(enc_graph, dec_graph, device=args.device)
            tf_res = evaluate_teacher_forced(ppq_enc, ppq_dec, tf_pairs, tokenizer, seq_len, mask_value)
            gen_res = evaluate_generation(ppq_enc, ppq_dec, gen_pairs, tokenizer, seq_len, mask_value)
            size_kb = round((enc_meta["size_bytes"] + dec_meta["size_bytes"]) / 1024.0, 2)
            report["variants"][mode] = {
                "size_kb": size_kb,
                "tf_metrics": tf_res,
                "gen_metrics": gen_res,
            }
            report["sample_translations"][mode] = {
                s: translate_greedy_runner(ppq_enc, ppq_dec, s, tokenizer, seq_len, mask_value)[0]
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
        writer = csv.DictWriter(stream, fieldnames=["variant", "size_kb", "loss", "ppl", "acc", "bleu", "chrf"])
        writer.writeheader()
        writer.writerows(rows)

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Relatório salvo em: {onnx_dir / 'espdl_evaluation_report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
