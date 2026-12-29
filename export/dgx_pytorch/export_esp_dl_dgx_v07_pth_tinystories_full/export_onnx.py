from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch

from data_utils import (
    PAD_ID,
    SAMPLE_TEST_SENTENCES,
    START_ID,
    build_decoder_tensors,
    build_encoder_tensors,
    resolve_tokenizer_path,
    save_json,
    ExportTokenizer,
)
from model_export import (
    ESP_DL_SUPPORTED_OPS,
    ExportModelConfig,
    load_export_modules,
)


def _export_single_onnx(
    module: torch.nn.Module,
    example_inputs: tuple[torch.Tensor, ...],
    output_path: Path,
    input_names: list[str],
    output_names: list[str],
    opset_version: int,
    use_dynamo: bool,
    simplify: bool,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    export_kwargs: dict[str, Any] = {
        "input_names": input_names,
        "output_names": output_names,
        "opset_version": opset_version,
    }
    if use_dynamo:
        export_kwargs["dynamo"] = True
        export_kwargs["external_data"] = False
    else:
        export_kwargs["do_constant_folding"] = True

    torch.onnx.export(module, example_inputs, str(output_path), **export_kwargs)

    if simplify:
        import onnxsim

        loaded = onnx.load(str(output_path))
        simplified, ok = onnxsim.simplify(loaded)
        if not ok:
            raise RuntimeError(f"onnxsim falhou em {output_path}")
        onnx.save(simplified, str(output_path))

    graph = onnx.load(str(output_path))
    onnx.checker.check_model(graph)


def inspect_onnx_graph(onnx_path: Path) -> dict[str, Any]:
    graph = onnx.load(str(onnx_path))
    op_counts = dict(sorted(Counter(node.op_type for node in graph.graph.node).items()))
    unsupported = sorted(op for op in op_counts if op not in ESP_DL_SUPPORTED_OPS)
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inputs = [
        {"name": item.name, "shape": list(item.shape), "type": item.type}
        for item in session.get_inputs()
    ]
    outputs = [
        {"name": item.name, "shape": list(item.shape), "type": item.type}
        for item in session.get_outputs()
    ]
    return {
        "file": onnx_path.name,
        "size_bytes": onnx_path.stat().st_size,
        "total_ops": sum(op_counts.values()),
        "op_counts": op_counts,
        "unsupported_espdl_ops": unsupported,
        "inputs": inputs,
        "outputs": outputs,
    }


def verify_onnx_parity(
    module: torch.nn.Module,
    onnx_path: Path,
    example_inputs: tuple[torch.Tensor, ...],
    input_names: list[str],
    atol: float = 1e-4,
) -> dict[str, Any]:
    with torch.inference_mode():
        pt_out = module(*example_inputs).detach().cpu().numpy()
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    feed = {
        name: tensor.detach().cpu().numpy()
        for name, tensor in zip(input_names, example_inputs)
    }
    ort_out = session.run(None, feed)[0]
    diff = np.abs(pt_out - ort_out)
    max_abs = float(diff.max())
    mean_abs = float(diff.mean())
    if not np.isfinite(ort_out).all():
        raise ValueError(f"Saída não finita no ONNX Runtime para {onnx_path}")
    if max_abs > atol:
        raise ValueError(
            f"Divergência PyTorch vs ONNX acima de {atol} em {onnx_path}: max_abs={max_abs:.6e}"
        )
    return {
        "max_abs_diff": max_abs,
        "mean_abs_diff": mean_abs,
        "output_shape": list(ort_out.shape),
        "parity_ok": True,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Exporta Encoder e DecoderStep PyTorch para ONNX FP32 compatível com ESP-DL."
    )
    parser.add_argument("--weights", type=Path, default=None)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--tokenizer-path", type=Path, default=None)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--mask-value", type=float, default=-20.0)
    parser.add_argument("--opset", type=int, default=23)
    parser.add_argument("--no-dynamo", action="store_true")
    parser.add_argument("--simplify", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    export_dir = Path(__file__).resolve().parent
    weights_path = None if args.pilot or args.weights is None else args.weights.resolve()
    if weights_path is not None and not weights_path.is_file():
        raise FileNotFoundError(f"Checkpoint não encontrado: {weights_path}")

    out_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else export_dir / "artifacts_espdl" / f"len{args.seq_len}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    encoder_mod, decoder_mod, model_cfg, meta = load_export_modules(
        weights_path=weights_path,
        src_len=args.seq_len,
        tgt_len=args.seq_len,
        mask_value=args.mask_value,
        pilot_config=ExportModelConfig(),
        pilot_seed=args.seed,
    )

    try:
        tok_path = resolve_tokenizer_path(args.tokenizer_path, export_dir)
        tok = ExportTokenizer(tok_path)
        sample_src_ids = tok.encode(SAMPLE_TEST_SENTENCES[0], max_length=args.seq_len)
    except FileNotFoundError:
        sample_src_ids = [START_ID, 10, 20, 30, 40, 3]

    enc_src, enc_bias = build_encoder_tensors(sample_src_ids, args.seq_len, args.mask_value)
    with torch.inference_mode():
        sample_enc_out = encoder_mod(enc_src, enc_bias)
    dec_inputs = build_decoder_tensors(
        [START_ID, 15, 25],
        enc_bias,
        sample_enc_out,
        step=2,
        tgt_len=args.seq_len,
    )

    enc_onnx_path = out_dir / "encoder.onnx"
    dec_onnx_path = out_dir / "decoder.onnx"
    enc_input_names = ["source_ids", "encoder_attn_bias"]
    dec_input_names = ["decoder_ids", "cross_attn_bias", "encoder_outputs", "step_idx"]

    use_dynamo = not args.no_dynamo
    _export_single_onnx(
        encoder_mod,
        (enc_src, enc_bias),
        enc_onnx_path,
        enc_input_names,
        ["encoder_outputs"],
        opset_version=args.opset,
        use_dynamo=use_dynamo,
        simplify=args.simplify,
    )
    _export_single_onnx(
        decoder_mod,
        dec_inputs,
        dec_onnx_path,
        dec_input_names,
        ["logits"],
        opset_version=args.opset,
        use_dynamo=use_dynamo,
        simplify=args.simplify,
    )

    enc_info = inspect_onnx_graph(enc_onnx_path)
    dec_info = inspect_onnx_graph(dec_onnx_path)
    enc_parity = verify_onnx_parity(encoder_mod, enc_onnx_path, (enc_src, enc_bias), enc_input_names)
    dec_parity = verify_onnx_parity(decoder_mod, dec_onnx_path, dec_inputs, dec_input_names)

    manifest = {
        "source": meta,
        "seq_len": args.seq_len,
        "mask_value": args.mask_value,
        "opset": args.opset,
        "dynamo": use_dynamo,
        "simplified": args.simplify,
        "encoder": {**enc_info, "parity_fp32": enc_parity},
        "decoder": {**dec_info, "parity_fp32": dec_parity},
    }
    manifest_path = out_dir / "onnx_manifest.json"
    save_json(manifest_path, manifest)

    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    if enc_info["unsupported_espdl_ops"] or dec_info["unsupported_espdl_ops"]:
        raise RuntimeError(
            f"Operadores fora da matriz ESP-DL encontrados: "
            f"enc={enc_info['unsupported_espdl_ops']} dec={dec_info['unsupported_espdl_ops']}"
        )
    print(f"ONNX FP32 validado e salvo em: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
