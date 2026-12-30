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
    ENCODER_INPUT_NAMES,
    PAD_ID,
    SAMPLE_TEST_SENTENCES,
    START_ID,
    ExportTokenizer,
    build_decoder_step_tensors,
    build_encoder_tensors,
    build_numpy_rotary_tables,
    get_decoder_input_names,
    get_decoder_output_names,
    get_encoder_output_names,
    init_empty_self_kv_cache,
    resolve_tokenizer_path,
    save_json,
    save_quantized_embedding_table,
    update_self_kv_cache_inplace,
)
from model_export import (
    ESP_DL_SUPPORTED_OPS,
    DecoderKVStepExportModule,
    EncoderKVExportModule,
    ExportModelConfig,
    TransformerStateContainer,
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
        pt_raw = module(*example_inputs)
    pt_outputs = (
        [tensor.detach().cpu().numpy() for tensor in pt_raw]
        if isinstance(pt_raw, (tuple, list))
        else [pt_raw.detach().cpu().numpy()]
    )
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    feed = {
        name: tensor.detach().cpu().numpy()
        for name, tensor in zip(input_names, example_inputs)
    }
    ort_outputs = session.run(None, feed)
    if len(pt_outputs) != len(ort_outputs):
        raise ValueError(
            f"Número de saídas divergente em {onnx_path}: pt={len(pt_outputs)} ort={len(ort_outputs)}"
        )

    max_abs = 0.0
    mean_diffs: list[float] = []
    shapes: list[list[int]] = []
    for pt_arr, ort_arr in zip(pt_outputs, ort_outputs):
        if not np.isfinite(ort_arr).all():
            raise ValueError(f"Saída não finita no ONNX Runtime para {onnx_path}")
        diff = np.abs(pt_arr - ort_arr)
        max_abs = max(max_abs, float(diff.max()))
        mean_diffs.append(float(diff.mean()))
        shapes.append(list(ort_arr.shape))

    if max_abs > atol:
        raise ValueError(
            f"Divergência PyTorch vs ONNX acima de {atol} em {onnx_path}: max_abs={max_abs:.6e}"
        )
    return {
        "max_abs_diff": max_abs,
        "mean_abs_diff": float(np.mean(mean_diffs)),
        "output_shapes": shapes,
        "parity_ok": True,
    }


def verify_kv_cache_equivalence(
    container: TransformerStateContainer,
    encoder_mod: EncoderKVExportModule,
    decoder_mod: DecoderKVStepExportModule,
    src_ids_padded: torch.Tensor,
    enc_embeds: torch.Tensor,
    enc_bias: torch.Tensor,
    emb_table_fp32: np.ndarray,
    rope_cos_table: np.ndarray,
    rope_sin_table: np.ndarray,
    prefix_tokens: list[int],
    seq_len: int,
    mask_value: float,
    atol: float = 1e-4,
) -> dict[str, Any]:
    cfg = container.config
    head_depth = cfg.d_model // cfg.num_heads
    dec_prefix_tensor = torch.tensor([prefix_tokens], dtype=torch.int64)
    with torch.inference_mode():
        ref_logits = container.reference_forward(
            src_ids_padded,
            enc_bias,
            dec_prefix_tensor,
            mask_value=mask_value,
        )
        cross_kv = encoder_mod(enc_embeds, enc_bias)
        past_self_kv = init_empty_self_kv_cache(
            cfg.num_decoder_layers,
            cfg.num_kv_heads,
            seq_len,
            head_depth,
        )
        step_logits: list[torch.Tensor] = []
        for step, tok in enumerate(prefix_tokens):
            dec_inputs = build_decoder_step_tensors(
                tok,
                step,
                emb_table_fp32,
                rope_cos_table,
                rope_sin_table,
                enc_bias,
                past_self_kv,
                cross_kv,
                tgt_len=seq_len,
                mask_value=mask_value,
                clone_state=False,
            )
            dec_out = decoder_mod(*dec_inputs)
            step_logits.append(dec_out[0])
            update_self_kv_cache_inplace(past_self_kv, dec_out[1:], step)

    kv_logits = torch.stack(step_logits, dim=1)
    diff = torch.abs(ref_logits - kv_logits)
    max_abs = float(diff.max().item())
    mean_abs = float(diff.mean().item())
    if max_abs > atol:
        raise ValueError(
            f"Divergência KV-cache vs full-sequence acima de {atol}: max_abs={max_abs:.6e}"
        )
    return {
        "steps_checked": len(prefix_tokens),
        "max_abs_diff": max_abs,
        "mean_abs_diff": mean_abs,
        "parity_ok": True,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Exporta EncoderKV e DecoderKVStep PyTorch (v08, sem Gather/Split) para ONNX FP32 compatível com ESP-DL."
    )
    parser.add_argument("--weights", type=Path, default=None)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--tokenizer-path", type=Path, default=None)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--mask-value", type=float, default=-20.0)
    parser.add_argument("--opset", type=int, default=23)
    parser.add_argument("--emb-bits", type=int, default=8, choices=(8, 16))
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

    encoder_mod, decoder_mod, container, model_cfg, meta = load_export_modules(
        weights_path=weights_path,
        src_len=args.seq_len,
        tgt_len=args.seq_len,
        pilot_config=ExportModelConfig(),
        pilot_seed=args.seed,
    )

    emb_table_fp32 = container.scaled_embedding_weight().numpy()
    emb_fp32_path = out_dir / "emb_table_fp32.npy"
    np.save(emb_fp32_path, emb_table_fp32)
    emb_bin_path = out_dir / "emb_table.bin"
    emb_meta = save_quantized_embedding_table(emb_bin_path, emb_table_fp32, bits=args.emb_bits)

    try:
        tok_path = resolve_tokenizer_path(args.tokenizer_path, export_dir)
        tok = ExportTokenizer(tok_path)
        sample_src_ids = tok.encode(SAMPLE_TEST_SENTENCES[0], max_length=args.seq_len)
    except FileNotFoundError:
        sample_src_ids = [START_ID, 10, 20, 30, 40, 3]

    src_padded_np = np.full((1, args.seq_len), PAD_ID, dtype=np.int64)
    n_src = min(len(sample_src_ids), args.seq_len)
    src_padded_np[0, :n_src] = sample_src_ids[:n_src]
    src_padded_tensor = torch.from_numpy(src_padded_np)

    enc_embeds, enc_bias = build_encoder_tensors(
        sample_src_ids, args.seq_len, emb_table_fp32, args.mask_value
    )
    head_depth = model_cfg.d_model // model_cfg.num_heads
    rope_cos_table, rope_sin_table = build_numpy_rotary_tables(
        args.seq_len, head_depth, model_cfg.rope_theta
    )
    sample_prefix = [START_ID, 15, 25]

    kv_parity = verify_kv_cache_equivalence(
        container,
        encoder_mod,
        decoder_mod,
        src_padded_tensor,
        enc_embeds,
        enc_bias,
        emb_table_fp32,
        rope_cos_table,
        rope_sin_table,
        sample_prefix,
        seq_len=args.seq_len,
        mask_value=args.mask_value,
    )

    with torch.inference_mode():
        sample_cross_kv = encoder_mod(enc_embeds, enc_bias)
        past_self_kv = init_empty_self_kv_cache(
            model_cfg.num_decoder_layers,
            model_cfg.num_kv_heads,
            args.seq_len,
            head_depth,
        )
        for warm_step, warm_tok in enumerate(sample_prefix[:-1]):
            warm_inputs = build_decoder_step_tensors(
                warm_tok,
                warm_step,
                emb_table_fp32,
                rope_cos_table,
                rope_sin_table,
                enc_bias,
                past_self_kv,
                sample_cross_kv,
                tgt_len=args.seq_len,
                mask_value=args.mask_value,
                clone_state=False,
            )
            warm_out = decoder_mod(*warm_inputs)
            update_self_kv_cache_inplace(past_self_kv, warm_out[1:], warm_step)

    dec_inputs = build_decoder_step_tensors(
        sample_prefix[-1],
        len(sample_prefix) - 1,
        emb_table_fp32,
        rope_cos_table,
        rope_sin_table,
        enc_bias,
        past_self_kv,
        sample_cross_kv,
        tgt_len=args.seq_len,
        mask_value=args.mask_value,
        clone_state=True,
    )

    enc_onnx_path = out_dir / "encoder.onnx"
    dec_onnx_path = out_dir / "decoder.onnx"
    enc_input_names = list(ENCODER_INPUT_NAMES)
    enc_output_names = get_encoder_output_names(model_cfg.num_decoder_layers)
    dec_input_names = get_decoder_input_names(model_cfg.num_decoder_layers)
    dec_output_names = get_decoder_output_names(model_cfg.num_decoder_layers)

    use_dynamo = not args.no_dynamo
    _export_single_onnx(
        encoder_mod,
        (enc_embeds, enc_bias),
        enc_onnx_path,
        enc_input_names,
        enc_output_names,
        opset_version=args.opset,
        use_dynamo=use_dynamo,
        simplify=args.simplify,
    )
    _export_single_onnx(
        decoder_mod,
        dec_inputs,
        dec_onnx_path,
        dec_input_names,
        dec_output_names,
        opset_version=args.opset,
        use_dynamo=use_dynamo,
        simplify=args.simplify,
    )

    enc_info = inspect_onnx_graph(enc_onnx_path)
    dec_info = inspect_onnx_graph(dec_onnx_path)
    enc_parity = verify_onnx_parity(encoder_mod, enc_onnx_path, (enc_embeds, enc_bias), enc_input_names)
    dec_parity = verify_onnx_parity(decoder_mod, dec_onnx_path, dec_inputs, dec_input_names)

    manifest = {
        "source": meta,
        "kv_cache": True,
        "external_embedding": True,
        "seq_len": args.seq_len,
        "past_seq_len": args.seq_len - 1,
        "mask_value": args.mask_value,
        "opset": args.opset,
        "dynamo": use_dynamo,
        "simplified": args.simplify,
        "embedding_table": emb_meta,
        "kv_cache_parity_fp32": kv_parity,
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
    print(f"ONNX FP32 (KV-cache sem Gather/Split) validado e salvo em: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
