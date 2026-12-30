from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import random
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
from torch.utils.data import DataLoader, Dataset

from data_utils import (
    END_ID,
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


VALID_MODES = ("w8a8", "w8a16", "w16a16", "none")


class MultiTensorCalibDataset(Dataset):
    def __init__(self, samples: list[tuple[torch.Tensor, ...]]):
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, ...]:
        return self.samples[index]


def _make_collate_fn(device: str):
    def collate_fn(batch: list[tuple[torch.Tensor, ...]]) -> list[torch.Tensor]:
        if len(batch) != 1:
            raise ValueError("Calibração multi-input exige batch_size=1")
        return [tensor.to(device) for tensor in batch[0]]

    return collate_fn


def _build_calib_samples_from_pairs(
    pairs: list[tuple[str, str]],
    tokenizer: ExportTokenizer,
    enc_onnx_path: Path,
    dec_onnx_path: Path,
    emb_table: np.ndarray,
    rope_cos_table: np.ndarray,
    rope_sin_table: np.ndarray,
    seq_len: int,
    mask_value: float,
    num_decoder_layers: int,
    num_kv_heads: int,
    head_depth: int,
    decoder_steps_per_sample: int,
    max_decoder_steps: int,
    seed: int,
) -> tuple[list[tuple[torch.Tensor, ...]], list[tuple[torch.Tensor, ...]]]:
    enc_session = ort.InferenceSession(str(enc_onnx_path), providers=["CPUExecutionProvider"])
    dec_session = ort.InferenceSession(str(dec_onnx_path), providers=["CPUExecutionProvider"])
    dec_input_names = get_decoder_input_names(num_decoder_layers)
    rng = random.Random(seed)

    enc_samples: list[tuple[torch.Tensor, ...]] = []
    dec_samples: list[tuple[torch.Tensor, ...]] = []

    for src_text, tgt_text in pairs:
        src_ids = tokenizer.encode(src_text, max_length=seq_len)
        tgt_ids = tokenizer.encode(tgt_text, max_length=seq_len)
        enc_embeds, bias_tensor = build_encoder_tensors(src_ids, seq_len, emb_table, mask_value)
        enc_samples.append((enc_embeds, bias_tensor))

        if len(dec_samples) >= max_decoder_steps:
            continue

        enc_outs = enc_session.run(
            None,
            {
                "encoder_embeds": enc_embeds.numpy(),
                "encoder_attn_bias": bias_tensor.numpy(),
            },
        )
        cross_kv = [torch.from_numpy(arr) for arr in enc_outs]

        max_step = max(0, min(len(tgt_ids) - 2, seq_len - 2))
        candidates = list(range(max_step + 1))
        chosen_steps = (
            rng.sample(candidates, min(decoder_steps_per_sample, len(candidates)))
            if candidates
            else [0]
        )
        chosen_set = set(chosen_steps)
        last_step = max(chosen_set)

        past_self_kv = init_empty_self_kv_cache(
            num_decoder_layers,
            num_kv_heads,
            seq_len,
            head_depth,
        )
        for step in range(last_step + 1):
            should_save = step in chosen_set and len(dec_samples) < max_decoder_steps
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
                clone_state=should_save,
            )
            if should_save:
                dec_samples.append(dec_inputs)
            if step < last_step:
                feed = {name: t.numpy() for name, t in zip(dec_input_names, dec_inputs)}
                dec_outs = dec_session.run(None, feed)
                new_kv = [torch.from_numpy(arr) for arr in dec_outs[1:]]
                update_self_kv_cache_inplace(past_self_kv, new_kv, step)

    return enc_samples, dec_samples


def _build_synthetic_calib_samples(
    enc_onnx_path: Path,
    dec_onnx_path: Path,
    emb_table: np.ndarray,
    rope_cos_table: np.ndarray,
    rope_sin_table: np.ndarray,
    seq_len: int,
    vocab_size: int,
    mask_value: float,
    num_decoder_layers: int,
    num_kv_heads: int,
    head_depth: int,
    num_samples: int,
    seed: int,
) -> tuple[list[tuple[torch.Tensor, ...]], list[tuple[torch.Tensor, ...]]]:
    enc_session = ort.InferenceSession(str(enc_onnx_path), providers=["CPUExecutionProvider"])
    dec_session = ort.InferenceSession(str(dec_onnx_path), providers=["CPUExecutionProvider"])
    dec_input_names = get_decoder_input_names(num_decoder_layers)
    rng = random.Random(seed)
    enc_samples: list[tuple[torch.Tensor, ...]] = []
    dec_samples: list[tuple[torch.Tensor, ...]] = []

    for _ in range(num_samples):
        src_len = rng.randint(8, seq_len - 2)
        src_ids = [START_ID, *[rng.randint(4, vocab_size - 1) for _ in range(src_len)], END_ID]
        enc_embeds, bias_tensor = build_encoder_tensors(src_ids, seq_len, emb_table, mask_value)
        enc_samples.append((enc_embeds, bias_tensor))

        enc_outs = enc_session.run(
            None,
            {
                "encoder_embeds": enc_embeds.numpy(),
                "encoder_attn_bias": bias_tensor.numpy(),
            },
        )
        cross_kv = [torch.from_numpy(arr) for arr in enc_outs]

        target_step = rng.randint(0, min(16, seq_len - 2))
        tgt_ids = [START_ID, *[rng.randint(4, vocab_size - 1) for _ in range(target_step)]]
        past_self_kv = init_empty_self_kv_cache(
            num_decoder_layers,
            num_kv_heads,
            seq_len,
            head_depth,
        )
        for step in range(target_step + 1):
            should_save = step == target_step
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
                clone_state=should_save,
            )
            if should_save:
                dec_samples.append(dec_inputs)
            else:
                feed = {name: t.numpy() for name, t in zip(dec_input_names, dec_inputs)}
                dec_outs = dec_session.run(None, feed)
                new_kv = [torch.from_numpy(arr) for arr in dec_outs[1:]]
                update_self_kv_cache_inplace(past_self_kv, new_kv, step)

    return enc_samples, dec_samples


def _build_ppq_setting(
    dispatch_json: Path | None,
    target: str,
    quant_type: str | None = None,
):
    if dispatch_json is None:
        return None
    overrides = json.loads(dispatch_json.read_text(encoding="utf-8"))
    if not isinstance(overrides, dict):
        raise ValueError("dispatch JSON deve mapear nome_da_operacao -> quant_type")
    if not overrides:
        return None
    from esp_ppq import QuantizationSettingFactory
    from esp_ppq.api import get_target_platform

    num_of_bits = 16 if quant_type in ("w8a16", "w16a16") else 8
    setting = QuantizationSettingFactory.espdl_setting(num_of_bits=num_of_bits)
    for op_name, op_quant in overrides.items():
        setting.dispatching_table.append(
            str(op_name),
            get_target_platform(target, quant_type=str(op_quant)),
        )
    return setting


@contextmanager
def _keep_rmsnorm_scale_fp32():
    from esp_ppq.core import QuantizationStates
    from esp_ppq.quantization.quantizer.EspdlQuantizer import BaseEspdlQuantizer

    original = BaseEspdlQuantizer.create_espdl_quant_config

    def patched(self, operation, num_of_bits, quant_min, quant_max, bias_bits):
        cfg = original(self, operation, num_of_bits, quant_min, quant_max, bias_bits)
        if operation.type == "RMSNormalization" and operation.num_of_input > 1:
            cfg.input_quantization_config[1].state = QuantizationStates.FP32
        return cfg

    BaseEspdlQuantizer.create_espdl_quant_config = patched
    try:
        yield
    finally:
        BaseEspdlQuantizer.create_espdl_quant_config = original


def _assert_rmsnorm_scales_fp32(graph: Any) -> None:
    from esp_ppq.core import QuantizationStates
    from esp_ppq.IR.quantize import QuantableOperation

    for op in graph.operations.values():
        if op.type == "RMSNormalization" and isinstance(op, QuantableOperation) and op.num_of_input > 1:
            state = op.input_quant_config[1].state
            if state != QuantizationStates.FP32:
                raise RuntimeError(f"RMSNormalization {op.name} scale nao esta em FP32: {state}")


def quantize_onnx_component(
    onnx_path: Path,
    espdl_path: Path,
    samples: list[tuple[torch.Tensor, ...]],
    target: str,
    quant_type: str,
    device: str,
    export_test_values: bool,
    dispatch_json: Path | None,
) -> tuple[Any, dict[str, Any]]:
    from esp_ppq.api import espdl_quantize_onnx

    input_shapes = [list(t.shape) for t in samples[0]]
    sample_inputs = [t.to(device) for t in samples[0]]
    loader = DataLoader(
        MultiTensorCalibDataset(samples),
        batch_size=1,
        shuffle=False,
        collate_fn=_make_collate_fn(device),
    )
    setting = _build_ppq_setting(dispatch_json, target, quant_type=quant_type)

    espdl_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as temp_dir:
        work_onnx = Path(temp_dir) / onnx_path.name
        shutil.copy2(onnx_path, work_onnx)
        kwargs: dict[str, Any] = {
            "onnx_import_file": str(work_onnx),
            "espdl_export_file": str(espdl_path),
            "calib_dataloader": loader,
            "calib_steps": len(loader),
            "input_shape": input_shapes,
            "inputs": sample_inputs,
            "target": target,
            "quant_type": quant_type,
            "device": device,
            "error_report": quant_type != "none",
            "export_test_values": export_test_values,
        }
        if setting is not None:
            kwargs["setting"] = setting
        with _keep_rmsnorm_scale_fp32():
            graph = espdl_quantize_onnx(**kwargs)
        if quant_type != "none":
            _assert_rmsnorm_scales_fp32(graph)

    info_path = espdl_path.with_suffix(".info")
    meta = {
        "file": espdl_path.name,
        "size_bytes": espdl_path.stat().st_size,
        "size_kb": round(espdl_path.stat().st_size / 1024.0, 2),
        "info_file": info_path.name if info_path.is_file() else None,
        "calib_steps": len(loader),
    }
    return graph, meta


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Quantiza encoder.onnx e decoder.onnx (KV-cache sem Gather/Split) com ESP-PPQ e exporta .espdl."
    )
    parser.add_argument("--onnx-dir", type=Path, required=True)
    parser.add_argument("--modes", nargs="+", default=["w8a8", "w8a16"], choices=VALID_MODES)
    parser.add_argument("--target", type=str, default="esp32s3")
    parser.add_argument("--calib-samples", type=int, default=128)
    parser.add_argument("--decoder-steps-per-sample", type=int, default=2)
    parser.add_argument("--max-decoder-steps", type=int, default=256)
    parser.add_argument("--device", type=str, default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--tokenizer-path", type=Path, default=None)
    parser.add_argument("--dataset-dir", type=Path, default=None)
    parser.add_argument("--synthetic-calib", action="store_true")
    parser.add_argument("--encoder-dispatch-json", type=Path, default=None)
    parser.add_argument("--decoder-dispatch-json", type=Path, default=None)
    parser.add_argument("--no-test-values", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    export_dir = Path(__file__).resolve().parent
    onnx_dir = args.onnx_dir.resolve()
    enc_onnx = onnx_dir / "encoder.onnx"
    dec_onnx = onnx_dir / "decoder.onnx"
    emb_bin = onnx_dir / "emb_table.bin"
    onnx_manifest_path = onnx_dir / "onnx_manifest.json"

    for required in (enc_onnx, dec_onnx, emb_bin, onnx_manifest_path):
        if not required.is_file():
            raise FileNotFoundError(f"Artefato ONNX ausente: {required}")

    onnx_manifest = json.loads(onnx_manifest_path.read_text(encoding="utf-8"))
    seq_len = int(onnx_manifest["seq_len"])
    mask_value = float(onnx_manifest["mask_value"])
    model_cfg = onnx_manifest["source"]["model_config"]
    vocab_size = int(model_cfg["vocab_size"])
    num_decoder_layers = int(model_cfg["num_decoder_layers"])
    num_kv_heads = int(model_cfg["num_kv_heads"])
    head_depth = int(model_cfg["d_model"]) // int(model_cfg["num_heads"])
    rope_theta = float(model_cfg["rope_theta"])

    emb_table, _ = load_quantized_embedding_table_fp32(emb_bin)
    rope_cos_table, rope_sin_table = build_numpy_rotary_tables(seq_len, head_depth, rope_theta)

    if args.synthetic_calib:
        enc_samples, dec_samples = _build_synthetic_calib_samples(
            enc_onnx,
            dec_onnx,
            emb_table=emb_table,
            rope_cos_table=rope_cos_table,
            rope_sin_table=rope_sin_table,
            seq_len=seq_len,
            vocab_size=vocab_size,
            mask_value=mask_value,
            num_decoder_layers=num_decoder_layers,
            num_kv_heads=num_kv_heads,
            head_depth=head_depth,
            num_samples=args.calib_samples,
            seed=args.seed,
        )
        calib_source = "synthetic"
    else:
        tok_path = resolve_tokenizer_path(args.tokenizer_path, export_dir)
        dataset_dir = resolve_dataset_dir(args.dataset_dir, export_dir)
        tokenizer = ExportTokenizer(tok_path)
        calib_pairs, _ = load_calibration_and_test_pairs(
            dataset_dir,
            num_calib_samples=args.calib_samples,
            num_test_samples=1,
            seed=args.seed,
        )
        enc_samples, dec_samples = _build_calib_samples_from_pairs(
            calib_pairs,
            tokenizer=tokenizer,
            enc_onnx_path=enc_onnx,
            dec_onnx_path=dec_onnx,
            emb_table=emb_table,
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
        calib_source = "train_parquet_deduplicated"

    variants: dict[str, Any] = {}
    export_test_values = not args.no_test_values
    emb_bytes = emb_bin.stat().st_size

    for mode in args.modes:
        enc_espdl = onnx_dir / f"enc_{args.target}_{mode}.espdl"
        dec_espdl = onnx_dir / f"dec_{args.target}_{mode}.espdl"
        _, enc_meta = quantize_onnx_component(
            enc_onnx,
            enc_espdl,
            enc_samples,
            target=args.target,
            quant_type=mode,
            device=args.device,
            export_test_values=export_test_values,
            dispatch_json=args.encoder_dispatch_json,
        )
        _, dec_meta = quantize_onnx_component(
            dec_onnx,
            dec_espdl,
            dec_samples,
            target=args.target,
            quant_type=mode,
            device=args.device,
            export_test_values=export_test_values,
            dispatch_json=args.decoder_dispatch_json,
        )
        espdl_kb = round((enc_meta["size_bytes"] + dec_meta["size_bytes"]) / 1024.0, 2)
        total_with_emb_kb = round((enc_meta["size_bytes"] + dec_meta["size_bytes"] + emb_bytes) / 1024.0, 2)
        variants[mode] = {
            "target": args.target,
            "quant_type": mode,
            "export_test_values": export_test_values,
            "encoder": enc_meta,
            "decoder": dec_meta,
            "espdl_size_kb": espdl_kb,
            "espdl_size_mb": round(espdl_kb / 1024.0, 2),
            "total_with_emb_kb": total_with_emb_kb,
            "total_with_emb_mb": round(total_with_emb_kb / 1024.0, 2),
        }
        print(
            f"[{mode}] enc={enc_meta['size_kb']} KB + dec={dec_meta['size_kb']} KB "
            f"= {variants[mode]['espdl_size_mb']} MB (+ emb {round(emb_bytes / 1024.0, 2)} KB "
            f"= {variants[mode]['total_with_emb_mb']} MB)"
        )

    export_manifest = {
        "onnx_dir": str(onnx_dir),
        "kv_cache": True,
        "external_embedding": True,
        "seq_len": seq_len,
        "past_seq_len": seq_len - 1,
        "mask_value": mask_value,
        "target": args.target,
        "embedding_table": onnx_manifest["embedding_table"],
        "calibration": {
            "source": calib_source,
            "encoder_steps": len(enc_samples),
            "decoder_steps": len(dec_samples),
            "seed": args.seed,
        },
        "source": onnx_manifest["source"],
        "variants": variants,
    }
    manifest_out = onnx_dir / "espdl_manifest.json"
    save_json(manifest_out, export_manifest)
    print(f"Manifesto salvo em: {manifest_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
