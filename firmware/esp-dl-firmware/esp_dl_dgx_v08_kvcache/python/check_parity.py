import argparse
import json
import math
import os
from pathlib import Path
import struct
import sys
import urllib.request

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

BASE_DIR = Path(__file__).resolve().parent
FIRMWARE_DIR = BASE_DIR.parent
REPO_ROOT = FIRMWARE_DIR.parents[2]
DEFAULT_ONNX_DIR = (
    REPO_ROOT
    / "export"
    / "dgx_pytorch"
    / "export_esp_dl_dgx_v08_kvcache"
    / "artifacts_espdl"
    / "len64_qat_w8a8"
)
EXPORT_SCRIPT_DIR = REPO_ROOT / "export" / "dgx_pytorch" / "export_esp_dl_dgx_v08_kvcache"

SEQ_LEN = 64
PAST_SEQ_LEN = SEQ_LEN - 1
NUM_DECODER_LAYERS = 2
NUM_KV_HEADS = 2
HEAD_DEPTH = 32
ROPE_THETA = 10000.0
PAD_ID = 0
START_ID = 2
END_ID = 3
MASK_VALUE = -20.0
EMB_MAGIC_INT8 = 0x384D4556
EMB_MAGIC_INT16 = 0x324D4556
EMB_HEADER_FMT = "<IIIi"

DEFAULT_SENTENCES = [
    "Once upon a time there was a little cat who loved to play in the park.",
    "The boy opened the door and saw a big red ball waiting for him.",
    "Lily smiled and thanked her mom for the yummy cake.",
    "It started to rain, so they ran back inside the house.",
]

DECODER_INPUT_NAMES = [
    "token_embed",
    "rope_cos",
    "rope_sin",
    "self_attn_bias",
    "cross_attn_bias",
    "past_self_k_0",
    "past_self_v_0",
    "cross_k_0",
    "cross_v_0",
    "past_self_k_1",
    "past_self_v_1",
    "cross_k_1",
    "cross_v_1",
]


def http_post_json(url: str, payload: dict, timeout: int = 120) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def encode_sentence(tok: Tokenizer, text: str) -> list[int]:
    ids = [START_ID, *tok.encode(text).ids, END_ID]
    if len(ids) > SEQ_LEN:
        ids = ids[:SEQ_LEN]
        ids[-1] = END_ID
    return ids


def load_emb_table_bin(path: Path) -> np.ndarray:
    raw = path.read_bytes()
    header_size = struct.calcsize(EMB_HEADER_FMT)
    magic, vocab_size, d_model, exponent = struct.unpack(EMB_HEADER_FMT, raw[:header_size])
    if magic == EMB_MAGIC_INT8:
        dtype = np.int8
    elif magic == EMB_MAGIC_INT16:
        dtype = np.int16
    else:
        raise ValueError(f"Magic invalido em {path}: 0x{magic:08x}")
    q_arr = np.frombuffer(raw, dtype=dtype, offset=header_size).reshape(vocab_size, d_model)
    return q_arr.astype(np.float32) * np.float32(math.ldexp(1.0, exponent))


def build_rope_tables() -> tuple[np.ndarray, np.ndarray]:
    inv_freq = 1.0 / np.power(
        ROPE_THETA,
        np.arange(0, HEAD_DEPTH, 2, dtype=np.float32) / float(HEAD_DEPTH),
    )
    positions = np.arange(SEQ_LEN, dtype=np.float32)
    freqs = np.outer(positions, inv_freq)
    return np.cos(freqs).astype(np.float32), np.sin(freqs).astype(np.float32)


def run_pc_onnx_fp32(
    enc_sess: ort.InferenceSession,
    dec_sess: ort.InferenceSession,
    tok: Tokenizer,
    emb_table: np.ndarray,
    rope_cos: np.ndarray,
    rope_sin: np.ndarray,
    src_ids: list[int],
    max_tokens: int,
) -> dict:
    src_arr = np.full((SEQ_LEN,), PAD_ID, dtype=np.int64)
    src_arr[: len(src_ids)] = src_ids
    enc_embeds = emb_table[src_arr][None, :, :].astype(np.float32, copy=True)
    cross_bias = ((src_arr == PAD_ID).astype(np.float32) * np.float32(MASK_VALUE)).reshape(
        1, 1, 1, SEQ_LEN
    )

    cross_kv = enc_sess.run(
        None,
        {"encoder_embeds": enc_embeds, "encoder_attn_bias": cross_bias},
    )
    past_self_kv = [
        np.zeros((1, NUM_KV_HEADS, PAST_SEQ_LEN, HEAD_DEPTH), dtype=np.float32)
        for _ in range(NUM_DECODER_LAYERS * 2)
    ]

    self_bias = np.full((1, 1, 1, SEQ_LEN), MASK_VALUE, dtype=np.float32)
    self_bias[0, 0, 0, SEQ_LEN - 1] = 0.0

    current_token = START_ID
    target_ids: list[int] = []
    steps_limit = max(1, min(SEQ_LEN - 1, max_tokens))

    for step in range(steps_limit):
        if step > 0:
            self_bias[0, 0, 0, step - 1] = 0.0
        inputs = [
            emb_table[current_token].reshape(1, 1, -1).astype(np.float32, copy=True),
            rope_cos[step].reshape(1, 1, 1, -1).astype(np.float32, copy=True),
            rope_sin[step].reshape(1, 1, 1, -1).astype(np.float32, copy=True),
            self_bias,
            cross_bias,
            past_self_kv[0],
            past_self_kv[1],
            cross_kv[0],
            cross_kv[1],
            past_self_kv[2],
            past_self_kv[3],
            cross_kv[2],
            cross_kv[3],
        ]
        feed = dict(zip(DECODER_INPUT_NAMES, inputs))
        outs = dec_sess.run(None, feed)
        next_id = int(np.argmax(outs[0][0]))
        if next_id == END_ID:
            break
        if step < PAST_SEQ_LEN:
            for idx in range(NUM_DECODER_LAYERS * 2):
                past_self_kv[idx][:, :, step : step + 1, :] = outs[1 + idx]
        target_ids.append(next_id)
        current_token = next_id

    return {
        "target_ids": target_ids,
        "translation": tok.decode(target_ids, skip_special_tokens=True),
    }


def build_ppq_runner(onnx_dir: Path, mode: str, tok_path: Path):
    if str(EXPORT_SCRIPT_DIR) not in sys.path:
        sys.path.append(str(EXPORT_SCRIPT_DIR))
    from tempfile import TemporaryDirectory

    from data_utils import (
        ExportTokenizer,
        build_numpy_rotary_tables,
        load_calibration_and_test_pairs,
        load_quantized_embedding_table_fp32,
        resolve_dataset_dir,
    )
    from evaluate_espdl import _make_ppq_runners, translate_greedy_runner
    from quantize_espdl import _build_calib_samples_from_pairs, quantize_onnx_component

    enc_onnx = onnx_dir / "encoder.onnx"
    dec_onnx = onnx_dir / "decoder.onnx"
    emb_table, _ = load_quantized_embedding_table_fp32(onnx_dir / "emb_table.bin")
    rope_cos, rope_sin = build_numpy_rotary_tables(SEQ_LEN, HEAD_DEPTH, ROPE_THETA)

    dataset_dir = resolve_dataset_dir(None, EXPORT_SCRIPT_DIR)
    exp_tok = ExportTokenizer(tok_path)
    calib_pairs, _ = load_calibration_and_test_pairs(
        dataset_dir, num_calib_samples=128, num_test_samples=1, seed=42
    )
    enc_calib, dec_calib = _build_calib_samples_from_pairs(
        calib_pairs,
        tokenizer=exp_tok,
        enc_onnx_path=enc_onnx,
        dec_onnx_path=dec_onnx,
        emb_table=emb_table,
        rope_cos_table=rope_cos,
        rope_sin_table=rope_sin,
        seq_len=SEQ_LEN,
        mask_value=MASK_VALUE,
        num_decoder_layers=NUM_DECODER_LAYERS,
        num_kv_heads=NUM_KV_HEADS,
        head_depth=HEAD_DEPTH,
        decoder_steps_per_sample=2,
        max_decoder_steps=256,
        seed=42,
    )
    with TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        enc_graph, _ = quantize_onnx_component(
            enc_onnx,
            tmp_path / f"enc_{mode}.espdl",
            enc_calib,
            target="esp32s3",
            quant_type=mode,
            device="cpu",
            export_test_values=False,
            dispatch_json=None,
        )
        dec_graph, _ = quantize_onnx_component(
            dec_onnx,
            tmp_path / f"dec_{mode}.espdl",
            dec_calib,
            target="esp32s3",
            quant_type=mode,
            device="cpu",
            export_test_values=False,
            dispatch_json=None,
        )
    run_enc, run_dec = _make_ppq_runners(enc_graph, dec_graph, device="cpu")

    def run_text(text: str) -> dict:
        translation, target_ids = translate_greedy_runner(
            run_enc,
            run_dec,
            text,
            exp_tok,
            emb_table,
            rope_cos,
            rope_sin,
            SEQ_LEN,
            MASK_VALUE,
            NUM_DECODER_LAYERS,
            NUM_KV_HEADS,
            HEAD_DEPTH,
        )
        return {"target_ids": target_ids, "translation": translation}

    return run_text


def first_diff_index(a: list[int], b: list[int]) -> int | None:
    limit = min(len(a), len(b))
    for i in range(limit):
        if a[i] != b[i]:
            return i
    return limit if len(a) != len(b) else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ip", default=os.environ.get("ESP32_IP", "192.168.10.5"))
    parser.add_argument("--max-tokens", type=int, default=63)
    parser.add_argument("--onnx-dir", type=Path, default=DEFAULT_ONNX_DIR)
    parser.add_argument("--mode", choices=("onnx_fp32", "w8a8", "w8a16"), default="onnx_fp32")
    parser.add_argument("--runtime-mode", choices=("multi", "auto", "single"), default=None)
    parser.add_argument("sentences", nargs="*")
    args = parser.parse_args()

    tok_path = FIRMWARE_DIR / "data" / "tokenizer.json"
    tok = Tokenizer.from_file(str(tok_path))

    if args.mode == "onnx_fp32":
        enc_sess = ort.InferenceSession(
            str(args.onnx_dir / "encoder.onnx"), providers=["CPUExecutionProvider"]
        )
        dec_sess = ort.InferenceSession(
            str(args.onnx_dir / "decoder.onnx"), providers=["CPUExecutionProvider"]
        )
        emb_table = load_emb_table_bin(args.onnx_dir / "emb_table.bin")
        rope_cos, rope_sin = build_rope_tables()
        pc_runner = None
    else:
        enc_sess = None
        dec_sess = None
        emb_table = None
        rope_cos = None
        rope_sin = None
        pc_runner = build_ppq_runner(args.onnx_dir, args.mode, tok_path)

    base_url = f"http://{args.ip}"
    sentences = args.sentences if args.sentences else DEFAULT_SENTENCES

    for text in sentences:
        pc_src = encode_sentence(tok, text)
        if args.mode == "onnx_fp32":
            pc = run_pc_onnx_fp32(
                enc_sess, dec_sess, tok, emb_table, rope_cos, rope_sin, pc_src, args.max_tokens
            )
        else:
            pc = pc_runner(text)

        req_txt = {"text": text, "max_new_tokens": args.max_tokens}
        req_ids = {"source_ids": pc_src, "max_new_tokens": args.max_tokens}
        if args.runtime_mode is not None:
            req_txt["runtime_mode"] = args.runtime_mode
            req_ids["runtime_mode"] = args.runtime_mode

        esp_txt = http_post_json(f"{base_url}/translate", req_txt)
        esp_ids = http_post_json(f"{base_url}/translate_ids", req_ids)

        if not esp_txt.get("success"):
            raise RuntimeError(f"/translate erro: {esp_txt.get('error_message')}")
        if not esp_ids.get("success"):
            raise RuntimeError(f"/translate_ids erro: {esp_ids.get('error_message')}")

        src_match = esp_txt["source_ids"] == pc_src
        tgt_match = esp_ids["target_ids"] == pc["target_ids"]
        diff_step = first_diff_index(pc["target_ids"], esp_ids["target_ids"])

        print("\n============================================================")
        print(f"EN: {text}")
        print(f"Ref PC mode: {args.mode} | ESP runtime_mode: {esp_ids.get('runtime_mode')}")
        print(f"source_ids match (/translate vs PC): {src_match}")
        if not src_match:
            print(f"  PC : {pc_src}")
            print(f"  ESP: {esp_txt['source_ids']}")
        print(f"target_ids match (/translate_ids vs PC): {tgt_match}")
        if diff_step is not None:
            pc_id = pc["target_ids"][diff_step] if diff_step < len(pc["target_ids"]) else END_ID
            esp_id = esp_ids["target_ids"][diff_step] if diff_step < len(esp_ids["target_ids"]) else END_ID
            print(
                f"  first diff at step={diff_step}: "
                f"PC={pc_id} ({tok.id_to_token(pc_id)!r}) vs "
                f"ESP={esp_id} ({tok.id_to_token(esp_id)!r})"
            )
        print(f"PC  PT: {pc['translation']}")
        print(f"ESP PT: {esp_ids['translation']}")


if __name__ == "__main__":
    main()
