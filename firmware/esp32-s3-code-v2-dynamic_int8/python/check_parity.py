import argparse
import json
import os
from pathlib import Path
import urllib.request

import numpy as np
from tokenizers import Tokenizer

try:
    from ai_edge_litert.interpreter import Interpreter, OpResolverType
except ImportError:
    try:
        from tflite_runtime.interpreter import Interpreter, OpResolverType
    except ImportError:
        from tensorflow.lite.python.interpreter import Interpreter, OpResolverType

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "data"

SEQ_LEN = 64
PAD_ID = 0
START_ID = 2
END_ID = 3
MASK_VALUE = -20.0

DEFAULT_SENTENCES = [
    "Once upon a time there was a little cat who loved to play in the park.",
    "The boy opened the door and saw a big red ball waiting for him.",
    "Lily smiled and thanked her mom for the yummy cake.",
    "It started to rain, so they ran back inside the house.",
]


def fnv1a32(data: bytes) -> str:
    h = 2166136261
    for b in data:
        h = ((h ^ b) * 16777619) & 0xFFFFFFFF
    return f"{h:08x}"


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


def encode_sentence(tok_en: Tokenizer, text: str) -> list[int]:
    ids = [START_ID, *tok_en.encode(text).ids, END_ID]
    if len(ids) > SEQ_LEN:
        ids = ids[:SEQ_LEN]
        ids[-1] = END_ID
    return ids


def run_pc_tflite(enc_runner, dec_runner, tok_pt: Tokenizer, src_ids: list[int], max_tokens: int) -> dict:
    src_arr = np.full((1, SEQ_LEN), PAD_ID, dtype=np.int32)
    src_arr[0, :len(src_ids)] = src_ids
    bias = ((src_arr[0] == PAD_ID).astype(np.float32) * np.float32(MASK_VALUE))[None, None, None, :]

    enc_out = np.ascontiguousarray(
        next(iter(enc_runner(source_ids=src_arr, encoder_attn_bias=bias).values())),
        dtype=np.float32,
    )
    enc_hash = fnv1a32(enc_out.tobytes())

    dec_buf = np.full((1, SEQ_LEN), PAD_ID, dtype=np.int32)
    dec_buf[0, 0] = START_ID
    target_ids = []
    steps_limit = max(1, min(SEQ_LEN - 1, max_tokens))

    for step in range(steps_limit):
        logits = next(iter(dec_runner(
            decoder_ids=dec_buf,
            encoder_outputs=enc_out,
            cross_attn_bias=bias,
            step_idx=np.array([step], dtype=np.int32),
        ).values()))[0]
        next_id = int(np.argmax(logits))
        if next_id == END_ID:
            break
        target_ids.append(next_id)
        dec_buf[0, step + 1] = next_id

    return {
        "enc_output_fnv1a": enc_hash,
        "target_ids": target_ids,
        "translation": tok_pt.decode(target_ids, skip_special_tokens=True),
    }


def first_diff_index(a: list[int], b: list[int]) -> int | None:
    limit = min(len(a), len(b))
    for i in range(limit):
        if a[i] != b[i]:
            return i
    return limit if len(a) != len(b) else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ip", default=os.environ.get("ESP32_IP", "192.168.10.12"))
    parser.add_argument("--max-tokens", type=int, default=63)
    parser.add_argument("sentences", nargs="*")
    args = parser.parse_args()

    tok_en = Tokenizer.from_file(str(DATA_DIR / "tokenizer_en.json"))
    tok_pt = Tokenizer.from_file(str(DATA_DIR / "tokenizer_pt.json"))

    enc_interp = Interpreter(
        model_path=str(DATA_DIR / "enc_dyn8.tflite"),
        experimental_op_resolver_type=OpResolverType.BUILTIN_REF,
    )
    enc_interp.allocate_tensors()
    enc_runner = enc_interp.get_signature_runner("serving_default")

    dec_interp = Interpreter(
        model_path=str(DATA_DIR / "dec_dyn8.tflite"),
        experimental_op_resolver_type=OpResolverType.BUILTIN_REF,
    )
    dec_interp.allocate_tensors()
    dec_runner = dec_interp.get_signature_runner("serving_default")

    base_url = f"http://{args.ip}"
    sentences = args.sentences if args.sentences else DEFAULT_SENTENCES

    for text in sentences:
        pc_src = encode_sentence(tok_en, text)
        pc = run_pc_tflite(enc_runner, dec_runner, tok_pt, pc_src, args.max_tokens)

        esp_txt = http_post_json(f"{base_url}/translate", {"text": text, "max_new_tokens": args.max_tokens})
        esp_ids = http_post_json(f"{base_url}/translate_ids", {"source_ids": pc_src, "max_new_tokens": args.max_tokens})

        if not esp_txt.get("success"):
            raise RuntimeError(f"/translate erro: {esp_txt.get('error_message')}")
        if not esp_ids.get("success"):
            raise RuntimeError(f"/translate_ids erro: {esp_ids.get('error_message')}")

        src_match = esp_txt["source_ids"] == pc_src
        enc_match = esp_ids["enc_output_fnv1a"] == pc["enc_output_fnv1a"]
        tgt_match = esp_ids["target_ids"] == pc["target_ids"]
        diff_step = first_diff_index(pc["target_ids"], esp_ids["target_ids"])

        print("\n============================================================")
        print(f"EN: {text}")
        print(f"source_ids match (/translate vs PC): {src_match}")
        if not src_match:
            print(f"  PC : {pc_src}")
            print(f"  ESP: {esp_txt['source_ids']}")
        print(f"enc_output_fnv1a match (/translate_ids vs PC): {enc_match} (PC={pc['enc_output_fnv1a']} ESP={esp_ids['enc_output_fnv1a']})")
        print(f"target_ids match (/translate_ids vs PC): {tgt_match}")
        if diff_step is not None:
            pc_id = pc["target_ids"][diff_step] if diff_step < len(pc["target_ids"]) else END_ID
            esp_id = esp_ids["target_ids"][diff_step] if diff_step < len(esp_ids["target_ids"]) else END_ID
            print(
                f"  first diff at step={diff_step}: "
                f"PC={pc_id} ({tok_pt.id_to_token(pc_id)!r}) vs "
                f"ESP={esp_id} ({tok_pt.id_to_token(esp_id)!r})"
            )
        print(f"PC  PT: {pc['translation']}")
        print(f"ESP PT: {esp_ids['translation']}")


if __name__ == "__main__":
    main()
