import argparse
from pathlib import Path
import re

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
DEFAULT_SENTENCE = "Once upon a time there was a little cat who loved to play in the park."

LINE_RE = re.compile(
    r"OPTRACE\s+op=(\d+)\s+name=(\S+)\s+tensor=(\d+)\s+bytes=(\d+)\s+hash=([0-9a-fA-F]+)\s+min=(-?\d+)\s+max=(-?\d+)\s+sum=(-?\d+)"
)


def fnv1a32(data: bytes) -> str:
    h = 2166136261
    for b in data:
        h = ((h ^ b) * 16777619) & 0xFFFFFFFF
    return f"{h:08x}"


def encode_sentence(tok_en: Tokenizer, text: str) -> list[int]:
    ids = [START_ID, *tok_en.encode(text).ids, END_ID]
    if len(ids) > SEQ_LEN:
        ids = ids[:SEQ_LEN]
        ids[-1] = END_ID
    return ids


def parse_device_log(log_path: Path) -> list[dict]:
    records = []
    text = log_path.read_text(encoding="utf-8", errors="replace")
    for line in text.splitlines():
        m = LINE_RE.search(line)
        if not m:
            continue
        records.append({
            "op": int(m.group(1)),
            "name": m.group(2),
            "tensor": int(m.group(3)),
            "bytes": int(m.group(4)),
            "hash": f"{int(m.group(5), 16):08x}",
            "min": int(m.group(6)),
            "max": int(m.group(7)),
            "sum": int(m.group(8)),
        })
    return records


def trace_pc_encoder(sentence: str) -> tuple[list[dict], dict[int, dict], str]:
    tok_en = Tokenizer.from_file(str(DATA_DIR / "tokenizer_en.json"))
    src_ids = encode_sentence(tok_en, sentence)
    src_arr = np.full((1, SEQ_LEN), PAD_ID, dtype=np.int32)
    src_arr[0, :len(src_ids)] = src_ids
    bias = ((src_arr[0] == PAD_ID).astype(np.float32) * np.float32(MASK_VALUE))[None, None, None, :]

    interp = Interpreter(
        model_path=str(DATA_DIR / "enc_w8a8.tflite"),
        experimental_op_resolver_type=OpResolverType.BUILTIN_REF,
        experimental_preserve_all_tensors=True,
    )
    interp.allocate_tensors()

    in_details = interp.get_input_details()
    interp.set_tensor(in_details[0]["index"], src_arr)
    interp.set_tensor(in_details[1]["index"], bias)
    interp.invoke()

    out_details = interp.get_output_details()
    enc_out = np.ascontiguousarray(interp.get_tensor(out_details[0]["index"]), dtype=np.float32)
    enc_hash = fnv1a32(enc_out.tobytes())

    tensor_meta = {d["index"]: d for d in interp.get_tensor_details()}
    pc_records = []
    for op_idx, op in enumerate(interp._get_ops_details()):
        for tensor_idx in op["outputs"]:
            if int(tensor_idx) < 0:
                continue
            arr = np.ascontiguousarray(interp.get_tensor(int(tensor_idx)))
            raw = arr.tobytes()
            if arr.dtype in (np.int8, np.uint8):
                min_v = int(arr.min())
                max_v = int(arr.max())
                sum_v = int(arr.astype(np.int64).sum())
            else:
                min_v = 0
                max_v = 0
                sum_v = 0
            pc_records.append({
                "op": op_idx,
                "name": op["op_name"],
                "tensor": int(tensor_idx),
                "bytes": len(raw),
                "hash": fnv1a32(raw),
                "min": min_v,
                "max": max_v,
                "sum": sum_v,
                "inputs": [int(x) for x in op["inputs"]],
            })
    return pc_records, tensor_meta, enc_hash


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("log_file", type=Path)
    parser.add_argument("--sentence", default=DEFAULT_SENTENCE)
    parser.add_argument("--run-index", type=int, default=0)
    args = parser.parse_args()

    pc_records, tensor_meta, enc_hash = trace_pc_encoder(args.sentence)
    dev_all = parse_device_log(args.log_file)
    if not dev_all:
        raise RuntimeError(f"Nenhuma linha OPTRACE encontrada em {args.log_file}")

    run_len = len(pc_records)
    start = args.run_index * run_len
    dev_records = dev_all[start:start + run_len]
    if len(dev_records) != run_len:
        print(
            f"AVISO: esperado {run_len} registros no run {args.run_index}, "
            f"encontrados {len(dev_records)} (total no log={len(dev_all)})"
        )

    dev_map = {(r["op"], r["tensor"]): r for r in dev_records}
    matched = 0
    first_diff = None

    print(f"PC BUILTIN_REF enc_output_fnv1a={enc_hash} | total_ops={run_len}")
    for pc in pc_records:
        key = (pc["op"], pc["tensor"])
        dev = dev_map.get(key)
        if dev is None:
            print(f"[MISSING] op={pc['op']} name={pc['name']} tensor={pc['tensor']}")
            if first_diff is None:
                first_diff = (pc, None)
            continue
        if pc["bytes"] == dev["bytes"] and pc["hash"] == dev["hash"]:
            matched += 1
        else:
            if first_diff is None:
                first_diff = (pc, dev)
            print(
                f"[DIFF] op={pc['op']:2d} {pc['name']:<16s} T{pc['tensor']:<3d} "
                f"bytes={pc['bytes']}/{dev['bytes']} "
                f"hash={pc['hash']}/{dev['hash']} "
                f"min={pc['min']}/{dev['min']} max={pc['max']}/{dev['max']} sum={pc['sum']}/{dev['sum']}"
            )

    print(f"\nResumo: {matched}/{run_len} operadores bit-exact")
    if first_diff is not None:
        pc, dev = first_diff
        meta = tensor_meta.get(pc["tensor"], {})
        print("\n=== PRIMEIRA DIVERGENCIA ===")
        print(f"op={pc['op']} name={pc['name']} output=T{pc['tensor']} shape={meta.get('shape')} dtype={meta.get('dtype')} quant={meta.get('quantization')}")
        print("inputs:")
        for inp in pc["inputs"]:
            im = tensor_meta.get(inp, {})
            print(f"  T{inp} name={im.get('name')} shape={im.get('shape')} dtype={im.get('dtype')} quant={im.get('quantization')}")
        print(f"PC : bytes={pc['bytes']} hash={pc['hash']} min={pc['min']} max={pc['max']} sum={pc['sum']}")
        if dev is not None:
            print(f"ESP: bytes={dev['bytes']} hash={dev['hash']} min={dev['min']} max={dev['max']} sum={dev['sum']}")


if __name__ == "__main__":
    main()
