import argparse
import json
import os
import urllib.request

DEFAULT_SENTENCES = [
    "Once upon a time there was a little cat who loved to play in the park.",
    "The boy opened the door and saw a big red ball waiting for him.",
    "Lily smiled and thanked her mom for the cake.",
    "It started to rain, so they ran back inside the house."
]


def http_get_json(url, timeout=10):
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def http_post_json(url, payload, timeout=300):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ip", default=os.environ.get("ESP32_IP", "192.168.10.7"))
    parser.add_argument("--max-tokens", type=int, default=127)
    parser.add_argument("sentences", nargs="*")
    args = parser.parse_args()

    base_url = f"http://{args.ip}"
    status = http_get_json(f"{base_url}/status")
    print("=== /status ===")
    print(json.dumps(status, indent=2, ensure_ascii=False))
    if not status.get("model_initialized"):
        raise RuntimeError("Modelos nao inicializados no ESP32")

    sentences = args.sentences if args.sentences else DEFAULT_SENTENCES
    for text in sentences:
        res = http_post_json(
            f"{base_url}/translate",
            {"text": text, "max_new_tokens": args.max_tokens},
        )
        if not res.get("success"):
            raise RuntimeError(res.get("error_message", "Falha na traducao"))
        print("\n---")
        print(f"EN: {text}")
        print(f"PT: {res['translation']}")
        print(
            f"tokens={res['num_source_tokens']}->{res['num_generated_tokens']} "
            f"eos={res['stopped_by_eos']} "
            f"enc={res['encoder_us'] / 1000:.2f}ms "
            f"dec={res['decoder_us'] / 1000:.2f}ms "
            f"({res['decoder_us_per_token'] / 1000:.2f}ms/tok) "
            f"total={res['total_us'] / 1000:.2f}ms "
            f"enc_hash={res['enc_output_fnv1a']}"
        )


if __name__ == "__main__":
    main()
