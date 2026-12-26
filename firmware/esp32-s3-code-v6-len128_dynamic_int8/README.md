# Firmware ESP32-S3 — Tradutor TinyStories EN→PT-BR (`dgx_06` `len128` W8A32 `dynamic_int8`)

Firmware ESP-IDF (via PlatformIO) que executa o Transformer `dgx_06` (`len128_dynamic_int8`, **W8A32**: pesos `INT8` + ativações `FP32`, `L=128`, `d_model=128`, `L=2`, `H=4`, `FFN=256`, `vocab=8192` bilíngue com 3-way Weight Tying) com TensorFlow Lite Micro (`v1.4.4`), SIMD `esp-nn` no `FULLY_CONNECTED` híbrido (`F32 × I8 → F32`) e tokenização `ByteLevel` BPE 8k on-device via LittleFS.

## Artefatos em `data/` (LittleFS)

- `enc_dyn8.tflite` (`1.39 MB`, de `len128_dynamic_int8_encoder.tflite`)
- `dec_dyn8.tflite` (`2.76 MB`, de `len128_dynamic_int8_decoder.tflite`)
- `tokenizer.json` (`542 KB`, ByteLevel BPE 8k bilíngue compartilhado EN/PT)

## Contrato dos Modelos (`dynamic_int8`, `L=128`, `mask=-20.0`)

- **Encoder (`82` ops):** entradas `source_ids [1,128] int32` e `encoder_attn_bias [1,1,1,128] float32`; saída `[1,128,128] float32`. Arena medida / reservada: `803.192` / `1.048.576 B` (`784.4` / `1024 KB`).
- **Decoder (`139` ops):** entradas `decoder_ids [1,128] int32`, `cross_attn_bias [1,1,1,128] float32`, `encoder_outputs [1,128,128] float32`, `step_idx [1] int32`; saída `logits [1,8192] float32`. Arena medida / reservada: `1.304.792` / `1.572.864 B` (`1274.2` / `1536 KB`).
- **Operadores (`12` ops):** `ADD`, `BATCH_MATMUL`, `DEQUANTIZE`, `FULLY_CONNECTED` (híbrido `F32 × I8 → F32`, `accum_depth ∈ {128, 256}`), `GATHER`, `MEAN`, `MUL`, `RESHAPE`, `RSQRT`, `SOFTMAX`, `SUB`, `TRANSPOSE`.
- **Dependência compartilhada (`firmware/components/tflite-lib`):** usa `hybrid-fc-f32-i8-esp-nn.patch` para `FULLY_CONNECTED` `F32 × I8 → F32` com `esp_nn_dot_s8_unaligned_esp32s3`.

## Desempenho, Memória e Paridade Medidos (ESP32-S3)

- **Memória livre pós-boot:** `1.196.468 B` (`1,14 MB`) PSRAM, `1.423.927 B` heap geral (`227.459 B` RAM interna), estável sem vazamento entre requisições.
- **Latência:** Encoder `962,2–975,2 ms`; Decoder `1701,6–1710,9 ms/token` (`~0,59 tok/s`); traduções de 10–16 tokens em `19,7–30,0 s`, com streaming lossless no monitor serial.
- **Paridade (`check_parity.py` vs. LiteRT `BUILTIN_REF`):**
  - `source_ids match`: **`4/4 True`** (`BpeTokenizer` ByteLevel 8k C++ 100% bit-exact com `tokenizers<1.0.0`).
  - `target_ids match`: **`4/4 True`** (traduções idênticas ao PC, com acentos e pontuação preservados).

## API HTTP

- `GET /`: resumo dos endpoints.
- `GET /status`: estado de inicialização, arenas usadas, dual-core e heap/PSRAM livre.
- `POST /translate`: recebe `{"text": "...", "max_new_tokens": 127, "repetition_penalty": 1.0}` e retorna tradução, IDs, hash FNV-1a do encoder e latências em microssegundos.
- `POST /translate_ids`: recebe `{"source_ids": [2, ..., 3], "max_new_tokens": 127}` para validação de paridade numérica sem tokenização.

## Execução

```bash
cd firmware/esp32-s3-code-v6-len128_dynamic_int8
pio run -e esp32s3
pio run -e esp32s3 -t upload
pio run -e esp32s3 -t uploadfs
pio device monitor -e esp32s3
```

Cliente de teste:

```bash
ESP32_IP=<IP_DO_ESP32> python3 python/teste_inferencia.py
```

Paridade PC (`BUILTIN_REF`) vs. ESP32-S3:

```bash
ESP32_IP=<IP_DO_ESP32> uv run --with numpy --with ai-edge-litert --with "tokenizers<1.0.0" python/check_parity.py
```
