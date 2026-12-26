# Firmware ESP32-S3 — Tradutor TinyStories EN→PT-BR (`dgx_06` W8A32 `dynamic_int8`)

Firmware ESP-IDF (via PlatformIO) que executa o Transformer `dgx_06` (`len64_dynamic_int8`, **W8A32**: pesos `INT8` + ativações `FP32`, `L=64`, `d_model=128`, `L=2`, `H=4`, `FFN=256`, `vocab=8192` bilíngue com 3-way Weight Tying) com TensorFlow Lite Micro (`v1.4.4`), SIMD `esp-nn` no `FULLY_CONNECTED` híbrido (`F32 × I8 → F32`) e tokenização `ByteLevel` BPE 8k on-device via LittleFS.

## Artefatos em `data/` (LittleFS)

- `enc_dyn8.tflite` (`1.36 MB`, de `len64_dynamic_int8_encoder.tflite`)
- `dec_dyn8.tflite` (`2.68 MB`, de `len64_dynamic_int8_decoder.tflite`)
- `tokenizer.json` (`542 KB`, ByteLevel BPE 8k bilíngue compartilhado EN/PT)

## Contrato dos Modelos (`dynamic_int8`, `L=64`, `mask=-20.0`)

- **Encoder (`82` ops):** entradas `source_ids [1,64] int32` e `encoder_attn_bias [1,1,1,64] float32`; saída `[1,64,128] float32`. Arena medida / reservada: `278.648` / `524.288 B` (`272.1` / `512 KB`).
- **Decoder (`139` ops):** entradas `decoder_ids [1,64] int32`, `cross_attn_bias [1,1,1,64] float32`, `encoder_outputs [1,64,128] float32`, `step_idx [1] int32`; saída `logits [1,8192] float32`. Arena medida / reservada: `550.872` / `786.432 B` (`538.0` / `768 KB`).
- **Operadores (`12` ops):** `ADD`, `BATCH_MATMUL`, `DEQUANTIZE`, `FULLY_CONNECTED` (híbrido `F32 × I8 → F32`, `accum_depth ∈ {128, 256}`), `GATHER`, `MEAN`, `MUL`, `RESHAPE`, `RSQRT`, `SOFTMAX`, `SUB`, `TRANSPOSE`.
- **Dependência compartilhada (`firmware/components/tflite-lib`):** usa `hybrid-fc-f32-i8-esp-nn.patch` para `FULLY_CONNECTED` `F32 × I8 → F32` com `esp_nn_dot_s8_unaligned_esp32s3`.

## Desempenho, Memória e Paridade Medidos (ESP32-S3)

- **Memória livre pós-boot:** `2.671.028 B` (`2,55 MB`) PSRAM, `2.895.791 B` heap geral (`~224,8 KB` RAM interna), estável sem vazamento entre requisições.
- **Latência:** Encoder `367,1–373,0 ms`; Decoder `631,1–639,9 ms/token` (`~1,57 tok/s`); traduções de 10–16 tokens em `7,3–11,1 s`, com streaming lossless no monitor serial.
- **Paridade (`check_parity.py` vs. LiteRT `BUILTIN_REF`):**
  - `source_ids match`: **`4/4 True`** (`BpeTokenizer` ByteLevel 8k C++ 100% bit-exact com `tokenizers<1.0.0`).
  - `target_ids match`: **`4/4 True`** (traduções idênticas ao PC, com acentos e pontuação preservados):
    - `"Era uma vez um pequeno gato que adorava brincar no parque."`
    - `"O menino abriu a porta e viu uma grande bola vermelha esperando por ele."`
    - `"Lívia sorriu e agradeceu à sua mãe pelo delicioso bolo."`
    - `"Primejou de chover, então correram de volta para dentro de casa."`
- **Teste de parágrafo (`39 -> 38` tokens, `25,1 s`, `634,7 ms/tok`, `eos=True`):**
  - EN: `"Once there was a cat who was very sleepy. She wanted to go and see the stadium, but she was too sleepy to walk. So she decided to crawl instead."`
  - PT: `"Havia uma vez uma gata que estava muito sonolenta. Ela queria ir ver o estádio, mas estava muito cansada para caminhar. Então, ela decidiu rastejar em vez disso."`

## API HTTP

- `GET /`: resumo dos endpoints.
- `GET /status`: estado de inicialização, arenas usadas, dual-core e heap/PSRAM livre.
- `POST /translate`: recebe `{"text": "...", "max_new_tokens": 63, "repetition_penalty": 1.0}` e retorna tradução, IDs, hash FNV-1a do encoder e latências em microssegundos.
- `POST /translate_ids`: recebe `{"source_ids": [2, ..., 3], "max_new_tokens": 63}` para validação de paridade numérica sem tokenização.

## Execução

```bash
cd firmware/esp32-s3-code-v6-len64_dynamic_int8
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
