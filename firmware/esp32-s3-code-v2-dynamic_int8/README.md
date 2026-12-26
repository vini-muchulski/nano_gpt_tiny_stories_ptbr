# Firmware ESP32-S3 — Tradutor TinyStories EN→PT-BR (W8A32 `dynamic_int8`)

Firmware ESP-IDF (via PlatformIO) que executa o Transformer `dgx_02` (`len64_dynamic_int8`, **W8A32**: pesos `INT8` + ativações `FP32`, `L=64`, `d_model=64`, `vocab=4096`) com TensorFlow Lite Micro (`v1.4.4`), SIMD `esp-nn` no `FULLY_CONNECTED` híbrido (`F32 × I8 → F32`) e tokenização BPE on-device via LittleFS.

## Artefatos em `data/` (LittleFS)

- `enc_dyn8.tflite` (`367 KB`, de `len64_dynamic_int8_encoder.tflite`)
- `dec_dyn8.tflite` (`753 KB`, de `len64_dynamic_int8_decoder.tflite`)
- `tokenizer_en.json` (`257 KB`)
- `tokenizer_pt.json` (`261 KB`)

## Contrato dos Modelos (`dynamic_int8`, `L=64`, `mask=-20.0`)

- **Encoder (`82` ops):** entradas `source_ids [1,64] int32` e `encoder_attn_bias [1,1,1,64] float32`; saída `[1,64,64] float32`. Arena medida / reservada: `209.528` / `393.216 B` (`204.6` / `384 KB`).
- **Decoder (`139` ops):** entradas `decoder_ids [1,64] int32`, `cross_attn_bias [1,1,1,64] float32`, `encoder_outputs [1,64,64] float32`, `step_idx [1] int32`; saída `logits [1,4096] float32`. Arena medida / reservada: `348.632` / `524.288 B` (`340.5` / `512 KB`).
- **Operadores (`12` ops):** `ADD`, `BATCH_MATMUL`, `DEQUANTIZE`, `FULLY_CONNECTED` (híbrido `F32 × I8 → F32`), `GATHER`, `MEAN`, `MUL`, `RESHAPE`, `RSQRT`, `SOFTMAX`, `SUB`, `TRANSPOSE`.
- **Patch em `tflite-lib` (`hybrid-fc-f32-i8-esp-nn.patch`):** adiciona suporte a `FULLY_CONNECTED` `F32 × I8 → F32` com quantização dinâmica simétrica por linha e `esp_nn_dot_s8_unaligned_esp32s3` (retrocompatível com `w8a8`).

## Desempenho e Memória Medidos (ESP32-S3)

- **Memória livre pós-boot:** `6.075.812 B` (`5,79 MB`) PSRAM, `6.301.575 B` heap geral (`~225,8 KB` RAM interna), estável sem vazamento entre requisições.
- **Latência:** Encoder `180,4–181,6 ms`; Decoder `334,7–336,0 ms/token` (`~3,0 tok/s`, apenas `+3%` vs. `w8a8`); traduções de 11–19 tokens em `4,2–6,9 s`, com streaming token a token no monitor serial.

## Achados de Paridade Numérica (`check_parity.py` vs. LiteRT `BUILTIN_REF`)

- **`source_ids match`:** `4/4 True` (`BpeEncoder` 100% bit-exact com `tokenizers<1.0.0`).
- **`target_ids match`:** `1/4 True` (Frase 1 idêntica ao PC: `"Era uma vez um pequeno gato que adorava brincar no parque ."`).
- **Causa raiz das divergências nas frases 2–4:** LiteRT usa quantização dinâmica **assimétrica** (`[-128, 127] + zp`, erro `3.8e-6` vs. referência) nos `FULLY_CONNECTED` híbridos, enquanto `EvalHybridFloatInt8` atual usa quantização **simétrica** (`[-127, 127]`, erro `0.20` na 1ª camada e metade da resolução em tensores pós-`ReLU`). Detalhes em [../docs/TFLM_DEBUG_PLAYBOOK.md](../docs/TFLM_DEBUG_PLAYBOOK.md).

## API HTTP

- `GET /`: resumo dos endpoints.
- `GET /status`: estado de inicialização, arenas usadas, dual-core e heap/PSRAM livre.
- `POST /translate`: recebe `{"text": "...", "max_new_tokens": 63, "repetition_penalty": 1.0}` e retorna tradução, IDs, hash FNV-1a do encoder e latências em microssegundos.
- `POST /translate_ids`: recebe `{"source_ids": [2, ..., 3], "max_new_tokens": 63}` para validação de paridade numérica sem tokenização.

## Execução

```bash
cd firmware/esp32-s3-code-v2-dynamic_int8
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
