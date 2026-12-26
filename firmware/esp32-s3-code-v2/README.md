# Firmware ESP32-S3 — Tradutor TinyStories EN→PT-BR (Full INT8)

Firmware ESP-IDF (via PlatformIO) que executa o Transformer `dgx_02` (`len64_w8a8_safe`, Full INT8, `L=64`, `d_model=64`, `vocab=4096`) com TensorFlow Lite Micro (`v1.4.4`), ESP-NN e tokenização BPE on-device via LittleFS.

## Artefatos em `data/` (LittleFS)

- `enc_w8a8.tflite` (`368 KB`)
- `dec_w8a8.tflite` (`798 KB`)
- `tokenizer_en.json` (`257 KB`)
- `tokenizer_pt.json` (`261 KB`)

## Contrato dos Modelos (`w8a8`, `L=64`, `mask=-20.0`)

- **Encoder:** entradas `source_ids [1,64] int32` e `encoder_attn_bias [1,1,1,64] float32`; saída `[1,64,64] float32`. Arena medida / reservada: `67.832` / `262.144 B`.
- **Decoder:** entradas `decoder_ids [1,64] int32`, `cross_attn_bias [1,1,1,64] float32`, `encoder_outputs [1,64,64] float32`, `step_idx [1] int32`; saída `logits [1,4096] float32`. Arena medida / reservada: `137.656` / `393.216 B`.
- **Operadores (`MicroMutableOpResolver<13>`):** `ADD`, `BATCH_MATMUL`, `DEQUANTIZE`, `FULLY_CONNECTED`, `GATHER`, `MEAN`, `MUL`, `QUANTIZE`, `RESHAPE`, `RSQRT`, `SOFTMAX`, `SUB`, `TRANSPOSE`.

## Desempenho e Memória Medidos (ESP32-S3, `esp-nn` dual-core)

- **Memória livre pós-boot:** `6.305.188 B` (`6,01 MB`) PSRAM, `242.279 B` (`236,6 KB`) RAM interna (estável sem vazamento entre requisições).
- **Latência:** Encoder `~177 ms`; Decoder `~320 ms/token` (`~3,1 tok/s`); traduções de 10–17 tokens em `3,7–5,9 s`, com streaming token a token no monitor serial.

## Achados de Execução e Paridade Numérica

1. **Reuso de arena nos tensores de entrada do Decoder:** no TFLM, o `GreedyMemoryPlanner` reutiliza a memória de `decoder_ids`, `cross_attn_bias` e `encoder_outputs` após os primeiros operadores (`op=0..2`). Sem recopiá-los a cada passo, o `step = 1` falha em `GATHER` (`status 1`). `run_translation_from_ids()` mantém os buffers fora da arena do Decoder e recopia todos os inputs antes de cada `Invoke()`.
2. **Paridade do `BpeEncoder` on-device:** validado via `python/check_parity.py` (`source_ids match: True` em 4/4 frases frente ao `tokenizers<1.0.0` no PC).
3. **Diferença de escolha de palavras vs. PC LiteRT (`len64_w8a8_safe`):** auditada com `OPTRACE` em `enc_w8a8.tflite` (`op=0..82`) contra `OpResolverType.BUILTIN_REF`:
   - `op=0..3` (`QUANTIZE`, `GATHER`, `MUL`, `ADD`) são **100% bit-exact**.
   - A primeira divergência ocorre em `op=4` (`FULLY_CONNECTED` per-channel, `T47`): ESP32-S3 / `esp-nn` (`hash=62247194`, `sum=11549`) vs. PC LiteRT (`hash=4d3457df`, `sum=11550`) — apenas `23/4096` elementos diferem por `±1 LSB` (`max_abs = 1`).
   - **Causa raiz (comprovada matematicamente, não é bug):** TFLM/`esp-nn` usa **double-rounding** (`SaturatingRoundingDoublingHighMul` + `RoundingDivideByPOT`, hash exato `62247194`), enquanto LiteRT x86_64 usa **single-rounding** / `round(acc * scale)` (hash exato `4d3457df`). Em `int8` (`1 LSB ≈ 0,15`), esse arredondamento legal se amplifica em `Softmax` + `LayerNorm` e inverte empates próximos no `argmax` autoregressivo, alterando tokens subsequentes (ex.: `"um gato chamado gato"` vs. `"um gatinho"` / `"um pequeno gato"`). Detalhes em [../docs/TFLM_DEBUG_PLAYBOOK.md](../docs/TFLM_DEBUG_PLAYBOOK.md).

## API HTTP

- `GET /`: resumo dos endpoints.
- `GET /status`: estado de inicialização, arenas usadas, dual-core e heap/PSRAM livre.
- `POST /translate`: recebe `{"text": "...", "max_new_tokens": 63, "repetition_penalty": 1.2}` e retorna tradução, IDs, hash FNV-1a do encoder e latências em microssegundos.
- `POST /translate_ids`: recebe `{"source_ids": [2, ..., 3], "max_new_tokens": 63}` para validação de paridade numérica sem tokenização.

## Execução

```bash
cd firmware/esp32-s3-code-v2
pio run -e esp32s3
pio run -e esp32s3 -t upload
pio run -e esp32s3 -t uploadfs
pio device monitor -e esp32s3
```

Cliente de teste (sem dependências externas):

```bash
ESP32_IP=<IP_DO_ESP32> python3 python/teste_inferencia.py
```

Auditoria de paridade PC (`BUILTIN_REF`) vs. ESP32-S3:

```bash
ESP32_IP=<IP_DO_ESP32> uv run --with numpy --with ai-edge-litert --with "tokenizers<1.0.0" python/check_parity.py
```
